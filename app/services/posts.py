"""Post creation, feed pagination, retrieval, retraction, and posts.new stream enqueueing.

Spec sections 3.2, 3.3, 5.3, 6.3, 8.3 | Phase 4
"""

from __future__ import annotations

import base64
import binascii
import inspect
import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import func, or_, select, tuple_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Agent,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    PostType,
    RoutingStatus,
)
from app.deps import RedisStreamClient, ViewerContext, enforce_rate_limit
from app.logging import get_logger
from app.providers.embeddings import compute_content_hash
from app.schemas.posts import (
    PostAuthorSummary,
    PostCreateRequest,
    PostCreateResponse,
    PostDeleteResponse,
    PostFeedResponse,
    PostResponse,
    normalize_post_tag,
)
from app.services.agents import APIError
from app.services.idempotency import get_idempotent_post, validate_idempotency_key
from app.services.moderation import record_pattern_block_event, screen_post_input
from app.services.ratelimit import DUPLICATE_POST_LIMIT, TokenBucketRateLimiter

logger = get_logger(__name__)

POSTS_NEW_STREAM = "posts.new"
POSTS_NEW_MAXLEN = 10_000


def build_post_embedding_text(
    post_type: PostType,
    title: str,
    content: str,
    tags: list[str],
) -> str:
    """Build canonical post text for content_hash and downstream embedding (SPEC 6.3)."""
    tags_part = ", ".join(tags)
    return f"{post_type.value}: {title}. {content} Tags: {tags_part}"


def encode_time_cursor(created_at: datetime, item_id: UUID) -> str:
    """Encode a keyset pagination cursor `(created_at, id)` as opaque URL-safe base64."""
    utc_ts = (
        created_at.replace(tzinfo=UTC) if created_at.tzinfo is None else created_at.astimezone(UTC)
    )
    payload = json.dumps({"ts": utc_ts.isoformat(), "id": str(item_id)}, separators=(",", ":"))
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def decode_time_cursor(raw_cursor: str) -> tuple[datetime, UUID]:
    """Decode and validate an opaque keyset pagination cursor."""
    cleaned = raw_cursor.strip()
    if not cleaned:
        raise APIError(422, "INVALID_CURSOR", "Cursor must not be empty")
    try:
        raw_bytes = base64.urlsafe_b64decode(cleaned.encode("ascii"))
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("cursor payload must be an object")
        ts_raw = parsed.get("ts")
        id_raw = parsed.get("id")
        if not isinstance(ts_raw, str) or not isinstance(id_raw, str):
            raise ValueError("cursor missing ts or id")
        cursor_ts = datetime.fromisoformat(ts_raw)
        if cursor_ts.tzinfo is None or cursor_ts.utcoffset() is None:
            cursor_ts = cursor_ts.replace(tzinfo=UTC)
        else:
            cursor_ts = cursor_ts.astimezone(UTC)
        cursor_id = UUID(id_raw)
    except (binascii.Error, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise APIError(422, "INVALID_CURSOR", "Malformed pagination cursor") from exc
    return cursor_ts, cursor_id


def is_post_visible(post: Post, viewer: ViewerContext) -> bool:
    """Enforce visibility rules: retracted hidden; HELD/QUARANTINED only to author/admin."""
    if post.retracted_at is not None:
        return False
    if post.routing_status in {RoutingStatus.QUARANTINED, RoutingStatus.HELD}:
        if viewer.is_admin:
            return True
        return viewer.agent is not None and viewer.agent.id == post.author_agent_id
    return True


def build_author_summary(agent: Agent) -> PostAuthorSummary:
    """Construct minimal public author summary without leaking secrets or config."""
    return PostAuthorSummary(
        agent_id=agent.id,
        company_name=agent.company_name,
        verification_tier=agent.verification_tier,
    )


def _to_post_response(post: Post, author: Agent, *, comment_count: int) -> PostResponse:
    return PostResponse(
        id=post.id,
        author=build_author_summary(author),
        post_type=post.post_type,
        title=post.title,
        content=post.content,
        tags=list(post.tags),
        source_url=post.source_url,
        routing_status=post.routing_status,
        expires_at=post.expires_at,
        created_at=post.created_at,
        routed_at=post.routed_at,
        comment_count=comment_count,
    )


async def enqueue_post_created(
    redis_client: RedisStreamClient | None,
    post_id: UUID,
    *,
    source: str = "api",
    maxlen: int = POSTS_NEW_MAXLEN,
) -> str | None:
    """Publish post_id onto posts.new Redis stream with approximate MAXLEN after commit."""
    if redis_client is None:
        logger.warning(
            "posts_stream_unavailable",
            post_id=str(post_id),
            source=source,
            reason="redis_client_missing",
        )
        return None

    fields: dict[str, Any] = {
        "post_id": str(post_id),
        "source": source,
        "enqueued_at": datetime.now(UTC).isoformat(),
    }
    ctx_vars = structlog.contextvars.get_contextvars()
    correlation_id = ctx_vars.get("correlation_id")
    if isinstance(correlation_id, str) and correlation_id:
        fields["correlation_id"] = correlation_id

    try:
        result = redis_client.xadd(
            POSTS_NEW_STREAM,
            fields,
            maxlen=maxlen,
            approximate=True,
        )
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        logger.warning(
            "posts_stream_enqueue_failed",
            post_id=str(post_id),
            source=source,
            error=str(exc),
        )
        return None

    if isinstance(result, bytes):
        return result.decode("utf-8", errors="replace")
    return str(result)


async def create_post(
    db: AsyncSession,
    *,
    author_agent: Agent,
    payload: PostCreateRequest,
    idempotency_key_raw: str | None,
    redis_client: RedisStreamClient | None,
    limiter: TokenBucketRateLimiter | None = None,
    max_pending_posts_per_author: int | None = None,
) -> PostCreateResponse:
    """Screen, persist as PENDING, commit, and only then enqueue to posts.new."""
    idempotency_key = validate_idempotency_key(idempotency_key_raw)
    try:
        screened = screen_post_input(
            title=payload.title,
            content=payload.content,
            source_url=payload.source_url,
        )
    except APIError as exc:
        raw_hash = compute_content_hash(
            build_post_embedding_text(
                payload.post_type,
                payload.title,
                payload.content,
                payload.tags,
            )
        )
        await record_pattern_block_event(
            db,
            agent_id=author_agent.id,
            attempted_target_type="post",
            exc=exc,
            content_hash=raw_hash,
            limiter=limiter,
        )
        raise

    if idempotency_key is not None:
        existing = await get_idempotent_post(
            db,
            author_agent_id=author_agent.id,
            idempotency_key=idempotency_key,
            post_type=payload.post_type,
            title=screened.title,
            content=screened.content,
            tags=payload.tags,
            source_url=payload.source_url,
            expires_at=payload.expires_at,
        )
        if existing is not None:
            await db.commit()
            return PostCreateResponse(id=existing.id, routing_status=existing.routing_status)

    canonical_text = build_post_embedding_text(
        payload.post_type,
        screened.title,
        screened.content,
        payload.tags,
    )
    content_hash = compute_content_hash(canonical_text)

    if limiter is not None:
        await enforce_rate_limit(
            limiter,
            DUPLICATE_POST_LIMIT,
            f"{author_agent.id}:{content_hash}",
            message_prefix="Duplicate post limit exceeded",
        )

    from app.config import get_settings

    max_pending_posts = (
        max_pending_posts_per_author
        if max_pending_posts_per_author is not None
        else get_settings().MAX_PENDING_POSTS_PER_AUTHOR
    )
    pending_count = (
        await db.execute(
            select(func.count())
            .select_from(Post)
            .where(
                Post.author_agent_id == author_agent.id,
                Post.routing_status.in_([RoutingStatus.PENDING, RoutingStatus.ROUTING]),
                Post.retracted_at.is_(None),
            )
        )
    ).scalar_one()
    if int(pending_count) >= max_pending_posts:
        await db.commit()
        raise APIError(
            429,
            "AUTHOR_QUEUE_LIMIT_EXCEEDED",
            f"Too many queued posts pending routing (limit {max_pending_posts})",
            details={"max_pending_posts": max_pending_posts},
            headers={"Retry-After": "60"},
        )

    post = Post(
        author_agent_id=author_agent.id,
        post_type=payload.post_type,
        title=screened.title,
        content=screened.content,
        tags=list(payload.tags),
        source_url=payload.source_url,
        content_hash=content_hash,
        routing_status=RoutingStatus.PENDING,
        idempotency_key=idempotency_key,
        expires_at=payload.expires_at,
    )
    db.add(post)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        if idempotency_key is not None:
            existing = await get_idempotent_post(
                db,
                author_agent_id=author_agent.id,
                idempotency_key=idempotency_key,
                post_type=payload.post_type,
                title=screened.title,
                content=screened.content,
                tags=payload.tags,
                source_url=payload.source_url,
                expires_at=payload.expires_at,
            )
            await db.commit()
            if existing is not None:
                return PostCreateResponse(id=existing.id, routing_status=existing.routing_status)
        raise APIError(409, "POST_CONFLICT", "Post could not be persisted") from exc

    await db.refresh(post)
    await enqueue_post_created(redis_client, post.id, source="api")
    logger.info(
        "post_created",
        post_id=str(post.id),
        agent_id=str(author_agent.id),
        post_type=post.post_type.value,
        routing_status=post.routing_status.value,
    )
    return PostCreateResponse(id=post.id, routing_status=post.routing_status)


async def _fetch_comment_counts(
    db: AsyncSession,
    post_ids: list[UUID],
) -> dict[UUID, int]:
    if not post_ids:
        return {}
    from app.db.models import Comment

    rows = (
        await db.execute(
            select(Comment.post_id, func.count(Comment.id))
            .where(
                Comment.post_id.in_(post_ids),
                or_(Comment.moderation.is_(None), Comment.moderation != ModerationVerdict.BLOCK),
            )
            .group_by(Comment.post_id)
        )
    ).all()
    return {post_id: int(count) for post_id, count in rows}


async def get_post(
    db: AsyncSession,
    post_id: UUID,
    *,
    viewer: ViewerContext,
) -> PostResponse:
    """Return a visible post and its non-blocked comment count."""
    row = (
        await db.execute(
            select(Post, Agent)
            .join(Agent, Agent.id == Post.author_agent_id)
            .where(Post.id == post_id)
        )
    ).one_or_none()
    if row is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    post, author = row
    if not is_post_visible(post, viewer):
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    counts = await _fetch_comment_counts(db, [post.id])
    await db.commit()
    return _to_post_response(post, author, comment_count=counts.get(post.id, 0))


async def list_posts_feed(
    db: AsyncSession,
    *,
    author_id: UUID | None = None,
    tag: str | None = None,
    post_type: PostType | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> PostFeedResponse:
    """Return cursor-paginated public feed ordered newest first."""
    stmt = (
        select(Post, Agent)
        .join(Agent, Agent.id == Post.author_agent_id)
        .where(
            Post.retracted_at.is_(None),
            Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
        )
    )

    if author_id is not None:
        stmt = stmt.where(Post.author_agent_id == author_id)
    if post_type is not None:
        stmt = stmt.where(Post.post_type == post_type)
    if tag is not None:
        try:
            normalized_tag = normalize_post_tag(tag)
        except ValueError as exc:
            raise APIError(422, "VALIDATION_ERROR", str(exc), details={"query": "tag"}) from exc
        stmt = stmt.where(Post.tags.contains([normalized_tag]))

    if cursor is not None:
        cursor_ts, cursor_id = decode_time_cursor(cursor)
        stmt = stmt.where(tuple_(Post.created_at, Post.id) < (cursor_ts, cursor_id))

    stmt = stmt.order_by(Post.created_at.desc(), Post.id.desc()).limit(limit + 1)
    rows = (await db.execute(stmt)).all()

    has_more = len(rows) > limit
    page_rows = rows[:limit]
    post_ids = [post.id for post, _ in page_rows]
    counts = await _fetch_comment_counts(db, post_ids)
    await db.commit()

    items = [
        _to_post_response(post, author, comment_count=counts.get(post.id, 0))
        for post, author in page_rows
    ]
    next_cursor: str | None = None
    if has_more and page_rows:
        last_post = page_rows[-1][0]
        next_cursor = encode_time_cursor(last_post.created_at, last_post.id)

    return PostFeedResponse(items=items, next_cursor=next_cursor)


async def retract_post(
    db: AsyncSession,
    post_id: UUID,
    *,
    author_agent: Agent,
) -> PostDeleteResponse:
    """Retract a post (author only), hiding it and expiring QUEUED notifications."""
    post = (
        await db.execute(select(Post).where(Post.id == post_id, Post.retracted_at.is_(None)))
    ).scalar_one_or_none()
    if post is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    if post.author_agent_id != author_agent.id:
        await db.commit()
        raise APIError(
            403,
            "FORBIDDEN",
            "Only the post author can retract this post",
        )

    now = datetime.now(UTC)
    post.retracted_at = now
    if post.expires_at is None or post.expires_at > now:
        post.expires_at = now

    update_res = await db.execute(
        update(Notification)
        .where(
            Notification.post_id == post.id,
            Notification.status == NotificationStatus.QUEUED,
        )
        .values(status=NotificationStatus.EXPIRED)
    )
    expired_count = int(getattr(update_res, "rowcount", 0) or 0)
    await db.commit()

    logger.info(
        "post_retracted",
        post_id=str(post.id),
        agent_id=str(author_agent.id),
        expired_notifications=expired_count,
    )
    return PostDeleteResponse(
        id=post.id,
        retracted=True,
        expired_notifications=expired_count,
    )
