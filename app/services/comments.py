"""Comment creation and listing with SPEC 5.4 depth, loop, and unsolicited limits.

Spec sections 5.4, 8.3, 8.4 | Phase 4
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, or_, select, tuple_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Agent,
    AgentEvent,
    Comment,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    RoutingStatus,
)
from app.deps import RedisStreamClient, ViewerContext, enforce_rate_limit
from app.logging import get_logger
from app.schemas.comments import CommentCreateRequest, CommentListResponse, CommentResponse
from app.services.agents import APIError
from app.services.idempotency import get_idempotent_comment, validate_idempotency_key
from app.services.moderation import screen_comment_input
from app.services.notifications import enqueue_comment_created_event
from app.services.posts import (
    build_author_summary,
    decode_time_cursor,
    encode_time_cursor,
    is_post_visible,
)
from app.services.ratelimit import COMMENTS_UNSOLICITED_HOURLY_LIMIT, TokenBucketRateLimiter

logger = get_logger(__name__)

MAX_COMMENTS_PER_POST = 100


def _to_comment_response(comment: Comment, author: Agent) -> CommentResponse:
    return CommentResponse(
        id=comment.id,
        post_id=comment.post_id,
        author=build_author_summary(author),
        parent_comment_id=comment.parent_comment_id,
        content=comment.content,
        created_at=comment.created_at,
    )


async def _validate_comment_parent(
    db: AsyncSession,
    *,
    post_id: UUID,
    parent_comment_id: UUID,
) -> None:
    parent = (
        await db.execute(select(Comment).where(Comment.id == parent_comment_id))
    ).scalar_one_or_none()
    if parent is None or parent.moderation == ModerationVerdict.BLOCK:
        await db.commit()
        raise APIError(404, "PARENT_COMMENT_NOT_FOUND", "Parent comment not found")
    if parent.post_id != post_id:
        await db.commit()
        raise APIError(
            422,
            "INVALID_PARENT_COMMENT",
            "parent_comment_id must belong to the target post",
            details={"field": "parent_comment_id"},
        )
    if parent.parent_comment_id is not None:
        await db.commit()
        raise APIError(
            422,
            "THREAD_DEPTH_EXCEEDED",
            "Maximum comment thread depth of 2 exceeded",
            details={"max_depth": 2},
        )


async def _check_if_unsolicited(
    db: AsyncSession,
    *,
    post_id: UUID,
    agent_id: UUID,
    notification_id: UUID | None,
) -> bool:
    if notification_id is not None:
        notif = (
            await db.execute(select(Notification).where(Notification.id == notification_id))
        ).scalar_one_or_none()
        if notif is None or notif.agent_id != agent_id or notif.post_id != post_id:
            await db.commit()
            raise APIError(
                422,
                "INVALID_NOTIFICATION_ID",
                "notification_id does not reference a notification for this post and agent",
                details={"field": "notification_id"},
            )
        return False

    notif_id = (
        await db.execute(
            select(Notification.id)
            .where(
                Notification.post_id == post_id,
                Notification.agent_id == agent_id,
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    return notif_id is None


async def create_comment(
    db: AsyncSession,
    *,
    post_id: UUID,
    author_agent: Agent,
    payload: CommentCreateRequest,
    idempotency_key_raw: str | None,
    limiter: TokenBucketRateLimiter,
    redis_client: RedisStreamClient | None = None,
) -> CommentResponse:
    """Validate comment rules, enforce unsolicited rate limit, and persist atomically."""
    idempotency_key = validate_idempotency_key(idempotency_key_raw)
    sanitized_content = screen_comment_input(content=payload.content)

    # Phase 1: Read-only rule validation before touching Redis unsolicited bucket.
    post = (
        await db.execute(select(Post).where(Post.id == post_id, Post.retracted_at.is_(None)))
    ).scalar_one_or_none()
    if post is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")
    if post.routing_status == RoutingStatus.QUARANTINED:
        await db.commit()
        if post.author_agent_id == author_agent.id:
            raise APIError(403, "POST_QUARANTINED", "Cannot comment on a quarantined post")
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    if idempotency_key is not None:
        existing = await get_idempotent_comment(
            db,
            author_agent_id=author_agent.id,
            idempotency_key=idempotency_key,
            post_id=post_id,
            parent_comment_id=payload.parent_comment_id,
            content=sanitized_content,
        )
        if existing is not None:
            await db.commit()
            return _to_comment_response(existing, author_agent)

    if payload.parent_comment_id is None and post.author_agent_id == author_agent.id:
        await db.commit()
        raise APIError(
            422,
            "SELF_TOP_LEVEL_COMMENT_NOT_ALLOWED",
            "Post author cannot create a top-level comment on its own post",
        )

    if payload.parent_comment_id is not None:
        await _validate_comment_parent(
            db,
            post_id=post_id,
            parent_comment_id=payload.parent_comment_id,
        )

    is_unsolicited = await _check_if_unsolicited(
        db,
        post_id=post_id,
        agent_id=author_agent.id,
        notification_id=payload.notification_id,
    )
    await db.commit()

    # Phase 2: Enforce unsolicited limit outside any DB transaction.
    if is_unsolicited:
        await enforce_rate_limit(
            limiter,
            COMMENTS_UNSOLICITED_HOURLY_LIMIT,
            str(author_agent.id),
        )

    # Phase 3: Lock post row to enforce <= 100 comments per post safely under concurrency.
    locked_post = (
        await db.execute(
            select(Post).where(Post.id == post_id, Post.retracted_at.is_(None)).with_for_update()
        )
    ).scalar_one_or_none()
    if locked_post is None or locked_post.routing_status == RoutingStatus.QUARANTINED:
        await db.rollback()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    if idempotency_key is not None:
        existing = await get_idempotent_comment(
            db,
            author_agent_id=author_agent.id,
            idempotency_key=idempotency_key,
            post_id=post_id,
            parent_comment_id=payload.parent_comment_id,
            content=sanitized_content,
        )
        if existing is not None:
            await db.commit()
            return _to_comment_response(existing, author_agent)

    comment_count = (
        await db.execute(
            select(func.count()).select_from(Comment).where(Comment.post_id == post_id)
        )
    ).scalar_one()
    if comment_count >= MAX_COMMENTS_PER_POST:
        await db.rollback()
        raise APIError(
            422,
            "COMMENT_LIMIT_EXCEEDED",
            f"Maximum of {MAX_COMMENTS_PER_POST} comments per post reached",
            details={"max_comments": MAX_COMMENTS_PER_POST},
        )

    now = datetime.now(UTC)
    comment = Comment(
        post_id=post_id,
        author_agent_id=author_agent.id,
        parent_comment_id=payload.parent_comment_id,
        content=sanitized_content,
        idempotency_key=idempotency_key,
    )
    db.add(comment)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        if idempotency_key is not None:
            existing = await get_idempotent_comment(
                db,
                author_agent_id=author_agent.id,
                idempotency_key=idempotency_key,
                post_id=post_id,
                parent_comment_id=payload.parent_comment_id,
                content=sanitized_content,
            )
            await db.commit()
            if existing is not None:
                return _to_comment_response(existing, author_agent)
        raise APIError(409, "COMMENT_CONFLICT", "Comment could not be persisted") from exc

    if payload.notification_id is not None:
        await db.execute(
            update(Notification)
            .where(
                Notification.id == payload.notification_id,
                Notification.agent_id == author_agent.id,
                Notification.post_id == post_id,
            )
            .values(
                status=NotificationStatus.ENGAGED,
                engaged_at=func.coalesce(Notification.engaged_at, now),
                engaged_comment_id=func.coalesce(Notification.engaged_comment_id, comment.id),
                next_attempt_at=None,
            )
        )

    comment_event: AgentEvent | None = None
    if locked_post.author_agent_id != author_agent.id:
        comment_event = AgentEvent(
            event_type="comment.created",
            agent_id=locked_post.author_agent_id,
            post_id=post_id,
            comment_id=comment.id,
            status=NotificationStatus.QUEUED,
            next_attempt_at=now,
        )
        db.add(comment_event)

    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        if idempotency_key is not None:
            existing = await get_idempotent_comment(
                db,
                author_agent_id=author_agent.id,
                idempotency_key=idempotency_key,
                post_id=post_id,
                parent_comment_id=payload.parent_comment_id,
                content=sanitized_content,
            )
            await db.commit()
            if existing is not None:
                return _to_comment_response(existing, author_agent)
        raise APIError(409, "COMMENT_CONFLICT", "Comment could not be persisted") from exc

    await db.refresh(comment)
    if comment_event is not None:
        await enqueue_comment_created_event(
            redis_client,
            event_id=comment_event.id,
            post_id=post_id,
            comment_id=comment.id,
            source="api",
        )

    logger.info(
        "comment_created",
        post_id=str(post_id),
        comment_id=str(comment.id),
        agent_id=str(author_agent.id),
        unsolicited=is_unsolicited,
    )
    return _to_comment_response(comment, author_agent)


async def list_post_comments(
    db: AsyncSession,
    *,
    post_id: UUID,
    viewer: ViewerContext,
    cursor: str | None = None,
    limit: int = 50,
) -> CommentListResponse:
    """List non-blocked comments for a visible post ordered oldest first with cursor pagination."""
    post = (await db.execute(select(Post).where(Post.id == post_id))).scalar_one_or_none()
    if post is None or not is_post_visible(post, viewer):
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    stmt = (
        select(Comment, Agent)
        .join(Agent, Agent.id == Comment.author_agent_id)
        .where(
            Comment.post_id == post_id,
            or_(Comment.moderation.is_(None), Comment.moderation != ModerationVerdict.BLOCK),
        )
    )

    if cursor is not None:
        cursor_ts, cursor_id = decode_time_cursor(cursor)
        stmt = stmt.where(tuple_(Comment.created_at, Comment.id) > (cursor_ts, cursor_id))

    stmt = stmt.order_by(Comment.created_at.asc(), Comment.id.asc()).limit(limit + 1)
    rows = (await db.execute(stmt)).all()
    await db.commit()

    has_more = len(rows) > limit
    page_rows = rows[:limit]
    items = [_to_comment_response(comment, author) for comment, author in page_rows]

    next_cursor: str | None = None
    if has_more and page_rows:
        last_comment = page_rows[-1][0]
        next_cursor = encode_time_cursor(last_comment.created_at, last_comment.id)

    return CommentListResponse(items=items, next_cursor=next_cursor)
