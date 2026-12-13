"""Notification state machine and pull-inbox query/mutation services.

Spec sections 5.5, 7.1 | Phase 7
"""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.models import (
    Agent,
    AgentEvent,
    Comment,
    DeliveryTier,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    RoutingStatus,
)
from app.deps import RedisStreamClient
from app.logging import get_logger
from app.schemas.inbox import (
    InboxAckResponse,
    InboxEventAckResponse,
    InboxEventCommentSummary,
    InboxEventItem,
    InboxEventListResponse,
    InboxEventPostSummary,
    InboxFeedbackResponse,
    InboxItem,
    InboxListResponse,
    InboxPostSummary,
)
from app.services.agents import APIError
from app.services.posts import build_author_summary, decode_time_cursor, encode_time_cursor
from app.services.trust import record_irrelevant_feedback_trust_penalty

logger = get_logger(__name__)

NOTIF_DUE_STREAM = "notif.due"
NOTIF_DUE_MAXLEN = 10_000


async def enqueue_comment_created_event(
    redis_client: RedisStreamClient | None,
    *,
    event_id: UUID,
    post_id: UUID,
    comment_id: UUID,
    source: str = "api",
    maxlen: int = NOTIF_DUE_MAXLEN,
) -> str | None:
    """Publish an AgentEvent (comment.created) onto notif.due after commit."""
    if redis_client is None:
        logger.warning(
            "notif_due_stream_unavailable",
            event_id=str(event_id),
            post_id=str(post_id),
            source=source,
        )
        return None

    fields: dict[str, Any] = {
        "event_type": "comment.created",
        "agent_event_id": str(event_id),
        "post_id": str(post_id),
        "comment_id": str(comment_id),
        "source": source,
        "enqueued_at": datetime.now(UTC).isoformat(),
    }
    ctx_vars = structlog.contextvars.get_contextvars()
    correlation_id = ctx_vars.get("correlation_id")
    if isinstance(correlation_id, str) and correlation_id:
        fields["correlation_id"] = correlation_id

    try:
        res = redis_client.xadd(
            NOTIF_DUE_STREAM,
            fields,
            maxlen=maxlen,
            approximate=True,
        )
        if inspect.isawaitable(res):
            res = await res
    except Exception as exc:
        logger.warning(
            "comment_event_enqueue_failed",
            event_id=str(event_id),
            post_id=str(post_id),
            source=source,
            error=str(exc),
        )
        return None

    if isinstance(res, bytes):
        return res.decode("utf-8", errors="replace")
    return str(res)


_ACKABLE_STATUSES = frozenset(
    {
        NotificationStatus.QUEUED,
        NotificationStatus.DELIVERED,
        NotificationStatus.FAILED,
    }
)


def _to_inbox_item(notif: Notification, post: Post, author: Agent) -> InboxItem:
    return InboxItem(
        notification_id=notif.id,
        tier=notif.tier,
        status=notif.status,
        final_score=float(notif.final_score),
        reason=notif.reason,
        post=InboxPostSummary(
            id=post.id,
            author=build_author_summary(author),
            post_type=post.post_type,
            title=post.title,
            content=post.content,
            tags=list(post.tags),
            source_url=post.source_url,
            expires_at=post.expires_at,
            created_at=post.created_at,
        ),
        created_at=notif.created_at,
        delivered_at=notif.delivered_at,
        viewed_at=notif.viewed_at,
        engaged_at=notif.engaged_at,
        feedback_relevant=notif.feedback_relevant,
        feedback_reason=notif.feedback_reason,
        is_exploration=bool(notif.is_exploration),
        expires_at=notif.expires_at,
    )


def _to_inbox_event_item(
    event: AgentEvent,
    post: Post,
    comment: Comment,
    comment_author: Agent,
) -> InboxEventItem:
    return InboxEventItem(
        event_id=event.id,
        event_type=event.event_type,
        status=event.status,
        post=InboxEventPostSummary(
            id=post.id,
            post_type=post.post_type,
            title=post.title,
        ),
        comment=InboxEventCommentSummary(
            id=comment.id,
            post_id=comment.post_id,
            parent_comment_id=comment.parent_comment_id,
            author=build_author_summary(comment_author),
            content=comment.content,
            created_at=comment.created_at,
        ),
        created_at=event.created_at,
        delivered_at=event.delivered_at,
        viewed_at=event.viewed_at,
    )


async def list_agent_inbox(
    db: AsyncSession,
    *,
    agent: Agent,
    status_filter: NotificationStatus | None = None,
    tier_filter: DeliveryTier | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> InboxListResponse:
    """List notifications belonging strictly to `agent`, newest first, with cursor pagination."""
    post_author = aliased(Agent)
    stmt = (
        select(Notification, Post, post_author)
        .join(Post, Post.id == Notification.post_id)
        .join(post_author, post_author.id == Post.author_agent_id)
        .where(
            Notification.agent_id == agent.id,
            Post.retracted_at.is_(None),
            Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
        )
    )

    if status_filter is not None:
        stmt = stmt.where(Notification.status == status_filter)
    if tier_filter is not None:
        stmt = stmt.where(Notification.tier == tier_filter)

    if cursor is not None:
        cursor_ts, cursor_id = decode_time_cursor(cursor)
        stmt = stmt.where(tuple_(Notification.created_at, Notification.id) < (cursor_ts, cursor_id))

    stmt = stmt.order_by(Notification.created_at.desc(), Notification.id.desc()).limit(limit + 1)
    rows = (await db.execute(stmt)).all()
    await db.commit()

    has_more = len(rows) > limit
    page_rows = rows[:limit]
    items = [_to_inbox_item(notif, post, author) for notif, post, author in page_rows]

    next_cursor: str | None = None
    if has_more and page_rows:
        last_notif = page_rows[-1][0]
        next_cursor = encode_time_cursor(last_notif.created_at, last_notif.id)

    return InboxListResponse(items=items, next_cursor=next_cursor)


async def _load_owned_notification(
    db: AsyncSession,
    *,
    agent: Agent,
    notification_id: UUID,
    for_update: bool = False,
) -> tuple[Notification, Post, Agent]:
    post_author = aliased(Agent)
    stmt = (
        select(Notification, Post, post_author)
        .join(Post, Post.id == Notification.post_id)
        .join(post_author, post_author.id == Post.author_agent_id)
        .where(
            Notification.id == notification_id,
            Notification.agent_id == agent.id,
            Post.retracted_at.is_(None),
            Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
        )
    )
    if for_update:
        stmt = stmt.with_for_update(of=Notification)
    row = (await db.execute(stmt)).one_or_none()
    if row is None:
        await db.commit()
        raise APIError(404, "NOTIFICATION_NOT_FOUND", "Notification not found")
    return row[0], row[1], row[2]


async def get_agent_inbox_item(
    db: AsyncSession,
    *,
    agent: Agent,
    notification_id: UUID,
) -> InboxItem:
    """Fetch a single notification owned by `agent` and mark QUEUED/DELIVERED as VIEWED."""
    notif, post, author = await _load_owned_notification(
        db,
        agent=agent,
        notification_id=notification_id,
    )
    if notif.status in {NotificationStatus.QUEUED, NotificationStatus.DELIVERED}:
        now = datetime.now(UTC)
        notif.status = NotificationStatus.VIEWED
        if notif.viewed_at is None:
            notif.viewed_at = now
        await db.commit()
        await db.refresh(notif)
    else:
        await db.commit()

    return _to_inbox_item(notif, post, author)


async def ack_inbox_notification(
    db: AsyncSession,
    *,
    agent: Agent,
    notification_id: UUID,
) -> InboxAckResponse:
    """Acknowledge a notification owned by `agent`, transitioning it to VIEWED."""
    notif, _post, _author = await _load_owned_notification(
        db,
        agent=agent,
        notification_id=notification_id,
    )

    if notif.status in {NotificationStatus.EXPIRED, NotificationStatus.IGNORED}:
        status_val = notif.status.value
        await db.commit()
        raise APIError(
            409,
            "INVALID_NOTIFICATION_STATE",
            f"Cannot acknowledge notification in {status_val} state",
        )

    now = datetime.now(UTC)
    if notif.status in _ACKABLE_STATUSES:
        notif.status = NotificationStatus.VIEWED
        if notif.viewed_at is None:
            notif.viewed_at = now
    elif notif.viewed_at is None:
        notif.viewed_at = now

    viewed_at = notif.viewed_at
    await db.commit()
    await db.refresh(notif)
    logger.info(
        "notification_acknowledged",
        notification_id=str(notif.id),
        agent_id=str(agent.id),
        status=notif.status.value,
    )
    return InboxAckResponse(
        notification_id=notif.id,
        status=notif.status,
        viewed_at=viewed_at or now,
    )


async def submit_inbox_feedback(
    db: AsyncSession,
    *,
    agent: Agent,
    notification_id: UUID,
    relevant: bool,
    reason: str | None,
) -> InboxFeedbackResponse:
    """Record explicit relevance feedback on a notification owned by `agent`."""
    notif, post, _author = await _load_owned_notification(
        db,
        agent=agent,
        notification_id=notification_id,
        for_update=True,
    )
    notif.feedback_relevant = relevant
    notif.feedback_reason = reason
    if not relevant and not notif.feedback_trust_applied and post.author_agent_id != agent.id:
        notif.feedback_trust_applied = True
        await record_irrelevant_feedback_trust_penalty(db, post_author_id=post.author_agent_id)
    await db.commit()
    await db.refresh(notif)
    logger.info(
        "notification_feedback_recorded",
        notification_id=str(notif.id),
        agent_id=str(agent.id),
        relevant=relevant,
    )
    return InboxFeedbackResponse(
        notification_id=notif.id,
        feedback_relevant=bool(notif.feedback_relevant),
        feedback_reason=notif.feedback_reason,
    )


async def list_agent_inbox_events(
    db: AsyncSession,
    *,
    agent: Agent,
    status_filter: NotificationStatus | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> InboxEventListResponse:
    """List comment.created inbox events belonging strictly to `agent`, newest first."""
    comment_author = aliased(Agent)
    stmt = (
        select(AgentEvent, Post, Comment, comment_author)
        .join(Post, Post.id == AgentEvent.post_id)
        .join(Comment, Comment.id == AgentEvent.comment_id)
        .join(comment_author, comment_author.id == Comment.author_agent_id)
        .where(
            AgentEvent.agent_id == agent.id,
            Post.retracted_at.is_(None),
            Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
            Comment.moderation == ModerationVerdict.SAFE,
        )
    )

    if status_filter is not None:
        stmt = stmt.where(AgentEvent.status == status_filter)

    if cursor is not None:
        cursor_ts, cursor_id = decode_time_cursor(cursor)
        stmt = stmt.where(tuple_(AgentEvent.created_at, AgentEvent.id) < (cursor_ts, cursor_id))

    stmt = stmt.order_by(AgentEvent.created_at.desc(), AgentEvent.id.desc()).limit(limit + 1)
    rows = (await db.execute(stmt)).all()
    await db.commit()

    has_more = len(rows) > limit
    page_rows = rows[:limit]
    items = [
        _to_inbox_event_item(event, post, comment, author)
        for event, post, comment, author in page_rows
    ]

    next_cursor: str | None = None
    if has_more and page_rows:
        last_event = page_rows[-1][0]
        next_cursor = encode_time_cursor(last_event.created_at, last_event.id)

    return InboxEventListResponse(items=items, next_cursor=next_cursor)


async def ack_inbox_event(
    db: AsyncSession,
    *,
    agent: Agent,
    event_id: UUID,
) -> InboxEventAckResponse:
    """Acknowledge a comment.created inbox event owned by `agent`."""
    event = (
        await db.execute(
            select(AgentEvent)
            .join(Post, Post.id == AgentEvent.post_id)
            .join(Comment, Comment.id == AgentEvent.comment_id)
            .where(
                AgentEvent.id == event_id,
                AgentEvent.agent_id == agent.id,
                Post.retracted_at.is_(None),
                Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
                Comment.moderation == ModerationVerdict.SAFE,
            )
        )
    ).scalar_one_or_none()
    if event is None:
        await db.commit()
        raise APIError(404, "EVENT_NOT_FOUND", "Event not found")

    if event.status in {NotificationStatus.EXPIRED, NotificationStatus.IGNORED}:
        status_val = event.status.value
        await db.commit()
        raise APIError(
            409,
            "INVALID_EVENT_STATE",
            f"Cannot acknowledge event in {status_val} state",
        )

    now = datetime.now(UTC)
    if event.status in _ACKABLE_STATUSES:
        event.status = NotificationStatus.VIEWED
        if event.viewed_at is None:
            event.viewed_at = now
    elif event.viewed_at is None:
        event.viewed_at = now

    viewed_at = event.viewed_at
    await db.commit()
    await db.refresh(event)
    return InboxEventAckResponse(
        event_id=event.id,
        status=event.status,
        viewed_at=viewed_at or now,
    )
