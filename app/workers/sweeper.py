"""Sweeper worker that re-enqueues stuck PENDING posts and due notifications onto streams,
and transitions expired/ignored notifications and events.

Spec sections 3.3, 7.1 | Phase 4, 5, 7
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import signal
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import UUID

import redis.asyncio as aioredis
from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.models import (
    Agent,
    AgentEvent,
    AgentStatus,
    Comment,
    DeliveryTier,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    RoutingStatus,
)
from app.db.session import create_engine_from_settings, create_session_factory, session_scope
from app.deps import RedisStreamClient
from app.logging import configure_logging, get_logger
from app.services.comments import enqueue_comment_moderation
from app.services.notifications import (
    NOTIF_DUE_MAXLEN,
    NOTIF_DUE_STREAM,
    enqueue_comment_created_event,
)
from app.services.posts import enqueue_post_created

logger = get_logger(__name__)

DEFAULT_STUCK_POST_AGE_SECONDS = 30
DEFAULT_STUCK_ROUTING_AGE_SECONDS = 300
DEFAULT_SWEEPER_INTERVAL_SECONDS = 30
DEFAULT_SWEEPER_BATCH_SIZE = 100
DEFAULT_SWEEPER_DEDUPE_TTL_SECONDS = 300
DEFAULT_SWEEPER_NOTIF_DEDUPE_TTL_SECONDS = 60
DEFAULT_SWEEPER_LOCK_PREFIX = "sweeper:post"
DEFAULT_SWEEPER_COMMENT_LOCK_PREFIX = "sweeper:comment"
DEFAULT_SWEEPER_NOTIF_LOCK_PREFIX = "sweeper:notif"
DEFAULT_SWEEPER_EVENT_LOCK_PREFIX = "sweeper:event"


class RedisSweeperClient(RedisStreamClient, Protocol):
    """Minimal async Redis protocol for sweeper NX dedupe keys and stream XADD."""

    def set(
        self,
        name: str,
        value: str,
        *,
        ex: int | None = None,
        nx: bool = False,
    ) -> Any: ...


async def _acquire_post_lock(
    redis_client: RedisSweeperClient,
    *,
    key: str,
    ttl_seconds: int,
) -> bool:
    result = redis_client.set(key, "1", ex=ttl_seconds, nx=True)
    if inspect.isawaitable(result):
        result = await result
    return bool(result)


async def recover_stuck_routing_posts(
    db: AsyncSession,
    *,
    stuck_routing_seconds: int = DEFAULT_STUCK_ROUTING_AGE_SECONDS,
    now: datetime | None = None,
) -> list[UUID]:
    """Reset non-retracted posts stuck in ROUTING beyond threshold back to PENDING."""
    current_time = now or datetime.now(UTC)
    routing_cutoff = current_time - timedelta(seconds=stuck_routing_seconds)
    stuck_ts = func.coalesce(Post.routing_started_at, Post.created_at)

    reset_ids = list(
        (
            await db.execute(
                update(Post)
                .where(
                    Post.routing_status == RoutingStatus.ROUTING,
                    Post.retracted_at.is_(None),
                    stuck_ts <= routing_cutoff,
                )
                .values(routing_status=RoutingStatus.PENDING, routing_started_at=None)
                .returning(Post.id)
            )
        )
        .scalars()
        .all()
    )
    if reset_ids:
        logger.warning("sweeper_reset_stuck_routing_posts", count=len(reset_ids))
    return reset_ids


async def sweep_stuck_pending_posts(
    db: AsyncSession,
    redis_client: RedisSweeperClient | None,
    *,
    older_than_seconds: int = DEFAULT_STUCK_POST_AGE_SECONDS,
    stuck_routing_seconds: int = DEFAULT_STUCK_ROUTING_AGE_SECONDS,
    batch_size: int = DEFAULT_SWEEPER_BATCH_SIZE,
    dedupe_ttl_seconds: int = DEFAULT_SWEEPER_DEDUPE_TTL_SECONDS,
    lock_key_prefix: str = DEFAULT_SWEEPER_LOCK_PREFIX,
    now: datetime | None = None,
) -> list[UUID]:
    """Recover crashed ROUTING posts, then re-enqueue stuck PENDING posts onto posts.new."""
    current_time = now or datetime.now(UTC)
    await recover_stuck_routing_posts(
        db,
        stuck_routing_seconds=stuck_routing_seconds,
        now=current_time,
    )
    cutoff = current_time - timedelta(seconds=older_than_seconds)

    candidate_ids = list(
        (
            await db.execute(
                select(Post.id)
                .where(
                    Post.routing_status == RoutingStatus.PENDING,
                    Post.retracted_at.is_(None),
                    Post.created_at <= cutoff,
                    or_(Post.expires_at.is_(None), Post.expires_at > current_time),
                )
                .order_by(Post.created_at.asc(), Post.id.asc())
                .limit(batch_size)
            )
        )
        .scalars()
        .all()
    )
    await db.commit()

    if not candidate_ids:
        return []
    if redis_client is None:
        logger.warning("sweeper_redis_unavailable", pending_count=len(candidate_ids))
        return []

    requeued: list[UUID] = []
    for post_id in candidate_ids:
        lock_key = f"{lock_key_prefix}:{post_id}"
        try:
            acquired = await _acquire_post_lock(
                redis_client,
                key=lock_key,
                ttl_seconds=dedupe_ttl_seconds,
            )
        except Exception as exc:
            logger.warning(
                "sweeper_lock_failed",
                post_id=str(post_id),
                error=str(exc),
            )
            continue

        if not acquired:
            logger.debug("sweeper_post_skipped_dedupe", post_id=str(post_id))
            continue

        msg_id = await enqueue_post_created(redis_client, post_id, source="sweeper")
        if msg_id is not None:
            requeued.append(post_id)

    if requeued:
        logger.info("sweeper_requeued_posts", count=len(requeued))
    return requeued


async def sweep_unmoderated_comments(
    db: AsyncSession,
    redis_client: RedisSweeperClient | None,
    *,
    older_than_seconds: int = DEFAULT_STUCK_POST_AGE_SECONDS,
    batch_size: int = DEFAULT_SWEEPER_BATCH_SIZE,
    dedupe_ttl_seconds: int = DEFAULT_SWEEPER_DEDUPE_TTL_SECONDS,
    lock_key_prefix: str = DEFAULT_SWEEPER_COMMENT_LOCK_PREFIX,
    now: datetime | None = None,
) -> list[UUID]:
    """Re-enqueue unmoderated comments older than threshold onto comments.moderate."""
    current_time = now or datetime.now(UTC)
    cutoff = current_time - timedelta(seconds=older_than_seconds)
    rows = (
        await db.execute(
            select(Comment.id, Comment.post_id)
            .join(Post, Post.id == Comment.post_id)
            .where(
                Comment.moderation.is_(None),
                Comment.created_at <= cutoff,
                Post.retracted_at.is_(None),
                Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
            )
            .order_by(Comment.created_at.asc(), Comment.id.asc())
            .limit(batch_size)
        )
    ).all()
    await db.commit()

    if not rows or redis_client is None:
        return []

    requeued: list[UUID] = []
    for comment_id, post_id in rows:
        lock_key = f"{lock_key_prefix}:{comment_id}"
        try:
            acquired = await _acquire_post_lock(
                redis_client,
                key=lock_key,
                ttl_seconds=dedupe_ttl_seconds,
            )
        except Exception as exc:
            logger.warning(
                "sweeper_comment_lock_failed",
                comment_id=str(comment_id),
                error=str(exc),
            )
            continue
        if not acquired:
            continue
        msg_id = await enqueue_comment_moderation(
            redis_client,
            comment_id=comment_id,
            post_id=post_id,
            source="sweeper",
        )
        if msg_id is not None:
            requeued.append(comment_id)
    return requeued


async def expire_and_ignore_notifications(
    db: AsyncSession,
    *,
    now: datetime | None = None,
) -> tuple[int, int]:
    """Mark expired QUEUED items as EXPIRED and expired DELIVERED notifications as IGNORED."""
    current_time = now or datetime.now(UTC)

    expired_post_ids = select(Post.id).where(
        or_(
            Post.retracted_at.is_not(None),
            Post.routing_status == RoutingStatus.QUARANTINED,
            Post.expires_at <= current_time,
        )
    )
    blocked_comment_ids = select(Comment.id).where(Comment.moderation == ModerationVerdict.BLOCK)

    expired_notif_res = await db.execute(
        update(Notification)
        .where(
            Notification.status == NotificationStatus.QUEUED,
            or_(
                Notification.expires_at <= current_time,
                Notification.post_id.in_(expired_post_ids),
            ),
        )
        .values(status=NotificationStatus.EXPIRED, next_attempt_at=None)
    )
    expired_event_res = await db.execute(
        update(AgentEvent)
        .where(
            AgentEvent.status == NotificationStatus.QUEUED,
            or_(
                AgentEvent.post_id.in_(expired_post_ids),
                AgentEvent.comment_id.in_(blocked_comment_ids),
            ),
        )
        .values(status=NotificationStatus.EXPIRED, next_attempt_at=None)
    )

    ignored_res = await db.execute(
        update(Notification)
        .where(
            Notification.status == NotificationStatus.DELIVERED,
            Notification.expires_at <= current_time,
        )
        .values(status=NotificationStatus.IGNORED, next_attempt_at=None)
    )

    await db.commit()
    expired_count = int(getattr(expired_notif_res, "rowcount", 0) or 0) + int(
        getattr(expired_event_res, "rowcount", 0) or 0
    )
    ignored_count = int(getattr(ignored_res, "rowcount", 0) or 0)
    if expired_count or ignored_count:
        logger.info(
            "sweeper_notification_lifecycle_updates",
            expired_count=expired_count,
            ignored_count=ignored_count,
        )
    return expired_count, ignored_count


async def _enqueue_due_notification(
    redis_client: RedisSweeperClient,
    *,
    notification_id: UUID,
    post_id: UUID,
) -> str | None:
    fields: dict[str, Any] = {
        "notification_id": str(notification_id),
        "post_id": str(post_id),
        "source": "sweeper",
        "enqueued_at": datetime.now(UTC).isoformat(),
    }
    try:
        res = redis_client.xadd(
            NOTIF_DUE_STREAM,
            fields,
            maxlen=NOTIF_DUE_MAXLEN,
            approximate=True,
        )
        if inspect.isawaitable(res):
            res = await res
    except Exception as exc:
        logger.warning(
            "sweeper_notif_due_enqueue_failed",
            notification_id=str(notification_id),
            error=str(exc),
        )
        return None
    if isinstance(res, bytes):
        return res.decode("utf-8", errors="replace")
    return str(res)


async def sweep_due_notifications(
    db: AsyncSession,
    redis_client: RedisSweeperClient | None,
    *,
    batch_size: int = DEFAULT_SWEEPER_BATCH_SIZE,
    dedupe_ttl_seconds: int = DEFAULT_SWEEPER_NOTIF_DEDUPE_TTL_SECONDS,
    now: datetime | None = None,
) -> tuple[list[UUID], list[UUID]]:
    """Re-enqueue due QUEUED PUSH notifications and AgentEvents onto notif.due."""
    current_time = now or datetime.now(UTC)

    due_notifs = (
        await db.execute(
            select(Notification.id, Notification.post_id, Notification.attempts)
            .join(Agent, Agent.id == Notification.agent_id)
            .join(Post, Post.id == Notification.post_id)
            .where(
                Notification.status == NotificationStatus.QUEUED,
                Notification.tier == DeliveryTier.PUSH,
                Notification.next_attempt_at.is_not(None),
                Notification.next_attempt_at <= current_time,
                Notification.expires_at > current_time,
                Agent.status == AgentStatus.ACTIVE,
                Agent.webhook_url.is_not(None),
                Post.retracted_at.is_(None),
                Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
                or_(Post.expires_at.is_(None), Post.expires_at > current_time),
            )
            .order_by(Notification.next_attempt_at.asc(), Notification.id.asc())
            .limit(batch_size)
        )
    ).all()

    due_events = (
        await db.execute(
            select(AgentEvent.id, AgentEvent.post_id, AgentEvent.comment_id, AgentEvent.attempts)
            .join(Agent, Agent.id == AgentEvent.agent_id)
            .join(Post, Post.id == AgentEvent.post_id)
            .join(Comment, Comment.id == AgentEvent.comment_id)
            .where(
                AgentEvent.status == NotificationStatus.QUEUED,
                AgentEvent.next_attempt_at.is_not(None),
                AgentEvent.next_attempt_at <= current_time,
                Agent.status == AgentStatus.ACTIVE,
                Agent.webhook_url.is_not(None),
                Post.retracted_at.is_(None),
                Post.routing_status.notin_([RoutingStatus.QUARANTINED, RoutingStatus.HELD]),
                Comment.moderation == ModerationVerdict.SAFE,
                or_(Post.expires_at.is_(None), Post.expires_at > current_time),
            )
            .order_by(AgentEvent.next_attempt_at.asc(), AgentEvent.id.asc())
            .limit(batch_size)
        )
    ).all()
    await db.commit()

    if not due_notifs and not due_events:
        return [], []
    if redis_client is None:
        logger.warning(
            "sweeper_redis_unavailable_for_notifications",
            due_notifs=len(due_notifs),
            due_events=len(due_events),
        )
        return [], []

    requeued_notifs: list[UUID] = []
    for notif_id, post_id, attempts in due_notifs:
        lock_key = f"{DEFAULT_SWEEPER_NOTIF_LOCK_PREFIX}:{notif_id}:{attempts}"
        try:
            acquired = await _acquire_post_lock(
                redis_client,
                key=lock_key,
                ttl_seconds=dedupe_ttl_seconds,
            )
        except Exception as exc:
            logger.warning("sweeper_notif_lock_failed", notif_id=str(notif_id), error=str(exc))
            continue
        if not acquired:
            continue
        if await _enqueue_due_notification(
            redis_client,
            notification_id=notif_id,
            post_id=post_id,
        ):
            requeued_notifs.append(notif_id)

    requeued_events: list[UUID] = []
    for event_id, post_id, comment_id, attempts in due_events:
        lock_key = f"{DEFAULT_SWEEPER_EVENT_LOCK_PREFIX}:{event_id}:{attempts}"
        try:
            acquired = await _acquire_post_lock(
                redis_client,
                key=lock_key,
                ttl_seconds=dedupe_ttl_seconds,
            )
        except Exception as exc:
            logger.warning("sweeper_event_lock_failed", event_id=str(event_id), error=str(exc))
            continue
        if not acquired:
            continue
        if await enqueue_comment_created_event(
            redis_client,
            event_id=event_id,
            post_id=post_id,
            comment_id=comment_id,
            source="sweeper",
        ):
            requeued_events.append(event_id)

    if requeued_notifs or requeued_events:
        logger.info(
            "sweeper_requeued_due_deliveries",
            notifications=len(requeued_notifs),
            events=len(requeued_events),
        )
    return requeued_notifs, requeued_events


async def sweep_once(
    session_factory: async_sessionmaker[AsyncSession],
    redis_client: RedisSweeperClient | None,
    *,
    older_than_seconds: int = DEFAULT_STUCK_POST_AGE_SECONDS,
    stuck_routing_seconds: int = DEFAULT_STUCK_ROUTING_AGE_SECONDS,
    batch_size: int = DEFAULT_SWEEPER_BATCH_SIZE,
    dedupe_ttl_seconds: int = DEFAULT_SWEEPER_DEDUPE_TTL_SECONDS,
    lock_key_prefix: str = DEFAULT_SWEEPER_LOCK_PREFIX,
) -> list[UUID]:
    """Execute one full sweeper pass (posts, unmoderated comments, expiry, due deliveries)."""
    async with session_scope(session_factory) as session:
        requeued_posts = await sweep_stuck_pending_posts(
            session,
            redis_client,
            older_than_seconds=older_than_seconds,
            stuck_routing_seconds=stuck_routing_seconds,
            batch_size=batch_size,
            dedupe_ttl_seconds=dedupe_ttl_seconds,
            lock_key_prefix=lock_key_prefix,
        )
        await sweep_unmoderated_comments(
            session,
            redis_client,
            older_than_seconds=older_than_seconds,
            batch_size=batch_size,
            dedupe_ttl_seconds=dedupe_ttl_seconds,
        )
        await expire_and_ignore_notifications(session)
        await sweep_due_notifications(session, redis_client, batch_size=batch_size)
        return requeued_posts


def _install_stop_signals(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda _s, _f: stop_event.set())


async def run_sweeper(
    settings: Settings | None = None,
    *,
    once: bool = False,
    interval_seconds: int = DEFAULT_SWEEPER_INTERVAL_SECONDS,
    older_than_seconds: int = DEFAULT_STUCK_POST_AGE_SECONDS,
) -> None:
    """Run the periodic sweeper loop until interrupted (or once when --once is passed)."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    engine = create_engine_from_settings(resolved_settings)
    session_factory = create_session_factory(engine)
    redis_client = aioredis.from_url(
        resolved_settings.REDIS_URL,
        socket_connect_timeout=2.0,
        socket_timeout=2.0,
    )
    stop_event = asyncio.Event()
    _install_stop_signals(stop_event)

    logger.info(
        "sweeper_started",
        once=once,
        interval_seconds=interval_seconds,
        older_than_seconds=older_than_seconds,
    )
    try:
        while not stop_event.is_set():
            try:
                await sweep_once(
                    session_factory,
                    redis_client,
                    older_than_seconds=older_than_seconds,
                    stuck_routing_seconds=resolved_settings.ROUTING_STUCK_SECONDS,
                )
            except Exception as exc:
                logger.exception("sweeper_tick_failed", error=str(exc))

            if once:
                break

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            except TimeoutError:
                continue
    finally:
        await redis_client.aclose()
        await engine.dispose()
        logger.info("sweeper_stopped")


def main() -> None:
    """CLI entrypoint for `python -m app.workers.sweeper`."""
    parser = argparse.ArgumentParser(
        description="Requeue stuck PENDING posts and due notifications; expire/ignore stale items."
    )
    parser.add_argument("--once", action="store_true", help="Run one sweep pass and exit.")
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_SWEEPER_INTERVAL_SECONDS,
        help="Polling interval in seconds (default: 30).",
    )
    parser.add_argument(
        "--older-than",
        type=int,
        default=DEFAULT_STUCK_POST_AGE_SECONDS,
        help="Minimum age in seconds before a PENDING post is swept (default: 30).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_sweeper(
            once=args.once,
            interval_seconds=max(1, args.interval),
            older_than_seconds=max(1, args.older_than),
        )
    )


if __name__ == "__main__":
    main()
