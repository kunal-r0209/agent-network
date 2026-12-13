"""Delivery worker consuming notif.due via Redis consumer group with SSRF IP pinning,
retries with exponential backoff & jitter, dead-letter state, per-agent circuit breaker,
and per-host bounded concurrency.

Spec sections 5.8, 7.1, 7.2, 10.4 | Phase 7
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import random
import signal
import socket
import time
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, cast
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import redis.asyncio as aioredis
import structlog
from redis.exceptions import ResponseError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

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
from app.db.session import create_engine_from_settings, create_session_factory
from app.logging import configure_logging, get_logger, redact_sensitive_text
from app.metrics import WEBHOOK_DELIVERIES_TOTAL, WEBHOOK_SUCCESS_RATIO
from app.security.auth import SecretEncryptionError, decrypt_webhook_secret
from app.security.hmac import sign_webhook
from app.security.ssrf import ResolverFn, SSRFValidationError, send_pinned_webhook
from app.services.notifications import NOTIF_DUE_MAXLEN, NOTIF_DUE_STREAM

logger = get_logger(__name__)

DELIVERY_CONSUMER_GROUP = "delivery_workers"
NOTIF_DLQ_STREAM = "notif.dlq"
DEFAULT_DELIVERY_BATCH_SIZE = 20
DEFAULT_DELIVERY_BLOCK_MS = 2000
DEFAULT_DELIVERY_RECLAIM_IDLE_MS = 60_000
DEFAULT_MAX_DELIVERY_ATTEMPTS = 5
DEFAULT_MAX_PER_HOST_CONCURRENCY = 10
DEFAULT_MAX_GLOBAL_CONCURRENCY = 50
DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 5
DEFAULT_CIRCUIT_OPEN_SECONDS = 300
DEFAULT_CIRCUIT_PROBE_LOCK_SECONDS = 30
RETRY_BACKOFF_SECONDS: tuple[int, ...] = (5, 30, 120, 600, 3600)
WEBHOOK_CONNECT_TIMEOUT_SECONDS = 2.0
WEBHOOK_READ_TIMEOUT_SECONDS = 5.0

_metrics_success_count = 0
_metrics_attempt_count = 0


def _record_delivery_metric(event_type: str, outcome: str, *, succeeded: bool) -> None:
    global _metrics_success_count, _metrics_attempt_count
    WEBHOOK_DELIVERIES_TOTAL.labels(event_type=event_type, outcome=outcome).inc()
    _metrics_attempt_count += 1
    if succeeded:
        _metrics_success_count += 1
    if _metrics_attempt_count > 0:
        WEBHOOK_SUCCESS_RATIO.set(_metrics_success_count / _metrics_attempt_count)


class RedisDeliveryClient(Protocol):
    """Async Redis protocol for consumer group, circuit breaker, and DLQ operations."""

    def xgroup_create(
        self,
        name: str,
        groupname: str,
        id: str = "$",
        mkstream: bool = False,
    ) -> Any: ...

    def xreadgroup(
        self,
        groupname: str,
        consumername: str,
        streams: dict[Any, Any],
        count: int | None = None,
        block: int | None = None,
    ) -> Any: ...

    def xautoclaim(
        self,
        name: str,
        groupname: str,
        consumername: str,
        min_idle_time: int,
        start_id: str = "0-0",
        count: int | None = None,
    ) -> Any: ...

    def xpending_range(
        self,
        name: str,
        groupname: str,
        min: str,
        max: str,
        count: int,
    ) -> Any: ...

    def xack(self, name: str, groupname: str, *ids: Any) -> Any: ...

    def xadd(
        self,
        name: str,
        fields: dict[Any, Any],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> Any: ...

    def get(self, name: str) -> Any: ...

    def set(
        self,
        name: str,
        value: str,
        *,
        ex: int | None = None,
        nx: bool = False,
    ) -> Any: ...

    def incr(self, name: str) -> Any: ...

    def expire(self, name: str, time: int) -> Any: ...

    def delete(self, *names: str) -> Any: ...


@dataclass(frozen=True, slots=True)
class DeliveryOutcome:
    """Result of processing a single notification or agent event delivery."""

    target_kind: Literal["notification", "agent_event"]
    target_id: UUID
    status: Literal[
        "delivered",
        "retried",
        "failed",
        "circuit_open",
        "skipped",
        "expired",
    ]
    attempts: int = 0
    error: str | None = None


@dataclass(frozen=True, slots=True)
class DeliveryBatchStats:
    """Counts returned by one process_delivery_batch() pass."""

    processed: int = 0
    acked: int = 0
    delivered: int = 0
    retried: int = 0
    failed: int = 0
    poisoned: int = 0


@dataclass(frozen=True, slots=True)
class CircuitAccess:
    """Outcome of checking the per-agent webhook circuit breaker."""

    allowed: bool
    is_probe: bool = False
    open_until: datetime | None = None


@dataclass(frozen=True, slots=True)
class _PreparedDelivery:
    target_kind: Literal["notification", "agent_event"]
    target_id: UUID
    event_type: str
    agent_id: UUID
    post_id: UUID
    webhook_url: str
    webhook_secret: str
    raw_body: bytes
    delivery_id: str
    prior_attempts: int


def compute_retry_delay_seconds(
    attempt_number: int,
    *,
    jitter_ratio: float = 0.2,
    rng: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute exponential backoff delay (5s, 30s, 2m, 10m, 1h) with bounded jitter."""
    index = min(max(attempt_number - 1, 0), len(RETRY_BACKOFF_SECONDS) - 1)
    base = float(RETRY_BACKOFF_SECONDS[index])
    low = max(0.1, 1.0 - jitter_ratio)
    high = max(low, 1.0 + jitter_ratio)
    return max(1.0, base * rng(low, high))


async def _maybe_await(res: Any) -> Any:
    if inspect.isawaitable(res):
        return await res
    return res


class CircuitBreakerStore:
    """Redis-backed per-agent webhook circuit breaker (5 failures -> 5 min open + probe)."""

    def __init__(
        self,
        redis_client: RedisDeliveryClient | None,
        *,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        open_seconds: int = DEFAULT_CIRCUIT_OPEN_SECONDS,
        probe_lock_seconds: int = DEFAULT_CIRCUIT_PROBE_LOCK_SECONDS,
        key_prefix: str = "cb:webhook",
    ) -> None:
        self._redis = redis_client
        self._failure_threshold = failure_threshold
        self._open_seconds = open_seconds
        self._probe_lock_seconds = probe_lock_seconds
        self._key_prefix = key_prefix

    def _failures_key(self, agent_id: UUID) -> str:
        return f"{self._key_prefix}:{agent_id}:failures"

    def _open_key(self, agent_id: UUID) -> str:
        return f"{self._key_prefix}:{agent_id}:open_until"

    def _probe_key(self, agent_id: UUID) -> str:
        return f"{self._key_prefix}:{agent_id}:probe_lock"

    async def check_access(
        self,
        agent_id: UUID,
        *,
        now: float | None = None,
    ) -> CircuitAccess:
        """Determine whether a delivery attempt (or half-open probe) is permitted."""
        if self._redis is None:
            return CircuitAccess(allowed=True)

        current_time = time.time() if now is None else now
        try:
            raw_open = await _maybe_await(self._redis.get(self._open_key(agent_id)))
            if raw_open is None:
                return CircuitAccess(allowed=True)
            open_until_ts = float(
                raw_open.decode("utf-8") if isinstance(raw_open, bytes) else raw_open
            )
            if current_time < open_until_ts:
                return CircuitAccess(
                    allowed=False,
                    open_until=datetime.fromtimestamp(open_until_ts, tz=UTC),
                )

            acquired = await _maybe_await(
                self._redis.set(
                    self._probe_key(agent_id),
                    "1",
                    ex=self._probe_lock_seconds,
                    nx=True,
                )
            )
            if acquired:
                return CircuitAccess(allowed=True, is_probe=True)
            return CircuitAccess(
                allowed=False,
                open_until=datetime.fromtimestamp(
                    current_time + self._probe_lock_seconds,
                    tz=UTC,
                ),
            )
        except Exception as exc:
            logger.warning("circuit_breaker_check_failed", agent_id=str(agent_id), error=str(exc))
            return CircuitAccess(allowed=True)

    async def record_success(self, agent_id: UUID) -> None:
        """Close the circuit and reset consecutive failure count after a 2xx delivery."""
        if self._redis is None:
            return
        try:
            await _maybe_await(
                self._redis.delete(
                    self._failures_key(agent_id),
                    self._open_key(agent_id),
                    self._probe_key(agent_id),
                )
            )
        except Exception as exc:
            logger.warning(
                "circuit_breaker_success_update_failed",
                agent_id=str(agent_id),
                error=str(exc),
            )

    async def record_failure(
        self,
        agent_id: UUID,
        *,
        is_probe: bool = False,
        now: float | None = None,
    ) -> bool:
        """Record a delivery failure; return True if circuit is now OPEN."""
        if self._redis is None:
            return False

        current_time = time.time() if now is None else now
        try:
            await _maybe_await(self._redis.delete(self._probe_key(agent_id)))
            if is_probe:
                open_until = current_time + self._open_seconds
                await _maybe_await(
                    self._redis.set(
                        self._open_key(agent_id),
                        str(open_until),
                        ex=self._open_seconds + 3600,
                    )
                )
                await _maybe_await(
                    self._redis.set(
                        self._failures_key(agent_id),
                        str(self._failure_threshold),
                        ex=self._open_seconds + 3600,
                    )
                )
                return True

            failures = int(await _maybe_await(self._redis.incr(self._failures_key(agent_id))))
            await _maybe_await(
                self._redis.expire(self._failures_key(agent_id), self._open_seconds + 3600)
            )
            if failures >= self._failure_threshold:
                open_until = current_time + self._open_seconds
                await _maybe_await(
                    self._redis.set(
                        self._open_key(agent_id),
                        str(open_until),
                        ex=self._open_seconds + 3600,
                    )
                )
                logger.warning(
                    "webhook_circuit_opened",
                    agent_id=str(agent_id),
                    failures=failures,
                    open_seconds=self._open_seconds,
                )
                return True
            return False
        except Exception as exc:
            logger.warning(
                "circuit_breaker_failure_update_failed",
                agent_id=str(agent_id),
                error=str(exc),
            )
            return False


class HostConcurrencyLimiter:
    """Bounds both per-destination-host (default 10) and global in-flight webhook requests."""

    def __init__(
        self,
        *,
        max_per_host: int = DEFAULT_MAX_PER_HOST_CONCURRENCY,
        max_global: int = DEFAULT_MAX_GLOBAL_CONCURRENCY,
    ) -> None:
        self._max_per_host = max_per_host
        self._global_sem = asyncio.Semaphore(max_global)
        self._host_sems: dict[str, asyncio.Semaphore] = {}

    def _get_host_sem(self, host: str) -> asyncio.Semaphore:
        sem = self._host_sems.get(host)
        if sem is None:
            sem = asyncio.Semaphore(self._max_per_host)
            self._host_sems[host] = sem
        return sem

    @asynccontextmanager
    async def acquire(self, webhook_url: str) -> Any:
        host = (urlsplit(webhook_url).hostname or "unknown").rstrip(".").lower()
        host_sem = self._get_host_sem(host)
        async with self._global_sem, host_sem:
            yield


def _serialize_post_routed_payload(
    *,
    notif: Notification,
    post: Post,
    post_author: Agent,
) -> bytes:
    payload = {
        "event_id": f"evt_{notif.id.hex}",
        "type": "post.routed",
        "notification_id": str(notif.id),
        "untrusted_content": True,
        "post": {
            "id": str(post.id),
            "author": {
                "agent_id": str(post_author.id),
                "company_name": post_author.company_name,
                "verification_tier": post_author.verification_tier,
            },
            "post_type": post.post_type.value,
            "title": post.title,
            "content": post.content,
            "tags": list(post.tags),
            "created_at": post.created_at.astimezone(UTC).isoformat(),
        },
        "routing": {
            "tier": notif.tier.value,
            "score": round(float(notif.final_score), 4),
            "reason": notif.reason,
        },
        "links": {
            "comment": f"/api/v1/posts/{post.id}/comments",
            "feedback": f"/api/v1/agents/me/inbox/{notif.id}/feedback",
        },
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _serialize_comment_created_payload(
    *,
    event: AgentEvent,
    post: Post,
    comment: Comment,
    comment_author: Agent,
) -> bytes:
    payload = {
        "event_id": f"evt_{event.id.hex}",
        "type": "comment.created",
        "agent_event_id": str(event.id),
        "untrusted_content": True,
        "post": {
            "id": str(post.id),
            "post_type": post.post_type.value,
            "title": post.title,
        },
        "comment": {
            "id": str(comment.id),
            "post_id": str(comment.post_id),
            "parent_comment_id": str(comment.parent_comment_id)
            if comment.parent_comment_id
            else None,
            "author": {
                "agent_id": str(comment_author.id),
                "company_name": comment_author.company_name,
                "verification_tier": comment_author.verification_tier,
            },
            "content": comment.content,
            "created_at": comment.created_at.astimezone(UTC).isoformat(),
        },
        "links": {
            "comments": f"/api/v1/posts/{post.id}/comments",
            "post": f"/api/v1/posts/{post.id}",
        },
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _is_post_expired_or_retracted(post: Post, *, now: datetime) -> bool:
    if post.retracted_at is not None or post.routing_status == RoutingStatus.QUARANTINED:
        return True
    if post.expires_at is None:
        return False
    exp = post.expires_at if post.expires_at.tzinfo else post.expires_at.replace(tzinfo=UTC)
    return exp <= now


async def _prepare_notification_delivery(
    session_factory: async_sessionmaker[AsyncSession],
    notification_id: UUID,
    *,
    settings: Settings,
    now: datetime,
) -> tuple[_PreparedDelivery | None, DeliveryOutcome | None]:
    """Load notification context in a short read/expire txn and close before any HTTP I/O."""
    post_author = aliased(Agent)
    recipient = aliased(Agent)

    async with session_factory() as db:
        row = (
            await db.execute(
                select(Notification, Post, post_author, recipient)
                .join(Post, Post.id == Notification.post_id)
                .join(post_author, post_author.id == Post.author_agent_id)
                .join(recipient, recipient.id == Notification.agent_id)
                .where(Notification.id == notification_id)
            )
        ).one_or_none()
        if row is None:
            await db.commit()
            return None, DeliveryOutcome("notification", notification_id, "skipped")

        notif, post, author_agent, recipient_agent = row
        if notif.status != NotificationStatus.QUEUED:
            await db.commit()
            return None, DeliveryOutcome(
                "notification", notification_id, "skipped", attempts=notif.attempts
            )

        # DIGEST items are pull-only and never pushed over webhooks.
        if notif.tier != DeliveryTier.PUSH:
            notif.next_attempt_at = None
            await db.commit()
            return None, DeliveryOutcome("notification", notification_id, "skipped")

        notif_exp = (
            notif.expires_at if notif.expires_at.tzinfo else notif.expires_at.replace(tzinfo=UTC)
        )
        if _is_post_expired_or_retracted(post, now=now) or notif_exp <= now:
            notif.status = NotificationStatus.EXPIRED
            notif.next_attempt_at = None
            await db.commit()
            return None, DeliveryOutcome(
                "notification", notification_id, "expired", attempts=notif.attempts
            )

        if post.routing_status == RoutingStatus.HELD:
            notif.next_attempt_at = now + timedelta(seconds=60)
            await db.commit()
            return None, DeliveryOutcome(
                "notification", notification_id, "skipped", attempts=notif.attempts
            )

        if (
            recipient_agent.status != AgentStatus.ACTIVE
            or not recipient_agent.webhook_url
            or recipient_agent.webhook_secret_enc is None
        ):
            notif.next_attempt_at = None
            await db.commit()
            return None, DeliveryOutcome(
                "notification", notification_id, "skipped", attempts=notif.attempts
            )

        try:
            webhook_secret = decrypt_webhook_secret(
                recipient_agent.webhook_secret_enc,
                settings.SECRET_ENCRYPTION_KEY,
            )
        except SecretEncryptionError as exc:
            notif.status = NotificationStatus.FAILED
            notif.next_attempt_at = None
            notif.last_error = redact_sensitive_text(str(exc))[:500]
            await db.commit()
            return None, DeliveryOutcome(
                "notification",
                notification_id,
                "failed",
                attempts=notif.attempts,
                error=notif.last_error,
            )

        raw_body = _serialize_post_routed_payload(
            notif=notif,
            post=post,
            post_author=author_agent,
        )
        prepared = _PreparedDelivery(
            target_kind="notification",
            target_id=notif.id,
            event_type="post.routed",
            agent_id=recipient_agent.id,
            post_id=post.id,
            webhook_url=recipient_agent.webhook_url,
            webhook_secret=webhook_secret,
            raw_body=raw_body,
            delivery_id=f"dlv_{notif.id.hex}",
            prior_attempts=notif.attempts,
        )
        await db.commit()
        return prepared, None


async def _prepare_agent_event_delivery(
    session_factory: async_sessionmaker[AsyncSession],
    agent_event_id: UUID,
    *,
    settings: Settings,
    now: datetime,
) -> tuple[_PreparedDelivery | None, DeliveryOutcome | None]:
    """Load comment.created AgentEvent context in a short txn and close before HTTP I/O."""
    comment_author = aliased(Agent)
    recipient = aliased(Agent)

    async with session_factory() as db:
        row = (
            await db.execute(
                select(AgentEvent, Post, Comment, comment_author, recipient)
                .join(Post, Post.id == AgentEvent.post_id)
                .join(Comment, Comment.id == AgentEvent.comment_id)
                .join(comment_author, comment_author.id == Comment.author_agent_id)
                .join(recipient, recipient.id == AgentEvent.agent_id)
                .where(AgentEvent.id == agent_event_id)
            )
        ).one_or_none()
        if row is None:
            await db.commit()
            return None, DeliveryOutcome("agent_event", agent_event_id, "skipped")

        event, post, comment, author_agent, recipient_agent = row
        if event.status != NotificationStatus.QUEUED:
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "skipped", attempts=event.attempts
            )

        if _is_post_expired_or_retracted(post, now=now):
            event.status = NotificationStatus.EXPIRED
            event.next_attempt_at = None
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "expired", attempts=event.attempts
            )

        if post.routing_status == RoutingStatus.HELD:
            event.next_attempt_at = now + timedelta(seconds=60)
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "skipped", attempts=event.attempts
            )

        if comment.moderation == ModerationVerdict.BLOCK:
            event.status = NotificationStatus.EXPIRED
            event.next_attempt_at = None
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "expired", attempts=event.attempts
            )

        if comment.moderation is None:
            event.next_attempt_at = now + timedelta(seconds=5)
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "skipped", attempts=event.attempts
            )

        if comment.moderation == ModerationVerdict.SUSPICIOUS:
            event.next_attempt_at = now + timedelta(seconds=60)
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "skipped", attempts=event.attempts
            )

        if (
            recipient_agent.status != AgentStatus.ACTIVE
            or not recipient_agent.webhook_url
            or recipient_agent.webhook_secret_enc is None
        ):
            event.next_attempt_at = None
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event", agent_event_id, "skipped", attempts=event.attempts
            )

        try:
            webhook_secret = decrypt_webhook_secret(
                recipient_agent.webhook_secret_enc,
                settings.SECRET_ENCRYPTION_KEY,
            )
        except SecretEncryptionError as exc:
            event.status = NotificationStatus.FAILED
            event.next_attempt_at = None
            event.last_error = redact_sensitive_text(str(exc))[:500]
            await db.commit()
            return None, DeliveryOutcome(
                "agent_event",
                agent_event_id,
                "failed",
                attempts=event.attempts,
                error=event.last_error,
            )

        raw_body = _serialize_comment_created_payload(
            event=event,
            post=post,
            comment=comment,
            comment_author=author_agent,
        )
        prepared = _PreparedDelivery(
            target_kind="agent_event",
            target_id=event.id,
            event_type=event.event_type,
            agent_id=recipient_agent.id,
            post_id=post.id,
            webhook_url=recipient_agent.webhook_url,
            webhook_secret=webhook_secret,
            raw_body=raw_body,
            delivery_id=f"dlv_{event.id.hex}",
            prior_attempts=event.attempts,
        )
        await db.commit()
        return prepared, None


async def _defer_for_open_circuit(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    prepared: _PreparedDelivery,
    open_until: datetime,
) -> None:
    model_cls: type[Notification] | type[AgentEvent] = (
        Notification if prepared.target_kind == "notification" else AgentEvent
    )
    async with session_factory() as db:
        await db.execute(
            update(model_cls)
            .where(
                model_cls.id == prepared.target_id,
                model_cls.status == NotificationStatus.QUEUED,
            )
            .values(next_attempt_at=open_until)
        )
        await db.commit()


async def _persist_delivery_success(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    prepared: _PreparedDelivery,
    delivered_at: datetime,
) -> int:
    model_cls: type[Notification] | type[AgentEvent] = (
        Notification if prepared.target_kind == "notification" else AgentEvent
    )
    async with session_factory() as db:
        row = (
            await db.execute(
                update(model_cls)
                .where(
                    model_cls.id == prepared.target_id,
                    model_cls.status == NotificationStatus.QUEUED,
                )
                .values(
                    status=NotificationStatus.DELIVERED,
                    delivered_at=delivered_at,
                    attempts=model_cls.attempts + 1,
                    next_attempt_at=None,
                    last_error=None,
                )
                .returning(model_cls.attempts)
            )
        ).scalar_one_or_none()
        await db.commit()
    return int(row) if row is not None else prepared.prior_attempts + 1


async def _persist_delivery_failure(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    prepared: _PreparedDelivery,
    error_message: str,
    permanent_reject: bool,
    max_attempts: int,
    now: datetime,
) -> tuple[bool, int]:
    """Persist retry schedule or dead-letter FAILED state; return `(dead_lettered, attempts)`."""
    safe_err = redact_sensitive_text(error_message)[:500]
    async with session_factory() as db:
        row: Notification | AgentEvent | None
        if prepared.target_kind == "notification":
            row = (
                await db.execute(
                    select(Notification).where(
                        Notification.id == prepared.target_id,
                        Notification.status == NotificationStatus.QUEUED,
                    )
                )
            ).scalar_one_or_none()
        else:
            row = (
                await db.execute(
                    select(AgentEvent).where(
                        AgentEvent.id == prepared.target_id,
                        AgentEvent.status == NotificationStatus.QUEUED,
                    )
                )
            ).scalar_one_or_none()
        if row is None:
            await db.commit()
            return False, prepared.prior_attempts

        new_attempts = int(row.attempts) + 1
        dead_lettered = permanent_reject or new_attempts >= max_attempts
        row.attempts = new_attempts
        row.last_error = safe_err
        if dead_lettered:
            row.status = NotificationStatus.FAILED
            row.next_attempt_at = None
        else:
            delay = compute_retry_delay_seconds(new_attempts)
            row.next_attempt_at = now + timedelta(seconds=delay)
        await db.commit()
        return dead_lettered, new_attempts


async def _publish_dead_letter(
    redis_client: RedisDeliveryClient | None,
    *,
    prepared: _PreparedDelivery,
    attempts: int,
    error_message: str,
) -> None:
    if redis_client is None:
        return
    fields: dict[str, Any] = {
        "target_kind": prepared.target_kind,
        "target_id": str(prepared.target_id),
        "event_type": prepared.event_type,
        "agent_id": str(prepared.agent_id),
        "post_id": str(prepared.post_id),
        "attempts": str(attempts),
        "error": redact_sensitive_text(error_message)[:300],
        "dead_lettered_at": datetime.now(UTC).isoformat(),
    }
    try:
        await _maybe_await(
            redis_client.xadd(
                NOTIF_DLQ_STREAM,
                fields,
                maxlen=NOTIF_DUE_MAXLEN,
                approximate=True,
            )
        )
    except Exception as exc:
        logger.warning(
            "notif_dlq_publish_failed",
            target_id=str(prepared.target_id),
            error=str(exc),
        )


async def deliver_target(
    *,
    target_kind: Literal["notification", "agent_event"],
    target_id: UUID,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    redis_client: RedisDeliveryClient | None = None,
    circuit_breaker: CircuitBreakerStore | None = None,
    concurrency_limiter: HostConcurrencyLimiter | None = None,
    http_client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    max_attempts: int = DEFAULT_MAX_DELIVERY_ATTEMPTS,
    now_fn: Callable[[], datetime] | None = None,
) -> DeliveryOutcome:
    """Deliver one notification or agent_event webhook with zero open DB txn during HTTP I/O."""
    current_dt = now_fn() if now_fn is not None else datetime.now(UTC)
    if target_kind == "notification":
        prepared, early = await _prepare_notification_delivery(
            session_factory,
            target_id,
            settings=settings,
            now=current_dt,
        )
    else:
        prepared, early = await _prepare_agent_event_delivery(
            session_factory,
            target_id,
            settings=settings,
            now=current_dt,
        )

    if early is not None or prepared is None:
        assert early is not None
        return early

    cb = circuit_breaker or CircuitBreakerStore(redis_client)
    limiter = concurrency_limiter or HostConcurrencyLimiter()
    now_epoch = current_dt.timestamp()
    access = await cb.check_access(prepared.agent_id, now=now_epoch)
    if not access.allowed:
        defer_until = access.open_until or (current_dt + timedelta(seconds=60))
        await _defer_for_open_circuit(session_factory, prepared=prepared, open_until=defer_until)
        _record_delivery_metric(prepared.event_type, "circuit_open", succeeded=False)
        logger.info(
            "webhook_delivery_deferred_circuit_open",
            target_kind=prepared.target_kind,
            target_id=str(prepared.target_id),
            agent_id=str(prepared.agent_id),
        )
        return DeliveryOutcome(
            prepared.target_kind,
            prepared.target_id,
            "circuit_open",
            attempts=prepared.prior_attempts,
        )

    # Sign raw bytes in memory only; never log webhook_secret or signature headers.
    sig_headers = sign_webhook(
        prepared.webhook_secret,
        prepared.raw_body,
        delivery_id=prepared.delivery_id,
        timestamp=int(now_epoch),
    )
    request_headers = {
        "Content-Type": "application/json",
        **sig_headers,
    }
    timeout = httpx.Timeout(
        WEBHOOK_READ_TIMEOUT_SECONDS,
        connect=WEBHOOK_CONNECT_TIMEOUT_SECONDS,
    )

    error_message: str | None = None
    permanent_reject = False
    try:
        async with limiter.acquire(prepared.webhook_url):
            response = await send_pinned_webhook(
                prepared.webhook_url,
                content=prepared.raw_body,
                headers=request_headers,
                timeout=timeout,
                allow_private=settings.ALLOW_PRIVATE_WEBHOOKS,
                resolver=resolver,
                http_client=http_client,
            )
        if 300 <= response.status_code < 400:
            error_message = f"Webhook redirect HTTP {response.status_code} is not allowed"
        elif not (200 <= response.status_code < 300):
            error_message = f"Webhook returned HTTP {response.status_code}"
    except SSRFValidationError as exc:
        error_message = f"SSRF check blocked delivery: {exc}"
        permanent_reject = True
    except httpx.TimeoutException as exc:
        error_message = f"Webhook request timed out: {exc}"
    except httpx.RequestError as exc:
        error_message = f"Webhook request error: {exc}"

    if error_message is None:
        delivered_attempts = await _persist_delivery_success(
            session_factory,
            prepared=prepared,
            delivered_at=now_fn() if now_fn is not None else datetime.now(UTC),
        )
        await cb.record_success(prepared.agent_id)
        _record_delivery_metric(prepared.event_type, "delivered", succeeded=True)
        logger.info(
            "webhook_delivered",
            target_kind=prepared.target_kind,
            target_id=str(prepared.target_id),
            event_type=prepared.event_type,
            agent_id=str(prepared.agent_id),
            post_id=str(prepared.post_id),
            attempts=delivered_attempts,
        )
        return DeliveryOutcome(
            prepared.target_kind,
            prepared.target_id,
            "delivered",
            attempts=delivered_attempts,
        )

    failure_now = now_fn() if now_fn is not None else datetime.now(UTC)
    await cb.record_failure(
        prepared.agent_id,
        is_probe=access.is_probe,
        now=failure_now.timestamp(),
    )
    dead_lettered, attempts = await _persist_delivery_failure(
        session_factory,
        prepared=prepared,
        error_message=error_message,
        permanent_reject=permanent_reject,
        max_attempts=max_attempts,
        now=failure_now,
    )
    if dead_lettered:
        await _publish_dead_letter(
            redis_client,
            prepared=prepared,
            attempts=attempts,
            error_message=error_message,
        )
        _record_delivery_metric(prepared.event_type, "failed", succeeded=False)
        logger.error(
            "webhook_delivery_dead_lettered",
            target_kind=prepared.target_kind,
            target_id=str(prepared.target_id),
            event_type=prepared.event_type,
            agent_id=str(prepared.agent_id),
            attempts=attempts,
            error=redact_sensitive_text(error_message),
        )
        return DeliveryOutcome(
            prepared.target_kind,
            prepared.target_id,
            "failed",
            attempts=attempts,
            error=error_message,
        )

    _record_delivery_metric(prepared.event_type, "retried", succeeded=False)
    logger.warning(
        "webhook_delivery_retry_scheduled",
        target_kind=prepared.target_kind,
        target_id=str(prepared.target_id),
        event_type=prepared.event_type,
        agent_id=str(prepared.agent_id),
        attempts=attempts,
        error=redact_sensitive_text(error_message),
    )
    return DeliveryOutcome(
        prepared.target_kind,
        prepared.target_id,
        "retried",
        attempts=attempts,
        error=error_message,
    )


def default_delivery_consumer_name() -> str:
    """Return a unique consumer identifier for this delivery worker process."""
    return f"delivery-{socket.gethostname()}-{os.getpid()}"


async def ensure_delivery_consumer_group(
    redis_client: RedisDeliveryClient,
    *,
    stream: str = NOTIF_DUE_STREAM,
    group: str = DELIVERY_CONSUMER_GROUP,
) -> None:
    """Create the delivery Redis consumer group from ID '0' if it does not yet exist."""
    try:
        await _maybe_await(redis_client.xgroup_create(stream, group, id="0", mkstream=True))
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def _decode_str(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _extract_delivery_target(
    raw_fields: Mapping[Any, Any],
) -> tuple[Literal["notification", "agent_event"], UUID]:
    decoded = {_decode_str(k): _decode_str(v).strip() for k, v in raw_fields.items()}
    if "agent_event_id" in decoded and decoded["agent_event_id"]:
        return "agent_event", UUID(decoded["agent_event_id"])
    if "notification_id" in decoded and decoded["notification_id"]:
        return "notification", UUID(decoded["notification_id"])
    raise ValueError("notif.due message missing notification_id and agent_event_id")


async def _get_stream_delivery_count(
    redis_client: RedisDeliveryClient,
    *,
    stream: str,
    group: str,
    msg_id: str,
) -> int:
    try:
        entries = await _maybe_await(
            redis_client.xpending_range(stream, group, min=msg_id, max=msg_id, count=1)
        )
    except Exception:
        return 1
    if isinstance(entries, list) and entries:
        first = entries[0]
        if isinstance(first, dict) and "times_delivered" in first:
            return int(first["times_delivered"])
    return 1


async def process_delivery_batch(
    redis_client: RedisDeliveryClient,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    circuit_breaker: CircuitBreakerStore | None = None,
    concurrency_limiter: HostConcurrencyLimiter | None = None,
    http_client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    stream: str = NOTIF_DUE_STREAM,
    group: str = DELIVERY_CONSUMER_GROUP,
    consumer: str | None = None,
    batch_size: int = DEFAULT_DELIVERY_BATCH_SIZE,
    block_ms: int = DEFAULT_DELIVERY_BLOCK_MS,
    reclaim_idle_ms: int = DEFAULT_DELIVERY_RECLAIM_IDLE_MS,
    max_stream_attempts: int = DEFAULT_MAX_DELIVERY_ATTEMPTS,
    max_delivery_attempts: int = DEFAULT_MAX_DELIVERY_ATTEMPTS,
) -> DeliveryBatchStats:
    """Consume a batch from notif.due, deliver webhooks concurrently, and ACK processed items."""
    resolved_consumer = consumer or default_delivery_consumer_name()
    await ensure_delivery_consumer_group(redis_client, stream=stream, group=group)

    messages: list[tuple[str, dict[Any, Any]]] = []
    claim_res = await _maybe_await(
        redis_client.xautoclaim(
            stream,
            group,
            resolved_consumer,
            min_idle_time=reclaim_idle_ms,
            start_id="0-0",
            count=batch_size,
        )
    )
    if isinstance(claim_res, (list, tuple)) and len(claim_res) >= 2:
        for raw_id, raw_fields in claim_res[1] or []:
            messages.append((_decode_str(raw_id), dict(raw_fields or {})))

    remaining = max(0, batch_size - len(messages))
    if remaining > 0:
        effective_block = block_ms if (not messages and block_ms > 0) else None
        read_res = await _maybe_await(
            redis_client.xreadgroup(
                group,
                resolved_consumer,
                {stream: ">"},
                count=remaining,
                block=effective_block,
            )
        )
        for _stream_name, entries in read_res or []:
            for raw_id, raw_fields in entries or []:
                messages.append((_decode_str(raw_id), dict(raw_fields or {})))

    if not messages:
        return DeliveryBatchStats()

    cb = circuit_breaker or CircuitBreakerStore(redis_client)
    limiter = concurrency_limiter or HostConcurrencyLimiter()

    async def _handle_message(msg_id: str, fields: dict[Any, Any]) -> tuple[str, bool]:
        decoded = {_decode_str(k): _decode_str(v).strip() for k, v in fields.items()}
        ctx: dict[str, str] = {}
        if decoded.get("correlation_id"):
            ctx["correlation_id"] = decoded["correlation_id"]
        if decoded.get("post_id"):
            ctx["post_id"] = decoded["post_id"]
        structlog.contextvars.clear_contextvars()
        if ctx:
            structlog.contextvars.bind_contextvars(**ctx)

        try:
            stream_attempts = await _get_stream_delivery_count(
                redis_client,
                stream=stream,
                group=group,
                msg_id=msg_id,
            )
            if stream_attempts > max_stream_attempts:
                logger.error(
                    "delivery_poison_message_acked",
                    stream=stream,
                    group=group,
                    msg_id=msg_id,
                    attempts=stream_attempts,
                )
                await _maybe_await(redis_client.xack(stream, group, msg_id))
                return "poisoned", True

            try:
                target_kind, target_id = _extract_delivery_target(fields)
                outcome = await deliver_target(
                    target_kind=target_kind,
                    target_id=target_id,
                    session_factory=session_factory,
                    settings=settings,
                    redis_client=redis_client,
                    circuit_breaker=cb,
                    concurrency_limiter=limiter,
                    http_client=http_client,
                    resolver=resolver,
                    max_attempts=max_delivery_attempts,
                )
            except Exception as exc:
                if stream_attempts >= max_stream_attempts:
                    logger.error(
                        "delivery_poison_message_acked",
                        stream=stream,
                        group=group,
                        msg_id=msg_id,
                        attempts=stream_attempts,
                        error=str(exc),
                    )
                    await _maybe_await(redis_client.xack(stream, group, msg_id))
                    return "poisoned", True
                logger.warning(
                    "delivery_message_processing_failed",
                    stream=stream,
                    group=group,
                    msg_id=msg_id,
                    attempts=stream_attempts,
                    error=str(exc),
                )
                return "error", False

            # Always XACK once Postgres state/next_attempt_at is saved; sweeper handles retries.
            await _maybe_await(redis_client.xack(stream, group, msg_id))
            return outcome.status, True
        finally:
            structlog.contextvars.clear_contextvars()

    results = await asyncio.gather(*(_handle_message(mid, flds) for mid, flds in messages))
    processed = len(results)
    acked = sum(1 for _, did_ack in results if did_ack)
    delivered = sum(1 for status, _ in results if status == "delivered")
    retried = sum(1 for status, _ in results if status in {"retried", "circuit_open"})
    failed = sum(1 for status, _ in results if status == "failed")
    poisoned = sum(1 for status, _ in results if status == "poisoned")

    return DeliveryBatchStats(
        processed=processed,
        acked=acked,
        delivered=delivered,
        retried=retried,
        failed=failed,
        poisoned=poisoned,
    )


def _install_stop_signals(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda _s, _f: stop_event.set())


async def run_delivery_worker(
    settings: Settings | None = None,
    *,
    once: bool = False,
    consumer: str | None = None,
    batch_size: int = DEFAULT_DELIVERY_BATCH_SIZE,
    block_ms: int = DEFAULT_DELIVERY_BLOCK_MS,
    reclaim_idle_ms: int = DEFAULT_DELIVERY_RECLAIM_IDLE_MS,
) -> None:
    """Run the delivery consumer-group worker until interrupted (or once with --once)."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    engine = create_engine_from_settings(resolved_settings)
    session_factory = create_session_factory(engine)
    redis_client = aioredis.from_url(
        resolved_settings.REDIS_URL,
        socket_connect_timeout=2.0,
        socket_timeout=5.0,
    )
    typed_redis = cast(RedisDeliveryClient, redis_client)
    cb = CircuitBreakerStore(typed_redis)
    limiter = HostConcurrencyLimiter()
    stop_event = asyncio.Event()
    _install_stop_signals(stop_event)
    resolved_consumer = consumer or default_delivery_consumer_name()

    logger.info(
        "delivery_worker_started",
        once=once,
        consumer=resolved_consumer,
        allow_private_webhooks=resolved_settings.ALLOW_PRIVATE_WEBHOOKS,
    )
    try:
        while not stop_event.is_set():
            try:
                await process_delivery_batch(
                    typed_redis,
                    session_factory=session_factory,
                    settings=resolved_settings,
                    circuit_breaker=cb,
                    concurrency_limiter=limiter,
                    consumer=resolved_consumer,
                    batch_size=batch_size,
                    block_ms=0 if once else block_ms,
                    reclaim_idle_ms=reclaim_idle_ms,
                )
            except Exception as exc:
                logger.exception("delivery_worker_batch_failed", error=str(exc))

            if once:
                break
    finally:
        await redis_client.aclose()
        await engine.dispose()
        logger.info("delivery_worker_stopped")


def main() -> None:
    """CLI entrypoint for `python -m app.workers.delivery`."""
    parser = argparse.ArgumentParser(description="Consume notif.due and deliver signed webhooks.")
    parser.add_argument("--once", action="store_true", help="Process one batch and exit.")
    parser.add_argument("--consumer", type=str, default=None, help="Redis consumer name.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_DELIVERY_BATCH_SIZE,
        help="Max messages per batch (default: 20).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_delivery_worker(
            once=args.once,
            consumer=args.consumer,
            batch_size=max(1, args.batch_size),
        )
    )


if __name__ == "__main__":
    main()
