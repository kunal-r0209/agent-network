"""Router worker consuming posts.new via Redis consumer group with poison-message guard.

Spec section 6 | Phase 5
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast
from uuid import UUID

import redis.asyncio as aioredis
import structlog
from redis.exceptions import ResponseError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.models import ModerationVerdict
from app.db.session import create_engine_from_settings, create_session_factory
from app.logging import configure_logging, get_logger
from app.providers import (
    EmbeddingProvider,
    LLMClient,
    RedisCacheClient,
    get_embedding_provider,
    get_llm_client,
)
from app.routing.judge import Judge, get_judge
from app.routing.pipeline import RedisRoutingClient, RoutingOutcome, route_post
from app.services.comments import COMMENTS_MODERATE_STREAM
from app.services.moderation import (
    ModerationClassifier,
    get_moderation_classifier,
    moderate_comment,
)
from app.services.posts import POSTS_NEW_STREAM

logger = get_logger(__name__)

ROUTER_CONSUMER_GROUP = "router_workers"
COMMENT_MODERATION_GROUP = "comment_moderation_workers"
DEFAULT_ROUTER_BATCH_SIZE = 10
DEFAULT_ROUTER_BLOCK_MS = 2000
DEFAULT_RECLAIM_IDLE_MS = 60_000


class RedisRouterStreamClient(RedisRoutingClient, Protocol):
    """Async Redis protocol for consumer group routing workers."""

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


RoutePostFn = Callable[[UUID], Awaitable[RoutingOutcome | None]]


@dataclass(frozen=True, slots=True)
class RouterBatchStats:
    """Counts returned by one process_router_batch() pass."""

    processed: int = 0
    acked: int = 0
    failed: int = 0
    poisoned: int = 0


def default_consumer_name() -> str:
    """Return a unique consumer identifier for this router worker process."""
    return f"router-{socket.gethostname()}-{os.getpid()}"


async def ensure_router_consumer_group(
    redis_client: RedisRouterStreamClient,
    *,
    stream: str = POSTS_NEW_STREAM,
    group: str = ROUTER_CONSUMER_GROUP,
) -> None:
    """Create the Redis consumer group from ID '0' if it does not yet exist."""
    try:
        await redis_client.xgroup_create(stream, group, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def _decode_str(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _bind_stream_context(raw_fields: dict[Any, Any]) -> None:
    decoded = {_decode_str(k): _decode_str(v).strip() for k, v in raw_fields.items()}
    ctx: dict[str, str] = {}
    if decoded.get("correlation_id"):
        ctx["correlation_id"] = decoded["correlation_id"]
    if decoded.get("post_id"):
        ctx["post_id"] = decoded["post_id"]
    if decoded.get("comment_id"):
        ctx["comment_id"] = decoded["comment_id"]
    structlog.contextvars.clear_contextvars()
    if ctx:
        structlog.contextvars.bind_contextvars(**ctx)


def _extract_post_id(raw_fields: dict[Any, Any]) -> UUID:
    for key, val in raw_fields.items():
        if _decode_str(key) == "post_id":
            return UUID(_decode_str(val).strip())
    raise ValueError("Stream message missing post_id field")


async def _get_delivery_count(
    redis_client: RedisRouterStreamClient,
    *,
    stream: str,
    group: str,
    msg_id: str,
) -> int:
    try:
        entries = await redis_client.xpending_range(stream, group, min=msg_id, max=msg_id, count=1)
    except Exception:
        return 1
    if isinstance(entries, list) and entries:
        first = entries[0]
        if isinstance(first, dict) and "times_delivered" in first:
            return int(first["times_delivered"])
    return 1


async def _ack_message(
    redis_client: RedisRouterStreamClient,
    *,
    stream: str,
    group: str,
    msg_id: str,
) -> None:
    await redis_client.xack(stream, group, msg_id)


async def process_router_batch(
    redis_client: RedisRouterStreamClient,
    route_fn: RoutePostFn,
    *,
    stream: str = POSTS_NEW_STREAM,
    group: str = ROUTER_CONSUMER_GROUP,
    consumer: str | None = None,
    batch_size: int = DEFAULT_ROUTER_BATCH_SIZE,
    block_ms: int = DEFAULT_ROUTER_BLOCK_MS,
    reclaim_idle_ms: int = DEFAULT_RECLAIM_IDLE_MS,
    max_delivery_attempts: int = 5,
) -> RouterBatchStats:
    """Reclaim idle pending entries, read new posts.new entries, and route idempotently."""
    resolved_consumer = consumer or default_consumer_name()
    await ensure_router_consumer_group(redis_client, stream=stream, group=group)

    messages: list[tuple[str, dict[Any, Any]]] = []

    # 1. Reclaim pending entries that exceeded idle threshold
    claim_res = await redis_client.xautoclaim(
        stream,
        group,
        resolved_consumer,
        min_idle_time=reclaim_idle_ms,
        start_id="0-0",
        count=batch_size,
    )
    if isinstance(claim_res, (list, tuple)) and len(claim_res) >= 2:
        for raw_id, raw_fields in claim_res[1] or []:
            messages.append((_decode_str(raw_id), dict(raw_fields or {})))

    # 2. Read fresh entries up to remaining batch capacity
    remaining = max(0, batch_size - len(messages))
    if remaining > 0:
        effective_block = block_ms if (not messages and block_ms > 0) else None
        read_res = await redis_client.xreadgroup(
            group,
            resolved_consumer,
            {stream: ">"},
            count=remaining,
            block=effective_block,
        )
        for _stream_name, entries in read_res or []:
            for raw_id, raw_fields in entries or []:
                messages.append((_decode_str(raw_id), dict(raw_fields or {})))

    if not messages:
        return RouterBatchStats()

    processed = 0
    acked = 0
    failed = 0
    poisoned = 0

    for msg_id, fields in messages:
        processed += 1
        _bind_stream_context(fields)
        try:
            attempts = await _get_delivery_count(
                redis_client,
                stream=stream,
                group=group,
                msg_id=msg_id,
            )
            if attempts > max_delivery_attempts:
                logger.error(
                    "router_poison_message_acked",
                    stream=stream,
                    group=group,
                    msg_id=msg_id,
                    attempts=attempts,
                    max_delivery_attempts=max_delivery_attempts,
                    reason="exceeded_max_delivery_attempts_before_exec",
                )
                await _ack_message(redis_client, stream=stream, group=group, msg_id=msg_id)
                acked += 1
                poisoned += 1
                continue

            post_id_str: str | None = None
            try:
                post_id = _extract_post_id(fields)
                post_id_str = str(post_id)
                await route_fn(post_id)
            except Exception as exc:
                failed += 1
                if attempts >= max_delivery_attempts:
                    logger.error(
                        "router_poison_message_acked",
                        stream=stream,
                        group=group,
                        msg_id=msg_id,
                        post_id=post_id_str,
                        attempts=attempts,
                        max_delivery_attempts=max_delivery_attempts,
                        error=str(exc),
                    )
                    await _ack_message(redis_client, stream=stream, group=group, msg_id=msg_id)
                    acked += 1
                    poisoned += 1
                else:
                    logger.warning(
                        "router_message_delivery_failed",
                        stream=stream,
                        group=group,
                        msg_id=msg_id,
                        post_id=post_id_str,
                        attempts=attempts,
                        max_delivery_attempts=max_delivery_attempts,
                        error=str(exc),
                    )
            else:
                await _ack_message(redis_client, stream=stream, group=group, msg_id=msg_id)
                acked += 1
        finally:
            structlog.contextvars.clear_contextvars()

    return RouterBatchStats(
        processed=processed,
        acked=acked,
        failed=failed,
        poisoned=poisoned,
    )


ModerateCommentFn = Callable[[UUID], Awaitable[ModerationVerdict | None]]


def _extract_comment_id(raw_fields: dict[Any, Any]) -> UUID:
    for key, val in raw_fields.items():
        if _decode_str(key) == "comment_id":
            return UUID(_decode_str(val).strip())
    raise ValueError("Stream message missing comment_id field")


async def process_comment_moderation_batch(
    redis_client: RedisRouterStreamClient,
    moderate_fn: ModerateCommentFn,
    *,
    stream: str = COMMENTS_MODERATE_STREAM,
    group: str = COMMENT_MODERATION_GROUP,
    consumer: str | None = None,
    batch_size: int = DEFAULT_ROUTER_BATCH_SIZE,
    block_ms: int = 0,
    reclaim_idle_ms: int = DEFAULT_RECLAIM_IDLE_MS,
    max_delivery_attempts: int = 5,
) -> RouterBatchStats:
    """Reclaim and consume comments.moderate entries, running async comment classification."""
    resolved_consumer = consumer or default_consumer_name()
    await ensure_router_consumer_group(redis_client, stream=stream, group=group)

    messages: list[tuple[str, dict[Any, Any]]] = []
    claim_res = await redis_client.xautoclaim(
        stream,
        group,
        resolved_consumer,
        min_idle_time=reclaim_idle_ms,
        start_id="0-0",
        count=batch_size,
    )
    if isinstance(claim_res, (list, tuple)) and len(claim_res) >= 2:
        for raw_id, raw_fields in claim_res[1] or []:
            messages.append((_decode_str(raw_id), dict(raw_fields or {})))

    remaining = max(0, batch_size - len(messages))
    if remaining > 0:
        effective_block = block_ms if (not messages and block_ms > 0) else None
        read_res = await redis_client.xreadgroup(
            group,
            resolved_consumer,
            {stream: ">"},
            count=remaining,
            block=effective_block,
        )
        for _stream_name, entries in read_res or []:
            for raw_id, raw_fields in entries or []:
                messages.append((_decode_str(raw_id), dict(raw_fields or {})))

    if not messages:
        return RouterBatchStats()

    processed = 0
    acked = 0
    failed = 0
    poisoned = 0

    for msg_id, fields in messages:
        processed += 1
        _bind_stream_context(fields)
        try:
            attempts = await _get_delivery_count(
                redis_client,
                stream=stream,
                group=group,
                msg_id=msg_id,
            )
            if attempts > max_delivery_attempts:
                await _ack_message(redis_client, stream=stream, group=group, msg_id=msg_id)
                acked += 1
                poisoned += 1
                continue

            try:
                comment_id = _extract_comment_id(fields)
                await moderate_fn(comment_id)
            except Exception as exc:
                failed += 1
                if attempts >= max_delivery_attempts:
                    logger.error(
                        "comment_moderation_poison_acked",
                        stream=stream,
                        group=group,
                        msg_id=msg_id,
                        attempts=attempts,
                        error=str(exc),
                    )
                    await _ack_message(redis_client, stream=stream, group=group, msg_id=msg_id)
                    acked += 1
                    poisoned += 1
                else:
                    logger.warning(
                        "comment_moderation_delivery_failed",
                        stream=stream,
                        group=group,
                        msg_id=msg_id,
                        attempts=attempts,
                        error=str(exc),
                    )
            else:
                await _ack_message(redis_client, stream=stream, group=group, msg_id=msg_id)
                acked += 1
        finally:
            structlog.contextvars.clear_contextvars()

    return RouterBatchStats(
        processed=processed,
        acked=acked,
        failed=failed,
        poisoned=poisoned,
    )


def build_route_fn(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    judge: Judge,
    redis_client: RedisRoutingClient,
    moderation_classifier: ModerationClassifier | None = None,
) -> RoutePostFn:
    """Bind worker dependencies into a single-argument `route_post` callable."""

    async def _route(post_id: UUID) -> RoutingOutcome | None:
        return await route_post(
            post_id,
            session_factory=session_factory,
            settings=settings,
            embedding_provider=embedding_provider,
            judge=judge,
            moderation_classifier=moderation_classifier,
            redis_client=redis_client,
        )

    return _route


def build_moderate_comment_fn(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    moderation_classifier: ModerationClassifier | None = None,
) -> ModerateCommentFn:
    """Bind worker dependencies into a single-argument `moderate_comment` callable."""

    async def _moderate(comment_id: UUID) -> ModerationVerdict | None:
        return await moderate_comment(
            comment_id,
            session_factory=session_factory,
            settings=settings,
            classifier=moderation_classifier,
        )

    return _moderate


def _install_stop_signals(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda _s, _f: stop_event.set())


async def run_router_worker(
    settings: Settings | None = None,
    *,
    once: bool = False,
    consumer: str | None = None,
    batch_size: int = DEFAULT_ROUTER_BATCH_SIZE,
    block_ms: int = DEFAULT_ROUTER_BLOCK_MS,
    reclaim_idle_ms: int = DEFAULT_RECLAIM_IDLE_MS,
) -> None:
    """Run the router consumer-group worker until interrupted (or once with --once)."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    engine = create_engine_from_settings(resolved_settings)
    session_factory = create_session_factory(engine)
    redis_client = aioredis.from_url(
        resolved_settings.REDIS_URL,
        socket_connect_timeout=2.0,
        socket_timeout=5.0,
    )
    typed_redis = cast(RedisRouterStreamClient, redis_client)
    embedding_provider = get_embedding_provider(
        resolved_settings,
        redis_client=cast(RedisCacheClient, redis_client),
    )
    llm_client: LLMClient | None = None
    if resolved_settings.JUDGE_MODE == "llm" or resolved_settings.MODERATION_MODE == "llm":
        try:
            llm_client = get_llm_client(resolved_settings)
        except Exception as exc:
            logger.warning("router_llm_init_failed_degraded_ready", error=str(exc))
    judge = get_judge(
        resolved_settings,
        llm_client=llm_client,
        redis_client=cast(RedisCacheClient, redis_client),
    )
    moderation_classifier = get_moderation_classifier(resolved_settings, llm_client=llm_client)

    route_fn = build_route_fn(
        session_factory,
        settings=resolved_settings,
        embedding_provider=embedding_provider,
        judge=judge,
        moderation_classifier=moderation_classifier,
        redis_client=typed_redis,
    )
    moderate_comment_fn = build_moderate_comment_fn(
        session_factory,
        settings=resolved_settings,
        moderation_classifier=moderation_classifier,
    )

    stop_event = asyncio.Event()
    _install_stop_signals(stop_event)
    resolved_consumer = consumer or default_consumer_name()

    logger.info(
        "router_worker_started",
        once=once,
        consumer=resolved_consumer,
        judge_mode=resolved_settings.JUDGE_MODE,
        moderation_mode=resolved_settings.MODERATION_MODE,
        embedding_provider=resolved_settings.EMBEDDING_PROVIDER,
    )
    try:
        while not stop_event.is_set():
            try:
                await process_router_batch(
                    typed_redis,
                    route_fn,
                    consumer=resolved_consumer,
                    batch_size=batch_size,
                    block_ms=0 if once else block_ms,
                    reclaim_idle_ms=reclaim_idle_ms,
                    max_delivery_attempts=resolved_settings.ROUTER_MAX_DELIVERY_ATTEMPTS,
                )
                await process_comment_moderation_batch(
                    typed_redis,
                    moderate_comment_fn,
                    consumer=resolved_consumer,
                    batch_size=batch_size,
                    block_ms=0,
                    reclaim_idle_ms=reclaim_idle_ms,
                    max_delivery_attempts=resolved_settings.ROUTER_MAX_DELIVERY_ATTEMPTS,
                )
            except Exception as exc:
                logger.exception("router_worker_batch_failed", error=str(exc))

            if once:
                break
    finally:
        await embedding_provider.aclose()
        await redis_client.aclose()
        await engine.dispose()
        logger.info("router_worker_stopped")


def main() -> None:
    """CLI entrypoint for `python -m app.workers.router`."""
    parser = argparse.ArgumentParser(description="Consume posts.new and route posts.")
    parser.add_argument("--once", action="store_true", help="Process one batch and exit.")
    parser.add_argument("--consumer", type=str, default=None, help="Redis consumer name.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_ROUTER_BATCH_SIZE,
        help="Max messages per batch (default: 10).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_router_worker(
            once=args.once,
            consumer=args.consumer,
            batch_size=max(1, args.batch_size),
        )
    )


if __name__ == "__main__":
    main()
