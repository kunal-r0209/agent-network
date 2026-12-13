"""Nightly feedback job updating interest_stats, bounded affinities, and missed-match audit.

Spec section 9.2 | Phase 10
"""

from __future__ import annotations

import argparse
import asyncio
import signal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.session import create_engine_from_settings, create_session_factory, session_scope
from app.logging import configure_logging, get_logger
from app.services.feedback import (
    DEFAULT_MIN_NOTIFIED,
    FeedbackJobSummary,
    run_feedback_cycle,
)

logger = get_logger(__name__)

DEFAULT_FEEDBACK_INTERVAL_SECONDS = 86_400


async def run_feedback_once(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings | None = None,
) -> FeedbackJobSummary:
    """Execute one idempotent feedback cycle against Postgres."""
    resolved = settings or get_settings()
    min_notified = getattr(resolved, "FEEDBACK_MIN_NOTIFIED", DEFAULT_MIN_NOTIFIED)
    async with session_scope(session_factory) as db:
        return await run_feedback_cycle(db, min_notified=min_notified)


def _install_stop_signals(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda _s, _f: stop_event.set())


async def run_feedback_worker(
    settings: Settings | None = None,
    *,
    once: bool = False,
    interval_seconds: int = DEFAULT_FEEDBACK_INTERVAL_SECONDS,
) -> FeedbackJobSummary | None:
    """Run the feedback job once (--once) or on a periodic interval until stopped."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    engine = create_engine_from_settings(resolved_settings)
    session_factory = create_session_factory(engine)
    stop_event = asyncio.Event()
    _install_stop_signals(stop_event)

    last_summary: FeedbackJobSummary | None = None
    logger.info("feedback_worker_started", once=once, interval_seconds=interval_seconds)
    try:
        while not stop_event.is_set():
            try:
                last_summary = await run_feedback_once(
                    session_factory,
                    settings=resolved_settings,
                )
            except Exception as exc:
                logger.exception("feedback_worker_tick_failed", error=str(exc))
                if once:
                    raise

            if once:
                break

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            except TimeoutError:
                continue
    finally:
        await engine.dispose()
        logger.info("feedback_worker_stopped")
    return last_summary


def main() -> None:
    """CLI entrypoint for `python -m app.workers.feedback_job`."""
    parser = argparse.ArgumentParser(
        description="Aggregate notification engagement/feedback into interest_stats and affinity."
    )
    parser.add_argument("--once", action="store_true", help="Run one feedback pass and exit.")
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_FEEDBACK_INTERVAL_SECONDS,
        help="Polling interval in seconds (default: 86400).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_feedback_worker(
            once=args.once,
            interval_seconds=max(1, args.interval),
        )
    )


if __name__ == "__main__":
    main()
