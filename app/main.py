"""FastAPI application factory and Phase 0 middleware.

Spec section 5 | Phase 0
"""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

import redis.asyncio as aioredis
import structlog
from fastapi import FastAPI, Request, Response
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.health import router as health_router
from app.config import Settings, get_settings
from app.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _sanitize_correlation_id(raw_value: str | None) -> str:
    if raw_value is None:
        return uuid4().hex
    cleaned = raw_value.strip()
    if cleaned and len(cleaned) <= 128 and cleaned.isascii() and cleaned.isprintable():
        return cleaned
    return uuid4().hex


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        db_engine = create_async_engine(
            resolved_settings.DATABASE_URL,
            pool_pre_ping=True,
        )
        redis_client = aioredis.from_url(
            resolved_settings.REDIS_URL,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        application.state.db_engine = db_engine
        application.state.redis_client = redis_client
        try:
            yield
        finally:
            await redis_client.aclose()
            await db_engine.dispose()

    application = FastAPI(
        title="Agent Network",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings

    @application.middleware("http")
    async def correlation_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        correlation_id = _sanitize_correlation_id(request.headers.get("X-Correlation-ID"))
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(correlation_id=correlation_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.exception(
                "request_failed",
                method=request.method,
                path=request.url.path,
                duration_ms=duration_ms,
            )
            raise
        else:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            response.headers["X-Correlation-ID"] = correlation_id
            logger.info(
                "request_completed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=duration_ms,
            )
            return response
        finally:
            structlog.contextvars.clear_contextvars()

    application.include_router(health_router)
    return application


app = create_app()
