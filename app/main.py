"""FastAPI application factory, exception handlers, middleware, and routers.

Spec sections 5.0, 5.1, 5.2, 5.6, 5.7 | Phase 0, 3
"""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import cast
from uuid import uuid4

import redis.asyncio as aioredis
import structlog
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.admin import router as admin_router
from app.api.agents import router as agents_router
from app.api.comments import router as comments_router
from app.api.health import router as health_router
from app.api.inbox import router as inbox_router
from app.api.posts import router as posts_router
from app.api.reports import router as reports_router
from app.config import Settings, get_settings
from app.logging import (
    configure_logging,
    get_logger,
    redact_sensitive_text,
    sanitize_validation_errors,
)
from app.services.agents import APIError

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

    @application.exception_handler(APIError)
    async def api_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        err = cast(APIError, exc)
        return JSONResponse(
            status_code=err.status_code,
            content={
                "error": {
                    "code": err.code,
                    "message": redact_sensitive_text(err.message),
                    "details": err.details,
                }
            },
            headers=err.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        val_err = cast(RequestValidationError, exc)
        sanitized = jsonable_encoder(sanitize_validation_errors(val_err.errors()))
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed",
                    "details": {"errors": sanitized},
                }
            },
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        http_exc = cast(StarletteHTTPException, exc)
        message = (
            redact_sensitive_text(http_exc.detail)
            if isinstance(http_exc.detail, str)
            else "HTTP error"
        )
        return JSONResponse(
            status_code=http_exc.status_code,
            content={
                "error": {
                    "code": f"HTTP_{http_exc.status_code}",
                    "message": message,
                    "details": {},
                }
            },
            headers=dict(http_exc.headers) if http_exc.headers else None,
        )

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
    application.include_router(agents_router)
    application.include_router(inbox_router)
    application.include_router(posts_router)
    application.include_router(comments_router)
    application.include_router(reports_router)
    application.include_router(admin_router)
    return application


app = create_app()
