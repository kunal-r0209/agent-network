"""Operational health, readiness, and Prometheus metrics endpoints.

Spec section 5.7 | Phase 0
"""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.deps import rate_limit_by_ip, require_admin
from app.logging import get_logger
from app.metrics import refresh_stream_lag_metrics
from app.services.ratelimit import GENERAL_API_LIMIT

router = APIRouter(tags=["operations"])
logger = get_logger(__name__)

ProbeFn = Callable[[], Awaitable[bool]]
READINESS_TIMEOUT_SECONDS = 2.0


class RedisPingClient(Protocol):
    """Minimal protocol for readiness checks against an async Redis client."""

    def ping(self) -> Awaitable[bool] | bool: ...


async def check_postgres(engine: AsyncEngine | None) -> bool:
    """Verify PostgreSQL connectivity with SELECT 1 without creating or reading tables."""
    if engine is None:
        return False
    try:

        async def _ping() -> bool:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True

        return await asyncio.wait_for(_ping(), timeout=READINESS_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning("readiness_check_failed", dependency="postgres", error=str(exc))
        return False


async def check_redis(client: RedisPingClient | None) -> bool:
    """Verify Redis connectivity with PING."""
    if client is None:
        return False
    try:

        async def _ping() -> bool:
            result = client.ping()
            if inspect.isawaitable(result):
                return bool(await result)
            return bool(result)

        return await asyncio.wait_for(_ping(), timeout=READINESS_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning("readiness_check_failed", dependency="redis", error=str(exc))
        return False


def get_postgres_probe(request: Request) -> ProbeFn:
    """Return the Postgres readiness probe from app state."""
    engine: AsyncEngine | None = getattr(request.app.state, "db_engine", None)

    async def _probe() -> bool:
        return await check_postgres(engine)

    return _probe


def get_redis_probe(request: Request) -> ProbeFn:
    """Return the Redis readiness probe from app state."""
    client: RedisPingClient | None = getattr(request.app.state, "redis_client", None)

    async def _probe() -> bool:
        return await check_redis(client)

    return _probe


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(
    postgres_probe: Annotated[ProbeFn, Depends(get_postgres_probe)],
    redis_probe: Annotated[ProbeFn, Depends(get_redis_probe)],
) -> JSONResponse:
    """Readiness probe checking Postgres and Redis connectivity."""
    pg_ok, redis_ok = await asyncio.gather(postgres_probe(), redis_probe())
    checks = {
        "postgres": "ok" if pg_ok else "error",
        "redis": "ok" if redis_ok else "error",
    }
    if pg_ok and redis_ok:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready", "checks": checks},
        )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"status": "not_ready", "checks": checks},
    )


@router.get(
    "/metrics",
    dependencies=[Depends(require_admin), Depends(rate_limit_by_ip(GENERAL_API_LIMIT))],
)
async def metrics(request: Request) -> Response:
    """Expose Prometheus metrics (admin-only to prevent public scrape exposure)."""
    redis_client = getattr(request.app.state, "redis_client", None)
    await refresh_stream_lag_metrics(redis_client)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
