"""Unit tests for Phase 0 health, readiness, metrics, and config loading."""

from typing import cast

import httpx
import pytest
from pydantic_settings import SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api.health import (
    RedisPingClient,
    check_postgres,
    check_redis,
    get_postgres_probe,
    get_redis_probe,
)
from app.config import Settings
from app.main import create_app


class _IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


async def _ok_probe() -> bool:
    return True


async def _fail_probe() -> bool:
    return False


def _make_test_client(
    *,
    postgres_ok: bool = True,
    redis_ok: bool = True,
    admin_api_key: str | None = "test-admin-key",
    redis_client: object | None = None,
) -> httpx.AsyncClient:
    test_app = create_app(_IsolatedSettings(ADMIN_API_KEY=admin_api_key))
    if redis_client is not None:
        test_app.state.redis_client = redis_client
    pg_probe = _ok_probe if postgres_ok else _fail_probe
    redis_probe = _ok_probe if redis_ok else _fail_probe
    test_app.dependency_overrides[get_postgres_probe] = lambda: pg_probe
    test_app.dependency_overrides[get_redis_probe] = lambda: redis_probe
    transport = httpx.ASGITransport(app=test_app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_healthz_returns_ok_and_correlation_id() -> None:
    async with _make_test_client() as client:
        response = await client.get("/healthz")
        echoed = await client.get("/healthz", headers={"X-Correlation-ID": "req-phase0-123"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Correlation-ID"]
    assert echoed.status_code == 200
    assert echoed.headers["X-Correlation-ID"] == "req-phase0-123"


async def test_readyz_returns_200_when_dependencies_are_healthy() -> None:
    async with _make_test_client(postgres_ok=True, redis_ok=True) as client:
        response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"postgres": "ok", "redis": "ok"},
    }


async def test_readyz_returns_503_when_postgres_fails() -> None:
    async with _make_test_client(postgres_ok=False, redis_ok=True) as client:
        response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"postgres": "error", "redis": "ok"},
    }


async def test_readyz_returns_503_when_redis_fails() -> None:
    async with _make_test_client(postgres_ok=True, redis_ok=False) as client:
        response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"postgres": "ok", "redis": "error"},
    }


class _StubRedisMetrics:
    async def xlen(self, stream: str) -> int:
        del stream
        return 0

    async def eval(self, script: str, numkeys: int, *args: object) -> list[int]:
        del script, numkeys, args
        return [1, 10, 0]


async def test_metrics_requires_admin_and_exposes_spec_10_4_metrics() -> None:
    stub_redis = _StubRedisMetrics()
    async with _make_test_client(
        admin_api_key=None,
        redis_client=stub_redis,
    ) as unconfigured_client:
        unconf_resp = await unconfigured_client.get("/metrics")
    assert unconf_resp.status_code == 503

    async with _make_test_client(
        admin_api_key="test-admin-key",
        redis_client=stub_redis,
    ) as client:
        no_auth = await client.get("/metrics")
        bad_auth = await client.get("/metrics", headers={"X-Admin-Key": "wrong-key"})
        response = await client.get("/metrics", headers={"X-Admin-Key": "test-admin-key"})

    assert no_auth.status_code == 401
    assert bad_auth.status_code == 401
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    for metric_name in (
        "route_latency_seconds",
        "judge_latency_seconds",
        "candidates_per_post",
        "push_per_post",
        "webhook_success_ratio",
        "stream_lag",
        "degraded_routes_total",
    ):
        assert metric_name in body
    assert "agent_id=" not in body
    assert "post_id=" not in body


async def test_probe_helpers_handle_missing_or_failing_clients() -> None:
    class _BrokenEngine:
        def connect(self) -> object:
            raise ConnectionError("db unreachable")

    class _BrokenRedis:
        async def ping(self) -> bool:
            raise ConnectionError("redis unreachable")

    assert await check_postgres(None) is False
    assert await check_redis(None) is False
    assert await check_postgres(cast(AsyncEngine, _BrokenEngine())) is False
    assert await check_redis(cast(RedisPingClient, _BrokenRedis())) is False


def test_settings_loads_without_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = _IsolatedSettings()

    assert settings.ADMIN_API_KEY is None
    assert settings.SECRET_ENCRYPTION_KEY is None
    assert settings.GEMINI_API_KEY is None
    assert settings.OPENAI_API_KEY is None
    assert settings.LOG_LEVEL == "DEBUG"
    assert settings.EMBEDDING_DIM == 384
