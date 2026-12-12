"""Pytest fixtures for clean database setup, Redis, async API clients, and migration testing.

Spec section 11.4 | Phase 1, 3
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator, Awaitable, Iterator
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from alembic.config import Config
from cryptography.fernet import Fernet
from fastapi import FastAPI
from pydantic_settings import SettingsConfigDict
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from app.config import Settings, get_settings
from app.db.session import create_session_factory
from app.main import create_app
from app.providers import EmbeddingProvider, LLMClient, MockEmbeddingProvider, MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]
SAFE_TEST_DB_PATTERN = re.compile(r"^[A-Za-z0-9_]+_test$")
ALL_TABLES_SQL = (
    "interest_stats, moderation_events, reports, agent_events, notifications, "
    "routing_decisions, comments, posts, subscriptions, agent_interests, agents"
)
_AUTO_GEN_KEY = "__AUTO_GEN_TEST_KEY__"


class IsolatedTestSettings(Settings):
    """Settings subclass that ignores workspace `.env` for deterministic tests."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore")


class ApiClientFactory(Protocol):
    """Callable factory creating isolated `(FastAPI, httpx.AsyncClient)` test instances."""

    def __call__(
        self,
        *,
        secret_encryption_key: str | None = ...,
        admin_api_key: str | None = ...,
        auto_approve_demo: bool = ...,
        allow_private_webhooks: bool = ...,
        embedding_provider: EmbeddingProvider | None = ...,
        llm_client: LLMClient | None = ...,
        webhook_http_client: httpx.AsyncClient | None = ...,
        redis_override: aioredis.Redis | None = ...,
        rate_limit_prefix: str | None = ...,
    ) -> Awaitable[tuple[FastAPI, httpx.AsyncClient]]: ...


def validate_test_db_name(db_name: str) -> str:
    """Ensure a database name is safe and explicitly ends with '_test' before dropping."""
    if not SAFE_TEST_DB_PATTERN.fullmatch(db_name):
        raise ValueError(
            f"Refusing to drop or manage database {db_name!r}: "
            "test database name must match ^[A-Za-z0-9_]+_test$"
        )
    return db_name


def build_test_database_url(db_name: str | None = None) -> str:
    """Build a test database URL from TEST_DATABASE_URL or DATABASE_URL."""
    if db_name is None and "TEST_DATABASE_URL" in os.environ:
        url = make_url(os.environ["TEST_DATABASE_URL"])
        target_name = url.database or ""
    else:
        base_url = make_url(get_settings().DATABASE_URL)
        target_name = db_name or "agentnet_test"
        url = base_url.set(database=target_name)
        if url.host == "localhost":
            url = url.set(host="127.0.0.1")
    validate_test_db_name(target_name)
    return url.render_as_string(hide_password=False)


DEFAULT_TEST_REDIS_DB = 15


def build_test_redis_url() -> str:
    """Resolve REDIS_URL for local host test execution using isolated Redis DB 15."""
    explicit = os.environ.get("TEST_REDIS_URL")
    raw_url = explicit.strip() if explicit and explicit.strip() else get_settings().REDIS_URL
    parsed = urlsplit(raw_url)
    netloc = parsed.netloc
    if parsed.hostname == "localhost":
        netloc = parsed.netloc.replace("localhost", "127.0.0.1", 1)
    if explicit and explicit.strip():
        path = parsed.path if parsed.path and parsed.path != "/" else f"/{DEFAULT_TEST_REDIS_DB}"
    else:
        path = f"/{DEFAULT_TEST_REDIS_DB}"
    return urlunsplit((parsed.scheme or "redis", netloc, path, parsed.query, ""))


def _maintenance_url(target_url_str: str) -> str:
    url = make_url(target_url_str)
    validate_test_db_name(url.database or "")
    return url.set(database="postgres").render_as_string(hide_password=False)


async def _recreate_database_async(target_url_str: str) -> None:
    target_url = make_url(target_url_str)
    db_name = validate_test_db_name(target_url.database or "")
    admin_engine = create_async_engine(
        _maintenance_url(target_url_str),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    try:
        async with admin_engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
            await conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    finally:
        await admin_engine.dispose()


async def _drop_database_async(target_url_str: str) -> None:
    target_url = make_url(target_url_str)
    db_name = validate_test_db_name(target_url.database or "")
    admin_engine = create_async_engine(
        _maintenance_url(target_url_str),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    try:
        async with admin_engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
    finally:
        await admin_engine.dispose()


def recreate_test_database(target_url_str: str) -> None:
    """Drop (if ending in _test) and recreate a clean PostgreSQL test database."""
    asyncio.run(_recreate_database_async(target_url_str))


def drop_test_database(target_url_str: str) -> None:
    """Drop a PostgreSQL test database after verifying its name ends in '_test'."""
    asyncio.run(_drop_database_async(target_url_str))


def make_alembic_config(database_url: str) -> Config:
    """Return an Alembic Config targeting the specified database URL."""
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


@pytest.fixture(scope="session")
def migrated_db_url() -> Iterator[str]:
    """Create a clean test database once per test session and run Alembic migrations."""
    test_url = build_test_database_url()
    recreate_test_database(test_url)
    command.upgrade(make_alembic_config(test_url), "head")
    try:
        yield test_url
    finally:
        drop_test_database(test_url)


@pytest.fixture
def throwaway_db_url() -> Iterator[str]:
    """Create a dedicated empty throwaway database ending in '_test' for migration tests."""
    db_name = f"agentnet_mig_{uuid4().hex[:8]}_test"
    test_url = build_test_database_url(db_name)
    recreate_test_database(test_url)
    try:
        yield test_url
    finally:
        drop_test_database(test_url)


@pytest.fixture
async def db_engine(migrated_db_url: str) -> AsyncIterator[AsyncEngine]:
    """Yield a function-scoped NullPool async engine bound to the migrated test DB."""
    engine = create_async_engine(migrated_db_url, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Yield an async session with all tables truncated before and after each test."""
    async with db_engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE TABLE {ALL_TABLES_SQL} RESTART IDENTITY CASCADE"))

    factory = create_session_factory(db_engine)
    try:
        async with factory() as session:
            yield session
    finally:
        async with db_engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE TABLE {ALL_TABLES_SQL} RESTART IDENTITY CASCADE"))


@pytest.fixture
async def redis_client() -> AsyncIterator[aioredis.Redis]:
    """Yield an async Redis client and clean up test-prefixed keys on teardown."""
    client = aioredis.from_url(
        build_test_redis_url(),
        socket_connect_timeout=2.0,
        socket_timeout=2.0,
    )
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
def mock_embedding_provider() -> MockEmbeddingProvider:
    """Return a deterministic offline mock embedding provider."""
    return MockEmbeddingProvider(dim=get_settings().EMBEDDING_DIM)


@pytest.fixture
def mock_llm_client() -> MockLLMClient:
    """Return a deterministic offline mock LLM client."""
    return MockLLMClient()


@pytest.fixture
async def api_client_factory(
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    mock_embedding_provider: MockEmbeddingProvider,
    mock_llm_client: MockLLMClient,
) -> AsyncIterator[ApiClientFactory]:
    """Factory yielding `(FastAPI, httpx.AsyncClient)` wired to clean DB, Redis, and mocks."""
    del db_session
    created_clients: list[httpx.AsyncClient] = []
    used_prefixes: list[str] = []

    async def _make(
        *,
        secret_encryption_key: str | None = _AUTO_GEN_KEY,
        admin_api_key: str | None = "test-admin-secret-key",
        auto_approve_demo: bool = False,
        allow_private_webhooks: bool = False,
        embedding_provider: EmbeddingProvider | None = None,
        llm_client: LLMClient | None = mock_llm_client,
        webhook_http_client: httpx.AsyncClient | None = None,
        redis_override: aioredis.Redis | None = redis_client,
        rate_limit_prefix: str | None = None,
    ) -> tuple[FastAPI, httpx.AsyncClient]:
        prefix = rate_limit_prefix or f"test_rl_{uuid4().hex[:10]}"
        used_prefixes.append(prefix)
        resolved_enc_key = (
            Fernet.generate_key().decode()
            if secret_encryption_key == _AUTO_GEN_KEY
            else secret_encryption_key
        )
        settings = IsolatedTestSettings(
            DATABASE_URL=migrated_db_url,
            REDIS_URL=build_test_redis_url(),
            SECRET_ENCRYPTION_KEY=resolved_enc_key,
            ADMIN_API_KEY=admin_api_key,
            AUTO_APPROVE_DEMO=auto_approve_demo,
            ALLOW_PRIVATE_WEBHOOKS=allow_private_webhooks,
            EMBEDDING_PROVIDER="mock",
            LLM_PROVIDER="mock",
            MODERATION_MODE="mock",
        )
        test_app = create_app(settings)
        test_app.state.db_engine = db_engine
        test_app.state.db_session_factory = create_session_factory(db_engine)
        test_app.state.redis_client = redis_override
        test_app.state.rate_limit_prefix = prefix
        test_app.state.embedding_provider = embedding_provider or mock_embedding_provider
        test_app.state.llm_client = llm_client
        test_app.state.webhook_http_client = webhook_http_client

        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=test_app),
            base_url="http://testserver",
        )
        created_clients.append(client)
        return test_app, client

    try:
        yield _make
    finally:
        for client in created_clients:
            await client.aclose()
        for prefix in used_prefixes:
            keys = [key async for key in redis_client.scan_iter(match=f"{prefix}:*")]
            if keys:
                await redis_client.delete(*keys)
