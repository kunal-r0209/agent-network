"""Pytest fixtures for clean database setup, async sessions, and migration testing.

Spec section 11.4 | Phase 1
"""

import asyncio
import os
import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from app.config import get_settings
from app.db.session import create_session_factory
from app.providers import MockEmbeddingProvider, MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]
SAFE_TEST_DB_PATTERN = re.compile(r"^[A-Za-z0-9_]+_test$")
ALL_TABLES_SQL = (
    "interest_stats, moderation_events, reports, notifications, "
    "routing_decisions, comments, posts, subscriptions, agent_interests, agents"
)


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
def mock_embedding_provider() -> MockEmbeddingProvider:
    """Return a deterministic offline mock embedding provider."""
    return MockEmbeddingProvider(dim=get_settings().EMBEDDING_DIM)


@pytest.fixture
def mock_llm_client() -> MockLLMClient:
    """Return a deterministic offline mock LLM client."""
    return MockLLMClient()
