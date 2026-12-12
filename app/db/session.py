"""Async SQLAlchemy engine and session helpers.

Spec section 4 | Phase 1
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings


def create_engine_from_settings(settings: Settings | None = None) -> AsyncEngine:
    """Create a configured async SQLAlchemy engine."""
    resolved_settings = settings or get_settings()
    return create_async_engine(
        resolved_settings.DATABASE_URL,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the given engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


@lru_cache
def get_engine() -> AsyncEngine:
    """Return the cached default async engine."""
    return create_engine_from_settings()


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the cached default async session factory."""
    return create_session_factory(get_engine())


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """Yield an async database session for request-scoped dependencies."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession] | None = None,
) -> AsyncIterator[AsyncSession]:
    """Context manager yielding an async session with rollback on exception."""
    resolved_factory = factory or get_session_factory()
    async with resolved_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    """Dispose the cached default engine and clear session caches."""
    if get_engine.cache_info().currsize > 0:
        engine = get_engine()
        await engine.dispose()
    get_session_factory.cache_clear()
    get_engine.cache_clear()
