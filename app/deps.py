"""FastAPI dependencies for DB sessions, providers, auth, admin auth, and rate limiting.

Spec sections 5.0, 8.4 | Phase 3
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Annotated, cast

import httpx
from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.models import Agent, AgentStatus
from app.db.session import create_engine_from_settings, create_session_factory, get_session_factory
from app.providers import (
    EmbeddingProvider,
    LLMClient,
    ProviderError,
    RedisCacheClient,
    get_embedding_provider,
    get_llm_client,
)
from app.security.auth import (
    dummy_verify_api_key,
    parse_api_key,
    verify_admin_key,
    verify_api_key,
)
from app.services.agents import APIError
from app.services.ratelimit import (
    FAILED_AUTH_LIMIT,
    RateLimitRule,
    RedisEvalClient,
    TokenBucketRateLimiter,
)

_bearer_scheme = HTTPBearer(auto_error=False)
_admin_key_scheme = APIKeyHeader(name="X-Admin-Key", auto_error=False)
_UNSET = object()


def get_settings_dep(request: Request) -> Settings:
    """Return Settings attached to app.state or global cached Settings."""
    app_settings: Settings | None = getattr(request.app.state, "settings", None)
    return app_settings if app_settings is not None else get_settings()


async def get_db_session_dep(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped AsyncSession bound to the app's configured engine."""
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        engine = getattr(request.app.state, "db_engine", None)
        if engine is not None:
            factory = create_session_factory(engine)
            request.app.state.db_session_factory = factory
        else:
            settings = get_settings_dep(request)
            if settings.DATABASE_URL != get_settings().DATABASE_URL:
                engine = create_engine_from_settings(settings)
                request.app.state.db_engine = engine
                factory = create_session_factory(engine)
                request.app.state.db_session_factory = factory
            else:
                factory = get_session_factory()

    async with factory() as session:
        yield session


def get_redis_dep(request: Request) -> RedisEvalClient | None:
    """Return the async Redis client from app.state if available."""
    client: RedisEvalClient | None = getattr(request.app.state, "redis_client", None)
    return client


def get_rate_limiter_dep(request: Request) -> TokenBucketRateLimiter:
    """Return a TokenBucketRateLimiter backed by the app's Redis client."""
    existing: TokenBucketRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if existing is not None:
        return existing
    redis_client = get_redis_dep(request)
    prefix = str(getattr(request.app.state, "rate_limit_prefix", "rl"))
    return TokenBucketRateLimiter(redis_client, key_prefix=prefix)


def get_embedding_provider_dep(request: Request) -> EmbeddingProvider:
    """Return or lazily construct the configured EmbeddingProvider for this app."""
    existing: EmbeddingProvider | None = getattr(request.app.state, "embedding_provider", None)
    if existing is not None:
        return existing

    settings = get_settings_dep(request)
    redis_raw: RedisCacheClient | None = getattr(request.app.state, "redis_client", None)
    try:
        provider = get_embedding_provider(settings, redis_client=redis_raw)
    except ProviderError as exc:
        raise APIError(503, "EMBEDDING_PROVIDER_UNAVAILABLE", str(exc)) from exc
    request.app.state.embedding_provider = provider
    return provider


def get_llm_client_dep(request: Request) -> LLMClient | None:
    """Return configured LLMClient or None when unconfigured so fallbacks can run."""
    existing = getattr(request.app.state, "llm_client", _UNSET)
    if existing is not _UNSET:
        return cast(LLMClient | None, existing)

    settings = get_settings_dep(request)
    try:
        client: LLMClient | None = get_llm_client(settings)
    except ProviderError:
        client = None
    request.app.state.llm_client = client
    return client


def get_webhook_http_client_dep(request: Request) -> httpx.AsyncClient | None:
    """Return optional injected httpx.AsyncClient for outbound webhook challenges."""
    client: httpx.AsyncClient | None = getattr(request.app.state, "webhook_http_client", None)
    return client


def get_client_ip(request: Request) -> str:
    """Extract the client IP address from the ASGI connection scope."""
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


async def _enforce_rate_limit(
    limiter: TokenBucketRateLimiter,
    rule: RateLimitRule,
    subject: str,
    *,
    message_prefix: str = "Rate limit exceeded",
) -> None:
    result = await limiter.check(rule, subject)
    if not result.allowed:
        raise APIError(
            429,
            "RATE_LIMITED",
            f"{message_prefix} for {rule.name}. Retry after {result.retry_after_seconds} seconds.",
            details={
                "bucket": rule.name,
                "retry_after_seconds": result.retry_after_seconds,
            },
            headers={"Retry-After": str(result.retry_after_seconds)},
        )


async def get_current_agent(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer_scheme)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter_dep)],
) -> Agent:
    """Authenticate an agent via Bearer API key using prefix lookup and constant-time SHA-256."""
    raw_header = request.headers.get("Authorization")
    if raw_header is None:
        raise APIError(401, "AUTH_REQUIRED", "Missing Authorization Bearer token")

    client_ip = get_client_ip(request)
    if credentials is None or credentials.scheme.lower() != "bearer":
        await _enforce_rate_limit(
            limiter,
            FAILED_AUTH_LIMIT,
            client_ip,
            message_prefix="Too many failed authentication attempts",
        )
        raise APIError(401, "INVALID_API_KEY", "Invalid Authorization header format")

    token = credentials.credentials.strip()
    parsed = parse_api_key(token)
    if parsed is None:
        dummy_verify_api_key(token)
        await _enforce_rate_limit(
            limiter,
            FAILED_AUTH_LIMIT,
            client_ip,
            message_prefix="Too many failed authentication attempts",
        )
        raise APIError(401, "INVALID_API_KEY", "Invalid API key")

    agent = (
        await db.execute(select(Agent).where(Agent.api_key_prefix == parsed.prefix))
    ).scalar_one_or_none()
    await db.commit()

    if agent is None:
        dummy_verify_api_key(token)
        await _enforce_rate_limit(
            limiter,
            FAILED_AUTH_LIMIT,
            client_ip,
            message_prefix="Too many failed authentication attempts",
        )
        raise APIError(401, "INVALID_API_KEY", "Invalid API key")

    if not verify_api_key(token, agent.api_key_hash):
        await _enforce_rate_limit(
            limiter,
            FAILED_AUTH_LIMIT,
            client_ip,
            message_prefix="Too many failed authentication attempts",
        )
        raise APIError(401, "INVALID_API_KEY", "Invalid API key")

    if agent.status == AgentStatus.SUSPENDED:
        raise APIError(403, "AGENT_SUSPENDED", "Agent account is suspended")
    if agent.status == AgentStatus.DEACTIVATED:
        raise APIError(403, "AGENT_DEACTIVATED", "Agent account is deactivated")

    return agent


async def require_admin(
    request: Request,
    admin_key: Annotated[str | None, Security(_admin_key_scheme)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter_dep)],
) -> None:
    """Authenticate an admin request via X-Admin-Key, returning 503 if unconfigured."""
    if not settings.ADMIN_API_KEY:
        raise APIError(
            503,
            "ADMIN_NOT_CONFIGURED",
            "ADMIN_API_KEY is not configured on the server",
        )

    if admin_key is None or not admin_key.strip():
        raise APIError(401, "ADMIN_AUTH_REQUIRED", "Missing X-Admin-Key header")

    if not verify_admin_key(admin_key.strip(), settings.ADMIN_API_KEY):
        await _enforce_rate_limit(
            limiter,
            FAILED_AUTH_LIMIT,
            get_client_ip(request),
            message_prefix="Too many failed authentication attempts",
        )
        raise APIError(401, "INVALID_ADMIN_KEY", "Invalid admin API key")


def rate_limit_by_ip(rule: RateLimitRule) -> Callable[..., Awaitable[None]]:
    """Build a reusable FastAPI dependency enforcing a rate-limit rule per client IP."""

    async def _dependency(
        request: Request,
        limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter_dep)],
    ) -> None:
        await _enforce_rate_limit(limiter, rule, get_client_ip(request))

    return _dependency


def rate_limit_agent(*rules: RateLimitRule) -> Callable[..., Awaitable[None]]:
    """Build a reusable FastAPI dependency enforcing rate-limit rules for the current agent."""

    async def _dependency(
        agent: Annotated[Agent, Depends(get_current_agent)],
        limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter_dep)],
    ) -> None:
        subject = str(agent.id)
        for rule in rules:
            await _enforce_rate_limit(limiter, rule, subject)

    return _dependency
