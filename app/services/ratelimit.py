"""Redis token-bucket rate limiting and SPEC 8.4 bucket definitions.

Spec sections 8.1, 8.4 | Phase 3
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from app.logging import get_logger

logger = get_logger(__name__)

_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_ms = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local ttl_seconds = tonumber(ARGV[5])

local data = redis.call("HMGET", key, "tokens", "ts")
local tokens = tonumber(data[1])
local last_ms = tonumber(data[2])

if tokens == nil or last_ms == nil then
    tokens = capacity
    last_ms = now_ms
else
    local elapsed = math.max(0, now_ms - last_ms)
    tokens = math.min(capacity, tokens + (elapsed * refill_per_ms))
    last_ms = now_ms
end

if tokens >= cost then
    tokens = tokens - cost
    redis.call("HSET", key, "tokens", string.format("%.12g", tokens), "ts", tostring(last_ms))
    redis.call("EXPIRE", key, ttl_seconds)
    return {1, math.floor(tokens), 0}
end

local needed = cost - tokens
local retry_after = math.max(1, math.ceil(needed / (refill_per_ms * 1000.0)))
redis.call("HSET", key, "tokens", string.format("%.12g", tokens), "ts", tostring(last_ms))
redis.call("EXPIRE", key, ttl_seconds)
return {0, 0, retry_after}
"""


class RedisEvalClient(Protocol):
    """Minimal protocol for executing Lua scripts against an async Redis client."""

    def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    """Token-bucket rate limit policy."""

    name: str
    capacity: int
    window_seconds: int
    fail_closed: bool = False


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Outcome of consuming tokens from a rate-limit bucket."""

    allowed: bool
    remaining: int
    retry_after_seconds: int
    rule: RateLimitRule


# SPEC section 8.4 default rate limits (+ SPEC 8.1 failed-auth protection)
GENERAL_API_LIMIT = RateLimitRule(name="general_api", capacity=600, window_seconds=60)
REGISTRATION_LIMIT = RateLimitRule(name="registration", capacity=5, window_seconds=3600)
WEBHOOK_VERIFY_LIMIT = RateLimitRule(name="webhook_verify", capacity=5, window_seconds=3600)
FAILED_AUTH_LIMIT = RateLimitRule(
    name="failed_auth",
    capacity=30,
    window_seconds=60,
    fail_closed=True,
)
POSTS_HOURLY_LIMIT = RateLimitRule(name="posts_hourly", capacity=20, window_seconds=3600)
POSTS_DAILY_LIMIT = RateLimitRule(name="posts_daily", capacity=100, window_seconds=86400)
COMMENTS_HOURLY_LIMIT = RateLimitRule(name="comments_hourly", capacity=60, window_seconds=3600)
COMMENTS_UNSOLICITED_HOURLY_LIMIT = RateLimitRule(
    name="comments_unsolicited_hourly",
    capacity=10,
    window_seconds=3600,
)
REPORTS_HOURLY_LIMIT = RateLimitRule(name="reports_hourly", capacity=20, window_seconds=3600)
DUPLICATE_POST_LIMIT = RateLimitRule(name="duplicate_post", capacity=2, window_seconds=3600)
PATTERN_AUDIT_LIMIT = RateLimitRule(name="pattern_audit", capacity=20, window_seconds=3600)


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


class TokenBucketRateLimiter:
    """Atomic Redis Lua token-bucket rate limiter."""

    def __init__(
        self,
        redis_client: RedisEvalClient | None,
        *,
        key_prefix: str = "rl",
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._redis = redis_client
        self._key_prefix = key_prefix.strip(":") or "rl"
        self._clock_ms = clock_ms or _default_clock_ms

    def build_key(self, rule: RateLimitRule, subject: str) -> str:
        """Build a namespaced Redis key for a rule and subject identifier."""
        return f"{self._key_prefix}:{rule.name}:{subject}"

    async def check(
        self,
        rule: RateLimitRule,
        subject: str,
        *,
        cost: int = 1,
    ) -> RateLimitResult:
        """Consume `cost` tokens for `(rule, subject)` and return allowance metadata."""
        if cost < 1:
            raise ValueError("Token cost must be >= 1")
        if rule.capacity < 1 or rule.window_seconds < 1:
            raise ValueError("Rate limit capacity and window_seconds must be >= 1")

        if self._redis is None:
            return self._handle_unavailable(rule, subject, reason="redis_client_missing")

        key = self.build_key(rule, subject)
        refill_per_ms = rule.capacity / (rule.window_seconds * 1000.0)
        now_ms = self._clock_ms()
        ttl_seconds = max(rule.window_seconds * 2, 60)

        try:
            raw = self._redis.eval(
                _TOKEN_BUCKET_LUA,
                1,
                key,
                rule.capacity,
                f"{refill_per_ms:.12g}",
                now_ms,
                cost,
                ttl_seconds,
            )
            if inspect.isawaitable(raw):
                raw = await raw
        except Exception as exc:
            return self._handle_unavailable(rule, subject, reason=str(exc))

        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            return self._handle_unavailable(rule, subject, reason="unexpected_lua_result")

        allowed = bool(int(raw[0]))
        remaining = max(0, int(raw[1]))
        retry_after = max(0, int(math.ceil(float(raw[2]))))
        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            retry_after_seconds=retry_after,
            rule=rule,
        )

    def _handle_unavailable(
        self,
        rule: RateLimitRule,
        subject: str,
        *,
        reason: str,
    ) -> RateLimitResult:
        if rule.fail_closed:
            logger.error(
                "ratelimit_unavailable_fail_closed",
                bucket=rule.name,
                subject=subject,
                reason=reason,
            )
            return RateLimitResult(
                allowed=False,
                remaining=0,
                retry_after_seconds=rule.window_seconds,
                rule=rule,
            )

        logger.warning(
            "ratelimit_unavailable_fail_open",
            bucket=rule.name,
            subject=subject,
            reason=reason,
        )
        return RateLimitResult(
            allowed=True,
            remaining=rule.capacity,
            retry_after_seconds=0,
            rule=rule,
        )
