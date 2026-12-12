"""Offline unit tests for token-bucket rate limiting and fail-open/fail-closed policies."""

from __future__ import annotations

import math
from typing import Any

from app.services.ratelimit import (
    FAILED_AUTH_LIMIT,
    GENERAL_API_LIMIT,
    REGISTRATION_LIMIT,
    RateLimitRule,
    TokenBucketRateLimiter,
)


class _FakeClock:
    def __init__(self, start_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance_seconds(self, seconds: float) -> None:
        self.now_ms += int(seconds * 1000)


class _InMemoryLuaRedis:
    """Offline Python equivalent of the Redis token-bucket Lua script for unit testing."""

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}

    async def eval(self, _script: str, numkeys: int, *keys_and_args: Any) -> list[int]:
        assert numkeys == 1
        key = str(keys_and_args[0])
        capacity = float(keys_and_args[1])
        refill_per_ms = float(keys_and_args[2])
        now_ms = float(keys_and_args[3])
        cost = float(keys_and_args[4])

        entry = self.hashes.get(key)
        if entry is None:
            tokens = capacity
        else:
            elapsed = max(0.0, now_ms - float(entry["ts"]))
            tokens = min(capacity, float(entry["tokens"]) + elapsed * refill_per_ms)

        if tokens >= cost:
            tokens -= cost
            self.hashes[key] = {"tokens": str(tokens), "ts": str(now_ms)}
            return [1, int(math.floor(tokens)), 0]

        needed = cost - tokens
        retry_after = max(1, int(math.ceil(needed / (refill_per_ms * 1000.0))))
        self.hashes[key] = {"tokens": str(tokens), "ts": str(now_ms)}
        return [0, 0, retry_after]


class _BrokenRedis:
    async def eval(self, _script: str, _numkeys: int, *_keys_and_args: Any) -> list[int]:
        raise ConnectionError("redis connection refused")


async def test_token_bucket_exhaustion_refill_and_isolation() -> None:
    clock = _FakeClock()
    fake_redis = _InMemoryLuaRedis()
    limiter = TokenBucketRateLimiter(fake_redis, key_prefix="unit", clock_ms=clock)
    rule = RateLimitRule(name="burst", capacity=3, window_seconds=30)

    assert (await limiter.check(rule, "ip-1")).allowed is True
    assert (await limiter.check(rule, "ip-1")).remaining == 1
    third = await limiter.check(rule, "ip-1")
    assert third.allowed is True
    assert third.remaining == 0

    blocked = await limiter.check(rule, "ip-1")
    assert blocked.allowed is False
    assert blocked.retry_after_seconds == 10

    # Other subject has independent bucket
    assert (await limiter.check(rule, "ip-2")).allowed is True

    # Advancing clock by 10s refills 1 token (3 tokens / 30s = 0.1/s)
    clock.advance_seconds(10)
    refilled = await limiter.check(rule, "ip-1")
    assert refilled.allowed is True
    assert refilled.remaining == 0


async def test_rate_limiter_fails_open_except_failed_auth_fails_closed() -> None:
    broken_limiter = TokenBucketRateLimiter(_BrokenRedis(), key_prefix="unit")
    missing_limiter = TokenBucketRateLimiter(None, key_prefix="unit")

    for limiter in (broken_limiter, missing_limiter):
        normal = await limiter.check(GENERAL_API_LIMIT, "agent-1")
        assert normal.allowed is True

        reg = await limiter.check(REGISTRATION_LIMIT, "127.0.0.1")
        assert reg.allowed is True

        failed_auth = await limiter.check(FAILED_AUTH_LIMIT, "127.0.0.1")
        assert failed_auth.allowed is False
        assert failed_auth.retry_after_seconds == FAILED_AUTH_LIMIT.window_seconds
