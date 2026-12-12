"""Offline unit tests for Phase 7 HMAC signing, SSRF pinning, backoff, and circuit breaker."""

from __future__ import annotations

import asyncio
import ipaddress
import time
from typing import Any
from uuid import uuid4

import httpx
import pytest

from app.security.ssrf import (
    IPAddress,
    SSRFValidationError,
    resolve_and_pin_webhook_url,
    send_pinned_webhook,
)
from app.workers.delivery import (
    RETRY_BACKOFF_SECONDS,
    CircuitBreakerStore,
    HostConcurrencyLimiter,
    compute_retry_delay_seconds,
)
from sdk.agentnet_client.signing import (
    DeliveryDedupeCache,
    InvalidSignature,
    sign_payload,
    verify_signature,
)


class _FakeRedisCircuit:
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, name: str) -> str | None:
        return self._store.get(name)

    async def set(
        self,
        name: str,
        value: str,
        *,
        ex: int | None = None,
        nx: bool = False,
    ) -> bool:
        del ex
        if nx and name in self._store:
            return False
        self._store[name] = value
        return True

    async def incr(self, name: str) -> int:
        val = int(self._store.get(name, "0")) + 1
        self._store[name] = str(val)
        return val

    async def expire(self, name: str, time: int) -> bool:
        del name, time
        return True

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self._store:
                del self._store[name]
                removed += 1
        return removed


def test_sdk_sign_verify_and_dedupe_cache() -> None:
    secret = "whsec_sdk_unit_secret"
    raw_body = b'{"type":"post.routed","notification_id":"notif-1"}'
    headers = sign_payload(secret, raw_body, delivery_id="dlv_123", timestamp=1_700_000_000)

    assert set(headers.keys()) == {
        "X-AgentNet-Timestamp",
        "X-AgentNet-Signature",
        "X-AgentNet-Delivery",
    }
    assert verify_signature(secret, headers, raw_body, now=1_700_000_100) == "dlv_123"

    # Case-insensitive header lookup
    lower_headers = {k.lower(): v for k, v in headers.items()}
    assert verify_signature(secret, lower_headers, raw_body, now=1_700_000_100) == "dlv_123"

    # Stale timestamp rejected
    with pytest.raises(InvalidSignature, match="stale timestamp"):
        verify_signature(secret, headers, raw_body, max_age=300, now=1_700_000_301)

    # Bad signature rejected (including whitespace/re-serialization mismatch)
    bad_sig = {**headers, "X-AgentNet-Signature": "v1=" + ("a" * 64)}
    with pytest.raises(InvalidSignature, match="bad signature"):
        verify_signature(secret, bad_sig, raw_body, now=1_700_000_100)

    with pytest.raises(InvalidSignature, match="bad signature"):
        verify_signature(secret, headers, b'{"type": "post.routed"}', now=1_700_000_100)

    # Delivery ID deduplication (24h TTL)
    dedupe = DeliveryDedupeCache(ttl_seconds=86_400)
    assert dedupe.seen_or_record("dlv_123", now=1000.0) is False
    assert dedupe.seen_or_record("dlv_123", now=2000.0) is True
    assert dedupe.seen_or_record("dlv_123", now=1000.0 + 86_401.0) is False


async def test_ssrf_pinning_resolves_validates_and_pins_host_and_sni() -> None:
    async def _public_resolver(_host: str, _port: int) -> list[IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    target = await resolve_and_pin_webhook_url(
        "https://agent.phonepe.com:8443/v1/events?src=net",
        allow_private=False,
        resolver=_public_resolver,
    )
    assert target.pinned_url == "https://93.184.216.34:8443/v1/events?src=net"
    assert target.host_header == "agent.phonepe.com:8443"
    assert target.sni_hostname == "agent.phonepe.com"
    assert target.pinned_ip == "93.184.216.34"

    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        resp = await send_pinned_webhook(
            "https://agent.phonepe.com:8443/v1/events?src=net",
            content=b'{"ok":true}',
            headers={"Content-Type": "application/json"},
            timeout=httpx.Timeout(5.0, connect=2.0),
            allow_private=False,
            resolver=_public_resolver,
            http_client=client,
        )
    assert resp.status_code == 200
    assert len(captured) == 1
    assert str(captured[0].url) == "https://93.184.216.34:8443/v1/events?src=net"
    assert captured[0].headers["Host"] == "agent.phonepe.com:8443"
    assert captured[0].extensions.get("sni_hostname") == "agent.phonepe.com"


async def test_ssrf_pinning_blocks_private_dns_and_rebinding_without_http_call() -> None:
    calls = 0

    async def _rebinding_resolver(_host: str, _port: int) -> list[IPAddress]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [ipaddress.ip_address("93.184.216.34")]
        return [ipaddress.ip_address("10.0.0.8")]

    async def _mixed_private_resolver(_host: str, _port: int) -> list[IPAddress]:
        return [ipaddress.ip_address("93.184.216.34"), ipaddress.ip_address("127.0.0.1")]

    sent_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        # First resolution succeeds (e.g. registration)
        ok = await send_pinned_webhook(
            "https://rebind.example.com/hook",
            content=b"{}",
            headers={"Content-Type": "application/json"},
            timeout=httpx.Timeout(5.0, connect=2.0),
            allow_private=False,
            resolver=_rebinding_resolver,
            http_client=client,
        )
        assert ok.status_code == 200
        assert len(sent_requests) == 1

        # Second resolution rebinds to private IP -> rejected before any HTTP call
        with pytest.raises(SSRFValidationError, match="blocked private"):
            await send_pinned_webhook(
                "https://rebind.example.com/hook",
                content=b"{}",
                headers={"Content-Type": "application/json"},
                timeout=httpx.Timeout(5.0, connect=2.0),
                allow_private=False,
                resolver=_rebinding_resolver,
                http_client=client,
            )
        assert len(sent_requests) == 1

        # Mixed public + loopback DNS answer is also blocked
        with pytest.raises(SSRFValidationError, match="blocked private"):
            await send_pinned_webhook(
                "https://dual.example.com/hook",
                content=b"{}",
                headers={"Content-Type": "application/json"},
                timeout=httpx.Timeout(5.0, connect=2.0),
                allow_private=False,
                resolver=_mixed_private_resolver,
                http_client=client,
            )
        assert len(sent_requests) == 1


def test_exponential_backoff_with_jitter_bounds() -> None:
    for attempt, expected_base in enumerate(RETRY_BACKOFF_SECONDS, start=1):
        low = compute_retry_delay_seconds(attempt, jitter_ratio=0.2, rng=lambda lo, _hi: lo)
        high = compute_retry_delay_seconds(attempt, jitter_ratio=0.2, rng=lambda _lo, hi: hi)
        assert low == pytest.approx(expected_base * 0.8)
        assert high == pytest.approx(expected_base * 1.2)


async def test_circuit_breaker_opens_after_five_failures_and_probes_after_cooldown() -> None:
    redis_mock: Any = _FakeRedisCircuit()
    cb = CircuitBreakerStore(
        redis_mock,
        failure_threshold=5,
        open_seconds=300,
        probe_lock_seconds=30,
    )
    agent_id = uuid4()
    t0 = time.time()

    for idx in range(4):
        opened = await cb.record_failure(agent_id, now=t0 + idx)
        assert opened is False
        assert (await cb.check_access(agent_id, now=t0 + idx)).allowed is True

    opened = await cb.record_failure(agent_id, now=t0 + 5)
    assert opened is True

    blocked = await cb.check_access(agent_id, now=t0 + 60)
    assert blocked.allowed is False

    # After 5 min cooldown, one probe is allowed and concurrent second call is deferred
    probe = await cb.check_access(agent_id, now=t0 + 306)
    assert probe.allowed is True
    assert probe.is_probe is True

    concurrent_while_probing = await cb.check_access(agent_id, now=t0 + 307)
    assert concurrent_while_probing.allowed is False

    # Failed probe re-opens circuit; successful probe closes it
    assert await cb.record_failure(agent_id, is_probe=True, now=t0 + 308) is True
    assert (await cb.check_access(agent_id, now=t0 + 320)).allowed is False

    probe2 = await cb.check_access(agent_id, now=t0 + 610)
    assert probe2.allowed is True
    assert probe2.is_probe is True
    await cb.record_success(agent_id)
    assert (await cb.check_access(agent_id, now=t0 + 611)).allowed is True


async def test_per_host_concurrency_limiter_caps_in_flight_calls() -> None:
    limiter = HostConcurrencyLimiter(max_per_host=2, max_global=10)
    active = 0
    peak = 0

    async def _worker() -> None:
        nonlocal active, peak
        async with limiter.acquire("https://agent.phonepe.com/hook"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1

    await asyncio.gather(*(_worker() for _ in range(6)))
    assert peak == 2
