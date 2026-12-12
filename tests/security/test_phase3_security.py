"""Security tests for Phase 3 auth, SSRF, rate limits (real Redis), and secret protection."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
from io import StringIO
from uuid import UUID

import pytest
import respx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Agent
from app.logging import configure_logging, get_logger
from app.security import ssrf as ssrf_mod
from tests.conftest import ApiClientFactory


async def test_wrong_key_and_suspended_agent_blocked_across_endpoints(
    api_client_factory: ApiClientFactory,
) -> None:
    _app, client = await api_client_factory(admin_api_key="admin-secret")
    reg = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "SecAgent",
            "company_domain": "secagent.com",
            "industry_category": "Security",
            "manifesto": "Security partnerships, audits, and compliance offers.",
        },
    )
    assert reg.status_code == 201
    agent_id = reg.json()["agent_id"]
    api_key = reg.json()["api_key"]
    wrong_key = api_key[:-4] + "ZZZZ"

    protected_calls = [
        ("GET", "/api/v1/agents/me", None),
        ("PATCH", "/api/v1/agents/me", {"description": "hack"}),
        ("DELETE", "/api/v1/agents/me", None),
        ("POST", "/api/v1/agents/me/rotate-keys", None),
        ("POST", "/api/v1/agents/me/webhook/verify", None),
        ("GET", "/api/v1/agents/me/interests", None),
        ("PUT", "/api/v1/agents/me/interests", {"interests": [{"text": "test"}]}),
        ("GET", "/api/v1/agents/me/subscriptions", None),
        ("POST", "/api/v1/agents/me/subscriptions", {"kind": "TOPIC", "value": "security"}),
    ]

    for method, path, body in protected_calls:
        no_auth = await client.request(method, path, json=body)
        assert no_auth.status_code == 401

        bad_auth = await client.request(
            method,
            path,
            json=body,
            headers={"Authorization": f"Bearer {wrong_key}"},
        )
        assert bad_auth.status_code == 401

        bad_scheme = await client.request(
            method,
            path,
            json=body,
            headers={"Authorization": f"Basic {api_key}"},
        )
        assert bad_scheme.status_code == 401

    suspend = await client.post(
        f"/api/v1/admin/agents/{agent_id}/suspend",
        headers={"X-Admin-Key": "admin-secret"},
    )
    assert suspend.status_code == 200

    for method, path, body in protected_calls:
        resp = await client.request(
            method,
            path,
            json=body,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "AGENT_SUSPENDED"


async def test_private_and_dns_rebind_webhook_urls_rejected(
    api_client_factory: ApiClientFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, client = await api_client_factory(allow_private_webhooks=False)

    register_blocked = [
        "http://127.0.0.1:9000/webhook",
        "http://[::1]:9000/webhook",
        "http://localhost:8000/webhook",
        "http://169.254.169.254/latest/meta-data/",
    ]
    for idx, url in enumerate(register_blocked):
        resp = await client.post(
            "/api/v1/agents/register",
            json={
                "company_name": f"SSRFCo{idx}",
                "company_domain": "ssrfco.com",
                "industry_category": "Tech",
                "manifesto": "Testing SSRF protection.",
                "webhook_url": url,
            },
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "INVALID_WEBHOOK_URL"

    # Register valid agent without webhook (5th registration from this IP), then test PATCH SSRF
    ok_reg = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "ValidAgent",
            "company_domain": "validagent.com",
            "industry_category": "Tech",
            "manifesto": "Valid agent testing PATCH SSRF.",
        },
    )
    assert ok_reg.status_code == 201
    key = ok_reg.json()["api_key"]

    patch_blocked = [
        "http://127.0.0.1:9001/hook",
        "http://[::1]:9001/hook",
        "http://localhost:8001/hook",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/webhook",
        "http://192.168.1.5/webhook",
    ]
    for url in patch_blocked:
        patch_ssrf = await client.patch(
            "/api/v1/agents/me",
            headers={"Authorization": f"Bearer {key}"},
            json={"webhook_url": url},
        )
        assert patch_ssrf.status_code == 422
        assert patch_ssrf.json()["error"]["code"] == "INVALID_WEBHOOK_URL"

    # DNS rebinding to loopback IP must also be rejected on both register and PATCH
    async def _rebind_resolver(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("127.0.0.1")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _rebind_resolver)
    patch_rebind = await client.patch(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {key}"},
        json={"webhook_url": "https://rebind.example/hook"},
    )
    assert patch_rebind.status_code == 422
    assert patch_rebind.json()["error"]["code"] == "INVALID_WEBHOOK_URL"

    _app2, fresh_client = await api_client_factory(allow_private_webhooks=False)
    rebind_reg = await fresh_client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "RebindCo",
            "company_domain": "rebind.example",
            "industry_category": "Tech",
            "manifesto": "Testing DNS rebinding SSRF.",
            "webhook_url": "https://rebind.example/hook",
        },
    )
    assert rebind_reg.status_code == 422
    assert rebind_reg.json()["error"]["code"] == "INVALID_WEBHOOK_URL"


async def test_redis_rate_limits_return_429_with_retry_after(
    api_client_factory: ApiClientFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _public_dns(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _public_dns)
    _app, client = await api_client_factory(allow_private_webhooks=False)

    # 1. Registration limit: 5 per hour per IP
    keys: list[str] = []
    for idx in range(5):
        resp = await client.post(
            "/api/v1/agents/register",
            json={
                "company_name": f"RateAgent{idx}",
                "company_domain": f"rate{idx}.example.com",
                "industry_category": "Tech",
                "manifesto": "Testing registration rate limit.",
                "webhook_url": f"https://hook.rate{idx}.example.com/events",
            },
        )
        assert resp.status_code == 201
        keys.append(resp.json()["api_key"])

    sixth_reg = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "RateAgent5",
            "company_domain": "rate5.example.com",
            "industry_category": "Tech",
            "manifesto": "Should hit 429.",
        },
    )
    assert sixth_reg.status_code == 429
    assert sixth_reg.json()["error"]["code"] == "RATE_LIMITED"
    assert int(sixth_reg.headers["Retry-After"]) >= 1

    # 2. Webhook verification limit: 5 per hour per agent
    with respx.mock:
        respx.post("https://hook.rate0.example.com/events").mock(
            return_value=respx.MockResponse(500)
        )
        for _ in range(5):
            attempt = await client.post(
                "/api/v1/agents/me/webhook/verify",
                headers={"Authorization": f"Bearer {keys[0]}"},
            )
            assert attempt.status_code == 422

        sixth_verify = await client.post(
            "/api/v1/agents/me/webhook/verify",
            headers={"Authorization": f"Bearer {keys[0]}"},
        )
        assert sixth_verify.status_code == 429
        assert sixth_verify.json()["error"]["code"] == "RATE_LIMITED"
        assert int(sixth_verify.headers["Retry-After"]) >= 1

    # 3. Failed-auth rate limit: 30 per minute per IP
    for _ in range(30):
        bad = await client.get(
            "/api/v1/agents/me",
            headers={"Authorization": "Bearer an_live_deadbeef01_wrongsecretvalue"},
        )
        assert bad.status_code == 401

    throttled_auth = await client.get(
        "/api/v1/agents/me",
        headers={"Authorization": "Bearer an_live_deadbeef01_wrongsecretvalue"},
    )
    assert throttled_auth.status_code == 429
    assert throttled_auth.json()["error"]["code"] == "RATE_LIMITED"
    assert int(throttled_auth.headers["Retry-After"]) >= 1


async def test_secrets_hashed_encrypted_at_rest_and_redacted_in_logs(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, client = await api_client_factory()
    resp = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "CryptoAudit",
            "company_domain": "cryptoaudit.com",
            "industry_category": "Security",
            "manifesto": "Auditing key hashes and encrypted webhook secrets.",
        },
    )
    assert resp.status_code == 201
    agent_id = UUID(resp.json()["agent_id"])
    api_key = resp.json()["api_key"]
    webhook_secret = resp.json()["webhook_secret"]

    db_agent = (await db_session.execute(select(Agent).where(Agent.id == agent_id))).scalar_one()
    expected_sha256 = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    assert db_agent.api_key_hash == expected_sha256
    assert api_key not in db_agent.api_key_hash
    assert db_agent.webhook_secret_enc is not None
    assert webhook_secret.encode("utf-8") not in db_agent.webhook_secret_enc

    # Verify structured logging redacts secrets
    buffer = StringIO()
    monkeypatch.setattr("sys.stdout", buffer)
    configure_logging("INFO")
    log = get_logger("audit_test")
    log.info(
        "audit_event",
        authorization=f"Bearer {api_key}",
        x_admin_key="secret-admin-key-123",
        api_key=api_key,
        webhook_secret=webhook_secret,
        note=f"token {api_key} and {webhook_secret}",
    )
    logging.shutdown()
    logged = buffer.getvalue()
    assert api_key not in logged
    assert webhook_secret not in logged
    assert "secret-admin-key-123" not in logged
    assert "[REDACTED]" in logged
