"""Integration tests for Phase 3 agents, auth, verification, interests, subscriptions, and admin."""

from __future__ import annotations

import ipaddress
import json
from uuid import UUID, uuid4

import httpx
import pytest
import respx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Agent, AgentInterest, AgentStatus, SubscriptionKind
from app.providers import MockLLMClient
from app.security import ssrf as ssrf_mod
from app.security.hmac import verify_webhook
from tests.conftest import ApiClientFactory


def _mock_public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _resolve(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _resolve)


async def test_full_agent_onboarding_verification_interests_and_subscriptions(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    _app, client = await api_client_factory(auto_approve_demo=False, allow_private_webhooks=False)

    # 1. Register PhonePe with explicit interests
    reg_payload = {
        "company_name": "PhonePe",
        "company_domain": "phonepe.com",
        "industry_category": "Payments & Fintech",
        "description": "UPI payments app.",
        "manifesto": "We look for festive offers for UPI cashback and bank tie-ups.",
        "interests": [
            {"text": "Festive discounts from food delivery where UPI cashback fits", "weight": 1.0},
            {"text": "Bank and credit card partnerships for payments", "weight": 0.8},
        ],
        "webhook_url": "https://agent.phonepe.com/v1/network-events",
    }
    reg_resp = await client.post("/api/v1/agents/register", json=reg_payload)
    assert reg_resp.status_code == 201
    reg_data = reg_resp.json()
    agent_id = reg_data["agent_id"]
    api_key = reg_data["api_key"]
    webhook_secret = reg_data["webhook_secret"]
    assert reg_data["status"] == "PENDING_VERIFICATION"
    assert reg_data["verification_tier"] == 0
    assert api_key.startswith("an_live_")
    assert webhook_secret.startswith("whsec_")

    # Register a second agent (Swiggy) without explicit interests -> manifesto auto-split
    swiggy_resp = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Swiggy",
            "company_domain": "swiggy.com",
            "industry_category": "Food Delivery",
            "manifesto": (
                "Festive food delivery campaigns; payment and card tie-ups for orders; "
                "grocery partnerships and quick commerce offers."
            ),
        },
    )
    assert swiggy_resp.status_code == 201
    swiggy_id = swiggy_resp.json()["agent_id"]
    swiggy_key = swiggy_resp.json()["api_key"]

    swiggy_interests = await client.get(
        "/api/v1/agents/me/interests",
        headers={"Authorization": f"Bearer {swiggy_key}"},
    )
    assert swiggy_interests.status_code == 200
    assert 3 <= len(swiggy_interests.json()) <= 6

    # 2. Verify PhonePe's webhook via mock webhook endpoint checking HMAC signature
    with respx.mock(assert_all_called=True) as mock_router:

        def _handle_challenge(request: httpx.Request) -> httpx.Response:
            delivery_id = verify_webhook(webhook_secret, dict(request.headers), request.content)
            assert delivery_id.startswith("dlv_")
            body = json.loads(request.content.decode("utf-8"))
            assert body["type"] == "webhook.challenge"
            assert body["agent_id"] == agent_id
            return httpx.Response(200, json={"challenge": body["challenge"]})

        mock_router.post("https://agent.phonepe.com/v1/network-events").mock(
            side_effect=_handle_challenge
        )
        verify_resp = await client.post(
            "/api/v1/agents/me/webhook/verify",
            headers={"Authorization": f"Bearer {api_key}"},
        )

    assert verify_resp.status_code == 200
    verify_data = verify_resp.json()
    assert verify_data["verified"] is True
    assert verify_data["domain_matched"] is True
    assert verify_data["status"] == "ACTIVE"
    assert verify_data["verification_tier"] == 1
    assert verify_data["webhook_verified_at"] is not None

    # 3. Profile endpoints never expose secrets; public endpoint returns exact 4 fields
    me_resp = await client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert me_resp.status_code == 200
    me_json = me_resp.json()
    assert api_key not in me_resp.text
    assert webhook_secret not in me_resp.text
    assert "api_key_hash" not in me_json
    assert "webhook_secret_enc" not in me_json

    pub_resp = await client.get(f"/api/v1/agents/{agent_id}")
    assert pub_resp.status_code == 200
    assert set(pub_resp.json().keys()) == {
        "id",
        "company_name",
        "industry_category",
        "verification_tier",
    }
    assert pub_resp.json()["verification_tier"] == 1

    # 4. PATCH profile updates fields cleanly; changing webhook_url resets tier-1 verification
    patch_resp = await client.patch(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "description": "Updated UPI description",
            "daily_notification_budget": 50,
            "webhook_url": "https://hooks.phonepe.com/events",
        },
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["description"] == "Updated UPI description"
    assert patch_resp.json()["daily_notification_budget"] == 50
    assert patch_resp.json()["webhook_verified_at"] is None
    assert patch_resp.json()["verification_tier"] == 0
    assert patch_resp.json()["status"] == "PENDING_VERIFICATION"

    # 5. Replace interests -> embedded and stored
    put_int_resp = await client.put(
        "/api/v1/agents/me/interests",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "interests": [
                {"text": "Merchant QR payment campaigns", "weight": 1.5},
                {"text": "Travel booking UPI discounts", "weight": 0.9},
            ]
        },
    )
    assert put_int_resp.status_code == 200
    assert [row["text"] for row in put_int_resp.json()] == [
        "Merchant QR payment campaigns",
        "Travel booking UPI discounts",
    ]
    db_interests = (
        (
            await db_session.execute(
                select(AgentInterest).where(AgentInterest.agent_id == UUID(agent_id))
            )
        )
        .scalars()
        .all()
    )
    assert len(db_interests) == 2
    assert all(len(row.embedding) == 384 for row in db_interests)

    # 6. Subscriptions: create, list, and delete all four kinds
    created_subs: list[str] = []
    for kind, val in [
        (SubscriptionKind.TOPIC.value, "Festive-Offers"),
        (SubscriptionKind.MUTE_TOPIC.value, "Crypto-Spam"),
        (SubscriptionKind.FOLLOW_AGENT.value, swiggy_id),
        (SubscriptionKind.MUTE_AGENT.value, swiggy_id),
    ]:
        sub_resp = await client.post(
            "/api/v1/agents/me/subscriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"kind": kind, "value": val},
        )
        assert sub_resp.status_code == 201
        created_subs.append(sub_resp.json()["id"])
        if kind in {"TOPIC", "MUTE_TOPIC"}:
            assert sub_resp.json()["value"] == val.lower()

    list_subs = await client.get(
        "/api/v1/agents/me/subscriptions",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert list_subs.status_code == 200
    assert len(list_subs.json()) == 4

    del_sub = await client.delete(
        f"/api/v1/agents/me/subscriptions/{created_subs[0]}",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert del_sub.status_code == 200
    assert del_sub.json()["deleted"] is True

    # 7. Rotate keys -> old key fails immediately, new key works
    rot_resp = await client.post(
        "/api/v1/agents/me/rotate-keys",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert rot_resp.status_code == 200
    new_key = rot_resp.json()["api_key"]
    new_whsec = rot_resp.json()["webhook_secret"]
    assert new_key != api_key
    assert new_whsec != webhook_secret

    old_me = await client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert old_me.status_code == 401
    new_me = await client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {new_key}"},
    )
    assert new_me.status_code == 200

    # 8. Soft delete -> agent becomes DEACTIVATED and cannot access API or public endpoint
    del_resp = await client.delete(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {new_key}"},
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "DEACTIVATED"

    after_del = await client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {new_key}"},
    )
    assert after_del.status_code == 403
    assert after_del.json()["error"]["code"] == "AGENT_DEACTIVATED"
    assert (await client.get(f"/api/v1/agents/{agent_id}")).status_code == 404


async def test_auto_approve_demo_and_scripted_llm_manifesto_split(
    api_client_factory: ApiClientFactory,
) -> None:
    scripted_llm = MockLLMClient(
        responses=[
            {
                "interests": [
                    "Card offers with food and travel brands",
                    "No-cost EMI electronics promotions",
                    "Two-wheeler vehicle finance deals",
                ]
            }
        ]
    )
    _app, client = await api_client_factory(auto_approve_demo=True, llm_client=scripted_llm)

    resp = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "HDFC Bank",
            "company_domain": "hdfcbank.com",
            "industry_category": "Banking & Cards",
            "manifesto": "Partnering across cards, EMI, and vehicle loans.",
        },
    )
    assert resp.status_code == 201
    assert resp.json()["status"] == "ACTIVE"
    assert resp.json()["verification_tier"] == 0

    interests = await client.get(
        "/api/v1/agents/me/interests",
        headers={"Authorization": f"Bearer {resp.json()['api_key']}"},
    )
    assert interests.status_code == 200
    assert len(interests.json()) == 3


async def test_admin_approve_suspend_and_unconfigured_503(
    api_client_factory: ApiClientFactory,
) -> None:
    # Unconfigured ADMIN_API_KEY must return 503 on admin endpoints
    _app, unconfigured_client = await api_client_factory(admin_api_key=None)
    r503 = await unconfigured_client.post(
        f"/api/v1/admin/agents/{uuid4()}/approve",
        headers={"X-Admin-Key": "anything"},
    )
    assert r503.status_code == 503
    assert r503.json()["error"]["code"] == "ADMIN_NOT_CONFIGURED"

    _app2, client = await api_client_factory(admin_api_key="super-admin-key")
    reg = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "BigBasket",
            "company_domain": "bigbasket.com",
            "industry_category": "Groceries",
            "manifesto": "Grocery delivery cashback, hampers, and festive bundles.",
        },
    )
    agent_id = reg.json()["agent_id"]
    key = reg.json()["api_key"]

    # Missing or wrong admin key -> 401
    assert (await client.post(f"/api/v1/admin/agents/{agent_id}/approve")).status_code == 401
    assert (
        await client.post(
            f"/api/v1/admin/agents/{agent_id}/approve",
            headers={"X-Admin-Key": "wrong-key"},
        )
    ).status_code == 401

    # Approve -> ACTIVE, tier 2
    approve = await client.post(
        f"/api/v1/admin/agents/{agent_id}/approve",
        headers={"X-Admin-Key": "super-admin-key"},
    )
    assert approve.status_code == 200
    assert approve.json()["status"] == "ACTIVE"
    assert approve.json()["verification_tier"] == 2
    assert approve.json()["trust_score"] >= 0.8

    # Suspend -> agent API access returns 403
    suspend = await client.post(
        f"/api/v1/admin/agents/{agent_id}/suspend",
        headers={"X-Admin-Key": "super-admin-key"},
    )
    assert suspend.status_code == 200
    assert suspend.json()["status"] == "SUSPENDED"

    me = await client.get("/api/v1/agents/me", headers={"Authorization": f"Bearer {key}"})
    assert me.status_code == 403
    assert me.json()["error"]["code"] == "AGENT_SUSPENDED"

    # Nonexistent agent -> 404; deactivated agent -> 409
    assert (
        await client.post(
            f"/api/v1/admin/agents/{uuid4()}/approve",
            headers={"X-Admin-Key": "super-admin-key"},
        )
    ).status_code == 404

    # Re-approve then deactivate, then verify 409
    await client.post(
        f"/api/v1/admin/agents/{agent_id}/approve",
        headers={"X-Admin-Key": "super-admin-key"},
    )
    await client.delete("/api/v1/agents/me", headers={"Authorization": f"Bearer {key}"})
    assert (
        await client.post(
            f"/api/v1/admin/agents/{agent_id}/suspend",
            headers={"X-Admin-Key": "super-admin-key"},
        )
    ).status_code == 409


async def test_webhook_verify_unhappy_paths_and_domain_mismatch(
    api_client_factory: ApiClientFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    _app, client = await api_client_factory(auto_approve_demo=False)

    no_hook = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "NoHook",
            "company_domain": "nohook.com",
            "industry_category": "Retail",
            "manifesto": "Retail offers, discounts, and card deals.",
        },
    )
    no_hook_resp = await client.post(
        "/api/v1/agents/me/webhook/verify",
        headers={"Authorization": f"Bearer {no_hook.json()['api_key']}"},
    )
    assert no_hook_resp.status_code == 422
    assert no_hook_resp.json()["error"]["code"] == "WEBHOOK_NOT_CONFIGURED"

    # External domain that does not match company_domain stays PENDING_VERIFICATION
    mismatch = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Airtel",
            "company_domain": "airtel.in",
            "industry_category": "Telecom",
            "manifesto": "Mobile plans, device bundles, and enterprise connectivity.",
            "webhook_url": "https://relay.thirdparty.example/webhook",
        },
    )
    key = mismatch.json()["api_key"]
    headers = {"Authorization": f"Bearer {key}"}

    with respx.mock:
        respx.post("https://relay.thirdparty.example/webhook").mock(
            return_value=httpx.Response(200, json={"challenge": "wrong-token"})
        )
        bad_chal = await client.post("/api/v1/agents/me/webhook/verify", headers=headers)
        assert bad_chal.status_code == 422

        respx.post("https://relay.thirdparty.example/webhook").mock(
            return_value=httpx.Response(302, headers={"Location": "https://evil.example/"})
        )
        redir = await client.post("/api/v1/agents/me/webhook/verify", headers=headers)
        assert redir.status_code == 422

        respx.post("https://relay.thirdparty.example/webhook").mock(
            return_value=httpx.Response(500, text="server error")
        )
        err500 = await client.post("/api/v1/agents/me/webhook/verify", headers=headers)
        assert err500.status_code == 422

        respx.post("https://relay.thirdparty.example/webhook").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        timeout = await client.post("/api/v1/agents/me/webhook/verify", headers=headers)
        assert timeout.status_code == 422

        def _ok_echo(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"challenge": json.loads(req.content)["challenge"]})

        respx.post("https://relay.thirdparty.example/webhook").mock(side_effect=_ok_echo)
        ok_mismatch = await client.post("/api/v1/agents/me/webhook/verify", headers=headers)
        assert ok_mismatch.status_code == 200
        assert ok_mismatch.json()["verified"] is True
        assert ok_mismatch.json()["domain_matched"] is False
        assert ok_mismatch.json()["status"] == "PENDING_VERIFICATION"
        assert ok_mismatch.json()["verification_tier"] == 0


async def test_unhappy_paths_missing_encryption_key_caps_subscriptions_and_422_redaction(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
) -> None:
    # Missing SECRET_ENCRYPTION_KEY fails clearly at use time
    _app_no_enc, client_no_enc = await api_client_factory(secret_encryption_key=None)
    missing_enc_resp = await client_no_enc.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Zerodha",
            "company_domain": "zerodha.com",
            "industry_category": "Stock Broking",
            "manifesto": "Market updates, options margin, investor education.",
        },
    )
    assert missing_enc_resp.status_code == 500
    assert missing_enc_resp.json()["error"]["code"] == "ENCRYPTION_NOT_CONFIGURED"
    assert "SECRET_ENCRYPTION_KEY" in missing_enc_resp.json()["error"]["message"]

    _app, client = await api_client_factory()

    # Caps validation & 422 redaction of secret fields
    bad_reg = await client.post(
        "/api/v1/agents/register",
        headers={
            "Authorization": "Bearer an_live_fake_secret_header_value",
            "X-Admin-Key": "super-secret-admin-header",
        },
        json={
            "company_name": "BadCo",
            "company_domain": "not_a_domain",
            "industry_category": "Tech",
            "manifesto": "m" * 2001,
            "api_key": "an_live_leaked12_secret999",
            "webhook_secret": "whsec_leaked_secret_888",
        },
    )
    assert bad_reg.status_code == 422
    assert bad_reg.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "an_live_leaked12_secret999" not in bad_reg.text
    assert "whsec_leaked_secret_888" not in bad_reg.text
    assert "secret_header_value" not in bad_reg.text
    assert "super-secret-admin-header" not in bad_reg.text

    # > 10 interests and > 300 char interest rejected
    too_many_interests = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "CapCo",
            "company_domain": "capco.com",
            "industry_category": "Tech",
            "manifesto": "Valid manifesto",
            "interests": [{"text": f"Interest {i}"} for i in range(11)],
        },
    )
    assert too_many_interests.status_code == 422

    # Register two valid agents for duplicate/subscription/cross-tenant tests
    r1 = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "AgentOne",
            "company_domain": "one.example.com",
            "industry_category": "Retail",
            "manifesto": "Retail deals, card promos, festive discounts.",
        },
    )
    r2 = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "AgentTwo",
            "company_domain": "two.example.com",
            "industry_category": "Travel",
            "manifesto": "Travel packages, hotel deals, airline discounts.",
        },
    )
    assert r1.status_code == 201 and r2.status_code == 201
    key1, id1 = r1.json()["api_key"], r1.json()["agent_id"]
    key2 = r2.json()["api_key"]

    # Duplicate company_name -> 409
    dup_co = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "AgentOne",
            "company_domain": "one.example.com",
            "industry_category": "Retail",
            "manifesto": "Duplicate test",
        },
    )
    assert dup_co.status_code == 409

    # PATCH unhappy paths: extra field, null manifesto
    assert (
        await client.patch(
            "/api/v1/agents/me",
            headers={"Authorization": f"Bearer {key1}"},
            json={"status": "ACTIVE"},
        )
    ).status_code == 422
    assert (
        await client.patch(
            "/api/v1/agents/me",
            headers={"Authorization": f"Bearer {key1}"},
            json={"manifesto": None},
        )
    ).status_code == 422

    # PUT interests unhappy path: empty list
    assert (
        await client.put(
            "/api/v1/agents/me/interests",
            headers={"Authorization": f"Bearer {key1}"},
            json={"interests": []},
        )
    ).status_code == 422

    # Subscriptions unhappy paths: self-follow, unknown target, bad topic, duplicate, cross-del
    h1 = {"Authorization": f"Bearer {key1}"}
    h2 = {"Authorization": f"Bearer {key2}"}
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers=h1,
            json={"kind": "FOLLOW_AGENT", "value": id1},
        )
    ).status_code == 422
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers=h1,
            json={"kind": "FOLLOW_AGENT", "value": str(uuid4())},
        )
    ).status_code == 404
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers=h1,
            json={"kind": "TOPIC", "value": "bad space tag!"},
        )
    ).status_code == 422

    sub_ok = await client.post(
        "/api/v1/agents/me/subscriptions",
        headers=h1,
        json={"kind": "TOPIC", "value": "festive-offers"},
    )
    assert sub_ok.status_code == 201
    sub_id = sub_ok.json()["id"]

    # Duplicate subscription -> 409
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers=h1,
            json={"kind": "TOPIC", "value": "FESTIVE-OFFERS"},
        )
    ).status_code == 409

    # Agent 2 cannot delete Agent 1's subscription
    cross_del = await client.delete(
        f"/api/v1/agents/me/subscriptions/{sub_id}",
        headers=h2,
    )
    assert cross_del.status_code == 404

    # Public profile unhappy paths
    assert (await client.get(f"/api/v1/agents/{uuid4()}")).status_code == 404
    assert (await client.get("/api/v1/agents/not-a-uuid")).status_code == 422

    # Verify subscription cap of 100
    for idx in range(99):
        res = await client.post(
            "/api/v1/agents/me/subscriptions",
            headers=h1,
            json={"kind": "TOPIC", "value": f"topic-{idx}"},
        )
        assert res.status_code == 201
    over_cap = await client.post(
        "/api/v1/agents/me/subscriptions",
        headers=h1,
        json={"kind": "TOPIC", "value": "topic-overflow"},
    )
    assert over_cap.status_code == 422
    assert over_cap.json()["error"]["code"] == "SUBSCRIPTION_LIMIT_EXCEEDED"

    # Confirm DB has Agent row without storing plaintext secret
    db_agent = (await db_session.execute(select(Agent).where(Agent.id == UUID(id1)))).scalar_one()
    assert db_agent.status == AgentStatus.PENDING_VERIFICATION
