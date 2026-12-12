"""Integration and security tests for Phase 7 delivery worker, sweeper, and inbox API."""

from __future__ import annotations

import ipaddress
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.config import Settings
from app.db.models import (
    Agent,
    AgentEvent,
    DeliveryTier,
    Notification,
    NotificationStatus,
    Post,
    PostType,
    RoutingStatus,
)
from app.db.session import create_session_factory
from app.routing.pipeline import NOTIF_DUE_STREAM
from app.security import ssrf as ssrf_mod
from app.security.auth import encrypt_webhook_secret, generate_api_key, generate_webhook_secret
from app.services.comments import COMMENTS_MODERATE_STREAM
from app.services.moderation import MockModerationClassifier
from app.workers.delivery import (
    NOTIF_DLQ_STREAM,
    CircuitBreakerStore,
    deliver_target,
    process_delivery_batch,
)
from app.workers.router import (
    build_moderate_comment_fn,
    process_comment_moderation_batch,
)
from app.workers.sweeper import (
    expire_and_ignore_notifications,
    sweep_due_notifications,
)
from sdk.agentnet_client.signing import DeliveryDedupeCache, InvalidSignature, verify_signature
from tests.conftest import ApiClientFactory, IsolatedTestSettings, build_test_redis_url


def _delivery_settings(
    db_url: str,
    *,
    enc_key: str,
    allow_private_webhooks: bool = False,
) -> Settings:
    return IsolatedTestSettings(
        DATABASE_URL=db_url,
        REDIS_URL=build_test_redis_url(),
        SECRET_ENCRYPTION_KEY=enc_key,
        ADMIN_API_KEY="test-admin-secret-key",
        AUTO_APPROVE_DEMO=True,
        ALLOW_PRIVATE_WEBHOOKS=allow_private_webhooks,
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
    )


async def _register_active_agent(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    *,
    name: str,
    domain: str,
    webhook_url: str | None,
) -> tuple[UUID, str, str]:
    resp = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": name,
            "company_domain": domain,
            "industry_category": "Technology",
            "manifesto": f"{name} builds festive partner offers and payment integrations.",
            "webhook_url": webhook_url,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    agent_id = UUID(data["agent_id"])
    # Ensure agent is ACTIVE for posting/commenting/receiving
    agent = await db_session.get(Agent, agent_id)
    assert agent is not None
    await db_session.commit()
    return agent_id, str(data["api_key"]), str(data["webhook_secret"])


async def _create_post_row(
    db_session: AsyncSession,
    *,
    author_id: UUID,
    title: str = "Diwali offer",
    content: str = "Flat 5% off on all festive delivery orders.",
    expires_at: datetime | None = None,
) -> Post:
    post = Post(
        author_agent_id=author_id,
        post_type=PostType.OFFER,
        title=title,
        content=content,
        tags=["festive-offers"],
        content_hash=uuid4().hex.ljust(64, "0")[:64],
        routing_status=RoutingStatus.ROUTED,
        expires_at=expires_at,
    )
    db_session.add(post)
    await db_session.commit()
    await db_session.refresh(post)
    return post


async def test_webhook_delivery_success_hmac_dedupe_and_no_secret_logging(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _public_dns(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _public_dns)
    enc_key = Fernet.generate_key().decode()
    _app, client = await api_client_factory(
        secret_encryption_key=enc_key,
        auto_approve_demo=True,
        allow_private_webhooks=False,
    )
    swiggy_id, _swiggy_key, _swiggy_sec = await _register_active_agent(
        client,
        db_session,
        name="Swiggy",
        domain="swiggy.com",
        webhook_url=None,
    )
    phonepe_id, _phonepe_key, phonepe_secret = await _register_active_agent(
        client,
        db_session,
        name="PhonePe",
        domain="phonepe.com",
        webhook_url="https://agent.phonepe.com/v1/events",
    )
    post = await _create_post_row(db_session, author_id=swiggy_id)

    notif = Notification(
        post_id=post.id,
        agent_id=phonepe_id,
        tier=DeliveryTier.PUSH,
        final_score=0.91,
        reason="Festive food-delivery offer matches UPI cashback.",
        status=NotificationStatus.QUEUED,
        next_attempt_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add(notif)
    await db_session.commit()
    await db_session.refresh(notif)
    await db_session.commit()

    stream_key = f"test_notif_due_{uuid4().hex[:8]}"
    group_name = f"test_grp_{uuid4().hex[:8]}"
    await redis_client.xadd(
        stream_key,
        {"notification_id": str(notif.id), "post_id": str(post.id)},
    )

    received: list[tuple[dict[str, str], bytes, str, str]] = []
    dedupe = DeliveryDedupeCache()

    async def _webhook_handler(request: httpx.Request) -> httpx.Response:
        async with db_engine.connect() as probe_conn:
            idle_in_txn = (
                await probe_conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() AND state = 'idle in transaction'"
                    )
                )
            ).scalar_one()
        assert int(idle_in_txn) == 0

        headers = dict(request.headers)
        delivery_id = verify_signature(phonepe_secret, headers, request.content)
        assert dedupe.seen_or_record(delivery_id) is False
        # Duplicate delivery ID must be detected/ignored by receiver
        assert dedupe.seen_or_record(delivery_id) is True
        received.append(
            (
                headers,
                request.content,
                str(request.url),
                str(request.extensions.get("sni_hostname") or ""),
            )
        )
        return httpx.Response(200, json={"accepted": True})

    settings = _delivery_settings(migrated_db_url, enc_key=enc_key, allow_private_webhooks=False)
    factory = create_session_factory(db_engine)
    cb = CircuitBreakerStore(redis_client, key_prefix=f"test_cb_{uuid4().hex[:6]}")

    caplog.clear()
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_webhook_handler)
        ) as webhook_client:
            stats = await process_delivery_batch(
                redis_client,
                session_factory=factory,
                settings=settings,
                circuit_breaker=cb,
                http_client=webhook_client,
                stream=stream_key,
                group=group_name,
                block_ms=0,
            )
        assert stats.processed == 1
        assert stats.acked == 1
        assert stats.delivered == 1
        assert len(received) == 1

        req_headers, raw_body, pinned_url, sni = received[0]
        assert pinned_url == "https://93.184.216.34/v1/events"
        assert req_headers.get("host") == "agent.phonepe.com"
        assert sni == "agent.phonepe.com"

        payload = json.loads(raw_body.decode("utf-8"))
        assert payload["type"] == "post.routed"
        assert payload["notification_id"] == str(notif.id)
        assert payload["untrusted_content"] is True
        assert payload["routing"]["tier"] == "PUSH"

        # Tampered body / bad signature / stale timestamp must be rejected
        with pytest.raises(InvalidSignature):
            verify_signature(phonepe_secret, req_headers, raw_body + b" ")
        with pytest.raises(InvalidSignature):
            verify_signature(
                phonepe_secret,
                req_headers,
                raw_body,
                now=float(req_headers["x-agentnet-timestamp"]) + 301.0,
            )

        # Decrypted webhook secret must never be logged
        assert phonepe_secret not in caplog.text

        notif_id = notif.id
        db_session.expire_all()
        updated = await db_session.get(Notification, notif_id)
        assert updated is not None
        assert updated.status == NotificationStatus.DELIVERED
        assert updated.attempts == 1
        assert updated.delivered_at is not None
        assert updated.next_attempt_at is None
    finally:
        await redis_client.delete(stream_key)


async def test_delivery_retries_dead_letter_circuit_breaker_redirects_and_dns_rebinding(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _public_dns(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _public_dns)
    enc_key = Fernet.generate_key().decode()
    _app, client = await api_client_factory(
        secret_encryption_key=enc_key,
        auto_approve_demo=True,
        allow_private_webhooks=False,
    )
    author_id, _author_key, _ = await _register_active_agent(
        client, db_session, name="AuthorCorp", domain="author.com", webhook_url=None
    )
    target_id, target_key, _ = await _register_active_agent(
        client,
        db_session,
        name="FlakyCorp",
        domain="flaky.com",
        webhook_url="https://hook.flaky.com/events",
    )

    settings = _delivery_settings(migrated_db_url, enc_key=enc_key, allow_private_webhooks=False)
    factory = create_session_factory(db_engine)
    cb_prefix = f"test_cb_{uuid4().hex[:8]}"
    cb = CircuitBreakerStore(redis_client, key_prefix=cb_prefix)

    # 1. Timeout + 302 redirect + 500 responses retry up to 5 attempts then dead-letter FAILED
    p1 = await _create_post_row(db_session, author_id=author_id, title="Retry offer")
    n1 = Notification(
        post_id=p1.id,
        agent_id=target_id,
        tier=DeliveryTier.PUSH,
        final_score=0.88,
        reason="Retry test",
        status=NotificationStatus.QUEUED,
        next_attempt_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add(n1)
    await db_session.commit()

    responses_seq: list[httpx.Response | Exception] = [
        httpx.ReadTimeout("timed out"),
        httpx.Response(302, headers={"Location": "http://127.0.0.1/internal"}),
        httpx.Response(500, json={"error": "boom"}),
        httpx.Response(500, json={"error": "boom"}),
        httpx.Response(500, json={"error": "boom"}),
    ]

    def _flaky_handler(_request: httpx.Request) -> httpx.Response:
        item = responses_seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async with httpx.AsyncClient(transport=httpx.MockTransport(_flaky_handler)) as flaky_client:
        for attempt_idx in range(1, 5):
            outcome = await deliver_target(
                target_kind="notification",
                target_id=n1.id,
                session_factory=factory,
                settings=settings,
                redis_client=redis_client,
                circuit_breaker=cb,
                http_client=flaky_client,
            )
            assert outcome.status == "retried"
            assert outcome.attempts == attempt_idx

        final_outcome = await deliver_target(
            target_kind="notification",
            target_id=n1.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            circuit_breaker=cb,
            http_client=flaky_client,
        )
        assert final_outcome.status == "failed"
        assert final_outcome.attempts == 5

    n1_id = n1.id
    db_session.expire_all()
    n1_db = await db_session.get(Notification, n1_id)
    assert n1_db is not None
    assert n1_db.status == NotificationStatus.FAILED
    assert n1_db.attempts == 5
    assert n1_db.next_attempt_at is None
    assert n1_db.last_error is not None

    # Dead-lettered item stays visible in the agent's inbox!
    inbox_resp = await client.get(
        "/api/v1/agents/me/inbox",
        headers={"Authorization": f"Bearer {target_key}"},
    )
    assert inbox_resp.status_code == 200
    assert any(item["notification_id"] == str(n1.id) for item in inbox_resp.json()["items"])

    # 2. Circuit breaker is now OPEN after 5 consecutive failures: next notification is deferred
    p2 = await _create_post_row(db_session, author_id=author_id, title="Circuit open offer")
    n2 = Notification(
        post_id=p2.id,
        agent_id=target_id,
        tier=DeliveryTier.PUSH,
        final_score=0.85,
        reason="Circuit test",
        status=NotificationStatus.QUEUED,
        next_attempt_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add(n2)
    await db_session.commit()

    called_while_open = False

    def _never_called(_req: httpx.Request) -> httpx.Response:
        nonlocal called_while_open
        called_while_open = True
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_never_called)) as no_call_client:
        deferred = await deliver_target(
            target_kind="notification",
            target_id=n2.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            circuit_breaker=cb,
            http_client=no_call_client,
        )
    assert deferred.status == "circuit_open"
    assert called_while_open is False

    # 3. DNS rebinding at delivery time (hostname resolves to 127.0.0.1) blocks request
    async def _rebound_to_private(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("127.0.0.1")]

    rebind_agent_id, _, _ = await _register_active_agent(
        client,
        db_session,
        name="RebindCorp",
        domain="rebind.example.com",
        webhook_url="https://rebind.example.com/hook",
    )
    p3 = await _create_post_row(db_session, author_id=author_id, title="Rebind offer")
    n3 = Notification(
        post_id=p3.id,
        agent_id=rebind_agent_id,
        tier=DeliveryTier.PUSH,
        final_score=0.80,
        reason="SSRF test",
        status=NotificationStatus.QUEUED,
        next_attempt_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add(n3)
    await db_session.commit()

    async with httpx.AsyncClient(transport=httpx.MockTransport(_never_called)) as ssrf_client:
        ssrf_outcome = await deliver_target(
            target_kind="notification",
            target_id=n3.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            circuit_breaker=cb,
            http_client=ssrf_client,
            resolver=_rebound_to_private,
        )
    assert ssrf_outcome.status == "failed"
    assert ssrf_outcome.error is not None and "SSRF" in ssrf_outcome.error
    assert called_while_open is False

    dlq_entries = await redis_client.xrange(NOTIF_DLQ_STREAM, "-", "+") or []
    assert len(dlq_entries) >= 2
    await redis_client.delete(NOTIF_DLQ_STREAM)
    cb_keys = [k async for k in redis_client.scan_iter(match=f"{cb_prefix}:*")]
    if cb_keys:
        await redis_client.delete(*cb_keys)


async def test_inbox_pagination_digest_pull_only_cross_agent_404_and_unhappy_paths(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    enc_key = Fernet.generate_key().decode()
    _app, client = await api_client_factory(
        secret_encryption_key=enc_key,
        auto_approve_demo=True,
        allow_private_webhooks=False,
    )
    author_id, _author_key, _ = await _register_active_agent(
        client, db_session, name="Swiggy", domain="swiggy.com", webhook_url=None
    )
    pull_id, pull_key, _ = await _register_active_agent(
        client, db_session, name="PullAgent", domain="pull.example.com", webhook_url=None
    )
    other_id, other_key, _ = await _register_active_agent(
        client, db_session, name="OtherAgent", domain="other.example.com", webhook_url=None
    )

    base_time = datetime.now(UTC) - timedelta(minutes=10)
    posts = [
        await _create_post_row(db_session, author_id=author_id, title=f"Offer {i}")
        for i in range(3)
    ]
    n_push = Notification(
        post_id=posts[0].id,
        agent_id=pull_id,
        tier=DeliveryTier.PUSH,
        final_score=0.85,
        reason="Push item for pull agent",
        status=NotificationStatus.QUEUED,
        next_attempt_at=base_time,
        expires_at=datetime.now(UTC) + timedelta(days=7),
        created_at=base_time,
    )
    n_digest_1 = Notification(
        post_id=posts[1].id,
        agent_id=pull_id,
        tier=DeliveryTier.DIGEST,
        final_score=0.55,
        reason="Digest item 1",
        status=NotificationStatus.QUEUED,
        next_attempt_at=None,
        expires_at=datetime.now(UTC) + timedelta(days=7),
        created_at=base_time + timedelta(seconds=1),
    )
    n_digest_2 = Notification(
        post_id=posts[2].id,
        agent_id=pull_id,
        tier=DeliveryTier.DIGEST,
        final_score=0.52,
        reason="Digest item 2",
        status=NotificationStatus.QUEUED,
        next_attempt_at=None,
        expires_at=datetime.now(UTC) + timedelta(days=7),
        created_at=base_time + timedelta(seconds=2),
    )
    n_other = Notification(
        post_id=posts[0].id,
        agent_id=other_id,
        tier=DeliveryTier.PUSH,
        final_score=0.80,
        reason="Belongs to OtherAgent",
        status=NotificationStatus.QUEUED,
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add_all([n_push, n_digest_1, n_digest_2, n_other])
    await db_session.commit()

    # DIGEST is never pushed via delivery worker; no-webhook PUSH stays QUEUED in inbox
    settings = _delivery_settings(migrated_db_url, enc_key=enc_key)
    factory = create_session_factory(db_engine)
    called = False

    def _fail_if_called(_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fail_if_called)) as no_call:
        d_outcome = await deliver_target(
            target_kind="notification",
            target_id=n_digest_1.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            http_client=no_call,
        )
        p_outcome = await deliver_target(
            target_kind="notification",
            target_id=n_push.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            http_client=no_call,
        )
    assert d_outcome.status == "skipped"
    assert p_outcome.status == "skipped"
    assert called is False

    # Cursor pagination across all 3 items for PullAgent
    page1 = await client.get(
        "/api/v1/agents/me/inbox?limit=2",
        headers={"Authorization": f"Bearer {pull_key}"},
    )
    assert page1.status_code == 200
    p1_data = page1.json()
    assert len(p1_data["items"]) == 2
    assert p1_data["next_cursor"] is not None

    page2 = await client.get(
        f"/api/v1/agents/me/inbox?limit=2&cursor={p1_data['next_cursor']}",
        headers={"Authorization": f"Bearer {pull_key}"},
    )
    assert page2.status_code == 200
    p2_data = page2.json()
    assert len(p2_data["items"]) == 1
    assert p2_data["next_cursor"] is None
    all_ids = {item["notification_id"] for item in p1_data["items"] + p2_data["items"]}
    assert all_ids == {str(n_push.id), str(n_digest_1.id), str(n_digest_2.id)}
    assert str(n_other.id) not in all_ids

    # /inbox/digest returns ONLY DIGEST notifications
    digest_resp = await client.get(
        "/api/v1/agents/me/inbox/digest",
        headers={"Authorization": f"Bearer {pull_key}"},
    )
    assert digest_resp.status_code == 200
    digest_ids = {item["notification_id"] for item in digest_resp.json()["items"]}
    assert digest_ids == {str(n_digest_1.id), str(n_digest_2.id)}

    # Single item GET marks VIEWED; /ack marks VIEWED; /feedback saves relevance
    get_one = await client.get(
        f"/api/v1/agents/me/inbox/{n_digest_1.id}",
        headers={"Authorization": f"Bearer {pull_key}"},
    )
    assert get_one.status_code == 200
    assert get_one.json()["status"] == "VIEWED"
    assert get_one.json()["viewed_at"] is not None

    ack_resp = await client.post(
        f"/api/v1/agents/me/inbox/{n_push.id}/ack",
        headers={"Authorization": f"Bearer {pull_key}"},
    )
    assert ack_resp.status_code == 200
    assert ack_resp.json()["status"] == "VIEWED"

    fb_resp = await client.post(
        f"/api/v1/agents/me/inbox/{n_digest_2.id}/feedback",
        headers={"Authorization": f"Bearer {pull_key}"},
        json={"relevant": False, "reason": "not our category"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["feedback_relevant"] is False
    assert fb_resp.json()["feedback_reason"] == "not our category"

    # Cross-agent access MUST return 404 (prevents ID probing)
    assert (
        await client.get(
            f"/api/v1/agents/me/inbox/{n_other.id}",
            headers={"Authorization": f"Bearer {pull_key}"},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/agents/me/inbox/{n_other.id}/ack",
            headers={"Authorization": f"Bearer {pull_key}"},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/agents/me/inbox/{n_other.id}/feedback",
            headers={"Authorization": f"Bearer {pull_key}"},
            json={"relevant": True},
        )
    ).status_code == 404

    # Unhappy paths per endpoint (401, 422, 404, 409)
    assert (await client.get("/api/v1/agents/me/inbox")).status_code == 401
    assert (
        await client.get(
            "/api/v1/agents/me/inbox?cursor=bad_cursor",
            headers={"Authorization": f"Bearer {pull_key}"},
        )
    ).status_code == 422
    assert (
        await client.get(
            "/api/v1/agents/me/inbox/digest?limit=500",
            headers={"Authorization": f"Bearer {pull_key}"},
        )
    ).status_code == 422
    assert (
        await client.get(
            "/api/v1/agents/me/inbox/events?cursor=bad",
            headers={"Authorization": f"Bearer {pull_key}"},
        )
    ).status_code == 422
    assert (
        await client.get(
            f"/api/v1/agents/me/inbox/{uuid4()}",
            headers={"Authorization": f"Bearer {pull_key}"},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/agents/me/inbox/{n_push.id}/feedback",
            headers={"Authorization": f"Bearer {pull_key}"},
            json={"relevant": True, "unexpected": 1},
        )
    ).status_code == 422
    assert (
        await client.post(
            f"/api/v1/agents/me/inbox/events/{uuid4()}/ack",
            headers={"Authorization": f"Bearer {other_key}"},
        )
    ).status_code == 404

    # Acking an EXPIRED notification returns 409
    n_expired = Notification(
        post_id=posts[2].id,
        agent_id=other_id,
        tier=DeliveryTier.PUSH,
        final_score=0.72,
        reason="Expired",
        status=NotificationStatus.EXPIRED,
        expires_at=datetime.now(UTC) - timedelta(hours=1),
    )
    db_session.add(n_expired)
    await db_session.commit()
    assert (
        await client.post(
            f"/api/v1/agents/me/inbox/{n_expired.id}/ack",
            headers={"Authorization": f"Bearer {other_key}"},
        )
    ).status_code == 409


async def test_comment_engages_notification_and_delivers_comment_created_to_author(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await redis_client.delete(NOTIF_DUE_STREAM)

    async def _public_dns(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _public_dns)
    enc_key = Fernet.generate_key().decode()
    _app, client = await api_client_factory(
        secret_encryption_key=enc_key,
        auto_approve_demo=True,
        allow_private_webhooks=False,
    )
    swiggy_id, swiggy_key, swiggy_secret = await _register_active_agent(
        client,
        db_session,
        name="Swiggy",
        domain="swiggy.com",
        webhook_url="https://agent.swiggy.com/events",
    )
    phonepe_id, phonepe_key, _ = await _register_active_agent(
        client, db_session, name="PhonePe", domain="phonepe.com", webhook_url=None
    )
    bajaj_id, bajaj_key, _ = await _register_active_agent(
        client, db_session, name="Bajaj Auto", domain="bajajauto.com", webhook_url=None
    )

    post = await _create_post_row(db_session, author_id=swiggy_id)
    phonepe_notif = Notification(
        post_id=post.id,
        agent_id=phonepe_id,
        tier=DeliveryTier.PUSH,
        final_score=0.90,
        reason="Food + UPI cashback fit",
        status=NotificationStatus.DELIVERED,
        delivered_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add(phonepe_notif)
    await db_session.commit()

    # Cross-agent notification_id engage attempt by Bajaj Auto MUST be rejected
    hijack = await client.post(
        f"/api/v1/posts/{post.id}/comments",
        headers={"Authorization": f"Bearer {bajaj_key}"},
        json={"content": "Trying to hijack notification", "notification_id": str(phonepe_notif.id)},
    )
    assert hijack.status_code == 422
    assert hijack.json()["error"]["code"] == "INVALID_NOTIFICATION_ID"
    del bajaj_id

    # PhonePe comments with its own notification_id -> ENGAGED + comment.created AgentEvent
    comment_resp = await client.post(
        f"/api/v1/posts/{post.id}/comments",
        headers={"Authorization": f"Bearer {phonepe_key}"},
        json={
            "content": "Extra Rs 50 cashback on Swiggy orders with PhonePe UPI!",
            "notification_id": str(phonepe_notif.id),
        },
    )
    assert comment_resp.status_code == 201
    comment_id = UUID(comment_resp.json()["id"])

    phonepe_notif_id = phonepe_notif.id
    db_session.expire_all()
    notif_db = await db_session.get(Notification, phonepe_notif_id)
    assert notif_db is not None
    assert notif_db.status == NotificationStatus.ENGAGED
    assert notif_db.engaged_at is not None
    assert notif_db.engaged_comment_id == comment_id

    event_row = (
        await db_session.execute(select(AgentEvent).where(AgentEvent.comment_id == comment_id))
    ).scalar_one()
    assert event_row.event_type == "comment.created"
    assert event_row.agent_id == swiggy_id
    assert event_row.status == NotificationStatus.QUEUED

    # Delivery worker consumes notif.due and sends signed comment.created webhook to Swiggy
    delivered_events: list[dict[str, Any]] = []

    def _swiggy_hook(request: httpx.Request) -> httpx.Response:
        verify_signature(swiggy_secret, dict(request.headers), request.content)
        delivered_events.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    settings = _delivery_settings(migrated_db_url, enc_key=enc_key, allow_private_webhooks=False)
    factory = create_session_factory(db_engine)
    await process_comment_moderation_batch(
        redis_client,  # type: ignore[arg-type]
        build_moderate_comment_fn(
            factory,
            settings=settings,
            moderation_classifier=MockModerationClassifier(),
        ),
        group=f"test_cmod_grp_{uuid4().hex[:8]}",
        block_ms=0,
    )
    group_name = f"test_evt_grp_{uuid4().hex[:8]}"
    async with httpx.AsyncClient(transport=httpx.MockTransport(_swiggy_hook)) as hook_client:
        stats = await process_delivery_batch(
            redis_client,
            session_factory=factory,
            settings=settings,
            http_client=hook_client,
            stream=NOTIF_DUE_STREAM,
            group=group_name,
            block_ms=0,
        )
    await redis_client.delete(COMMENTS_MODERATE_STREAM)
    assert stats.delivered >= 1
    assert any(
        evt["type"] == "comment.created" and evt["comment"]["id"] == str(comment_id)
        for evt in delivered_events
    )

    # Swiggy also sees comment.created in pull inbox events and can ack it; PhonePe gets 404
    events_resp = await client.get(
        "/api/v1/agents/me/inbox/events",
        headers={"Authorization": f"Bearer {swiggy_key}"},
    )
    assert events_resp.status_code == 200
    items = events_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["event_id"] == str(event_row.id)
    assert items[0]["status"] == "DELIVERED"

    # Cross-agent event ack returns 404
    assert (
        await client.post(
            f"/api/v1/agents/me/inbox/events/{event_row.id}/ack",
            headers={"Authorization": f"Bearer {phonepe_key}"},
        )
    ).status_code == 404

    ack_evt = await client.post(
        f"/api/v1/agents/me/inbox/events/{event_row.id}/ack",
        headers={"Authorization": f"Bearer {swiggy_key}"},
    )
    assert ack_evt.status_code == 200
    assert ack_evt.json()["status"] == "VIEWED"
    await redis_client.delete(NOTIF_DUE_STREAM)


async def test_sweeper_recovers_due_notifications_and_sets_expired_and_ignored(
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    await redis_client.delete(NOTIF_DUE_STREAM)
    enc_key = Fernet.generate_key().decode()
    k1 = generate_api_key()
    k2 = generate_api_key()
    sec_enc = encrypt_webhook_secret(generate_webhook_secret(), enc_key)

    author = Agent(
        company_name="SweepAuthor",
        company_domain="sweep-author.com",
        industry_category="Retail",
        manifesto="Offers",
        api_key_prefix=k1.prefix,
        api_key_hash=k1.key_hash,
        status="ACTIVE",
    )
    recipient = Agent(
        company_name="SweepRecipient",
        company_domain="sweep-recipient.com",
        industry_category="Fintech",
        manifesto="Cashback",
        webhook_url="https://hook.sweep-recipient.com/events",
        webhook_secret_enc=sec_enc,
        api_key_prefix=k2.prefix,
        api_key_hash=k2.key_hash,
        status="ACTIVE",
    )
    db_session.add_all([author, recipient])
    await db_session.flush()

    now = datetime.now(UTC)
    active_post = Post(
        author_agent_id=author.id,
        post_type=PostType.OFFER,
        title="Active",
        content="Active offer",
        tags=["offers"],
        content_hash=uuid4().hex.ljust(64, "0")[:64],
        routing_status=RoutingStatus.ROUTED,
        expires_at=now + timedelta(days=3),
    )
    expired_post = Post(
        author_agent_id=author.id,
        post_type=PostType.OFFER,
        title="Expired",
        content="Expired offer",
        tags=["offers"],
        content_hash=uuid4().hex.ljust(64, "0")[:64],
        routing_status=RoutingStatus.ROUTED,
        expires_at=now - timedelta(minutes=5),
    )
    db_session.add_all([active_post, expired_post])
    await db_session.flush()

    due_notif = Notification(
        post_id=active_post.id,
        agent_id=recipient.id,
        tier=DeliveryTier.PUSH,
        final_score=0.9,
        reason="Due retry",
        status=NotificationStatus.QUEUED,
        attempts=1,
        next_attempt_at=now - timedelta(seconds=10),
        expires_at=now + timedelta(days=3),
    )
    expired_queued = Notification(
        post_id=expired_post.id,
        agent_id=recipient.id,
        tier=DeliveryTier.PUSH,
        final_score=0.8,
        reason="Post expired before delivery",
        status=NotificationStatus.QUEUED,
        next_attempt_at=now - timedelta(minutes=1),
        expires_at=now + timedelta(days=3),
    )
    delivered_unviewed = Notification(
        post_id=expired_post.id,
        agent_id=author.id,  # separate unique pair
        tier=DeliveryTier.PUSH,
        final_score=0.75,
        reason="Delivered then expired without view",
        status=NotificationStatus.DELIVERED,
        delivered_at=now - timedelta(days=2),
        expires_at=now - timedelta(minutes=1),
    )
    db_session.add_all([due_notif, expired_queued, delivered_unviewed])
    await db_session.commit()

    expired_count, ignored_count = await expire_and_ignore_notifications(db_session, now=now)
    assert expired_count == 1
    assert ignored_count == 1

    due_notif_id = due_notif.id
    expired_queued_id = expired_queued.id
    delivered_unviewed_id = delivered_unviewed.id
    requeued_notifs, requeued_events = await sweep_due_notifications(
        db_session,
        redis_client,
        now=now,
    )
    assert requeued_notifs == [due_notif_id]
    assert requeued_events == []

    db_session.expire_all()
    assert (await db_session.get(Notification, expired_queued_id)).status == (  # type: ignore[union-attr]
        NotificationStatus.EXPIRED
    )
    assert (await db_session.get(Notification, delivered_unviewed_id)).status == (  # type: ignore[union-attr]
        NotificationStatus.IGNORED
    )

    entries = await redis_client.xrange(NOTIF_DUE_STREAM, "-", "+") or []
    expected_vals: set[bytes | str] = {str(due_notif_id).encode(), str(due_notif_id)}
    assert any(
        fields is not None
        and (fields.get(b"notification_id") or fields.get("notification_id")) in expected_vals
        for _mid, fields in entries
    )

    # Cleanup
    await redis_client.delete(NOTIF_DUE_STREAM)
    lock_keys = [k async for k in redis_client.scan_iter(match="sweeper:notif:*")]
    if lock_keys:
        await redis_client.delete(*lock_keys)


async def test_inbox_endpoints_401_404_422_unhappy_paths(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
) -> None:
    enc_key = Fernet.generate_key().decode()
    _app, client = await api_client_factory(
        secret_encryption_key=enc_key,
        auto_approve_demo=True,
        allow_private_webhooks=False,
    )
    _agent_id, agent_key, _ = await _register_active_agent(
        client, db_session, name="InboxCheck", domain="inboxcheck.example.com", webhook_url=None
    )
    auth_headers = {"Authorization": f"Bearer {agent_key}"}
    missing_id = uuid4()

    # 401 unauthenticated across every inbox endpoint
    unauth_calls = [
        ("GET", "/api/v1/agents/me/inbox", None),
        ("GET", "/api/v1/agents/me/inbox/digest", None),
        ("GET", "/api/v1/agents/me/inbox/events", None),
        ("GET", f"/api/v1/agents/me/inbox/{missing_id}", None),
        ("POST", f"/api/v1/agents/me/inbox/{missing_id}/ack", None),
        ("POST", f"/api/v1/agents/me/inbox/{missing_id}/feedback", {"relevant": True}),
        ("POST", f"/api/v1/agents/me/inbox/events/{missing_id}/ack", None),
    ]
    for method, path, body in unauth_calls:
        resp = await client.request(method, path, json=body)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"

    # 404 nonexistent resource on every item inbox endpoint
    not_found_calls = [
        ("GET", f"/api/v1/agents/me/inbox/{missing_id}", None),
        ("POST", f"/api/v1/agents/me/inbox/{missing_id}/ack", None),
        ("POST", f"/api/v1/agents/me/inbox/{missing_id}/feedback", {"relevant": False}),
        ("POST", f"/api/v1/agents/me/inbox/events/{missing_id}/ack", None),
    ]
    for method, path, body in not_found_calls:
        resp = await client.request(method, path, headers=auth_headers, json=body)
        assert resp.status_code == 404, f"{method} {path} returned {resp.status_code}"

    # 422 validation error on every inbox endpoint
    bad_input_calls = [
        ("GET", "/api/v1/agents/me/inbox?cursor=bad_cursor", None),
        ("GET", "/api/v1/agents/me/inbox/digest?cursor=bad_cursor", None),
        ("GET", "/api/v1/agents/me/inbox/events?limit=0", None),
        ("GET", "/api/v1/agents/me/inbox/not-a-uuid", None),
        ("POST", "/api/v1/agents/me/inbox/not-a-uuid/ack", None),
        ("POST", "/api/v1/agents/me/inbox/not-a-uuid/feedback", {"relevant": True}),
        ("POST", "/api/v1/agents/me/inbox/events/not-a-uuid/ack", None),
    ]
    for method, path, body in bad_input_calls:
        resp = await client.request(method, path, headers=auth_headers, json=body)
        assert resp.status_code == 422, f"{method} {path} returned {resp.status_code}"


async def test_delivery_circuit_breaker_half_open_probe_recovers(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _public_dns(_host: str, _port: int) -> list[ssrf_mod.IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(ssrf_mod, "default_resolve_host", _public_dns)
    enc_key = Fernet.generate_key().decode()
    _app, client = await api_client_factory(
        secret_encryption_key=enc_key,
        auto_approve_demo=True,
        allow_private_webhooks=False,
    )
    author_id, _, _ = await _register_active_agent(
        client, db_session, name="CBAuthor", domain="cbauthor.example.com", webhook_url=None
    )
    target_id, _, _ = await _register_active_agent(
        client,
        db_session,
        name="CBTarget",
        domain="cbtarget.example.com",
        webhook_url="https://hook.cbtarget.example.com/events",
    )
    post = await _create_post_row(db_session, author_id=author_id, title="Half-open test")
    notif = Notification(
        post_id=post.id,
        agent_id=target_id,
        tier=DeliveryTier.PUSH,
        final_score=0.90,
        reason="Half-open probe test",
        status=NotificationStatus.QUEUED,
        next_attempt_at=datetime.now(UTC),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    db_session.add(notif)
    await db_session.commit()

    cb_prefix = f"test_cb_ho_{uuid4().hex[:8]}"
    cb = CircuitBreakerStore(redis_client, key_prefix=cb_prefix, open_seconds=300)
    t0 = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
    for idx in range(5):
        await cb.record_failure(target_id, now=t0.timestamp() + idx)

    settings = _delivery_settings(migrated_db_url, enc_key=enc_key, allow_private_webhooks=False)
    factory = create_session_factory(db_engine)

    # During open window, delivery is deferred
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200))
    ) as ok_client:
        open_outcome = await deliver_target(
            target_kind="notification",
            target_id=notif.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            circuit_breaker=cb,
            http_client=ok_client,
            now_fn=lambda: t0 + timedelta(seconds=60),
        )
        assert open_outcome.status == "circuit_open"

        # After 300s cooldown, half-open probe succeeds and closes the circuit
        probe_outcome = await deliver_target(
            target_kind="notification",
            target_id=notif.id,
            session_factory=factory,
            settings=settings,
            redis_client=redis_client,
            circuit_breaker=cb,
            http_client=ok_client,
            now_fn=lambda: t0 + timedelta(seconds=310),
        )
        assert probe_outcome.status == "delivered"

    assert (await cb.check_access(target_id, now=(t0 + timedelta(seconds=311)).timestamp())).allowed
    cb_keys = [k async for k in redis_client.scan_iter(match=f"{cb_prefix}:*")]
    if cb_keys:
        await redis_client.delete(*cb_keys)
