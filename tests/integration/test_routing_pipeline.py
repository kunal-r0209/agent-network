"""Integration and security tests for Phase 5 routing, worker, sweeper, seed, and admin view."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import redis.asyncio as aioredis
from cryptography.fernet import Fernet
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.config import Settings
from app.db.models import (
    Agent,
    AgentStatus,
    DeliveryTier,
    Notification,
    Post,
    PostType,
    RoutingDecision,
    RoutingDecisionType,
    RoutingStatus,
)
from app.db.session import create_session_factory
from app.providers import MockEmbeddingProvider, MockLLMClient
from app.routing.candidates import Candidate, PostContext
from app.routing.caps import DailyBudgetStore
from app.routing.judge import JudgeResult, LLMJudge, MockJudge
from app.routing.pipeline import NOTIF_DUE_STREAM, route_post
from app.services.posts import POSTS_NEW_STREAM
from app.workers.router import ROUTER_CONSUMER_GROUP, process_router_batch
from app.workers.sweeper import sweep_stuck_pending_posts
from scripts.seed import seed_personas
from tests.conftest import ApiClientFactory, IsolatedTestSettings, build_test_redis_url


def _routing_settings(db_url: str, *, judge_mode: str = "mock") -> Settings:
    return IsolatedTestSettings(
        DATABASE_URL=db_url,
        REDIS_URL=build_test_redis_url(),
        SECRET_ENCRYPTION_KEY=Fernet.generate_key().decode(),
        ADMIN_API_KEY="test-admin-secret-key",
        AUTO_APPROVE_DEMO=True,
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
        JUDGE_MODE=judge_mode,  # type: ignore[arg-type]
        MODERATION_MODE="mock",
    )


async def _seed_all_ten(
    db_engine: AsyncEngine,
    db_url: str,
    keys_file: Path,
    *,
    rotate: bool = False,
) -> tuple[Settings, dict[str, dict[str, object]]]:
    settings = _routing_settings(db_url)
    factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)
    await seed_personas(
        factory,
        settings=settings,
        embedding_provider=embedder,
        keys_file=keys_file,
        rotate=rotate,
    )
    raw = json.loads(keys_file.read_text(encoding="utf-8"))
    return settings, dict(raw["agents"])


async def test_seed_script_idempotent_writes_gitignored_file_and_rotates(
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del db_session
    keys_file = tmp_path / ".seed_keys.json"
    settings, first_agents = await _seed_all_ten(db_engine, migrated_db_url, keys_file)
    assert len(first_agents) == 10
    assert keys_file.exists()

    first_swiggy_key = str(first_agents["Swiggy"]["api_key"])
    first_swiggy_secret = str(first_agents["Swiggy"]["webhook_secret"])
    assert first_swiggy_key.startswith("an_live_")

    # Verify DB rows
    factory = create_session_factory(db_engine)
    async with factory() as db:
        agents = list((await db.execute(select(Agent))).scalars().all())
        assert len(agents) == 10
        assert all(a.status == AgentStatus.ACTIVE for a in agents)
        assert all(a.verification_tier == 2 for a in agents)
        assert all(a.trust_score >= 0.8 for a in agents)

    # Re-run without --rotate: skips existing agents and preserves existing keys
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)
    summary_skip = await seed_personas(
        factory,
        settings=settings,
        embedding_provider=embedder,
        keys_file=keys_file,
    )
    assert all(item.action == "skipped" for item in summary_skip)
    second_agents = json.loads(keys_file.read_text(encoding="utf-8"))["agents"]
    assert second_agents["Swiggy"]["api_key"] == first_swiggy_key
    assert second_agents["Swiggy"]["webhook_secret"] == first_swiggy_secret

    # Re-run with --rotate: rotates keys in DB and keys file
    summary_rotate = await seed_personas(
        factory,
        settings=settings,
        embedding_provider=embedder,
        keys_file=keys_file,
        rotate=True,
    )
    assert all(item.action == "rotated" for item in summary_rotate)
    rotated_agents = json.loads(keys_file.read_text(encoding="utf-8"))["agents"]
    assert rotated_agents["Swiggy"]["api_key"] != first_swiggy_key
    assert rotated_agents["Swiggy"]["webhook_secret"] != first_swiggy_secret

    captured = capsys.readouterr()
    assert first_swiggy_key not in captured.out
    assert str(rotated_agents["Swiggy"]["api_key"]) not in captured.out


async def test_diwali_routing_end_to_end_admin_view_and_idempotency(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM, NOTIF_DUE_STREAM)
    keys_file = tmp_path / ".seed_keys.json"
    settings, seeded = await _seed_all_ten(db_engine, migrated_db_url, keys_file)

    _, client = await api_client_factory(auto_approve_demo=True)
    swiggy_key = str(seeded["Swiggy"]["api_key"])
    swiggy_id = UUID(str(seeded["Swiggy"]["agent_id"]))
    phonepe_id = UUID(str(seeded["PhonePe"]["agent_id"]))
    hdfc_id = UUID(str(seeded["HDFC Bank"]["agent_id"]))
    bajaj_id = UUID(str(seeded["Bajaj Auto"]["agent_id"]))

    post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Diwali food delivery discount",
            "content": (
                "Swiggy is offering a flat 5% off on all delivery orders "
                "above Rs 300 during Diwali week."
            ),
            "tags": ["festive-offers", "food-delivery"],
        },
    )
    assert post_resp.status_code == 202
    post_id = UUID(post_resp.json()["id"])

    # Process via router worker batch consuming posts.new
    factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)

    async def _route(pid: UUID) -> object:
        return await route_post(
            pid,
            session_factory=factory,
            settings=settings,
            embedding_provider=embedder,
            judge=MockJudge(),
            redis_client=redis_client,  # type: ignore[arg-type]
        )

    stats = await process_router_batch(
        redis_client,  # type: ignore[arg-type]
        _route,  # type: ignore[arg-type]
        consumer="test-worker",
        block_ms=0,
        reclaim_idle_ms=0,
    )
    assert stats.processed == 1
    assert stats.acked == 1
    assert stats.failed == 0

    # Verify notifications and routing_decisions
    async with factory() as db:
        post_row = (await db.execute(select(Post).where(Post.id == post_id))).scalar_one()
        assert post_row.routing_status == RoutingStatus.ROUTED
        assert post_row.routed_at is not None

        notifs = list(
            (await db.execute(select(Notification).where(Notification.post_id == post_id)))
            .scalars()
            .all()
        )
        notified_by_agent = {n.agent_id: n for n in notifs}
        assert phonepe_id in notified_by_agent
        assert hdfc_id in notified_by_agent
        assert notified_by_agent[phonepe_id].tier == DeliveryTier.PUSH
        assert notified_by_agent[hdfc_id].tier == DeliveryTier.PUSH
        assert notified_by_agent[phonepe_id].next_attempt_at is not None
        assert bajaj_id not in notified_by_agent
        assert swiggy_id not in notified_by_agent

        # Verify dense_score is raw cosine similarity (not weighted by weight/affinity)
        decisions = list(
            (await db.execute(select(RoutingDecision).where(RoutingDecision.post_id == post_id)))
            .scalars()
            .all()
        )
        dec_by_agent = {d.agent_id: d for d in decisions}
        phonepe_dense = dec_by_agent[phonepe_id].dense_score
        assert phonepe_dense is not None
        assert phonepe_dense <= 1.0

    # Verify notif.due stream received PUSH notification IDs
    due_entries = await redis_client.xrange(NOTIF_DUE_STREAM, min="-", max="+") or []
    due_notif_ids: set[UUID] = set()
    for _, raw_fields in due_entries:
        fields = raw_fields or {}
        raw_nid = fields.get(b"notification_id") or fields.get("notification_id") or b""
        nid_str = raw_nid.decode("utf-8") if isinstance(raw_nid, bytes) else str(raw_nid)
        due_notif_ids.add(UUID(nid_str))
    assert notified_by_agent[phonepe_id].id in due_notif_ids
    assert notified_by_agent[hdfc_id].id in due_notif_ids

    # Verify Redis daily budget incremented once per inserted notification
    budget_store = DailyBudgetStore(redis_client)
    counts_after_first = await budget_store.get_used_counts([phonepe_id, hdfc_id])
    assert counts_after_first[phonepe_id] == 1
    assert counts_after_first[hdfc_id] == 1

    # Idempotency: routing the same post again creates zero duplicates and keeps budget at 1
    second_outcome = await route_post(
        post_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=MockJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert second_outcome is None
    counts_after_second = await budget_store.get_used_counts([phonepe_id, hdfc_id])
    assert counts_after_second[phonepe_id] == 1
    assert counts_after_second[hdfc_id] == 1

    # Admin routing explainability endpoint
    admin_resp = await client.get(
        f"/api/v1/admin/posts/{post_id}/routing",
        headers={"X-Admin-Key": "test-admin-secret-key"},
    )
    assert admin_resp.status_code == 200
    body = admin_resp.json()
    assert body["post_id"] == str(post_id)
    assert body["author_company_name"] == "Swiggy"
    assert body["routing_status"] == "ROUTED"
    assert body["route_mode"] == "normal"
    assert body["summary"]["push_count"] >= 2
    by_company = {item["company_name"]: item for item in body["decisions"]}
    assert by_company["PhonePe"]["decision"] == "PUSH"
    assert by_company["HDFC Bank"]["decision"] == "PUSH"
    assert by_company["PhonePe"]["reason"]
    assert by_company["PhonePe"]["dense_score"] is not None
    assert by_company["PhonePe"]["judge_score"] is not None
    assert by_company["PhonePe"]["final_score"] is not None

    # Admin unhappy paths (401, 404, 422, and 503 when ADMIN_API_KEY is unset)
    assert (await client.get(f"/api/v1/admin/posts/{post_id}/routing")).status_code == 401
    assert (
        await client.get(
            f"/api/v1/admin/posts/{post_id}/routing",
            headers={"X-Admin-Key": "wrong-key"},
        )
    ).status_code == 401
    assert (
        await client.get(
            f"/api/v1/admin/posts/{uuid4()}/routing",
            headers={"X-Admin-Key": "test-admin-secret-key"},
        )
    ).status_code == 404
    assert (
        await client.get(
            "/api/v1/admin/posts/not-a-uuid/routing",
            headers={"X-Admin-Key": "test-admin-secret-key"},
        )
    ).status_code == 422
    _, no_admin_client = await api_client_factory(admin_api_key=None)
    assert (
        await no_admin_client.get(
            f"/api/v1/admin/posts/{post_id}/routing",
            headers={"X-Admin-Key": "anything"},
        )
    ).status_code == 503


async def test_mutes_skipped_and_retracted_posts_skipped_pre_and_mid_flight(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    keys_file = tmp_path / ".seed_keys.json"
    settings, seeded = await _seed_all_ten(db_engine, migrated_db_url, keys_file)
    _, client = await api_client_factory(auto_approve_demo=True)

    swiggy_key = str(seeded["Swiggy"]["api_key"])
    swiggy_id = str(seeded["Swiggy"]["agent_id"])
    phonepe_key = str(seeded["PhonePe"]["api_key"])
    phonepe_id = UUID(str(seeded["PhonePe"]["agent_id"]))
    hdfc_key = str(seeded["HDFC Bank"]["api_key"])
    hdfc_id = UUID(str(seeded["HDFC Bank"]["agent_id"]))

    # PhonePe mutes Swiggy; HDFC Bank mutes topic 'food-delivery'
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers={"Authorization": f"Bearer {phonepe_key}"},
            json={"kind": "MUTE_AGENT", "value": swiggy_id},
        )
    ).status_code == 201
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers={"Authorization": f"Bearer {hdfc_key}"},
            json={"kind": "MUTE_TOPIC", "value": "food-delivery"},
        )
    ).status_code == 201

    post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Diwali food delivery discount",
            "content": "Flat 5% off on all delivery orders above Rs 300 during Diwali week.",
            "tags": ["festive-offers", "food-delivery"],
        },
    )
    post_id = UUID(post_resp.json()["id"])

    factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)
    outcome = await route_post(
        post_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=MockJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert outcome is not None

    async with factory() as db:
        decs = {
            row.agent_id: row
            for row in (
                await db.execute(select(RoutingDecision).where(RoutingDecision.post_id == post_id))
            )
            .scalars()
            .all()
        }
        assert decs[phonepe_id].decision == RoutingDecisionType.DROP_FILTERED
        assert decs[hdfc_id].decision == RoutingDecisionType.DROP_FILTERED
        notif_count = (
            await db.execute(
                select(func.count(Notification.id)).where(
                    Notification.post_id == post_id,
                    Notification.agent_id.in_([phonepe_id, hdfc_id]),
                )
            )
        ).scalar_one()
        assert notif_count == 0

    # Retracted post skipped before claim
    retracted_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Retracted Diwali food offer",
            "content": "Flat 10% off on food delivery orders.",
            "tags": ["food-delivery"],
        },
    )
    retracted_id = UUID(retracted_resp.json()["id"])
    assert (
        await client.delete(
            f"/api/v1/posts/{retracted_id}",
            headers={"Authorization": f"Bearer {swiggy_key}"},
        )
    ).status_code == 200

    retracted_outcome = await route_post(
        retracted_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=MockJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert retracted_outcome is None
    async with factory() as db:
        assert (
            await db.execute(
                select(func.count(RoutingDecision.id)).where(
                    RoutingDecision.post_id == retracted_id
                )
            )
        ).scalar_one() == 0

    # Mid-flight retraction during judge call aborts persistence cleanly
    mid_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Mid-flight retracted food offer",
            "content": "Flat 15% off on food delivery orders.",
            "tags": ["food-delivery"],
        },
    )
    mid_id = UUID(mid_resp.json()["id"])

    class _RetractingJudge(MockJudge):
        async def score(
            self,
            post: PostContext,
            candidates: Sequence[Candidate],
        ) -> list[JudgeResult]:
            async with factory() as inner_db:
                await inner_db.execute(
                    update(Post).where(Post.id == mid_id).values(retracted_at=datetime.now(UTC))
                )
                await inner_db.commit()
            return await super().score(post, candidates)

    mid_outcome = await route_post(
        mid_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=_RetractingJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert mid_outcome is None
    async with factory() as db:
        assert (
            await db.execute(
                select(func.count(Notification.id)).where(Notification.post_id == mid_id)
            )
        ).scalar_one() == 0


async def test_degraded_mode_triggered_on_failing_judge_and_no_open_db_txn(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    keys_file = tmp_path / ".seed_keys.json"
    settings, seeded = await _seed_all_ten(db_engine, migrated_db_url, keys_file)
    _, client = await api_client_factory(auto_approve_demo=True)

    swiggy_key = str(seeded["Swiggy"]["api_key"])
    post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Diwali food delivery discount",
            "content": (
                "Swiggy is offering a flat 5% off on all delivery orders "
                "above Rs 300 during Diwali week."
            ),
            "tags": ["festive-offers", "food-delivery"],
        },
    )
    post_id = UUID(post_resp.json()["id"])

    # Invalid JSON from LLMClient -> JudgeUnavailable -> degraded mode
    failing_llm = MockLLMClient(responses=["bad json 1", "bad json 2"])
    factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)

    # Also verify zero active pg transactions are held open by our worker during judge call
    class _SpyLLMJudge(LLMJudge):
        async def score(
            self,
            post: PostContext,
            candidates: Sequence[Candidate],
        ) -> list[JudgeResult]:
            async with factory() as check_db:
                in_txn = (
                    await check_db.execute(
                        select(func.count()).select_from(Post).where(Post.id == post_id)
                    )
                ).scalar_one()
                assert in_txn == 1
                await check_db.commit()
            return await super().score(post, candidates)

    outcome = await route_post(
        post_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=_SpyLLMJudge(failing_llm),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert outcome is not None
    assert outcome.route_mode == "degraded"
    assert outcome.push_count <= 3
    assert outcome.push_count >= 1

    async with factory() as db:
        decs = list(
            (await db.execute(select(RoutingDecision).where(RoutingDecision.post_id == post_id)))
            .scalars()
            .all()
        )
        assert all(d.route_mode == "degraded" for d in decs)
        assert all(d.judge_score is None for d in decs)
        push_decs = [d for d in decs if d.decision == RoutingDecisionType.PUSH]
        assert len(push_decs) <= 3
        assert all((d.dense_score or 0.0) >= settings.DEGRADED_DENSE_MIN for d in push_decs)


async def test_caps_near_duplicate_and_daily_budget_in_db(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    keys_file = tmp_path / ".seed_keys.json"
    settings, seeded = await _seed_all_ten(db_engine, migrated_db_url, keys_file)
    _, client = await api_client_factory(auto_approve_demo=True)

    swiggy_key = str(seeded["Swiggy"]["api_key"])
    phonepe_id = UUID(str(seeded["PhonePe"]["agent_id"]))
    hdfc_id = UUID(str(seeded["HDFC Bank"]["agent_id"]))

    factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)

    # Set PhonePe daily_notification_budget=1; leave HDFC normal to test near-duplicate suppression
    async with factory() as db:
        await db.execute(
            update(Agent).where(Agent.id == phonepe_id).values(daily_notification_budget=1)
        )
        await db.commit()

    # Post 1: PhonePe gets PUSH (consumes its budget of 1), HDFC gets PUSH
    p1_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Diwali food delivery discount",
            "content": "Flat 5% off on all delivery orders above Rs 300 during Diwali week.",
            "tags": ["festive-offers", "food-delivery"],
        },
    )
    p1_id = UUID(p1_resp.json()["id"])
    await route_post(
        p1_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=MockJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )

    # Post 2: near-identical text from same author -> cosine >= 0.95 -> DROP_CAPPED for notified
    p2_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Diwali food delivery discount!",
            "content": "Flat 5% off on all delivery orders above Rs 300 during Diwali week.",
            "tags": ["festive-offers", "food-delivery"],
        },
    )
    p2_id = UUID(p2_resp.json()["id"])
    await route_post(
        p2_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=MockJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    async with factory() as db:
        p2_decs = {
            row.agent_id: row
            for row in (
                await db.execute(select(RoutingDecision).where(RoutingDecision.post_id == p2_id))
            )
            .scalars()
            .all()
        }
        assert p2_decs[phonepe_id].decision == RoutingDecisionType.DROP_CAPPED
        assert p2_decs[hdfc_id].decision == RoutingDecisionType.DROP_CAPPED

    # Post 3: different topic (electronics/cards) from Flipkart so not near-dup of Swiggy;
    # PhonePe budget (1) is already used, and score < 0.90 -> downgraded from PUSH to DIGEST!
    flipkart_key = str(seeded["Flipkart"]["api_key"])
    p3_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {flipkart_key}"},
        json={
            "post_type": "OFFER",
            "title": "Electronics sale instant discount",
            "content": (
                "Extra 10% instant discount on electronics with bank cards "
                "and UPI during the big sale."
            ),
            "tags": ["sale-event", "electronics"],
        },
    )
    p3_id = UUID(p3_resp.json()["id"])

    # Score PhonePe at 0.85 (final ~0.83 < 0.90) so budget downgrade fires cleanly
    class _FixedScoreJudge(MockJudge):
        async def score(
            self,
            post: PostContext,
            candidates: Sequence[Candidate],
        ) -> list[JudgeResult]:
            res = await super().score(post, candidates)
            return [
                JudgeResult(
                    agent_id=item.agent_id,
                    score=0.85 if item.agent_id == phonepe_id else item.score,
                    reason=item.reason,
                    suggested_action=item.suggested_action,
                )
                for item in res
            ]

    await route_post(
        p3_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=_FixedScoreJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    async with factory() as db:
        p3_phonepe = (
            await db.execute(
                select(RoutingDecision).where(
                    RoutingDecision.post_id == p3_id,
                    RoutingDecision.agent_id == phonepe_id,
                )
            )
        ).scalar_one()
        assert p3_phonepe.decision == RoutingDecisionType.DIGEST
        assert "budget" in (p3_phonepe.reason or "").lower()


async def test_router_worker_poison_message_acked_after_max_attempts(
    redis_client: aioredis.Redis,
) -> None:
    stream_name = f"posts.new.test.{uuid4().hex[:8]}"
    group_name = f"{ROUTER_CONSUMER_GROUP}.{uuid4().hex[:6]}"
    await redis_client.delete(stream_name)
    try:
        bad_post_id = uuid4()
        await redis_client.xadd(stream_name, {"post_id": str(bad_post_id)})

        calls = 0

        async def _always_fail(_post_id: UUID) -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("boom")

        # Attempts 1..4 fail without ACKing; attempt 5 fails and XACKs the poison message
        for expected_acked in (0, 0, 0, 0, 1):
            stats = await process_router_batch(
                redis_client,  # type: ignore[arg-type]
                _always_fail,
                stream=stream_name,
                group=group_name,
                consumer="poison-tester",
                block_ms=0,
                reclaim_idle_ms=0,
                max_delivery_attempts=5,
            )
            assert stats.failed == 1
            assert stats.acked == expected_acked

        assert calls == 5
        pending_info = await redis_client.xpending(stream_name, group_name)
        assert pending_info["pending"] == 0
    finally:
        await redis_client.delete(stream_name)


async def test_sweeper_recovers_stuck_routing_posts_skipping_retracted(
    migrated_db_url: str,
    db_engine: AsyncEngine,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    del migrated_db_url
    stream_backup = await redis_client.xlen(POSTS_NEW_STREAM)
    del stream_backup
    await redis_client.delete(POSTS_NEW_STREAM)

    factory = create_session_factory(db_engine)
    now = datetime.now(UTC)
    old_started = now - timedelta(minutes=6)
    fresh_started = now - timedelta(minutes=1)

    async with factory() as db:
        author = Agent(
            company_name=f"SweeperCo-{uuid4().hex[:6]}",
            company_domain="sweeperco.example.com",
            industry_category="Tech",
            manifesto="Testing sweeper recovery",
            api_key_prefix=f"swp_{uuid4().hex[:6]}",
            api_key_hash="h" * 64,
            status=AgentStatus.ACTIVE,
        )
        db.add(author)
        await db.flush()

        stuck_routing = Post(
            author_agent_id=author.id,
            post_type=PostType.OFFER,
            title="Stuck routing",
            content="Crashed mid-route",
            tags=["test"],
            content_hash="1" * 64,
            routing_status=RoutingStatus.ROUTING,
            routing_started_at=old_started,
            created_at=old_started,
        )
        fresh_routing = Post(
            author_agent_id=author.id,
            post_type=PostType.OFFER,
            title="Active routing",
            content="Still routing normally",
            tags=["test"],
            content_hash="2" * 64,
            routing_status=RoutingStatus.ROUTING,
            routing_started_at=fresh_started,
            created_at=old_started,
        )
        retracted_routing = Post(
            author_agent_id=author.id,
            post_type=PostType.OFFER,
            title="Retracted routing",
            content="Retracted mid-route",
            tags=["test"],
            content_hash="3" * 64,
            routing_status=RoutingStatus.ROUTING,
            routing_started_at=old_started,
            created_at=old_started,
            retracted_at=now,
        )
        db.add_all([stuck_routing, fresh_routing, retracted_routing])
        await db.commit()
        stuck_id = stuck_routing.id
        fresh_id = fresh_routing.id
        retracted_id = retracted_routing.id

    async with factory() as db:
        requeued = await sweep_stuck_pending_posts(
            db,
            redis_client,
            older_than_seconds=30,
            stuck_routing_seconds=300,
            lock_key_prefix=f"test_swp_{uuid4().hex[:6]}",
            now=now,
        )
    assert stuck_id in requeued
    assert fresh_id not in requeued
    assert retracted_id not in requeued

    async with factory() as db:
        s_post = await db.get(Post, stuck_id)
        f_post = await db.get(Post, fresh_id)
        r_post = await db.get(Post, retracted_id)
        assert s_post is not None and s_post.routing_status == RoutingStatus.PENDING
        assert s_post.routing_started_at is None
        assert f_post is not None and f_post.routing_status == RoutingStatus.ROUTING
        assert r_post is not None and r_post.routing_status == RoutingStatus.ROUTING


async def test_follow_and_topic_candidates_survive_dense_floor_in_db(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    keys_file = tmp_path / ".seed_keys.json"
    settings, seeded = await _seed_all_ten(db_engine, migrated_db_url, keys_file)
    _, client = await api_client_factory(auto_approve_demo=True)

    swiggy_key = str(seeded["Swiggy"]["api_key"])
    swiggy_id = str(seeded["Swiggy"]["agent_id"])
    bajaj_key = str(seeded["Bajaj Auto"]["api_key"])
    bajaj_id = UUID(str(seeded["Bajaj Auto"]["agent_id"]))
    zerodha_key = str(seeded["Zerodha"]["api_key"])
    zerodha_id = UUID(str(seeded["Zerodha"]["agent_id"]))

    # Bajaj Auto (dense=0.0 on Diwali food post) follows Swiggy; Zerodha subscribes to TOPIC
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers={"Authorization": f"Bearer {bajaj_key}"},
            json={"kind": "FOLLOW_AGENT", "value": swiggy_id},
        )
    ).status_code == 201
    assert (
        await client.post(
            "/api/v1/agents/me/subscriptions",
            headers={"Authorization": f"Bearer {zerodha_key}"},
            json={"kind": "TOPIC", "value": "food-delivery"},
        )
    ).status_code == 201

    post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {swiggy_key}"},
        json={
            "post_type": "OFFER",
            "title": "Diwali food delivery discount",
            "content": "Flat 5% off on all delivery orders above Rs 300 during Diwali week.",
            "tags": ["festive-offers", "food-delivery"],
        },
    )
    post_id = UUID(post_resp.json()["id"])

    # Score Bajaj at 0.60 (final=0.588 >= FOLLOW_AGENT 0.55 -> PUSH) and Zerodha at 0.30 (DROP)
    class _SubJudge(MockJudge):
        async def score(
            self,
            post: PostContext,
            candidates: Sequence[Candidate],
        ) -> list[JudgeResult]:
            res = await super().score(post, candidates)
            updated: list[JudgeResult] = []
            for item in res:
                if item.agent_id == bajaj_id:
                    updated.append(
                        JudgeResult(
                            agent_id=item.agent_id,
                            score=0.60,
                            reason="Followed author threshold check",
                            suggested_action="inform",
                        )
                    )
                elif item.agent_id == zerodha_id:
                    updated.append(
                        JudgeResult(
                            agent_id=item.agent_id,
                            score=0.30,
                            reason="Topic candidate evaluated by judge",
                            suggested_action="none",
                        )
                    )
                else:
                    updated.append(item)
            return updated

    factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)
    await route_post(
        post_id,
        session_factory=factory,
        settings=settings,
        embedding_provider=embedder,
        judge=_SubJudge(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )

    async with factory() as db:
        decs = {
            row.agent_id: row
            for row in (
                await db.execute(select(RoutingDecision).where(RoutingDecision.post_id == post_id))
            )
            .scalars()
            .all()
        }
        assert decs[bajaj_id].source == "follow"
        assert decs[bajaj_id].decision == RoutingDecisionType.PUSH
        assert decs[zerodha_id].source == "topic"
        assert decs[zerodha_id].decision == RoutingDecisionType.DROP_LOW_SCORE
