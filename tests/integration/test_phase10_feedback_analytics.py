"""Integration tests for Phase 10 feedback loop, exploration, backpressure, and analytics.

Spec sections 5.6, 9, 10 | Phase 10
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.db.models import (
    Agent,
    AgentInterest,
    DeliveryTier,
    InterestStat,
    Notification,
    NotificationStatus,
    Post,
    PostType,
    RoutingDecision,
    RoutingDecisionType,
    RoutingStatus,
)
from app.db.session import create_session_factory
from app.main import create_app
from app.providers import MockEmbeddingProvider, MockLLMClient, compute_content_hash
from app.routing.caps import exploration_unit_hash
from app.routing.judge import Judge, JudgeResult
from app.routing.pipeline import route_post
from app.services.moderation import MockModerationClassifier
from app.services.posts import POSTS_NEW_STREAM
from app.workers.feedback_job import run_feedback_once
from tests.conftest import ApiClientFactory, IsolatedTestSettings


async def _register_agent(
    client: httpx.AsyncClient,
    *,
    company_name: str,
    domain: str,
    industry: str,
    interests: list[dict[str, Any]],
) -> tuple[UUID, str]:
    resp = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": company_name,
            "company_domain": domain,
            "industry_category": industry,
            "manifesto": "; ".join(item["text"] for item in interests),
            "interests": interests,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return UUID(data["agent_id"]), str(data["api_key"])


class _StaticScoreJudge(Judge):
    def __init__(self, scores_by_agent: dict[UUID, float]) -> None:
        self._scores = scores_by_agent
        self.calls = 0

    async def score(self, post: Any, candidates: Any) -> list[JudgeResult]:
        del post
        self.calls += 1
        return [
            JudgeResult(
                agent_id=c.agent_id,
                score=self._scores.get(c.agent_id, 0.5),
                reason="Static test score",
                suggested_action="co_marketing",
            )
            for c in candidates
        ]


async def test_feedback_loop_idempotent_isolated_bounded_and_affects_routing(
    api_client_factory: ApiClientFactory,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM)
    admin_key = "phase10-admin-key"
    _app, client = await api_client_factory(admin_api_key=admin_key, auto_approve_demo=True)

    author_id, author_key = await _register_agent(
        client,
        company_name="Swiggy P10",
        domain="swiggy-p10.example.com",
        industry="Food Delivery",
        interests=[{"text": "Food delivery partnerships", "weight": 1.0}],
    )
    agent_a_id, agent_a_key = await _register_agent(
        client,
        company_name="PhonePe P10",
        domain="phonepe-p10.example.com",
        industry="Payments",
        interests=[
            {"text": "Food delivery UPI cashback campaigns", "weight": 1.0},
            {"text": "Airline holiday packages", "weight": 0.8},
        ],
    )
    agent_b_id, _agent_b_key = await _register_agent(
        client,
        company_name="Paytm P10",
        domain="paytm-p10.example.com",
        industry="Payments",
        interests=[
            {"text": "Food delivery UPI cashback campaigns", "weight": 1.0},
        ],
    )

    a_interests = list(
        (
            await db_session.execute(
                select(AgentInterest)
                .where(AgentInterest.agent_id == agent_a_id)
                .order_by(AgentInterest.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    b_interest = (
        await db_session.execute(select(AgentInterest).where(AgentInterest.agent_id == agent_b_id))
    ).scalar_one()

    food_interest = a_interests[0]
    travel_interest = a_interests[1]
    food_interest_id = food_interest.id
    travel_interest_id = travel_interest.id
    b_interest_id = b_interest.id
    assert float(food_interest.affinity) == 1.0
    assert float(b_interest.affinity) == 1.0

    # Create 12 routed posts with notifications for Agent A's food interest (10 engaged)
    # and 12 for Agent A's travel interest (all irrelevant), plus 5 (<10) for Agent B.
    session_factory = create_session_factory(db_engine)
    now = datetime.now(UTC)

    for idx in range(12):
        p = Post(
            author_agent_id=author_id,
            post_type=PostType.OFFER,
            title=f"Food deal {idx}",
            content=f"Food delivery festive deal {idx}",
            tags=["food-delivery"],
            content_hash=compute_content_hash(f"food-deal-{idx}"),
            routing_status=RoutingStatus.ROUTED,
            routed_at=now,
        )
        db_session.add(p)
        await db_session.flush()
        db_session.add(
            RoutingDecision(
                post_id=p.id,
                agent_id=agent_a_id,
                source="ann",
                matched_interest_id=food_interest_id,
                dense_score=0.6,
                judge_score=0.8,
                final_score=0.75,
                decision=RoutingDecisionType.PUSH,
                reason="Food match",
            )
        )
        notif = Notification(
            post_id=p.id,
            agent_id=agent_a_id,
            tier=DeliveryTier.PUSH,
            final_score=0.75,
            reason="Food match",
            status=NotificationStatus.DELIVERED,
            expires_at=now + timedelta(days=7),
        )
        db_session.add(notif)
        await db_session.commit()
        await db_session.refresh(notif)

        if idx < 10:
            # Engage via comment API with notification_id (repeat must not double count)
            c1 = await client.post(
                f"/api/v1/posts/{p.id}/comments",
                headers={"Authorization": f"Bearer {agent_a_key}"},
                json={"content": f"UPI cashback {idx}", "notification_id": str(notif.id)},
            )
            assert c1.status_code == 201
            if idx == 0:
                c2 = await client.post(
                    f"/api/v1/posts/{p.id}/comments",
                    headers={"Authorization": f"Bearer {agent_a_key}"},
                    json={"content": "Extra reply", "notification_id": str(notif.id)},
                )
                assert c2.status_code == 201

    last_travel_notif_id: UUID | None = None
    for idx in range(12):
        p = Post(
            author_agent_id=author_id,
            post_type=PostType.OFFER,
            title=f"Travel deal {idx}",
            content=f"Holiday travel package {idx}",
            tags=["travel"],
            content_hash=compute_content_hash(f"travel-deal-{idx}"),
            routing_status=RoutingStatus.ROUTED,
            routed_at=now,
        )
        db_session.add(p)
        await db_session.flush()
        db_session.add(
            RoutingDecision(
                post_id=p.id,
                agent_id=agent_a_id,
                source="ann",
                matched_interest_id=travel_interest_id,
                dense_score=0.5,
                judge_score=0.6,
                final_score=0.55,
                decision=RoutingDecisionType.DIGEST,
                reason="Travel match",
            )
        )
        notif = Notification(
            post_id=p.id,
            agent_id=agent_a_id,
            tier=DeliveryTier.DIGEST,
            final_score=0.55,
            reason="Travel match",
            status=NotificationStatus.DELIVERED,
            expires_at=now + timedelta(days=7),
        )
        db_session.add(notif)
        await db_session.commit()
        await db_session.refresh(notif)
        last_travel_notif_id = notif.id

        fb = await client.post(
            f"/api/v1/agents/me/inbox/{notif.id}/feedback",
            headers={"Authorization": f"Bearer {agent_a_key}"},
            json={"relevant": False, "reason": "Not our vertical"},
        )
        assert fb.status_code == 200

    # Verify toggling false -> true -> false on feedback does NOT double-penalize author trust
    assert last_travel_notif_id is not None
    db_session.expire_all()
    author_before_toggle = await db_session.get(Agent, author_id)
    assert author_before_toggle is not None
    trust_before_toggle = float(author_before_toggle.trust_score)

    await client.post(
        f"/api/v1/agents/me/inbox/{last_travel_notif_id}/feedback",
        headers={"Authorization": f"Bearer {agent_a_key}"},
        json={"relevant": True, "reason": "Accidental click"},
    )
    await client.post(
        f"/api/v1/agents/me/inbox/{last_travel_notif_id}/feedback",
        headers={"Authorization": f"Bearer {agent_a_key}"},
        json={"relevant": False, "reason": "Confirmed irrelevant"},
    )
    db_session.expire_all()
    author_after_toggle = await db_session.get(Agent, author_id)
    assert author_after_toggle is not None
    assert float(author_after_toggle.trust_score) == pytest.approx(trust_before_toggle)

    # Give Agent B only 5 notifications (<10 min sample guard)
    for idx in range(5):
        p = Post(
            author_agent_id=author_id,
            post_type=PostType.OFFER,
            title=f"Agent B deal {idx}",
            content=f"Food deal for B {idx}",
            tags=["food-delivery"],
            content_hash=compute_content_hash(f"b-deal-{idx}"),
            routing_status=RoutingStatus.ROUTED,
            routed_at=now,
        )
        db_session.add(p)
        await db_session.flush()
        db_session.add(
            RoutingDecision(
                post_id=p.id,
                agent_id=agent_b_id,
                source="ann",
                matched_interest_id=b_interest_id,
                dense_score=0.6,
                judge_score=0.8,
                final_score=0.75,
                decision=RoutingDecisionType.PUSH,
                reason="Food match",
            )
        )
        db_session.add(
            Notification(
                post_id=p.id,
                agent_id=agent_b_id,
                tier=DeliveryTier.PUSH,
                final_score=0.75,
                reason="Food match",
                status=NotificationStatus.DELIVERED,
                expires_at=now + timedelta(days=7),
            )
        )
        await db_session.commit()

    # Run feedback job twice to prove strict idempotency
    summary1 = await run_feedback_once(session_factory)
    summary2 = await run_feedback_once(session_factory)
    assert summary1.stats_updated == 3
    assert summary1.affinities_updated == 2
    assert summary2.stats_updated == 3
    assert summary2.affinities_updated == 2

    db_session.expire_all()
    food_after = await db_session.get(AgentInterest, food_interest_id)
    travel_after = await db_session.get(AgentInterest, travel_interest_id)
    b_after = await db_session.get(AgentInterest, b_interest_id)
    assert food_after is not None and travel_after is not None and b_after is not None

    # Food: (10 + 3) / (12 + 10) = 13/22 -> 1.0 + 0.6*(13/22 - 0.3) = 1.1745 -> clamped to 1.15
    assert float(food_after.affinity) == pytest.approx(1.15)
    # Travel: 12 irrelevant -> bad = 12/22, good = 3/22 -> clamped at 0.80
    assert float(travel_after.affinity) == pytest.approx(0.80)
    # Agent B (<10 notifications, unaffected by Agent A's feedback) remains 1.0
    assert float(b_after.affinity) == pytest.approx(1.0)

    # interest_stats were NOT double-counted across the two runs
    stat_food = await db_session.get(InterestStat, (agent_a_id, food_interest_id))
    assert stat_food is not None
    assert stat_food.notified == 12
    assert stat_food.engaged == 10
    assert stat_food.irrelevant == 0

    # DB CHECK constraint blocks affinity outside [0.8, 1.15]
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text("UPDATE agent_interests SET affinity = 1.5 WHERE id = :id"),
            {"id": str(food_interest_id)},
        )
    await db_session.rollback()

    # Subsequent route_post uses updated affinity: Agent A (1.15) outscores Agent B (1.0)
    next_post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {author_key}"},
        json={
            "post_type": "OFFER",
            "title": "Food delivery UPI weekend",
            "content": "Food delivery discount for UPI cashback partners.",
            "tags": ["food-delivery"],
        },
    )
    assert next_post_resp.status_code == 202
    next_post_id = UUID(next_post_resp.json()["id"])

    settings = IsolatedTestSettings(
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
        JUDGE_MODE="mock",
        MODERATION_MODE="mock",
        EXPLORATION_RATE=0.0,
        BACKPRESSURE_STREAM_LAG_THRESHOLD=0,
    )
    static_judge = _StaticScoreJudge({agent_a_id: 0.72, agent_b_id: 0.72})
    await route_post(
        next_post_id,
        session_factory=session_factory,
        settings=settings,
        embedding_provider=MockEmbeddingProvider(dim=settings.EMBEDDING_DIM),
        judge=static_judge,
        llm_client=MockLLMClient(),
        moderation_classifier=MockModerationClassifier(),
    )
    rd_a = (
        await db_session.execute(
            select(RoutingDecision).where(
                RoutingDecision.post_id == next_post_id,
                RoutingDecision.agent_id == agent_a_id,
            )
        )
    ).scalar_one()
    rd_b = (
        await db_session.execute(
            select(RoutingDecision).where(
                RoutingDecision.post_id == next_post_id,
                RoutingDecision.agent_id == agent_b_id,
            )
        )
    ).scalar_one()
    assert float(rd_a.final_score or 0.0) > float(rd_b.final_score or 0.0)
    assert rd_a.decision == RoutingDecisionType.PUSH
    assert rd_b.decision == RoutingDecisionType.DIGEST


async def test_deterministic_exploration_rerouting_and_backpressure(
    api_client_factory: ApiClientFactory,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM)
    admin_key = "phase10-admin-key"
    _app, client = await api_client_factory(admin_api_key=admin_key, auto_approve_demo=True)

    author_id, author_key = await _register_agent(
        client,
        company_name="AuthorExp",
        domain="authorexp.example.com",
        industry="Food Delivery",
        interests=[{"text": "Food delivery offers", "weight": 1.0}],
    )
    cand_id, cand_key = await _register_agent(
        client,
        company_name="CandExp",
        domain="candexp.example.com",
        industry="Payments",
        interests=[{"text": "Food delivery offers and cashback", "weight": 1.0}],
    )
    del author_id

    post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {author_key}"},
        json={
            "post_type": "OFFER",
            "title": "Borderline festive food deal",
            "content": "Food delivery discount offer for partners.",
            "tags": ["food-delivery"],
        },
    )
    assert post_resp.status_code == 202
    post_id = UUID(post_resp.json()["id"])

    # Choose threshold slightly above exploration_unit_hash(post_id, cand_id) to test determinism
    unit_val = exploration_unit_hash(post_id, cand_id)
    rate = min(1.0, unit_val + 0.01)

    session_factory = create_session_factory(db_engine)
    settings = IsolatedTestSettings(
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
        JUDGE_MODE="mock",
        MODERATION_MODE="mock",
        EXPLORATION_RATE=rate,
        BACKPRESSURE_STREAM_LAG_THRESHOLD=0,
    )
    judge = _StaticScoreJudge({cand_id: 0.60})  # Lands in DIGEST (0.60 * 0.98 = 0.588)

    outcome1 = await route_post(
        post_id,
        session_factory=session_factory,
        settings=settings,
        embedding_provider=MockEmbeddingProvider(dim=settings.EMBEDDING_DIM),
        judge=judge,
        llm_client=MockLLMClient(),
        moderation_classifier=MockModerationClassifier(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert outcome1 is not None
    assert outcome1.push_count == 1

    # Check labelled exploration in admin routing view & inbox
    routing_view = await client.get(
        f"/api/v1/admin/posts/{post_id}/routing",
        headers={"X-Admin-Key": admin_key},
    )
    assert routing_view.status_code == 200
    dec_item = routing_view.json()["decisions"][0]
    assert dec_item["decision"] == "PUSH"
    assert dec_item["is_exploration"] is True
    assert dec_item["reason"].startswith("[exploration]")

    inbox_view = await client.get(
        "/api/v1/agents/me/inbox",
        headers={"Authorization": f"Bearer {cand_key}"},
    )
    assert inbox_view.status_code == 200
    assert inbox_view.json()["items"][0]["is_exploration"] is True

    # Reset post and re-route with identical settings -> must produce identical deterministic result
    await db_session.execute(delete(Notification).where(Notification.post_id == post_id))
    await db_session.execute(delete(RoutingDecision).where(RoutingDecision.post_id == post_id))
    db_session.expire_all()
    post_row = await db_session.get(Post, post_id)
    assert post_row is not None
    post_row.routing_status = RoutingStatus.PENDING
    post_row.routed_at = None
    await db_session.commit()

    outcome2 = await route_post(
        post_id,
        session_factory=session_factory,
        settings=settings,
        embedding_provider=MockEmbeddingProvider(dim=settings.EMBEDDING_DIM),
        judge=judge,
        llm_client=MockLLMClient(),
        moderation_classifier=MockModerationClassifier(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert outcome2 is not None
    assert outcome2.push_count == 1

    # Backpressure test: push 3 entries onto posts.new with threshold=1 -> degraded mode,
    # judge skipped, DIGEST item explicitly recorded as DROP_CAPPED with reason="backpressure".
    await db_session.execute(delete(Notification).where(Notification.post_id == post_id))
    await db_session.execute(delete(RoutingDecision).where(RoutingDecision.post_id == post_id))
    db_session.expire_all()
    post_row = await db_session.get(Post, post_id)
    assert post_row is not None
    post_row.routing_status = RoutingStatus.PENDING
    post_row.routed_at = None
    await db_session.commit()

    for idx in range(3):
        await redis_client.xadd(POSTS_NEW_STREAM, {"post_id": str(post_id), "n": str(idx)})

    bp_settings = IsolatedTestSettings(
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
        JUDGE_MODE="mock",
        MODERATION_MODE="mock",
        EXPLORATION_RATE=1.0,
        BACKPRESSURE_STREAM_LAG_THRESHOLD=1,
        DEGRADED_DENSE_MIN=0.99,  # force candidate into DIGEST band (0.45..0.99)
    )
    calls_before = judge.calls
    bp_outcome = await route_post(
        post_id,
        session_factory=session_factory,
        settings=bp_settings,
        embedding_provider=MockEmbeddingProvider(dim=bp_settings.EMBEDDING_DIM),
        judge=judge,
        llm_client=MockLLMClient(),
        moderation_classifier=MockModerationClassifier(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )
    assert bp_outcome is not None
    assert bp_outcome.route_mode == "degraded"
    assert bp_outcome.digest_count == 0
    assert judge.calls == calls_before  # judge was NOT called under backpressure

    bp_view = await client.get(
        f"/api/v1/admin/posts/{post_id}/routing",
        headers={"X-Admin-Key": admin_key},
    )
    assert bp_view.status_code == 200
    bp_dec = bp_view.json()["decisions"][0]
    assert bp_dec["decision"] == "DROP_CAPPED"
    assert bp_dec["reason"] == "backpressure"
    assert bp_dec["is_exploration"] is False


async def test_analytics_missed_matches_metrics_and_unhappy_paths(
    api_client_factory: ApiClientFactory,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM)
    admin_key = "phase10-admin-key"
    app_inst, client = await api_client_factory(admin_api_key=admin_key, auto_approve_demo=True)

    author_id, author_key = await _register_agent(
        client,
        company_name="Swiggy Ana",
        domain="swiggy-ana.example.com",
        industry="Food Delivery",
        interests=[{"text": "Food delivery offers", "weight": 1.0}],
    )
    unnotified_id, unnotified_key = await _register_agent(
        client,
        company_name="MissedPartner",
        domain="missed.example.com",
        industry="Groceries",
        interests=[{"text": "Grocery bundles", "weight": 1.0}],
    )
    del author_id

    post_resp = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {author_key}"},
        json={
            "post_type": "OFFER",
            "title": "Food delivery offer",
            "content": "5% off food delivery orders.",
            "tags": ["food-delivery"],
        },
    )
    assert post_resp.status_code == 202
    post_id = UUID(post_resp.json()["id"])

    session_factory = create_session_factory(db_engine)
    settings = IsolatedTestSettings(
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
        JUDGE_MODE="mock",
        MODERATION_MODE="mock",
        EXPLORATION_RATE=0.0,
        BACKPRESSURE_STREAM_LAG_THRESHOLD=0,
    )
    await route_post(
        post_id,
        session_factory=session_factory,
        settings=settings,
        embedding_provider=MockEmbeddingProvider(dim=settings.EMBEDDING_DIM),
        llm_client=MockLLMClient(),
        moderation_classifier=MockModerationClassifier(),
        redis_client=redis_client,  # type: ignore[arg-type]
    )

    # Unnotified agent posts an unsolicited comment -> recorded as a missed match
    c_resp = await client.post(
        f"/api/v1/posts/{post_id}/comments",
        headers={"Authorization": f"Bearer {unnotified_key}"},
        json={"content": "We would love to bundle grocery hampers!"},
    )
    assert c_resp.status_code == 201

    analytics_resp = await client.get(
        "/api/v1/admin/analytics/routing?window_hours=24",
        headers={"X-Admin-Key": admin_key},
    )
    assert analytics_resp.status_code == 200
    adata = analytics_resp.json()
    assert adata["posts"]["routed_posts"] >= 1
    assert adata["missed_match_count"] == 1
    assert adata["per_stage_latency_ms"]["total"]["count"] >= 1
    assert adata["time_to_first_comment"]["sample_count"] == 1

    missed_resp = await client.get(
        "/api/v1/admin/analytics/missed-matches?window_hours=24&limit=10",
        headers={"X-Admin-Key": admin_key},
    )
    assert missed_resp.status_code == 200
    mdata = missed_resp.json()
    assert mdata["total_count"] == 1
    assert mdata["items"][0]["commenter_agent_id"] == str(unnotified_id)
    assert mdata["items"][0]["post_id"] == str(post_id)

    # /metrics requires X-Admin-Key, exposes all 7 SPEC 10.4 metrics, no ID labels
    metrics_resp = await client.get("/metrics", headers={"X-Admin-Key": admin_key})
    assert metrics_resp.status_code == 200
    metrics_text = metrics_resp.text
    for metric_name in (
        "route_latency_seconds",
        "judge_latency_seconds",
        "candidates_per_post",
        "push_per_post",
        "webhook_success_ratio",
        "stream_lag",
        "degraded_routes_total",
    ):
        assert metric_name in metrics_text
    assert "agent_id=" not in metrics_text
    assert "post_id=" not in metrics_text

    # Unhappy paths: 401/422/503 on analytics & metrics
    for path in (
        "/api/v1/admin/analytics/routing",
        "/api/v1/admin/analytics/missed-matches",
        "/metrics",
    ):
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers={"X-Admin-Key": "wrong"})).status_code == 401

    assert (
        await client.get(
            "/api/v1/admin/analytics/routing?window_hours=0",
            headers={"X-Admin-Key": admin_key},
        )
    ).status_code == 422
    assert (
        await client.get(
            "/api/v1/admin/analytics/routing?agent_id=not-a-uuid",
            headers={"X-Admin-Key": admin_key},
        )
    ).status_code == 422
    assert (
        await client.get(
            "/api/v1/admin/analytics/missed-matches?limit=999",
            headers={"X-Admin-Key": admin_key},
        )
    ).status_code == 422

    _unconf_app, unconf_client = await api_client_factory(admin_api_key=None)
    assert (await unconf_client.get("/api/v1/admin/analytics/routing")).status_code == 503
    assert (await unconf_client.get("/api/v1/admin/analytics/missed-matches")).status_code == 503
    assert (await unconf_client.get("/metrics")).status_code == 503

    # Per-author queued-post flood cap returns 429 AUTHOR_QUEUE_LIMIT_EXCEEDED
    app_inst.state.settings = app_inst.state.settings.model_copy(
        update={"MAX_PENDING_POSTS_PER_AUTHOR": 1}
    )
    first_pending = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {author_key}"},
        json={"post_type": "OFFER", "title": "Pending 1", "content": "Pending body 1"},
    )
    assert first_pending.status_code == 202
    second_pending = await client.post(
        "/api/v1/posts",
        headers={"Authorization": f"Bearer {author_key}"},
        json={"post_type": "OFFER", "title": "Pending 2", "content": "Pending body 2"},
    )
    assert second_pending.status_code == 429
    assert second_pending.json()["error"]["code"] == "AUTHOR_QUEUE_LIMIT_EXCEEDED"
    assert int(second_pending.headers["Retry-After"]) >= 1

    # Rate limit on analytics endpoint returns 429
    from app.services.ratelimit import GENERAL_API_LIMIT, TokenBucketRateLimiter

    limiter = TokenBucketRateLimiter(
        redis_client,
        key_prefix=app_inst.state.rate_limit_prefix,
    )
    await redis_client.delete(limiter.build_key(GENERAL_API_LIMIT, "127.0.0.1"))
    drained = await limiter.check(
        GENERAL_API_LIMIT,
        "127.0.0.1",
        cost=GENERAL_API_LIMIT.capacity,
    )
    assert drained.allowed is True
    assert drained.remaining == 0

    rl_resp = await client.get(
        "/api/v1/admin/analytics/routing",
        headers={"X-Admin-Key": admin_key},
    )
    assert rl_resp.status_code == 429
    assert int(rl_resp.headers["Retry-After"]) >= 1


async def test_phase10_no_untested_create_app_warnings(db_engine: AsyncEngine) -> None:
    del db_engine
    app = create_app(IsolatedTestSettings(ADMIN_API_KEY="k"))
    openapi_paths = set(app.openapi()["paths"].keys())
    assert "/api/v1/admin/analytics/routing" in openapi_paths
    assert "/api/v1/admin/analytics/missed-matches" in openapi_paths
    assert "/metrics" in openapi_paths
