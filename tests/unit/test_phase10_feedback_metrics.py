"""Unit tests for Phase 10 feedback affinity, collusion guard, exploration, and judge cache.

Spec sections 9, 10 | Phase 10
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.config import Settings
from app.db.models import AgentStatus, PostType, RoutingDecisionType
from app.metrics import measure_stream_lag
from app.providers import LLMClient
from app.routing.candidates import Candidate, PostContext
from app.routing.caps import apply_caps, exploration_unit_hash
from app.routing.judge import LLMJudge
from app.routing.scoring import ScoredCandidate
from app.services.feedback import (
    AFFINITY_MAX,
    AFFINITY_MIN,
    _find_discounted_mutual_engagements,
    _RawNotifSignal,
    clamp_affinity,
    compute_interest_affinity,
)


def _post_context(post_id: UUID | None = None, content_hash: str = "h" * 64) -> PostContext:
    return PostContext(
        post_id=post_id or uuid4(),
        author_agent_id=uuid4(),
        author_company_name="Swiggy",
        author_industry_category="Food Delivery",
        author_trust_score=0.8,
        post_type=PostType.OFFER,
        title="Diwali offer",
        content="5% off food deliveries",
        tags=("festive-offers",),
        source_url=None,
        content_hash=content_hash,
        embedding=[0.1, 0.2],
        embedding_model="mock-concept-v1",
        expires_at=None,
        created_at=datetime.now(UTC),
    )


def _candidate(
    agent_id: UUID | None = None,
    *,
    interests: tuple[str, ...] = ("UPI cashback on food",),
    budget: int = 30,
) -> Candidate:
    return Candidate(
        agent_id=agent_id or uuid4(),
        company_name="Partner",
        industry_category="Payments",
        agent_status=AgentStatus.ACTIVE,
        daily_notification_budget=budget,
        source="ann",
        sources=("ann",),
        matched_interest_id=uuid4(),
        matched_interest_text=interests[0] if interests else None,
        interest_weight=1.0,
        interest_affinity=1.0,
        dense_score=0.50,
        rank_score=0.50,
        interests=interests,
    )


def test_affinity_formula_worked_checks_and_bounds() -> None:
    # SPEC 9.2 worked check 1: 40 notified, 20 engaged, 0 irrelevant -> ~1.10 (1.096)
    boosted = compute_interest_affinity(
        notified=40,
        engaged=20,
        positive_feedback=0,
        irrelevant=0,
    )
    assert boosted == pytest.approx(1.096, abs=1e-4)
    assert AFFINITY_MIN <= boosted <= AFFINITY_MAX

    # SPEC 9.2 worked check 2: 40 notified, 0 engaged, 20 irrelevant -> clamps at 0.80
    penalized = compute_interest_affinity(
        notified=40,
        engaged=0,
        positive_feedback=0,
        irrelevant=20,
    )
    assert penalized == 0.80

    # Extreme upper bound clamps at 1.15
    maxed = compute_interest_affinity(
        notified=1000,
        engaged=1000,
        positive_feedback=0,
        irrelevant=0,
    )
    assert maxed == 1.15

    assert clamp_affinity(float("nan")) == 1.0
    assert clamp_affinity(float("inf")) == 1.0
    assert clamp_affinity(0.1) == 0.80
    assert clamp_affinity(2.5) == 1.15


def test_collusion_guard_discounts_excess_mutual_daily_engagements() -> None:
    a = uuid4()
    b = uuid4()
    c = uuid4()
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)

    signals: list[_RawNotifSignal] = []
    # A engages on 4 of B's posts on the same UTC day; B engages on 1 of A's posts -> mutual!
    ab_ids = [uuid4() for _ in range(4)]
    for idx, nid in enumerate(ab_ids):
        signals.append(
            _RawNotifSignal(
                notification_id=nid,
                agent_id=a,
                interest_id=uuid4(),
                current_affinity=1.0,
                post_author_id=b,
                engaged_at=now.replace(minute=idx),
                engaged_valid=True,
                feedback_relevant=None,
            )
        )
    ba_id = uuid4()
    signals.append(
        _RawNotifSignal(
            notification_id=ba_id,
            agent_id=b,
            interest_id=uuid4(),
            current_affinity=1.0,
            post_author_id=a,
            engaged_at=now.replace(minute=10),
            engaged_valid=True,
            feedback_relevant=None,
        )
    )
    # One-way engagements from A on C's posts (C never engages on A) must NOT be discounted
    ac_ids = [uuid4() for _ in range(5)]
    for idx, nid in enumerate(ac_ids):
        signals.append(
            _RawNotifSignal(
                notification_id=nid,
                agent_id=a,
                interest_id=uuid4(),
                current_affinity=1.0,
                post_author_id=c,
                engaged_at=now.replace(minute=20 + idx),
                engaged_valid=True,
                feedback_relevant=None,
            )
        )

    discounted = _find_discounted_mutual_engagements(signals, max_mutual_per_pair_per_day=2)
    assert discounted == set(ab_ids[2:])
    assert ba_id not in discounted
    assert not (discounted & set(ac_ids))


def test_deterministic_exploration_respects_mode_budget_and_caps() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        MAX_RECIPIENTS_PUSH=5,
        MAX_RECIPIENTS_DIGEST=100,
        EXPLORATION_RATE=0.03,
    )
    post = _post_context()

    # Build 200 DIGEST candidates and verify deterministic promotion (~3%, repeatable)
    scored = [
        ScoredCandidate(
            candidate=_candidate(),
            dense_score=0.50,
            judge_score=0.52,
            final_score=0.52,
            decision=RoutingDecisionType.DIGEST,
            reason="Borderline match",
            route_mode="normal",
        )
        for _ in range(200)
    ]

    first = apply_caps(
        scored,
        post=post,
        settings=settings,
        used_budget_by_agent={},
        route_mode="normal",
        exploration_rate=0.03,
    )
    second = apply_caps(
        scored,
        post=post,
        settings=settings,
        used_budget_by_agent={},
        route_mode="normal",
        exploration_rate=0.03,
    )
    assert [(x.candidate.agent_id, x.decision, x.is_exploration) for x in first] == [
        (x.candidate.agent_id, x.decision, x.is_exploration) for x in second
    ]

    promoted = [x for x in first if x.is_exploration]
    assert all(x.decision == RoutingDecisionType.PUSH for x in promoted)
    assert all(x.reason.startswith("[exploration]") for x in promoted)
    assert len(promoted) <= 8  # push_cap at trust 0.8 = ceil(5 * 1.3) = 7

    # Degraded mode NEVER promotes exploration even at rate=1.0
    degraded = apply_caps(
        scored[:5],
        post=post,
        settings=settings,
        used_budget_by_agent={},
        route_mode="degraded",
        exploration_rate=1.0,
    )
    assert not any(x.is_exploration for x in degraded)
    assert all(x.decision == RoutingDecisionType.DIGEST for x in degraded)

    # Budget-exhausted agent is NEVER promoted to exploration PUSH
    exhausted_cand = _candidate(budget=5)
    exhausted_scored = [
        ScoredCandidate(
            candidate=exhausted_cand,
            dense_score=0.50,
            judge_score=0.52,
            final_score=0.52,
            decision=RoutingDecisionType.DIGEST,
            reason="Borderline match",
            route_mode="normal",
        )
    ]
    budget_checked = apply_caps(
        exhausted_scored,
        post=post,
        settings=settings,
        used_budget_by_agent={exhausted_cand.agent_id: 5},
        route_mode="normal",
        exploration_rate=1.0,
    )
    assert budget_checked[0].decision == RoutingDecisionType.DIGEST
    assert budget_checked[0].is_exploration is False

    # Check exploration_unit_hash is deterministic and bounded in [0, 1)
    h1 = exploration_unit_hash(post.post_id, exhausted_cand.agent_id)
    h2 = exploration_unit_hash(post.post_id, exhausted_cand.agent_id)
    assert h1 == h2
    assert 0.0 <= h1 < 1.0


def test_backpressure_records_digest_as_drop_capped_with_backpressure_reason() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    post = _post_context()
    scored = [
        ScoredCandidate(
            candidate=_candidate(),
            dense_score=0.70,
            judge_score=None,
            final_score=0.70,
            decision=RoutingDecisionType.PUSH,
            reason="Degraded PUSH",
            route_mode="degraded",
        ),
        ScoredCandidate(
            candidate=_candidate(),
            dense_score=0.50,
            judge_score=None,
            final_score=0.50,
            decision=RoutingDecisionType.DIGEST,
            reason="Degraded DIGEST",
            route_mode="degraded",
        ),
    ]
    res = apply_caps(
        scored,
        post=post,
        settings=settings,
        used_budget_by_agent={},
        route_mode="degraded",
        exploration_rate=1.0,
        backpressure_active=True,
    )
    by_decision = {item.decision: item for item in res}
    assert RoutingDecisionType.PUSH in by_decision
    assert RoutingDecisionType.DIGEST not in by_decision
    assert RoutingDecisionType.DROP_CAPPED in by_decision
    assert by_decision[RoutingDecisionType.DROP_CAPPED].reason == "backpressure"
    assert not any(item.is_exploration for item in res)


class _MemCache:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        del ex
        self.store[key] = value
        return True


async def test_judge_cache_hit_and_invalidation_on_interest_change() -> None:
    cache = _MemCache()
    agent_id = uuid4()

    class _DynamicLLM(LLMClient):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def model_name(self) -> str:
            return "judge-test-v1"

        async def _complete_raw(
            self,
            system: str,
            user: str,
            schema: type[Any],
            *,
            attempt: int,
            repair_instruction: str | None = None,
        ) -> str:
            del system, user, schema, attempt, repair_instruction
            return "{}"

        async def complete_json(self, system: str, user: str, schema: type[Any]) -> Any:
            del system, user
            self.calls += 1
            return schema.model_validate(
                {
                    "results": [
                        {
                            "agent_id": str(agent_id),
                            "score": 0.88 if self.calls == 1 else 0.42,
                            "reason": f"call-{self.calls}",
                            "suggested_action": "co_marketing",
                        }
                    ]
                }
            )

    llm = _DynamicLLM()
    judge = LLMJudge(llm, redis_client=cache, cache_ttl_seconds=3600)
    post = _post_context(content_hash="abc" * 21 + "x")
    cand_v1 = _candidate(agent_id=agent_id, interests=("UPI cashback on food",))

    # First call -> cache miss -> LLM called once
    r1 = await judge.score(post, [cand_v1])
    assert llm.calls == 1
    assert r1[0].score == pytest.approx(0.88)

    # Second call with identical post content_hash & interests -> cache hit -> no new LLM call
    r2 = await judge.score(post, [cand_v1])
    assert llm.calls == 1
    assert r2[0].score == pytest.approx(0.88)

    # Changing an interest text MUST invalidate the cache key
    cand_v2 = _candidate(agent_id=agent_id, interests=("Two-wheeler EV financing",))
    r3 = await judge.score(post, [cand_v2])
    assert llm.calls == 2
    assert r3[0].score == pytest.approx(0.42)


async def test_measure_stream_lag_uses_xinfo_groups_or_xlen_and_fails_open() -> None:
    class _GroupRedis:
        async def xinfo_groups(self, stream: str) -> list[dict[bytes, Any]]:
            assert stream == "posts.new"
            return [{b"name": b"router_workers", b"pending": 4, b"lag": 11}]

    class _XlenOnlyRedis:
        async def xlen(self, stream: str) -> int:
            assert stream == "notif.due"
            return 7

    class _BrokenRedis:
        async def xinfo_groups(self, stream: str) -> Any:
            raise ConnectionError("redis down")

        async def xlen(self, stream: str) -> Any:
            raise ConnectionError("redis down")

    assert await measure_stream_lag(_GroupRedis(), "posts.new") == 15
    assert await measure_stream_lag(_XlenOnlyRedis(), "notif.due") == 7
    assert await measure_stream_lag(_BrokenRedis(), "posts.new") == 0
    assert await measure_stream_lag(None, "posts.new") == 0
