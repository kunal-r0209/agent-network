"""Final scoring and tiering (normal and degraded modes).

Spec section 6.3 | Phase 5
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.config import Settings
from app.db.models import RoutingDecisionType
from app.routing.candidates import Candidate, PostContext
from app.routing.judge import JudgeResult, clamp_unit, sanitize_judge_reason

RouteMode = Literal["normal", "degraded"]


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    """Candidate annotated with judge/final scores, tier decision, and explanation."""

    candidate: Candidate
    dense_score: float | None
    judge_score: float | None
    final_score: float
    decision: RoutingDecisionType
    reason: str
    route_mode: RouteMode
    is_exploration: bool = False


def compute_trust_multiplier(author_trust_score: float) -> float:
    """Compute SPEC 6.3 trust multiplier: 0.70 + 0.35 * trust_score."""
    return 0.70 + 0.35 * clamp_unit(author_trust_score)


def compute_final_score(
    base_score: float,
    *,
    trust_mult: float,
    affinity: float,
) -> float:
    """Compute clamped final score: clamp(base_score * trust_mult * affinity, 0, 1)."""
    return clamp_unit(base_score * trust_mult * affinity)


def resolve_push_threshold(source: str, settings: Settings) -> float:
    """Return PUSH threshold (lowered for FOLLOW_AGENT per SPEC 6.3)."""
    if source == "follow":
        return max(0.50, settings.T_PUSH - 0.15)
    return settings.T_PUSH


def score_and_tier_normal(
    post: PostContext,
    candidates: Sequence[Candidate],
    judge_results: Sequence[JudgeResult],
    settings: Settings,
) -> list[ScoredCandidate]:
    """Combine judge scores with author trust and interest affinity, then assign tiers."""
    by_agent = {result.agent_id: result for result in judge_results}
    trust_mult = compute_trust_multiplier(post.author_trust_score)
    scored: list[ScoredCandidate] = []

    for candidate in candidates:
        result = by_agent.get(candidate.agent_id)
        judge_score = result.score if result is not None else 0.0
        reason = (
            result.reason
            if result is not None
            else sanitize_judge_reason("No judge score returned")
        )
        final_score = compute_final_score(
            judge_score,
            trust_mult=trust_mult,
            affinity=candidate.interest_affinity,
        )
        t_push = resolve_push_threshold(candidate.source, settings)
        if final_score >= t_push:
            decision = RoutingDecisionType.PUSH
        elif final_score >= settings.T_DIGEST:
            decision = RoutingDecisionType.DIGEST
        else:
            decision = RoutingDecisionType.DROP_LOW_SCORE

        scored.append(
            ScoredCandidate(
                candidate=candidate,
                dense_score=candidate.dense_score,
                judge_score=judge_score,
                final_score=final_score,
                decision=decision,
                reason=reason,
                route_mode="normal",
            )
        )

    return scored


def score_and_tier_degraded(
    candidates: Sequence[Candidate],
    settings: Settings,
) -> list[ScoredCandidate]:
    """Fallback scoring using raw dense similarity and stricter DEGRADED_DENSE_MIN."""
    scored: list[ScoredCandidate] = []
    for candidate in candidates:
        dense = clamp_unit(candidate.dense_score or 0.0)
        if dense >= settings.DEGRADED_DENSE_MIN:
            decision = RoutingDecisionType.PUSH
        elif dense >= settings.T_DIGEST:
            decision = RoutingDecisionType.DIGEST
        else:
            decision = RoutingDecisionType.DROP_LOW_SCORE

        interest_hint = (
            f" ({candidate.matched_interest_text})" if candidate.matched_interest_text else ""
        )
        reason = sanitize_judge_reason(
            f"Degraded mode (dense similarity fallback: {dense:.2f}){interest_hint}"
        )
        scored.append(
            ScoredCandidate(
                candidate=candidate,
                dense_score=candidate.dense_score,
                judge_score=None,
                final_score=dense,
                decision=decision,
                reason=reason,
                route_mode="degraded",
            )
        )

    return scored
