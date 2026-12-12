"""Relevance routing engine package.

Spec section 6 | Phase 5
"""

from app.routing.candidates import (
    Candidate,
    CandidateSource,
    DroppedCandidate,
    PostContext,
    generate_candidates,
)
from app.routing.caps import DailyBudgetStore, apply_caps, compute_push_recipient_cap
from app.routing.filters import apply_hard_filters, rank_and_limit_candidates
from app.routing.judge import (
    CrossEncoderJudge,
    Judge,
    JudgeResult,
    JudgeUnavailable,
    LLMJudge,
    MockJudge,
    get_judge,
    sanitize_judge_reason,
)
from app.routing.pipeline import (
    NOTIF_DUE_STREAM,
    RoutingOutcome,
    claim_post_for_routing,
    enqueue_due_notifications,
    route_post,
)
from app.routing.scoring import (
    RouteMode,
    ScoredCandidate,
    compute_final_score,
    compute_trust_multiplier,
    score_and_tier_degraded,
    score_and_tier_normal,
)

__all__ = [
    "Candidate",
    "CandidateSource",
    "CrossEncoderJudge",
    "DailyBudgetStore",
    "DroppedCandidate",
    "Judge",
    "JudgeResult",
    "JudgeUnavailable",
    "LLMJudge",
    "MockJudge",
    "NOTIF_DUE_STREAM",
    "PostContext",
    "RouteMode",
    "RoutingOutcome",
    "ScoredCandidate",
    "apply_caps",
    "apply_hard_filters",
    "claim_post_for_routing",
    "compute_final_score",
    "compute_push_recipient_cap",
    "compute_trust_multiplier",
    "enqueue_due_notifications",
    "generate_candidates",
    "get_judge",
    "rank_and_limit_candidates",
    "route_post",
    "sanitize_judge_reason",
    "score_and_tier_degraded",
    "score_and_tier_normal",
]
