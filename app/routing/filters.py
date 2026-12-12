"""Hard filters, DROP_FILTERED logging, and rank-based candidate truncation.

Spec section 6.3 | Phase 5
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from app.config import Settings
from app.db.models import AgentStatus, RoutingDecisionType
from app.routing.candidates import Candidate, DroppedCandidate, PostContext


def _drop_reason(
    post: PostContext,
    candidate: Candidate,
    settings: Settings,
    *,
    now: datetime,
) -> str | None:
    if post.retracted_at is not None:
        return "Post was retracted"
    if post.expires_at is not None and post.expires_at <= now:
        return "Post has expired"
    if post.author_trust_score < settings.MIN_AUTHOR_TRUST:
        return "Author trust score below minimum threshold"
    if candidate.agent_id == post.author_agent_id:
        return "Author is never a recipient"
    if candidate.agent_status != AgentStatus.ACTIVE:
        return f"Agent status is {candidate.agent_status.value}"
    if candidate.muted_author:
        return "Author muted by agent"
    if candidate.muted_topics:
        return f"Muted topic: {', '.join(candidate.muted_topics)}"
    if candidate.already_notified:
        return "Agent already notified for this post"
    if candidate.sources == ("ann",) and (
        candidate.dense_score is None or candidate.dense_score < settings.DENSE_FLOOR
    ):
        return "Dense similarity below DENSE_FLOOR"
    return None


def apply_hard_filters(
    post: PostContext,
    candidates: Sequence[Candidate],
    settings: Settings,
    *,
    now: datetime | None = None,
) -> tuple[list[Candidate], list[DroppedCandidate]]:
    """Filter candidates per SPEC 6.3 and return `(kept, dropped)`."""
    current_time = now or datetime.now(UTC)
    kept: list[Candidate] = []
    dropped: list[DroppedCandidate] = []

    for candidate in candidates:
        reason = _drop_reason(post, candidate, settings, now=current_time)
        if reason is not None:
            dropped.append(
                DroppedCandidate(
                    agent_id=candidate.agent_id,
                    source=candidate.source,
                    matched_interest_id=candidate.matched_interest_id,
                    dense_score=candidate.dense_score,
                    judge_score=None,
                    final_score=None,
                    decision=RoutingDecisionType.DROP_FILTERED,
                    reason=reason,
                )
            )
            continue
        kept.append(candidate)

    return kept, dropped


def rank_and_limit_candidates(
    candidates: Sequence[Candidate],
    *,
    candidate_k: int,
    judge_max: int,
) -> tuple[list[Candidate], list[DroppedCandidate]]:
    """Order survivors by rank_score and partition into judge batch and overflow."""
    ordered = sorted(
        candidates,
        key=lambda item: (
            -item.rank_score,
            -(item.dense_score if item.dense_score is not None else -1.0),
            str(item.agent_id),
        ),
    )
    kept_k = ordered[:candidate_k]
    to_judge = kept_k[:judge_max]

    overflow: list[DroppedCandidate] = []
    for idx, candidate in enumerate(ordered):
        if idx < len(to_judge):
            continue
        reason = (
            "Exceeded CANDIDATE_K pool limit"
            if idx >= candidate_k
            else "Exceeded JUDGE_MAX_CANDIDATES limit"
        )
        overflow.append(
            DroppedCandidate(
                agent_id=candidate.agent_id,
                source=candidate.source,
                matched_interest_id=candidate.matched_interest_id,
                dense_score=candidate.dense_score,
                judge_score=None,
                final_score=None,
                decision=RoutingDecisionType.DROP_CAPPED,
                reason=reason,
            )
        )

    return to_judge, overflow
