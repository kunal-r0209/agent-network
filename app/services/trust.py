"""Trust score updates, verification floors, and automatic low-trust suspension.

Spec sections 6.3, 8.2, 8.5 | Phase 9
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Agent,
    AgentStatus,
    ModerationEvent,
    ModerationVerdict,
    Notification,
    Post,
)
from app.logging import get_logger

logger = get_logger(__name__)

TRUST_INITIAL = 0.5
TRUST_MIN = 0.0
TRUST_MAX = 1.0
TRUST_TIER1_FLOOR = 0.6
TRUST_TIER2_FLOOR = 0.8

TRUST_PENALTY_BLOCKED_POST = -0.15
TRUST_PENALTY_UPHELD_REPORT = -0.10
TRUST_GAIN_COMMENT_ENGAGEMENT = 0.005
TRUST_DAILY_ENGAGEMENT_CAP = 0.05
TRUST_PENALTY_NOT_RELEVANT = -0.005
TRUST_SUSPEND_THRESHOLD = 0.05

AUTO_HOLD_MIN_DISTINCT_REPORTS = 3
AUTO_HOLD_MIN_REPORTER_TIER = 1
AUTO_HOLD_MIN_REPORTER_TRUST = 0.6

MAX_ENGAGEMENT_TRUST_GAINS_PER_DAY = int(
    round(TRUST_DAILY_ENGAGEMENT_CAP / TRUST_GAIN_COMMENT_ENGAGEMENT)
)


@dataclass(frozen=True, slots=True)
class TrustUpdateResult:
    """Outcome of a single trust score mutation."""

    agent_id: UUID
    previous_score: float
    new_score: float
    auto_suspended: bool


def clamp_trust(score: float) -> float:
    """Clamp trust score to [0.0, 1.0] and round away binary float artifacts."""
    return round(max(TRUST_MIN, min(TRUST_MAX, float(score))), 6)


def ensure_verification_trust_floor(agent: Agent, verification_tier: int) -> float:
    """Raise an agent's trust score to the floor required by its verification tier."""
    current = float(agent.trust_score)
    if verification_tier >= 2:
        updated = clamp_trust(max(current, TRUST_TIER2_FLOOR))
    elif verification_tier == 1:
        updated = clamp_trust(max(current, TRUST_TIER1_FLOOR))
    else:
        updated = clamp_trust(current)
    agent.trust_score = updated
    return updated


async def apply_trust_delta(
    db: AsyncSession,
    agent_id: UUID,
    delta: float,
    *,
    reason: str,
    stage: str,
    categories: Sequence[str] = (),
    suspend_below_threshold: bool = True,
) -> TrustUpdateResult | None:
    """Adjust an agent's trust score within an open DB transaction and suspend if < 0.05."""
    agent = (
        await db.execute(select(Agent).where(Agent.id == agent_id).with_for_update())
    ).scalar_one_or_none()
    if agent is None:
        return None

    previous_score = float(agent.trust_score)
    new_score = clamp_trust(previous_score + delta)
    agent.trust_score = new_score

    auto_suspended = False
    if (
        suspend_below_threshold
        and delta < 0.0
        and new_score < TRUST_SUSPEND_THRESHOLD
        and agent.status == AgentStatus.ACTIVE
    ):
        agent.status = AgentStatus.SUSPENDED
        auto_suspended = True
        db.add(
            ModerationEvent(
                target_type="agent",
                target_id=agent.id,
                stage=stage,
                verdict=ModerationVerdict.BLOCK,
                categories=list(categories) or ["abuse"],
                detail={
                    "action": "auto_suspend_low_trust",
                    "reason": reason,
                    "previous_trust_score": previous_score,
                    "trust_score": new_score,
                    "threshold": TRUST_SUSPEND_THRESHOLD,
                },
            )
        )
        logger.warning(
            "agent_auto_suspended_low_trust",
            agent_id=str(agent.id),
            previous_score=previous_score,
            new_score=new_score,
            reason=reason,
        )

    return TrustUpdateResult(
        agent_id=agent.id,
        previous_score=previous_score,
        new_score=new_score,
        auto_suspended=auto_suspended,
    )


async def record_engagement_trust_gain(
    db: AsyncSession,
    *,
    post_author_id: UUID,
    now: datetime | None = None,
) -> TrustUpdateResult | None:
    """Award +0.005 trust to post author on notification comment, capped at +0.05/day.

    Must be called inside the comment transaction BEFORE setting `engaged_at` on the
    triggering notification so the daily count reflects prior gains today.
    """
    current_time = now or datetime.now(UTC)
    day_start = current_time.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)

    engaged_today = (
        await db.execute(
            select(func.count(Notification.id))
            .join(Post, Post.id == Notification.post_id)
            .where(
                Post.author_agent_id == post_author_id,
                Notification.engaged_at.is_not(None),
                Notification.engaged_at >= day_start,
            )
        )
    ).scalar_one()

    if int(engaged_today) >= MAX_ENGAGEMENT_TRUST_GAINS_PER_DAY:
        return None

    return await apply_trust_delta(
        db,
        post_author_id,
        TRUST_GAIN_COMMENT_ENGAGEMENT,
        reason="notification_comment_engagement",
        stage="report",
        suspend_below_threshold=False,
    )


async def record_irrelevant_feedback_trust_penalty(
    db: AsyncSession,
    *,
    post_author_id: UUID,
) -> TrustUpdateResult | None:
    """Apply -0.005 trust penalty to post author when a recipient marks feedback irrelevant."""
    return await apply_trust_delta(
        db,
        post_author_id,
        TRUST_PENALTY_NOT_RELEVANT,
        reason="notification_feedback_irrelevant",
        stage="report",
        categories=[],
        suspend_below_threshold=True,
    )
