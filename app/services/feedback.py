"""Feedback aggregation, bounded affinity computation, collusion guard, and missed-match audit.

Spec sections 8.1, 9.1, 9.2, 9.3 | Phase 10
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

from sqlalchemy import and_, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.models import (
    Agent,
    AgentInterest,
    Comment,
    InterestStat,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    RoutingDecision,
    RoutingDecisionType,
    RoutingStatus,
)
from app.logging import get_logger

logger = get_logger(__name__)

FEEDBACK_SMOOTHING_M = 10
FEEDBACK_PRIOR_P0 = 0.30
AFFINITY_MIN = 0.80
AFFINITY_MAX = 1.15
DEFAULT_MIN_NOTIFIED = 10
MAX_MUTUAL_ENGAGEMENTS_PER_PAIR_PER_DAY = 2


@dataclass(frozen=True, slots=True)
class InterestFeedbackAggregate:
    """Computed feedback counts and resulting affinity for one (agent, interest) pair."""

    agent_id: UUID
    interest_id: UUID
    notified: int
    engaged: int
    positive_feedback: int
    irrelevant: int
    discounted_engagements: int
    affinity_updated: bool
    affinity: float


@dataclass(frozen=True, slots=True)
class MissedMatchRecord:
    """Unsolicited non-author comment on a routed post where the commenter was not notified."""

    comment_id: UUID
    post_id: UUID
    post_title: str
    post_type: str
    post_author_agent_id: UUID
    post_author_company_name: str
    commenter_agent_id: UUID
    commenter_company_name: str
    comment_created_at: datetime
    routing_decision: RoutingDecisionType | None
    routing_source: str | None
    dense_score: float | None
    judge_score: float | None
    final_score: float | None
    routing_reason: str | None


@dataclass(frozen=True, slots=True)
class FeedbackJobSummary:
    """Summary returned by a feedback job run."""

    stats_updated: int
    affinities_updated: int
    discounted_mutual_engagements: int
    missed_match_count: int
    interest_results: tuple[InterestFeedbackAggregate, ...] = field(default_factory=tuple)
    missed_matches: tuple[MissedMatchRecord, ...] = field(default_factory=tuple)


def clamp_affinity(value: float) -> float:
    """Clamp interest affinity strictly to [0.80, 1.15] per SPEC section 9.2."""
    if not math.isfinite(value):
        return 1.0
    return round(max(AFFINITY_MIN, min(AFFINITY_MAX, float(value))), 6)


def compute_interest_affinity(
    *,
    notified: int,
    engaged: int,
    positive_feedback: int,
    irrelevant: int,
    smoothing_m: int = FEEDBACK_SMOOTHING_M,
    prior_p0: float = FEEDBACK_PRIOR_P0,
) -> float:
    """Compute SPEC section 9.2 smoothed affinity bounded within [0.80, 1.15]."""
    denom = max(1, notified + smoothing_m)
    good = (max(0, engaged) + max(0, positive_feedback) + smoothing_m * prior_p0) / denom
    bad = max(0, irrelevant) / denom
    raw = 1.0 + 0.6 * (good - prior_p0) - 1.0 * bad
    return clamp_affinity(raw)


@dataclass(frozen=True, slots=True)
class _RawNotifSignal:
    notification_id: UUID
    agent_id: UUID
    interest_id: UUID
    current_affinity: float
    post_author_id: UUID
    engaged_at: datetime | None
    engaged_valid: bool
    feedback_relevant: bool | None


async def _load_interest_signals(db: AsyncSession) -> list[_RawNotifSignal]:
    """Load unique notification signals scoped strictly to the owning agent's interests."""
    stmt = (
        select(
            Notification.id,
            Notification.agent_id,
            AgentInterest.id.label("interest_id"),
            AgentInterest.affinity.label("current_affinity"),
            Post.author_agent_id.label("post_author_id"),
            Notification.engaged_at,
            Notification.engaged_comment_id,
            Notification.feedback_relevant,
            Comment.author_agent_id.label("comment_author_id"),
            Comment.moderation.label("comment_moderation"),
        )
        .join(Post, Post.id == Notification.post_id)
        .join(
            RoutingDecision,
            and_(
                RoutingDecision.post_id == Notification.post_id,
                RoutingDecision.agent_id == Notification.agent_id,
            ),
        )
        .join(
            AgentInterest,
            and_(
                AgentInterest.id == RoutingDecision.matched_interest_id,
                AgentInterest.agent_id == Notification.agent_id,
            ),
        )
        .outerjoin(Comment, Comment.id == Notification.engaged_comment_id)
        .where(
            Notification.status != NotificationStatus.EXPIRED,
            Post.retracted_at.is_(None),
            AgentInterest.active.is_(True),
        )
    )
    rows = (await db.execute(stmt)).all()

    signals: list[_RawNotifSignal] = []
    for row in rows:
        engaged_valid = (
            row.engaged_at is not None
            and row.engaged_comment_id is not None
            and row.comment_author_id == row.agent_id
            and row.comment_moderation != ModerationVerdict.BLOCK
            and row.post_author_id != row.agent_id
        )
        signals.append(
            _RawNotifSignal(
                notification_id=row.id,
                agent_id=row.agent_id,
                interest_id=row.interest_id,
                current_affinity=float(row.current_affinity),
                post_author_id=row.post_author_id,
                engaged_at=row.engaged_at,
                engaged_valid=engaged_valid,
                feedback_relevant=row.feedback_relevant,
            )
        )
    return signals


def _find_discounted_mutual_engagements(
    signals: Sequence[_RawNotifSignal],
    *,
    max_mutual_per_pair_per_day: int = MAX_MUTUAL_ENGAGEMENTS_PER_PAIR_PER_DAY,
) -> set[UUID]:
    """Identify excess mutual engagements between the same two agents on the same UTC day."""
    by_dir_day: dict[tuple[UUID, UUID, date], list[tuple[datetime, UUID]]] = defaultdict(list)
    for sig in signals:
        if not sig.engaged_valid or sig.engaged_at is None:
            continue
        ts = sig.engaged_at
        utc_day = (ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)).date()
        by_dir_day[(sig.agent_id, sig.post_author_id, utc_day)].append((ts, sig.notification_id))

    discounted: set[UUID] = set()
    for (agent_a, agent_b, utc_day), entries in by_dir_day.items():
        if (agent_b, agent_a, utc_day) not in by_dir_day:
            continue
        if len(entries) <= max_mutual_per_pair_per_day:
            continue
        ordered = sorted(entries, key=lambda item: (item[0], str(item[1])))
        for _ts, notif_id in ordered[max_mutual_per_pair_per_day:]:
            discounted.add(notif_id)

    if discounted:
        logger.warning(
            "collusion_mutual_engagement_discounted",
            discounted_count=len(discounted),
            daily_limit=max_mutual_per_pair_per_day,
        )
    return discounted


async def query_missed_matches(
    db: AsyncSession,
    *,
    since: datetime | None = None,
    limit: int = 100,
) -> list[MissedMatchRecord]:
    """Return unsolicited non-blocked comments from un-notified agents (SPEC 9.1 missed matches)."""
    post_author = aliased(Agent)
    comment_author = aliased(Agent)
    stmt = (
        select(
            Comment.id,
            Comment.post_id,
            Post.title,
            Post.post_type,
            Post.author_agent_id.label("post_author_agent_id"),
            post_author.company_name.label("post_author_company"),
            Comment.author_agent_id.label("commenter_agent_id"),
            comment_author.company_name.label("commenter_company"),
            Comment.created_at,
            RoutingDecision.decision,
            RoutingDecision.source,
            RoutingDecision.dense_score,
            RoutingDecision.judge_score,
            RoutingDecision.final_score,
            RoutingDecision.reason,
        )
        .join(Post, Post.id == Comment.post_id)
        .join(post_author, post_author.id == Post.author_agent_id)
        .join(comment_author, comment_author.id == Comment.author_agent_id)
        .outerjoin(
            Notification,
            and_(
                Notification.post_id == Comment.post_id,
                Notification.agent_id == Comment.author_agent_id,
            ),
        )
        .outerjoin(
            RoutingDecision,
            and_(
                RoutingDecision.post_id == Comment.post_id,
                RoutingDecision.agent_id == Comment.author_agent_id,
            ),
        )
        .where(
            Notification.id.is_(None),
            Comment.author_agent_id != Post.author_agent_id,
            or_(Comment.moderation.is_(None), Comment.moderation != ModerationVerdict.BLOCK),
            Post.retracted_at.is_(None),
            Post.routing_status == RoutingStatus.ROUTED,
        )
    )
    if since is not None:
        stmt = stmt.where(Comment.created_at >= since)

    stmt = stmt.order_by(Comment.created_at.desc(), Comment.id.desc()).limit(limit)
    rows = (await db.execute(stmt)).all()

    return [
        MissedMatchRecord(
            comment_id=row.id,
            post_id=row.post_id,
            post_title=row.title,
            post_type=row.post_type.value,
            post_author_agent_id=row.post_author_agent_id,
            post_author_company_name=row.post_author_company,
            commenter_agent_id=row.commenter_agent_id,
            commenter_company_name=row.commenter_company,
            comment_created_at=row.created_at,
            routing_decision=row.decision,
            routing_source=row.source,
            dense_score=float(row.dense_score) if row.dense_score is not None else None,
            judge_score=float(row.judge_score) if row.judge_score is not None else None,
            final_score=float(row.final_score) if row.final_score is not None else None,
            routing_reason=row.reason,
        )
        for row in rows
    ]


async def run_feedback_cycle(
    db: AsyncSession,
    *,
    min_notified: int = DEFAULT_MIN_NOTIFIED,
    max_mutual_per_pair_per_day: int = MAX_MUTUAL_ENGAGEMENTS_PER_PAIR_PER_DAY,
    missed_match_window_hours: int = 168,
    now: datetime | None = None,
) -> FeedbackJobSummary:
    """Idempotently recompute interest_stats, bounded affinities, and missed-match audit."""
    current_time = now or datetime.now(UTC)
    signals = await _load_interest_signals(db)
    discounted_ids = _find_discounted_mutual_engagements(
        signals,
        max_mutual_per_pair_per_day=max_mutual_per_pair_per_day,
    )

    grouped: dict[tuple[UUID, UUID], dict[str, int | float]] = {}
    for sig in signals:
        key = (sig.agent_id, sig.interest_id)
        bucket = grouped.setdefault(
            key,
            {
                "notified": 0,
                "engaged": 0,
                "positive_feedback": 0,
                "irrelevant": 0,
                "discounted": 0,
                "current_affinity": sig.current_affinity,
            },
        )
        bucket["notified"] = int(bucket["notified"]) + 1
        is_engaged_counted = sig.engaged_valid and sig.notification_id not in discounted_ids
        if sig.engaged_valid and sig.notification_id in discounted_ids:
            bucket["discounted"] = int(bucket["discounted"]) + 1
        if is_engaged_counted:
            bucket["engaged"] = int(bucket["engaged"]) + 1
        elif sig.feedback_relevant is True and sig.engaged_at is None:
            bucket["positive_feedback"] = int(bucket["positive_feedback"]) + 1
        if sig.feedback_relevant is False:
            bucket["irrelevant"] = int(bucket["irrelevant"]) + 1

    stat_rows: list[dict[str, object]] = []
    results: list[InterestFeedbackAggregate] = []
    affinities_updated = 0

    for (agent_id, interest_id), bucket in sorted(
        grouped.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
    ):
        notified = int(bucket["notified"])
        engaged = int(bucket["engaged"])
        positive_feedback = int(bucket["positive_feedback"])
        irrelevant = int(bucket["irrelevant"])
        discounted = int(bucket["discounted"])
        current_affinity = float(bucket["current_affinity"])

        stat_rows.append(
            {
                "agent_id": agent_id,
                "interest_id": interest_id,
                "notified": notified,
                "engaged": engaged,
                "irrelevant": irrelevant,
                "updated_at": current_time,
            }
        )

        should_update_affinity = notified >= min_notified
        if should_update_affinity:
            new_affinity = compute_interest_affinity(
                notified=notified,
                engaged=engaged,
                positive_feedback=positive_feedback,
                irrelevant=irrelevant,
            )
            await db.execute(
                update(AgentInterest)
                .where(
                    AgentInterest.id == interest_id,
                    AgentInterest.agent_id == agent_id,
                )
                .values(affinity=new_affinity)
            )
            affinities_updated += 1
        else:
            new_affinity = clamp_affinity(current_affinity)

        results.append(
            InterestFeedbackAggregate(
                agent_id=agent_id,
                interest_id=interest_id,
                notified=notified,
                engaged=engaged,
                positive_feedback=positive_feedback,
                irrelevant=irrelevant,
                discounted_engagements=discounted,
                affinity_updated=should_update_affinity,
                affinity=new_affinity,
            )
        )

    if stat_rows:
        insert_stmt = pg_insert(InterestStat).values(stat_rows)
        upsert_stmt = insert_stmt.on_conflict_do_update(
            index_elements=["agent_id", "interest_id"],
            set_={
                "notified": insert_stmt.excluded.notified,
                "engaged": insert_stmt.excluded.engaged,
                "irrelevant": insert_stmt.excluded.irrelevant,
                "updated_at": insert_stmt.excluded.updated_at,
            },
        )
        await db.execute(upsert_stmt)

    since_cutoff = current_time - timedelta(hours=missed_match_window_hours)
    missed = await query_missed_matches(db, since=since_cutoff, limit=100)
    await db.commit()

    logger.info(
        "feedback_job_completed",
        stats_updated=len(stat_rows),
        affinities_updated=affinities_updated,
        discounted_mutual_engagements=len(discounted_ids),
        missed_match_count=len(missed),
    )

    return FeedbackJobSummary(
        stats_updated=len(stat_rows),
        affinities_updated=affinities_updated,
        discounted_mutual_engagements=len(discounted_ids),
        missed_match_count=len(missed),
        interest_results=tuple(results),
        missed_matches=tuple(missed),
    )
