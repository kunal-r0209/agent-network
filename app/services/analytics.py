"""Admin routing analytics, per-stage latency, and missed-match report queries.

Spec sections 5.6, 9.1, 9.5, 10.4 | Phase 10
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Agent,
    AgentInterest,
    Comment,
    DeliveryTier,
    InterestStat,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    RoutingDecision,
    RoutingStatus,
)
from app.schemas.admin import (
    AdminInterestAffinityItem,
    AdminLatencyStats,
    AdminMissedMatchesResponse,
    AdminMissedMatchItem,
    AdminNotificationCountsSummary,
    AdminPostCountsSummary,
    AdminRoutingAnalyticsResponse,
    AdminTimeToFirstCommentStats,
)
from app.services.feedback import query_missed_matches

LATENCY_STAGES: tuple[str, ...] = (
    "claim",
    "moderation",
    "embed",
    "candidates",
    "filters",
    "judge",
    "scoring_caps",
    "persist",
    "total",
)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


async def get_routing_analytics(
    db: AsyncSession,
    *,
    window_hours: int = 168,
    agent_id: UUID | None = None,
    now: datetime | None = None,
) -> AdminRoutingAnalyticsResponse:
    """Compute routing, engagement, latency, missed-match, and affinity analytics."""
    current_time = now or datetime.now(UTC)
    since = current_time - timedelta(hours=window_hours)

    # 1. Post counts by status + degraded route count
    post_rows = (
        await db.execute(
            select(
                Post.id,
                Post.routing_status,
                Post.routed_at,
                Post.created_at,
                Post.stage_latencies_ms,
            ).where(
                Post.retracted_at.is_(None),
                Post.created_at >= since,
            )
        )
    ).all()

    status_counts: dict[RoutingStatus, int] = defaultdict(int)
    routed_post_times: dict[UUID, datetime] = {}
    stage_samples: dict[str, list[float]] = {stage: [] for stage in LATENCY_STAGES}

    for row in post_rows:
        status_counts[row.routing_status] += 1
        if row.routing_status == RoutingStatus.ROUTED:
            routed_post_times[row.id] = row.routed_at or row.created_at
            if isinstance(row.stage_latencies_ms, dict):
                for stage in LATENCY_STAGES:
                    val = row.stage_latencies_ms.get(stage)
                    if isinstance(val, (int, float)) and math.isfinite(val):
                        stage_samples[stage].append(float(val))

    degraded_routes = (
        await db.execute(
            select(func.count(func.distinct(RoutingDecision.post_id)))
            .join(Post, Post.id == RoutingDecision.post_id)
            .where(
                Post.retracted_at.is_(None),
                Post.created_at >= since,
                RoutingDecision.route_mode == "degraded",
            )
        )
    ).scalar_one()

    posts_summary = AdminPostCountsSummary(
        total_posts=len(post_rows),
        routed_posts=status_counts[RoutingStatus.ROUTED],
        held_posts=status_counts[RoutingStatus.HELD],
        quarantined_posts=status_counts[RoutingStatus.QUARANTINED],
        pending_posts=(status_counts[RoutingStatus.PENDING] + status_counts[RoutingStatus.ROUTING]),
        degraded_routes=int(degraded_routes or 0),
    )

    # 2. Notification counts & rates
    notif_stmt = (
        select(
            Notification.tier,
            Notification.status,
            Notification.is_exploration,
            Notification.engaged_at,
            Notification.feedback_relevant,
        )
        .join(Post, Post.id == Notification.post_id)
        .where(
            Post.retracted_at.is_(None),
            Notification.created_at >= since,
        )
    )
    if agent_id is not None:
        notif_stmt = notif_stmt.where(Notification.agent_id == agent_id)
    notif_rows = (await db.execute(notif_stmt)).all()

    by_status: dict[str, int] = {st.value: 0 for st in NotificationStatus}
    push_count = 0
    digest_count = 0
    exploration_count = 0
    engaged_count = 0
    engaged_push_count = 0
    positive_feedback_count = 0
    irrelevant_feedback_count = 0

    for notif_row in notif_rows:
        by_status[notif_row.status.value] = by_status.get(notif_row.status.value, 0) + 1
        if notif_row.tier == DeliveryTier.PUSH:
            push_count += 1
        else:
            digest_count += 1
        if notif_row.is_exploration:
            exploration_count += 1
        if notif_row.engaged_at is not None:
            engaged_count += 1
            if notif_row.tier == DeliveryTier.PUSH:
                engaged_push_count += 1
        if notif_row.feedback_relevant is True:
            positive_feedback_count += 1
        elif notif_row.feedback_relevant is False:
            irrelevant_feedback_count += 1

    total_notifs = len(notif_rows)
    engagement_rate = (engaged_push_count / push_count) if push_count > 0 else 0.0
    irrelevant_rate = (irrelevant_feedback_count / total_notifs) if total_notifs > 0 else 0.0

    notifications_summary = AdminNotificationCountsSummary(
        total=total_notifs,
        push_count=push_count,
        digest_count=digest_count,
        exploration_count=exploration_count,
        by_status=by_status,
        engaged_count=engaged_count,
        positive_feedback_count=positive_feedback_count,
        irrelevant_feedback_count=irrelevant_feedback_count,
        engagement_rate=round(engagement_rate, 4),
        irrelevant_feedback_rate=round(irrelevant_rate, 4),
    )

    # 3. Time to first comment (for routed posts in window)
    ttfc_samples: list[float] = []
    if routed_post_times:
        first_comment_rows = (
            await db.execute(
                select(
                    Comment.post_id,
                    func.min(Comment.created_at).label("first_comment_at"),
                )
                .join(Post, Post.id == Comment.post_id)
                .where(
                    Comment.post_id.in_(list(routed_post_times.keys())),
                    Comment.author_agent_id != Post.author_agent_id,
                    or_(
                        Comment.moderation.is_(None),
                        Comment.moderation != ModerationVerdict.BLOCK,
                    ),
                )
                .group_by(Comment.post_id)
            )
        ).all()
        for fc_row in first_comment_rows:
            base_ts = routed_post_times.get(fc_row.post_id)
            if base_ts is not None and fc_row.first_comment_at is not None:
                delta_s = (fc_row.first_comment_at - base_ts).total_seconds()
                ttfc_samples.append(max(0.0, float(delta_s)))
    ttfc_samples.sort()
    ttfc_stats = AdminTimeToFirstCommentStats(
        sample_count=len(ttfc_samples),
        mean_seconds=round(sum(ttfc_samples) / len(ttfc_samples), 3) if ttfc_samples else None,
        p50_seconds=round(_percentile(ttfc_samples, 0.50), 3) if ttfc_samples else None,
    )

    # 4. Missed-match count
    missed_count_stmt = (
        select(func.count(Comment.id))
        .select_from(Comment)
        .join(Post, Post.id == Comment.post_id)
        .outerjoin(
            Notification,
            and_(
                Notification.post_id == Comment.post_id,
                Notification.agent_id == Comment.author_agent_id,
            ),
        )
        .where(
            Notification.id.is_(None),
            Comment.author_agent_id != Post.author_agent_id,
            or_(Comment.moderation.is_(None), Comment.moderation != ModerationVerdict.BLOCK),
            Post.retracted_at.is_(None),
            Post.routing_status == RoutingStatus.ROUTED,
            Comment.created_at >= since,
        )
    )
    if agent_id is not None:
        missed_count_stmt = missed_count_stmt.where(Comment.author_agent_id == agent_id)
    missed_match_count = int((await db.execute(missed_count_stmt)).scalar_one() or 0)

    # 5. Per-stage latency summary
    per_stage_latency: dict[str, AdminLatencyStats] = {}
    for stage in LATENCY_STAGES:
        vals = sorted(stage_samples[stage])
        if vals:
            per_stage_latency[stage] = AdminLatencyStats(
                count=len(vals),
                mean_ms=round(sum(vals) / len(vals), 3),
                p50_ms=round(_percentile(vals, 0.50), 3),
                p95_ms=round(_percentile(vals, 0.95), 3),
            )
        else:
            per_stage_latency[stage] = AdminLatencyStats(
                count=0,
                mean_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
            )

    # 6. Per-agent interest affinities
    aff_stmt = (
        select(
            Agent.id.label("agent_id"),
            Agent.company_name,
            AgentInterest.id.label("interest_id"),
            AgentInterest.text,
            AgentInterest.affinity,
            InterestStat.notified,
            InterestStat.engaged,
            InterestStat.irrelevant,
        )
        .join(Agent, Agent.id == AgentInterest.agent_id)
        .outerjoin(
            InterestStat,
            and_(
                InterestStat.agent_id == AgentInterest.agent_id,
                InterestStat.interest_id == AgentInterest.id,
            ),
        )
        .where(AgentInterest.active.is_(True))
        .order_by(Agent.company_name.asc(), AgentInterest.created_at.asc())
    )
    if agent_id is not None:
        aff_stmt = aff_stmt.where(Agent.id == agent_id)
    aff_rows = (await db.execute(aff_stmt)).all()
    agent_affinities = [
        AdminInterestAffinityItem(
            agent_id=row.agent_id,
            company_name=row.company_name,
            interest_id=row.interest_id,
            interest_text=row.text,
            affinity=float(row.affinity),
            notified=int(row.notified or 0),
            engaged=int(row.engaged or 0),
            irrelevant=int(row.irrelevant or 0),
        )
        for row in aff_rows
    ]

    await db.commit()
    return AdminRoutingAnalyticsResponse(
        window_hours=window_hours,
        agent_id=agent_id,
        posts=posts_summary,
        notifications=notifications_summary,
        time_to_first_comment=ttfc_stats,
        missed_match_count=missed_match_count,
        per_stage_latency_ms=per_stage_latency,
        agent_affinities=agent_affinities,
    )


async def get_missed_matches_report(
    db: AsyncSession,
    *,
    window_hours: int = 168,
    limit: int = 50,
    now: datetime | None = None,
) -> AdminMissedMatchesResponse:
    """List unsolicited non-author comments for missed-match audit (SPEC 9.1)."""
    current_time = now or datetime.now(UTC)
    since = current_time - timedelta(hours=window_hours)
    records = await query_missed_matches(db, since=since, limit=limit)
    total_count = int(
        (
            await db.execute(
                select(func.count(Comment.id))
                .select_from(Comment)
                .join(Post, Post.id == Comment.post_id)
                .outerjoin(
                    Notification,
                    and_(
                        Notification.post_id == Comment.post_id,
                        Notification.agent_id == Comment.author_agent_id,
                    ),
                )
                .where(
                    Notification.id.is_(None),
                    Comment.author_agent_id != Post.author_agent_id,
                    or_(
                        Comment.moderation.is_(None),
                        Comment.moderation != ModerationVerdict.BLOCK,
                    ),
                    Post.retracted_at.is_(None),
                    Post.routing_status == RoutingStatus.ROUTED,
                    Comment.created_at >= since,
                )
            )
        ).scalar_one()
        or 0
    )
    await db.commit()

    return AdminMissedMatchesResponse(
        window_hours=window_hours,
        total_count=total_count,
        items=[
            AdminMissedMatchItem(
                comment_id=rec.comment_id,
                post_id=rec.post_id,
                post_title=rec.post_title,
                post_type=rec.post_type,
                post_author_agent_id=rec.post_author_agent_id,
                post_author_company_name=rec.post_author_company_name,
                commenter_agent_id=rec.commenter_agent_id,
                commenter_company_name=rec.commenter_company_name,
                comment_created_at=rec.comment_created_at,
                routing_decision=rec.routing_decision,
                routing_source=rec.routing_source,
                dense_score=rec.dense_score,
                judge_score=rec.judge_score,
                final_score=rec.final_score,
                routing_reason=rec.routing_reason,
            )
            for rec in records
        ],
    )
