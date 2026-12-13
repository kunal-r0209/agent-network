"""Admin onboarding, enforcement, moderation queue, and routing explainability endpoints.

Spec sections 5.6, 6.4, 8.3, 8.5 | Phase 3, 5, 9
"""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Query
from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.models import (
    Agent,
    AgentEvent,
    AgentInterest,
    Comment,
    ModerationEvent,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    Report,
    RoutingDecision,
    RoutingDecisionType,
    RoutingStatus,
)
from app.deps import (
    RedisStreamClient,
    get_db_session_dep,
    get_redis_stream_dep,
    rate_limit_by_ip,
    require_admin,
)
from app.providers.embeddings import compute_content_hash
from app.schemas.admin import (
    AdminFlaggedCommentItem,
    AdminFlaggedPostItem,
    AdminMissedMatchesResponse,
    AdminModerationActionRequest,
    AdminModerationQueueResponse,
    AdminOpenReportItem,
    AdminPostModerationResponse,
    AdminPostRoutingResponse,
    AdminReportResolveRequest,
    AdminReportResolveResponse,
    AdminRoutingAnalyticsResponse,
    AdminRoutingDecisionItem,
    AdminRoutingSummary,
)
from app.schemas.agents import AdminAgentActionResponse
from app.services.agents import APIError, admin_approve_agent, admin_suspend_agent
from app.services.analytics import get_missed_matches_report, get_routing_analytics
from app.services.moderation import record_moderation_event
from app.services.posts import enqueue_post_created
from app.services.ratelimit import GENERAL_API_LIMIT
from app.services.trust import (
    TRUST_PENALTY_BLOCKED_POST,
    TRUST_PENALTY_UPHELD_REPORT,
    apply_trust_delta,
)

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin), Depends(rate_limit_by_ip(GENERAL_API_LIMIT))],
)


@router.post("/agents/{agent_id}/approve", response_model=AdminAgentActionResponse)
async def approve_agent_endpoint(
    agent_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    payload: Annotated[AdminModerationActionRequest | None, Body()] = None,
) -> AdminAgentActionResponse:
    """Approve an agent to ACTIVE at verification_tier=2 and log moderation event."""
    return await admin_approve_agent(
        db,
        agent_id,
        reason=payload.reason if payload is not None else None,
    )


@router.post("/agents/{agent_id}/suspend", response_model=AdminAgentActionResponse)
async def suspend_agent_endpoint(
    agent_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    payload: Annotated[AdminModerationActionRequest | None, Body()] = None,
) -> AdminAgentActionResponse:
    """Suspend an agent account and log moderation event."""
    return await admin_suspend_agent(
        db,
        agent_id,
        reason=payload.reason if payload is not None else None,
    )


@router.get("/moderation/queue", response_model=AdminModerationQueueResponse)
async def get_moderation_queue_endpoint(
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    status: Annotated[Literal["all", "HELD", "QUARANTINED"], Query()] = "all",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AdminModerationQueueResponse:
    """Return held posts, quarantined posts, flagged comments, and open reports (SPEC 5.6)."""
    target_statuses = (
        [RoutingStatus.HELD, RoutingStatus.QUARANTINED]
        if status == "all"
        else [RoutingStatus(status)]
    )
    post_rows = (
        await db.execute(
            select(Post, Agent)
            .join(Agent, Agent.id == Post.author_agent_id)
            .where(
                Post.retracted_at.is_(None),
                Post.routing_status.in_(target_statuses),
            )
            .order_by(Post.created_at.desc(), Post.id.desc())
            .limit(limit)
        )
    ).all()

    post_ids = [post.id for post, _ in post_rows]
    post_report_counts: dict[UUID, int] = {}
    latest_post_events: dict[UUID, ModerationEvent] = {}
    if post_ids:
        cnt_rows = (
            await db.execute(
                select(Report.post_id, func.count(Report.id))
                .where(Report.post_id.in_(post_ids), Report.status == "OPEN")
                .group_by(Report.post_id)
            )
        ).all()
        post_report_counts = {pid: int(cnt) for pid, cnt in cnt_rows if pid is not None}

        ev_rows = (
            (
                await db.execute(
                    select(ModerationEvent)
                    .where(
                        ModerationEvent.target_type == "post",
                        ModerationEvent.target_id.in_(post_ids),
                    )
                    .order_by(ModerationEvent.created_at.desc(), ModerationEvent.id.desc())
                )
            )
            .scalars()
            .all()
        )
        for ev in ev_rows:
            if ev.target_id not in latest_post_events:
                latest_post_events[ev.target_id] = ev

    held_posts: list[AdminFlaggedPostItem] = []
    quarantined_posts: list[AdminFlaggedPostItem] = []
    for post, author in post_rows:
        latest_ev = latest_post_events.get(post.id)
        item = AdminFlaggedPostItem(
            post_id=post.id,
            author_agent_id=author.id,
            author_company_name=author.company_name,
            author_verification_tier=author.verification_tier,
            author_trust_score=float(author.trust_score),
            post_type=post.post_type,
            title=post.title,
            content=post.content,
            routing_status=post.routing_status,
            moderation=post.moderation,
            open_report_count=post_report_counts.get(post.id, 0),
            latest_event_stage=latest_ev.stage if latest_ev is not None else None,
            latest_event_categories=(list(latest_ev.categories) if latest_ev is not None else []),
            created_at=post.created_at,
        )
        if post.routing_status == RoutingStatus.HELD:
            held_posts.append(item)
        else:
            quarantined_posts.append(item)

    comment_rows = (
        await db.execute(
            select(Comment, Agent)
            .join(Agent, Agent.id == Comment.author_agent_id)
            .where(Comment.moderation.in_([ModerationVerdict.SUSPICIOUS, ModerationVerdict.BLOCK]))
            .order_by(Comment.created_at.desc(), Comment.id.desc())
            .limit(limit)
        )
    ).all()
    comment_ids = [comment.id for comment, _ in comment_rows]
    comment_report_counts: dict[UUID, int] = {}
    if comment_ids:
        c_cnt_rows = (
            await db.execute(
                select(Report.comment_id, func.count(Report.id))
                .where(Report.comment_id.in_(comment_ids), Report.status == "OPEN")
                .group_by(Report.comment_id)
            )
        ).all()
        comment_report_counts = {cid: int(cnt) for cid, cnt in c_cnt_rows if cid is not None}

    flagged_comments = [
        AdminFlaggedCommentItem(
            comment_id=comment.id,
            post_id=comment.post_id,
            author_agent_id=author.id,
            author_company_name=author.company_name,
            content=comment.content,
            moderation=comment.moderation or ModerationVerdict.SUSPICIOUS,
            open_report_count=comment_report_counts.get(comment.id, 0),
            created_at=comment.created_at,
        )
        for comment, author in comment_rows
    ]

    reporter_alias = aliased(Agent)
    open_report_rows = (
        await db.execute(
            select(Report, reporter_alias)
            .join(reporter_alias, reporter_alias.id == Report.reporter_agent_id)
            .where(Report.status == "OPEN")
            .order_by(Report.created_at.desc(), Report.id.desc())
            .limit(limit)
        )
    ).all()
    open_reports = [
        AdminOpenReportItem(
            report_id=rep.id,
            target_type="post" if rep.post_id is not None else "comment",
            target_id=rep.post_id if rep.post_id is not None else rep.comment_id,  # type: ignore[arg-type]
            reporter_agent_id=reporter.id,
            reporter_company_name=reporter.company_name,
            reporter_verification_tier=reporter.verification_tier,
            category=rep.category,
            details=rep.details,
            status=rep.status,
            created_at=rep.created_at,
        )
        for rep, reporter in open_report_rows
    ]

    await db.commit()
    return AdminModerationQueueResponse(
        held_posts=held_posts,
        quarantined_posts=quarantined_posts,
        flagged_comments=flagged_comments,
        open_reports=open_reports,
    )


@router.post("/posts/{post_id}/approve", response_model=AdminPostModerationResponse)
async def approve_post_endpoint(
    post_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    redis_stream: Annotated[RedisStreamClient | None, Depends(get_redis_stream_dep)],
    payload: Annotated[AdminModerationActionRequest | None, Body()] = None,
) -> AdminPostModerationResponse:
    """Approve a held or quarantined post, dismiss open reports, and resume routing."""
    row = (
        await db.execute(
            select(Post, Agent)
            .join(Agent, Agent.id == Post.author_agent_id)
            .where(Post.id == post_id, Post.retracted_at.is_(None))
            .with_for_update()
        )
    ).one_or_none()
    if row is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    post, author = row
    if post.routing_status not in {RoutingStatus.HELD, RoutingStatus.QUARANTINED}:
        await db.commit()
        raise APIError(
            409,
            "INVALID_POST_STATE",
            f"Cannot approve post in {post.routing_status.value} state",
        )

    previous_status = post.routing_status.value
    should_enqueue = post.routed_at is None
    post.routing_status = (
        RoutingStatus.ROUTED if post.routed_at is not None else RoutingStatus.PENDING
    )
    post.moderation = ModerationVerdict.SAFE
    post.routing_started_at = None

    dismiss_res = await db.execute(
        update(Report)
        .where(Report.post_id == post_id, Report.status == "OPEN")
        .values(status="DISMISSED")
    )
    dismissed_count = int(getattr(dismiss_res, "rowcount", 0) or 0)

    record_moderation_event(
        db,
        target_type="post",
        target_id=post.id,
        stage="human",
        verdict=ModerationVerdict.SAFE,
        categories=[],
        detail={
            "action": "approve_post",
            "previous_status": previous_status,
            "dismissed_reports": dismissed_count,
            "content_hash": post.content_hash,
            "reason_provided": payload is not None and payload.reason is not None,
        },
    )
    await db.commit()
    await db.refresh(post)

    if should_enqueue:
        await enqueue_post_created(redis_stream, post.id, source="admin_approve")

    return AdminPostModerationResponse(
        post_id=post.id,
        routing_status=post.routing_status,
        moderation=post.moderation or ModerationVerdict.SAFE,
        affected_reports=dismissed_count,
        expired_notifications=0,
        author_trust_score=float(author.trust_score),
        author_auto_suspended=False,
    )


@router.post("/posts/{post_id}/quarantine", response_model=AdminPostModerationResponse)
async def quarantine_post_endpoint(
    post_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    payload: Annotated[AdminModerationActionRequest | None, Body()] = None,
) -> AdminPostModerationResponse:
    """Quarantine a post, expire queued deliveries, uphold open reports, and lower author trust."""
    row = (
        await db.execute(
            select(Post, Agent)
            .join(Agent, Agent.id == Post.author_agent_id)
            .where(Post.id == post_id, Post.retracted_at.is_(None))
            .with_for_update()
        )
    ).one_or_none()
    if row is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    post, author = row
    if post.routing_status == RoutingStatus.QUARANTINED:
        await db.commit()
        raise APIError(409, "INVALID_POST_STATE", "Post is already quarantined")

    previous_status = post.routing_status.value
    previous_moderation = post.moderation
    post.routing_status = RoutingStatus.QUARANTINED
    post.moderation = ModerationVerdict.BLOCK
    post.routing_started_at = None

    exp_notif = await db.execute(
        update(Notification)
        .where(
            Notification.post_id == post.id,
            Notification.status == NotificationStatus.QUEUED,
        )
        .values(status=NotificationStatus.EXPIRED, next_attempt_at=None)
    )
    exp_event = await db.execute(
        update(AgentEvent)
        .where(
            AgentEvent.post_id == post.id,
            AgentEvent.status == NotificationStatus.QUEUED,
        )
        .values(status=NotificationStatus.EXPIRED, next_attempt_at=None)
    )
    expired_count = int(getattr(exp_notif, "rowcount", 0) or 0) + int(
        getattr(exp_event, "rowcount", 0) or 0
    )

    uphold_reports = True if payload is None else payload.uphold_reports
    affected_reports = 0
    report_categories: list[str] = []
    if uphold_reports:
        open_cats = list(
            (
                await db.execute(
                    select(Report.category).where(
                        Report.post_id == post.id,
                        Report.status == "OPEN",
                    )
                )
            )
            .scalars()
            .all()
        )
        report_categories = list(dict.fromkeys(str(c) for c in open_cats))
        uphold_res = await db.execute(
            update(Report)
            .where(Report.post_id == post.id, Report.status == "OPEN")
            .values(status="UPHELD")
        )
        affected_reports = int(getattr(uphold_res, "rowcount", 0) or 0)

    trust_res = None
    if affected_reports > 0:
        trust_res = await apply_trust_delta(
            db,
            author.id,
            TRUST_PENALTY_UPHELD_REPORT,
            reason="admin_quarantine_upheld_reports",
            stage="human",
            categories=report_categories,
        )
    elif previous_moderation != ModerationVerdict.BLOCK:
        trust_res = await apply_trust_delta(
            db,
            author.id,
            TRUST_PENALTY_BLOCKED_POST,
            reason="admin_quarantine_post",
            stage="human",
            categories=[],
        )

    record_moderation_event(
        db,
        target_type="post",
        target_id=post.id,
        stage="human",
        verdict=ModerationVerdict.BLOCK,
        categories=report_categories,
        detail={
            "action": "quarantine_post",
            "previous_status": previous_status,
            "upheld_reports": affected_reports,
            "expired_notifications": expired_count,
            "content_hash": post.content_hash,
            "reason_provided": payload is not None and payload.reason is not None,
        },
    )
    await db.commit()
    await db.refresh(author)

    return AdminPostModerationResponse(
        post_id=post.id,
        routing_status=post.routing_status,
        moderation=ModerationVerdict.BLOCK,
        affected_reports=affected_reports,
        expired_notifications=expired_count,
        author_trust_score=float(author.trust_score),
        author_auto_suspended=trust_res.auto_suspended if trust_res is not None else False,
    )


@router.post("/reports/{report_id}/resolve", response_model=AdminReportResolveResponse)
async def resolve_report_endpoint(
    report_id: UUID,
    payload: AdminReportResolveRequest,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> AdminReportResolveResponse:
    """Resolve an OPEN report as UPHELD (-0.10 trust) or DISMISSED and log moderation event."""
    report = (
        await db.execute(select(Report).where(Report.id == report_id).with_for_update())
    ).scalar_one_or_none()
    if report is None:
        await db.commit()
        raise APIError(404, "REPORT_NOT_FOUND", "Report not found")
    if report.status != "OPEN":
        await db.commit()
        raise APIError(409, "INVALID_REPORT_STATE", f"Report is already {report.status}")

    target_type: Literal["post", "comment"]
    target_id: UUID
    author_id: UUID
    content_hash: str
    if report.post_id is not None:
        target_type = "post"
        target_id = report.post_id
        post_row = await db.get(Post, report.post_id)
        if post_row is None:
            await db.commit()
            raise APIError(404, "POST_NOT_FOUND", "Reported post not found")
        author_id = post_row.author_agent_id
        content_hash = post_row.content_hash
    elif report.comment_id is not None:
        target_type = "comment"
        target_id = report.comment_id
        comment_row = await db.get(Comment, report.comment_id)
        if comment_row is None:
            await db.commit()
            raise APIError(404, "COMMENT_NOT_FOUND", "Reported comment not found")
        author_id = comment_row.author_agent_id
        content_hash = compute_content_hash(comment_row.content)
        if payload.decision == "UPHELD" and comment_row.moderation != ModerationVerdict.BLOCK:
            comment_row.moderation = ModerationVerdict.BLOCK
            await db.execute(
                update(AgentEvent)
                .where(
                    AgentEvent.comment_id == comment_row.id,
                    AgentEvent.status == NotificationStatus.QUEUED,
                )
                .values(status=NotificationStatus.EXPIRED, next_attempt_at=None)
            )
    else:
        await db.commit()
        raise APIError(422, "INVALID_REPORT_TARGET", "Report has no post_id or comment_id")

    report.status = payload.decision
    trust_res = None
    verdict = ModerationVerdict.BLOCK if payload.decision == "UPHELD" else ModerationVerdict.SAFE
    if payload.decision == "UPHELD":
        trust_res = await apply_trust_delta(
            db,
            author_id,
            TRUST_PENALTY_UPHELD_REPORT,
            reason="report_upheld_by_admin",
            stage="human",
            categories=[report.category],
        )

    record_moderation_event(
        db,
        target_type=target_type,
        target_id=target_id,
        stage="human",
        verdict=verdict,
        categories=[report.category],
        detail={
            "action": f"report_{payload.decision.lower()}",
            "report_id": str(report.id),
            "content_hash": content_hash,
            "reason_provided": payload.reason is not None,
        },
    )
    author = await db.get(Agent, author_id)
    await db.commit()

    return AdminReportResolveResponse(
        report_id=report.id,
        status=report.status,
        target_type=target_type,
        target_id=target_id,
        author_trust_score=float(author.trust_score) if author is not None else 0.0,
        author_auto_suspended=trust_res.auto_suspended if trust_res is not None else False,
    )


@router.get("/posts/{post_id}/routing", response_model=AdminPostRoutingResponse)
async def get_post_routing_endpoint(
    post_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> AdminPostRoutingResponse:
    """Return every candidate, scores, decision, and reason for a post (SPEC 5.6, 6.4)."""
    post_row = (
        await db.execute(
            select(Post, Agent)
            .join(Agent, Agent.id == Post.author_agent_id)
            .where(Post.id == post_id)
        )
    ).one_or_none()
    if post_row is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    post, author = post_row
    decision_rank = case(
        (RoutingDecision.decision == RoutingDecisionType.PUSH, 0),
        (RoutingDecision.decision == RoutingDecisionType.DIGEST, 1),
        (RoutingDecision.decision == RoutingDecisionType.DROP_CAPPED, 2),
        (RoutingDecision.decision == RoutingDecisionType.DROP_LOW_SCORE, 3),
        else_=4,
    )
    rows = (
        await db.execute(
            select(RoutingDecision, Agent, AgentInterest.text)
            .join(Agent, Agent.id == RoutingDecision.agent_id)
            .outerjoin(AgentInterest, AgentInterest.id == RoutingDecision.matched_interest_id)
            .where(RoutingDecision.post_id == post_id)
            .order_by(
                decision_rank.asc(),
                RoutingDecision.final_score.desc().nulls_last(),
                RoutingDecision.dense_score.desc().nulls_last(),
                Agent.company_name.asc(),
            )
        )
    ).all()
    await db.commit()

    decisions: list[AdminRoutingDecisionItem] = []
    counts = {
        RoutingDecisionType.PUSH: 0,
        RoutingDecisionType.DIGEST: 0,
        RoutingDecisionType.DROP_LOW_SCORE: 0,
        RoutingDecisionType.DROP_FILTERED: 0,
        RoutingDecisionType.DROP_CAPPED: 0,
    }
    for rd, candidate_agent, interest_text in rows:
        counts[rd.decision] = counts.get(rd.decision, 0) + 1
        decisions.append(
            AdminRoutingDecisionItem(
                agent_id=rd.agent_id,
                company_name=candidate_agent.company_name,
                industry_category=candidate_agent.industry_category,
                source=rd.source,
                matched_interest_id=rd.matched_interest_id,
                matched_interest_text=interest_text,
                dense_score=float(rd.dense_score) if rd.dense_score is not None else None,
                judge_score=float(rd.judge_score) if rd.judge_score is not None else None,
                final_score=float(rd.final_score) if rd.final_score is not None else None,
                decision=rd.decision,
                reason=rd.reason,
                route_mode=rd.route_mode,
                is_exploration=bool(rd.is_exploration),
                created_at=rd.created_at,
            )
        )

    route_mode = decisions[0].route_mode if decisions else None
    return AdminPostRoutingResponse(
        post_id=post.id,
        title=post.title,
        author_agent_id=post.author_agent_id,
        author_company_name=author.company_name,
        routing_status=post.routing_status,
        route_mode=route_mode,
        routed_at=post.routed_at,
        retracted_at=post.retracted_at,
        summary=AdminRoutingSummary(
            total_candidates=len(decisions),
            push_count=counts[RoutingDecisionType.PUSH],
            digest_count=counts[RoutingDecisionType.DIGEST],
            drop_low_score_count=counts[RoutingDecisionType.DROP_LOW_SCORE],
            drop_filtered_count=counts[RoutingDecisionType.DROP_FILTERED],
            drop_capped_count=counts[RoutingDecisionType.DROP_CAPPED],
        ),
        decisions=decisions,
    )


@router.get("/analytics/routing", response_model=AdminRoutingAnalyticsResponse)
async def get_routing_analytics_endpoint(
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    window_hours: Annotated[int, Query(ge=1, le=8760)] = 168,
    agent_id: UUID | None = None,
) -> AdminRoutingAnalyticsResponse:
    """Return routing counts, engagement/irrelevant rates, latency stats, and affinities."""
    return await get_routing_analytics(db, window_hours=window_hours, agent_id=agent_id)


@router.get("/analytics/missed-matches", response_model=AdminMissedMatchesResponse)
async def get_missed_matches_endpoint(
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    window_hours: Annotated[int, Query(ge=1, le=8760)] = 168,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AdminMissedMatchesResponse:
    """List unsolicited comments from un-notified agents for golden eval curation."""
    return await get_missed_matches_report(db, window_hours=window_hours, limit=limit)
