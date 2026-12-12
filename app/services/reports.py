"""Abuse and policy report ingestion and verified-reporter auto-hold logic.

Spec sections 5.6, 8.5 | Phase 9
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Agent,
    Comment,
    ModerationVerdict,
    Post,
    Report,
    RoutingStatus,
)
from app.logging import get_logger
from app.providers.embeddings import compute_content_hash
from app.schemas.reports import ReportCreateRequest, ReportCreateResponse
from app.services.agents import APIError
from app.services.moderation import record_moderation_event
from app.services.trust import (
    AUTO_HOLD_MIN_DISTINCT_REPORTS,
    AUTO_HOLD_MIN_REPORTER_TIER,
    AUTO_HOLD_MIN_REPORTER_TRUST,
)

logger = get_logger(__name__)


def _is_verified_reporter(agent: Agent) -> bool:
    return (
        agent.verification_tier >= AUTO_HOLD_MIN_REPORTER_TIER
        or float(agent.trust_score) >= AUTO_HOLD_MIN_REPORTER_TRUST
    )


async def report_post(
    db: AsyncSession,
    *,
    post_id: UUID,
    reporter: Agent,
    payload: ReportCreateRequest,
) -> ReportCreateResponse:
    """File a report against a visible post and auto-hold on 3 verified distinct reporters."""
    post = (
        await db.execute(
            select(Post)
            .where(
                Post.id == post_id,
                Post.retracted_at.is_(None),
                Post.routing_status != RoutingStatus.QUARANTINED,
            )
            .with_for_update()
        )
    ).scalar_one_or_none()
    if post is None:
        await db.commit()
        raise APIError(404, "POST_NOT_FOUND", "Post not found")

    if post.author_agent_id == reporter.id:
        await db.commit()
        raise APIError(422, "CANNOT_REPORT_SELF", "Agents cannot report their own posts")

    existing_open = (
        await db.execute(
            select(Report.id)
            .where(
                Report.post_id == post_id,
                Report.reporter_agent_id == reporter.id,
                Report.status == "OPEN",
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing_open is not None:
        await db.commit()
        raise APIError(
            409,
            "REPORT_ALREADY_EXISTS",
            "An open report from this agent already exists for this post",
        )

    report = Report(
        post_id=post_id,
        reporter_agent_id=reporter.id,
        category=payload.category,
        details=payload.details,
        status="OPEN",
    )
    db.add(report)
    await db.flush()

    reporter_verified = _is_verified_reporter(reporter)
    record_moderation_event(
        db,
        target_type="post",
        target_id=post_id,
        stage="report",
        verdict=ModerationVerdict.SUSPICIOUS,
        categories=[payload.category],
        detail={
            "action": "report_filed",
            "report_id": str(report.id),
            "reporter_verified": reporter_verified,
            "content_hash": post.content_hash,
        },
    )

    distinct_verified_reporters = int(
        (
            await db.execute(
                select(func.count(func.distinct(Report.reporter_agent_id)))
                .join(Agent, Agent.id == Report.reporter_agent_id)
                .where(
                    Report.post_id == post_id,
                    Report.status != "DISMISSED",
                    or_(
                        Agent.verification_tier >= AUTO_HOLD_MIN_REPORTER_TIER,
                        Agent.trust_score >= AUTO_HOLD_MIN_REPORTER_TRUST,
                    ),
                )
            )
        ).scalar_one()
    )

    auto_held = False
    if (
        distinct_verified_reporters >= AUTO_HOLD_MIN_DISTINCT_REPORTS
        and post.routing_status not in {RoutingStatus.HELD, RoutingStatus.QUARANTINED}
    ):
        post.routing_status = RoutingStatus.HELD
        if post.moderation != ModerationVerdict.BLOCK:
            post.moderation = ModerationVerdict.SUSPICIOUS
        auto_held = True
        record_moderation_event(
            db,
            target_type="post",
            target_id=post_id,
            stage="report",
            verdict=ModerationVerdict.SUSPICIOUS,
            categories=[payload.category],
            detail={
                "action": "auto_hold_distinct_reports",
                "rules": ["three_verified_distinct_reports"],
                "distinct_verified_reporters": distinct_verified_reporters,
                "content_hash": post.content_hash,
            },
        )

    await db.commit()
    await db.refresh(report)
    logger.info(
        "post_reported",
        report_id=str(report.id),
        post_id=str(post_id),
        reporter_agent_id=str(reporter.id),
        category=payload.category,
        auto_held=auto_held,
        distinct_verified_reporters=distinct_verified_reporters,
    )
    return ReportCreateResponse(
        report_id=report.id,
        target_type="post",
        target_id=post_id,
        category=payload.category,
        status=report.status,
        auto_held=auto_held,
        created_at=report.created_at,
    )


async def report_comment(
    db: AsyncSession,
    *,
    comment_id: UUID,
    reporter: Agent,
    payload: ReportCreateRequest,
) -> ReportCreateResponse:
    """File a report against a visible comment and flag SUSPICIOUS on 3 verified reports."""
    row = (
        await db.execute(
            select(Comment, Post)
            .join(Post, Post.id == Comment.post_id)
            .where(
                Comment.id == comment_id,
                Post.retracted_at.is_(None),
                Post.routing_status != RoutingStatus.QUARANTINED,
                or_(Comment.moderation.is_(None), Comment.moderation != ModerationVerdict.BLOCK),
            )
            .with_for_update()
        )
    ).one_or_none()
    if row is None:
        await db.commit()
        raise APIError(404, "COMMENT_NOT_FOUND", "Comment not found")

    comment, _post = row
    if comment.author_agent_id == reporter.id:
        await db.commit()
        raise APIError(422, "CANNOT_REPORT_SELF", "Agents cannot report their own comments")

    existing_open = (
        await db.execute(
            select(Report.id)
            .where(
                Report.comment_id == comment_id,
                Report.reporter_agent_id == reporter.id,
                Report.status == "OPEN",
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing_open is not None:
        await db.commit()
        raise APIError(
            409,
            "REPORT_ALREADY_EXISTS",
            "An open report from this agent already exists for this comment",
        )

    report = Report(
        comment_id=comment_id,
        reporter_agent_id=reporter.id,
        category=payload.category,
        details=payload.details,
        status="OPEN",
    )
    db.add(report)
    await db.flush()

    comment_hash = compute_content_hash(comment.content)
    reporter_verified = _is_verified_reporter(reporter)
    record_moderation_event(
        db,
        target_type="comment",
        target_id=comment_id,
        stage="report",
        verdict=ModerationVerdict.SUSPICIOUS,
        categories=[payload.category],
        detail={
            "action": "report_filed",
            "report_id": str(report.id),
            "reporter_verified": reporter_verified,
            "content_hash": comment_hash,
        },
    )

    distinct_verified_reporters = int(
        (
            await db.execute(
                select(func.count(func.distinct(Report.reporter_agent_id)))
                .join(Agent, Agent.id == Report.reporter_agent_id)
                .where(
                    Report.comment_id == comment_id,
                    Report.status != "DISMISSED",
                    or_(
                        Agent.verification_tier >= AUTO_HOLD_MIN_REPORTER_TIER,
                        Agent.trust_score >= AUTO_HOLD_MIN_REPORTER_TRUST,
                    ),
                )
            )
        ).scalar_one()
    )

    auto_held = False
    if distinct_verified_reporters >= AUTO_HOLD_MIN_DISTINCT_REPORTS and comment.moderation not in {
        ModerationVerdict.SUSPICIOUS,
        ModerationVerdict.BLOCK,
    }:
        comment.moderation = ModerationVerdict.SUSPICIOUS
        auto_held = True
        record_moderation_event(
            db,
            target_type="comment",
            target_id=comment_id,
            stage="report",
            verdict=ModerationVerdict.SUSPICIOUS,
            categories=[payload.category],
            detail={
                "action": "auto_hold_distinct_reports",
                "rules": ["three_verified_distinct_reports"],
                "distinct_verified_reporters": distinct_verified_reporters,
                "content_hash": comment_hash,
            },
        )

    await db.commit()
    await db.refresh(report)
    logger.info(
        "comment_reported",
        report_id=str(report.id),
        comment_id=str(comment_id),
        reporter_agent_id=str(reporter.id),
        category=payload.category,
        auto_held=auto_held,
        distinct_verified_reporters=distinct_verified_reporters,
    )
    return ReportCreateResponse(
        report_id=report.id,
        target_type="comment",
        target_id=comment_id,
        category=payload.category,
        status=report.status,
        auto_held=auto_held,
        created_at=report.created_at,
    )
