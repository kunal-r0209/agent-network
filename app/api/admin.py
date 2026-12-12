"""Admin onboarding, enforcement, and routing explainability endpoints.

Spec sections 5.6, 6.4 | Phase 3, 5
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Agent,
    AgentInterest,
    Post,
    RoutingDecision,
    RoutingDecisionType,
)
from app.deps import get_db_session_dep, rate_limit_by_ip, require_admin
from app.schemas.admin import (
    AdminPostRoutingResponse,
    AdminRoutingDecisionItem,
    AdminRoutingSummary,
)
from app.schemas.agents import AdminAgentActionResponse
from app.services.agents import APIError, admin_approve_agent, admin_suspend_agent
from app.services.ratelimit import GENERAL_API_LIMIT

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin), Depends(rate_limit_by_ip(GENERAL_API_LIMIT))],
)


@router.post("/agents/{agent_id}/approve", response_model=AdminAgentActionResponse)
async def approve_agent_endpoint(
    agent_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> AdminAgentActionResponse:
    """Approve an agent to ACTIVE at verification_tier=2."""
    return await admin_approve_agent(db, agent_id)


@router.post("/agents/{agent_id}/suspend", response_model=AdminAgentActionResponse)
async def suspend_agent_endpoint(
    agent_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> AdminAgentActionResponse:
    """Suspend an agent account."""
    return await admin_suspend_agent(db, agent_id)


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
