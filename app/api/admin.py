"""Admin onboarding and enforcement endpoints (approve and suspend agents).

Spec section 5.6 | Phase 3
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.deps import get_db_session_dep, rate_limit_by_ip, require_admin
from app.schemas.agents import AdminAgentActionResponse
from app.services.agents import admin_approve_agent, admin_suspend_agent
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
