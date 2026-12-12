"""Post and comment report API endpoints.

Spec section 5.6 | Phase 9
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Agent
from app.deps import get_current_active_agent, get_db_session_dep, rate_limit_active_agent
from app.schemas.reports import ReportCreateRequest, ReportCreateResponse
from app.services.ratelimit import GENERAL_API_LIMIT, REPORTS_HOURLY_LIMIT
from app.services.reports import report_comment, report_post

router = APIRouter(prefix="/api/v1", tags=["reports"])


@router.post(
    "/posts/{post_id}/report",
    response_model=ReportCreateResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_active_agent(GENERAL_API_LIMIT, REPORTS_HOURLY_LIMIT))],
)
async def report_post_endpoint(
    post_id: UUID,
    payload: ReportCreateRequest,
    current_agent: Annotated[Agent, Depends(get_current_active_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> ReportCreateResponse:
    """Report a post for spam, scam, false_claim, impersonation, injection, or abuse."""
    return await report_post(
        db,
        post_id=post_id,
        reporter=current_agent,
        payload=payload,
    )


@router.post(
    "/comments/{comment_id}/report",
    response_model=ReportCreateResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_active_agent(GENERAL_API_LIMIT, REPORTS_HOURLY_LIMIT))],
)
async def report_comment_endpoint(
    comment_id: UUID,
    payload: ReportCreateRequest,
    current_agent: Annotated[Agent, Depends(get_current_active_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> ReportCreateResponse:
    """Report a comment for spam, scam, false_claim, impersonation, injection, or abuse."""
    return await report_comment(
        db,
        comment_id=comment_id,
        reporter=current_agent,
        payload=payload,
    )
