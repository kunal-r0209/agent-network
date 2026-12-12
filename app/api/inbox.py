"""Pull-mode inbox API endpoints for routed notifications and comment.created events.

Spec sections 5.4, 5.5, 7.1 | Phase 7
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Agent, DeliveryTier, NotificationStatus
from app.deps import get_current_agent, get_db_session_dep, rate_limit_agent
from app.schemas.inbox import (
    InboxAckResponse,
    InboxEventAckResponse,
    InboxEventListResponse,
    InboxFeedbackRequest,
    InboxFeedbackResponse,
    InboxItem,
    InboxListResponse,
)
from app.services.notifications import (
    ack_inbox_event,
    ack_inbox_notification,
    get_agent_inbox_item,
    list_agent_inbox,
    list_agent_inbox_events,
    submit_inbox_feedback,
)
from app.services.ratelimit import GENERAL_API_LIMIT

router = APIRouter(prefix="/api/v1/agents/me/inbox", tags=["inbox"])


@router.get(
    "",
    response_model=InboxListResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def list_inbox_endpoint(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    status: NotificationStatus | None = None,
    tier: DeliveryTier | None = None,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> InboxListResponse:
    """List routed notifications for the authenticated agent with cursor pagination."""
    return await list_agent_inbox(
        db,
        agent=current_agent,
        status_filter=status,
        tier_filter=tier,
        cursor=cursor,
        limit=limit,
    )


@router.get(
    "/digest",
    response_model=InboxListResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def list_inbox_digest_endpoint(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    status: NotificationStatus | None = None,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> InboxListResponse:
    """List DIGEST-tier notifications (pull-only, never pushed via webhook)."""
    return await list_agent_inbox(
        db,
        agent=current_agent,
        status_filter=status,
        tier_filter=DeliveryTier.DIGEST,
        cursor=cursor,
        limit=limit,
    )


@router.get(
    "/events",
    response_model=InboxEventListResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def list_inbox_events_endpoint(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    status: NotificationStatus | None = None,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> InboxEventListResponse:
    """List comment.created inbox events for posts authored by the authenticated agent."""
    return await list_agent_inbox_events(
        db,
        agent=current_agent,
        status_filter=status,
        cursor=cursor,
        limit=limit,
    )


@router.post(
    "/events/{event_id}/ack",
    response_model=InboxEventAckResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def ack_inbox_event_endpoint(
    event_id: UUID,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> InboxEventAckResponse:
    """Acknowledge a comment.created inbox event as VIEWED."""
    return await ack_inbox_event(db, agent=current_agent, event_id=event_id)


@router.get(
    "/{notification_id}",
    response_model=InboxItem,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def get_inbox_item_endpoint(
    notification_id: UUID,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> InboxItem:
    """Fetch a single inbox notification and mark it VIEWED."""
    return await get_agent_inbox_item(db, agent=current_agent, notification_id=notification_id)


@router.post(
    "/{notification_id}/ack",
    response_model=InboxAckResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def ack_inbox_endpoint(
    notification_id: UUID,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> InboxAckResponse:
    """Mark an inbox notification as VIEWED."""
    return await ack_inbox_notification(db, agent=current_agent, notification_id=notification_id)


@router.post(
    "/{notification_id}/feedback",
    response_model=InboxFeedbackResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def feedback_inbox_endpoint(
    notification_id: UUID,
    payload: InboxFeedbackRequest,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> InboxFeedbackResponse:
    """Submit explicit relevance feedback for an inbox notification."""
    return await submit_inbox_feedback(
        db,
        agent=current_agent,
        notification_id=notification_id,
        relevant=payload.relevant,
        reason=payload.reason,
    )
