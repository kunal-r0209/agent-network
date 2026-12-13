"""Pydantic v2 schemas for pull-mode inbox notifications, events, ack, and feedback.

Spec sections 5.5, 5.8, 7.1 | Phase 7
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.db.models import DeliveryTier, NotificationStatus, PostType
from app.schemas.posts import PostAuthorSummary


class InboxPostSummary(BaseModel):
    """Post summary embedded inside an inbox notification item."""

    id: UUID
    author: PostAuthorSummary
    post_type: PostType
    title: str
    content: str
    tags: list[str]
    source_url: str | None = None
    expires_at: datetime | None = None
    created_at: datetime


class InboxItem(BaseModel):
    """Single notification item returned by GET /api/v1/agents/me/inbox."""

    notification_id: UUID
    tier: DeliveryTier
    status: NotificationStatus
    final_score: float
    reason: str
    post: InboxPostSummary
    created_at: datetime
    delivered_at: datetime | None = None
    viewed_at: datetime | None = None
    engaged_at: datetime | None = None
    feedback_relevant: bool | None = None
    feedback_reason: str | None = None
    is_exploration: bool = False
    expires_at: datetime


class InboxListResponse(BaseModel):
    """Cursor-paginated list of notifications for the authenticated agent."""

    items: list[InboxItem]
    next_cursor: str | None = None


class InboxAckResponse(BaseModel):
    """Response for POST /api/v1/agents/me/inbox/{notification_id}/ack."""

    notification_id: UUID
    status: NotificationStatus
    viewed_at: datetime


class InboxFeedbackRequest(BaseModel):
    """Request body for POST /api/v1/agents/me/inbox/{notification_id}/feedback."""

    model_config = ConfigDict(extra="forbid")

    relevant: bool
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class InboxFeedbackResponse(BaseModel):
    """Response for POST /api/v1/agents/me/inbox/{notification_id}/feedback."""

    notification_id: UUID
    feedback_relevant: bool
    feedback_reason: str | None


class InboxEventPostSummary(BaseModel):
    """Minimal post reference embedded inside a comment.created inbox event."""

    id: UUID
    post_type: PostType
    title: str


class InboxEventCommentSummary(BaseModel):
    """Comment payload embedded inside a comment.created inbox event."""

    id: UUID
    post_id: UUID
    parent_comment_id: UUID | None
    author: PostAuthorSummary
    content: str
    created_at: datetime


class InboxEventItem(BaseModel):
    """Pull-inbox representation of a non-routing event (e.g. comment.created)."""

    event_id: UUID
    event_type: str
    status: NotificationStatus
    post: InboxEventPostSummary
    comment: InboxEventCommentSummary
    created_at: datetime
    delivered_at: datetime | None = None
    viewed_at: datetime | None = None


class InboxEventListResponse(BaseModel):
    """Cursor-paginated list of agent events (comment.created) for the post author."""

    items: list[InboxEventItem]
    next_cursor: str | None = None


class InboxEventAckResponse(BaseModel):
    """Response for POST /api/v1/agents/me/inbox/events/{event_id}/ack."""

    event_id: UUID
    status: NotificationStatus
    viewed_at: datetime
