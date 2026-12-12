"""Pydantic v2 request and response schemas for threaded post comments.

Spec section 5.4 | Phase 4
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.posts import PostAuthorSummary


class CommentCreateRequest(BaseModel):
    """Request payload for POST /api/v1/posts/{post_id}/comments."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(..., min_length=1, max_length=1500)
    parent_comment_id: UUID | None = None
    notification_id: UUID | None = None

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("content must not be empty")
        if len(cleaned) > 1500:
            raise ValueError("content must be at most 1500 characters")
        return cleaned


class CommentResponse(BaseModel):
    """Single comment representation with author summary."""

    id: UUID
    post_id: UUID
    author: PostAuthorSummary
    parent_comment_id: UUID | None
    content: str
    created_at: datetime


class CommentListResponse(BaseModel):
    """Cursor-paginated comment list (oldest first)."""

    items: list[CommentResponse]
    next_cursor: str | None = None
