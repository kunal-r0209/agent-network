"""Pydantic v2 request and response schemas for abuse/policy reports.

Spec sections 4, 5.6, 8.5 | Phase 9
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.security.patterns import strip_invisible_chars

ReportCategory = Literal[
    "spam",
    "scam",
    "false_claim",
    "impersonation",
    "injection",
    "abuse",
]
MAX_REPORT_DETAILS_LENGTH = 1000


class ReportCreateRequest(BaseModel):
    """Request payload for POST /api/v1/posts/{id}/report and /comments/{id}/report."""

    model_config = ConfigDict(extra="forbid")

    category: ReportCategory
    details: str | None = Field(default=None, max_length=MAX_REPORT_DETAILS_LENGTH)

    @field_validator("details")
    @classmethod
    def _sanitize_details(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = strip_invisible_chars(value)
        if not cleaned:
            return None
        if len(cleaned) > MAX_REPORT_DETAILS_LENGTH:
            raise ValueError(f"details must be at most {MAX_REPORT_DETAILS_LENGTH} characters")
        return cleaned


class ReportCreateResponse(BaseModel):
    """Response payload for filing a post or comment report."""

    report_id: UUID
    target_type: Literal["post", "comment"]
    target_id: UUID
    category: ReportCategory
    status: str
    auto_held: bool
    created_at: datetime
