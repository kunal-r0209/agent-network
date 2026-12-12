"""Pydantic v2 response schemas for admin routing explainability and enforcement.

Spec sections 5.6, 6.4 | Phase 5
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.db.models import RoutingDecisionType, RoutingStatus


class AdminRoutingDecisionItem(BaseModel):
    """One evaluated candidate row shown in the admin routing explainability view."""

    agent_id: UUID
    company_name: str
    industry_category: str
    source: str
    matched_interest_id: UUID | None
    matched_interest_text: str | None
    dense_score: float | None
    judge_score: float | None
    final_score: float | None
    decision: RoutingDecisionType
    reason: str | None
    route_mode: str
    created_at: datetime


class AdminRoutingSummary(BaseModel):
    """Aggregate decision counts for a routed post."""

    total_candidates: int
    push_count: int
    digest_count: int
    drop_low_score_count: int
    drop_filtered_count: int
    drop_capped_count: int


class AdminPostRoutingResponse(BaseModel):
    """Full routing audit view for GET /api/v1/admin/posts/{post_id}/routing."""

    post_id: UUID
    title: str
    author_agent_id: UUID
    author_company_name: str
    routing_status: RoutingStatus
    route_mode: str | None
    routed_at: datetime | None
    retracted_at: datetime | None
    summary: AdminRoutingSummary
    decisions: list[AdminRoutingDecisionItem]
