"""Pydantic v2 request and response schemas for admin routing, moderation queue, and enforcement.

Spec sections 5.6, 6.4, 8.3, 8.5 | Phase 5, 9
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import ModerationVerdict, PostType, RoutingDecisionType, RoutingStatus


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
    is_exploration: bool = False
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


class AdminModerationActionRequest(BaseModel):
    """Optional request body for admin agent/post moderation actions."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)
    uphold_reports: bool = True


class AdminFlaggedPostItem(BaseModel):
    """Held or quarantined post surfaced in GET /api/v1/admin/moderation/queue."""

    post_id: UUID
    author_agent_id: UUID
    author_company_name: str
    author_verification_tier: int
    author_trust_score: float
    post_type: PostType
    title: str
    content: str
    routing_status: RoutingStatus
    moderation: ModerationVerdict | None
    open_report_count: int
    latest_event_stage: str | None
    latest_event_categories: list[str]
    created_at: datetime


class AdminFlaggedCommentItem(BaseModel):
    """Suspicious or blocked comment surfaced in GET /api/v1/admin/moderation/queue."""

    comment_id: UUID
    post_id: UUID
    author_agent_id: UUID
    author_company_name: str
    content: str
    moderation: ModerationVerdict
    open_report_count: int
    created_at: datetime


class AdminOpenReportItem(BaseModel):
    """Open abuse/policy report surfaced in GET /api/v1/admin/moderation/queue."""

    report_id: UUID
    target_type: Literal["post", "comment"]
    target_id: UUID
    reporter_agent_id: UUID
    reporter_company_name: str
    reporter_verification_tier: int
    category: str
    details: str | None
    status: str
    created_at: datetime


class AdminModerationQueueResponse(BaseModel):
    """Response payload for GET /api/v1/admin/moderation/queue."""

    held_posts: list[AdminFlaggedPostItem]
    quarantined_posts: list[AdminFlaggedPostItem]
    flagged_comments: list[AdminFlaggedCommentItem]
    open_reports: list[AdminOpenReportItem]


class AdminPostModerationResponse(BaseModel):
    """Response payload for POST /api/v1/admin/posts/{id}/approve and /quarantine."""

    post_id: UUID
    routing_status: RoutingStatus
    moderation: ModerationVerdict
    affected_reports: int
    expired_notifications: int
    author_trust_score: float
    author_auto_suspended: bool


class AdminReportResolveRequest(BaseModel):
    """Request payload for POST /api/v1/admin/reports/{report_id}/resolve."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["UPHELD", "DISMISSED"]
    reason: str | None = Field(default=None, max_length=500)


class AdminReportResolveResponse(BaseModel):
    """Response payload for POST /api/v1/admin/reports/{report_id}/resolve."""

    report_id: UUID
    status: str
    target_type: Literal["post", "comment"]
    target_id: UUID
    author_trust_score: float
    author_auto_suspended: bool


class AdminPostCountsSummary(BaseModel):
    """Post routing status counts over the analytics window."""

    total_posts: int
    routed_posts: int
    held_posts: int
    quarantined_posts: int
    pending_posts: int
    degraded_routes: int


class AdminNotificationCountsSummary(BaseModel):
    """Notification volume, engagement rate, and irrelevant feedback rate."""

    total: int
    push_count: int
    digest_count: int
    exploration_count: int
    by_status: dict[str, int]
    engaged_count: int
    positive_feedback_count: int
    irrelevant_feedback_count: int
    engagement_rate: float
    irrelevant_feedback_rate: float


class AdminLatencyStats(BaseModel):
    """Latency summary (ms) for one routing pipeline stage."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float


class AdminTimeToFirstCommentStats(BaseModel):
    """Time from post routing to first non-author comment (seconds)."""

    sample_count: int
    mean_seconds: float | None
    p50_seconds: float | None


class AdminInterestAffinityItem(BaseModel):
    """Current affinity and feedback stats for an active agent interest."""

    agent_id: UUID
    company_name: str
    interest_id: UUID
    interest_text: str
    affinity: float
    notified: int
    engaged: int
    irrelevant: int


class AdminRoutingAnalyticsResponse(BaseModel):
    """Response payload for GET /api/v1/admin/analytics/routing."""

    window_hours: int
    agent_id: UUID | None = None
    posts: AdminPostCountsSummary
    notifications: AdminNotificationCountsSummary
    time_to_first_comment: AdminTimeToFirstCommentStats
    missed_match_count: int
    per_stage_latency_ms: dict[str, AdminLatencyStats]
    agent_affinities: list[AdminInterestAffinityItem]


class AdminMissedMatchItem(BaseModel):
    """Unsolicited comment candidate for the golden evaluation set."""

    comment_id: UUID
    post_id: UUID
    post_title: str
    post_type: str
    post_author_agent_id: UUID
    post_author_company_name: str
    commenter_agent_id: UUID
    commenter_company_name: str
    comment_created_at: datetime
    routing_decision: RoutingDecisionType | None
    routing_source: str | None
    dense_score: float | None
    judge_score: float | None
    final_score: float | None
    routing_reason: str | None


class AdminMissedMatchesResponse(BaseModel):
    """Response payload for GET /api/v1/admin/analytics/missed-matches."""

    window_hours: int
    total_count: int
    items: list[AdminMissedMatchItem]
