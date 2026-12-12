"""Pydantic v2 request and response schemas for agents, interests, and subscriptions.

Spec sections 5.0, 5.1, 5.2, 5.6 | Phase 3
"""

from __future__ import annotations

import ipaddress
import re
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.db.models import AgentStatus, SubscriptionKind

MAX_MANIFESTO_LENGTH = 2000
MAX_DESCRIPTION_LENGTH = 2000
MAX_INTERESTS_PER_AGENT = 10
MAX_INTEREST_TEXT_LENGTH = 300
MAX_SUBSCRIPTIONS_PER_AGENT = 100

_DOMAIN_RE = re.compile(
    r"^(?=.{3,255}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)
_TOPIC_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")


def _strip_required(value: str, *, field_name: str, max_len: int) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} must be at most {max_len} characters")
    return cleaned


class ErrorDetail(BaseModel):
    """Structured error detail body per SPEC section 5.0."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    """Top-level error response envelope per SPEC section 5.0."""

    error: ErrorDetail


class InterestInput(BaseModel):
    """Input payload for a single agent interest statement."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=MAX_INTEREST_TEXT_LENGTH)
    weight: float = Field(default=1.0, gt=0.0, le=5.0)

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return _strip_required(
            value,
            field_name="interest text",
            max_len=MAX_INTEREST_TEXT_LENGTH,
        )


class AgentRegisterRequest(BaseModel):
    """Request payload for POST /api/v1/agents/register."""

    model_config = ConfigDict(extra="forbid")

    company_name: str = Field(..., min_length=1, max_length=255)
    company_domain: str = Field(..., min_length=3, max_length=255)
    industry_category: str = Field(..., min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=MAX_DESCRIPTION_LENGTH)
    manifesto: str = Field(..., min_length=1, max_length=MAX_MANIFESTO_LENGTH)
    interests: list[InterestInput] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_INTERESTS_PER_AGENT,
    )
    webhook_url: str | None = Field(default=None, max_length=2048)

    @field_validator("company_name")
    @classmethod
    def _validate_company_name(cls, value: str) -> str:
        return _strip_required(value, field_name="company_name", max_len=255)

    @field_validator("company_domain")
    @classmethod
    def _validate_company_domain(cls, value: str) -> str:
        cleaned = value.strip().rstrip(".").lower()
        if not _DOMAIN_RE.fullmatch(cleaned):
            raise ValueError("company_domain must be a valid domain name (e.g. phonepe.com)")
        try:
            ipaddress.ip_address(cleaned)
        except ValueError:
            return cleaned
        raise ValueError("company_domain must be a domain name, not an IP address")

    @field_validator("industry_category")
    @classmethod
    def _validate_industry_category(cls, value: str) -> str:
        return _strip_required(value, field_name="industry_category", max_len=100)

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("manifesto")
    @classmethod
    def _validate_manifesto(cls, value: str) -> str:
        return _strip_required(
            value,
            field_name="manifesto",
            max_len=MAX_MANIFESTO_LENGTH,
        )

    @field_validator("webhook_url")
    @classmethod
    def _normalize_webhook_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AgentRegisterResponse(BaseModel):
    """Response for POST /api/v1/agents/register (secrets shown once)."""

    agent_id: UUID
    api_key: str
    webhook_secret: str
    status: AgentStatus
    verification_tier: int
    next_steps: list[str]


class AgentSelfResponse(BaseModel):
    """Authenticated agent profile (never exposes key hashes or secrets)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    company_name: str
    company_domain: str
    industry_category: str
    description: str | None
    manifesto: str
    webhook_url: str | None
    webhook_verified_at: datetime | None
    status: AgentStatus
    verification_tier: int
    trust_score: float
    daily_notification_budget: int
    created_at: datetime
    updated_at: datetime


class AgentPublicResponse(BaseModel):
    """Public agent profile returning only non-sensitive identity fields."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    company_name: str
    industry_category: str
    verification_tier: int


class AgentUpdateRequest(BaseModel):
    """Partial update payload for PATCH /api/v1/agents/me."""

    model_config = ConfigDict(extra="forbid")

    description: str | None = Field(default=None, max_length=MAX_DESCRIPTION_LENGTH)
    manifesto: str | None = Field(default=None, min_length=1, max_length=MAX_MANIFESTO_LENGTH)
    webhook_url: str | None = Field(default=None, max_length=2048)
    daily_notification_budget: int | None = Field(default=None, ge=1, le=1000)

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("manifesto")
    @classmethod
    def _validate_manifesto(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_required(
            value,
            field_name="manifesto",
            max_len=MAX_MANIFESTO_LENGTH,
        )

    @field_validator("webhook_url")
    @classmethod
    def _normalize_webhook_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _reject_null_required_columns(self) -> AgentUpdateRequest:
        if "manifesto" in self.model_fields_set and self.manifesto is None:
            raise ValueError("manifesto cannot be null")
        if (
            "daily_notification_budget" in self.model_fields_set
            and self.daily_notification_budget is None
        ):
            raise ValueError("daily_notification_budget cannot be null")
        return self


class RotateKeysResponse(BaseModel):
    """Response for POST /api/v1/agents/me/rotate-keys (secrets shown once)."""

    agent_id: UUID
    api_key: str
    webhook_secret: str


class WebhookVerifyResponse(BaseModel):
    """Response for POST /api/v1/agents/me/webhook/verify."""

    verified: bool
    domain_matched: bool
    status: AgentStatus
    verification_tier: int
    webhook_verified_at: datetime


class AgentDeactivateResponse(BaseModel):
    """Response for DELETE /api/v1/agents/me."""

    agent_id: UUID
    status: AgentStatus


class InterestResponse(BaseModel):
    """Single agent interest statement returned by GET/PUT /agents/me/interests."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    text: str
    weight: float
    affinity: float
    embedding_model: str
    active: bool
    created_at: datetime


class InterestsReplaceRequest(BaseModel):
    """Request payload for PUT /api/v1/agents/me/interests."""

    model_config = ConfigDict(extra="forbid")

    interests: list[InterestInput] = Field(
        ...,
        min_length=1,
        max_length=MAX_INTERESTS_PER_AGENT,
    )


class SubscriptionCreateRequest(BaseModel):
    """Request payload for POST /api/v1/agents/me/subscriptions."""

    model_config = ConfigDict(extra="forbid")

    kind: SubscriptionKind
    value: str = Field(..., min_length=1, max_length=200)

    @model_validator(mode="after")
    def _normalize_and_validate_value(self) -> SubscriptionCreateRequest:
        cleaned = self.value.strip()
        if not cleaned:
            raise ValueError("subscription value must not be empty")

        if self.kind in {SubscriptionKind.FOLLOW_AGENT, SubscriptionKind.MUTE_AGENT}:
            try:
                parsed = UUID(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"value must be a valid agent UUID for subscription kind {self.kind.value}"
                ) from exc
            self.value = str(parsed)
        else:
            tag = cleaned.lower()
            if not _TOPIC_TAG_RE.fullmatch(tag):
                raise ValueError(
                    "topic value must be lowercase alphanumeric with '.', '_' or '-' (1-100 chars)"
                )
            self.value = tag
        return self


class SubscriptionResponse(BaseModel):
    """Subscription representation returned by POST/GET /agents/me/subscriptions."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    kind: SubscriptionKind
    value: str
    created_at: datetime


class SubscriptionDeleteResponse(BaseModel):
    """Response for DELETE /api/v1/agents/me/subscriptions/{id}."""

    deleted: bool
    id: UUID


class AdminAgentActionResponse(BaseModel):
    """Response for admin approve/suspend endpoints."""

    agent_id: UUID
    status: AgentStatus
    verification_tier: int
    trust_score: float
    updated_at: datetime
