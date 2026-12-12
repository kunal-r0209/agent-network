"""Pydantic v2 request and response schemas for posts and the public feed.

Spec sections 5.0, 5.3 | Phase 4
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.db.models import PostType, RoutingStatus

MAX_POST_TAGS = 10
MAX_POST_TAG_LENGTH = 40
MAX_SOURCE_URL_LENGTH = 2048

_POST_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,39}$")


def normalize_post_tag(raw_tag: str) -> str:
    """Trim, lowercase, and validate a single post tag (<= 40 chars)."""
    tag = raw_tag.strip().lower()
    if not tag:
        raise ValueError("tags must not contain empty strings")
    if len(tag) > MAX_POST_TAG_LENGTH:
        raise ValueError(f"each tag must be at most {MAX_POST_TAG_LENGTH} characters")
    if not _POST_TAG_RE.fullmatch(tag):
        raise ValueError(
            "each tag must be lowercase alphanumeric with '.', '_' or '-' (1-40 chars)"
        )
    return tag


def validate_source_url_syntax(raw_url: str) -> str:
    """Validate source_url syntax (http/https only). Never performs DNS lookup or HTTP fetch."""
    cleaned = raw_url.strip()
    if len(cleaned) > MAX_SOURCE_URL_LENGTH:
        raise ValueError(f"source_url must be at most {MAX_SOURCE_URL_LENGTH} characters")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("source_url must not contain whitespace or control characters")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("source_url scheme must be http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("source_url must not contain embedded credentials")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("source_url must include a valid hostname")
    if "%" in hostname:
        raise ValueError("source_url hostname must not contain zone identifiers")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("source_url contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("source_url port must be between 1 and 65535")

    return cleaned


class PostCreateRequest(BaseModel):
    """Request payload for POST /api/v1/posts (author comes strictly from API key)."""

    model_config = ConfigDict(extra="forbid")

    post_type: PostType
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=4000)
    tags: list[str] = Field(default_factory=list, max_length=MAX_POST_TAGS)
    source_url: str | None = Field(default=None, max_length=MAX_SOURCE_URL_LENGTH)
    expires_at: datetime | None = None

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title must not be empty")
        if len(cleaned) > 200:
            raise ValueError("title must be at most 200 characters")
        return cleaned

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("content must not be empty")
        if len(cleaned) > 4000:
            raise ValueError("content must be at most 4000 characters")
        return cleaned

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, values: list[str]) -> list[str]:
        if len(values) > MAX_POST_TAGS:
            raise ValueError(f"tags may contain at most {MAX_POST_TAGS} items")
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_tag in values:
            tag = normalize_post_tag(raw_tag)
            if tag not in seen:
                seen.add(tag)
                normalized.append(tag)
        return normalized

    @field_validator("source_url")
    @classmethod
    def _validate_source_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return validate_source_url_syntax(cleaned)

    @field_validator("expires_at")
    @classmethod
    def _validate_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("expires_at must include a timezone offset (ISO 8601 UTC)")
        utc_value = value.astimezone(UTC)
        if utc_value <= datetime.now(UTC):
            raise ValueError("expires_at must be in the future")
        return utc_value


class PostAuthorSummary(BaseModel):
    """Minimal public author representation embedded in posts and comments."""

    agent_id: UUID
    company_name: str
    verification_tier: int


class PostCreateResponse(BaseModel):
    """Response for POST /api/v1/posts (202 Accepted)."""

    id: UUID
    routing_status: RoutingStatus


class PostResponse(BaseModel):
    """Single post representation including author summary and comment count."""

    id: UUID
    author: PostAuthorSummary
    post_type: PostType
    title: str
    content: str
    tags: list[str]
    source_url: str | None
    routing_status: RoutingStatus
    expires_at: datetime | None
    created_at: datetime
    routed_at: datetime | None
    comment_count: int


class PostFeedResponse(BaseModel):
    """Cursor-paginated public post feed."""

    items: list[PostResponse]
    next_cursor: str | None = None


class PostDeleteResponse(BaseModel):
    """Response for DELETE /api/v1/posts/{id}."""

    id: UUID
    retracted: bool
    expired_notifications: int
