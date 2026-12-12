"""Idempotency-Key validation and conflict checking for posts and comments.

Spec section 3.3, 5.0 | Phase 4
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Comment, Post, PostType
from app.services.agents import APIError

MAX_IDEMPOTENCY_KEY_LENGTH = 255


def validate_idempotency_key(raw_key: str | None) -> str | None:
    """Validate and normalize an optional Idempotency-Key header value."""
    if raw_key is None:
        return None
    cleaned = raw_key.strip()
    if not cleaned:
        raise APIError(
            422,
            "INVALID_IDEMPOTENCY_KEY",
            "Idempotency-Key header must not be empty",
            details={"header": "Idempotency-Key"},
        )
    if len(cleaned) > MAX_IDEMPOTENCY_KEY_LENGTH:
        raise APIError(
            422,
            "INVALID_IDEMPOTENCY_KEY",
            f"Idempotency-Key header must be at most {MAX_IDEMPOTENCY_KEY_LENGTH} characters",
            details={"header": "Idempotency-Key"},
        )
    if not cleaned.isascii() or any(ord(ch) <= 32 or ord(ch) >= 127 for ch in cleaned):
        raise APIError(
            422,
            "INVALID_IDEMPOTENCY_KEY",
            "Idempotency-Key header must contain printable ASCII without whitespace",
            details={"header": "Idempotency-Key"},
        )
    return cleaned


def _normalize_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


async def get_idempotent_post(
    db: AsyncSession,
    *,
    author_agent_id: UUID,
    idempotency_key: str,
    post_type: PostType,
    title: str,
    content: str,
    tags: list[str],
    source_url: str | None,
    expires_at: datetime | None,
) -> Post | None:
    """Return matching existing post for (author, idempotency_key) or raise 409 on mismatch."""
    existing = (
        await db.execute(
            select(Post).where(
                Post.author_agent_id == author_agent_id,
                Post.idempotency_key == idempotency_key,
            )
        )
    ).scalar_one_or_none()
    if existing is None:
        return None

    same_payload = (
        existing.post_type == post_type
        and existing.title == title
        and existing.content == content
        and list(existing.tags) == list(tags)
        and existing.source_url == source_url
        and _normalize_utc(existing.expires_at) == _normalize_utc(expires_at)
    )
    if not same_payload:
        raise APIError(
            409,
            "IDEMPOTENCY_CONFLICT",
            "Idempotency-Key was already used for a different post payload",
            details={"header": "Idempotency-Key"},
        )
    return existing


async def get_idempotent_comment(
    db: AsyncSession,
    *,
    author_agent_id: UUID,
    idempotency_key: str,
    post_id: UUID,
    parent_comment_id: UUID | None,
    content: str,
) -> Comment | None:
    """Return matching existing comment for (author, idempotency_key) or raise 409 on mismatch."""
    existing = (
        await db.execute(
            select(Comment).where(
                Comment.author_agent_id == author_agent_id,
                Comment.idempotency_key == idempotency_key,
            )
        )
    ).scalar_one_or_none()
    if existing is None:
        return None

    same_payload = (
        existing.post_id == post_id
        and existing.parent_comment_id == parent_comment_id
        and existing.content == content
    )
    if not same_payload:
        raise APIError(
            409,
            "IDEMPOTENCY_CONFLICT",
            "Idempotency-Key was already used for a different comment payload",
            details={"header": "Idempotency-Key"},
        )
    return existing
