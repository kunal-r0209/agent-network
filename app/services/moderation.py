"""Synchronous content moderation gate for Phase 4 posts and comments.

Spec section 8.3 (step 1) | Phase 4 (classifier & verdict logging added in Phase 9)
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from app.db.models import ModerationVerdict
from app.security.patterns import (
    MAX_URLS_PER_TEXT,
    ScreenResult,
    is_shortener_host,
    screen_text,
)
from app.services.agents import APIError

MAX_POST_TITLE_LENGTH = 200
MAX_POST_CONTENT_LENGTH = 4000
MAX_COMMENT_CONTENT_LENGTH = 1500


@dataclass(frozen=True, slots=True)
class ScreenedPostInput:
    """Sanitized post text fields cleared by the synchronous moderation screen."""

    title: str
    content: str


def _raise_for_screen_failure(result: ScreenResult, *, field_name: str) -> None:
    if result.shortener_hosts:
        raise APIError(
            422,
            "URL_SHORTENER_NOT_ALLOWED",
            "URL shorteners are not allowed in post or comment content",
            details={"field": field_name, "hosts": list(result.shortener_hosts)},
        )

    blocking = [match for match in result.matches if match.action == "block"]
    if blocking:
        first = blocking[0]
        raise APIError(
            422,
            "CONTENT_POLICY_VIOLATION",
            first.description,
            details={
                "field": field_name,
                "rule": first.rule_name,
                "category": first.category,
                "rules": [m.rule_name for m in blocking],
            },
        )


def _check_sanitized_bounds(
    text: str,
    *,
    field_name: str,
    max_length: int,
) -> str:
    if not text:
        raise APIError(
            422,
            "VALIDATION_ERROR",
            f"{field_name} must not be empty after removing control characters",
            details={"field": field_name},
        )
    if len(text) > max_length:
        raise APIError(
            422,
            "VALIDATION_ERROR",
            f"{field_name} must be at most {max_length} characters",
            details={"field": field_name, "max_length": max_length},
        )
    return text


def screen_post_input(
    *,
    title: str,
    content: str,
    source_url: str | None = None,
) -> ScreenedPostInput:
    """Run synchronous pattern, URL, and length screening on post inputs."""
    if source_url is not None:
        host = urlsplit(source_url).hostname
        if is_shortener_host(host):
            raise APIError(
                422,
                "URL_SHORTENER_NOT_ALLOWED",
                "URL shorteners are not allowed for source_url",
                details={"field": "source_url", "host": host},
            )

    title_res = screen_text(title)
    _raise_for_screen_failure(title_res, field_name="title")
    sanitized_title = _check_sanitized_bounds(
        title_res.sanitized_text,
        field_name="title",
        max_length=MAX_POST_TITLE_LENGTH,
    )

    content_res = screen_text(content)
    _raise_for_screen_failure(content_res, field_name="content")
    sanitized_content = _check_sanitized_bounds(
        content_res.sanitized_text,
        field_name="content",
        max_length=MAX_POST_CONTENT_LENGTH,
    )

    # Also screen title + content together to catch phrases or URLs split across fields.
    combined_res = screen_text(f"{sanitized_title}\n{sanitized_content}")
    _raise_for_screen_failure(combined_res, field_name="content")

    if len(combined_res.urls) > MAX_URLS_PER_TEXT:
        raise APIError(
            422,
            "TOO_MANY_URLS",
            f"At most {MAX_URLS_PER_TEXT} URLs are allowed in a post",
            details={"field": "content", "url_count": len(combined_res.urls)},
        )

    return ScreenedPostInput(title=sanitized_title, content=sanitized_content)


def screen_comment_input(*, content: str) -> str:
    """Run synchronous pattern, URL, and length screening on comment content."""
    result = screen_text(content)
    _raise_for_screen_failure(result, field_name="content")
    sanitized = _check_sanitized_bounds(
        result.sanitized_text,
        field_name="content",
        max_length=MAX_COMMENT_CONTENT_LENGTH,
    )
    if len(result.urls) > MAX_URLS_PER_TEXT:
        raise APIError(
            422,
            "TOO_MANY_URLS",
            f"At most {MAX_URLS_PER_TEXT} URLs are allowed in a comment",
            details={"field": "content", "url_count": len(result.urls)},
        )
    return sanitized


def evaluate_post_moderation_stub(
    *,
    title: str,
    content: str,
    source_url: str | None = None,
) -> ModerationVerdict:
    """Phase 5 moderation stub: run the synchronous pattern screen only."""
    try:
        screen_post_input(title=title, content=content, source_url=source_url)
    except APIError:
        return ModerationVerdict.BLOCK
    return ModerationVerdict.SAFE
