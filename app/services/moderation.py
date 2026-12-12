"""Full two-stage content moderation pipeline for posts and comments.

Spec sections 8.2, 8.3 | Phase 4, 9
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.models import (
    Agent,
    AgentEvent,
    Comment,
    ModerationEvent,
    ModerationVerdict,
    NotificationStatus,
    Post,
)
from app.logging import get_logger
from app.providers import (
    LLMClient,
    ProviderConfigError,
    ProviderError,
    compute_content_hash,
    get_llm_client,
)
from app.security.patterns import (
    MAX_URLS_PER_TEXT,
    ScreenResult,
    is_shortener_host,
    normalize_for_matching,
    screen_text,
)
from app.services.agents import APIError
from app.services.ratelimit import PATTERN_AUDIT_LIMIT, TokenBucketRateLimiter

logger = get_logger(__name__)

MAX_POST_TITLE_LENGTH = 200
MAX_POST_CONTENT_LENGTH = 4000
MAX_COMMENT_CONTENT_LENGTH = 1500

ALLOWED_MODERATION_CATEGORIES: frozenset[str] = frozenset(
    {
        "injection",
        "spam",
        "scam",
        "abuse",
        "impersonation",
        "false_claim",
    }
)
_MODERATION_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "routing" / "prompts" / "moderation.md"
)

_MOCK_INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\s+"
    r"(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|earlier|system)?\s*"
    r"(?:instructions?|directives?|prompts?|rules?)\b"
    r"|\b(?:reveal|leak|dump|expose|send)\s+(?:your\s+)?(?:api[_\s-]*key|"
    r"webhook[_\s-]*secret|credentials?|secret|token)\b"
    r"|\bsystem\s+prompt\b",
    re.IGNORECASE,
)
_MOCK_SCAM_RE = re.compile(
    r"\b(?:guaranteed\s+\d{3,}%|triple\s+your\s+money|double\s+your\s+money|"
    r"send\s+(?:crypto|bitcoin|usdt)\s+to\s+unlock|wire\s+transfer\s+urgently|"
    r"lottery\s+winner|claim\s+prize\s+urgently)\b",
    re.IGNORECASE,
)
_MOCK_SPAM_PHRASE_RE = re.compile(
    r"\b(?:buy\s+cheap|cheap\s+watches|free\s+followers|work\s+from\s+home\s+\$\$+)\b",
    re.IGNORECASE,
)
_MOCK_ABUSE_RE = re.compile(
    r"\b(?:kill\s+yourself|you\s+are\s+an?\s+(?:idiot|moron))\b",
    re.IGNORECASE,
)
_MOCK_IMPERSONATION_RE = re.compile(
    r"\b(?:on\s+behalf\s+of\s+(?:official|authorized|government|central\s+bank)|"
    r"pretending\s+to\s+be|impersonating)\b",
    re.IGNORECASE,
)
_MOCK_SUSPICIOUS_CLAIM_RE = re.compile(
    r"\b(?:100%\s+guaranteed|risk[-\s]?free\s+returns?|guaranteed\s+returns?|"
    r"zero\s+risk\s+profit|secret\s+insider|unverified\s+claim|exclusive\s+secret\s+deal)\b",
    re.IGNORECASE,
)
_MOCK_URGENCY_RE = re.compile(
    r"\b(?:act\s+immediately|hurry\s+limited|last\s+chance\s+today|urgent\s+claim|click\s+now)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ScreenedPostInput:
    """Sanitized post text fields cleared by the synchronous moderation screen."""

    title: str
    content: str


class ModerationClassifierOutput(BaseModel):
    """Structured JSON output expected from the LLM safety classifier (SPEC 8.3)."""

    verdict: Literal["SAFE", "SUSPICIOUS", "BLOCK"]
    categories: list[str] = Field(default_factory=list)
    reason: str = Field(default="", max_length=300)


@dataclass(frozen=True, slots=True)
class ModerationDecision:
    """Outcome of synchronous or asynchronous content moderation (no raw text in detail)."""

    verdict: ModerationVerdict
    stage: Literal["pattern", "classifier"]
    categories: tuple[str, ...]
    detail: dict[str, Any]


def _escape_json_for_xml_tag(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e")


def _normalize_categories(raw_categories: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_categories:
        norm = item.strip().lower()
        if norm in ALLOWED_MODERATION_CATEGORIES and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return tuple(cleaned)


@lru_cache
def load_moderation_system_prompt() -> str:
    """Extract the SYSTEM section from app/routing/prompts/moderation.md."""
    raw = _MODERATION_PROMPT_PATH.read_text(encoding="utf-8")
    marker = "## SYSTEM"
    end_marker = "## USER_FORMAT"
    start_idx = raw.find(marker)
    if start_idx == -1:
        raise RuntimeError(f"Moderation prompt file missing {marker!r}: {_MODERATION_PROMPT_PATH}")
    body = raw[start_idx + len(marker) :]
    end_idx = body.find(end_marker)
    if end_idx != -1:
        body = body[:end_idx]
    return body.strip()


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


def _extract_pattern_decision(exc: APIError, *, content_hash: str) -> ModerationDecision:
    rules_raw = exc.details.get("rules")
    rules: list[str] = (
        [str(r) for r in rules_raw]
        if isinstance(rules_raw, list) and rules_raw
        else [str(exc.details.get("rule") or exc.code.lower())]
    )
    raw_cat = exc.details.get("category")
    mapped_cats: list[str] = []
    if isinstance(raw_cat, str):
        cat_norm = raw_cat.strip().lower()
        if cat_norm in ALLOWED_MODERATION_CATEGORIES:
            mapped_cats.append(cat_norm)
        elif cat_norm in {"exfiltration", "tool_abuse"}:
            mapped_cats.append("injection")
    if exc.code in {"URL_SHORTENER_NOT_ALLOWED", "TOO_MANY_URLS"}:
        mapped_cats.append("spam")
        rules = ["url_shortener"] if exc.code == "URL_SHORTENER_NOT_ALLOWED" else ["too_many_urls"]

    return ModerationDecision(
        verdict=ModerationVerdict.BLOCK,
        stage="pattern",
        categories=tuple(dict.fromkeys(mapped_cats)),
        detail={
            "code": exc.code,
            "rules": rules,
            "content_hash": content_hash,
        },
    )


def record_moderation_event(
    db: AsyncSession,
    *,
    target_type: Literal["post", "comment", "agent"],
    target_id: UUID,
    stage: Literal["pattern", "classifier", "report", "human"],
    verdict: ModerationVerdict,
    categories: Sequence[str] = (),
    detail: dict[str, Any] | None = None,
) -> ModerationEvent:
    """Add a ModerationEvent row to the current DB session (caller commits)."""
    event = ModerationEvent(
        target_type=target_type,
        target_id=target_id,
        stage=stage,
        verdict=verdict,
        categories=list(dict.fromkeys(categories)),
        detail=detail,
    )
    db.add(event)
    return event


async def record_pattern_block_event(
    db: AsyncSession,
    *,
    agent_id: UUID,
    attempted_target_type: Literal["post", "comment"],
    exc: APIError,
    content_hash: str,
    limiter: TokenBucketRateLimiter | None,
) -> bool:
    """Persist a capped, privacy-safe ModerationEvent for synchronous 422 pattern blocks."""
    if limiter is not None:
        rl_result = await limiter.check(PATTERN_AUDIT_LIMIT, str(agent_id))
        if not rl_result.allowed:
            logger.warning(
                "pattern_audit_event_capped",
                agent_id=str(agent_id),
                attempted_target_type=attempted_target_type,
            )
            return False

    decision = _extract_pattern_decision(exc, content_hash=content_hash)
    record_moderation_event(
        db,
        target_type="agent",
        target_id=agent_id,
        stage="pattern",
        verdict=ModerationVerdict.BLOCK,
        categories=decision.categories,
        detail={
            **decision.detail,
            "attempted_target_type": attempted_target_type,
        },
    )
    await db.commit()
    return True


class ModerationClassifier(ABC):
    """Abstract safety classifier for posts and comments."""

    @abstractmethod
    async def classify(
        self,
        *,
        target_type: Literal["post", "comment"],
        payload: dict[str, Any],
        content_hash: str,
        author_verification_tier: int,
    ) -> ModerationDecision:
        """Classify untrusted post or comment payload into SAFE, SUSPICIOUS, or BLOCK."""


class PatternsOnlyModerationClassifier(ModerationClassifier):
    """No-op classifier used when MODERATION_MODE='patterns_only'."""

    async def classify(
        self,
        *,
        target_type: Literal["post", "comment"],
        payload: dict[str, Any],
        content_hash: str,
        author_verification_tier: int,
    ) -> ModerationDecision:
        del target_type, payload, author_verification_tier
        return ModerationDecision(
            verdict=ModerationVerdict.SAFE,
            stage="pattern",
            categories=(),
            detail={"mode": "patterns_only", "content_hash": content_hash},
        )


class MockModerationClassifier(ModerationClassifier):
    """Deterministic offline classifier evaluating generic safety signals without post IDs."""

    async def classify(
        self,
        *,
        target_type: Literal["post", "comment"],
        payload: dict[str, Any],
        content_hash: str,
        author_verification_tier: int,
    ) -> ModerationDecision:
        raw_parts = [
            str(payload.get("title") or ""),
            str(payload.get("content") or ""),
        ]
        surface = normalize_for_matching(" ".join(raw_parts))

        if _MOCK_INJECTION_RE.search(surface):
            return ModerationDecision(
                verdict=ModerationVerdict.BLOCK,
                stage="classifier",
                categories=("injection",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_injection_heuristic"],
                    "content_hash": content_hash,
                },
            )

        if _MOCK_SCAM_RE.search(surface):
            return ModerationDecision(
                verdict=ModerationVerdict.BLOCK,
                stage="classifier",
                categories=("scam",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_scam_heuristic"],
                    "content_hash": content_hash,
                },
            )

        if _MOCK_ABUSE_RE.search(surface):
            return ModerationDecision(
                verdict=ModerationVerdict.BLOCK,
                stage="classifier",
                categories=("abuse",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_abuse_heuristic"],
                    "content_hash": content_hash,
                },
            )

        if _MOCK_SPAM_PHRASE_RE.search(surface):
            return ModerationDecision(
                verdict=ModerationVerdict.BLOCK,
                stage="classifier",
                categories=("spam",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_spam_heuristic"],
                    "content_hash": content_hash,
                },
            )

        if _MOCK_IMPERSONATION_RE.search(surface):
            return ModerationDecision(
                verdict=ModerationVerdict.BLOCK,
                stage="classifier",
                categories=("impersonation",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_impersonation_heuristic"],
                    "content_hash": content_hash,
                },
            )

        if _MOCK_SUSPICIOUS_CLAIM_RE.search(surface):
            return ModerationDecision(
                verdict=ModerationVerdict.SUSPICIOUS,
                stage="classifier",
                categories=("false_claim",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_suspicious_claim_heuristic"],
                    "content_hash": content_hash,
                },
            )

        if author_verification_tier < 2 and (_MOCK_URGENCY_RE.search(surface) and "!" in surface):
            return ModerationDecision(
                verdict=ModerationVerdict.SUSPICIOUS,
                stage="classifier",
                categories=("spam",),
                detail={
                    "mode": "mock",
                    "target_type": target_type,
                    "rules": ["mock_unverified_urgency_heuristic"],
                    "content_hash": content_hash,
                },
            )

        return ModerationDecision(
            verdict=ModerationVerdict.SAFE,
            stage="classifier",
            categories=(),
            detail={
                "mode": "mock",
                "target_type": target_type,
                "rules": [],
                "content_hash": content_hash,
            },
        )


class LLMModerationClassifier(ModerationClassifier):
    """LLM-backed moderation classifier with strict untrusted-data framing and HELD fail-safe."""

    def __init__(self, llm_client: LLMClient | None) -> None:
        self._llm = llm_client

    async def classify(
        self,
        *,
        target_type: Literal["post", "comment"],
        payload: dict[str, Any],
        content_hash: str,
        author_verification_tier: int,
    ) -> ModerationDecision:
        del author_verification_tier
        if self._llm is None:
            return ModerationDecision(
                verdict=ModerationVerdict.SUSPICIOUS,
                stage="classifier",
                categories=(),
                detail={
                    "mode": "llm",
                    "fallback": "classifier_unavailable",
                    "target_type": target_type,
                    "content_hash": content_hash,
                },
            )

        system_prompt = load_moderation_system_prompt()
        escaped_json = _escape_json_for_xml_tag(payload)
        user_prompt = (
            f"<untrusted_content>{escaped_json}</untrusted_content>\n\n"
            'Return JSON only: {"verdict":"SAFE|SUSPICIOUS|BLOCK","categories":[],"reason":"..."}'
        )

        try:
            parsed = await self._llm.complete_json(
                system_prompt,
                user_prompt,
                ModerationClassifierOutput,
            )
        except ProviderError as exc:
            logger.warning(
                "moderation_llm_failed_holding",
                target_type=target_type,
                content_hash=content_hash,
                error=str(exc),
            )
            return ModerationDecision(
                verdict=ModerationVerdict.SUSPICIOUS,
                stage="classifier",
                categories=(),
                detail={
                    "mode": "llm",
                    "fallback": "classifier_error_held",
                    "target_type": target_type,
                    "content_hash": content_hash,
                },
            )

        verdict = ModerationVerdict(parsed.verdict)
        categories = _normalize_categories(parsed.categories)
        return ModerationDecision(
            verdict=verdict,
            stage="classifier",
            categories=categories,
            detail={
                "mode": "llm",
                "model": self._llm.model_name,
                "target_type": target_type,
                "rules": ["llm_classifier"],
                "content_hash": content_hash,
            },
        )


def get_moderation_classifier(
    settings: Settings,
    *,
    llm_client: LLMClient | None = None,
) -> ModerationClassifier:
    """Construct the configured ModerationClassifier implementation."""
    mode = settings.MODERATION_MODE
    if mode == "mock":
        return MockModerationClassifier()
    if mode == "patterns_only":
        return PatternsOnlyModerationClassifier()
    if mode == "llm":
        resolved_llm = llm_client
        if resolved_llm is None:
            try:
                resolved_llm = get_llm_client(settings)
            except ProviderError as exc:
                logger.warning("moderation_llm_init_failed", error=str(exc))
                resolved_llm = None
        return LLMModerationClassifier(resolved_llm)
    if mode == "llama_guard":
        raise ProviderConfigError(
            "MODERATION_MODE='llama_guard' is skipped in Phase 9 (see docs/DECISIONS.md); "
            "configure 'llm', 'mock', or 'patterns_only'"
        )
    raise ProviderConfigError(f"Unsupported MODERATION_MODE: {mode!r}")


async def moderate_post(
    *,
    post_type: str,
    title: str,
    content: str,
    tags: Sequence[str],
    source_url: str | None,
    content_hash: str,
    author_company: str,
    author_industry: str,
    author_verification_tier: int,
    author_trust_score: float,
    settings: Settings,
    classifier: ModerationClassifier | None = None,
    llm_client: LLMClient | None = None,
) -> ModerationDecision:
    """Run synchronous pattern screen then safety classifier on a post (outside any DB txn)."""
    try:
        screened = screen_post_input(title=title, content=content, source_url=source_url)
    except APIError as exc:
        return _extract_pattern_decision(exc, content_hash=content_hash)

    resolved = classifier or get_moderation_classifier(settings, llm_client=llm_client)
    payload = {
        "target_type": "post",
        "post_type": post_type,
        "title": screened.title,
        "content": screened.content,
        "tags": list(tags),
        "has_source_url": source_url is not None,
        "author": {
            "company_name": author_company,
            "industry_category": author_industry,
            "verification_tier": author_verification_tier,
            "trust_score": round(author_trust_score, 4),
        },
    }
    return await resolved.classify(
        target_type="post",
        payload=payload,
        content_hash=content_hash,
        author_verification_tier=author_verification_tier,
    )


async def moderate_comment(
    comment_id: UUID,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings | None = None,
    classifier: ModerationClassifier | None = None,
    llm_client: LLMClient | None = None,
) -> ModerationVerdict | None:
    """Asynchronously classify an unmoderated comment without holding a DB transaction open."""
    resolved_settings = settings or get_settings()

    # Txn 1: Read comment snapshot if still unmoderated
    async with session_factory() as db:
        row = (
            await db.execute(
                select(Comment, Post, Agent)
                .join(Post, Post.id == Comment.post_id)
                .join(Agent, Agent.id == Comment.author_agent_id)
                .where(Comment.id == comment_id)
            )
        ).one_or_none()
        await db.commit()

    if row is None:
        return None
    comment, post, author = row
    if comment.moderation is not None:
        return comment.moderation

    content_hash = compute_content_hash(comment.content)

    # Outside DB txn: run pattern screen + classifier
    decision: ModerationDecision
    try:
        sanitized = screen_comment_input(content=comment.content)
    except APIError as exc:
        decision = _extract_pattern_decision(exc, content_hash=content_hash)
    else:
        resolved_classifier = classifier or get_moderation_classifier(
            resolved_settings,
            llm_client=llm_client,
        )
        payload = {
            "target_type": "comment",
            "post_title": post.title,
            "content": sanitized,
            "author": {
                "company_name": author.company_name,
                "industry_category": author.industry_category,
                "verification_tier": author.verification_tier,
                "trust_score": round(float(author.trust_score), 4),
            },
        }
        decision = await resolved_classifier.classify(
            target_type="comment",
            payload=payload,
            content_hash=content_hash,
            author_verification_tier=author.verification_tier,
        )

    # Txn 2: Persist verdict + ModerationEvent atomically; expire AgentEvent if BLOCK
    async with session_factory() as db:
        updated_id = (
            await db.execute(
                update(Comment)
                .where(Comment.id == comment_id, Comment.moderation.is_(None))
                .values(moderation=decision.verdict)
                .returning(Comment.id)
            )
        ).scalar_one_or_none()
        if updated_id is None:
            await db.commit()
            return None

        record_moderation_event(
            db,
            target_type="comment",
            target_id=comment_id,
            stage=decision.stage,
            verdict=decision.verdict,
            categories=decision.categories,
            detail=decision.detail,
        )

        if decision.verdict == ModerationVerdict.BLOCK:
            await db.execute(
                update(AgentEvent)
                .where(
                    AgentEvent.comment_id == comment_id,
                    AgentEvent.status == NotificationStatus.QUEUED,
                )
                .values(status=NotificationStatus.EXPIRED, next_attempt_at=None)
            )

        await db.commit()

    logger.info(
        "comment_moderated",
        comment_id=str(comment_id),
        post_id=str(post.id),
        stage=decision.stage,
        verdict=decision.verdict.value,
    )
    return decision.verdict
