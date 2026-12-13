"""Judge interface with LLM, Cross-Encoder, Mock, and degraded-mode fallback.

Spec section 6.3 | Phase 5
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol, cast
from uuid import UUID

from pydantic import BaseModel, Field

from app.config import Settings
from app.logging import get_logger
from app.providers import LLMClient, ProviderError, RedisCacheClient
from app.routing.candidates import Candidate, PostContext
from app.security.patterns import strip_invisible_chars

logger = get_logger(__name__)

MAX_JUDGE_REASON_LENGTH = 300
DEFAULT_CROSS_ENCODER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_JUDGE_CACHE_TTL_SECONDS = 86_400
_JUDGE_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "judge.md"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class JudgeUnavailable(Exception):
    """Raised when the judge cannot score candidates and routing must degrade."""


@dataclass(frozen=True, slots=True)
class JudgeResult:
    """Relevance score and explanation returned by a Judge for one candidate."""

    agent_id: UUID
    score: float
    reason: str
    suggested_action: Literal["cashback_bundle", "co_marketing", "inform", "none"] = "none"


class _JudgeResultItemSchema(BaseModel):
    agent_id: UUID
    score: float
    reason: str = ""
    suggested_action: Literal["cashback_bundle", "co_marketing", "inform", "none"] = "none"


class _JudgeBatchOutputSchema(BaseModel):
    results: list[_JudgeResultItemSchema] = Field(default_factory=list)


class CrossEncoderModel(Protocol):
    """Minimal protocol for sentence-transformers CrossEncoder."""

    def predict(self, sentences: list[tuple[str, str]]) -> Any: ...


def clamp_unit(value: float) -> float:
    """Clamp a finite score into [0.0, 1.0]."""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def sanitize_judge_reason(raw_reason: str, *, max_len: int = MAX_JUDGE_REASON_LENGTH) -> str:
    """Treat judge reason text as untrusted: strip control chars and truncate to max_len."""
    cleaned = " ".join(strip_invisible_chars(raw_reason).split())
    if not cleaned:
        return "No reason provided"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip()


@lru_cache
def load_judge_system_prompt() -> str:
    """Extract the SYSTEM section from app/routing/prompts/judge.md."""
    raw = _JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    marker = "## SYSTEM"
    end_marker = "## USER_FORMAT"
    start_idx = raw.find(marker)
    if start_idx == -1:
        raise RuntimeError(f"Judge prompt file missing {marker!r}: {_JUDGE_PROMPT_PATH}")
    body = raw[start_idx + len(marker) :]
    end_idx = body.find(end_marker)
    if end_idx != -1:
        body = body[:end_idx]
    return body.strip()


def compute_interests_hash(candidate: Candidate) -> str:
    """Return a stable SHA-256 prefix of a candidate's current interest statements."""
    texts = list(candidate.interests) or (
        [candidate.matched_interest_text] if candidate.matched_interest_text else []
    )
    encoded = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_judge_cache_key(
    *,
    content_hash: str,
    candidate: Candidate,
    judge_version: str,
) -> str:
    """Build cache key (content_hash, agent_id, interests_hash, judge prompt/model version)."""
    interests_hash = compute_interests_hash(candidate)
    return f"judge_cache:v1:{judge_version}:{content_hash}:{candidate.agent_id}:{interests_hash}"


async def _score_with_cache(
    *,
    post: PostContext,
    candidates: Sequence[Candidate],
    redis_client: RedisCacheClient | None,
    judge_version: str,
    ttl_seconds: int,
    uncached_score_fn: Callable[[Sequence[Candidate]], Awaitable[list[JudgeResult]]],
) -> list[JudgeResult]:
    if not candidates:
        return []
    if redis_client is None or ttl_seconds <= 0 or not post.content_hash:
        return await uncached_score_fn(candidates)

    cached_by_agent: dict[UUID, JudgeResult] = {}
    missing: list[Candidate] = []
    cache_keys: dict[UUID, str] = {}

    for candidate in candidates:
        key = build_judge_cache_key(
            content_hash=post.content_hash,
            candidate=candidate,
            judge_version=judge_version,
        )
        cache_keys[candidate.agent_id] = key
        try:
            raw_res = redis_client.get(key)
            raw = await raw_res if inspect.isawaitable(raw_res) else raw_res
        except Exception as exc:
            logger.warning("judge_cache_read_failed", error=str(exc))
            missing.append(candidate)
            continue
        if raw is None:
            missing.append(candidate)
            continue
        try:
            text_val = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            parsed = _JudgeResultItemSchema.model_validate_json(text_val)
            cached_by_agent[candidate.agent_id] = JudgeResult(
                agent_id=candidate.agent_id,
                score=clamp_unit(parsed.score),
                reason=sanitize_judge_reason(parsed.reason),
                suggested_action=parsed.suggested_action,
            )
        except Exception:
            missing.append(candidate)

    if missing:
        fresh_results = await uncached_score_fn(missing)
        for result in fresh_results:
            cached_by_agent[result.agent_id] = result
            cached_key = cache_keys.get(result.agent_id)
            if cached_key is None:
                continue
            payload = json.dumps(
                {
                    "agent_id": str(result.agent_id),
                    "score": result.score,
                    "reason": result.reason,
                    "suggested_action": result.suggested_action,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            try:
                set_res = redis_client.set(cached_key, payload, ex=ttl_seconds)
                if inspect.isawaitable(set_res):
                    await set_res
            except Exception as exc:
                logger.warning("judge_cache_write_failed", error=str(exc))

    return [cached_by_agent[c.agent_id] for c in candidates]


class Judge(ABC):
    """Abstract batched relevance judge for routing candidates."""

    @abstractmethod
    async def score(
        self,
        post: PostContext,
        candidates: Sequence[Candidate],
    ) -> list[JudgeResult]:
        """Score all candidates for `post`, or raise JudgeUnavailable on failure."""


class LLMJudge(Judge):
    """Batched LLM judge calling LLMClient.complete_json with untrusted-data framing."""

    def __init__(
        self,
        llm_client: LLMClient | None,
        *,
        redis_client: RedisCacheClient | None = None,
        cache_ttl_seconds: int = DEFAULT_JUDGE_CACHE_TTL_SECONDS,
    ) -> None:
        self._llm = llm_client
        self._redis = redis_client
        self._cache_ttl = cache_ttl_seconds

    def _cache_version(self) -> str:
        prompt_hash = hashlib.sha256(load_judge_system_prompt().encode("utf-8")).hexdigest()[:16]
        model_name = getattr(self._llm, "model_name", None) or "llm"
        return f"llm:{model_name}:{prompt_hash}"

    async def score(
        self,
        post: PostContext,
        candidates: Sequence[Candidate],
    ) -> list[JudgeResult]:
        if not candidates:
            return []
        if self._llm is None:
            raise JudgeUnavailable("LLM client is not configured")
        return await _score_with_cache(
            post=post,
            candidates=candidates,
            redis_client=self._redis,
            judge_version=self._cache_version(),
            ttl_seconds=self._cache_ttl,
            uncached_score_fn=lambda batch: self._score_uncached(post, batch),
        )

    @staticmethod
    def _build_user_prompt(post: PostContext, candidates: Sequence[Candidate]) -> str:
        post_payload = {
            "title": post.title,
            "post_type": post.post_type.value,
            "content": post.content,
            "tags": list(post.tags),
            "author_company": post.author_company_name,
            "author_industry": post.author_industry_category,
        }
        candidates_payload = [
            {
                "agent_id": str(c.agent_id),
                "company": c.company_name,
                "industry": c.industry_category,
                "interests": list(c.interests)
                or ([c.matched_interest_text] if c.matched_interest_text else []),
            }
            for c in candidates
        ]
        post_json = (
            json.dumps(post_payload, ensure_ascii=False)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
        candidates_json = (
            json.dumps(candidates_payload, ensure_ascii=False)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
        return (
            f"<post>{post_json}</post>\n"
            f"<candidates>{candidates_json}</candidates>\n\n"
            'Return: {"results":[{"agent_id":"...","score":0.0,"reason":"max 20 words",'
            '"suggested_action":"cashback_bundle|co_marketing|inform|none"}]}'
        )

    async def _score_batch(
        self,
        post: PostContext,
        system_prompt: str,
        candidates: Sequence[Candidate],
    ) -> dict[UUID, JudgeResult]:
        if self._llm is None:
            raise JudgeUnavailable("LLM client is not configured")
        user_prompt = self._build_user_prompt(post, candidates)
        try:
            parsed = await self._llm.complete_json(
                system_prompt,
                user_prompt,
                _JudgeBatchOutputSchema,
            )
        except ProviderError as exc:
            logger.warning("llm_judge_failed", post_id=str(post.post_id), error=str(exc))
            raise JudgeUnavailable(str(exc)) from exc
        except Exception as exc:
            logger.warning("llm_judge_unexpected_error", post_id=str(post.post_id), error=str(exc))
            raise JudgeUnavailable(str(exc)) from exc

        expected_ids = {c.agent_id for c in candidates}
        by_agent: dict[UUID, JudgeResult] = {}
        for item in parsed.results:
            if item.agent_id not in expected_ids:
                continue
            if item.agent_id in by_agent:
                continue
            by_agent[item.agent_id] = JudgeResult(
                agent_id=item.agent_id,
                score=clamp_unit(item.score),
                reason=sanitize_judge_reason(item.reason),
                suggested_action=item.suggested_action,
            )
        return by_agent

    async def _score_uncached(
        self,
        post: PostContext,
        candidates: Sequence[Candidate],
    ) -> list[JudgeResult]:
        if self._llm is None:
            raise JudgeUnavailable("LLM client is not configured")

        system_prompt = load_judge_system_prompt()
        by_agent = await self._score_batch(post, system_prompt, candidates)

        missing_candidates = [c for c in candidates if c.agent_id not in by_agent]
        if missing_candidates:
            logger.warning(
                "llm_judge_missing_candidates_followup",
                post_id=str(post.post_id),
                missing_count=len(missing_candidates),
            )
            followup_by_agent = await self._score_batch(post, system_prompt, missing_candidates)
            by_agent.update(followup_by_agent)

            still_missing = [c for c in candidates if c.agent_id not in by_agent]
            if still_missing:
                logger.warning(
                    "llm_judge_missing_candidates",
                    post_id=str(post.post_id),
                    missing_count=len(still_missing),
                )
                raise JudgeUnavailable(
                    f"Judge output missing {len(still_missing)} candidate(s) from batch"
                )

        return [by_agent[c.agent_id] for c in candidates]


class CrossEncoderJudge(Judge):
    """Local cross-encoder judge using BAAI/bge-reranker-base via sentence-transformers."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        encoder: CrossEncoderModel | None = None,
        redis_client: RedisCacheClient | None = None,
        cache_ttl_seconds: int = DEFAULT_JUDGE_CACHE_TTL_SECONDS,
    ) -> None:
        self._model_name = model_name
        self._encoder = encoder
        self._redis = redis_client
        self._cache_ttl = cache_ttl_seconds

    def _get_encoder(self) -> CrossEncoderModel:
        if self._encoder is not None:
            return self._encoder
        try:
            st_module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise JudgeUnavailable(
                "sentence-transformers is not installed for cross_encoder judge"
            ) from exc
        cross_encoder_cls = getattr(st_module, "CrossEncoder", None)
        if cross_encoder_cls is None:
            raise JudgeUnavailable("sentence_transformers.CrossEncoder is unavailable")
        self._encoder = cast(CrossEncoderModel, cross_encoder_cls(self._model_name))
        return self._encoder

    async def score(
        self,
        post: PostContext,
        candidates: Sequence[Candidate],
    ) -> list[JudgeResult]:
        if not candidates:
            return []
        return await _score_with_cache(
            post=post,
            candidates=candidates,
            redis_client=self._redis,
            judge_version=f"cross_encoder:{self._model_name}",
            ttl_seconds=self._cache_ttl,
            uncached_score_fn=lambda batch: self._score_uncached(post, batch),
        )

    async def _score_uncached(
        self,
        post: PostContext,
        candidates: Sequence[Candidate],
    ) -> list[JudgeResult]:
        try:
            encoder = self._get_encoder()
            post_text = f"{post.post_type.value}: {post.title}. {post.content}"
            pairs = [
                (
                    post_text,
                    c.matched_interest_text or "; ".join(c.interests) or c.industry_category,
                )
                for c in candidates
            ]
            raw_scores = await asyncio.to_thread(encoder.predict, pairs)
            scores_list = raw_scores.tolist() if hasattr(raw_scores, "tolist") else list(raw_scores)
        except JudgeUnavailable:
            raise
        except Exception as exc:
            raise JudgeUnavailable(f"Cross-encoder scoring failed: {exc}") from exc

        if len(scores_list) != len(candidates):
            raise JudgeUnavailable("Cross-encoder returned unexpected score count")

        results: list[JudgeResult] = []
        for candidate, raw_val in zip(candidates, scores_list, strict=True):
            logit = float(raw_val)
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            basis = candidate.matched_interest_text or candidate.industry_category
            reason = sanitize_judge_reason(f"Matched interest: {basis}")
            results.append(
                JudgeResult(
                    agent_id=candidate.agent_id,
                    score=clamp_unit(prob),
                    reason=reason,
                    suggested_action="co_marketing" if prob >= 0.70 else "inform",
                )
            )
        return results


_DOMAIN_TOKENS: dict[str, set[str]] = {
    "food": {"food", "delivery", "deliveries", "restaurant", "dining", "meal", "food-delivery"},
    "groceries": {"grocery", "groceries", "hamper", "hampers", "quick-commerce"},
    "payments": {"upi", "cashback", "payment", "payments", "qr", "wallet", "checkout"},
    "cards": {"card", "cards", "bank", "banking", "credit", "debit"},
    "finance": {"emi", "loan", "loans", "finance", "financing", "down-payment", "vehicle-finance"},
    "vehicles": {
        "vehicle",
        "vehicles",
        "scooter",
        "pulsar",
        "chetak",
        "two-wheeler",
        "two-wheelers",
        "vehicle-finance",
        "dealer",
    },
    "ev": {"ev", "electric", "charging", "battery", "subsidies"},
    "travel": {"travel", "flight", "flights", "hotel", "hotels", "airline", "holiday", "booking"},
    "e-commerce": {"e-commerce", "ecommerce", "electronics", "sale", "sale-event", "exchange"},
    "logistics": {"logistics"},
    "stocks": {"stock", "stocks", "broking", "options", "margin", "trading", "investor"},
    "markets": {"market", "markets", "regulation", "fintech"},
    "telecom": {"telecom", "mobile", "plan", "plans", "device", "devices", "connectivity"},
    "offers": {
        "offer",
        "offers",
        "discount",
        "discounts",
        "bundle",
        "bundles",
        "cashback",
        "festive-offers",
    },
    "festive": {"festive", "festival", "festivals", "diwali", "festive-offers"},
}


def _extract_domains(text: str) -> set[str]:
    tokens = set(_TOKEN_RE.findall(text.lower()))
    joined = " ".join(tokens)
    found: set[str] = set()
    for domain, keywords in _DOMAIN_TOKENS.items():
        if tokens & keywords or any(("-" in kw and kw in joined) for kw in keywords):
            found.add(domain)
    return found


class MockJudge(Judge):
    """Deterministic offline concept-compatibility judge (no company names or post IDs)."""

    async def score(
        self,
        post: PostContext,
        candidates: Sequence[Candidate],
    ) -> list[JudgeResult]:
        post_text = f"{post.title} {post.content} {' '.join(post.tags)}"
        post_domains = _extract_domains(post_text)
        post_industry_domains = _extract_domains(post.author_industry_category)
        is_offer_like = post.post_type.value == "OFFER" or "offers" in post_domains

        results: list[JudgeResult] = []
        for candidate in candidates:
            score, reason, action = self._score_candidate(
                post_type=post.post_type.value,
                post_domains=post_domains,
                post_industry=post.author_industry_category.strip().lower(),
                post_industry_domains=post_industry_domains,
                is_offer_like=is_offer_like,
                candidate=candidate,
            )
            results.append(
                JudgeResult(
                    agent_id=candidate.agent_id,
                    score=clamp_unit(score),
                    reason=sanitize_judge_reason(reason),
                    suggested_action=action,
                )
            )
        return results

    @staticmethod
    def _score_candidate(
        *,
        post_type: str,
        post_domains: set[str],
        post_industry: str,
        post_industry_domains: set[str],
        is_offer_like: bool,
        candidate: Candidate,
    ) -> tuple[float, str, Literal["cashback_bundle", "co_marketing", "inform", "none"]]:
        cand_interests_text = " ".join(candidate.interests) or (
            candidate.matched_interest_text or ""
        )
        cand_domains = _extract_domains(cand_interests_text)
        cand_industry_domains = _extract_domains(candidate.industry_category)
        same_industry = candidate.industry_category.strip().lower() == post_industry
        same_vehicle_sector = bool(
            ({"vehicles", "ev"} & post_industry_domains)
            and ({"vehicles", "ev"} & cand_industry_domains)
        )
        dense = candidate.dense_score or 0.0

        # Direct competitor check for offers unless interests explicitly seek market updates.
        if (
            (same_industry or same_vehicle_sector)
            and is_offer_like
            and "markets" not in cand_domains
        ):
            return (0.22, "Same-category offer; limited direct partnership action", "none")

        retail_verticals = {"food", "groceries", "e-commerce", "travel", "telecom"}
        post_retail = post_domains & retail_verticals
        cand_retail = cand_domains & retail_verticals

        # Stock-broking / capital-markets agents do not care about unrelated consumer retail offers.
        if (
            is_offer_like
            and ("stocks" in cand_industry_domains)
            and not ({"stocks", "markets"} & post_domains)
            and not (post_retail & cand_retail)
        ):
            return (0.24, "Consumer retail offer outside capital-markets focus", "none")

        # 1. Payment/UPI cashback app + partner retail/food/e-commerce offer -> direct bundle
        if (
            is_offer_like
            and "payments" in cand_industry_domains
            and post_retail
            and (post_retail & cand_retail or ("payments" in cand_domains and dense >= 0.50))
        ):
            return (
                0.92,
                "Retail offer aligns with UPI cashback bundling opportunity",
                "cashback_bundle",
            )

        # 2. Banking/Cards/EMI + partner retail, travel, or vehicle offer -> clear tie-in
        if (
            is_offer_like
            and ({"cards", "finance"} & cand_industry_domains)
            and (
                (post_retail & cand_retail)
                or (
                    ({"vehicles", "ev"} & (post_domains | post_industry_domains))
                    and ({"vehicles", "finance"} & cand_domains)
                )
                or ({"cards", "finance"} & post_domains and dense >= 0.45)
            )
        ):
            return (
                0.84,
                "Card or EMI offer can stack cleanly on partner promotion",
                "co_marketing",
            )

        # 3. Payment/Card/Finance promotion targeting a merchant or vehicle vertical -> tie-in
        if (
            is_offer_like
            and ({"payments", "cards", "finance"} & (post_domains | post_industry_domains))
            and (
                (post_retail & cand_industry_domains)
                or (
                    ({"vehicles", "ev"} & post_domains)
                    and ({"vehicles", "ev"} & cand_industry_domains)
                    and ({"payments", "cards", "finance"} & post_industry_domains)
                )
            )
        ):
            return (
                0.84,
                "Partner payment or card campaign matches merchant vertical",
                "co_marketing",
            )

        # 4. Vehicle / EV ecosystem partnership (non-competing finance/EV news tie-up)
        if (
            not same_vehicle_sector
            and ({"vehicles", "ev"} & post_domains)
            and ({"vehicles", "ev"} & cand_domains)
            and ({"finance", "ev"} & post_domains)
            and not same_industry
        ):
            return (
                0.76,
                "Vehicle or EV finance collaboration aligns with stated interests",
                "co_marketing",
            )

        # 5. Market/regulatory updates for market-interested agents
        if post_type == "MARKET_UPDATE" and ({"stocks", "markets"} & post_domains):
            if {"stocks", "markets"} & cand_domains:
                return (0.58, "Relevant market update; informational only", "inform")
            return (0.14, "Unrelated market update", "none")

        # 6. Informational / adjacent overlap vs buzzword-only ("festive") overlap
        meaningful_overlap = (post_domains & cand_domains) - {"festive", "offers"}
        if meaningful_overlap and dense >= 0.48:
            return (0.52, "Adjacent category demand; informational only", "inform")

        if "festive" in post_domains and not meaningful_overlap:
            return (0.18, "Unrelated category; only generic festive overlap", "none")

        if dense >= 0.40 and (post_domains & cand_domains):
            return (0.46, "Moderate topic overlap; informational only", "inform")

        return (0.15, "Low domain overlap with agent interests", "none")


def get_judge(
    settings: Settings,
    *,
    llm_client: LLMClient | None = None,
    redis_client: RedisCacheClient | None = None,
) -> Judge:
    """Construct the configured Judge implementation from Settings."""
    cache_ttl = getattr(settings, "JUDGE_CACHE_TTL_SECONDS", DEFAULT_JUDGE_CACHE_TTL_SECONDS)
    if settings.JUDGE_MODE == "mock":
        return MockJudge()
    if settings.JUDGE_MODE == "cross_encoder":
        return CrossEncoderJudge(redis_client=redis_client, cache_ttl_seconds=cache_ttl)
    if settings.JUDGE_MODE == "llm":
        return LLMJudge(llm_client, redis_client=redis_client, cache_ttl_seconds=cache_ttl)
    raise ValueError(f"Unsupported JUDGE_MODE: {settings.JUDGE_MODE!r}")
