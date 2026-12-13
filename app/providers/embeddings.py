"""Embedding providers: local, openai, gemini, mock (+ Redis cache by content_hash).

Spec section 6.3 | Phase 2
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, cast

import httpx

from app.config import Settings, get_settings
from app.logging import get_logger

logger = get_logger(__name__)

DEFAULT_LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_MOCK_EMBEDDING_MODEL = "mock-concept-v1"
DEFAULT_EMBED_CACHE_TTL_SECONDS = 604_800  # 7 days
DEFAULT_EMBEDDING_TIMEOUT_SECONDS = 8.0

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class ProviderError(Exception):
    """Base error raised by embedding and LLM providers."""


class ProviderConfigError(ProviderError):
    """Raised when provider configuration, model selection, or API key is invalid."""


class ProviderTimeoutError(ProviderError):
    """Raised when a remote provider request exceeds its timeout."""


class ProviderResponseError(ProviderError):
    """Raised when a provider returns an HTTP error or malformed payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class RedisCacheClient(Protocol):
    """Minimal async Redis protocol needed by EmbeddingCache."""

    async def get(self, key: str) -> str | bytes | None: ...

    async def set(self, key: str, value: str, *, ex: int | None = None) -> object: ...


class SentenceEncoder(Protocol):
    """Minimal protocol for a sentence-transformers style encoder."""

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
    ) -> Any: ...


# Ordered concept axes used by MockEmbeddingProvider.
# Phase 6 eval tuning only needs to adjust this table and KEYWORD_CONCEPT_WEIGHTS.
CONCEPT_AXES: tuple[str, ...] = (
    "food",
    "payments",
    "cards",
    "vehicles",
    "travel",
    "e-commerce",
    "festive",
    "stocks",
    "telecom",
    "groceries",
    "finance",
    "ev",
    "markets",
    "retail_offers",
)

_CONCEPT_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CONCEPT_AXES)}

# Single keyword/phrase-to-concept table with synonyms. No company names or post IDs.
KEYWORD_CONCEPT_WEIGHTS: dict[str, dict[str, float]] = {
    # Multi-word / hyphenated phrases (matched longest-first)
    "food delivery": {"food": 1.6, "retail_offers": 0.9},
    "food-delivery": {"food": 1.6, "retail_offers": 0.9},
    "quick commerce": {"food": 1.0, "groceries": 1.0, "e-commerce": 0.7},
    "quick-commerce": {"food": 1.0, "groceries": 1.0, "e-commerce": 0.7},
    "upi cashback": {"payments": 1.8, "retail_offers": 1.1},
    "credit cards": {"cards": 1.5, "retail_offers": 0.6},
    "credit card": {"cards": 1.5, "retail_offers": 0.6},
    "debit card": {"cards": 1.4, "retail_offers": 0.5},
    "instant discount": {"retail_offers": 1.2, "payments": 0.7, "cards": 0.7},
    "no-cost emi": {"finance": 1.6, "cards": 1.0},
    "down payment": {"finance": 1.3, "vehicles": 0.5},
    "zero down": {"finance": 1.1, "vehicles": 0.5},
    "vehicle finance": {"vehicles": 1.4, "finance": 1.4},
    "vehicle-finance": {"vehicles": 1.4, "finance": 1.4},
    "electric scooter": {"ev": 1.6, "vehicles": 1.4},
    "electric vehicle": {"ev": 1.6, "vehicles": 1.4},
    "electric vehicles": {"ev": 1.6, "vehicles": 1.4},
    "service-network": {"vehicles": 1.0},
    "two wheelers": {"vehicles": 1.7},
    "two-wheelers": {"vehicles": 1.7},
    "two-wheeler": {"vehicles": 1.7},
    "mobile-plan": {"telecom": 1.6},
    "mobile plans": {"telecom": 1.6},
    "festive-offers": {"festive": 1.1, "retail_offers": 0.6},
    "sale-event": {"e-commerce": 1.1, "retail_offers": 0.9},
    "market update": {"markets": 1.4, "stocks": 0.9},
    "market_update": {"markets": 1.4, "stocks": 0.9},
    # Food & groceries
    "food": {"food": 1.3, "retail_offers": 0.7},
    "delivery": {"food": 0.9, "e-commerce": 0.5, "retail_offers": 0.5},
    "deliveries": {"food": 0.9, "e-commerce": 0.5, "retail_offers": 0.5},
    "restaurant": {"food": 1.3, "retail_offers": 0.5},
    "dining": {"food": 1.2, "retail_offers": 0.5},
    "meal": {"food": 1.1},
    "groceries": {"groceries": 1.5, "food": 0.9, "retail_offers": 0.7},
    "grocery": {"groceries": 1.5, "food": 0.9, "retail_offers": 0.7},
    "hamper": {"groceries": 1.0, "festive": 0.7},
    "hampers": {"groceries": 1.0, "festive": 0.7},
    "orders": {"food": 0.4, "e-commerce": 0.4, "retail_offers": 0.3},
    "order": {"food": 0.4, "e-commerce": 0.4, "retail_offers": 0.3},
    # Payments
    "upi": {"payments": 1.5, "retail_offers": 0.8},
    "cashback": {"payments": 1.4, "retail_offers": 1.1},
    "payment": {"payments": 1.2},
    "payments": {"payments": 1.2},
    "paying": {"payments": 0.7},
    "pay": {"payments": 0.7},
    "qr": {"payments": 1.2},
    "merchant": {"payments": 0.9},
    "merchants": {"payments": 0.9},
    "wallet": {"payments": 1.1},
    "checkout": {"payments": 0.9, "e-commerce": 0.6},
    "recharge": {"payments": 0.9, "telecom": 0.9},
    "fintech": {"markets": 0.9, "payments": 0.4},
    "integrations": {"markets": 0.7},
    # Cards & banking
    "card": {"cards": 1.4, "retail_offers": 0.5},
    "cards": {"cards": 1.4, "retail_offers": 0.5},
    "bank": {"cards": 1.1, "finance": 0.6},
    "banking": {"finance": 0.8, "cards": 0.7},
    # Finance / EMI
    "emi": {"finance": 1.5, "cards": 0.6},
    "loan": {"finance": 1.5},
    "loans": {"finance": 1.5},
    "finance": {"finance": 1.5},
    "financing": {"finance": 1.4},
    # Vehicles & EV
    "vehicle": {"vehicles": 1.5},
    "vehicles": {"vehicles": 1.5},
    "scooter": {"vehicles": 1.5, "ev": 0.6},
    "pulsar": {"vehicles": 1.5},
    "chetak": {"vehicles": 1.4, "ev": 0.8},
    "dealer": {"vehicles": 1.1},
    "bike": {"vehicles": 1.4},
    "ev": {"ev": 1.6, "vehicles": 0.7},
    "electric": {"ev": 1.2, "vehicles": 0.5},
    "subsidies": {"ev": 1.2},
    "charging": {"ev": 1.3},
    "battery": {"ev": 1.3},
    "recycling": {"ev": 1.0},
    # Travel
    "travel": {"travel": 1.6, "retail_offers": 0.5},
    "flight": {"travel": 1.5},
    "flights": {"travel": 1.5},
    "hotel": {"travel": 1.5},
    "hotels": {"travel": 1.5},
    "airline": {"travel": 1.4},
    "holiday": {"travel": 1.3, "festive": 0.6},
    "booking": {"travel": 1.3},
    "bookings": {"travel": 1.3},
    # E-commerce & offers
    "e-commerce": {"e-commerce": 1.6, "retail_offers": 0.7},
    "ecommerce": {"e-commerce": 1.6, "retail_offers": 0.7},
    "electronics": {"e-commerce": 1.4, "retail_offers": 0.5},
    "logistics": {"e-commerce": 0.7},
    "sale": {"e-commerce": 1.0, "retail_offers": 0.9},
    "exchange": {"e-commerce": 0.8},
    "discount": {"retail_offers": 1.0},
    "discounts": {"retail_offers": 1.0},
    "offer": {"retail_offers": 0.6},
    "offers": {"retail_offers": 0.6},
    "bundle": {"retail_offers": 0.7},
    "bundles": {"retail_offers": 0.7},
    # Festive
    "festive": {"festive": 1.1},
    "festival": {"festive": 1.1},
    "festivals": {"festive": 1.1},
    "diwali": {"festive": 1.2},
    # Stocks & markets
    "stock": {"stocks": 1.6, "markets": 1.0},
    "stocks": {"stocks": 1.6, "markets": 1.0},
    "broking": {"stocks": 1.6, "markets": 1.0},
    "index": {"stocks": 1.3, "markets": 1.0},
    "options": {"stocks": 1.4, "markets": 1.0},
    "margin": {"stocks": 1.4, "markets": 1.0},
    "trading": {"stocks": 1.5, "markets": 1.1},
    "investor": {"stocks": 1.4, "markets": 1.0},
    "market": {"markets": 1.4},
    "markets": {"markets": 1.4},
    "regulation": {"markets": 1.4},
    # Telecom
    "telecom": {"telecom": 1.7},
    "mobile": {"telecom": 1.4},
    "plan": {"telecom": 0.9},
    "plans": {"telecom": 0.9},
    "device": {"telecom": 1.2},
    "devices": {"telecom": 1.2},
    "connectivity": {"telecom": 1.5},
    "enterprise": {"telecom": 1.0},
}

_SORTED_PHRASE_KEYS: tuple[tuple[tuple[str, ...], dict[str, float]], ...] = tuple(
    sorted(
        ((tuple(key.split()), weights) for key, weights in KEYWORD_CONCEPT_WEIGHTS.items()),
        key=lambda item: (-len(item[0]), -len(" ".join(item[0]))),
    )
)


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of whitespace-normalized text."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalize a non-zero finite vector."""
    values = [float(v) for v in vector]
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0 or not math.isfinite(norm):
        raise ProviderResponseError("Embedding vector has zero or non-finite L2 norm")
    return [v / norm for v in values]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero vector")
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)


def _validate_non_empty_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Text to embed must not be empty")
    return cleaned


def _validate_vector(vector: Sequence[float], expected_dim: int) -> list[float]:
    if len(vector) != expected_dim:
        raise ProviderResponseError(
            f"Expected embedding dimension {expected_dim}, got {len(vector)}"
        )
    return l2_normalize(vector)


_EMBEDDING_DEFAULT_BY_PROVIDER: dict[str, str] = {
    "local": DEFAULT_LOCAL_EMBEDDING_MODEL,
    "openai": DEFAULT_OPENAI_EMBEDDING_MODEL,
    "gemini": DEFAULT_GEMINI_EMBEDDING_MODEL,
    "mock": DEFAULT_MOCK_EMBEDDING_MODEL,
}


def _is_mismatched_embedding_model(provider: str, cleaned: str, lower: str) -> bool:
    if provider == "local":
        return lower.startswith(("text-embedding-", "gemini-embedding-", "mock-"))
    if provider == "openai":
        return (
            "/" in cleaned
            or lower.startswith(("gemini-", "models/", "mock-"))
            or lower == "text-embedding-004"
        )
    if provider == "gemini":
        return ("/" in cleaned and not lower.startswith("models/")) or lower.startswith(
            ("text-embedding-3-", "text-embedding-ada-", "mock-")
        )
    return False


def _validate_model_for_provider(provider: str, model: str) -> str:
    cleaned = model.strip()
    if not cleaned:
        raise ProviderConfigError(f"Embedding model for {provider!r} provider must not be empty")
    if _is_mismatched_embedding_model(provider, cleaned, cleaned.lower()):
        example = _EMBEDDING_DEFAULT_BY_PROVIDER[provider]
        raise ProviderConfigError(
            f"Model {cleaned!r} does not match provider {provider!r}. "
            f"Set EMBEDDING_MODEL explicitly (for example {example!r})."
        )
    return cleaned


def _scrub_secrets(text: str, headers: dict[str, str]) -> str:
    cleaned = text
    for header_name, header_val in headers.items():
        if header_name.lower() in {"x-goog-api-key", "authorization", "x-api-key"}:
            secret = header_val.removeprefix("Bearer ").strip()
            if secret:
                cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(r"AIza[0-9A-Za-z_-]{10,}", "[REDACTED]", cleaned)
    cleaned = re.sub(r"sk-[0-9A-Za-z_-]{10,}", "[REDACTED]", cleaned)
    return cleaned


def _extract_error_detail(response: httpx.Response, headers: dict[str, str]) -> str:
    detail = ""
    try:
        parsed = response.json()
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str) and msg.strip():
                detail = msg.strip()
        elif isinstance(err, str) and err.strip():
            detail = err.strip()
        elif isinstance(parsed.get("message"), str) and parsed["message"].strip():
            detail = parsed["message"].strip()
    if not detail:
        raw_text = response.text.strip()
        if raw_text:
            detail = raw_text[:300]
    if not detail:
        return ""
    return _scrub_secrets(detail, headers)[:300]


def _parse_retry_after(raw_value: str | None) -> float | None:
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        seconds = float(cleaned)
        if math.isfinite(seconds):
            return max(0.0, seconds)
        return None
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError):
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=UTC)
    delay = (target - datetime.now(UTC)).total_seconds()
    return max(0.0, delay)


async def post_json_request(
    *,
    label: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Send an async JSON POST request with consistent timeout and error handling."""
    try:
        if http_client is not None:
            response = await http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout_seconds,
            )
        else:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        raise ProviderTimeoutError(f"{label} request timed out after {timeout_seconds}s") from exc
    except httpx.RequestError as exc:
        scrubbed = _scrub_secrets(str(exc), headers)
        raise ProviderResponseError(f"{label} request failed: {scrubbed}") from exc

    if response.status_code >= 400:
        detail = _extract_error_detail(response, headers)
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        if detail:
            raise ProviderResponseError(
                f"{label} returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                retry_after=retry_after,
            )
        raise ProviderResponseError(
            f"{label} returned HTTP {response.status_code}",
            status_code=response.status_code,
            retry_after=retry_after,
        )
    try:
        parsed = response.json()
    except ValueError as exc:
        raise ProviderResponseError(f"{label} returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ProviderResponseError(f"{label} response must be a JSON object")
    return parsed


class EmbeddingCache:
    """Async Redis cache for embedding vectors keyed by content_hash."""

    def __init__(
        self,
        redis_client: RedisCacheClient,
        *,
        ttl_seconds: int = DEFAULT_EMBED_CACHE_TTL_SECONDS,
        key_prefix: str = "embed",
    ) -> None:
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._key_prefix = key_prefix

    def build_key(self, model_name: str, dim: int, content_hash: str) -> str:
        """Return cache key scoped by model, dimension, and content_hash."""
        return f"{self._key_prefix}:{model_name}:{dim}:{content_hash}"

    async def get(self, model_name: str, dim: int, content_hash: str) -> list[float] | None:
        """Fetch a cached embedding vector if present and valid."""
        key = self.build_key(model_name, dim, content_hash)
        try:
            raw = await self._redis.get(key)
        except Exception as exc:
            logger.warning("embed_cache_get_failed", key=key, error=str(exc))
            return None
        if raw is None:
            return None
        try:
            text_val = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            parsed = json.loads(text_val)
            if not isinstance(parsed, list) or len(parsed) != dim:
                return None
            return [float(item) for item in parsed]
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            logger.warning("embed_cache_corrupt_entry", key=key)
            return None

    async def set(
        self,
        model_name: str,
        dim: int,
        content_hash: str,
        vector: Sequence[float],
    ) -> None:
        """Store an embedding vector in Redis with TTL."""
        key = self.build_key(model_name, dim, content_hash)
        try:
            await self._redis.set(key, json.dumps(list(vector)), ex=self._ttl_seconds)
        except Exception as exc:
            logger.warning("embed_cache_set_failed", key=key, error=str(exc))


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding providers."""

    provider_name: str

    def __init__(
        self,
        *,
        model_name: str,
        dim: int,
        cache: EmbeddingCache | None = None,
    ) -> None:
        if dim < 1:
            raise ProviderConfigError(f"EMBEDDING_DIM must be >= 1, got {dim}")
        self._model_name = model_name
        self._dim = dim
        self._cache = cache

    @property
    def model_name(self) -> str:
        """Model identifier persisted alongside stored embeddings."""
        return self._model_name

    @property
    def dim(self) -> int:
        """Target output embedding vector dimension."""
        return self._dim

    async def embed(self, text: str) -> list[float]:
        """Embed a single text string into an L2-normalized vector of length `dim`."""
        cleaned = _validate_non_empty_text(text)
        vectors = await self.embed_batch([cleaned])
        return vectors[0]

    @abstractmethod
    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts into L2-normalized vectors of length `dim`."""

    async def embed_cached(
        self,
        text: str,
        content_hash: str | None = None,
    ) -> list[float]:
        """Return a cached embedding by content_hash or compute and cache it."""
        cleaned = _validate_non_empty_text(text)
        resolved_hash = content_hash or compute_content_hash(cleaned)
        if self._cache is not None:
            cached = await self._cache.get(self.model_name, self.dim, resolved_hash)
            if cached is not None:
                return cached
        vector = await self.embed(cleaned)
        if self._cache is not None:
            await self._cache.set(self.model_name, self.dim, resolved_hash, vector)
        return vector

    async def aclose(self) -> None:
        """Release any optional provider resources."""
        return None


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic offline embedding provider mapped across domain concept axes."""

    provider_name = "mock"
    DEFAULT_MODEL = DEFAULT_MOCK_EMBEDDING_MODEL

    def __init__(
        self,
        *,
        model: str = DEFAULT_MOCK_EMBEDDING_MODEL,
        dim: int = 384,
        cache: EmbeddingCache | None = None,
    ) -> None:
        cleaned_model = _validate_model_for_provider(self.provider_name, model)
        super().__init__(model_name=cleaned_model, dim=dim, cache=cache)

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_one(_validate_non_empty_text(text)) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = [text.lower()]

        vec = [0.0] * self.dim
        matched_indices: set[int] = set()
        has_concept_hit = False

        # 1. Greedy longest-phrase match from KEYWORD_CONCEPT_WEIGHTS
        for phrase_tokens, concept_weights in _SORTED_PHRASE_KEYS:
            span_len = len(phrase_tokens)
            for idx in range(len(tokens) - span_len + 1):
                if any(pos in matched_indices for pos in range(idx, idx + span_len)):
                    continue
                if tuple(tokens[idx : idx + span_len]) == phrase_tokens:
                    has_concept_hit = True
                    for pos in range(idx, idx + span_len):
                        matched_indices.add(pos)
                    for concept, weight in concept_weights.items():
                        axis = _CONCEPT_INDEX[concept]
                        vec[axis % self.dim] += weight

        # 2. Small deterministic token-hash residual in non-concept dimensions
        num_concepts = len(CONCEPT_AXES)
        if self.dim > num_concepts:
            residual_span = self.dim - num_concepts
            residual_weight = 0.08 if has_concept_hit else 1.0
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = num_concepts + (int.from_bytes(digest[:4], "big") % residual_span)
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign * residual_weight
        elif not has_concept_hit:
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign

        if all(val == 0.0 for val in vec):
            vec[0] = 1.0
        return l2_normalize(vec)


class LocalEmbeddingProvider(EmbeddingProvider):
    """Local sentence-transformers embedding provider (lazy-imports optional `ml` extra)."""

    provider_name = "local"
    DEFAULT_MODEL = DEFAULT_LOCAL_EMBEDDING_MODEL

    def __init__(
        self,
        *,
        model: str = DEFAULT_LOCAL_EMBEDDING_MODEL,
        dim: int = 384,
        cache: EmbeddingCache | None = None,
        encoder: SentenceEncoder | None = None,
    ) -> None:
        cleaned_model = _validate_model_for_provider(self.provider_name, model)
        super().__init__(model_name=cleaned_model, dim=dim, cache=cache)
        self._encoder = encoder

    def _get_encoder(self) -> SentenceEncoder:
        if self._encoder is not None:
            return self._encoder
        try:
            st_module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise ProviderConfigError(
                "sentence-transformers is not installed. "
                'Install the optional ml extra with: uv pip install -e ".[ml]"'
            ) from exc
        sentence_transformer_cls = st_module.SentenceTransformer
        self._encoder = cast(SentenceEncoder, sentence_transformer_cls(self.model_name))
        return self._encoder

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [_validate_non_empty_text(text) for text in texts]
        encoder = self._get_encoder()
        raw_vectors = await asyncio.to_thread(
            encoder.encode,
            cleaned,
            normalize_embeddings=True,
        )
        rows = raw_vectors.tolist() if hasattr(raw_vectors, "tolist") else list(raw_vectors)
        if len(rows) != len(cleaned):
            raise ProviderResponseError(
                f"Local encoder returned {len(rows)} vectors for {len(cleaned)} texts"
            )
        return [_validate_vector([float(x) for x in row], self.dim) for row in rows]


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI REST API embedding provider via httpx."""

    provider_name = "openai"
    DEFAULT_MODEL = DEFAULT_OPENAI_EMBEDDING_MODEL
    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_OPENAI_EMBEDDING_MODEL,
        dim: int = 384,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_EMBEDDING_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER='openai'")
        cleaned_model = _validate_model_for_provider(self.provider_name, model)
        super().__init__(model_name=cleaned_model, dim=dim, cache=cache)
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [_validate_non_empty_text(text) for text in texts]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": cleaned,
        }
        if self.model_name.startswith("text-embedding-3"):
            payload["dimensions"] = self.dim

        data = await post_json_request(
            label="OpenAI embeddings",
            url=f"{self._base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
            timeout_seconds=self._timeout_seconds,
            http_client=self._http_client,
        )
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(cleaned):
            raise ProviderResponseError("OpenAI embeddings response missing expected data items")

        try:
            ordered = sorted(items, key=lambda item: int(item["index"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                "OpenAI embeddings response has invalid item index"
            ) from exc

        vectors: list[list[float]] = []
        for item in ordered:
            raw_vec = item.get("embedding")
            if not isinstance(raw_vec, list):
                raise ProviderResponseError("OpenAI embeddings item missing vector list")
            vectors.append(_validate_vector([float(x) for x in raw_vec], self.dim))
        return vectors


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini REST API embedding provider via httpx."""

    provider_name = "gemini"
    DEFAULT_MODEL = DEFAULT_GEMINI_EMBEDDING_MODEL
    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_GEMINI_EMBEDDING_MODEL,
        dim: int = 384,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_EMBEDDING_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER='gemini'")
        cleaned_model = _validate_model_for_provider(self.provider_name, model)
        normalized_model = cleaned_model.removeprefix("models/")
        super().__init__(model_name=normalized_model, dim=dim, cache=cache)
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [_validate_non_empty_text(text) for text in texts]
        model_resource = f"models/{self.model_name}"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        if len(cleaned) == 1:
            payload: dict[str, Any] = {
                "model": model_resource,
                "content": {"parts": [{"text": cleaned[0]}]},
                "outputDimensionality": self.dim,
            }
            data = await post_json_request(
                label="Gemini embeddings",
                url=f"{self._base_url}/{model_resource}:embedContent",
                headers=headers,
                payload=payload,
                timeout_seconds=self._timeout_seconds,
                http_client=self._http_client,
            )
            emb = data.get("embedding")
            values = emb.get("values") if isinstance(emb, dict) else None
            if not isinstance(values, list):
                raise ProviderResponseError("Gemini embedContent response missing embedding.values")
            return [_validate_vector([float(x) for x in values], self.dim)]

        batch_payload: dict[str, Any] = {
            "requests": [
                {
                    "model": model_resource,
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": self.dim,
                }
                for text in cleaned
            ]
        }
        data = await post_json_request(
            label="Gemini embeddings",
            url=f"{self._base_url}/{model_resource}:batchEmbedContents",
            headers=headers,
            payload=batch_payload,
            timeout_seconds=self._timeout_seconds,
            http_client=self._http_client,
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(cleaned):
            raise ProviderResponseError(
                "Gemini batchEmbedContents response missing expected embeddings list"
            )
        vectors: list[list[float]] = []
        for item in embeddings:
            values = item.get("values") if isinstance(item, dict) else None
            if not isinstance(values, list):
                raise ProviderResponseError("Gemini batch embedding item missing values")
            vectors.append(_validate_vector([float(x) for x in values], self.dim))
        return vectors


def get_embedding_provider(
    settings: Settings | None = None,
    *,
    redis_client: RedisCacheClient | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> EmbeddingProvider:
    """Construct the configured EmbeddingProvider without implicit cross-provider fallbacks."""
    resolved = settings or get_settings()
    cache = EmbeddingCache(redis_client) if redis_client is not None else None
    provider = resolved.EMBEDDING_PROVIDER
    dim = resolved.EMBEDDING_DIM

    if provider == "mock":
        model = (
            resolved.EMBEDDING_MODEL
            if resolved.EMBEDDING_MODEL.startswith("mock-")
            else DEFAULT_MOCK_EMBEDDING_MODEL
        )
        return MockEmbeddingProvider(model=model, dim=dim, cache=cache)
    if provider == "local":
        return LocalEmbeddingProvider(
            model=resolved.EMBEDDING_MODEL,
            dim=dim,
            cache=cache,
        )
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=resolved.OPENAI_API_KEY,
            model=resolved.EMBEDDING_MODEL,
            dim=dim,
            http_client=http_client,
            cache=cache,
        )
    if provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=resolved.GEMINI_API_KEY,
            model=resolved.EMBEDDING_MODEL,
            dim=dim,
            http_client=http_client,
            cache=cache,
        )
    raise ProviderConfigError(f"Unsupported EMBEDDING_PROVIDER: {provider!r}")
