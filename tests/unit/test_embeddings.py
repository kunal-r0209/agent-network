"""Offline unit tests for embedding providers and Redis content_hash cache."""

from __future__ import annotations

import builtins
import math
from typing import Any

import httpx
import pytest
import respx
from pydantic_settings import SettingsConfigDict

from app.config import Settings
from app.providers import (
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    EmbeddingCache,
    GeminiEmbeddingProvider,
    LocalEmbeddingProvider,
    MockEmbeddingProvider,
    OpenAIEmbeddingProvider,
    ProviderConfigError,
    ProviderResponseError,
    ProviderTimeoutError,
    compute_content_hash,
    cosine_similarity,
    get_embedding_provider,
)


class _IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


class _FakeRedis:
    def __init__(self, *, fail_get: bool = False, fail_set: bool = False) -> None:
        self.store: dict[str, str] = {}
        self.ttl_by_key: dict[str, int | None] = {}
        self.fail_get = fail_get
        self.fail_set = fail_set

    async def get(self, key: str) -> str | None:
        if self.fail_get:
            raise ConnectionError("redis get failed")
        return self.store.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        if self.fail_set:
            raise ConnectionError("redis set failed")
        self.store[key] = value
        self.ttl_by_key[key] = ex
        return True


async def test_mock_embeddings_are_deterministic_normalized_and_sized() -> None:
    provider = MockEmbeddingProvider(dim=384)
    vec1 = await provider.embed("UPI cashback")
    vec2 = await provider.embed("UPI cashback")
    batch = await provider.embed_batch(["UPI cashback", "two-wheeler EMI"])

    assert len(vec1) == 384
    assert vec1 == vec2
    assert batch[0] == vec1
    assert math.isclose(math.sqrt(sum(v * v for v in vec1)), 1.0, rel_tol=1e-6, abs_tol=1e-6)

    small_provider = MockEmbeddingProvider(dim=16)
    small_vec = await small_provider.embed("unknown xylophone nebula")
    assert len(small_vec) == 16
    assert math.isclose(math.sqrt(sum(v * v for v in small_vec)), 1.0, rel_tol=1e-6, abs_tol=1e-6)


async def test_mock_embeddings_acceptance_and_seed_similarity() -> None:
    provider = MockEmbeddingProvider(dim=384)

    upi, food_offer, two_wheeler = await provider.embed_batch(
        ["UPI cashback", "food delivery festive offer", "two-wheeler EMI"]
    )
    assert cosine_similarity(upi, food_offer) > cosine_similarity(upi, two_wheeler)

    swiggy_post = await provider.embed(
        "OFFER: Diwali food delivery discount. Flat 5% off on all delivery orders "
        "above Rs 300 during Diwali week. Tags: festive-offers, food-delivery"
    )
    phonepe_interest = await provider.embed(
        "Festive discounts from food delivery and e-commerce where UPI cashback can be added"
    )
    hdfc_card_interest = await provider.embed("Card offers with e-commerce, travel and food brands")
    bajaj_interest = await provider.embed("Vehicle finance and EMI partners")
    zerodha_interest = await provider.embed("Market data and regulation updates")

    assert cosine_similarity(swiggy_post, phonepe_interest) > cosine_similarity(
        swiggy_post, bajaj_interest
    )
    assert cosine_similarity(swiggy_post, hdfc_card_interest) > cosine_similarity(
        swiggy_post, zerodha_interest
    )

    bajaj_post = await provider.embed(
        "OFFER: Festive finance on Pulsar and Chetak. Zero down payment and 5.99% EMI "
        "on Pulsar and Chetak this festive season. Tags: festive-offers, vehicle-finance"
    )
    hdfc_vehicle_interest = await provider.embed("Vehicle finance partnerships")
    swiggy_interest = await provider.embed(
        "Festive food-delivery campaigns with payment or card partners"
    )
    assert cosine_similarity(bajaj_post, hdfc_vehicle_interest) > cosine_similarity(
        bajaj_post, swiggy_interest
    )


async def test_local_embedding_provider_lazy_import_and_stub_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sentence_transformers":
            raise ImportError("No module named 'sentence_transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    local_missing = LocalEmbeddingProvider(model="BAAI/bge-small-en-v1.5", dim=384)
    with pytest.raises(ProviderConfigError, match=r"\.\[ml\]"):
        await local_missing.embed("hello")

    class _StubEncoder:
        def __init__(self) -> None:
            self.seen_texts: list[str] = []

        def encode(
            self,
            sentences: list[str],
            *,
            normalize_embeddings: bool = True,
        ) -> list[list[float]]:
            assert normalize_embeddings is True
            self.seen_texts = list(sentences)
            return [[3.0, 4.0, 0.0, 0.0] for _ in sentences]

    stub = _StubEncoder()
    local_stub = LocalEmbeddingProvider(model="BAAI/bge-small-en-v1.5", dim=4, encoder=stub)
    vec = await local_stub.embed("food delivery")
    assert stub.seen_texts == ["food delivery"]
    assert vec == pytest.approx([0.6, 0.8, 0.0, 0.0])


@respx.mock
async def test_openai_embedding_provider_success_and_errors() -> None:
    route = respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                    {"index": 0, "embedding": [3.0, 4.0, 0.0]},
                ]
            },
        )
    )

    provider = OpenAIEmbeddingProvider(
        api_key="sk-test",
        model=DEFAULT_OPENAI_EMBEDDING_MODEL,
        dim=3,
    )
    vectors = await provider.embed_batch(["first", "second"])
    assert route.called
    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer sk-test"
    assert b'"dimensions":3' in request.content
    assert vectors[0] == pytest.approx([0.6, 0.8, 0.0])
    assert vectors[1] == pytest.approx([0.0, 0.6, 0.8])

    respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(500, json={"error": "server error"})
    )
    with pytest.raises(ProviderResponseError, match="HTTP 500"):
        await provider.embed("boom")

    respx.post("https://api.openai.com/v1/embeddings").mock(
        side_effect=httpx.ReadTimeout("timed out")
    )
    with pytest.raises(ProviderTimeoutError, match="timed out"):
        await provider.embed("slow")

    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(api_key=None, dim=3)
    with pytest.raises(ProviderConfigError, match="EMBEDDING_MODEL"):
        OpenAIEmbeddingProvider(api_key="sk-test", model="BAAI/bge-small-en-v1.5", dim=3)


@respx.mock
async def test_gemini_embedding_provider_single_batch_and_errors() -> None:
    single_route = respx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_GEMINI_EMBEDDING_MODEL}:embedContent"
    ).mock(return_value=httpx.Response(200, json={"embedding": {"values": [3.0, 4.0, 0.0]}}))
    batch_route = respx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_GEMINI_EMBEDDING_MODEL}:batchEmbedContents"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"embeddings": [{"values": [1.0, 0.0, 0.0]}, {"values": [0.0, 1.0, 0.0]}]},
        )
    )

    provider = GeminiEmbeddingProvider(
        api_key="gem-test-key",
        model=DEFAULT_GEMINI_EMBEDDING_MODEL,
        dim=3,
    )
    single_vec = await provider.embed("hello")
    assert single_route.called
    assert single_route.calls.last.request.headers["x-goog-api-key"] == "gem-test-key"
    assert "gem-test-key" not in str(single_route.calls.last.request.url)
    assert single_vec == pytest.approx([0.6, 0.8, 0.0])

    batch_vecs = await provider.embed_batch(["a", "b"])
    assert batch_route.called
    assert batch_vecs[0] == pytest.approx([1.0, 0.0, 0.0])
    assert batch_vecs[1] == pytest.approx([0.0, 1.0, 0.0])

    respx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_GEMINI_EMBEDDING_MODEL}:embedContent"
    ).mock(return_value=httpx.Response(200, json={"embedding": {"values": [1.0, 2.0]}}))
    with pytest.raises(ProviderResponseError, match="dimension 3, got 2"):
        await provider.embed("bad dim")

    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
        GeminiEmbeddingProvider(api_key="", dim=3)
    with pytest.raises(ProviderConfigError, match="EMBEDDING_MODEL"):
        GeminiEmbeddingProvider(api_key="gem-key", model="BAAI/bge-small-en-v1.5", dim=3)


async def test_embedding_cache_hit_miss_isolation_and_fallback() -> None:
    class _CountingMockProvider(MockEmbeddingProvider):
        def __init__(self, *, model: str, dim: int, cache: EmbeddingCache) -> None:
            super().__init__(model=model, dim=dim, cache=cache)
            self.embed_calls = 0

        async def embed_batch(self, texts: Any) -> list[list[float]]:
            self.embed_calls += 1
            return await super().embed_batch(texts)

    redis = _FakeRedis()
    cache = EmbeddingCache(redis, ttl_seconds=300)
    provider_a = _CountingMockProvider(model="mock-concept-v1", dim=16, cache=cache)
    provider_b = _CountingMockProvider(model="mock-concept-v2", dim=16, cache=cache)

    content_hash = compute_content_hash("UPI cashback")
    first = await provider_a.embed_cached("UPI cashback", content_hash)
    second = await provider_a.embed_cached("UPI cashback", content_hash)
    assert first == second
    assert provider_a.embed_calls == 1
    key = cache.build_key("mock-concept-v1", 16, content_hash)
    assert key in redis.store
    assert redis.ttl_by_key[key] == 300

    # Different model_name does not collide on the same content_hash
    await provider_b.embed_cached("UPI cashback", content_hash)
    assert provider_b.embed_calls == 1

    broken_cache = EmbeddingCache(_FakeRedis(fail_get=True, fail_set=True))
    resilient = _CountingMockProvider(model="mock-concept-v1", dim=16, cache=broken_cache)
    fallback_vec = await resilient.embed_cached("UPI cashback", content_hash)
    assert len(fallback_vec) == 16
    assert resilient.embed_calls == 1


def test_get_embedding_provider_factory_and_model_validation() -> None:
    mock_settings = _IsolatedSettings(EMBEDDING_PROVIDER="mock")
    assert isinstance(get_embedding_provider(mock_settings), MockEmbeddingProvider)

    local_settings = _IsolatedSettings(EMBEDDING_PROVIDER="local")
    assert isinstance(get_embedding_provider(local_settings), LocalEmbeddingProvider)

    bad_openai = _IsolatedSettings(
        EMBEDDING_PROVIDER="openai",
        EMBEDDING_MODEL="BAAI/bge-small-en-v1.5",
        OPENAI_API_KEY="sk-test",
    )
    with pytest.raises(ProviderConfigError, match="does not match provider 'openai'"):
        get_embedding_provider(bad_openai)

    good_gemini = _IsolatedSettings(
        EMBEDDING_PROVIDER="gemini",
        EMBEDDING_MODEL=DEFAULT_GEMINI_EMBEDDING_MODEL,
        GEMINI_API_KEY="gem-key",
    )
    assert isinstance(get_embedding_provider(good_gemini), GeminiEmbeddingProvider)
