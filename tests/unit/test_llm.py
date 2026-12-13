"""Offline unit tests for LLMClient implementations, retry logic, and validation."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

import httpx
import pytest
import respx
from pydantic import BaseModel, Field
from pydantic_settings import SettingsConfigDict

from app.config import Settings
from app.providers import (
    DEFAULT_GEMINI_LLM_MODEL,
    DEFAULT_OPENAI_LLM_MODEL,
    GeminiLLMClient,
    LLMValidationError,
    MockLLMClient,
    OpenAILLMClient,
    ProviderConfigError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
    get_llm_client,
)


class _IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


class _Verdict(StrEnum):
    SAFE = "SAFE"
    BLOCK = "BLOCK"


class _FlatJudgeResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    verdict: _Verdict
    action: Literal["bundle", "ignore"]
    tags: list[str]
    note: str | None = None
    accepted: bool


class _NestedItem(BaseModel):
    name: str


class _NestedSchema(BaseModel):
    items: list[_NestedItem]


async def test_mock_llm_flat_synthesizer_call_history_and_nested_rejection() -> None:
    client = MockLLMClient()
    result = await client.complete_json("sys", "usr", _FlatJudgeResult)

    assert isinstance(result, _FlatJudgeResult)
    assert result.verdict == _Verdict.SAFE
    assert result.action == "bundle"
    assert result.tags == ["mock_tags_item"]
    assert len(client.calls) == 1
    assert client.calls[0].schema_name == "_FlatJudgeResult"
    assert client.calls[0].attempt == 1

    with pytest.raises(ProviderConfigError, match="scripted response"):
        await client.complete_json("sys", "usr", _NestedSchema)


async def test_mock_llm_single_retry_on_invalid_json_and_schema() -> None:
    client = MockLLMClient(
        responses=[
            "not valid json",
            {
                "score": 0.9,
                "verdict": "SAFE",
                "action": "bundle",
                "tags": ["upi"],
                "accepted": True,
            },
        ]
    )
    recovered = await client.complete_json("sys", "untrusted post", _FlatJudgeResult)
    assert recovered.score == 0.9
    assert len(client.calls) == 2
    assert client.calls[0].repair_instruction is None
    assert client.calls[1].attempt == 2
    assert client.calls[1].repair_instruction is not None

    # Schema mismatch on attempt 1, valid on attempt 2
    schema_retry_client = MockLLMClient(
        responses=[
            {"score": 5.0, "verdict": "SAFE", "action": "bundle", "tags": [], "accepted": True},
            {"score": 0.7, "verdict": "SAFE", "action": "ignore", "tags": [], "accepted": False},
        ]
    )
    recovered_schema = await schema_retry_client.complete_json("sys", "usr", _FlatJudgeResult)
    assert recovered_schema.score == 0.7
    assert len(schema_retry_client.calls) == 2

    failing_client = MockLLMClient(responses=["{bad1", "{bad2"])
    with pytest.raises(LLMValidationError, match="after 1 retry"):
        await failing_client.complete_json("sys", "usr", _FlatJudgeResult)
    assert len(failing_client.calls) == 2


@respx.mock
async def test_gemini_llm_client_json_retry_timeout_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.providers.llm.asyncio.sleep", _no_sleep)
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{DEFAULT_GEMINI_LLM_MODEL}:generateContent"
    )
    route = respx.post(url).mock(
        side_effect=[
            httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "{broken json"}]}}]},
            ),
            httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            '```json\n{"score": 0.85, "verdict": "SAFE", '
                                            '"action": "bundle", "tags": ["festive"], '
                                            '"accepted": true}\n```'
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            ),
        ]
    )

    client = GeminiLLMClient(api_key="gem-key", model=DEFAULT_GEMINI_LLM_MODEL)
    result = await client.complete_json("system rules", "untrusted post", _FlatJudgeResult)

    assert result.score == 0.85
    assert route.call_count == 2

    first_req = route.calls[0].request
    second_req = route.calls[1].request
    assert first_req.headers["x-goog-api-key"] == "gem-key"
    assert b'"temperature":0.0' in first_req.content
    assert b'"responseMimeType":"application/json"' in first_req.content
    # Untrusted user content or repair hint must never alter systemInstruction
    assert b'"systemInstruction":{"parts":[{"text":"system rules"}]}' in second_req.content
    assert b"FORMAT REPAIR INSTRUCTION" in second_req.content

    respx.post(url).mock(side_effect=httpx.ReadTimeout("timeout"))
    with pytest.raises(ProviderTimeoutError, match="8.0s"):
        await client.complete_json("sys", "usr", _FlatJudgeResult)

    respx.post(url).mock(return_value=httpx.Response(429, json={"error": "rate limit"}))
    with pytest.raises(ProviderResponseError, match="HTTP 429"):
        await client.complete_json("sys", "usr", _FlatJudgeResult)

    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
        GeminiLLMClient(api_key=None)
    with pytest.raises(ProviderConfigError, match="LLM_MODEL"):
        GeminiLLMClient(api_key="gem-key", model="gpt-4o-mini")


@respx.mock
async def test_openai_llm_client_json_retry_and_errors() -> None:
    url = "https://api.openai.com/v1/chat/completions"
    route = respx.post(url).mock(
        side_effect=[
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": "not json"}}]},
            ),
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"score": 0.4, "verdict": "BLOCK", '
                                    '"action": "ignore", "tags": [], "accepted": false}'
                                )
                            }
                        }
                    ]
                },
            ),
        ]
    )

    client = OpenAILLMClient(api_key="sk-test", model=DEFAULT_OPENAI_LLM_MODEL)
    result = await client.complete_json("system rules", "usr", _FlatJudgeResult)
    assert result.verdict == _Verdict.BLOCK
    assert route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-test"
    assert b'"temperature":0.0' in route.calls[0].request.content

    respx.post(url).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "bad"}}]})
    )
    with pytest.raises(LLMValidationError, match="after 1 retry"):
        await client.complete_json("sys", "usr", _FlatJudgeResult)

    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        OpenAILLMClient(api_key="")
    with pytest.raises(ProviderConfigError, match="LLM_MODEL"):
        OpenAILLMClient(api_key="sk-test", model="gemini-3.8-flash")


def test_get_llm_client_factory_and_model_validation() -> None:
    mock_settings = _IsolatedSettings(LLM_PROVIDER="mock")
    assert isinstance(get_llm_client(mock_settings), MockLLMClient)

    gemini_settings = _IsolatedSettings(LLM_PROVIDER="gemini", GEMINI_API_KEY="gem-key")
    gemini_client = get_llm_client(gemini_settings)
    assert isinstance(gemini_client, GeminiLLMClient)
    assert gemini_client.model_name == "gemini-3.8-flash"

    mismatched_openai = _IsolatedSettings(
        LLM_PROVIDER="openai",
        LLM_MODEL="gemini-3.8-flash",
        OPENAI_API_KEY="sk-test",
    )
    with pytest.raises(ProviderConfigError, match="does not match provider 'openai'"):
        get_llm_client(mismatched_openai)


@respx.mock
async def test_gemini_thinking_budget_timeout_config_and_error_detail_scrubbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.providers.llm.asyncio.sleep", _no_sleep)
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{DEFAULT_GEMINI_LLM_MODEL}:generateContent"
    )
    route = respx.post(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"score": 0.9, "verdict": "SAFE", '
                                        '"action": "bundle", "tags": [], "accepted": true}'
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )
    )

    configured = _IsolatedSettings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="AIzaFakeKey1234567890",
        LLM_TIMEOUT_SECONDS=25,
        GEMINI_THINKING_BUDGET=0,
    )
    client = get_llm_client(configured)
    assert isinstance(client, GeminiLLMClient)
    assert client.timeout_seconds == 25.0
    assert client.thinking_budget == 0

    await client.complete_json("sys", "usr", _FlatJudgeResult)
    assert b'"thinkingConfig":{"thinkingBudget":0}' in route.calls[0].request.content

    # Omitting thinkingBudget when GEMINI_THINKING_BUDGET is None / empty string
    no_budget_settings = _IsolatedSettings.model_validate(
        {
            "LLM_PROVIDER": "gemini",
            "GEMINI_API_KEY": "AIzaFakeKey1234567890",
            "GEMINI_THINKING_BUDGET": "",
        }
    )
    no_budget_client = get_llm_client(no_budget_settings)
    assert isinstance(no_budget_client, GeminiLLMClient)
    assert no_budget_client.thinking_budget is None
    await no_budget_client.complete_json("sys", "usr", _FlatJudgeResult)
    assert b"thinkingConfig" not in route.calls[1].request.content

    # Configurable timeout error reports the configured timeout
    respx.post(url).mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(ProviderTimeoutError, match="25.0s"):
        await client.complete_json("sys", "usr", _FlatJudgeResult)

    # 4xx/5xx includes HTTP status and Google's error.message, never the API key
    respx.post(url).mock(
        return_value=httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": "API key not valid: AIzaFakeKey1234567890",
                    "status": "INVALID_ARGUMENT",
                }
            },
        )
    )
    with pytest.raises(ProviderResponseError) as exc_info:
        await client.complete_json("sys", "usr", _FlatJudgeResult)
    msg = str(exc_info.value)
    assert "HTTP 400" in msg
    assert "API key not valid" in msg
    assert "AIzaFakeKey1234567890" not in msg
    assert "[REDACTED]" in msg

    # Validation bounds: LLM_TIMEOUT_SECONDS <= 60
    with pytest.raises(ValueError):
        _IsolatedSettings(LLM_TIMEOUT_SECONDS=61)
    with pytest.raises(ValueError):
        _IsolatedSettings(LLM_TIMEOUT_SECONDS=0)


@respx.mock
async def test_llm_retry_503_then_success_respects_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        sleep_delays.append(seconds)

    monkeypatch.setattr("app.providers.llm.asyncio.sleep", _record_sleep)

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{DEFAULT_GEMINI_LLM_MODEL}:generateContent"
    )
    route = respx.post(url).mock(
        side_effect=[
            httpx.Response(503, headers={"Retry-After": "2"}, json={"error": "unavailable"}),
            httpx.Response(503, json={"error": "still unavailable"}),
            httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            '{"score": 0.85, "verdict": "SAFE", '
                                            '"action": "bundle", "tags": ["upi"], '
                                            '"accepted": true}'
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            ),
        ]
    )

    client = GeminiLLMClient(api_key="gem-key", model=DEFAULT_GEMINI_LLM_MODEL)
    result = await client.complete_json("sys", "usr", _FlatJudgeResult)

    assert result.score == 0.85
    assert route.call_count == 3
    assert len(sleep_delays) == 2
    assert sleep_delays[0] >= 2.0
    assert 3.0 <= sleep_delays[1] <= 3.75


@respx.mock
async def test_llm_retry_four_503s_then_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        sleep_delays.append(seconds)

    monkeypatch.setattr("app.providers.llm.asyncio.sleep", _record_sleep)

    url = "https://api.openai.com/v1/chat/completions"
    route = respx.post(url).mock(
        side_effect=[
            httpx.Response(503, json={"error": "unavailable 1"}),
            httpx.Response(503, json={"error": "unavailable 2"}),
            httpx.Response(503, json={"error": "unavailable 3"}),
            httpx.Response(503, json={"error": "unavailable 4"}),
        ]
    )

    settings = _IsolatedSettings(
        LLM_PROVIDER="openai",
        LLM_MODEL="gpt-4o-mini",
        OPENAI_API_KEY="sk-test",
    )
    client = get_llm_client(settings)
    assert client.max_retries == 3

    with pytest.raises(ProviderError, match="HTTP 503"):
        await client.complete_json("sys", "usr", _FlatJudgeResult)

    assert route.call_count == 4
    assert len(sleep_delays) == 3
    assert 1.0 <= sleep_delays[0] <= 1.25
    assert 3.0 <= sleep_delays[1] <= 3.75
    assert 8.0 <= sleep_delays[2] <= 10.0


@respx.mock
async def test_llm_400_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_delays: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        sleep_delays.append(seconds)

    monkeypatch.setattr("app.providers.llm.asyncio.sleep", _record_sleep)

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{DEFAULT_GEMINI_LLM_MODEL}:generateContent"
    )
    route = respx.post(url).mock(
        return_value=httpx.Response(400, json={"error": "bad request"})
    )

    client = GeminiLLMClient(api_key="gem-key", model=DEFAULT_GEMINI_LLM_MODEL)
    with pytest.raises(ProviderResponseError, match="HTTP 400"):
        await client.complete_json("sys", "usr", _FlatJudgeResult)

    assert route.call_count == 1
    assert sleep_delays == []

