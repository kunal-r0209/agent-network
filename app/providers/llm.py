"""LLM client with structured JSON output: gemini, openai, mock.

Spec section 6.3 | Phase 2
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from types import NoneType, UnionType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.logging import get_logger
from app.providers.embeddings import (
    ProviderConfigError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
    post_json_request,
)

logger = get_logger(__name__)

DEFAULT_GEMINI_LLM_MODEL = "gemini-3.8-flash"
DEFAULT_OPENAI_LLM_MODEL = "gpt-4o-mini"
DEFAULT_MOCK_LLM_MODEL = "mock-llm-v1"
DEFAULT_LLM_TIMEOUT_SECONDS = 8.0
DEFAULT_LLM_MAX_RETRIES = 3
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_GEMINI_THINKING_BUDGET = 0

_TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RETRY_BASE_DELAYS: tuple[float, ...] = (1.0, 3.0, 8.0)

TModel = TypeVar("TModel", bound=BaseModel)
MockHandler = Callable[[str, str, type[BaseModel]], str | dict[str, Any] | BaseModel]

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class LLMValidationError(ProviderResponseError):
    """Raised when LLM output fails JSON parsing or Pydantic schema validation."""


@dataclass(frozen=True, slots=True)
class LLMCall:
    """Recorded invocation metadata for MockLLMClient assertions."""

    system: str
    user: str
    schema_name: str
    attempt: int
    repair_instruction: str | None


def _extract_json_payload(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _build_repair_instruction(exc: Exception, schema: type[BaseModel]) -> str:
    return (
        "Your previous response was not valid JSON matching the required schema "
        f"{schema.__name__} ({exc}). Reply with valid JSON only; do not include markdown "
        "or extra prose."
    )


def _format_user_with_repair(user: str, repair_instruction: str | None) -> str:
    if repair_instruction is None:
        return user
    return f"{user}\n\n[FORMAT REPAIR INSTRUCTION]\n{repair_instruction}"


_LLM_DISALLOWED_PREFIXES: dict[str, tuple[str, tuple[str, ...]]] = {
    "gemini": (
        DEFAULT_GEMINI_LLM_MODEL,
        ("gpt-", "o1", "o3", "o4", "mock-", "text-embedding-"),
    ),
    "openai": (
        DEFAULT_OPENAI_LLM_MODEL,
        ("gemini-", "models/", "mock-"),
    ),
}


def _validate_llm_model(provider: str, model: str) -> str:
    cleaned = model.strip()
    if not cleaned:
        raise ProviderConfigError(f"LLM model for {provider!r} provider must not be empty")
    rule = _LLM_DISALLOWED_PREFIXES.get(provider)
    if rule is not None:
        example, prefixes = rule
        if cleaned.lower().startswith(prefixes):
            raise ProviderConfigError(
                f"Model {cleaned!r} does not match provider {provider!r}. "
                f"Set LLM_MODEL explicitly (for example {example!r})."
            )
    return cleaned


def _unwrap_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        non_none = [arg for arg in get_args(annotation) if arg is not NoneType]
        if len(non_none) == 1:
            return non_none[0]
        raise ProviderConfigError(
            f"MockLLMClient flat synthesizer does not support multi-type union {annotation!r}; "
            "provide a scripted response."
        )
    return annotation


def _synthesize_primitive(field_name: str, annotation: Any) -> Any:
    resolved = _unwrap_optional(annotation)
    origin = get_origin(resolved)

    if origin is Literal:
        values = get_args(resolved)
        if not values:
            raise ProviderConfigError(f"Empty Literal annotation on field {field_name!r}")
        return values[0]

    if isinstance(resolved, type) and issubclass(resolved, Enum):
        members = list(resolved)
        if not members:
            raise ProviderConfigError(f"Empty Enum annotation on field {field_name!r}")
        return members[0].value

    if resolved is bool:
        return True
    if resolved is int:
        return 1
    if resolved is float:
        return 0.5
    if resolved is str:
        return f"mock_{field_name}"

    if origin is list:
        item_args = get_args(resolved)
        if len(item_args) != 1:
            raise ProviderConfigError(
                f"MockLLMClient flat synthesizer requires typed list[T] on field {field_name!r}; "
                "provide a scripted response."
            )
        item_type = _unwrap_optional(item_args[0])
        if item_type not in (str, int, float, bool) and not (
            isinstance(item_type, type) and issubclass(item_type, Enum)
        ):
            raise ProviderConfigError(
                f"MockLLMClient flat synthesizer only supports primitive lists, got "
                f"{resolved!r} on field {field_name!r}; provide a scripted response."
            )
        return [_synthesize_primitive(f"{field_name}_item", item_type)]

    raise ProviderConfigError(
        f"MockLLMClient flat synthesizer does not support field {field_name!r} of type "
        f"{resolved!r}; provide a scripted response."
    )


def _synthesize_flat_model(schema: type[BaseModel]) -> str:
    payload: dict[str, Any] = {}
    for field_name, field_info in schema.model_fields.items():
        if field_info.annotation is None:
            raise ProviderConfigError(f"Field {field_name!r} has no type annotation")
        payload[field_name] = _synthesize_primitive(field_name, field_info.annotation)
    return json.dumps(payload)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, ProviderTimeoutError):
        return True
    if isinstance(exc, ProviderResponseError):
        return exc.status_code in _TRANSIENT_HTTP_STATUS_CODES
    return False


def _compute_retry_delay(retry_index: int, exc: Exception) -> float:
    if retry_index < len(_RETRY_BASE_DELAYS):
        base = _RETRY_BASE_DELAYS[retry_index]
    else:
        base = _RETRY_BASE_DELAYS[-1] * (2.0 ** (retry_index - len(_RETRY_BASE_DELAYS) + 1))
    jitter = random.uniform(0.0, 0.25 * base)
    retry_after = exc.retry_after if isinstance(exc, ProviderResponseError) else None
    if retry_after is not None:
        return max(base, retry_after) + jitter
    return base + jitter


class LLMClient(ABC):
    """Abstract interface for JSON-structured LLM completions."""

    provider_name: str

    def __init__(
        self,
        *,
        model_name: str,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_retries: int = DEFAULT_LLM_MAX_RETRIES,
    ) -> None:
        if timeout_seconds <= 0:
            raise ProviderConfigError(f"timeout_seconds must be > 0, got {timeout_seconds}")
        if max_retries < 0:
            raise ProviderConfigError(f"max_retries must be >= 0, got {max_retries}")
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_retries = max_retries

    @property
    def model_name(self) -> str:
        """Configured LLM model identifier."""
        return self._model_name

    @property
    def timeout_seconds(self) -> float:
        """Per-request HTTP/completion timeout in seconds."""
        return self._timeout_seconds

    @property
    def temperature(self) -> float:
        """Sampling temperature (default 0.0 for deterministic structured output)."""
        return self._temperature

    @property
    def max_retries(self) -> int:
        """Maximum number of retries for transient HTTP/timeout errors."""
        return self._max_retries

    async def _complete_raw_with_retry(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        attempt: int,
        repair_instruction: str | None = None,
    ) -> str:
        for retry_idx in range(self._max_retries + 1):
            try:
                return await self._complete_raw(
                    system,
                    user,
                    schema,
                    attempt=attempt,
                    repair_instruction=repair_instruction,
                )
            except (ProviderTimeoutError, ProviderResponseError) as exc:
                if not _is_transient_error(exc) or retry_idx >= self._max_retries:
                    raise
                delay = _compute_retry_delay(retry_idx, exc)
                logger.warning(
                    "llm_transient_error_retry",
                    provider=self.provider_name,
                    model=self.model_name,
                    schema=schema.__name__,
                    retry=retry_idx + 1,
                    max_retries=self._max_retries,
                    delay_seconds=round(delay, 3),
                    error=str(exc),
                )
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def complete_json(
        self,
        system: str,
        user: str,
        schema: type[TModel],
    ) -> TModel:
        """Complete a prompt returning JSON validated against `schema`, retrying once on error."""
        last_error: Exception | None = None
        repair_instruction: str | None = None

        for attempt in range(2):
            raw_text = await self._complete_raw_with_retry(
                system,
                user,
                schema,
                attempt=attempt + 1,
                repair_instruction=repair_instruction,
            )
            cleaned = _extract_json_payload(raw_text)
            try:
                parsed = json.loads(cleaned)
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                if attempt == 0:
                    repair_instruction = _build_repair_instruction(exc, schema)
                    logger.warning(
                        "llm_invalid_json_retry",
                        provider=self.provider_name,
                        model=self.model_name,
                        schema=schema.__name__,
                        attempt=attempt + 1,
                    )
                    continue

        raise LLMValidationError(
            f"{self.provider_name} failed JSON/schema validation for {schema.__name__} "
            f"after 1 retry: {last_error}"
        ) from last_error

    @abstractmethod
    async def _complete_raw(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        attempt: int,
        repair_instruction: str | None = None,
    ) -> str:
        """Execute one raw completion attempt and return the raw text payload."""


class MockLLMClient(LLMClient):
    """Offline deterministic LLM client supporting scripted responses and flat models."""

    provider_name = "mock"
    DEFAULT_MODEL = DEFAULT_MOCK_LLM_MODEL

    def __init__(
        self,
        *,
        model: str = DEFAULT_MOCK_LLM_MODEL,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_retries: int = 0,
        responses: Iterable[str | dict[str, Any] | BaseModel | Exception] | None = None,
        handler: MockHandler | None = None,
    ) -> None:
        cleaned_model = _validate_llm_model(self.provider_name, model)
        super().__init__(
            model_name=cleaned_model,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            max_retries=max_retries,
        )
        self._responses = list(responses) if responses is not None else []
        self._handler = handler
        self.calls: list[LLMCall] = []

    async def _complete_raw(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        attempt: int,
        repair_instruction: str | None = None,
    ) -> str:
        self.calls.append(
            LLMCall(
                system=system,
                user=user,
                schema_name=schema.__name__,
                attempt=attempt,
                repair_instruction=repair_instruction,
            )
        )

        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return self._serialize_response(item)

        if self._handler is not None:
            return self._serialize_response(self._handler(system, user, schema))

        return _synthesize_flat_model(schema)

    @staticmethod
    def _serialize_response(item: str | dict[str, Any] | BaseModel) -> str:
        if isinstance(item, str):
            return item
        if isinstance(item, BaseModel):
            return item.model_dump_json()
        return json.dumps(item)


class GeminiLLMClient(LLMClient):
    """Google Gemini REST API client returning schema-validated JSON via httpx."""

    provider_name = "gemini"
    DEFAULT_MODEL = DEFAULT_GEMINI_LLM_MODEL
    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_GEMINI_LLM_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_retries: int = DEFAULT_LLM_MAX_RETRIES,
        thinking_budget: int | None = DEFAULT_GEMINI_THINKING_BUDGET,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError("GEMINI_API_KEY is required when LLM_PROVIDER='gemini'")
        if thinking_budget is not None and thinking_budget < 0:
            raise ProviderConfigError("GEMINI_THINKING_BUDGET must be >= 0")
        cleaned_model = _validate_llm_model(self.provider_name, model)
        normalized_model = cleaned_model.removeprefix("models/")
        super().__init__(
            model_name=normalized_model,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            max_retries=max_retries,
        )
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self.thinking_budget = thinking_budget
        self._http_client = http_client

    async def _complete_raw(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        attempt: int,
        repair_instruction: str | None = None,
    ) -> str:
        user_text = _format_user_with_repair(user, repair_instruction)
        generation_config: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
            "responseJsonSchema": schema.model_json_schema(),
        }
        if self.thinking_budget is not None:
            generation_config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": generation_config,
        }
        data = await post_json_request(
            label="Gemini LLM",
            url=f"{self._base_url}/models/{self.model_name}:generateContent",
            headers={
                "x-goog-api-key": self._api_key,
                "Content-Type": "application/json",
            },
            payload=payload,
            timeout_seconds=self.timeout_seconds,
            http_client=self._http_client,
        )
        return self._extract_text(data)

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderResponseError("Gemini LLM response missing candidates")
        first = candidates[0]
        content = first.get("content") if isinstance(first, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            raise ProviderResponseError("Gemini LLM response missing content parts")
        text = parts[0].get("text") if isinstance(parts[0], dict) else None
        if not isinstance(text, str):
            raise ProviderResponseError("Gemini LLM response part missing text")
        return text


class OpenAILLMClient(LLMClient):
    """OpenAI Chat Completions REST API client returning schema-validated JSON via httpx."""

    provider_name = "openai"
    DEFAULT_MODEL = DEFAULT_OPENAI_LLM_MODEL
    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_OPENAI_LLM_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_retries: int = DEFAULT_LLM_MAX_RETRIES,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError("OPENAI_API_KEY is required when LLM_PROVIDER='openai'")
        cleaned_model = _validate_llm_model(self.provider_name, model)
        super().__init__(
            model_name=cleaned_model,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            max_retries=max_retries,
        )
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._http_client = http_client

    async def _complete_raw(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        attempt: int,
        repair_instruction: str | None = None,
    ) -> str:
        user_text = _format_user_with_repair(user, repair_instruction)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
        }
        data = await post_json_request(
            label="OpenAI LLM",
            url=f"{self._base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
            timeout_seconds=self.timeout_seconds,
            http_client=self._http_client,
        )
        return self._extract_text(data)

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("OpenAI LLM response missing choices")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderResponseError("OpenAI LLM response missing message.content")
        return content


def get_llm_client(
    settings: Settings | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> LLMClient:
    """Construct the configured LLMClient without implicit cross-provider fallbacks."""
    resolved = settings or get_settings()
    provider = resolved.LLM_PROVIDER

    if provider == "mock":
        model = (
            resolved.LLM_MODEL if resolved.LLM_MODEL.startswith("mock-") else DEFAULT_MOCK_LLM_MODEL
        )
        return MockLLMClient(model=model)
    if provider == "gemini":
        return GeminiLLMClient(
            api_key=resolved.GEMINI_API_KEY,
            model=resolved.LLM_MODEL,
            timeout_seconds=resolved.LLM_TIMEOUT_SECONDS,
            max_retries=resolved.LLM_MAX_RETRIES,
            thinking_budget=resolved.GEMINI_THINKING_BUDGET,
            http_client=http_client,
        )
    if provider == "openai":
        return OpenAILLMClient(
            api_key=resolved.OPENAI_API_KEY,
            model=resolved.LLM_MODEL,
            timeout_seconds=resolved.LLM_TIMEOUT_SECONDS,
            max_retries=resolved.LLM_MAX_RETRIES,
            http_client=http_client,
        )
    raise ProviderConfigError(f"Unsupported LLM_PROVIDER: {provider!r}")


__all__ = [
    "DEFAULT_GEMINI_LLM_MODEL",
    "DEFAULT_GEMINI_THINKING_BUDGET",
    "DEFAULT_LLM_MAX_RETRIES",
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_TIMEOUT_SECONDS",
    "DEFAULT_MOCK_LLM_MODEL",
    "DEFAULT_OPENAI_LLM_MODEL",
    "GeminiLLMClient",
    "LLMCall",
    "LLMClient",
    "LLMValidationError",
    "MockHandler",
    "MockLLMClient",
    "OpenAILLMClient",
    "ProviderError",
    "get_llm_client",
]
