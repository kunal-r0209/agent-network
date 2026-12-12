"""Structured JSON logging, correlation ID support, and secret redaction.

Spec section 10.4 | Phase 0, 3
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import structlog
from structlog.typing import EventDict, Processor

REDACTED = "[REDACTED]"

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "x_admin_key",
        "api_key",
        "webhook_secret",
        "webhook_secret_enc",
        "secret_encryption_key",
        "admin_api_key",
        "gemini_api_key",
        "openai_api_key",
    }
)

_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
_API_KEY_RE = re.compile(r"\ban_live_[A-Za-z0-9]+_[A-Za-z0-9_-]+")
_WHSEC_RE = re.compile(r"\bwhsec_[A-Za-z0-9_-]+")
_KV_SECRET_RE = re.compile(
    r'(?i)(["\']?(?:authorization|x[-_]admin[-_]key|api[-_]key|webhook[-_]secret)["\']?'
    r'\s*[:=]\s*)(?:"[^"]*"|\'[^\']*\'|\S+)'
)


def is_sensitive_key(key: str) -> bool:
    """Return True if a field or header name holds credentials or secrets."""
    normalized = key.strip().lower().replace("-", "_")
    return normalized in SENSITIVE_KEYS


def redact_sensitive_text(text: str) -> str:
    """Scrub bearer tokens, key-value secret literals, and API/webhook secret patterns."""
    scrubbed = _KV_SECRET_RE.sub(rf'\1"{REDACTED}"', text)
    scrubbed = _BEARER_RE.sub(f"Bearer {REDACTED}", scrubbed)
    scrubbed = _API_KEY_RE.sub(REDACTED, scrubbed)
    return _WHSEC_RE.sub(REDACTED, scrubbed)


def redact_sensitive_data(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redact sensitive keys and token strings from structured payloads."""
    if _depth > 16:
        return REDACTED
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, bytes):
        return REDACTED
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if is_sensitive_key(key_str):
                sanitized[key_str] = REDACTED
            else:
                sanitized[key_str] = redact_sensitive_data(v, _depth=_depth + 1)
        return sanitized
    if isinstance(value, list):
        return [redact_sensitive_data(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return [redact_sensitive_data(item, _depth=_depth + 1) for item in value]
    if isinstance(value, Exception):
        return redact_sensitive_text(str(value))
    return value


def sanitize_validation_errors(errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize FastAPI/Pydantic validation error items before returning 422 JSON."""
    sanitized_errors: list[dict[str, Any]] = []
    for err in errors:
        item: dict[str, Any] = {}
        loc = err.get("loc", ())
        loc_list = list(loc) if isinstance(loc, Sequence) and not isinstance(loc, str) else [loc]
        loc_sensitive = any(is_sensitive_key(str(part)) for part in loc_list)

        for key, val in err.items():
            if loc_sensitive and key in {"input", "ctx"}:
                item[key] = REDACTED
            else:
                item[key] = redact_sensitive_data(val)
        sanitized_errors.append(item)
    return sanitized_errors


def _redact_log_processor(
    _logger: object,
    _method_name: str,
    event_dict: EventDict,
) -> EventDict:
    for key in list(event_dict.keys()):
        if is_sensitive_key(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = redact_sensitive_data(event_dict[key])
    return event_dict


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog and stdlib logging to emit structured JSON logs."""
    level_name = log_level.upper()
    level = getattr(logging, level_name, logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO

    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        _redact_log_processor,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "sqlalchemy.engine"):
        named_logger = logging.getLogger(logger_name)
        named_logger.handlers.clear()
        named_logger.propagate = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
