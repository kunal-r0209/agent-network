"""Webhook HMAC-SHA256 signing and verification.

Spec section 7.2 | Phase 3, 7
"""

from __future__ import annotations

import hashlib
import hmac
import time
from collections.abc import Mapping

HEADER_DELIVERY = "X-AgentNet-Delivery"
HEADER_TIMESTAMP = "X-AgentNet-Timestamp"
HEADER_SIGNATURE = "X-AgentNet-Signature"
DEFAULT_SIGNATURE_MAX_AGE_SECONDS = 300


class InvalidSignature(ValueError):
    """Raised when webhook signature headers are missing, stale, malformed, or invalid."""


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def sign_webhook(
    secret: str,
    raw_body: bytes,
    *,
    delivery_id: str,
    timestamp: int | None = None,
) -> dict[str, str]:
    """Compute SPEC section 7.2 webhook signature headers over raw request bytes."""
    if not secret:
        raise ValueError("Webhook signing secret must not be empty")
    if not delivery_id:
        raise ValueError("Webhook delivery_id must not be empty")

    ts = str(int(time.time()) if timestamp is None else int(timestamp))
    signed_payload = f"{ts}.".encode() + raw_body
    digest = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return {
        HEADER_TIMESTAMP: ts,
        HEADER_SIGNATURE: f"v1={digest}",
        HEADER_DELIVERY: delivery_id,
    }


def verify_webhook(
    secret: str,
    headers: Mapping[str, str],
    raw_body: bytes,
    *,
    max_age: int = DEFAULT_SIGNATURE_MAX_AGE_SECONDS,
    now: float | None = None,
) -> str:
    """Verify SPEC section 7.2 webhook signature and replay window; return delivery_id."""
    ts_raw = _get_header_ci(headers, HEADER_TIMESTAMP)
    sig_raw = _get_header_ci(headers, HEADER_SIGNATURE)
    delivery_id = _get_header_ci(headers, HEADER_DELIVERY)

    if ts_raw is None or sig_raw is None or delivery_id is None or not delivery_id.strip():
        raise InvalidSignature("missing webhook signature headers")

    try:
        ts_int = int(ts_raw.strip())
    except ValueError as exc:
        raise InvalidSignature("invalid timestamp") from exc

    current_time = time.time() if now is None else now
    if abs(current_time - ts_int) > max_age:
        raise InvalidSignature("stale timestamp")

    signed_payload = f"{ts_int}.".encode() + raw_body
    expected_digest = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    expected_header = f"v1={expected_digest}"

    if not hmac.compare_digest(expected_header.encode("ascii"), sig_raw.strip().encode("ascii")):
        raise InvalidSignature("bad signature")

    return delivery_id.strip()
