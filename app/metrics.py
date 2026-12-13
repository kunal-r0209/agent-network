"""Centralized Prometheus metrics and Redis stream-lag measurement.

Spec section 10.4 | Phase 5, 7, 10
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

MONITORED_STREAMS: tuple[str, ...] = ("posts.new", "notif.due", "comments.moderate")

ROUTE_LATENCY_SECONDS = Histogram(
    "route_latency_seconds",
    "End-to-end post routing latency in seconds",
)
JUDGE_LATENCY_SECONDS = Histogram(
    "judge_latency_seconds",
    "Relevance judge latency per post in seconds",
)
CANDIDATES_PER_POST = Histogram(
    "candidates_per_post",
    "Total candidate agents considered per post",
)
PUSH_PER_POST = Histogram(
    "push_per_post",
    "Number of PUSH notifications created per post",
)
DEGRADED_ROUTES_TOTAL = Counter(
    "degraded_routes_total",
    "Total posts routed in degraded mode",
)
WEBHOOK_DELIVERIES_TOTAL = Counter(
    "webhook_deliveries_total",
    "Total webhook delivery outcomes by event type and outcome",
    ["event_type", "outcome"],
)
WEBHOOK_SUCCESS_RATIO = Gauge(
    "webhook_success_ratio",
    "Ratio of successful webhook deliveries to completed attempts",
)
STREAM_LAG = Gauge(
    "stream_lag",
    "Pending and undelivered messages on Redis streams",
    ["stream"],
)

for _stream in MONITORED_STREAMS:
    STREAM_LAG.labels(stream=_stream).set(0.0)


def _decode_key(key: Any) -> str:
    if isinstance(key, bytes):
        return key.decode("utf-8", errors="replace")
    return str(key)


async def measure_stream_lag(
    redis_client: Any,
    stream: str,
    *,
    timeout_seconds: float = 1.0,
) -> int:
    """Measure lag+pending (from XINFO GROUPS, falling back to XLEN) safely."""
    if redis_client is None:
        return 0

    async def _query() -> int:
        xinfo_fn = getattr(redis_client, "xinfo_groups", None)
        if callable(xinfo_fn):
            try:
                groups_raw = xinfo_fn(stream)
                if inspect.isawaitable(groups_raw):
                    groups_raw = await groups_raw
                if isinstance(groups_raw, (list, tuple)) and groups_raw:
                    total_lag = 0
                    for entry in groups_raw:
                        if not isinstance(entry, dict):
                            continue
                        norm = {_decode_key(k): v for k, v in entry.items()}
                        pending = int(norm.get("pending") or 0)
                        lag_val = norm.get("lag")
                        if lag_val is not None:
                            total_lag += max(0, int(lag_val)) + max(0, pending)
                        else:
                            total_lag += max(0, pending)
                    return total_lag
            except Exception:
                pass

        xlen_fn = getattr(redis_client, "xlen", None)
        if callable(xlen_fn):
            raw_len = xlen_fn(stream)
            if inspect.isawaitable(raw_len):
                raw_len = await raw_len
            return max(0, int(raw_len or 0))
        return 0

    try:
        return await asyncio.wait_for(_query(), timeout=timeout_seconds)
    except Exception:
        return 0


async def refresh_stream_lag_metrics(
    redis_client: Any,
    *,
    streams: tuple[str, ...] = MONITORED_STREAMS,
) -> dict[str, int]:
    """Refresh `stream_lag` gauges for monitored Redis streams without raising."""
    results: dict[str, int] = {}
    for stream in streams:
        lag = await measure_stream_lag(redis_client, stream)
        STREAM_LAG.labels(stream=stream).set(float(lag))
        results[stream] = lag
    return results
