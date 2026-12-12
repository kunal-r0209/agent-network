"""Near-duplicate suppression, daily notification budgets, and recipient caps.

Spec section 6.3 | Phase 5
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any, Protocol
from uuid import UUID

from app.config import Settings
from app.db.models import RoutingDecisionType
from app.logging import get_logger
from app.routing.candidates import PostContext
from app.routing.judge import sanitize_judge_reason
from app.routing.scoring import RouteMode, ScoredCandidate

logger = get_logger(__name__)

BUDGET_HIGH_SCORE_OVERRIDE = 0.90
DEGRADED_MAX_PUSH_RECIPIENTS = 3
DAILY_BUDGET_KEY_TTL_SECONDS = 172_800  # 48 hours


class RedisBudgetClient(Protocol):
    """Minimal async Redis protocol for daily notification budget counters."""

    def mget(self, keys: Sequence[str]) -> Any: ...

    def incr(self, name: str) -> Any: ...

    def expire(self, name: str, time: int) -> Any: ...


class DailyBudgetStore:
    """Redis-backed daily notification budget counter per recipient agent."""

    def __init__(
        self,
        redis_client: RedisBudgetClient | None,
        *,
        key_prefix: str = "budget:notif",
    ) -> None:
        self._redis = redis_client
        self._key_prefix = key_prefix.strip(":") or "budget:notif"

    def build_key(self, agent_id: UUID, day: date) -> str:
        """Build daily budget key `budget:notif:{agent_id}:{YYYY-MM-DD}`."""
        return f"{self._key_prefix}:{agent_id}:{day.isoformat()}"

    async def get_used_counts(
        self,
        agent_ids: Sequence[UUID],
        *,
        day: date | None = None,
    ) -> dict[UUID, int]:
        """Fetch today's notification counts for `agent_ids`, failing open to 0."""
        if not agent_ids or self._redis is None:
            return {}
        target_day = day or datetime.now(UTC).date()
        keys = [self.build_key(agent_id, target_day) for agent_id in agent_ids]
        try:
            raw_vals = self._redis.mget(keys)
            if inspect.isawaitable(raw_vals):
                raw_vals = await raw_vals
        except Exception as exc:
            logger.warning("daily_budget_read_failed", error=str(exc))
            return {}

        if not isinstance(raw_vals, (list, tuple)):
            return {}
        counts: dict[UUID, int] = {}
        for agent_id, raw in zip(agent_ids, raw_vals, strict=False):
            if raw is None:
                continue
            try:
                text_val = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                counts[agent_id] = max(0, int(text_val))
            except (UnicodeDecodeError, ValueError):
                continue
        return counts

    async def increment_counts(
        self,
        agent_ids: Sequence[UUID],
        *,
        day: date | None = None,
    ) -> None:
        """Increment daily notification budget only for newly inserted notifications."""
        if not agent_ids or self._redis is None:
            return
        target_day = day or datetime.now(UTC).date()
        for agent_id in agent_ids:
            key = self.build_key(agent_id, target_day)
            try:
                res = self._redis.incr(key)
                if inspect.isawaitable(res):
                    await res
                exp = self._redis.expire(key, DAILY_BUDGET_KEY_TTL_SECONDS)
                if inspect.isawaitable(exp):
                    await exp
            except Exception as exc:
                logger.warning(
                    "daily_budget_incr_failed",
                    agent_id=str(agent_id),
                    error=str(exc),
                )


def compute_push_recipient_cap(
    *,
    author_trust_score: float,
    settings: Settings,
    route_mode: RouteMode,
) -> int:
    """Compute trust-scaled PUSH recipient cap (capped at 3 in degraded mode)."""
    normal_cap = max(
        1,
        math.ceil(settings.MAX_RECIPIENTS_PUSH * (0.5 + author_trust_score)),
    )
    if route_mode == "degraded":
        return min(normal_cap, DEGRADED_MAX_PUSH_RECIPIENTS)
    return normal_cap


def _sort_key(item: ScoredCandidate) -> tuple[float, float, str]:
    return (
        -item.final_score,
        -(item.dense_score if item.dense_score is not None else -1.0),
        str(item.candidate.agent_id),
    )


def apply_caps(
    scored_candidates: Sequence[ScoredCandidate],
    *,
    post: PostContext,
    settings: Settings,
    used_budget_by_agent: Mapping[UUID, int],
    route_mode: RouteMode,
) -> list[ScoredCandidate]:
    """Apply SPEC 6.3 caps in strict order: near-duplicate -> daily budget -> recipient caps."""
    # Step 1: Near-duplicate suppression + Step 2: Daily notification budget
    after_budget: list[ScoredCandidate] = []
    for item in scored_candidates:
        if item.decision not in {RoutingDecisionType.PUSH, RoutingDecisionType.DIGEST}:
            after_budget.append(item)
            continue

        if item.candidate.near_duplicate_notified:
            after_budget.append(
                replace(
                    item,
                    decision=RoutingDecisionType.DROP_CAPPED,
                    reason=sanitize_judge_reason(
                        "Suppressed near-duplicate post from same author within 24h"
                    ),
                )
            )
            continue

        if item.decision == RoutingDecisionType.PUSH:
            used = used_budget_by_agent.get(item.candidate.agent_id, 0)
            budget = item.candidate.daily_notification_budget
            if used >= budget and item.final_score < BUDGET_HIGH_SCORE_OVERRIDE:
                after_budget.append(
                    replace(
                        item,
                        decision=RoutingDecisionType.DIGEST,
                        reason=sanitize_judge_reason(
                            f"{item.reason} (daily budget reached; downgraded to DIGEST)"
                        ),
                    )
                )
                continue

        after_budget.append(item)

    # Step 3: Recipient caps (PUSH cap -> downgrade to DIGEST; then DIGEST cap -> DROP_CAPPED)
    push_cap = compute_push_recipient_cap(
        author_trust_score=post.author_trust_score,
        settings=settings,
        route_mode=route_mode,
    )
    digest_cap = settings.MAX_RECIPIENTS_DIGEST

    push_items = sorted(
        [item for item in after_budget if item.decision == RoutingDecisionType.PUSH],
        key=_sort_key,
    )
    digest_items = [item for item in after_budget if item.decision == RoutingDecisionType.DIGEST]
    dropped_items = [
        item
        for item in after_budget
        if item.decision not in {RoutingDecisionType.PUSH, RoutingDecisionType.DIGEST}
    ]

    kept_push = push_items[:push_cap]
    downgraded_push = [
        replace(
            item,
            decision=RoutingDecisionType.DIGEST,
            reason=sanitize_judge_reason(
                f"{item.reason} (PUSH recipient cap reached; downgraded to DIGEST)"
            ),
        )
        for item in push_items[push_cap:]
    ]

    all_digest = sorted([*digest_items, *downgraded_push], key=_sort_key)
    kept_digest = all_digest[:digest_cap]
    capped_digest = [
        replace(
            item,
            decision=RoutingDecisionType.DROP_CAPPED,
            reason=sanitize_judge_reason("DIGEST recipient cap reached"),
        )
        for item in all_digest[digest_cap:]
    ]

    return [*kept_push, *kept_digest, *capped_digest, *dropped_items]
