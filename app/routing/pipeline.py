"""route_post(): end-to-end relevance routing pipeline without holding open DB transactions.

Spec sections 6.2, 6.7, 10.4 | Phase 5
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import UUID

import structlog
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.models import (
    Agent,
    DeliveryTier,
    ModerationEvent,
    ModerationVerdict,
    Notification,
    NotificationStatus,
    Post,
    RoutingDecision,
    RoutingDecisionType,
    RoutingStatus,
)
from app.deps import RedisStreamClient
from app.logging import get_logger
from app.metrics import (
    CANDIDATES_PER_POST,
    DEGRADED_ROUTES_TOTAL,
    JUDGE_LATENCY_SECONDS,
    PUSH_PER_POST,
    ROUTE_LATENCY_SECONDS,
    STREAM_LAG,
    measure_stream_lag,
)
from app.providers import (
    EmbeddingProvider,
    LLMClient,
    ProviderError,
    RedisCacheClient,
    get_embedding_provider,
    get_llm_client,
)
from app.routing.candidates import (
    DroppedCandidate,
    PostContext,
    generate_candidates,
)
from app.routing.caps import DailyBudgetStore, RedisBudgetClient, apply_caps
from app.routing.filters import apply_hard_filters, rank_and_limit_candidates
from app.routing.judge import Judge, JudgeUnavailable, get_judge
from app.routing.scoring import (
    RouteMode,
    ScoredCandidate,
    score_and_tier_degraded,
    score_and_tier_normal,
)
from app.services.moderation import (
    ModerationClassifier,
    ModerationDecision,
    moderate_post,
    record_moderation_event,
)
from app.services.posts import POSTS_NEW_STREAM, build_post_embedding_text
from app.services.trust import TRUST_PENALTY_BLOCKED_POST, apply_trust_delta

logger = get_logger(__name__)

NOTIF_DUE_STREAM = "notif.due"
NOTIF_DUE_MAXLEN = 10_000
DEFAULT_NOTIFICATION_TTL_DAYS = 7


class RedisRoutingClient(RedisStreamClient, RedisBudgetClient, RedisCacheClient, Protocol):
    """Combined async Redis protocol for embed cache, notif.due XADD, and daily budgets."""


@dataclass(frozen=True, slots=True)
class RoutingOutcome:
    """Summary returned by route_post() for observability, workers, and tests."""

    post_id: UUID
    routing_status: RoutingStatus
    route_mode: RouteMode
    total_candidates: int
    push_count: int
    digest_count: int
    dropped_count: int
    inserted_notification_ids: tuple[UUID, ...]
    push_notification_ids: tuple[UUID, ...]
    stage_latencies_ms: dict[str, float] = field(default_factory=dict)


async def enqueue_due_notifications(
    redis_client: RedisStreamClient | None,
    notification_ids: Sequence[UUID],
    *,
    post_id: UUID,
    maxlen: int = NOTIF_DUE_MAXLEN,
) -> list[str]:
    """Publish newly inserted PUSH notification IDs onto notif.due after commit."""
    if not notification_ids:
        return []
    if redis_client is None:
        logger.warning(
            "notif_due_stream_unavailable",
            post_id=str(post_id),
            count=len(notification_ids),
        )
        return []

    ctx_vars = structlog.contextvars.get_contextvars()
    correlation_id = ctx_vars.get("correlation_id")
    msg_ids: list[str] = []

    for notif_id in notification_ids:
        fields: dict[str, Any] = {
            "notification_id": str(notif_id),
            "post_id": str(post_id),
            "enqueued_at": datetime.now(UTC).isoformat(),
        }
        if isinstance(correlation_id, str) and correlation_id:
            fields["correlation_id"] = correlation_id
        try:
            res = redis_client.xadd(
                NOTIF_DUE_STREAM,
                fields,
                maxlen=maxlen,
                approximate=True,
            )
            if inspect.isawaitable(res):
                res = await res
            decoded = res.decode("utf-8", errors="replace") if isinstance(res, bytes) else str(res)
            msg_ids.append(decoded)
        except Exception as exc:
            logger.warning(
                "notif_due_enqueue_failed",
                post_id=str(post_id),
                notification_id=str(notif_id),
                error=str(exc),
            )
    return msg_ids


async def claim_post_for_routing(
    session_factory: async_sessionmaker[AsyncSession],
    post_id: UUID,
) -> PostContext | None:
    """Atomically claim a non-retracted PENDING post (PENDING -> ROUTING)."""
    now = datetime.now(UTC)
    async with session_factory() as db:
        claimed_id = (
            await db.execute(
                update(Post)
                .where(
                    Post.id == post_id,
                    Post.routing_status == RoutingStatus.PENDING,
                    Post.retracted_at.is_(None),
                )
                .values(routing_status=RoutingStatus.ROUTING, routing_started_at=now)
                .returning(Post.id)
            )
        ).scalar_one_or_none()
        if claimed_id is None:
            await db.commit()
            return None

        row = (
            await db.execute(
                select(Post, Agent)
                .join(Agent, Agent.id == Post.author_agent_id)
                .where(Post.id == post_id)
            )
        ).one_or_none()
        human_event_id: UUID | None = None
        if row is not None and row[0].moderation == ModerationVerdict.SAFE:
            human_event_id = (
                await db.execute(
                    select(ModerationEvent.id)
                    .where(
                        ModerationEvent.target_type == "post",
                        ModerationEvent.target_id == post_id,
                        ModerationEvent.stage == "human",
                        ModerationEvent.verdict == ModerationVerdict.SAFE,
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
        await db.commit()

    if row is None:
        return None
    post, author = row
    existing_embedding = [float(v) for v in post.embedding] if post.embedding is not None else []
    return PostContext(
        post_id=post.id,
        author_agent_id=post.author_agent_id,
        author_company_name=author.company_name,
        author_industry_category=author.industry_category,
        author_trust_score=float(author.trust_score),
        post_type=post.post_type,
        title=post.title,
        content=post.content,
        tags=tuple(post.tags),
        source_url=post.source_url,
        content_hash=post.content_hash,
        embedding=existing_embedding,
        embedding_model=post.embedding_model or "",
        expires_at=post.expires_at,
        created_at=post.created_at,
        retracted_at=post.retracted_at,
        author_verification_tier=author.verification_tier,
        human_approved=human_event_id is not None,
    )


async def _mark_post_moderation_outcome(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    post: PostContext,
    decision: ModerationDecision,
) -> RoutingStatus:
    target_status = (
        RoutingStatus.QUARANTINED
        if decision.verdict == ModerationVerdict.BLOCK
        else RoutingStatus.HELD
    )
    async with session_factory() as db:
        updated_id = (
            await db.execute(
                update(Post)
                .where(
                    Post.id == post.post_id,
                    Post.routing_status == RoutingStatus.ROUTING,
                    Post.retracted_at.is_(None),
                )
                .values(
                    routing_status=target_status,
                    moderation=decision.verdict,
                    routing_started_at=None,
                )
                .returning(Post.id)
            )
        ).scalar_one_or_none()
        if updated_id is not None:
            record_moderation_event(
                db,
                target_type="post",
                target_id=post.post_id,
                stage=decision.stage,
                verdict=decision.verdict,
                categories=decision.categories,
                detail=decision.detail,
            )
            if decision.verdict == ModerationVerdict.BLOCK:
                await apply_trust_delta(
                    db,
                    post.author_agent_id,
                    TRUST_PENALTY_BLOCKED_POST,
                    reason="post_blocked_by_moderation",
                    stage=decision.stage,
                    categories=decision.categories,
                )
        await db.commit()
    return target_status


async def _release_claimed_post(
    session_factory: async_sessionmaker[AsyncSession],
    post_id: UUID,
) -> None:
    """Revert ROUTING -> PENDING on transient failure so sweeper/retries can recover."""
    try:
        async with session_factory() as db:
            await db.execute(
                update(Post)
                .where(
                    Post.id == post_id,
                    Post.routing_status == RoutingStatus.ROUTING,
                    Post.retracted_at.is_(None),
                )
                .values(routing_status=RoutingStatus.PENDING, routing_started_at=None)
            )
            await db.commit()
    except Exception as exc:
        logger.warning("release_claimed_post_failed", post_id=str(post_id), error=str(exc))


async def _persist_routing_results(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    post: PostContext,
    decisions: Sequence[ScoredCandidate | DroppedCandidate],
    route_mode: RouteMode,
    moderation_decision: ModerationDecision | None = None,
    stage_latencies_ms: dict[str, float] | None = None,
) -> tuple[bool, list[tuple[UUID, UUID, DeliveryTier]]]:
    """Persist routing_decisions, notifications, moderation_events, and ROUTED post state."""
    now = datetime.now(UTC)
    notif_expires_at = post.expires_at or (now + timedelta(days=DEFAULT_NOTIFICATION_TTL_DAYS))

    async with session_factory() as db:
        locked_post = (
            await db.execute(select(Post).where(Post.id == post.post_id).with_for_update())
        ).scalar_one_or_none()
        if (
            locked_post is None
            or locked_post.retracted_at is not None
            or locked_post.routing_status != RoutingStatus.ROUTING
        ):
            await db.rollback()
            return False, []

        locked_post.embedding = post.embedding
        locked_post.embedding_model = post.embedding_model
        locked_post.moderation = ModerationVerdict.SAFE
        locked_post.routing_status = RoutingStatus.ROUTED
        locked_post.routed_at = now
        locked_post.routing_started_at = None
        if stage_latencies_ms is not None:
            locked_post.stage_latencies_ms = dict(stage_latencies_ms)

        if moderation_decision is not None:
            record_moderation_event(
                db,
                target_type="post",
                target_id=post.post_id,
                stage=moderation_decision.stage,
                verdict=moderation_decision.verdict,
                categories=moderation_decision.categories,
                detail=moderation_decision.detail,
            )

        decision_rows: list[dict[str, Any]] = []
        notification_rows: list[dict[str, Any]] = []
        for item in decisions:
            source: str
            if isinstance(item, ScoredCandidate):
                agent_id = item.candidate.agent_id
                source = item.candidate.source
                matched_interest_id = item.candidate.matched_interest_id
                dense_score = item.dense_score
                judge_score = item.judge_score
                final_score: float | None = item.final_score
                decision = item.decision
                reason = item.reason
                item_mode: str = item.route_mode
                is_exploration = item.is_exploration
            else:
                agent_id = item.agent_id
                source = item.source
                matched_interest_id = item.matched_interest_id
                dense_score = item.dense_score
                judge_score = item.judge_score
                final_score = item.final_score
                decision = item.decision
                reason = item.reason
                item_mode = route_mode
                is_exploration = False

            decision_rows.append(
                {
                    "post_id": post.post_id,
                    "agent_id": agent_id,
                    "source": source,
                    "matched_interest_id": matched_interest_id,
                    "dense_score": dense_score,
                    "judge_score": judge_score,
                    "final_score": final_score,
                    "decision": decision,
                    "reason": reason,
                    "route_mode": item_mode,
                    "is_exploration": is_exploration,
                }
            )

            if decision in {RoutingDecisionType.PUSH, RoutingDecisionType.DIGEST}:
                tier = (
                    DeliveryTier.PUSH
                    if decision == RoutingDecisionType.PUSH
                    else DeliveryTier.DIGEST
                )
                notification_rows.append(
                    {
                        "post_id": post.post_id,
                        "agent_id": agent_id,
                        "tier": tier,
                        "final_score": float(final_score or 0.0),
                        "reason": reason,
                        "status": NotificationStatus.QUEUED,
                        "next_attempt_at": now if tier == DeliveryTier.PUSH else None,
                        "expires_at": notif_expires_at,
                        "is_exploration": is_exploration,
                    }
                )

        if decision_rows:
            await db.execute(
                pg_insert(RoutingDecision)
                .values(decision_rows)
                .on_conflict_do_nothing(index_elements=["post_id", "agent_id"])
            )

        inserted_notifications: list[tuple[UUID, UUID, DeliveryTier]] = []
        if notification_rows:
            insert_stmt = (
                pg_insert(Notification)
                .values(notification_rows)
                .on_conflict_do_nothing(index_elements=["post_id", "agent_id"])
                .returning(Notification.id, Notification.agent_id, Notification.tier)
            )
            inserted_rows = (await db.execute(insert_stmt)).all()
            inserted_notifications = [(row.id, row.agent_id, row.tier) for row in inserted_rows]

        await db.commit()
        return True, inserted_notifications


async def route_post(
    post_id: UUID,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    judge: Judge | None = None,
    llm_client: LLMClient | None = None,
    moderation_classifier: ModerationClassifier | None = None,
    redis_client: RedisRoutingClient | None = None,
    backpressure: bool | None = None,
) -> RoutingOutcome | None:
    """Execute the SPEC section 6 routing pipeline for a single post idempotently."""
    started = time.perf_counter()
    resolved_settings = settings or get_settings()
    stage_latencies_ms: dict[str, float] = {}

    # Txn 1: Idempotent claim (PENDING -> ROUTING, skipping retracted posts)
    claim_started = time.perf_counter()
    claimed = await claim_post_for_routing(session_factory, post_id)
    stage_latencies_ms["claim"] = (time.perf_counter() - claim_started) * 1000.0
    if claimed is None:
        return None

    try:
        # [0] Full moderation gate (pattern screen + classifier outside any DB txn)
        mod_started = time.perf_counter()
        mod_decision: ModerationDecision | None = None
        if not claimed.human_approved:
            mod_decision = await moderate_post(
                post_type=claimed.post_type.value,
                title=claimed.title,
                content=claimed.content,
                tags=claimed.tags,
                source_url=claimed.source_url,
                content_hash=claimed.content_hash,
                author_company=claimed.author_company_name,
                author_industry=claimed.author_industry_category,
                author_verification_tier=claimed.author_verification_tier,
                author_trust_score=claimed.author_trust_score,
                settings=resolved_settings,
                classifier=moderation_classifier,
                llm_client=llm_client,
            )
        stage_latencies_ms["moderation"] = (time.perf_counter() - mod_started) * 1000.0
        if mod_decision is not None and mod_decision.verdict != ModerationVerdict.SAFE:
            persist_started = time.perf_counter()
            target_status = await _mark_post_moderation_outcome(
                session_factory,
                post=claimed,
                decision=mod_decision,
            )
            stage_latencies_ms["persist"] = (time.perf_counter() - persist_started) * 1000.0
            stage_latencies_ms["total"] = (time.perf_counter() - started) * 1000.0
            logger.info(
                "post_routing_halted_by_moderation",
                post_id=str(post_id),
                verdict=mod_decision.verdict.value,
                routing_status=target_status.value,
                stage=mod_decision.stage,
            )
            return RoutingOutcome(
                post_id=post_id,
                routing_status=target_status,
                route_mode="normal",
                total_candidates=0,
                push_count=0,
                digest_count=0,
                dropped_count=0,
                inserted_notification_ids=(),
                push_notification_ids=(),
                stage_latencies_ms=stage_latencies_ms,
            )

        # [1] Embed post outside any DB transaction
        embed_started = time.perf_counter()
        resolved_embedder = embedding_provider or get_embedding_provider(
            resolved_settings,
            redis_client=redis_client,
        )
        if not claimed.embedding or claimed.embedding_model != resolved_embedder.model_name:
            canonical_text = build_post_embedding_text(
                claimed.post_type,
                claimed.title,
                claimed.content,
                list(claimed.tags),
            )
            post_vec = await resolved_embedder.embed_cached(canonical_text, claimed.content_hash)
            claimed = PostContext(
                post_id=claimed.post_id,
                author_agent_id=claimed.author_agent_id,
                author_company_name=claimed.author_company_name,
                author_industry_category=claimed.author_industry_category,
                author_trust_score=claimed.author_trust_score,
                post_type=claimed.post_type,
                title=claimed.title,
                content=claimed.content,
                tags=claimed.tags,
                source_url=claimed.source_url,
                content_hash=claimed.content_hash,
                embedding=post_vec,
                embedding_model=resolved_embedder.model_name,
                expires_at=claimed.expires_at,
                created_at=claimed.created_at,
                retracted_at=claimed.retracted_at,
                author_verification_tier=claimed.author_verification_tier,
                human_approved=claimed.human_approved,
            )
        stage_latencies_ms["embed"] = (time.perf_counter() - embed_started) * 1000.0

        # [2] Candidate generation + context load inside a short read-only transaction
        cand_started = time.perf_counter()
        async with session_factory() as read_db:
            raw_candidates = await generate_candidates(
                read_db,
                post=claimed,
                settings=resolved_settings,
            )
            await read_db.commit()
        stage_latencies_ms["candidates"] = (time.perf_counter() - cand_started) * 1000.0

        # [3] Hard filters & rank truncation (in memory, no DB txn)
        filter_started = time.perf_counter()
        kept, filtered_drops = apply_hard_filters(claimed, raw_candidates, resolved_settings)
        to_judge, overflow_drops = rank_and_limit_candidates(
            kept,
            candidate_k=resolved_settings.CANDIDATE_K,
            judge_max=resolved_settings.JUDGE_MAX_CANDIDATES,
        )
        stage_latencies_ms["filters"] = (time.perf_counter() - filter_started) * 1000.0

        # Backpressure check (SPEC 10.3): switch to degraded mode if posts.new lag exceeds limit.
        backpressure_active = False
        if backpressure is not None:
            backpressure_active = backpressure
        else:
            lag_threshold = getattr(resolved_settings, "BACKPRESSURE_STREAM_LAG_THRESHOLD", 0)
            if lag_threshold > 0 and redis_client is not None:
                stream_lag = await measure_stream_lag(redis_client, POSTS_NEW_STREAM)
                STREAM_LAG.labels(stream=POSTS_NEW_STREAM).set(float(stream_lag))
                backpressure_active = stream_lag > lag_threshold

        # [4] Judge outside any DB transaction
        resolved_judge = judge
        if resolved_judge is None:
            resolved_llm = llm_client
            if resolved_llm is None and resolved_settings.JUDGE_MODE == "llm":
                try:
                    resolved_llm = get_llm_client(resolved_settings)
                except ProviderError as exc:
                    logger.warning("llm_client_init_failed", error=str(exc))
                    resolved_llm = None
            resolved_judge = get_judge(
                resolved_settings,
                llm_client=resolved_llm,
                redis_client=redis_client,
            )

        route_mode: RouteMode = "normal"
        scored: list[ScoredCandidate]
        judge_elapsed_s = 0.0
        if backpressure_active:
            route_mode = "degraded"
            DEGRADED_ROUTES_TOTAL.inc()
            logger.warning(
                "routing_backpressure_degraded",
                post_id=str(post_id),
            )
            score_started = time.perf_counter()
            scored = score_and_tier_degraded(to_judge, resolved_settings)
        elif to_judge:
            judge_started = time.perf_counter()
            try:
                judge_results = await resolved_judge.score(claimed, to_judge)
                judge_elapsed_s = time.perf_counter() - judge_started
                JUDGE_LATENCY_SECONDS.observe(judge_elapsed_s)
                score_started = time.perf_counter()
                scored = score_and_tier_normal(
                    claimed,
                    to_judge,
                    judge_results,
                    resolved_settings,
                )
            except JudgeUnavailable as exc:
                judge_elapsed_s = time.perf_counter() - judge_started
                JUDGE_LATENCY_SECONDS.observe(judge_elapsed_s)
                route_mode = "degraded"
                DEGRADED_ROUTES_TOTAL.inc()
                logger.warning(
                    "routing_degraded_mode",
                    post_id=str(post_id),
                    reason=str(exc),
                )
                score_started = time.perf_counter()
                scored = score_and_tier_degraded(to_judge, resolved_settings)
        else:
            score_started = time.perf_counter()
            scored = []
        stage_latencies_ms["judge"] = judge_elapsed_s * 1000.0

        # [5] Read daily budgets from Redis and apply caps in order (outside DB txn)
        budget_store = DailyBudgetStore(redis_client)
        budget_candidate_ids = [
            item.candidate.agent_id
            for item in scored
            if item.decision in {RoutingDecisionType.PUSH, RoutingDecisionType.DIGEST}
        ]
        used_budgets = await budget_store.get_used_counts(budget_candidate_ids)
        capped = apply_caps(
            scored,
            post=claimed,
            settings=resolved_settings,
            used_budget_by_agent=used_budgets,
            route_mode=route_mode,
            exploration_rate=getattr(resolved_settings, "EXPLORATION_RATE", 0.03),
            backpressure_active=backpressure_active,
        )
        all_decisions: list[ScoredCandidate | DroppedCandidate] = [
            *capped,
            *overflow_drops,
            *filtered_drops,
        ]
        stage_latencies_ms["scoring_caps"] = (time.perf_counter() - score_started) * 1000.0

        # [6] Persist all decisions + notifications in one transaction
        persist_started = time.perf_counter()
        persisted_latencies = {
            **stage_latencies_ms,
            "total": (time.perf_counter() - started) * 1000.0,
        }
        persisted, inserted_notifs = await _persist_routing_results(
            session_factory,
            post=claimed,
            decisions=all_decisions,
            route_mode=route_mode,
            moderation_decision=mod_decision,
            stage_latencies_ms=persisted_latencies,
        )
        if not persisted:
            logger.info("post_routing_aborted_retracted_or_unclaimed", post_id=str(post_id))
            return None

        # Post-commit: increment Redis budget ONLY for inserted rows; enqueue PUSH onto notif.due
        inserted_agent_ids = [agent_id for _, agent_id, _ in inserted_notifs]
        await budget_store.increment_counts(inserted_agent_ids)

        push_ids = [notif_id for notif_id, _, tier in inserted_notifs if tier == DeliveryTier.PUSH]
        await enqueue_due_notifications(redis_client, push_ids, post_id=post_id)
        stage_latencies_ms["persist"] = (time.perf_counter() - persist_started) * 1000.0

        push_count = sum(1 for item in capped if item.decision == RoutingDecisionType.PUSH)
        digest_count = sum(1 for item in capped if item.decision == RoutingDecisionType.DIGEST)
        dropped_count = len(all_decisions) - push_count - digest_count

        total_elapsed_s = time.perf_counter() - started
        stage_latencies_ms["total"] = total_elapsed_s * 1000.0

        CANDIDATES_PER_POST.observe(len(all_decisions))
        PUSH_PER_POST.observe(push_count)
        ROUTE_LATENCY_SECONDS.observe(total_elapsed_s)

        logger.info(
            "post_routed",
            post_id=str(post_id),
            route_mode=route_mode,
            total_candidates=len(all_decisions),
            push_count=push_count,
            digest_count=digest_count,
            dropped_count=dropped_count,
        )

        return RoutingOutcome(
            post_id=post_id,
            routing_status=RoutingStatus.ROUTED,
            route_mode=route_mode,
            total_candidates=len(all_decisions),
            push_count=push_count,
            digest_count=digest_count,
            dropped_count=dropped_count,
            inserted_notification_ids=tuple(notif_id for notif_id, _, _ in inserted_notifs),
            push_notification_ids=tuple(push_ids),
            stage_latencies_ms=stage_latencies_ms,
        )
    except Exception:
        await _release_claimed_post(session_factory, post_id)
        raise
