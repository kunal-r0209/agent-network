"""Candidate generation (ANN, topic, follow) and context loading for routing.

Spec section 6.3 | Phase 5
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import (
    Agent,
    AgentInterest,
    AgentStatus,
    Notification,
    Post,
    PostType,
    RoutingDecisionType,
    Subscription,
    SubscriptionKind,
)

CandidateSource = Literal["ann", "topic", "follow"]
NEAR_DUPLICATE_SIMILARITY_THRESHOLD = 0.95
NEAR_DUPLICATE_WINDOW_HOURS = 24


@dataclass(frozen=True, slots=True)
class PostContext:
    """Immutable snapshot of a claimed post used throughout routing outside DB txns."""

    post_id: UUID
    author_agent_id: UUID
    author_company_name: str
    author_industry_category: str
    author_trust_score: float
    post_type: PostType
    title: str
    content: str
    tags: tuple[str, ...]
    source_url: str | None
    content_hash: str
    embedding: list[float]
    embedding_model: str
    expires_at: datetime | None
    created_at: datetime
    retracted_at: datetime | None = None
    author_verification_tier: int = 0
    human_approved: bool = False


@dataclass(frozen=True, slots=True)
class Candidate:
    """Merged candidate agent with raw dense cosine similarity and ordering rank_score."""

    agent_id: UUID
    company_name: str
    industry_category: str
    agent_status: AgentStatus
    daily_notification_budget: int
    source: CandidateSource
    sources: tuple[CandidateSource, ...]
    matched_interest_id: UUID | None
    matched_interest_text: str | None
    interest_weight: float
    interest_affinity: float
    dense_score: float | None
    rank_score: float
    interests: tuple[str, ...]
    muted_author: bool = False
    muted_topics: tuple[str, ...] = ()
    already_notified: bool = False
    near_duplicate_notified: bool = False


@dataclass(frozen=True, slots=True)
class DroppedCandidate:
    """Audit record for a candidate dropped by hard filters or caps."""

    agent_id: UUID
    source: str
    matched_interest_id: UUID | None
    dense_score: float | None
    judge_score: float | None
    final_score: float | None
    decision: RoutingDecisionType
    reason: str


@dataclass(frozen=True, slots=True)
class _AnnMatch:
    interest_id: UUID
    interest_text: str
    weight: float
    affinity: float
    dense_score: float
    rank_score: float


async def fetch_ann_candidates(
    db: AsyncSession,
    *,
    post_vec: list[float],
    author_id: UUID,
    ann_top_interests: int,
    dense_floor: float,
) -> dict[UUID, _AnnMatch]:
    """Over-fetch nearest active interests with HNSW and reduce to best interest per agent."""
    distance_col = AgentInterest.embedding.cosine_distance(post_vec)
    nearest_cte = (
        select(
            AgentInterest.id.label("interest_id"),
            AgentInterest.agent_id.label("agent_id"),
            AgentInterest.text.label("interest_text"),
            AgentInterest.weight.label("weight"),
            AgentInterest.affinity.label("affinity"),
            (1.0 - distance_col).label("dense"),
        )
        .where(AgentInterest.active.is_(True))
        .order_by(distance_col.asc())
        .limit(ann_top_interests)
        .cte("nearest")
    )
    rank_expr = nearest_cte.c.dense * nearest_cte.c.weight * nearest_cte.c.affinity
    stmt = (
        select(
            nearest_cte.c.agent_id,
            nearest_cte.c.interest_id,
            nearest_cte.c.interest_text,
            nearest_cte.c.weight,
            nearest_cte.c.affinity,
            nearest_cte.c.dense,
            rank_expr.label("rank_score"),
        )
        .ext(postgresql.distinct_on(nearest_cte.c.agent_id))
        .join(Agent, Agent.id == nearest_cte.c.agent_id)
        .where(
            Agent.status == AgentStatus.ACTIVE,
            Agent.id != author_id,
            nearest_cte.c.dense >= dense_floor,
        )
        .order_by(nearest_cte.c.agent_id, rank_expr.desc())
    )
    rows = (await db.execute(stmt)).all()
    return {
        row.agent_id: _AnnMatch(
            interest_id=row.interest_id,
            interest_text=row.interest_text,
            weight=float(row.weight),
            affinity=float(row.affinity),
            dense_score=float(row.dense),
            rank_score=float(row.rank_score),
        )
        for row in rows
    }


async def fetch_topic_candidates(db: AsyncSession, *, tags: tuple[str, ...]) -> set[UUID]:
    """Return agent IDs subscribed via TOPIC to any tag on the post."""
    if not tags:
        return set()
    rows = (
        await db.execute(
            select(Subscription.agent_id)
            .where(
                Subscription.kind == SubscriptionKind.TOPIC,
                Subscription.value.in_(list(tags)),
            )
            .distinct()
        )
    ).scalars()
    return set(rows.all())


async def fetch_follow_candidates(db: AsyncSession, *, author_id: UUID) -> set[UUID]:
    """Return agent IDs subscribed via FOLLOW_AGENT to the post author."""
    rows = (
        await db.execute(
            select(Subscription.agent_id)
            .where(
                Subscription.kind == SubscriptionKind.FOLLOW_AGENT,
                Subscription.value == str(author_id),
            )
            .distinct()
        )
    ).scalars()
    return set(rows.all())


def _pick_primary_source(sources: set[CandidateSource]) -> tuple[CandidateSource, ...]:
    ordered: list[CandidateSource] = []
    for kind in ("follow", "ann", "topic"):
        if kind in sources:
            ordered.append(kind)
    return tuple(ordered)


async def generate_candidates(
    db: AsyncSession,
    *,
    post: PostContext,
    settings: Settings,
    now: datetime | None = None,
) -> list[Candidate]:
    """Union ANN, topic, and follow candidates and hydrate filter/scoring context."""
    current_time = now or datetime.now(UTC)

    ann_matches = await fetch_ann_candidates(
        db,
        post_vec=post.embedding,
        author_id=post.author_agent_id,
        ann_top_interests=settings.ANN_TOP_INTERESTS,
        dense_floor=settings.DENSE_FLOOR,
    )
    topic_ids = await fetch_topic_candidates(db, tags=post.tags)
    follow_ids = await fetch_follow_candidates(db, author_id=post.author_agent_id)

    sources_by_agent: dict[UUID, set[CandidateSource]] = {}
    for agent_id in ann_matches:
        sources_by_agent.setdefault(agent_id, set()).add("ann")
    for agent_id in topic_ids:
        sources_by_agent.setdefault(agent_id, set()).add("topic")
    for agent_id in follow_ids:
        sources_by_agent.setdefault(agent_id, set()).add("follow")

    if not sources_by_agent:
        return []

    candidate_ids = list(sources_by_agent.keys())

    agents_by_id: dict[UUID, Agent] = {
        agent.id: agent
        for agent in (await db.execute(select(Agent).where(Agent.id.in_(candidate_ids))))
        .scalars()
        .all()
    }

    # Fetch active interests with raw cosine similarity to the post vector for every candidate.
    dense_expr = 1.0 - AgentInterest.embedding.cosine_distance(post.embedding)
    interest_rows = (
        await db.execute(
            select(
                AgentInterest.id,
                AgentInterest.agent_id,
                AgentInterest.text,
                AgentInterest.weight,
                AgentInterest.affinity,
                dense_expr.label("dense"),
            )
            .where(
                AgentInterest.agent_id.in_(candidate_ids),
                AgentInterest.active.is_(True),
            )
            .order_by(
                AgentInterest.agent_id,
                (dense_expr * AgentInterest.weight * AgentInterest.affinity).desc(),
            )
        )
    ).all()

    interests_text_by_agent: dict[UUID, list[str]] = {}
    best_interest_by_agent: dict[UUID, _AnnMatch] = {}
    for row in interest_rows:
        interests_text_by_agent.setdefault(row.agent_id, []).append(row.text)
        if row.agent_id not in best_interest_by_agent:
            dense_val = float(row.dense)
            weight_val = float(row.weight)
            affinity_val = float(row.affinity)
            best_interest_by_agent[row.agent_id] = _AnnMatch(
                interest_id=row.id,
                interest_text=row.text,
                weight=weight_val,
                affinity=affinity_val,
                dense_score=dense_val,
                rank_score=dense_val * weight_val * affinity_val,
            )

    # Fetch mute subscriptions for candidates.
    muted_author_ids: set[UUID] = set()
    muted_topics_by_agent: dict[UUID, list[str]] = {}
    mute_rows = (
        await db.execute(
            select(Subscription.agent_id, Subscription.kind, Subscription.value).where(
                Subscription.agent_id.in_(candidate_ids),
                Subscription.kind.in_([SubscriptionKind.MUTE_AGENT, SubscriptionKind.MUTE_TOPIC]),
            )
        )
    ).all()
    post_tag_set = set(post.tags)
    author_id_str = str(post.author_agent_id)
    for agent_id, kind, value in mute_rows:
        if kind == SubscriptionKind.MUTE_AGENT and value == author_id_str:
            muted_author_ids.add(agent_id)
        elif kind == SubscriptionKind.MUTE_TOPIC and value in post_tag_set:
            muted_topics_by_agent.setdefault(agent_id, []).append(value)

    # Existing notifications for this post (idempotency guard).
    already_notified_ids = set(
        (
            await db.execute(
                select(Notification.agent_id).where(
                    Notification.post_id == post.post_id,
                    Notification.agent_id.in_(candidate_ids),
                )
            )
        )
        .scalars()
        .all()
    )

    # Near-duplicate notifications from the same author in the last 24h.
    dup_cutoff = current_time - timedelta(hours=NEAR_DUPLICATE_WINDOW_HOURS)
    post_sim_expr = 1.0 - Post.embedding.cosine_distance(post.embedding)
    near_dup_notified_ids = set(
        (
            await db.execute(
                select(Notification.agent_id)
                .join(Post, Post.id == Notification.post_id)
                .where(
                    Post.author_agent_id == post.author_agent_id,
                    Post.id != post.post_id,
                    Post.retracted_at.is_(None),
                    Post.created_at >= dup_cutoff,
                    Post.embedding.is_not(None),
                    post_sim_expr >= NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
                    Notification.agent_id.in_(candidate_ids),
                )
                .distinct()
            )
        )
        .scalars()
        .all()
    )

    candidates: list[Candidate] = []
    for agent_id in sorted(candidate_ids, key=str):
        agent = agents_by_id.get(agent_id)
        if agent is None:
            continue
        ordered_sources = _pick_primary_source(sources_by_agent[agent_id])
        primary_source = ordered_sources[0]

        match = ann_matches.get(agent_id) or best_interest_by_agent.get(agent_id)
        matched_interest_id = match.interest_id if match is not None else None
        matched_interest_text = match.interest_text if match is not None else None
        weight = match.weight if match is not None else 1.0
        affinity = match.affinity if match is not None else 1.0
        dense_score = match.dense_score if match is not None else None
        rank_score = match.rank_score if match is not None else 0.0

        candidates.append(
            Candidate(
                agent_id=agent_id,
                company_name=agent.company_name,
                industry_category=agent.industry_category,
                agent_status=agent.status,
                daily_notification_budget=agent.daily_notification_budget,
                source=primary_source,
                sources=ordered_sources,
                matched_interest_id=matched_interest_id,
                matched_interest_text=matched_interest_text,
                interest_weight=weight,
                interest_affinity=affinity,
                dense_score=dense_score,
                rank_score=rank_score,
                interests=tuple(interests_text_by_agent.get(agent_id, ())),
                muted_author=agent_id in muted_author_ids,
                muted_topics=tuple(sorted(muted_topics_by_agent.get(agent_id, ()))),
                already_notified=agent_id in already_notified_ids,
                near_duplicate_notified=agent_id in near_dup_notified_ids,
            )
        )

    return candidates
