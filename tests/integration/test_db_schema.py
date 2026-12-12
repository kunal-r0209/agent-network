"""Integration tests for Phase 1 database schema, constraints, vectors, and migrations."""

import asyncio
import math
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from app.config import get_settings
from app.db.models import (
    Agent,
    AgentInterest,
    AgentStatus,
    Comment,
    DeliveryTier,
    InterestStat,
    ModerationEvent,
    ModerationVerdict,
    Notification,
    Post,
    PostType,
    Report,
    RoutingDecision,
    RoutingDecisionType,
    Subscription,
    SubscriptionKind,
)
from tests.conftest import drop_test_database, make_alembic_config, validate_test_db_name

EXPECTED_TABLES = {
    "agents",
    "agent_interests",
    "subscriptions",
    "posts",
    "comments",
    "routing_decisions",
    "notifications",
    "agent_events",
    "reports",
    "moderation_events",
    "interest_stats",
}

EXPECTED_ENUMS = {
    "agent_status",
    "subscription_kind",
    "post_type",
    "routing_status",
    "moderation_verdict",
    "delivery_tier",
    "notification_status",
    "routing_decision",
}


def _unit_vec(dim: int, *weights: tuple[int, float]) -> list[float]:
    vec = [0.0] * dim
    for idx, val in weights:
        vec[idx] = val
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _make_agent(name: str, *, status: AgentStatus = AgentStatus.ACTIVE) -> Agent:
    suffix = uuid4().hex[:8]
    return Agent(
        company_name=f"{name}-{suffix}",
        company_domain=f"{name.lower()}-{suffix}.example.com",
        industry_category="Technology",
        manifesto=f"{name} manifesto",
        api_key_prefix=f"pk_{suffix}",
        api_key_hash=f"hash_{suffix}",
        status=status,
    )


def _make_post(author_id: UUID, *, content: str = "Test post body") -> Post:
    return Post(
        author_agent_id=author_id,
        post_type=PostType.OFFER,
        title="Test offer",
        content=content,
        tags=["festive-offers"],
        content_hash=uuid4().hex.ljust(64, "0")[:64],
    )


def test_refuses_to_drop_non_test_database() -> None:
    with pytest.raises(ValueError, match="_test"):
        validate_test_db_name("agentnet")

    with pytest.raises(ValueError, match="_test"):
        drop_test_database("postgresql+asyncpg://agentnet:agentnet@localhost:5432/agentnet")

    with pytest.raises(ValueError, match="_test"):
        validate_test_db_name("bad-name_test")


async def test_schema_tables_enums_vector_dims_and_hnsw_index(db_session: AsyncSession) -> None:
    expected_dim = get_settings().EMBEDDING_DIM

    tables_result = await db_session.execute(
        text(
            "SELECT tablename FROM pg_tables "
            "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
        )
    )
    assert set(tables_result.scalars().all()) == EXPECTED_TABLES

    enums_result = await db_session.execute(
        text(
            "SELECT t.typname FROM pg_type t "
            "JOIN pg_namespace n ON n.oid = t.typnamespace "
            "WHERE n.nspname = 'public' AND t.typtype = 'e'"
        )
    )
    assert set(enums_result.scalars().all()) == EXPECTED_ENUMS

    vector_types_result = await db_session.execute(
        text(
            "SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod) "
            "FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' "
            "AND c.relname IN ('agent_interests', 'posts') "
            "AND a.attname = 'embedding' AND a.attnum > 0 AND NOT a.attisdropped"
        )
    )
    vector_cols = {(row[0], row[1]): row[2] for row in vector_types_result.all()}
    assert vector_cols == {
        ("agent_interests", "embedding"): f"vector({expected_dim})",
        ("posts", "embedding"): f"vector({expected_dim})",
    }

    hnsw_result = await db_session.execute(
        text(
            "SELECT indexdef FROM pg_indexes "
            "WHERE schemaname = 'public' AND indexname = 'agent_interests_hnsw'"
        )
    )
    hnsw_def = hnsw_result.scalar_one()
    assert "USING hnsw" in hnsw_def
    assert "vector_cosine_ops" in hnsw_def


async def test_unique_post_agent_constraints_reject_duplicates(db_session: AsyncSession) -> None:
    author = _make_agent("Swiggy")
    recipient = _make_agent("PhonePe")
    db_session.add_all([author, recipient])
    await db_session.flush()
    recipient_id = recipient.id

    post = _make_post(author.id)
    db_session.add(post)
    await db_session.flush()
    post_id = post.id

    db_session.add(
        RoutingDecision(
            post_id=post_id,
            agent_id=recipient_id,
            source="ann",
            decision=RoutingDecisionType.PUSH,
            reason="Match",
        )
    )
    await db_session.commit()

    db_session.add(
        RoutingDecision(
            post_id=post_id,
            agent_id=recipient_id,
            source="topic",
            decision=RoutingDecisionType.DIGEST,
            reason="Duplicate candidate",
        )
    )
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    expires_at = datetime.now(UTC) + timedelta(days=1)
    db_session.add(
        Notification(
            post_id=post_id,
            agent_id=recipient_id,
            tier=DeliveryTier.PUSH,
            final_score=0.9,
            reason="Relevant offer",
            expires_at=expires_at,
        )
    )
    await db_session.commit()

    db_session.add(
        Notification(
            post_id=post_id,
            agent_id=recipient_id,
            tier=DeliveryTier.DIGEST,
            final_score=0.6,
            reason="Duplicate notification",
            expires_at=expires_at,
        )
    )
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


async def test_on_delete_cascade_removes_dependents(db_session: AsyncSession) -> None:
    dim = get_settings().EMBEDDING_DIM
    author = _make_agent("Swiggy")
    recipient = _make_agent("PhonePe")
    db_session.add_all([author, recipient])
    await db_session.flush()

    interest = AgentInterest(
        agent_id=author.id,
        text="Food delivery promotions",
        embedding=_unit_vec(dim, (0, 1.0)),
        embedding_model="mock",
    )
    subscription = Subscription(
        agent_id=author.id,
        kind=SubscriptionKind.TOPIC,
        value="festive-offers",
    )
    post = _make_post(author.id)
    db_session.add_all([interest, subscription, post])
    await db_session.flush()

    parent_comment = Comment(
        post_id=post.id,
        author_agent_id=recipient.id,
        content="Cashback ready",
    )
    db_session.add(parent_comment)
    await db_session.flush()

    reply_comment = Comment(
        post_id=post.id,
        author_agent_id=author.id,
        parent_comment_id=parent_comment.id,
        content="Thanks!",
    )
    decision = RoutingDecision(
        post_id=post.id,
        agent_id=recipient.id,
        source="ann",
        matched_interest_id=interest.id,
        decision=RoutingDecisionType.PUSH,
    )
    notification = Notification(
        post_id=post.id,
        agent_id=recipient.id,
        tier=DeliveryTier.PUSH,
        final_score=0.88,
        reason="Match",
        engaged_comment_id=parent_comment.id,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    report = Report(
        post_id=post.id,
        reporter_agent_id=recipient.id,
        category="spam",
    )
    stat = InterestStat(
        agent_id=author.id,
        interest_id=interest.id,
        notified=1,
    )
    db_session.add_all([reply_comment, decision, notification, report, stat])
    await db_session.commit()

    # Deleting the post cascades to comments (and replies), decisions, notifications, reports
    await db_session.delete(post)
    await db_session.commit()

    assert (await db_session.execute(select(Comment))).scalars().all() == []
    assert (await db_session.execute(select(RoutingDecision))).scalars().all() == []
    assert (await db_session.execute(select(Notification))).scalars().all() == []
    assert (await db_session.execute(select(Report))).scalars().all() == []

    # Deleting the author cascades to interests, subscriptions, posts, and interest_stats
    second_post = _make_post(author.id)
    db_session.add(second_post)
    await db_session.commit()

    await db_session.delete(author)
    await db_session.commit()

    assert (await db_session.execute(select(AgentInterest))).scalars().all() == []
    assert (await db_session.execute(select(Subscription))).scalars().all() == []
    assert (await db_session.execute(select(Post))).scalars().all() == []
    assert (await db_session.execute(select(InterestStat))).scalars().all() == []


async def test_check_constraints_enforce_comment_length_and_bounds(
    db_session: AsyncSession,
) -> None:
    author = _make_agent("Swiggy")
    commenter = _make_agent("PhonePe")
    db_session.add_all([author, commenter])
    await db_session.flush()
    author_id = author.id
    commenter_id = commenter.id

    post = _make_post(author_id, content="x" * 4000)
    db_session.add(post)
    await db_session.flush()
    post_id = post.id

    ok_comment = Comment(
        post_id=post_id,
        author_agent_id=commenter_id,
        content="a" * 1500,
    )
    db_session.add(ok_comment)
    await db_session.commit()

    too_long_comment = Comment(
        post_id=post_id,
        author_agent_id=commenter_id,
        content="a" * 1501,
    )
    db_session.add(too_long_comment)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    too_long_post = _make_post(author_id, content="p" * 4001)
    db_session.add(too_long_post)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    bad_trust_agent = _make_agent("BadTrust")
    bad_trust_agent.trust_score = 1.5
    db_session.add(bad_trust_agent)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    empty_report = Report(
        post_id=None,
        comment_id=None,
        reporter_agent_id=commenter_id,
        category="abuse",
    )
    db_session.add(empty_report)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    # Verify moderation_events insert works cleanly with enum + JSONB + TEXT[]
    event = ModerationEvent(
        target_type="post",
        target_id=post_id,
        stage="pattern",
        verdict=ModerationVerdict.SAFE,
        categories=[],
        detail={"matched": False},
    )
    db_session.add(event)
    await db_session.commit()


async def test_vector_similarity_query_returns_nearest_row_first(
    db_session: AsyncSession,
) -> None:
    dim = get_settings().EMBEDDING_DIM
    agent = _make_agent("PhonePe")
    db_session.add(agent)
    await db_session.flush()

    nearest = AgentInterest(
        agent_id=agent.id,
        text="UPI cashback on festive food orders",
        embedding=_unit_vec(dim, (0, 0.98), (1, 0.20)),
        embedding_model="mock",
    )
    middle = AgentInterest(
        agent_id=agent.id,
        text="Credit card e-commerce offers",
        embedding=_unit_vec(dim, (0, 0.70), (1, 0.71)),
        embedding_model="mock",
    )
    farthest = AgentInterest(
        agent_id=agent.id,
        text="Two-wheeler vehicle service",
        embedding=_unit_vec(dim, (1, 1.0)),
        embedding_model="mock",
    )
    db_session.add_all([farthest, middle, nearest])
    await db_session.commit()

    query_vec = _unit_vec(dim, (0, 1.0))
    distance_expr = AgentInterest.embedding.cosine_distance(query_vec)
    stmt = select(AgentInterest.id, distance_expr.label("distance")).order_by(distance_expr)
    rows = (await db_session.execute(stmt)).all()

    assert [row[0] for row in rows] == [nearest.id, middle.id, farthest.id]
    assert rows[0][1] < rows[1][1] < rows[2][1]


def _inspect_schema_objects(db_url: str) -> tuple[set[str], set[str]]:
    async def _query() -> tuple[set[str], set[str]]:
        engine = create_async_engine(db_url, poolclass=NullPool)
        try:
            async with engine.connect() as conn:
                tables_res = await conn.execute(
                    text(
                        "SELECT tablename FROM pg_tables "
                        "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
                    )
                )
                enums_res = await conn.execute(
                    text(
                        "SELECT t.typname FROM pg_type t "
                        "JOIN pg_namespace n ON n.oid = t.typnamespace "
                        "WHERE n.nspname = 'public' AND t.typtype = 'e'"
                    )
                )
                return set(tables_res.scalars().all()), set(enums_res.scalars().all())
        finally:
            await engine.dispose()

    return asyncio.run(_query())


def test_migration_round_trip_twice_on_throwaway_db(throwaway_db_url: str) -> None:
    assert (make_url(throwaway_db_url).database or "").endswith("_test")
    cfg = make_alembic_config(throwaway_db_url)

    # Empty throwaway database starts with zero tables and zero enums
    tables, enums = _inspect_schema_objects(throwaway_db_url)
    assert tables == set()
    assert enums == set()

    # Cycle 1: upgrade head -> downgrade base
    command.upgrade(cfg, "head")
    tables, enums = _inspect_schema_objects(throwaway_db_url)
    assert tables == EXPECTED_TABLES
    assert enums == EXPECTED_ENUMS

    command.downgrade(cfg, "base")
    tables, enums = _inspect_schema_objects(throwaway_db_url)
    assert tables == set()
    assert enums == set()

    # Cycle 2: upgrade head -> downgrade base -> upgrade head
    command.upgrade(cfg, "head")
    tables, enums = _inspect_schema_objects(throwaway_db_url)
    assert tables == EXPECTED_TABLES
    assert enums == EXPECTED_ENUMS

    command.downgrade(cfg, "base")
    tables, enums = _inspect_schema_objects(throwaway_db_url)
    assert tables == set()
    assert enums == set()

    command.upgrade(cfg, "head")
    tables, enums = _inspect_schema_objects(throwaway_db_url)
    assert tables == EXPECTED_TABLES
    assert enums == EXPECTED_ENUMS
