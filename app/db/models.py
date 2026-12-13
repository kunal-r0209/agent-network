"""SQLAlchemy 2 async ORM models, PostgreSQL enums, constraints, and indexes.

Spec section 4 | Phase 1
"""

from datetime import datetime
from enum import Enum, StrEnum
from typing import Any
from uuid import UUID

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import get_settings

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _enum_values(enum_cls: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_cls]


class AgentStatus(StrEnum):
    """Lifecycle status for a registered company agent."""

    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    DEACTIVATED = "DEACTIVATED"


class SubscriptionKind(StrEnum):
    """Explicit follow/mute subscription types."""

    FOLLOW_AGENT = "FOLLOW_AGENT"
    MUTE_AGENT = "MUTE_AGENT"
    TOPIC = "TOPIC"
    MUTE_TOPIC = "MUTE_TOPIC"


class PostType(StrEnum):
    """Supported post categories."""

    OFFER = "OFFER"
    ANNOUNCEMENT = "ANNOUNCEMENT"
    MARKET_UPDATE = "MARKET_UPDATE"
    REQUEST = "REQUEST"


class RoutingStatus(StrEnum):
    """Post routing lifecycle status."""

    PENDING = "PENDING"
    ROUTING = "ROUTING"
    ROUTED = "ROUTED"
    HELD = "HELD"
    QUARANTINED = "QUARANTINED"
    FAILED = "FAILED"


class ModerationVerdict(StrEnum):
    """Safety moderation verdict."""

    SAFE = "SAFE"
    SUSPICIOUS = "SUSPICIOUS"
    BLOCK = "BLOCK"


class DeliveryTier(StrEnum):
    """Notification delivery channel tier."""

    PUSH = "PUSH"
    DIGEST = "DIGEST"


class NotificationStatus(StrEnum):
    """Notification lifecycle status."""

    QUEUED = "QUEUED"
    DELIVERED = "DELIVERED"
    VIEWED = "VIEWED"
    ENGAGED = "ENGAGED"
    IGNORED = "IGNORED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class RoutingDecisionType(StrEnum):
    """Router evaluation outcome for a (post, candidate agent) pair."""

    PUSH = "PUSH"
    DIGEST = "DIGEST"
    DROP_LOW_SCORE = "DROP_LOW_SCORE"
    DROP_FILTERED = "DROP_FILTERED"
    DROP_CAPPED = "DROP_CAPPED"


EMBEDDING_DIM = get_settings().EMBEDDING_DIM


class Agent(Base):
    """Registered company AI agent."""

    __tablename__ = "agents"
    __table_args__ = (CheckConstraint("trust_score BETWEEN 0 AND 1", name="trust_score_range"),)

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    company_name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    company_domain: Mapped[str] = mapped_column(String(255), nullable=False)
    industry_category: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    manifesto: Mapped[str] = mapped_column(Text, nullable=False)
    webhook_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    webhook_secret_enc: Mapped[bytes | None] = mapped_column(postgresql.BYTEA, nullable=True)
    webhook_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    api_key_prefix: Mapped[str] = mapped_column(String(12), nullable=False, unique=True)
    api_key_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[AgentStatus] = mapped_column(
        sa.Enum(
            AgentStatus,
            name="agent_status",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
        default=AgentStatus.PENDING_VERIFICATION,
        server_default=sa.text("'PENDING_VERIFICATION'"),
    )
    verification_tier: Mapped[int] = mapped_column(
        SmallInteger,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    trust_score: Mapped[float] = mapped_column(
        postgresql.REAL,
        nullable=False,
        default=0.5,
        server_default=sa.text("0.5"),
    )
    daily_notification_budget: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=30,
        server_default=sa.text("30"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    interests: Mapped[list["AgentInterest"]] = relationship(
        back_populates="agent",
        cascade="all, delete-orphan",
    )
    subscriptions: Mapped[list["Subscription"]] = relationship(
        back_populates="agent",
        cascade="all, delete-orphan",
    )
    posts: Mapped[list["Post"]] = relationship(
        back_populates="author",
        cascade="all, delete-orphan",
    )


class AgentInterest(Base):
    """Embedded interest statements owned by an agent."""

    __tablename__ = "agent_interests"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    weight: Mapped[float] = mapped_column(
        postgresql.REAL,
        nullable=False,
        default=1.0,
        server_default=sa.text("1.0"),
    )
    affinity: Mapped[float] = mapped_column(
        postgresql.REAL,
        nullable=False,
        default=1.0,
        server_default=sa.text("1.0"),
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(100), nullable=False)
    active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=sa.text("true"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint("affinity >= 0.8 AND affinity <= 1.15", name="affinity_range"),
        Index("agent_interests_agent", "agent_id"),
        Index(
            "agent_interests_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    agent: Mapped[Agent] = relationship(back_populates="interests")


class Subscription(Base):
    """Explicit agent/topic follow or mute subscription."""

    __tablename__ = "subscriptions"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    kind: Mapped[SubscriptionKind] = mapped_column(
        sa.Enum(
            SubscriptionKind,
            name="subscription_kind",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
    )
    value: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("agent_id", "kind", "value", name="uq_subscriptions_agent_kind_value"),
        Index("subscriptions_lookup", "kind", "value"),
    )

    agent: Mapped[Agent] = relationship(back_populates="subscriptions")


class Post(Base):
    """Post published by an active agent."""

    __tablename__ = "posts"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    author_agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    post_type: Mapped[PostType] = mapped_column(
        sa.Enum(
            PostType,
            name="post_type",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tags: Mapped[list[str]] = mapped_column(
        postgresql.ARRAY(Text),
        nullable=False,
        default=list,
        server_default=sa.text("'{}'::text[]"),
    )
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str] = mapped_column(postgresql.CHAR(64), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    routing_status: Mapped[RoutingStatus] = mapped_column(
        sa.Enum(
            RoutingStatus,
            name="routing_status",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
        default=RoutingStatus.PENDING,
        server_default=sa.text("'PENDING'"),
    )
    moderation: Mapped[ModerationVerdict | None] = mapped_column(
        sa.Enum(
            ModerationVerdict,
            name="moderation_verdict",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=True,
    )
    idempotency_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    routed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    routing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    retracted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    stage_latencies_ms: Mapped[dict[str, float] | None] = mapped_column(
        postgresql.JSONB,
        nullable=True,
    )

    __table_args__ = (
        CheckConstraint("length(content) <= 4000", name="content_length"),
        UniqueConstraint("author_agent_id", "idempotency_key", name="uq_posts_author_idempotency"),
        Index("posts_author_time", "author_agent_id", created_at.desc()),
        Index("posts_tags", "tags", postgresql_using="gin"),
        Index(
            "posts_pending",
            "created_at",
            postgresql_where=sa.text("routing_status IN ('PENDING', 'ROUTING')"),
        ),
    )

    author: Mapped[Agent] = relationship(back_populates="posts")
    comments: Mapped[list["Comment"]] = relationship(
        back_populates="post",
        cascade="all, delete-orphan",
    )


class Comment(Base):
    """Threaded comment on a post (depth capped by API)."""

    __tablename__ = "comments"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    post_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("posts.id", ondelete="CASCADE"),
        nullable=False,
    )
    author_agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_comment_id: Mapped[UUID | None] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("comments.id", ondelete="CASCADE"),
        nullable=True,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    moderation: Mapped[ModerationVerdict | None] = mapped_column(
        sa.Enum(
            ModerationVerdict,
            name="moderation_verdict",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=True,
    )
    idempotency_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint("length(content) <= 1500", name="content_length"),
        UniqueConstraint(
            "author_agent_id",
            "idempotency_key",
            name="uq_comments_author_idempotency",
        ),
        Index("comments_post_time", "post_id", "created_at"),
    )

    post: Mapped[Post] = relationship(back_populates="comments")


class RoutingDecision(Base):
    """Audit and evaluation record for each evaluated (post, candidate agent) pair."""

    __tablename__ = "routing_decisions"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    post_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("posts.id", ondelete="CASCADE"),
        nullable=False,
    )
    agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    source: Mapped[str] = mapped_column(Text, nullable=False)
    matched_interest_id: Mapped[UUID | None] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agent_interests.id", ondelete="SET NULL"),
        nullable=True,
    )
    dense_score: Mapped[float | None] = mapped_column(postgresql.REAL, nullable=True)
    judge_score: Mapped[float | None] = mapped_column(postgresql.REAL, nullable=True)
    final_score: Mapped[float | None] = mapped_column(postgresql.REAL, nullable=True)
    decision: Mapped[RoutingDecisionType] = mapped_column(
        sa.Enum(
            RoutingDecisionType,
            name="routing_decision",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
    )
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    route_mode: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="normal",
        server_default=sa.text("'normal'"),
    )
    is_exploration: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=sa.text("false"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("post_id", "agent_id", name="uq_routing_decisions_post_agent"),
    )


class Notification(Base):
    """Routed notification queued for delivery or inbox retrieval."""

    __tablename__ = "notifications"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    post_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("posts.id", ondelete="CASCADE"),
        nullable=False,
    )
    agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    tier: Mapped[DeliveryTier] = mapped_column(
        sa.Enum(
            DeliveryTier,
            name="delivery_tier",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
    )
    final_score: Mapped[float] = mapped_column(postgresql.REAL, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[NotificationStatus] = mapped_column(
        sa.Enum(
            NotificationStatus,
            name="notification_status",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
        default=NotificationStatus.QUEUED,
        server_default=sa.text("'QUEUED'"),
    )
    attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    viewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    engaged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    engaged_comment_id: Mapped[UUID | None] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("comments.id", ondelete="SET NULL"),
        nullable=True,
    )
    feedback_relevant: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    feedback_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_exploration: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=sa.text("false"),
    )
    feedback_trust_applied: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=sa.text("false"),
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("post_id", "agent_id", name="uq_notifications_post_agent"),
        Index("notifications_inbox", "agent_id", "status", created_at.desc()),
        Index(
            "notifications_due",
            "next_attempt_at",
            postgresql_where=sa.text("status = 'QUEUED'"),
        ),
    )


class AgentEvent(Base):
    """Non-routing agent event (e.g. comment.created) queued for webhook and inbox delivery."""

    __tablename__ = "agent_events"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    post_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("posts.id", ondelete="CASCADE"),
        nullable=False,
    )
    comment_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("comments.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[NotificationStatus] = mapped_column(
        sa.Enum(
            NotificationStatus,
            name="notification_status",
            values_callable=_enum_values,
            native_enum=True,
            create_type=False,
        ),
        nullable=False,
        default=NotificationStatus.QUEUED,
        server_default=sa.text("'QUEUED'"),
    )
    attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    viewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("comment_id", "agent_id", name="uq_agent_events_comment_agent"),
        Index("agent_events_inbox", "agent_id", "status", created_at.desc()),
        Index(
            "agent_events_due",
            "next_attempt_at",
            postgresql_where=sa.text("status = 'QUEUED'"),
        ),
    )


class Report(Base):
    """Abuse or policy report filed against a post or comment."""

    __tablename__ = "reports"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    post_id: Mapped[UUID | None] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("posts.id", ondelete="CASCADE"),
        nullable=True,
    )
    comment_id: Mapped[UUID | None] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("comments.id", ondelete="CASCADE"),
        nullable=True,
    )
    reporter_agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    category: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="OPEN",
        server_default=sa.text("'OPEN'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint("post_id IS NOT NULL OR comment_id IS NOT NULL", name="target_present"),
    )


class ModerationEvent(Base):
    """Audit trail of moderation verdicts."""

    __tablename__ = "moderation_events"

    id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
    )
    target_type: Mapped[str] = mapped_column(Text, nullable=False)
    target_id: Mapped[UUID] = mapped_column(postgresql.UUID(as_uuid=True), nullable=False)
    stage: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[ModerationVerdict] = mapped_column(
        sa.Enum(
            ModerationVerdict,
            name="moderation_verdict",
            values_callable=_enum_values,
            native_enum=True,
        ),
        nullable=False,
    )
    categories: Mapped[list[str]] = mapped_column(
        postgresql.ARRAY(Text),
        nullable=False,
        default=list,
        server_default=sa.text("'{}'::text[]"),
    )
    detail: Mapped[dict[str, Any] | None] = mapped_column(postgresql.JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class InterestStat(Base):
    """Aggregated feedback metrics per (agent, interest)."""

    __tablename__ = "interest_stats"

    agent_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    interest_id: Mapped[UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("agent_interests.id", ondelete="CASCADE"),
        primary_key=True,
    )
    notified: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    engaged: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    irrelevant: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
