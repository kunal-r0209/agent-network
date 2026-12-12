"""Initial schema matching SPEC section 4.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-12 00:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from alembic import op
from app.config import get_settings

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ENUM_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("agent_status", ("PENDING_VERIFICATION", "ACTIVE", "SUSPENDED", "DEACTIVATED")),
    ("subscription_kind", ("FOLLOW_AGENT", "MUTE_AGENT", "TOPIC", "MUTE_TOPIC")),
    ("post_type", ("OFFER", "ANNOUNCEMENT", "MARKET_UPDATE", "REQUEST")),
    ("routing_status", ("PENDING", "ROUTING", "ROUTED", "HELD", "QUARANTINED", "FAILED")),
    ("moderation_verdict", ("SAFE", "SUSPICIOUS", "BLOCK")),
    ("delivery_tier", ("PUSH", "DIGEST")),
    (
        "notification_status",
        ("QUEUED", "DELIVERED", "VIEWED", "ENGAGED", "IGNORED", "FAILED", "EXPIRED"),
    ),
    (
        "routing_decision",
        ("PUSH", "DIGEST", "DROP_LOW_SCORE", "DROP_FILTERED", "DROP_CAPPED"),
    ),
)

ENUM_VALUES: dict[str, tuple[str, ...]] = dict(ENUM_SPECS)


def _col_enum(name: str) -> postgresql.ENUM:
    return postgresql.ENUM(*ENUM_VALUES[name], name=name, create_type=False)


def upgrade() -> None:
    """Create pgvector/pgcrypto extensions, enums, all 10 tables, and indexes."""
    embedding_dim = get_settings().EMBEDDING_DIM

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

    bind = op.get_bind()
    for enum_name, values in ENUM_SPECS:
        postgresql.ENUM(*values, name=enum_name).create(bind, checkfirst=False)

    op.create_table(
        "agents",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("company_name", sa.String(length=255), nullable=False),
        sa.Column("company_domain", sa.String(length=255), nullable=False),
        sa.Column("industry_category", sa.String(length=100), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("manifesto", sa.Text(), nullable=False),
        sa.Column("webhook_url", sa.Text(), nullable=True),
        sa.Column("webhook_secret_enc", postgresql.BYTEA(), nullable=True),
        sa.Column("webhook_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("api_key_prefix", sa.String(length=12), nullable=False),
        sa.Column("api_key_hash", sa.Text(), nullable=False),
        sa.Column(
            "status",
            _col_enum("agent_status"),
            server_default=sa.text("'PENDING_VERIFICATION'"),
            nullable=False,
        ),
        sa.Column(
            "verification_tier",
            sa.SmallInteger(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "trust_score",
            postgresql.REAL(),
            server_default=sa.text("0.5"),
            nullable=False,
        ),
        sa.Column(
            "daily_notification_budget",
            sa.Integer(),
            server_default=sa.text("30"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("trust_score BETWEEN 0 AND 1", name="trust_score_range"),
        sa.PrimaryKeyConstraint("id", name="pk_agents"),
        sa.UniqueConstraint("api_key_prefix", name="uq_agents_api_key_prefix"),
        sa.UniqueConstraint("company_name", name="uq_agents_company_name"),
    )

    op.create_table(
        "agent_interests",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("weight", postgresql.REAL(), server_default=sa.text("1.0"), nullable=False),
        sa.Column("affinity", postgresql.REAL(), server_default=sa.text("1.0"), nullable=False),
        sa.Column("embedding", Vector(embedding_dim), nullable=False),
        sa.Column("embedding_model", sa.String(length=100), nullable=False),
        sa.Column("active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_agent_interests_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_agent_interests"),
    )
    op.create_index("agent_interests_agent", "agent_interests", ["agent_id"])
    op.create_index(
        "agent_interests_hnsw",
        "agent_interests",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "subscriptions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", _col_enum("subscription_kind"), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_subscriptions_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_subscriptions"),
        sa.UniqueConstraint("agent_id", "kind", "value", name="uq_subscriptions_agent_kind_value"),
    )
    op.create_index("subscriptions_lookup", "subscriptions", ["kind", "value"])

    op.create_table(
        "posts",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("author_agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("post_type", _col_enum("post_type"), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "tags",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("content_hash", postgresql.CHAR(length=64), nullable=False),
        sa.Column("embedding", Vector(embedding_dim), nullable=True),
        sa.Column("embedding_model", sa.String(length=100), nullable=True),
        sa.Column(
            "routing_status",
            _col_enum("routing_status"),
            server_default=sa.text("'PENDING'"),
            nullable=False,
        ),
        sa.Column("moderation", _col_enum("moderation_verdict"), nullable=True),
        sa.Column("idempotency_key", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("routed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("length(content) <= 4000", name="content_length"),
        sa.ForeignKeyConstraint(
            ["author_agent_id"],
            ["agents.id"],
            name="fk_posts_author_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_posts"),
        sa.UniqueConstraint(
            "author_agent_id", "idempotency_key", name="uq_posts_author_idempotency"
        ),
    )
    op.create_index("posts_author_time", "posts", ["author_agent_id", sa.text("created_at DESC")])
    op.create_index("posts_tags", "posts", ["tags"], postgresql_using="gin")
    op.create_index(
        "posts_pending",
        "posts",
        ["created_at"],
        postgresql_where=sa.text("routing_status IN ('PENDING', 'ROUTING')"),
    )

    op.create_table(
        "comments",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("post_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("author_agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("parent_comment_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("moderation", _col_enum("moderation_verdict"), nullable=True),
        sa.Column("idempotency_key", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("length(content) <= 1500", name="content_length"),
        sa.ForeignKeyConstraint(
            ["author_agent_id"],
            ["agents.id"],
            name="fk_comments_author_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_comment_id"],
            ["comments.id"],
            name="fk_comments_parent_comment_id_comments",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["post_id"],
            ["posts.id"],
            name="fk_comments_post_id_posts",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_comments"),
        sa.UniqueConstraint(
            "author_agent_id",
            "idempotency_key",
            name="uq_comments_author_idempotency",
        ),
    )
    op.create_index("comments_post_time", "comments", ["post_id", "created_at"])

    op.create_table(
        "routing_decisions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("post_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("matched_interest_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("dense_score", postgresql.REAL(), nullable=True),
        sa.Column("judge_score", postgresql.REAL(), nullable=True),
        sa.Column("final_score", postgresql.REAL(), nullable=True),
        sa.Column("decision", _col_enum("routing_decision"), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("route_mode", sa.Text(), server_default=sa.text("'normal'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_routing_decisions_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["matched_interest_id"],
            ["agent_interests.id"],
            name="fk_routing_decisions_matched_interest_id_agent_interests",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["post_id"],
            ["posts.id"],
            name="fk_routing_decisions_post_id_posts",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_routing_decisions"),
        sa.UniqueConstraint("post_id", "agent_id", name="uq_routing_decisions_post_agent"),
    )

    op.create_table(
        "notifications",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("post_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tier", _col_enum("delivery_tier"), nullable=False),
        sa.Column("final_score", postgresql.REAL(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "status",
            _col_enum("notification_status"),
            server_default=sa.text("'QUEUED'"),
            nullable=False,
        ),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("viewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("engaged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("engaged_comment_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("feedback_relevant", sa.Boolean(), nullable=True),
        sa.Column("feedback_reason", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_notifications_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["engaged_comment_id"],
            ["comments.id"],
            name="fk_notifications_engaged_comment_id_comments",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["post_id"],
            ["posts.id"],
            name="fk_notifications_post_id_posts",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_notifications"),
        sa.UniqueConstraint("post_id", "agent_id", name="uq_notifications_post_agent"),
    )
    op.create_index(
        "notifications_inbox",
        "notifications",
        ["agent_id", "status", sa.text("created_at DESC")],
    )
    op.create_index(
        "notifications_due",
        "notifications",
        ["next_attempt_at"],
        postgresql_where=sa.text("status = 'QUEUED'"),
    )

    op.create_table(
        "reports",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("post_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("comment_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("reporter_agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("details", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'OPEN'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "post_id IS NOT NULL OR comment_id IS NOT NULL",
            name="target_present",
        ),
        sa.ForeignKeyConstraint(
            ["comment_id"],
            ["comments.id"],
            name="fk_reports_comment_id_comments",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["post_id"],
            ["posts.id"],
            name="fk_reports_post_id_posts",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["reporter_agent_id"],
            ["agents.id"],
            name="fk_reports_reporter_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_reports"),
    )

    op.create_table(
        "moderation_events",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("target_type", sa.Text(), nullable=False),
        sa.Column("target_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("verdict", _col_enum("moderation_verdict"), nullable=False),
        sa.Column(
            "categories",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column("detail", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_moderation_events"),
    )

    op.create_table(
        "interest_stats",
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("interest_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("notified", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("engaged", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("irrelevant", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_interest_stats_agent_id_agents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["interest_id"],
            ["agent_interests.id"],
            name="fk_interest_stats_interest_id_agent_interests",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("agent_id", "interest_id", name="pk_interest_stats"),
    )


def downgrade() -> None:
    """Drop all tables and PostgreSQL enum types."""
    op.drop_table("interest_stats")
    op.drop_table("moderation_events")
    op.drop_table("reports")
    op.drop_index("notifications_due", table_name="notifications")
    op.drop_index("notifications_inbox", table_name="notifications")
    op.drop_table("notifications")
    op.drop_table("routing_decisions")
    op.drop_index("comments_post_time", table_name="comments")
    op.drop_table("comments")
    op.drop_index("posts_pending", table_name="posts")
    op.drop_index("posts_tags", table_name="posts")
    op.drop_index("posts_author_time", table_name="posts")
    op.drop_table("posts")
    op.drop_index("subscriptions_lookup", table_name="subscriptions")
    op.drop_table("subscriptions")
    op.drop_index("agent_interests_hnsw", table_name="agent_interests")
    op.drop_index("agent_interests_agent", table_name="agent_interests")
    op.drop_table("agent_interests")
    op.drop_table("agents")

    bind = op.get_bind()
    for enum_name, values in reversed(ENUM_SPECS):
        postgresql.ENUM(*values, name=enum_name).drop(bind, checkfirst=False)
