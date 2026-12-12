"""Add agent_events table for comment.created webhook and pull-inbox delivery.

Revision ID: 0004_add_agent_events
Revises: 0003_add_post_routing_started_at
Create Date: 2026-12-12 00:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0004_add_agent_events"
down_revision: str | Sequence[str] | None = "0003_add_post_routing_started_at"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NOTIFICATION_STATUS_ENUM = postgresql.ENUM(
    "QUEUED",
    "DELIVERED",
    "VIEWED",
    "ENGAGED",
    "IGNORED",
    "FAILED",
    "EXPIRED",
    name="notification_status",
    create_type=False,
)


def upgrade() -> None:
    """Create agent_events table with unique constraint and inbox/due indexes."""
    op.create_table(
        "agent_events",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("post_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("comment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "status",
            _NOTIFICATION_STATUS_ENUM,
            server_default=sa.text("'QUEUED'"),
            nullable=False,
        ),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("viewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name=op.f("fk_agent_events_agent_id_agents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["comment_id"],
            ["comments.id"],
            name=op.f("fk_agent_events_comment_id_comments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["post_id"],
            ["posts.id"],
            name=op.f("fk_agent_events_post_id_posts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agent_events")),
        sa.UniqueConstraint("comment_id", "agent_id", name="uq_agent_events_comment_agent"),
    )
    op.create_index(
        "agent_events_inbox",
        "agent_events",
        ["agent_id", "status", sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "agent_events_due",
        "agent_events",
        ["next_attempt_at"],
        unique=False,
        postgresql_where=sa.text("status = 'QUEUED'"),
    )


def downgrade() -> None:
    """Drop agent_events indexes and table."""
    op.drop_index("agent_events_due", table_name="agent_events")
    op.drop_index("agent_events_inbox", table_name="agent_events")
    op.drop_table("agent_events")
