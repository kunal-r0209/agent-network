"""Add Phase 10 exploration, feedback idempotency, affinity bounds, and stage latency columns.

Revision ID: 0005_phase10_feedback_analytics
Revises: 0004_add_agent_events
Create Date: 2026-12-12 00:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0005_phase10_feedback_analytics"
down_revision: str | Sequence[str] | None = "0004_add_agent_events"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add Phase 10 schema constraints and columns."""
    op.create_check_constraint(
        "ck_agent_interests_affinity_range",
        "agent_interests",
        "affinity >= 0.8 AND affinity <= 1.15",
    )
    op.add_column(
        "posts",
        sa.Column("stage_latencies_ms", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.add_column(
        "routing_decisions",
        sa.Column(
            "is_exploration",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "notifications",
        sa.Column(
            "is_exploration",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "notifications",
        sa.Column(
            "feedback_trust_applied",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    """Revert Phase 10 schema constraints and columns."""
    op.drop_column("notifications", "feedback_trust_applied")
    op.drop_column("notifications", "is_exploration")
    op.drop_column("routing_decisions", "is_exploration")
    op.drop_column("posts", "stage_latencies_ms")
    op.drop_constraint("ck_agent_interests_affinity_range", "agent_interests", type_="check")
