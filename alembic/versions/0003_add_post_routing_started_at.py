"""Add nullable routing_started_at column to posts table.

Revision ID: 0003_add_post_routing_started_at
Revises: 0002_add_post_retracted_at
Create Date: 2026-12-12 00:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003_add_post_routing_started_at"
down_revision: str | Sequence[str] | None = "0002_add_post_retracted_at"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add posts.routing_started_at so sweeper can recover posts stuck in ROUTING."""
    op.add_column(
        "posts",
        sa.Column("routing_started_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    """Drop posts.routing_started_at."""
    op.drop_column("posts", "routing_started_at")
