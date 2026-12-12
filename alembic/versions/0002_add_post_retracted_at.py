"""Add nullable retracted_at column to posts table.

Revision ID: 0002_add_post_retracted_at
Revises: 0001_initial_schema
Create Date: 2026-12-12 00:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_add_post_retracted_at"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add posts.retracted_at for author post retraction while retaining notification audit rows."""
    op.add_column(
        "posts",
        sa.Column("retracted_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    """Drop posts.retracted_at."""
    op.drop_column("posts", "retracted_at")
