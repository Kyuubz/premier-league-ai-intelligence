"""add embedding_model to tactical_summaries

Revision ID: f3a9c81b2d40
Revises: ed7f539dc09e
Create Date: 2026-12-01 22:25:00.000000
"""
from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "f3a9c81b2d40"
down_revision = "ed7f539dc09e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("TRUNCATE TABLE tactical_summaries")
    op.add_column(
        "tactical_summaries",
        sa.Column(
            "embedding_model",
            sa.String(length=128),
            nullable=False,
            server_default="deterministic-sha256-v1",
        ),
    )


def downgrade() -> None:
    op.drop_column("tactical_summaries", "embedding_model")