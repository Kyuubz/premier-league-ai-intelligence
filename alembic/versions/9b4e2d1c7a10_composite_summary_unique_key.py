"""composite unique key on tactical_summaries (match_id, trigger_event_id)

Revision ID: 9b4e2d1c7a10
Revises: f3a9c81b2d40
Create Date: 2026-12-03 21:42:00.000000
"""
from __future__ import annotations

from alembic import op

revision = "9b4e2d1c7a10"
down_revision = "f3a9c81b2d40"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint(
        "uq_tactical_summaries_trigger_event_id",
        "tactical_summaries",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_tactical_summaries_match_id_trigger_event_id",
        "tactical_summaries",
        ["match_id", "trigger_event_id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_tactical_summaries_match_id_trigger_event_id",
        "tactical_summaries",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_tactical_summaries_trigger_event_id",
        "tactical_summaries",
        ["trigger_event_id"],
    )
