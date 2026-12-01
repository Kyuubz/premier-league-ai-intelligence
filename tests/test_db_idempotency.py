import pytest
from sqlalchemy import func, select

from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.db.repository import (
    find_similar_tactical_moments,
    ingest_event_idempotent,
    save_tactical_summary,
)


@pytest.mark.asyncio
async def test_sha256_idempotent_ingestion_and_pgvector_search(throwaway_session_factory):
    test_match_id = "test_match_8658_idempotency"
    sample_goal = {
        "event_id": "evt_goal_001",
        "match_id": test_match_id,
        "event_type": "GOAL",
        "team_name": "Croatia",
        "player_name": "Ante Rebić",
        "match_clock_sec": 73.0,
        "start_x": 120.0,
        "start_y": 43.7,
        "pressure_index": 0.42,
    }

    async with throwaway_session_factory() as s:
        first_inserted = await ingest_event_idempotent(s, sample_goal, "Croatia", "France")
    assert first_inserted is True

    async with throwaway_session_factory() as s:
        duplicate_inserted = await ingest_event_idempotent(s, sample_goal, "Croatia", "France")
    assert duplicate_inserted is False

    mutated_redelivery = {**sample_goal, "pressure_index": 0.99}
    async with throwaway_session_factory() as s:
        mutated_inserted = await ingest_event_idempotent(s, mutated_redelivery, "Croatia", "France")
    assert mutated_inserted is False

    async with throwaway_session_factory() as s:
        count = (
            await s.execute(
                select(func.count()).select_from(MatchEventRecord).where(
                    MatchEventRecord.match_id == test_match_id
                )
            )
        ).scalar_one()
        snap = (
            await s.execute(
                select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == test_match_id)
            )
        ).scalar_one()

    assert count == 1
    assert snap.event_count == 1
    assert snap.home_score == 1
    assert snap.away_score == 0

    vec_a = [0.1] * 1536
    vec_b = [-0.1] * 1536
    async with throwaway_session_factory() as s:
        await save_tactical_summary(
            s,
            match_id=test_match_id,
            trigger_event_id="evt_goal_001",
            trigger_event_type="GOAL",
            match_clock_sec=73.0,
            verdict_text="Croatia capitalized on central box space.",
            structured_json={"momentum_leader": "Croatia"},
            embedding=vec_a,
        )
        await save_tactical_summary(
            s,
            match_id=test_match_id,
            trigger_event_id="evt_foul_002",
            trigger_event_type="FOUL",
            match_clock_sec=90.0,
            verdict_text="France tactical foul stopped counter.",
            structured_json={"momentum_leader": "France"},
            embedding=vec_b,
        )

    async with throwaway_session_factory() as s:
        matches = await find_similar_tactical_moments(s, vec_a, limit=1, match_id=test_match_id)
    assert len(matches) == 1
    assert matches[0].trigger_event_id == "evt_goal_001"