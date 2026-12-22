import asyncio
import pytest
from sqlalchemy import func, select

from src.agent.llm_seam import TacticalBriefing
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.db.repository import (
    find_similar_tactical_moments,
    ingest_event_idempotent,
    save_tactical_summary,
)


@pytest.mark.asyncio
async def test_vector_search(throwaway_session_factory):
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

@pytest.mark.asyncio
async def test_stats_counters(throwaway_session_factory):
    match_id = "test_stats_counters_match"
    events = [
        {"event_id": "s1", "match_id": match_id, "event_type": "PASS", "team_name": "Arsenal", "player_name": "Rice"},
        {"event_id": "s2", "match_id": match_id, "event_type": "SHOT", "team_name": "Arsenal", "player_name": "Saka", "outcome": "Saved"},
        {"event_id": "s3", "match_id": match_id, "event_type": "SHOT", "team_name": "Arsenal", "player_name": "Havertz", "outcome": "Off Target"},
        {"event_id": "s4", "match_id": match_id, "event_type": "CORNER", "team_name": "Arsenal", "player_name": "Odegaard"},
        {"event_id": "s5", "match_id": match_id, "event_type": "FOUL", "team_name": "Chelsea", "player_name": "Caicedo"},
    ]
    async with throwaway_session_factory() as s:
        for ev in events:
            assert await ingest_event_idempotent(s, ev, "Arsenal", "Chelsea") is True

    async with throwaway_session_factory() as s:
        snap = (
            await s.execute(select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id))
        ).scalar_one()

    assert snap.stats_json["Arsenal"] == {
        "possession_events": 4,
        "passes": 1,
        "shots": 2,
        "shots_on_target": 1,
        "corners": 1,
        "fouls": 0,
    }
    assert snap.stats_json["Chelsea"] == {
        "possession_events": 1,
        "passes": 0,
        "shots": 0,
        "shots_on_target": 0,
        "corners": 0,
        "fouls": 1,
    }


@pytest.mark.asyncio
async def test_shared_event_ids(throwaway_session_factory):
    from src.db.models import TacticalSummaryRecord

    shared_event_id = "evt_shared_001"
    match_a = "match_alpha_001"
    match_b = "match_beta_002"

    async with throwaway_session_factory() as s:
        assert (
            await ingest_event_idempotent(
                s,
                {
                    "event_id": shared_event_id,
                    "match_id": match_a,
                    "event_type": "GOAL",
                    "team_name": "Arsenal",
                    "player_name": "Bukayo Saka",
                    "match_clock_sec": 120.0,
                    "start_x": 110.0,
                    "start_y": 38.0,
                },
                "Arsenal",
                "Chelsea",
            )
            is True
        )
        assert (
            await ingest_event_idempotent(
                s,
                {
                    "event_id": shared_event_id,
                    "match_id": match_b,
                    "event_type": "GOAL",
                    "team_name": "Liverpool",
                    "player_name": "Mohamed Salah",
                    "match_clock_sec": 120.0,
                    "start_x": 112.0,
                    "start_y": 42.0,
                },
                "Liverpool",
                "Everton",
            )
            is True
        )

        await save_tactical_summary(
            s,
            match_id=match_a,
            trigger_event_id=shared_event_id,
            trigger_event_type="GOAL",
            match_clock_sec=120.0,
            verdict_text="Arsenal opener",
            structured_json={"scoreline": "Arsenal 1-0 Chelsea"},
            embedding=[0.1] * 1536,
        )
        await save_tactical_summary(
            s,
            match_id=match_b,
            trigger_event_id=shared_event_id,
            trigger_event_type="GOAL",
            match_clock_sec=120.0,
            verdict_text="Liverpool opener",
            structured_json={"scoreline": "Liverpool 1-0 Everton"},
            embedding=[0.2] * 1536,
        )
        # Duplicate within same match must still be ignored
        await save_tactical_summary(
            s,
            match_id=match_a,
            trigger_event_id=shared_event_id,
            trigger_event_type="GOAL",
            match_clock_sec=120.0,
            verdict_text="Duplicate Arsenal opener",
            structured_json={"scoreline": "Arsenal 1-0 Chelsea"},
            embedding=[0.1] * 1536,
        )

    async with throwaway_session_factory() as s:
        rows = (
            await s.execute(
                select(TacticalSummaryRecord)
                .where(TacticalSummaryRecord.trigger_event_id == shared_event_id)
                .order_by(TacticalSummaryRecord.match_id)
            )
        ).scalars().all()

    assert len(rows) == 2
    assert [r.match_id for r in rows] == [match_a, match_b]
    assert [r.verdict_text for r in rows] == ["Arsenal opener", "Liverpool opener"]

@pytest.mark.asyncio
async def test_concurrent_duplicates_apply_once(throwaway_session_factory):
    match_id = "test_concurrent_dup_match"
    payload = {
        "event_id": "evt-1",
        "match_id": match_id,
        "event_type": "GOAL",
        "team_name": "Chelsea",
        "player_name": "Cole Palmer",
        "match_clock_sec": 300.0,
        "start_x": 112.0,
        "start_y": 40.0,
    }

    async def ingest():
        async with throwaway_session_factory() as s:
            return await ingest_event_idempotent(s, payload, home_team="Chelsea", away_team="Arsenal")

    results = await asyncio.gather(*(ingest() for _ in range(10)))
    assert results.count(True) == 1
    assert results.count(False) == 9

    async with throwaway_session_factory() as s:
        event_count = (
            await s.execute(
                select(func.count()).select_from(MatchEventRecord).where(
                    MatchEventRecord.match_id == match_id
                )
            )
        ).scalar_one()
        snap = (
            await s.execute(
                select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
            )
        ).scalar_one()

    assert event_count == 1
    assert snap.event_count == 1
    assert snap.home_score == 1
    assert snap.away_score == 0


@pytest.mark.asyncio
async def test_facts_version_rejects_briefing_after_concurrent_event(throwaway_session_factory):
    match_id = "test_facts_version_race"

    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "facts-race-1",
                "match_id": match_id,
                "event_type": "PASS",
                "team_name": "Chelsea",
                "player_name": "Cole Palmer",
                "match_clock_sec": 100.0,
                "start_x": 50.0,
                "start_y": 40.0,
            },
            home_team="Chelsea",
            away_team="Arsenal",
        )

    class ConcurrentEventLLM:
        @property
        def model_name(self):
            return "concurrency-test"

        async def embed(self, text):
            return [0.1] * 1536

        async def synthesize(self, *, exact_facts, **kwargs):
            async with throwaway_session_factory() as s:
                await ingest_event_idempotent(
                    s,
                    {
                        "event_id": "facts-race-2",
                        "match_id": match_id,
                        "event_type": "GOAL",
                        "team_name": "Chelsea",
                        "player_name": "Cole Palmer",
                        "match_clock_sec": 200.0,
                        "start_x": 112.0,
                        "start_y": 40.0,
                    },
                    home_team="Chelsea",
                    away_team="Arsenal",
                )
            return TacticalBriefing(
                headline=exact_facts["scoreline"],
                attacker_thesis="Chelsea attack",
                defender_thesis="Arsenal defense",
                verdict_text=f"{exact_facts['scoreline']} with Chelsea possession.",
                source_mode="foundry_hybrid",
            )

    async with throwaway_session_factory() as s:
        result = await generate_and_persist_tactical_brief(
            s,
            match_id=match_id,
            llm=ConcurrentEventLLM(),
        )

    assert result["structured_json"]["facts_version"] == 1
    async with throwaway_session_factory() as s:
        snap = (
            await s.execute(
                select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
            )
        ).scalar_one()

    assert snap.event_count == 2
    assert "latest_briefing" not in (snap.stats_json or {})

def test_resolve_database_url_requires_env_unless_dev(monkeypatch):
    from src.db.session import _DEV_DATABASE_URL, resolve_database_url

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        resolve_database_url()

    monkeypatch.setenv("APP_ENV", "dev")
    assert resolve_database_url() == _DEV_DATABASE_URL

    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db:5432/prod_db")
    assert resolve_database_url() == "postgresql+asyncpg://user:pass@db:5432/prod_db"


def test_compute_event_share_consistent_rounding():
    from src.db.repository import compute_event_share

    assert compute_event_share(0, 0) == (50.0, 50.0)
    assert compute_event_share(3, 1) == (75.0, 25.0)
    assert compute_event_share(2, 1) == (66.7, 33.3)
