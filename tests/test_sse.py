import json

import pytest
from httpx import ASGITransport, AsyncClient

from src.agent.tactical_graph import build_tactical_graph
from src.api.main import app, get_db_session
from src.db.repository import ingest_event_idempotent


@pytest.mark.asyncio
async def test_stream(throwaway_session_factory, monkeypatch):
    monkeypatch.delenv('FOUNDRY_PROJECT_ENDPOINT', raising=False)
    match_id = "test_rag_sse_8658"

    async def override_get_db():
        async with throwaway_session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        async with throwaway_session_factory() as s:
            await ingest_event_idempotent(
                s,
                {
                    "event_id": "evt_rag_1",
                    "match_id": match_id,
                    "event_type": "GOAL",
                    "team_name": "Croatia",
                    "player_name": "Luka Modrić",
                    "match_clock_sec": 45.0,
                    "start_x": 112.0,
                    "start_y": 40.0,
                },
                home_team="Croatia",
                away_team="France",
            )

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/healthz")
            assert health.status_code == 200
            assert health.json()["status"] == "healthy"

            async with client.stream("GET", f"/api/v1/matches/{match_id}/stream") as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                lines = [line async for line in resp.aiter_lines() if line.startswith("data: ")]

        events = [json.loads(line.removeprefix("data: ")) for line in lines]
        facts_event = next(e for e in events if e["type"] == "facts")
        full_text = "".join(e["content"] for e in events if e["type"] == "token")

        assert facts_event["data"]["scoreline"] == "Croatia 1-0 France"
        assert facts_event["data"]["verified_event_count"] == 1
        assert "Croatia 1-0 France" in full_text
        assert "Luka Modrić" in full_text
        assert events[-1]["type"] == "done"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_ordering(throwaway_session_factory):
    match_id = "test_ordering_8658"

    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_late_002",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Croatia",
                "player_name": "Mario Mandžukić",
                "match_clock_sec": 60.0,
                "start_x": 115.0,
                "start_y": 40.0,
            },
            home_team="Croatia",
            away_team="France",
        )
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_early_001",
                "match_id": match_id,
                "event_type": "PASS",
                "team_name": "Croatia",
                "player_name": "Luka Modrić",
                "match_clock_sec": 15.0,
                "start_x": 55.0,
                "start_y": 40.0,
            },
            home_team="Croatia",
            away_team="France",
        )

    async with throwaway_session_factory() as s:
        graph = build_tactical_graph(s)
        state = await graph.ainvoke({"match_id": match_id, "question": "Summarize sequence"})

    clocks = [e["match_clock_sec"] for e in state["recent_events"]]
    assert clocks == [15.0, 60.0]
    assert "Mario Mandžukić" in state["verdict_text"]

@pytest.mark.asyncio
async def test_api_state(throwaway_session_factory):
    from src.agent.tactical_graph import generate_and_persist_tactical_brief

    match_id = "test_api_state_full"
    events = [
        {
            "event_id": "st_1",
            "match_id": match_id,
            "event_type": "PASS",
            "team_name": "Arsenal",
            "player_name": "Declan Rice",
            "match_clock_sec": 10.0,
            "start_x": 55.0,
            "start_y": 40.0,
        },
        {
            "event_id": "st_2",
            "match_id": match_id,
            "event_type": "SHOT",
            "team_name": "Arsenal",
            "player_name": "Bukayo Saka",
            "outcome": "Saved",
            "match_clock_sec": 25.0,
            "start_x": 108.0,
            "start_y": 38.0,
        },
        {
            "event_id": "st_3",
            "match_id": match_id,
            "event_type": "GOAL",
            "team_name": "Arsenal",
            "player_name": "Kai Havertz",
            "outcome": "Goal",
            "match_clock_sec": 30.0,
            "start_x": 114.0,
            "start_y": 40.0,
        },
        {
            "event_id": "st_4",
            "match_id": match_id,
            "event_type": "FOUL",
            "team_name": "Chelsea",
            "player_name": "Moises Caicedo",
            "match_clock_sec": 45.0,
            "start_x": 65.0,
            "start_y": 42.0,
        },
    ]

    async with throwaway_session_factory() as s:
        for ev in events:
            await ingest_event_idempotent(s, ev, home_team="Arsenal", away_team="Chelsea")
        await generate_and_persist_tactical_brief(s, match_id=match_id)

    async def override_get_db():
        async with throwaway_session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = override_get_db
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/state", params={"match_id": match_id})
            assert resp.status_code == 200
            data = resp.json()

        assert data["score"] == {"Arsenal": 1, "Chelsea": 0}
        assert data["possession_pct"] == {"Arsenal": 75, "Chelsea": 25}
        assert data["stats"]["Arsenal"] == {
            "possession_events": 3,
            "passes": 1,
            "shots": 1,
            "shots_on_target": 1,
            "corners": 0,
            "fouls": 0,
        }
        assert data["stats"]["Chelsea"] == {
            "possession_events": 1,
            "passes": 0,
            "shots": 0,
            "shots_on_target": 0,
            "corners": 0,
            "fouls": 1,
        }
        assert "Arsenal 1-0 Chelsea" in data["latest_verdict"]
        assert "final-third entries" in data["latest_debate"]["attack"]
        assert "territory split" in data["latest_debate"]["defense"]
    finally:
        app.dependency_overrides.clear()
