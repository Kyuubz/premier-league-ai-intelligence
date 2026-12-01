import json

import pytest
from httpx import ASGITransport, AsyncClient

from src.agent.tactical_graph import build_tactical_graph
from src.api.main import app, get_db_session
from src.db.repository import ingest_event_idempotent


@pytest.mark.asyncio
async def test_langgraph_hybrid_rag_and_sse_stream(throwaway_session_factory):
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
async def test_out_of_order_ingestion_reconstructs_chronological_timeline(throwaway_session_factory):
    match_id = "test_out_of_order_8658"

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