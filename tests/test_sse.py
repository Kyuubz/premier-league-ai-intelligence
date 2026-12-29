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
        assert "Verified Scoreline: Croatia 1-0 France." in full_text
        assert "Tactical Analysis:" in full_text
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
        assert data["event_share_pct"] == {"Arsenal": 75, "Chelsea": 25}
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
        assert data["briefing_event_count"] == data["current_event_count"]
        assert data["is_stale"] is False
        assert data["generated_at"] is not None
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_stream_guards_worker_cache_and_rate_limit(throwaway_session_factory, monkeypatch):
    from unittest.mock import AsyncMock, patch

    from src.api.main import reset_stream_guards
    from src.db.repository import persist_latest_briefing

    reset_stream_guards()
    monkeypatch.setenv("STREAM_RATE_LIMIT_PER_MIN", "3")
    monkeypatch.setenv("STREAM_CACHE_TTL_SEC", "60")

    match_id = "test_stream_guard_match"
    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_guard_1",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Arsenal",
                "player_name": "Bukayo Saka",
                "match_clock_sec": 12.0,
                "start_x": 110.0,
                "start_y": 40.0,
            },
            home_team="Arsenal",
            away_team="Chelsea",
        )
        await persist_latest_briefing(
            s,
            match_id=match_id,
            briefing_payload={
                "verdict_text": "Worker precomputed Arsenal 1-0 Chelsea summary.",
                "debate": {"attack": "Overload", "defense": "Compact"},
                "source_mode": "foundry_hybrid",
            },
            verified_event_count=1,
        )

    async def override_get_db():
        async with throwaway_session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = override_get_db
    try:
        transport = ASGITransport(app=app)
        with patch(
            "src.api.main.generate_and_persist_tactical_brief",
            new_callable=AsyncMock,
        ) as mock_gen:
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Default question serves worker-persisted briefing with zero LLM calls
                def _sse_text(raw: str) -> str:
                    evs = [json.loads(ln.removeprefix("data: ")) for ln in raw.splitlines() if ln.startswith("data: ")]
                    return "".join(e["content"] for e in evs if e["type"] == "token")

                r1 = await client.get(f"/api/v1/matches/{match_id}/stream")
                assert r1.status_code == 200
                assert "Worker precomputed Arsenal 1-0 Chelsea summary." in _sse_text(r1.text)
                assert mock_gen.await_count == 0

                # 2. Custom question runs once and is served from TTL cache on repeat
                mock_gen.return_value = {
                    "verdict_text": "Custom cached tactical answer.",
                    "structured_json": {"scoreline": "Arsenal 1-0 Chelsea"},
                }
                r2 = await client.get(
                    f"/api/v1/matches/{match_id}/stream",
                    params={"question": "How is the right flank performing?"},
                )
                assert r2.status_code == 200
                assert "Custom cached tactical answer." in _sse_text(r2.text)
                assert mock_gen.await_count == 1

                r3 = await client.get(
                    f"/api/v1/matches/{match_id}/stream",
                    params={"question": "How is the right flank performing?"},
                )
                assert r3.status_code == 200
                assert "Custom cached tactical answer." in _sse_text(r3.text)
                assert mock_gen.await_count == 1

                # 3. Fourth request within 60s window hits 429 rate limit
                r4 = await client.get(f"/api/v1/matches/{match_id}/stream")
                assert r4.status_code == 429
                assert "Retry-After" in r4.headers
                # 4. Spoofing leftmost X-Forwarded-For cannot bypass the rightmost proxy IP bucket
                r_spoof1 = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "10.0.0.1, 203.0.113.9"})
                assert r_spoof1.status_code == 200
                r_spoof2 = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "10.0.0.2, 203.0.113.9"})
                assert r_spoof2.status_code == 200
                r_spoof3 = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "10.0.0.3, 203.0.113.9"})
                assert r_spoof3.status_code == 200
                r_spoof4 = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "10.0.0.4, 203.0.113.9"})
                assert r_spoof4.status_code == 429
                # 5. Question exceeding max_length=200 is rejected with 422
                r_long = await client.get(f"/api/v1/matches/{match_id}/stream", params={"question": "x" * 201})
                assert r_long.status_code == 422
                # 6. X-API-Key enforced when STREAM_API_KEY is configured
                monkeypatch.setenv("STREAM_API_KEY", "secret-tactical-key")
                r_no_key = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "198.51.100.1"})
                assert r_no_key.status_code == 401
                r_bad_key = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "198.51.100.1", "X-API-Key": "wrong"})
                assert r_bad_key.status_code == 401
                r_ok_key = await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "198.51.100.1", "X-API-Key": "secret-tactical-key"})
                assert r_ok_key.status_code == 200
                # 7. Expired rate-limit buckets are pruned and dict size is capped
                from src.api.main import _RATE_LIMIT_BUCKETS, _RATE_LIMIT_MAX_BUCKETS
                from collections import deque
                _RATE_LIMIT_BUCKETS["stale-ip"] = deque([0.0])
                for i in range(_RATE_LIMIT_MAX_BUCKETS + 10):
                    _RATE_LIMIT_BUCKETS[f"192.0.2.{i}"] = deque([9e12])
                await client.get(f"/api/v1/matches/{match_id}/stream", headers={"X-Forwarded-For": "198.51.100.2", "X-API-Key": "secret-tactical-key"})
                assert "stale-ip" not in _RATE_LIMIT_BUCKETS
                assert len(_RATE_LIMIT_BUCKETS) <= _RATE_LIMIT_MAX_BUCKETS
    finally:
        app.dependency_overrides.clear()
        reset_stream_guards()


@pytest.mark.asyncio
async def test_stream_custom_question_uncached_no_tx_conflict(
    throwaway_session_factory, monkeypatch
):
    from src.api.main import reset_stream_guards

    reset_stream_guards()
    monkeypatch.delenv("FOUNDRY_PROJECT_ENDPOINT", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("STREAM_API_KEY", raising=False)
    monkeypatch.setenv("STREAM_RATE_LIMIT_PER_MIN", "0")

    match_id = "test_uncached_custom_q_tx"
    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_tx_1",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Arsenal",
                "player_name": "Bukayo Saka",
                "match_clock_sec": 300.0,
                "start_x": 110.0,
                "start_y": 38.0,
            },
            home_team="Arsenal",
            away_team="Chelsea",
        )

    async def override_get_db():
        async with throwaway_session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = override_get_db
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "GET",
                f"/api/v1/matches/{match_id}/stream",
                params={"question": "How dangerous was Arsenal on the right wing?"},
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                lines = [line async for line in resp.aiter_lines() if line.startswith("data: ")]
                events = [json.loads(line.removeprefix("data: ")) for line in lines]

        facts_event = next(e for e in events if e["type"] == "facts")
        full_text = "".join(e["content"] for e in events if e["type"] == "token")
        assert facts_event["data"]["scoreline"] == "Arsenal 1-0 Chelsea"
        assert "Arsenal 1-0 Chelsea" in full_text
        assert events[-1]["type"] == "done"
    finally:
        app.dependency_overrides.clear()
        reset_stream_guards()
