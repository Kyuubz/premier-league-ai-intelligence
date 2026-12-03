import json

import httpx
import pytest
from sqlalchemy import select

from src.api.main import app, get_db_session
from src.db.models import TacticalSummaryRecord
from src.messaging.consumer import BrokerMessage, MatchSessionWorker
from tests.test_fifo import InMemorySessionBroker
from tests.test_worker import _StubFoundryLLM


@pytest.mark.asyncio
async def test_e2e_smoke(throwaway_session_factory):
    match_id = "smoke_arsenal_chelsea"
    broker = InMemorySessionBroker()
    worker = MatchSessionWorker(
        throwaway_session_factory,
        home_team="Arsenal",
        away_team="Chelsea",
        llm=_StubFoundryLLM(),
    )

    broker.send(
        BrokerMessage(
            message_id="smoke_1",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "smoke_evt_1",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Arsenal",
                    "player_name": "Bukayo Saka",
                    "match_clock_sec": 600.0,
                    "start_x": 110.0,
                    "start_y": 38.0,
                }
            ),
        )
    )
    counts = await worker.drain_session(broker, batch_size=5, wait_time=0.1)
    assert counts["completed"] == 1
    await worker.drain_summary_tasks()

    async with throwaway_session_factory() as s:
        summaries = (
            await s.execute(
                select(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == match_id)
            )
        ).scalars().all()
        assert len(summaries) == 1
        assert summaries[0].trigger_event_type == "GOAL"

    async def _override_session():
        async with throwaway_session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_session
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(
                f"/api/v1/matches/{match_id}/stream",
                params={"question": "Summarize the match scoreline and tactical momentum."},
            )
            assert resp.status_code == 200
            assert "1-0" in resp.text
            assert "Arsenal" in resp.text
    finally:
        app.dependency_overrides.clear()