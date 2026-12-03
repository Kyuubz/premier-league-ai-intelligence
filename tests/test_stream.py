import pytest
from sqlalchemy import select

import scripts.stream_servicebus as stream_mod
from src.db.models import MatchStateSnapshot
from src.schemas.events import MatchEvent


@pytest.mark.asyncio
async def test_local(throwaway_session_factory, monkeypatch):
    sample_events = [
        {
            "event_id": "1",
            "match_id": "SYNTH-7777",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "event_type": "KICK_OFF",
            "team_name": "Croatia",
            "player_name": "Luka Modrić",
            "match_clock_sec": 0.0,
            "time_delta_sec": 0.0,
            "start_x": 60.0,
            "start_y": 40.0,
            "pressure_index": 20.0,
            "home_team": "Croatia",
            "away_team": "France",
        },
        {
            "event_id": "2",
            "match_id": "SYNTH-7777",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "event_type": "GOAL",
            "team_name": "Croatia",
            "player_name": "Ante Rebić",
            "match_clock_sec": 12.5,
            "time_delta_sec": 12.5,
            "start_x": 118.0,
            "start_y": 40.0,
            "pressure_index": 15.0,
            "home_team": "Croatia",
            "away_team": "France",
        },
    ]
    monkeypatch.setattr(stream_mod, "generate_synthetic_stream", lambda **kwargs: sample_events)

    summary = await stream_mod.stream_events(
        match_id=7777,
        num_events=2,
        local=True,
        session_factory=throwaway_session_factory,
    )
    assert summary == {"completed": 2, "dead_lettered": 0, "abandoned": 0}

    async with throwaway_session_factory() as s:
        snap = (
            await s.execute(select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == "SYNTH-7777"))
        ).scalar_one()
    assert snap.home_score == 1
    assert snap.away_score == 0
    assert snap.event_count == 2


@pytest.mark.asyncio
async def test_azure(monkeypatch):
    published: list[tuple[str, str, str]] = []

    async def fake_publish(event_json: str, match_id: str, event_id: str) -> None:
        MatchEvent.model_validate_json(event_json)
        published.append((match_id, event_id, event_json))

    monkeypatch.setenv("AZURE_SERVICEBUS_CONNECTION_STRING", "Endpoint=sb://real.servicebus.windows.net/;SharedAccessKey=abc")
    monkeypatch.setattr(stream_mod, "publish_match_event", fake_publish)
    monkeypatch.setattr(
        stream_mod,
        "generate_synthetic_stream",
        lambda **kwargs: [
            {
                "event_id": "1",
                "match_id": "SYNTH-8888",
                "timestamp": "2026-12-01T15:00:00+00:00",
                "event_type": "PASS",
                "team_name": "England",
                "player_name": "Harry Kane",
                "match_clock_sec": 2.0,
                "time_delta_sec": 0.0,
                "start_x": 60.0,
                "start_y": 40.0,
                "pressure_index": 30.0,
            }
        ],
    )

    result = await stream_mod.stream_events(match_id=8888, num_events=1, speed_multiplier=0, local=False)
    assert result == {"published": 1}
    assert published[0][0] == "SYNTH-8888"
    assert published[0][1] == "1"