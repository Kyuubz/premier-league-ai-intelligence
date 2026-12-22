import json

import pytest

from src.messaging.consumer import BrokerMessage, MatchSessionWorker
from tests.test_fifo import InMemorySessionBroker


class _UnreachableSessionFactory:
    def __call__(self):
        raise AssertionError("DB should never be touched for schema-invalid payloads")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message_id", "session_id", "mutation", "reason"),
    [
        ("msg-invalid-string", "SYNTH-8650", {"start_x": "not-a-valid-float"}, "start_x"),
        ("msg-nan", "SYNTH-8650", {"start_x": float("nan")}, "start_x"),
        ("msg-pos-infinity", "SYNTH-8650", {"start_x": float("inf")}, "start_x"),
        ("msg-neg-infinity", "SYNTH-8650", {"start_x": float("-inf")}, "start_x"),
        ("msg-missing-timestamp", "SYNTH-8650", {"timestamp": None}, "timestamp"),
        ("msg-missing-team", "SYNTH-8650", {"team_name": None}, "team_name"),
        ("msg-session-mismatch", "OTHER-SESSION", {}, "session mismatch"),
    ],
)
async def test_schema_and_session_validation_dlq(
    message_id,
    session_id,
    mutation,
    reason,
):
    payload = {
        "event_id": f"evt-{message_id}",
        "match_id": "SYNTH-8650",
        "timestamp": "2026-12-01T15:00:00+00:00",
        "event_type": "PASS",
        "team_name": "Croatia",
        "player_name": "Luka Modrić",
        "match_clock_sec": 12.0,
        "start_x": 60.0,
        "start_y": 40.0,
    }
    payload.update(mutation)
    if reason == "timestamp" and mutation.get("timestamp") is None:
        payload.pop("timestamp")
    if reason == "team_name" and mutation.get("team_name") is None:
        payload.pop("team_name")

    broker = InMemorySessionBroker()
    broker.send(
        BrokerMessage(
            message_id=message_id,
            session_id=session_id,
            body=json.dumps(payload),
        )
    )

    worker = MatchSessionWorker(_UnreachableSessionFactory())
    summary = await worker.drain_session(broker, batch_size=5)

    assert summary == {"completed": 0, "dead_lettered": 1, "abandoned": 0}
    assert len(broker.dlq) == 1
    assert broker.dlq[0].message_id == message_id
    assert broker.dlq[0].dead_letter_reason == "PoisonPillValidationError"
    description = broker.dlq[0].dead_letter_description or ""
    if reason == "session mismatch":
        assert "Session mismatch" in description
    else:
        assert reason in description