import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from azure.servicebus import NEXT_AVAILABLE_SESSION
from sqlalchemy import select

from src.db.models import MatchStateSnapshot
from src.messaging.servicebus_adapter import (
    StructuredJsonFormatter,
    run_worker_loop,
)


class _FakeLockRenewer:
    def __init__(self) -> None:
        self.registered: list[tuple[object, object, int]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def register(self, receiver, renewable, max_lock_renewal_duration: int = 300) -> None:
        self.registered.append((receiver, renewable, max_lock_renewal_duration))


class _FakeRawServiceBusMessage:
    def __init__(self, message_id: str, session_id: str, body_text: str) -> None:
        self.message_id = message_id
        self.session_id = session_id
        self.body = [body_text.encode("utf-8")]
        self.delivery_count = 1
        self.application_properties = {}


class _FakeSessionReceiver:
    def __init__(self, messages: list[_FakeRawServiceBusMessage], stop_event: asyncio.Event) -> None:
        self._messages = list(messages)
        self._stop_event = stop_event
        self.session = SimpleNamespace(session_id="SYNTH-9001")
        self.completed: list[str] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def receive_messages(self, max_message_count: int, max_wait_time: float):
        batch = self._messages[:max_message_count]
        self._messages = self._messages[max_message_count:]
        self._stop_event.set()
        return batch

    async def complete_message(self, raw_msg) -> None:
        self.completed.append(raw_msg.message_id)

    async def dead_letter_message(self, raw_msg, reason: str, error_description: str) -> None:
        pass

    async def abandon_message(self, raw_msg) -> None:
        pass


class _FakeServiceBusClient:
    def __init__(self, receiver: _FakeSessionReceiver) -> None:
        self.receiver = receiver
        self.requested_session_ids: list[object] = []

    def get_queue_receiver(self, queue_name: str, session_id: object, max_wait_time: float):
        self.requested_session_ids.append(session_id)
        return self.receiver


def test_json_log_formatter():
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="tactical.worker",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Drained session",
        args=(),
        exc_info=None,
    )
    record.session_id = "SYNTH-9001"
    record.completed = 3
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["session_id"] == "SYNTH-9001"
    assert parsed["completed"] == 3


@pytest.mark.asyncio
async def test_worker_loop_next_session_shutdown(throwaway_session_factory):
    stop_event = asyncio.Event()
    renewer = _FakeLockRenewer()
    raw_msg = _FakeRawServiceBusMessage(
        message_id="1",
        session_id="SYNTH-9001",
        body_text=json.dumps(
            {
                "event_id": "1",
                "match_id": "SYNTH-9001",
                "event_type": "GOAL",
                "team_name": "Spain",
                "player_name": "Lamine Yamal",
                "match_clock_sec": 55.0,
                "start_x": 110.0,
                "start_y": 35.0,
                "home_team": "Spain",
                "away_team": "Germany",
            }
        ),
    )
    fake_rx = _FakeSessionReceiver([raw_msg], stop_event=stop_event)
    fake_client = _FakeServiceBusClient(fake_rx)

    await run_worker_loop(
        stop_event,
        client=fake_client,
        session_factory=throwaway_session_factory,
        queue_name="match-events-fifo",
        max_wait_time=0.1,
        lock_renewer_factory=lambda: renewer,
    )

    assert fake_client.requested_session_ids == [NEXT_AVAILABLE_SESSION]
    assert len(renewer.registered) == 2
    assert fake_rx.completed == ["1"]

    async with throwaway_session_factory() as s:
        snap = (
            await s.execute(select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == "SYNTH-9001"))
        ).scalar_one()
    assert snap.home_score == 1
    assert snap.away_score == 0