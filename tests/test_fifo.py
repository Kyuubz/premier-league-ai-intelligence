import json
from collections import deque

import pytest
from sqlalchemy import select

from scripts.replay_dlq import replay_dead_letters
from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.messaging.consumer import BrokerMessage, MatchSessionWorker


class InMemorySessionBroker:
    """In-memory FIFO session queue + Dead-Letter Queue for testing."""

    def __init__(self) -> None:
        self.active_queue: deque[BrokerMessage] = deque()
        self.dlq: deque[BrokerMessage] = deque()
        self.completed_ids: list[str] = []

    def send(self, msg: BrokerMessage) -> None:
        self.active_queue.append(msg)

    async def receive_messages(self, max_message_count: int, max_wait_time: float) -> list[BrokerMessage]:
        batch: list[BrokerMessage] = []
        while self.active_queue and len(batch) < max_message_count:
            batch.append(self.active_queue.popleft())
        return batch

    async def complete_message(self, message: BrokerMessage) -> None:
        self.completed_ids.append(message.message_id)

    async def dead_letter_message(
        self, message: BrokerMessage, reason: str, error_description: str
    ) -> None:
        message.dead_letter_reason = reason
        message.dead_letter_description = error_description
        self.dlq.append(message)

    async def abandon_message(self, message: BrokerMessage) -> None:
        message.delivery_count += 1
        self.active_queue.appendleft(message)


class _FlakySessionFactory:
    """Simulates a transient DB outage on the first N calls, then delegates to real factory."""

    def __init__(self, real_factory, fail_times: int = 1) -> None:
        self._real_factory = real_factory
        self._remaining_failures = fail_times

    def __call__(self):
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise ConnectionError("Simulated transient PostgreSQL timeout")
        return self._real_factory()


class _FailingCompleteBroker(InMemorySessionBroker):
    async def complete_message(self, message: BrokerMessage) -> None:
        raise RuntimeError("simulated broker settlement failure")


@pytest.mark.asyncio
async def test_dlq_replay(throwaway_session_factory):
    match_id = "test_sb_fifo_8658"

    broker = InMemorySessionBroker()
    broker.send(
        BrokerMessage(
            message_id="msg_1",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_sb_1",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Croatia",
                    "player_name": "Luka Modrić",
                    "match_clock_sec": 12.0,
                    "start_x": 55.0,
                    "start_y": 40.0,
                }
            ),
        )
    )
    broker.send(
        BrokerMessage(
            message_id="msg_poison",
            session_id=match_id,
            body="{corrupt-json-payload",
        )
    )
    broker.send(
        BrokerMessage(
            message_id="msg_2",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_sb_2",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Croatia",
                    "player_name": "Ivan Perišić",
                    "match_clock_sec": 28.0,
                    "start_x": 118.0,
                    "start_y": 38.0,
                }
            ),
        )
    )

    worker = MatchSessionWorker(throwaway_session_factory, home_team="Croatia", away_team="France")
    summary = await worker.drain_session(broker, batch_size=10)

    assert summary == {"completed": 2, "dead_lettered": 1, "abandoned": 0}
    assert len(broker.dlq) == 1
    assert broker.dlq[0].dead_letter_reason == "PoisonPillValidationError"

    dlq_snapshot = list(broker.dlq)
    dlq_snapshot[0].body = json.dumps(
        {
            "event_id": "evt_sb_replayed",
            "match_id": match_id,
            "timestamp": "2026-12-01T15:00:00+00:00",
            "event_type": "SHOT",
            "team_name": "France",
            "player_name": "Kylian Mbappé",
            "match_clock_sec": 35.0,
            "start_x": 105.0,
            "start_y": 41.0,
        }
    )

    async def republish(m: BrokerMessage) -> None:
        broker.send(m)

    async def complete_dlq(m: BrokerMessage) -> None:
        broker.dlq.remove(m)

    replayed_count = await replay_dead_letters(
        dlq_snapshot,
        republish_fn=republish,
        complete_dlq_fn=complete_dlq,
        reason_filter="PoisonPillValidationError",
    )
    assert replayed_count == 1
    assert len(broker.dlq) == 0

    replay_summary = await worker.drain_session(broker, batch_size=10)
    assert replay_summary == {"completed": 1, "dead_lettered": 0, "abandoned": 0}

    async with throwaway_session_factory() as s:
        snap = (
            await s.execute(select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id))
        ).scalar_one()
    assert snap.event_count == 3
    assert snap.home_score == 1


@pytest.mark.asyncio
async def test_missing_team_names_are_dead_lettered(throwaway_session_factory):
    broker = InMemorySessionBroker()
    match_id = "test_missing_team_names"
    broker.send(
        BrokerMessage(
            message_id="msg_missing_team",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_missing_team",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Croatia",
                    "player_name": "Luka Modrić",
                    "start_x": 55.0,
                    "start_y": 40.0,
                }
            ),
        )
    )
    worker = MatchSessionWorker(
        throwaway_session_factory,
        home_team=None,
        away_team=None,
    )

    summary = await worker.drain_session(broker, batch_size=1)

    assert summary == {"completed": 0, "dead_lettered": 1, "abandoned": 0}
    assert len(broker.dlq) == 1
    assert broker.dlq[0].dead_letter_reason == "PoisonPillValidationError"
    assert "home_team and away_team are required" in broker.dlq[0].dead_letter_description


@pytest.mark.asyncio
async def test_complete_failure_after_commit_returns_abandoned(throwaway_session_factory):
    match_id = "test_complete_failure"
    broker = _FailingCompleteBroker()
    broker.send(
        BrokerMessage(
            message_id="msg_complete_failure",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_complete_failure",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Croatia",
                    "player_name": "Luka Modrić",
                    "start_x": 55.0,
                    "start_y": 40.0,
                }
            ),
        )
    )
    worker = MatchSessionWorker(
        throwaway_session_factory,
        home_team="Croatia",
        away_team="France",
    )

    summary = await worker.drain_session(broker, batch_size=1)

    assert summary == {"completed": 0, "dead_lettered": 0, "abandoned": 1}


@pytest.mark.asyncio
async def test_fifo_halt(throwaway_session_factory):
    match_id = "test_sb_abandon_fifo"
    broker = InMemorySessionBroker()

    msg_1 = BrokerMessage(
        message_id="msg_fifo_1",
        session_id=match_id,
        body=json.dumps(
            {
                "event_id": "evt_1",
                "match_id": match_id,
                "timestamp": "2026-12-01T15:00:00+00:00",
                "event_type": "PASS",
                "team_name": "Croatia",
                "player_name": "Luka Modrić",
                "match_clock_sec": 10.0,
                "start_x": 50.0,
                "start_y": 40.0,
            }
        ),
    )
    msg_2 = BrokerMessage(
        message_id="msg_fifo_2",
        session_id=match_id,
        body=json.dumps(
            {
                "event_id": "evt_2",
                "match_id": match_id,
                "timestamp": "2026-12-01T15:00:00+00:00",
                "event_type": "GOAL",
                "team_name": "Croatia",
                "player_name": "Ante Rebić",
                "match_clock_sec": 20.0,
                "start_x": 115.0,
                "start_y": 40.0,
            }
        ),
    )
    broker.send(msg_1)
    broker.send(msg_2)

    flaky_factory = _FlakySessionFactory(throwaway_session_factory, fail_times=1)
    worker = MatchSessionWorker(flaky_factory, home_team="Croatia", away_team="France")

    first_pass = await worker.drain_session(broker, batch_size=1)
    assert first_pass == {"completed": 0, "dead_lettered": 0, "abandoned": 1}
    assert msg_1.delivery_count == 2
    assert broker.completed_ids == []

    second_pass = await worker.drain_session(broker, batch_size=10)
    assert second_pass == {"completed": 2, "dead_lettered": 0, "abandoned": 0}
    assert broker.completed_ids == ["msg_fifo_1", "msg_fifo_2"]
    await worker.drain_summary_tasks()

    async with throwaway_session_factory() as s:
        rows = (
            await s.execute(
                select(MatchEventRecord)
                .where(MatchEventRecord.match_id == match_id)
                .order_by(MatchEventRecord.id)
            )
        ).scalars().all()
    assert [r.event_id for r in rows] == ["evt_1", "evt_2"]