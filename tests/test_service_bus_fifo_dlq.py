import json
from collections import deque

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from scripts.replay_dlq import replay_dead_letters
from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.db.session import DATABASE_URL
from src.messaging.consumer import BrokerMessage, MatchSessionWorker


class InMemorySessionBroker:
    """In-memory FIFO session queue + Dead-Letter Queue for deterministic testing."""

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


@pytest.mark.asyncio
async def test_fifo_session_poison_pill_dlq_and_replay():
    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    match_id = "test_sb_fifo_8658"

    try:
        async with session_factory() as s, s.begin():
            await s.execute(delete(MatchEventRecord).where(MatchEventRecord.match_id == match_id))
            await s.execute(delete(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id))

        broker = InMemorySessionBroker()
        broker.send(
            BrokerMessage(
                message_id="msg_1",
                session_id=match_id,
                body=json.dumps(
                    {
                        "event_id": "evt_sb_1",
                        "match_id": match_id,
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
        # Poison-pill malformed payload in the middle of the FIFO stream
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

        worker = MatchSessionWorker(session_factory, home_team="Croatia", away_team="France")
        summary = await worker.drain_session(broker, batch_size=10)

        assert summary == {"completed": 2, "dead_lettered": 1, "abandoned": 0}
        assert len(broker.dlq) == 1
        assert broker.dlq[0].dead_letter_reason == "PoisonPillValidationError"

        # Repair the dead-lettered payload and replay via replay_dead_letters
        dlq_snapshot = list(broker.dlq)
        dlq_snapshot[0].body = json.dumps(
            {
                "event_id": "evt_sb_replayed",
                "match_id": match_id,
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

        async with session_factory() as s:
            snap = (
                await s.execute(select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id))
            ).scalar_one()
        assert snap.event_count == 3
        assert snap.home_score == 1
    finally:
        await engine.dispose()
