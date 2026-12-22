import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from azure.servicebus import NEXT_AVAILABLE_SESSION
from sqlalchemy import select

from src.db.models import MatchStateSnapshot
from src.messaging.consumer import MatchSessionWorker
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


def test_logs():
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
async def test_shutdown(throwaway_session_factory):
    stop_event = asyncio.Event()
    renewer = _FakeLockRenewer()
    raw_msg = _FakeRawServiceBusMessage(
        message_id="1",
        session_id="SYNTH-9001",
        body_text=json.dumps(
            {
                "event_id": "1",
                "match_id": "SYNTH-9001",
                "timestamp": "2026-12-01T15:00:00+00:00",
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


@pytest.mark.asyncio
async def test_pending_summary_finishes_when_session_drained():
    worker = MatchSessionWorker(lambda: None)
    pending_finished = asyncio.Event()

    async def pending_summary():
        await asyncio.sleep(0.01)
        pending_finished.set()

    task = asyncio.create_task(pending_summary())
    worker._summary_tasks.add(task)
    task.add_done_callback(worker._summary_tasks.discard)

    await worker.drain_summary_tasks()

    assert pending_finished.is_set()

class _StubFoundryLLM:
    @property
    def model_name(self) -> str:
        return "foundry:text-embedding-3-small"

    async def embed(self, text: str) -> list[float]:
        return [0.2] * 1536

    async def synthesize(
        self,
        *,
        question: str,
        exact_facts: dict,
        similar_moments: list[dict],
        attacker_notes: str,
        defender_notes: str,
    ):
        from src.agent.llm_seam import TacticalBriefing

        return TacticalBriefing(
            headline=exact_facts["scoreline"],
            attacker_thesis="Overload created space.",
            defender_thesis="Line dropped too deep.",
            verdict_text=(
                f"{exact_facts['scoreline']} with {exact_facts['home_team']} at "
                f"{exact_facts['home_event_share_pct']:.1f}% possession."
            ),
            source_mode="foundry_hybrid",
        )


@pytest.mark.asyncio
async def test_goal_trigger(throwaway_session_factory):
    import json

    from sqlalchemy import select

    from src.db.models import TacticalSummaryRecord
    from src.messaging.consumer import BrokerMessage, MatchSessionWorker
    from tests.test_fifo import InMemorySessionBroker

    match_id = "test_worker_goal_trigger"
    broker = InMemorySessionBroker()
    worker = MatchSessionWorker(
        throwaway_session_factory,
        home_team="Arsenal",
        away_team="Chelsea",
        llm=_StubFoundryLLM(),
    )

    # Routine PASS must not trigger summary generation
    broker.send(
        BrokerMessage(
            message_id="m1",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_pass_1",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Arsenal",
                    "player_name": "Martin Odegaard",
                    "match_clock_sec": 12.0,
                    "start_x": 50.0,
                    "start_y": 40.0,
                }
            ),
        )
    )
    await worker.drain_session(broker, batch_size=5, wait_time=0.1)
    await worker.drain_summary_tasks()

    async with throwaway_session_factory() as s:
        rows = (
            await s.execute(select(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == match_id))
        ).scalars().all()
        assert len(rows) == 0

    # High-impact GOAL must trigger fresh-session summary generation
    broker.send(
        BrokerMessage(
            message_id="m2",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_goal_1",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Arsenal",
                    "player_name": "Bukayo Saka",
                    "match_clock_sec": 24.0,
                    "start_x": 112.0,
                    "start_y": 38.0,
                }
            ),
        )
    )
    await worker.drain_session(broker, batch_size=5, wait_time=0.1)
    await worker.drain_summary_tasks()

    async with throwaway_session_factory() as s:
        rows = (
            await s.execute(select(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == match_id))
        ).scalars().all()
        assert len(rows) == 1
        assert rows[0].trigger_event_type == "GOAL"
        assert rows[0].embedding_model == "foundry:text-embedding-3-small"

@pytest.mark.asyncio
async def test_red_card(throwaway_session_factory):
    from src.db.models import MatchEventRecord, TacticalSummaryRecord
    from src.messaging.consumer import BrokerMessage, MatchSessionWorker
    from tests.test_fifo import InMemorySessionBroker

    match_id = "test_worker_red_card"
    broker = InMemorySessionBroker()
    worker = MatchSessionWorker(
        throwaway_session_factory,
        home_team="Arsenal",
        away_team="Chelsea",
        llm=_StubFoundryLLM(),
    )

    broker.send(
        BrokerMessage(
            message_id="rc_1",
            session_id=match_id,
            body=json.dumps(
                {
                    "event_id": "evt_red_card_1",
                    "match_id": match_id,
                    "timestamp": "2026-12-01T15:32:10+00:00",
                    "event_type": "RED_CARD",
                    "team_name": "Chelsea",
                    "player_name": "Malo Gusto",
                    "match_clock_sec": 1930.0,
                    "start_x": 64.0,
                    "start_y": 22.0,
                }
            ),
        )
    )
    counts = await worker.drain_session(broker, batch_size=5, wait_time=0.1)
    assert counts == {"completed": 1, "dead_lettered": 0, "abandoned": 0}
    await worker.drain_summary_tasks()

    async with throwaway_session_factory() as s:
        ev = (
            await s.execute(select(MatchEventRecord).where(MatchEventRecord.match_id == match_id))
        ).scalar_one()
        assert ev.event_type == "RED_CARD"
        assert ev.player_name == "Malo Gusto"

        summaries = (
            await s.execute(select(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == match_id))
        ).scalars().all()
        assert len(summaries) == 1
        assert summaries[0].trigger_event_type == "RED_CARD"


@pytest.mark.asyncio
async def test_briefing_race(throwaway_session_factory):
    from sqlalchemy import select

    from src.db.models import MatchStateSnapshot
    from src.db.repository import ingest_event_idempotent, persist_latest_briefing

    match_id = "RACE-101"
    async with throwaway_session_factory() as s1:
        await ingest_event_idempotent(
            s1,
            {
                "event_id": "evt-1",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Arsenal",
                "player_name": "Saka",
                "match_clock_sec": 600.0,
                "start_x": 95.0,
                "start_y": 40.0,
                "outcome": "Goal",
            },
            home_team="Arsenal",
            away_team="Chelsea",
        )

    # The briefing count must match the current match state.
    async with throwaway_session_factory() as s2:
        newer_ok = await persist_latest_briefing(
            s2,
            match_id=match_id,
            briefing_payload={"verdict_text": "Arsenal 2-0 Chelsea newer brief"},
            verified_event_count=2,
        )
        assert newer_ok is False

    # Concurrent score update must not be overwritten by briefing persistence
    async with throwaway_session_factory() as s4:
        await ingest_event_idempotent(
            s4,
            {
                "event_id": "evt-2",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Arsenal",
                "player_name": "Odegaard",
                "match_clock_sec": 720.0,
                "start_x": 92.0,
                "start_y": 38.0,
                "outcome": "Goal",
            },
            home_team="Arsenal",
            away_team="Chelsea",
        )

    async with throwaway_session_factory() as s4_briefing:
        newer_ok = await persist_latest_briefing(
            s4_briefing,
            match_id=match_id,
            briefing_payload={"verdict_text": "Arsenal 2-0 Chelsea newer brief"},
            verified_event_count=2,
        )
        assert newer_ok is True

    async with throwaway_session_factory() as s3:
        stale_ok = await persist_latest_briefing(
            s3,
            match_id=match_id,
            briefing_payload={"verdict_text": "Arsenal 1-0 Chelsea stale brief"},
            verified_event_count=1,
        )
        assert stale_ok is False

    async with throwaway_session_factory() as s5:
        snap = (
            await s5.execute(select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id))
        ).scalar_one()
        assert snap.home_score == 2
        assert snap.event_count == 2
        assert snap.stats_json["latest_briefing"]["verdict_text"] == "Arsenal 2-0 Chelsea newer brief"
        assert snap.stats_json["latest_briefing"]["briefing_event_count"] == 2
        assert snap.stats_json["latest_briefing"]["generated_at"]
