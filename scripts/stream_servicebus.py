from __future__ import annotations

import argparse
import asyncio
import os
from collections import deque

from dotenv import load_dotenv

from scripts.generator import generate_synthetic_stream
from src.db.session import AsyncSessionLocal
from src.messaging.consumer import BrokerMessage, MatchSessionWorker
from src.messaging.servicebus_adapter import publish_match_event
from src.schemas.events import MatchEvent

load_dotenv()


class LocalSessionBroker:
    """In-memory FIFO session queue + DLQ for zero-Azure local demos."""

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


async def stream_events(
    *,
    match_id: int = 8650,
    num_events: int = 40,
    speed_multiplier: float = 8.0,
    local: bool = False,
    session_factory=AsyncSessionLocal,
) -> dict[str, int]:
    raw_events = generate_synthetic_stream(num_events=num_events, match_id=match_id, save_json=True)
    validated_events = [MatchEvent.model_validate(raw) for raw in raw_events]

    if local:
        broker = LocalSessionBroker()
        for evt in validated_events:
            broker.send(
                BrokerMessage(
                    message_id=evt.event_id,
                    session_id=evt.match_id,
                    body=evt.model_dump_json(),
                )
            )
        worker = MatchSessionWorker(
            session_factory,
            home_team=validated_events[0].home_team,
            away_team=validated_events[0].away_team,
        )
        try:
            summary = await worker.drain_session(broker, batch_size=len(validated_events) + 5)
        finally:
            await worker.drain_summary_tasks()
        print(f"[LOCAL] Drained {len(validated_events)} events for SYNTH-{match_id}: {summary}")
        return summary

    conn_str = os.getenv("AZURE_SERVICEBUS_CONNECTION_STRING", "")
    if not conn_str or "your-namespace" in conn_str:
        raise ValueError(
            "AZURE_SERVICEBUS_CONNECTION_STRING is not configured. Pass --local for offline execution."
        )

    published = 0
    for evt in validated_events:
        if evt.time_delta_sec > 0 and speed_multiplier > 0:
            await asyncio.sleep(min(evt.time_delta_sec / speed_multiplier, 1.0))
        await publish_match_event(
            event_json=evt.model_dump_json(),
            match_id=evt.match_id,
            event_id=evt.event_id,
        )
        published += 1
    print(f"[AZURE] Published {published} FIFO session events for SYNTH-{match_id}.")
    return {"published": published}


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish or locally drain synthetic match events.")
    parser.add_argument("--match-id", type=int, default=8650)
    parser.add_argument("--num-events", type=int, default=40)
    parser.add_argument("--speed", type=float, default=8.0)
    parser.add_argument("--local", action="store_true", help="Drain through in-memory broker into Postgres")
    args = parser.parse_args()
    asyncio.run(
        stream_events(
            match_id=args.match_id,
            num_events=args.num_events,
            speed_multiplier=args.speed,
            local=args.local,
        )
    )


if __name__ == "__main__":
    main()