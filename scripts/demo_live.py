from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import delete

from scripts.generator import generate_synthetic_stream
from scripts.stream_servicebus import LocalSessionBroker
from src.agent.foundry_client import get_tactical_llm
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.config import ensure_env_loaded
from src.db.models import MatchEventRecord, MatchStateSnapshot, TacticalSummaryRecord
from src.db.session import AsyncSessionLocal
from src.messaging.consumer import BrokerMessage, MatchSessionWorker
from src.schemas.events import MatchEvent


async def run_live_demo(match_id: int, num_events: int, delay: float, reset: bool) -> None:
    ensure_env_loaded()
    canonical_match_id = f"SYNTH-{match_id}"

    if reset:
        async with AsyncSessionLocal() as session:
            await session.execute(
                delete(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == canonical_match_id)
            )
            await session.execute(
                delete(MatchEventRecord).where(MatchEventRecord.match_id == canonical_match_id)
            )
            await session.execute(
                delete(MatchStateSnapshot).where(MatchStateSnapshot.match_id == canonical_match_id)
            )
            await session.commit()
        print(f"Cleared previous state for {canonical_match_id}")

    raw_events = generate_synthetic_stream(num_events=num_events, match_id=match_id, save_json=True)
    events = [MatchEvent.model_validate(e) for e in raw_events]
    if not events:
        return

    broker = LocalSessionBroker()
    worker = MatchSessionWorker(
        AsyncSessionLocal,
        home_team=events[0].home_team or "Home",
        away_team=events[0].away_team or "Away",
    )
    llm = get_tactical_llm()

    print(
        f"Streaming {len(events)} live events for {canonical_match_id} "
        f"({events[0].home_team} vs {events[0].away_team})..."
    )
    for i, evt in enumerate(events, start=1):
        broker.send(
            BrokerMessage(
                message_id=evt.event_id,
                session_id=evt.match_id,
                body=evt.model_dump_json(),
            )
        )
        await worker.drain_session(broker, batch_size=1)

        if evt.event_type.value in {"GOAL", "SHOT", "PENALTY"} or i % 8 == 0:
            async with AsyncSessionLocal() as session:
                await generate_and_persist_tactical_brief(
                    session,
                    match_id=evt.match_id,
                    question="Analyze current tactical momentum and scoreline",
                    llm=llm,
                )

        print(f"[{i}/{len(events)}] {evt.team_name}: {evt.event_type.value} ({evt.player_name})")
        await asyncio.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay live synthetic match telemetry into Postgres for the 3D overlay."
    )
    parser.add_argument(
        "--match-id", type=int, default=3869685, help="Valid StatsBomb match ID (e.g. 3869685, 8658, 8650)"
    )
    parser.add_argument("--num-events", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.75, help="Seconds between events")
    parser.add_argument(
        "--reset", action="store_true", help="Clear existing DB rows for this match_id before streaming"
    )
    args = parser.parse_args()
    asyncio.run(run_live_demo(args.match_id, args.num_events, args.delay, args.reset))


if __name__ == "__main__":
    main()
