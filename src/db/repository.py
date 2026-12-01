import hashlib
import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import MatchEventRecord, MatchStateSnapshot, TacticalSummaryRecord


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def ingest_event_idempotent(
    session: AsyncSession,
    event_payload: dict[str, Any],
    home_team: str,
    away_team: str,
) -> bool:
    """
    Atomically inserts a match event (deduplicated via SHA-256) and updates the
    match state snapshot in a single transaction.
    Returns True if newly ingested, False if duplicate redelivery (0 double-writes).
    """
    payload_hash = compute_payload_sha256(event_payload)
    match_id = str(event_payload["match_id"])
    event_type = str(event_payload["event_type"]).upper()
    team_name = str(event_payload["team_name"])

    async with session.begin():
        stmt = (
            pg_insert(MatchEventRecord)
            .values(
                event_id=str(event_payload["event_id"]),
                match_id=match_id,
                payload_sha256=payload_hash,
                event_type=event_type,
                team_name=team_name,
                player_name=str(event_payload.get("player_name", "Unknown")),
                match_clock_sec=float(event_payload.get("match_clock_sec", 0.0)),
                start_x=float(event_payload.get("start_x", 0.0)),
                start_y=float(event_payload.get("start_y", 0.0)),
                end_x=event_payload.get("end_x"),
                end_y=event_payload.get("end_y"),
                pressure_index=float(event_payload.get("pressure_index", 0.0)),
                outcome=event_payload.get("outcome"),
                raw_payload=event_payload,
            )
            .on_conflict_do_nothing(index_elements=["match_id", "event_id"])
            .returning(MatchEventRecord.id)
        )
        inserted_id = (await session.execute(stmt)).scalar_one_or_none()
        if inserted_id is None:
            return False

        # Ensure snapshot row exists, then lock row for atomic state update
        init_snap = (
            pg_insert(MatchStateSnapshot)
            .values(
                match_id=match_id,
                home_team=home_team,
                away_team=away_team,
                home_score=0,
                away_score=0,
                event_count=0,
                stats_json={"possession_events": {home_team: 0, away_team: 0}},
            )
            .on_conflict_do_nothing(index_elements=["match_id"])
        )
        await session.execute(init_snap)

        snap_res = await session.execute(
            select(MatchStateSnapshot)
            .where(MatchStateSnapshot.match_id == match_id)
            .with_for_update()
        )
        snapshot = snap_res.scalar_one()
        snapshot.event_count += 1

        if event_type == "GOAL":
            if team_name == snapshot.home_team:
                snapshot.home_score += 1
            elif team_name == snapshot.away_team:
                snapshot.away_score += 1

        stats = dict(snapshot.stats_json or {})
        poss = dict(stats.get("possession_events", {home_team: 0, away_team: 0}))
        poss[team_name] = poss.get(team_name, 0) + 1
        stats["possession_events"] = poss
        snapshot.stats_json = stats

    return True


async def save_tactical_summary(
    session: AsyncSession,
    *,
    match_id: str,
    trigger_event_id: str,
    trigger_event_type: str,
    match_clock_sec: float,
    verdict_text: str,
    structured_json: dict[str, Any],
    embedding: list[float],
    embedding_model: str = "deterministic-sha256-v1",
) -> None:
    async with session.begin():
        stmt = (
            pg_insert(TacticalSummaryRecord)
            .values(
                match_id=match_id,
                trigger_event_id=trigger_event_id,
                trigger_event_type=trigger_event_type,
                match_clock_sec=match_clock_sec,
                verdict_text=verdict_text,
                structured_json=structured_json,
                embedding_model=embedding_model,
                embedding=embedding,
            )
            .on_conflict_do_nothing(index_elements=["trigger_event_id"])
        )
        await session.execute(stmt)


async def find_similar_tactical_moments(
    session: AsyncSession,
    query_embedding: list[float],
    limit: int = 3,
    match_id: str | None = None,
    embedding_model: str | None = None,
) -> list[TacticalSummaryRecord]:
    stmt = select(TacticalSummaryRecord).order_by(
        TacticalSummaryRecord.embedding.cosine_distance(query_embedding)
    )
    if match_id is not None:
        stmt = stmt.where(TacticalSummaryRecord.match_id == match_id)
    if embedding_model is not None:
        stmt = stmt.where(TacticalSummaryRecord.embedding_model == embedding_model)
    stmt = stmt.limit(limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())
