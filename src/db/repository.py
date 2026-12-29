import hashlib
import json
from datetime import datetime, timezone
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


def compute_event_share(home_events: int, away_events: int) -> tuple[float, float]:
    """Compute (home_event_share_pct, away_event_share_pct) rounded to 1 decimal place."""
    total = home_events + away_events
    if total <= 0:
        return 50.0, 50.0
    home_pct = round(100.0 * home_events / total, 1)
    away_pct = round(100.0 - home_pct, 1)
    return home_pct, away_pct


def _empty_team_stats() -> dict[str, int]:
    return {
        "possession_events": 0,
        "passes": 0,
        "shots": 0,
        "shots_on_target": 0,
        "corners": 0,
        "fouls": 0,
    }


def _apply_event_to_team_stats(
    team_stats: dict[str, int],
    event_type: str,
    outcome: str | None = None,
) -> dict[str, int]:
    updated = {**_empty_team_stats(), **team_stats}
    updated["possession_events"] += 1
    normalized_outcome = (outcome or "").strip().lower()

    if event_type == "PASS":
        updated["passes"] += 1
    elif event_type in {"SHOT", "PENALTY"}:
        updated["shots"] += 1
        if normalized_outcome in {"goal", "saved", "on target"}:
            updated["shots_on_target"] += 1
    elif event_type == "CORNER":
        updated["corners"] += 1
    elif event_type == "FOUL":
        updated["fouls"] += 1

    return updated


async def ingest_event_idempotent(
    session: AsyncSession,
    event_payload: dict[str, Any],
    home_team: str,
    away_team: str,
) -> bool:
    """
    Atomically inserts a match event (deduplicated via SHA-256) and updates the
    match state snapshot in a single transaction.
    Returns True if newly ingested, False if the event was already ingested (duplicate redelivery is a no-op).
    """
    payload_hash = compute_payload_sha256(event_payload)
    match_id = str(event_payload["match_id"])
    event_type = str(event_payload["event_type"]).upper()
    team_name = str(event_payload["team_name"])
    outcome = event_payload.get("outcome")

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
                outcome=outcome,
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
                stats_json={
                    home_team: _empty_team_stats(),
                    away_team: _empty_team_stats(),
                },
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
        stats.pop("possession_events", None)
        stats.setdefault(snapshot.home_team, _empty_team_stats())
        stats.setdefault(snapshot.away_team, _empty_team_stats())
        current_team = stats.get(team_name)
        base_team = current_team if isinstance(current_team, dict) else _empty_team_stats()
        stats[team_name] = _apply_event_to_team_stats(base_team, event_type, outcome)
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
    transaction_context = (
        session.begin_nested()
        if session.in_transaction()
        else session.begin()
    )
    async with transaction_context:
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
            .on_conflict_do_nothing(index_elements=["match_id", "trigger_event_id"])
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


async def persist_latest_briefing(
    session: AsyncSession,
    *,
    match_id: str,
    briefing_payload: dict[str, Any],
    verified_event_count: int,
    facts_version: int | None = None,
) -> bool:
    """
    Atomically updates stats_json['latest_briefing'] under a row lock without
    clobbering concurrent score/event_count mutations, and rejects stale briefings
    generated from an earlier event_count snapshot.
    """
    transaction_context = (
        session.begin_nested()
        if session.in_transaction()
        else session.begin()
    )
    async with transaction_context:
        snap = (
            await session.execute(
                select(MatchStateSnapshot)
                .where(MatchStateSnapshot.match_id == match_id)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if snap is None:
            return False

        expected_version = (
            verified_event_count
            if facts_version is None
            else facts_version
        )
        if expected_version != snap.event_count:
            return False

        current_stats = dict(snap.stats_json or {})
        existing = current_stats.get("latest_briefing")
        if isinstance(existing, dict):
            prev_count = int(existing.get("verified_event_count", -1))
            if verified_event_count < prev_count:
                return False

        generated_at = str(
            briefing_payload.get("generated_at")
            or datetime.now(timezone.utc).isoformat()
        )
        current_stats["latest_briefing"] = {
            **briefing_payload,
            "verified_event_count": verified_event_count,
            "briefing_event_count": verified_event_count,
            "generated_at": generated_at,
        }
        snap.stats_json = current_stats
    return True
