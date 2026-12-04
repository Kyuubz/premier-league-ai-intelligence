import asyncio
import json
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from sqlalchemy import desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.foundry_client import close_tactical_llm, get_tactical_llm
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.config import ensure_env_loaded
from src.db.models import MatchEventRecord, MatchStateSnapshot, TacticalSummaryRecord
from src.db.session import AsyncSessionLocal
from src.observability.telemetry import init_telemetry, traced_stage


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_env_loaded()
    get_tactical_llm()
    try:
        yield
    finally:
        await close_tactical_llm()


init_telemetry()
app = FastAPI(title="Tactical Football AI Engine", version="1.0.0", lifespan=lifespan)
_PROPAGATOR = TraceContextTextMapPropagator()

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def add_otel_trace_header(request: Request, call_next) -> Response:
    start = time.perf_counter()
    parent_ctx = _PROPAGATOR.extract(carrier=dict(request.headers))
    with traced_stage(
        "http.request",
        {"http.method": request.method, "http.route": request.url.path},
        context=parent_ctx,
    ):
        response: Response = await call_next(request)
        carrier: dict[str, str] = {}
        _PROPAGATOR.inject(carrier=carrier)
        if "traceparent" in carrier:
            response.headers["traceparent"] = carrier["traceparent"]
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


DbSession = Annotated[AsyncSession, Depends(get_db_session)]


@app.get("/", include_in_schema=False)
async def tactical_overlay() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/healthz")
async def healthz(session: DbSession) -> dict[str, str]:
    await session.execute(text("SELECT 1"))
    return {"status": "healthy", "database": "connected"}


@app.get("/api/state")
async def get_live_match_state(
    session: DbSession,
    match_id: Annotated[str | None, Query(description="Optional match ID filter")] = None,
) -> dict[str, Any]:
    stmt = (
        select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
        if match_id
        else select(MatchStateSnapshot).order_by(desc(MatchStateSnapshot.updated_at)).limit(1)
    )
    snapshot = (await session.execute(stmt)).scalar_one_or_none()
    if snapshot is None:
        return {}

    events_stmt = (
        select(MatchEventRecord)
        .where(MatchEventRecord.match_id == snapshot.match_id)
        .order_by(desc(MatchEventRecord.id))
        .limit(15)
    )
    recent_rows = list((await session.execute(events_stmt)).scalars().all())
    latest = recent_rows[0] if recent_rows else None

    summary_stmt = (
        select(TacticalSummaryRecord)
        .where(TacticalSummaryRecord.match_id == snapshot.match_id)
        .order_by(desc(TacticalSummaryRecord.id))
        .limit(1)
    )
    summary = (await session.execute(summary_stmt)).scalar_one_or_none()

    home, away = snapshot.home_team, snapshot.away_team
    raw_stats = snapshot.stats_json or {}
    home_stats = raw_stats.get(home, {})
    away_stats = raw_stats.get(away, {})

    total_poss = (home_stats.get("possession_events", 0) + away_stats.get("possession_events", 0)) or 1
    home_pct = round((home_stats.get("possession_events", 0) / total_poss) * 100)
    away_pct = 100 - home_pct

    clock_sec = latest.match_clock_sec if latest else 0.0
    clock_str = f"{int(clock_sec // 60):02d}:{int(clock_sec % 60):02d}"

    latest_briefing = (
        raw_stats.get("latest_briefing")
        if isinstance(raw_stats.get("latest_briefing"), dict)
        else None
    )
    structured = (summary.structured_json if summary else {}) or {}
    briefing_debate = latest_briefing.get("debate") if latest_briefing else None
    debate = briefing_debate or structured.get("debate") or {
        "attack": structured.get(
            "attack_argument", "Monitoring half-space progression and final-third entries."
        ),
        "defense": structured.get(
            "defense_argument", "Evaluating rest-defense compactness and counter-press triggers."
        ),
    }
    latest_verdict = (
        (latest_briefing.get("verdict_text") if latest_briefing else None)
        or (summary.verdict_text if summary else None)
        or "Awaiting tactical synthesis..."
    )

    return {
        "match_id": snapshot.match_id,
        "current_minute": clock_str,
        "last_event": latest.event_type if latest else "KICK_OFF",
        "outcome": (latest.outcome or "") if latest else "",
        "active_player": latest.player_name if latest else "-",
        "team_in_possession": latest.team_name if latest else home,
        "score": {home: snapshot.home_score, away: snapshot.away_score},
        "possession_pct": {home: home_pct, away: away_pct},
        "stats": {home: home_stats, away: away_stats},
        "latest_verdict": latest_verdict,
        "latest_debate": debate,
        "recent_events": [
            f"[{int(r.match_clock_sec // 60):02d}:{int(r.match_clock_sec % 60):02d}] "
            f"{r.team_name} — {r.event_type} by {r.player_name}"
            + (f" ({r.outcome})" if r.outcome else "")
            for r in reversed(recent_rows)
        ],
        "pitch_coords": [latest.start_x, latest.start_y] if latest else [60.0, 40.0],
        "end_coords": (
            [latest.end_x, latest.end_y]
            if latest and latest.end_x is not None and latest.end_y is not None
            else None
        ),
        "pressure_index": latest.pressure_index if latest else 0.0,
    }


@app.get("/api/v1/matches/{match_id}/stream")
async def stream_tactical_brief(
    match_id: str,
    session: DbSession,
    question: Annotated[
        str, Query(description="Tactical question to ground against verified match facts")
    ] = "Summarize tactical momentum and verified scoreline",
) -> StreamingResponse:
    with traced_stage("rag.generate_tactical_brief", {"match.id": match_id}):
        result = await generate_and_persist_tactical_brief(
            session, match_id=match_id, question=question, llm=get_tactical_llm(), persist=False
        )

    async def event_generator() -> AsyncGenerator[str, None]:
        meta_payload = json.dumps({"type": "facts", "data": result["structured_json"]})
        yield f"data: {meta_payload}\n\n"

        for token in result["verdict_text"].split(" "):
            chunk = json.dumps({"type": "token", "content": f"{token} "})
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.01)

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")
