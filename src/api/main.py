import asyncio
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import json
import os
import secrets
from pathlib import Path
import time
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from sqlalchemy import desc, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.foundry_client import close_tactical_llm, get_tactical_llm
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.config import ensure_env_loaded
from src.db.models import MatchEventRecord, MatchStateSnapshot, TacticalSummaryRecord
from src.db.repository import compute_event_share
from src.db.session import AsyncSessionLocal
from src.observability.telemetry import init_telemetry, traced_stage

DEFAULT_STREAM_QUESTION = "Summarize tactical momentum and verified scoreline"
_STREAM_CACHE_MAX_ENTRIES = 256
_STREAM_CACHE: OrderedDict[tuple[str, int, str], tuple[float, dict[str, Any]]] = OrderedDict()
_RATE_LIMIT_MAX_BUCKETS = 4096
_RATE_LIMIT_BUCKETS: OrderedDict[str, deque[float]] = OrderedDict()


def reset_stream_guards() -> None:
    """Clear in-memory stream response cache and rate-limit buckets (used in tests)."""
    _STREAM_CACHE.clear()
    _RATE_LIMIT_BUCKETS.clear()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if parts:
            hops = max(1, int(os.getenv("TRUSTED_PROXY_HOPS", "1")))
            return parts[-hops] if len(parts) >= hops else parts[0]
    return request.client.host if request.client else "unknown"


def _enforce_stream_rate_limit(request: Request) -> None:
    limit = int(os.getenv("STREAM_RATE_LIMIT_PER_MIN", "20"))
    if limit <= 0:
        return
    window_sec = 60.0
    now = time.monotonic()
    # Prune expired timestamps and delete empty buckets
    for ip_key in list(_RATE_LIMIT_BUCKETS.keys()):
        b = _RATE_LIMIT_BUCKETS[ip_key]
        while b and (now - b[0]) >= window_sec:
            b.popleft()
        if not b:
            del _RATE_LIMIT_BUCKETS[ip_key]

    key = _client_ip(request)
    bucket = _RATE_LIMIT_BUCKETS.get(key)
    if bucket is None:
        while len(_RATE_LIMIT_BUCKETS) >= _RATE_LIMIT_MAX_BUCKETS:
            _RATE_LIMIT_BUCKETS.popitem(last=False)
        bucket = deque()
        _RATE_LIMIT_BUCKETS[key] = bucket
    else:
        _RATE_LIMIT_BUCKETS.move_to_end(key)

    if len(bucket) >= limit:
        retry_after = max(1, int(window_sec - (now - bucket[0])))
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for tactical stream endpoint.",
            headers={"Retry-After": str(retry_after)},
        )
    bucket.append(now)


def _require_stream_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    expected = os.getenv("STREAM_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(
        x_api_key.encode(),
        expected.encode(),
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")


def _get_cached_stream_result(cache_key: tuple[str, int, str]) -> dict[str, Any] | None:
    ttl_sec = float(os.getenv("STREAM_CACHE_TTL_SEC", "30.0"))
    if ttl_sec <= 0:
        return None
    entry = _STREAM_CACHE.get(cache_key)
    if entry is None:
        return None
    expires_at, payload = entry
    if time.monotonic() >= expires_at:
        _STREAM_CACHE.pop(cache_key, None)
        return None
    _STREAM_CACHE.move_to_end(cache_key)
    return payload


def _set_cached_stream_result(cache_key: tuple[str, int, str], payload: dict[str, Any]) -> None:
    ttl_sec = float(os.getenv("STREAM_CACHE_TTL_SEC", "30.0"))
    if ttl_sec <= 0:
        return
    _STREAM_CACHE[cache_key] = (time.monotonic() + ttl_sec, payload)
    _STREAM_CACHE.move_to_end(cache_key)
    while len(_STREAM_CACHE) > _STREAM_CACHE_MAX_ENTRIES:
        _STREAM_CACHE.popitem(last=False)


async def _load_worker_briefing_if_current(
    session: AsyncSession, match_id: str
) -> tuple[int, dict[str, Any] | None]:
    snap = (
        await session.execute(
            select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
        )
    ).scalar_one_or_none()
    if snap is None:
        return 0, None

    raw_stats = snap.stats_json or {}
    latest_briefing = (
        raw_stats.get("latest_briefing")
        if isinstance(raw_stats.get("latest_briefing"), dict)
        else None
    )
    if (
        latest_briefing
        and int(latest_briefing.get("verified_event_count", -1)) == snap.event_count
        and latest_briefing.get("verdict_text")
    ):
        fallback_reason = latest_briefing.get("fallback_reason")
        final_output_valid = bool(
            latest_briefing.get("final_output_valid", bool(latest_briefing["verdict_text"]))
        )
        verification_passed = bool(latest_briefing.get("verification_passed", False))
        used_fallback = bool(latest_briefing.get("used_fallback", False))
        provider_fallback = bool(latest_briefing.get("provider_fallback", False))
        verification_fallback = bool(
            latest_briefing.get("verification_fallback", used_fallback)
        )
        try:
            verification_attempts = int(latest_briefing.get("verification_attempts", 0))
        except (TypeError, ValueError):
            verification_attempts = 0
        home_stats = raw_stats.get(snap.home_team, {})
        away_stats = raw_stats.get(snap.away_team, {})
        home_pct, away_pct = compute_event_share(
            home_stats.get("possession_events", 0),
            away_stats.get("possession_events", 0),
        )
        structured_json = {
            "match_id": match_id,
            "home_team": snap.home_team,
            "away_team": snap.away_team,
            "scoreline": f"{snap.home_team} {snap.home_score}-{snap.away_score} {snap.away_team}",
            "home_score": snap.home_score,
            "away_score": snap.away_score,
            "verified_event_count": snap.event_count,
            "home_event_share_pct": home_pct,
            "away_event_share_pct": away_pct,
            "debate": latest_briefing.get("debate", {}),
            "source_mode": latest_briefing.get("source_mode", "worker_cached"),
            "verification_passed": verification_passed,
            "final_output_valid": final_output_valid,
            "used_fallback": used_fallback,
            "provider_fallback": provider_fallback,
            "verification_fallback": verification_fallback,
            "fallback_reason": fallback_reason,
            "verification_attempts": verification_attempts,
        }
        return snap.event_count, {
            "verdict_text": str(latest_briefing["verdict_text"]),
            "structured_json": structured_json,
        }

    return snap.event_count, None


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
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Dashboard static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/healthz")
async def healthz(session: DbSession) -> Response:
    try:
        await session.execute(text("SELECT 1"))
    except SQLAlchemyError:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "disconnected"},
        )
    return {"status": "healthy", "database": "connected"}


@app.get("/livez")
async def livez() -> dict[str, str]:
    return {"status": "ok"}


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

    home_pct, away_pct = compute_event_share(
        home_stats.get("possession_events", 0),
        away_stats.get("possession_events", 0),
    )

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
    briefing_event_count = (
        int(latest_briefing.get("briefing_event_count", latest_briefing.get("verified_event_count", -1)))
        if latest_briefing
        else None
    )
    current_event_count = snapshot.event_count
    is_stale = (
        latest_briefing is not None
        and briefing_event_count != current_event_count
    )
    generated_at = (
        latest_briefing.get("generated_at")
        if latest_briefing
        else None
    )

    return {
        "match_id": snapshot.match_id,
        "briefing_event_count": briefing_event_count,
        "current_event_count": current_event_count,
        "is_stale": is_stale,
        "generated_at": generated_at,
        "current_minute": clock_str,
        "last_event": latest.event_type if latest else "KICK_OFF",
        "outcome": (latest.outcome or "") if latest else "",
        "active_player": latest.player_name if latest else "-",
        "team_in_possession": latest.team_name if latest else home,
        "score": {home: snapshot.home_score, away: snapshot.away_score},
        "event_share_pct": {home: home_pct, away: away_pct},
        "stats": {home: home_stats, away: away_stats},
        "latest_verdict": latest_verdict,
        "latest_debate": debate,
        "recent_events": [
            f"[{int(r.match_clock_sec // 60):02d}:{int(r.match_clock_sec % 60):02d}] "
            f"{r.team_name} - {r.event_type} by {r.player_name}"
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


@app.get("/api/v1/matches/{match_id}/stream", dependencies=[Depends(_require_stream_api_key)])
async def stream_tactical_brief(
    request: Request,
    match_id: str,
    session: DbSession,
    question: Annotated[
        str, Query(max_length=200, description="Tactical question to ground against verified match facts")
    ] = DEFAULT_STREAM_QUESTION,
) -> StreamingResponse:
    _enforce_stream_rate_limit(request)

    normalized_q = question.strip() or DEFAULT_STREAM_QUESTION
    event_count, worker_result = await _load_worker_briefing_if_current(session, match_id)
    if session.in_transaction():
        await session.rollback()

    if worker_result is not None and normalized_q == DEFAULT_STREAM_QUESTION:
        result = worker_result
    else:
        cache_key = (match_id, event_count, normalized_q.lower())
        cached = _get_cached_stream_result(cache_key)
        if cached is not None:
            result = cached
        else:
            with traced_stage("rag.generate_tactical_brief", {"match.id": match_id}):
                result = await generate_and_persist_tactical_brief(
                    session,
                    match_id=match_id,
                    question=normalized_q,
                    llm=get_tactical_llm(),
                    persist=False,
                )
            _set_cached_stream_result(cache_key, result)

    async def event_generator() -> AsyncGenerator[str, None]:
        meta_payload = json.dumps({"type": "facts", "data": result["structured_json"]})
        yield f"data: {meta_payload}\n\n"

        for token in result["verdict_text"].split(" "):
            chunk = json.dumps({"type": "token", "content": f"{token} "})
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.01)

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")
