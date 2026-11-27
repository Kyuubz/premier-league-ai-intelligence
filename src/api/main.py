import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.db.session import AsyncSessionLocal
from src.observability.telemetry import init_telemetry, traced_stage

init_telemetry()
app = FastAPI(title="Tactical Football AI Engine", version="1.0.0")


@app.middleware("http")
async def add_otel_trace_header(request: Request, call_next) -> Response:
    start = time.perf_counter()
    with traced_stage("http.request", {"http.method": request.method, "http.route": request.url.path}):
        response: Response = await call_next(request)
        span_ctx = trace.get_current_span().get_span_context()
        if span_ctx and span_ctx.is_valid:
            response.headers["X-Trace-ID"] = format(span_ctx.trace_id, "032x")
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


DbSession = Annotated[AsyncSession, Depends(get_db_session)]


@app.get("/healthz")
async def healthz(session: DbSession) -> dict[str, str]:
    await session.execute(text("SELECT 1"))
    return {"status": "healthy", "database": "connected"}


@app.get("/api/v1/matches/{match_id}/stream")
async def stream_tactical_brief(
    match_id: str,
    session: DbSession,
    question: Annotated[
        str, Query(description="Tactical question to ground against verified match facts")
    ] = "Summarize tactical momentum and verified scoreline",
) -> StreamingResponse:
    with traced_stage("rag.generate_tactical_brief", {"match.id": match_id}):
        result = await generate_and_persist_tactical_brief(session, match_id=match_id, question=question)

    async def event_generator() -> AsyncGenerator[str, None]:
        meta_payload = json.dumps({"type": "facts", "data": result["structured_json"]})
        yield f"data: {meta_payload}\n\n"

        for token in result["verdict_text"].split(" "):
            chunk = json.dumps({"type": "token", "content": f"{token} "})
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.01)

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")
