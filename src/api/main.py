import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.responses import StreamingResponse
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.foundry_client import get_tactical_llm
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.db.session import AsyncSessionLocal
from src.observability.telemetry import init_telemetry, traced_stage

init_telemetry()
app = FastAPI(title="Tactical Football AI Engine", version="1.0.0")
_PROPAGATOR = TraceContextTextMapPropagator()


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
        result = await generate_and_persist_tactical_brief(session, match_id=match_id, question=question, llm=get_tactical_llm())

    async def event_generator() -> AsyncGenerator[str, None]:
        meta_payload = json.dumps({"type": "facts", "data": result["structured_json"]})
        yield f"data: {meta_payload}\n\n"

        for token in result["verdict_text"].split(" "):
            chunk = json.dumps({"type": "token", "content": f"{token} "})
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.01)

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")
