from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.main import app, get_db_session
from src.db.session import DATABASE_URL


def test_architecture_decision_records_and_readme_exist():
    adrs = sorted(Path("docs/adr").glob("*.md"))
    assert len(adrs) == 3
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "pgvector" in readme
    assert "Service Bus" in readme
    assert "LangGraph" in readme
    assert "traceparent" in readme
    assert "deterministic_grounded" in readme


@pytest.mark.asyncio
async def test_opentelemetry_trace_headers_emitted_on_api():
    engine = create_async_engine(DATABASE_URL)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = override_get_db
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")
            assert resp.status_code == 200
            parts = resp.headers["traceparent"].split("-")
            assert len(parts) == 4
            assert parts[0] == "00"
            assert len(parts[1]) == 32
            assert len(parts[2]) == 16
            assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0

            # Verify incoming W3C traceparent context is preserved end-to-end
            upstream_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
            incoming = f"00-{upstream_trace_id}-00f067aa0ba902b7-01"
            prop_resp = await client.get("/healthz", headers={"traceparent": incoming})
            assert prop_resp.headers["traceparent"].split("-")[1] == upstream_trace_id
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()

