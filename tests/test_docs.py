from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import SQLAlchemyError

from src.api.main import app, get_db_session


def test_docs():
    adrs = sorted(Path("docs/adr").glob("*.md"))
    REQUIRED = ("## Status", "## Context", "## Decision", "## Consequences")
    assert len(adrs) >= 4
    for adr in adrs:
        text = adr.read_text(encoding="utf-8")
        for heading in REQUIRED:
            assert heading in text, f"{adr.name} missing {heading}"
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "pgvector" in readme
    assert "Service Bus" in readme
    assert "LangGraph" in readme
    assert "traceparent" in readme
    assert "deterministic_grounded" in readme


@pytest.mark.asyncio
async def test_livez():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/livez")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_dashboard_root():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Inside the Game" in resp.text


@pytest.mark.asyncio
async def test_livez_succeeds_when_database_is_unhealthy():
    class FailingDatabaseSession:
        async def execute(self, _statement):
            raise SQLAlchemyError("database unavailable")

    async def override_get_db():
        yield FailingDatabaseSession()

    app.dependency_overrides[get_db_session] = override_get_db
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            live_resp = await client.get("/livez")
            health_resp = await client.get("/healthz")
    finally:
        app.dependency_overrides.clear()

    assert live_resp.status_code == 200
    assert live_resp.json() == {"status": "ok"}
    assert health_resp.status_code == 503
    assert health_resp.json() == {
        "status": "unhealthy",
        "database": "disconnected",
    }


@pytest.mark.asyncio
async def test_otel(throwaway_session_factory):
    async def override_get_db():
        async with throwaway_session_factory() as s:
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

            upstream_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
            incoming = f"00-{upstream_trace_id}-00f067aa0ba902b7-01"
            prop_resp = await client.get("/healthz", headers={"traceparent": incoming})
            assert prop_resp.headers["traceparent"].split("-")[1] == upstream_trace_id
    finally:
        app.dependency_overrides.clear()


def test_clean_utf8():
    for folder in ("src", "tests", "scripts", "evals", "docs", ".github", "infra"):
        root = Path(folder)
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if f.is_file() and f.suffix in {".py", ".md", ".yml", ".yaml", ".toml", ".tf"}:
                raw = f.read_bytes()
                assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {f}"
                txt = raw.decode("utf-8")
                for marker in ("\ufffd", "\u00c3\u00bc", "\u00c3\u00a9", "\u00e2\u20ac\u2014", "\u00e2\u20ac\u2013"):
                    assert marker not in txt, f"Mojibake {marker!r} found in {f}"


def test_readme_claims():
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" not in readme
    assert "TTFT" not in readme
    assert "optional Foundry path with a deterministic fallback" in readme
    assert "event share" in readme.lower()
    assert "lenses" in readme.lower()
    assert "## Implemented vs. Planned" in readme
    assert not Path("evals/results.json").exists()
