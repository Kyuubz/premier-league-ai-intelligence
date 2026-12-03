from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select

from src.agent.foundry_client import FoundryTacticalClient, get_tactical_llm
from src.agent.llm_seam import (
    DeterministicLLM,
    EmbeddingUnavailableError,
    TacticalBriefing,
)
from src.agent.tactical_graph import generate_and_persist_tactical_brief
from src.db.models import TacticalSummaryRecord
from src.db.repository import (
    find_similar_tactical_moments,
    ingest_event_idempotent,
    save_tactical_summary,
)


def test_factory(monkeypatch):
    monkeypatch.delenv("FOUNDRY_PROJECT_ENDPOINT", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(get_tactical_llm(), DeterministicLLM)

    from src.agent.foundry_client import OpenAITacticalClient
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    assert isinstance(get_tactical_llm(), OpenAITacticalClient)

    monkeypatch.setenv("FOUNDRY_PROJECT_ENDPOINT", "https://demo.services.ai.azure.com/api/projects/p1")
    monkeypatch.setenv("FOUNDRY_CHAT_DEPLOYMENT", "gpt-4.1-mini")
    monkeypatch.setenv("FOUNDRY_EMBED_DEPLOYMENT", "text-embedding-3-small")
    client = get_tactical_llm()
    assert isinstance(client, FoundryTacticalClient)
    assert client.model_name == "foundry:text-embedding-3-small"
    assert client.chat_deployment == "gpt-4.1-mini"


@pytest.mark.asyncio
async def test_fallback(throwaway_session_factory):
    briefing = TacticalBriefing(
        headline="Croatia 1-0 France",
        attacker_thesis="Half-space overload unlocked central shot.",
        defender_thesis="Mid-block failed to track late runner.",
        verdict_text="Croatia 1-0 France with Croatia holding 60.0% possession.",
        source_mode="foundry_hybrid",
    )
    mock_oai = MagicMock()
    mock_oai.embeddings.create = AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.25] * 1536)])
    )
    mock_oai.beta.chat.completions.parse = AsyncMock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=briefing))])
    )

    mock_oai_cm = AsyncMock()
    mock_oai_cm.__aenter__.return_value = mock_oai
    mock_oai_cm.__aexit__.return_value = None

    mock_proj = MagicMock()
    mock_proj.get_openai_client.return_value = mock_oai_cm
    mock_proj_cm = AsyncMock()
    mock_proj_cm.__aenter__.return_value = mock_proj
    mock_proj_cm.__aexit__.return_value = None

    mock_cred_cm = AsyncMock()
    mock_cred_cm.__aenter__.return_value = MagicMock()
    mock_cred_cm.__aexit__.return_value = None

    client = FoundryTacticalClient(
        project_endpoint="https://demo.services.ai.azure.com/api/projects/p1",
        timeout_sec=5.0,
    )

    with (
        patch("src.agent.foundry_client.DefaultAzureCredential", return_value=mock_cred_cm),
        patch("src.agent.foundry_client.AIProjectClient", return_value=mock_proj_cm),
    ):
        vec = await client.embed("Test tactical query")
        assert len(vec) == 1536
        assert vec[0] == 0.25

        res = await client.synthesize(
            question="Analyze match",
            exact_facts={"scoreline": "Croatia 1-0 France", "home_possession_pct": 60.0},
            similar_moments=[],
            attacker_notes="Pressing high",
            defender_notes="Compact block",
        )
        assert res.source_mode == "foundry_hybrid"
        assert "Croatia 1-0 France" in res.verdict_text

    # Simulate Foundry outage: embed() raises EmbeddingUnavailableError and synthesize() falls back
    with patch("src.agent.foundry_client.DefaultAzureCredential", side_effect=RuntimeError("AAD unreachable")):
        with pytest.raises(EmbeddingUnavailableError):
            await client.embed("Fallback query")

        fb_res = await client.synthesize(
            question="Analyze match",
            exact_facts={
                "scoreline": "Croatia 1-0 France",
                "home_team": "Croatia",
                "away_team": "France",
                "home_possession_pct": 60.0,
                "away_possession_pct": 40.0,
            },
            similar_moments=[],
            attacker_notes="A",
            defender_notes="D",
        )
        assert fb_res.source_mode == "deterministic_grounded"

    # Graph must skip vector retrieval and persistence when embed() fails, even if chat succeeds
    match_id = "test_embed_fallback_skip"
    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_fb_1",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Croatia",
                "player_name": "Luka Modric",
                "match_clock_sec": 45.0,
                "start_x": 110.0,
                "start_y": 40.0,
            },
            home_team="Croatia",
            away_team="France",
        )
        # Seed an existing vector row that should NOT be retrieved when embed() fails
        await save_tactical_summary(
            s,
            match_id=match_id,
            trigger_event_id="evt_fb_seed",
            trigger_event_type="SHOT",
            match_clock_sec=10.0,
            verdict_text="Seeded prior moment",
            structured_json={"scoreline": "Croatia 0-0 France"},
            embedding=[0.25] * 1536,
            embedding_model="foundry:text-embedding-3-small",
        )

    valid_briefing = briefing.model_copy(
        update={"verdict_text": "Croatia 1-0 France with Croatia holding 100.0% possession."}
    )
    mock_oai.beta.chat.completions.parse = AsyncMock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=valid_briefing))])
    )
    mock_oai.embeddings.create = AsyncMock(side_effect=RuntimeError("Embedding deployment down"))

    with (
        patch("src.agent.foundry_client.DefaultAzureCredential", return_value=mock_cred_cm),
        patch("src.agent.foundry_client.AIProjectClient", return_value=mock_proj_cm),
    ):
        async with throwaway_session_factory() as s:
            out = await generate_and_persist_tactical_brief(
                s, match_id=match_id, question="Analyze goal", llm=client
            )
            assert out["similar_moments"] == []
            assert out["source_mode"] == "foundry_hybrid"

            rows = (
                await s.execute(select(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == match_id))
            ).scalars().all()
            # Only the pre-seeded row exists; failed-embedding vector was NOT persisted
            assert len(rows) == 1
            assert rows[0].trigger_event_id == "evt_fb_seed"


@pytest.mark.asyncio
async def test_isolation(throwaway_session_factory):
    match_id = "test_embed_isolation"
    async with throwaway_session_factory() as s:
        await save_tactical_summary(
            s,
            match_id=match_id,
            trigger_event_id="e1",
            trigger_event_type="GOAL",
            match_clock_sec=10.0,
            verdict_text="Foundry summary",
            structured_json={"scoreline": "1-0"},
            embedding=[0.1] * 1536,
            embedding_model="foundry:text-embedding-3-small",
        )
        await save_tactical_summary(
            s,
            match_id=match_id,
            trigger_event_id="e2",
            trigger_event_type="SHOT",
            match_clock_sec=20.0,
            verdict_text="Legacy summary",
            structured_json={"scoreline": "1-0"},
            embedding=[0.1] * 1536,
            embedding_model="deterministic-sha256-v1",
        )

    async with throwaway_session_factory() as s:
        foundry_rows = await find_similar_tactical_moments(
            s,
            [0.1] * 1536,
            limit=5,
            match_id=match_id,
            embedding_model="foundry:text-embedding-3-small",
        )
        assert len(foundry_rows) == 1
        assert foundry_rows[0].verdict_text == "Foundry summary"

    # Running with DeterministicLLM (fallback mode) must NOT persist new vectors
    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "e3",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Croatia",
                "player_name": "Luka Modrić",
                "match_clock_sec": 30.0,
                "start_x": 110.0,
                "start_y": 40.0,
            },
            home_team="Croatia",
            away_team="France",
        )

    async with throwaway_session_factory() as s:
        brief_res = await generate_and_persist_tactical_brief(s, match_id=match_id, llm=DeterministicLLM())
        assert "debate" in brief_res["structured_json"]
        assert brief_res["structured_json"]["debate"]["attack"]
        assert brief_res["structured_json"]["debate"]["defense"]

        all_rows = (
            await s.execute(select(TacticalSummaryRecord).where(TacticalSummaryRecord.match_id == match_id))
        ).scalars().all()
        assert len(all_rows) == 2

    from httpx import ASGITransport, AsyncClient

    from src.api.main import app, get_db_session

    async def _override_db():
        async with throwaway_session_factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            state_resp = await client.get("/api/state", params={"match_id": match_id})
            assert state_resp.status_code == 200
            payload = state_resp.json()
            assert "Croatia 1-0 France" in payload["latest_verdict"]
            assert "final-third entries" in payload["latest_debate"]["attack"]
            assert "territory split" in payload["latest_debate"]["defense"]
    finally:
        app.dependency_overrides.clear()


def test_spike_v1_url_derivation():
    from scripts.spike_foundry import derive_openai_v1_base_url

    url = derive_openai_v1_base_url(
        "https://ai-tactical-football-ai.services.ai.azure.com/api/projects/proj-tactical-engine"
    )
    assert url == "https://ai-tactical-football-ai.openai.azure.com/openai/v1/"