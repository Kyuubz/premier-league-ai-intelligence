from pathlib import Path

import pytest

from src.agent.llm_seam import DeterministicLLM, TacticalBriefing, TacticalLLM
from src.agent.tactical_graph import build_tactical_graph
from src.db.repository import ingest_event_idempotent


class _HallucinatingLLM:
    @property
    def model_name(self) -> str:
        return "hallucinating-mock"

    async def embed(self, text: str) -> list[float]:
        return [0.05] * 1536

    async def synthesize(self, **kwargs) -> TacticalBriefing:
        return TacticalBriefing(
            headline="Fake score",
            attacker_thesis="Fake attack",
            defender_thesis="Fake defense",
            verdict_text="Completely fabricated 9-9 scoreline with zero ground truth.",
            source_mode="foundry_hybrid",
        )


def test_deterministic_llm_satisfies_protocol():
    llm = DeterministicLLM()
    assert isinstance(llm, TacticalLLM)


def test_no_eventhub_references_remain():
    for folder in ("src", "scripts"):
        for py_file in Path(folder).rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            assert "azure-eventhub" not in text
            assert "EventHubProducerClient" not in text
            assert "EventHubConsumerClient" not in text


@pytest.mark.asyncio
async def test_verify_node_falls_back_on_hallucination(throwaway_session_factory):
    match_id = "test_verify_fallback"
    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_v_1",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Brazil",
                "player_name": "Vinicius Junior",
                "match_clock_sec": 33.0,
                "start_x": 112.0,
                "start_y": 38.0,
            },
            home_team="Brazil",
            away_team="Argentina",
        )

    async with throwaway_session_factory() as s:
        graph = build_tactical_graph(s, llm=_HallucinatingLLM())
        result = await graph.ainvoke({"match_id": match_id, "question": "What is the score?"})

    assert result["verification_passed"] is False
    assert result["source_mode"] == "deterministic_grounded"
    assert "Brazil 1-0 Argentina" in result["verdict_text"]