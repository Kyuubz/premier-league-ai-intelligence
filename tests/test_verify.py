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


def test_protocol():
    llm = DeterministicLLM()
    assert isinstance(llm, TacticalLLM)


def test_no_eventhubs():
    for folder in ("src", "scripts"):
        for py_file in Path(folder).rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            assert "azure-eventhub" not in text
            assert "EventHubProducerClient" not in text
            assert "EventHubConsumerClient" not in text


@pytest.mark.asyncio
async def test_fallback(throwaway_session_factory):
    match_id = "test_fallback"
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
    assert result["final_output_valid"] is True
    assert result["used_fallback"] is True
    assert result["fallback_reason"] == "model_output_failed_verification"
    assert result["verification_attempts"] == 2
    assert result["source_mode"] == "deterministic_grounded"
    assert "Brazil 1-0 Argentina" in result["verdict_text"]

class _RetrySuccessLLM:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "foundry-retry-mock"

    async def embed(self, text: str) -> list[float]:
        return [0.08] * 1536

    async def synthesize(self, *, exact_facts: dict, **kwargs) -> TacticalBriefing:
        self.calls += 1
        if self.calls == 1:
            return TacticalBriefing(
                headline="Bad first pass",
                attacker_thesis="Attack",
                defender_thesis="Defense",
                verdict_text="Hallucinated 8-8 draw with wrong numbers.",
                source_mode="foundry_hybrid",
            )
        return TacticalBriefing(
            headline=exact_facts["scoreline"],
            attacker_thesis="Attack",
            defender_thesis="Defense",
            verdict_text=(
                f"{exact_facts['scoreline']} with {exact_facts['home_team']} holding "
                f"{exact_facts['home_event_share_pct']}% possession."
            ),
            source_mode="foundry_hybrid",
        )


@pytest.mark.asyncio
async def test_retry_once(throwaway_session_factory):
    match_id = "test_retry_once"
    async with throwaway_session_factory() as s:
        await ingest_event_idempotent(
            s,
            {
                "event_id": "evt_r_1",
                "match_id": match_id,
                "event_type": "GOAL",
                "team_name": "Spain",
                "player_name": "Lamine Yamal",
                "match_clock_sec": 55.0,
                "start_x": 106.0,
                "start_y": 35.0,
            },
            home_team="Spain",
            away_team="Germany",
        )

    llm = _RetrySuccessLLM()
    async with throwaway_session_factory() as s:
        graph = build_tactical_graph(s, llm=llm)
        result = await graph.ainvoke({"match_id": match_id, "question": "Summarize match state."})

    assert llm.calls == 2
    assert result["verification_passed"] is True
    assert result["final_output_valid"] is True
    assert result["used_fallback"] is False
    assert result["fallback_reason"] is None
    assert result["verification_attempts"] == 2
    assert result["source_mode"] == "foundry_hybrid"
    assert "Spain 1-0 Germany" in result["verdict_text"]

def test_verify_claims():
    from src.agent.tactical_graph import _verify_claims_against_facts

    facts = {
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "scoreline": "Arsenal 2-1 Chelsea",
        "home_score": 2,
        "away_score": 1,
        "home_event_share_pct": 60.0,
        "away_event_share_pct": 40.0,
        "verified_event_count": 12,
        "final_third_entries": 4,
    }

    # Format variations: lowercase team names, en-dash/to scoreline, whole-number possession %
    assert _verify_claims_against_facts(
        "arsenal lead chelsea 2\u20131 with 60% possession across 12 tracked events.", facts
    )
    assert _verify_claims_against_facts(
        "Arsenal 2 to 1 Chelsea; 60.0 % possession and 4 final-third entries.", facts
    )
    assert not _verify_claims_against_facts(
        "Arsenal 2-1 Chelsea with 60% event share and 12 final-third entries.", facts
    )

    # Rejects numbers not present in exact_facts (e.g. fabricated 88th minute or 7 shots)
    assert not _verify_claims_against_facts(
        "Arsenal 2-1 Chelsea with 60% possession after 7 shots.", facts
    )
    assert not _verify_claims_against_facts(
        "Arsenal 2-1 Chelsea with 60% possession in the 88th minute.", facts
    )
    # Mutation cases: wrong score, swapped teams, and extra number must all return False
    assert (
        _verify_claims_against_facts(
            "Arsenal 3-1 Chelsea with 60% possession across 12 tracked events.", facts
        )
        is False
    )
    assert (
        _verify_claims_against_facts(
            "Chelsea 2-1 Arsenal with 60% possession across 12 tracked events.", facts
        )
        is False
    )
    assert (
        _verify_claims_against_facts(
            "Arsenal 2-1 Chelsea with 60% possession across 12 tracked events and 9 corners.", facts
        )
        is False
    )
