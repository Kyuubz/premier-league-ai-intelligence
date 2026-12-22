import pytest

from evals.run_eval import _grade_facts_independently, run_evaluation
from src.agent.llm_seam import DeterministicLLM


def test_independent_fact_grader_rejects_field_mismatch():
    facts = {
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "home_score": 2,
        "away_score": 1,
        "home_event_share_pct": 60.0,
        "final_third_entries": 4,
    }
    assert _grade_facts_independently(
        "Arsenal 2-1 Chelsea with 60% event share and 4 final-third entries.",
        facts,
    )
    assert not _grade_facts_independently(
        "Arsenal 2-1 Chelsea with 60% event share and 12 final-third entries.",
        facts,
    )


@pytest.mark.asyncio
async def test_eval_suite(throwaway_session_factory):
    report = await run_evaluation(throwaway_session_factory, mode="deterministic")
    assert report.total_cases == 40
    assert report.fact_exactness == 1.0
    assert report.fallback_rate == 0.0
    assert report.p50_latency_ms >= 0.0
    assert report.p95_latency_ms >= report.p50_latency_ms
    assert report.prompt_version.startswith("v")
    assert report.passed is True

def test_eval_seeding():
    from evals.run_eval import _build_40_scenarios

    scenarios = _build_40_scenarios()
    seeded = [s for s in scenarios if s["category"] == "seeded_generator"]
    assert len(seeded) == 32

    non_zero_scores = 0
    for s in seeded:
        teams_in_events = {ev["team_name"] for ev in s["events"]}
        assert teams_in_events <= {s["home_team"], s["away_team"]}
        goals = sum(1 for ev in s["events"] if ev["event_type"] == "GOAL")
        if goals > 0:
            non_zero_scores += 1

    assert non_zero_scores >= 5


@pytest.mark.asyncio
async def test_live_gate(throwaway_session_factory):
    # Running mode="live" with DeterministicLLM produces real_llm_rate == 0.0 and must fail gate
    report = await run_evaluation(
        throwaway_session_factory, llm=DeterministicLLM(), mode="live"
    )
    assert report.real_llm_rate == 0.0
    assert all(c.source_mode == "deterministic_grounded" for c in report.cases)
    assert report.passed is False
