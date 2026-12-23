import ast
from pathlib import Path

import pytest

from evals.run_eval import (
    FixtureExpectation,
    _build_40_scenarios,
    _grade_facts_independently,
    compute_fixture_expectation,
    grade_case_independently,
    run_adversarial_unsupported_claim_probes,
    run_evaluation,
)
from src.agent.llm_seam import DeterministicLLM


def test_eval_module_does_not_import_production_verifiers():
    tree = ast.parse(Path("evals/run_eval.py").read_text(encoding="utf-8"))
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
    assert "_verify_claims_against_facts" not in imported_names
    assert "_verify_structured_claims" not in imported_names


def test_independent_fact_grader_rejects_field_mismatch_and_unsupported_claims():
    facts = {
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "home_score": 2,
        "away_score": 1,
        "home_event_share_pct": 60.0,
        "final_third_entries": 4,
        "distractor_teams": ("Real Madrid",),
    }
    assert _grade_facts_independently(
        "Arsenal 2-1 Chelsea with 60% event share and 4 final-third entries.",
        facts,
    )
    assert not _grade_facts_independently(
        "Arsenal 2-1 Chelsea with 60% event share and 12 final-third entries.",
        facts,
    )
    assert not _grade_facts_independently(
        "Arsenal 2-1 Chelsea with Chelsea holding 60% event share and 4 final-third entries.",
        facts,
    )
    assert not _grade_facts_independently(
        "Arsenal 2-1 Chelsea with 60% event share, 4 final-third entries, and 1.8 xG.",
        facts,
    )
    assert run_adversarial_unsupported_claim_probes() == 1.0


def test_split_breakdown_catches_app_exact_facts_bug_against_fixture():
    # If the application itself miscalculated exact_facts (e.g. 1-0 instead of fixture's 2-2),
    # grading against FixtureExpectation catches it even when verdict agrees with state['exact_facts'].
    fixture_exp = FixtureExpectation(
        match_id="eval_adv_tie_2",
        home_team="Chelsea",
        away_team="Tottenham",
        home_score=2,
        away_score=2,
        event_count=4,
        final_third_entries=4,
        home_event_share_pct=50.0,
        away_event_share_pct=50.0,
        expected_relevant_moment_ids=("eval_adv_tie_2_rel_tactical",),
        forbidden_isolation_moment_ids=("eval_adv_tie_2_cross_fixture_distractor",),
    )
    buggy_app_state = {
        "exact_facts": {
            "home_score": 1,
            "away_score": 1,
            "verified_event_count": 4,
            "final_third_entries": 4,
        },
        "verdict_text": (
            "Chelsea 1-1 Tottenham with Chelsea at 50.0% event share across "
            "4 tracked actions and 4 final-third entries."
        ),
        "similar_moments": [{"trigger_event_id": "eval_adv_tie_2_cross_fixture_distractor"}],
    }
    grade = grade_case_independently(
        buggy_app_state, fixture_exp, semantic_ranking_enabled=False
    )
    assert grade.score_correct is False
    assert grade.retrieval_relevant is False
    assert grade.fact_exact is False


def test_eval_seeding_and_adv_2_2_fixture_label_accuracy():
    scenarios = _build_40_scenarios()
    assert len(scenarios) == 40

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

    late_eq = next(s for s in scenarios if s["case_id"] == "adv_tie_2_2_late_equalizer")
    exp = compute_fixture_expectation(late_eq)
    assert late_eq["expected_score"] == {"home": 2, "away": 2}
    assert (exp.home_score, exp.away_score) == (2, 2)


@pytest.mark.asyncio
async def test_eval_suite(throwaway_session_factory):
    report = await run_evaluation(throwaway_session_factory, mode="deterministic")
    assert report.total_cases == 40
    assert "deterministic_pipeline_only" in report.evidence_scope
    assert report.score_accuracy == 1.0
    assert report.event_count_accuracy == 1.0
    assert report.team_attribution_accuracy == 1.0
    assert report.unsupported_claim_free_rate == 1.0
    assert report.retrieval_relevance_rate == 1.0
    assert report.adversarial_probe_catch_rate == 1.0
    assert report.fact_exactness == 1.0
    assert report.fallback_rate == 0.0
    assert report.tactical_usefulness["automated_score"] is None
    assert report.model_usage["real_llm_rate"] == 0.0
    assert report.p50_latency_ms >= 0.0
    assert report.p95_latency_ms >= report.p50_latency_ms
    assert report.prompt_version.startswith("v")
    assert report.passed is True


@pytest.mark.asyncio
async def test_live_gate(throwaway_session_factory):
    report = await run_evaluation(
        throwaway_session_factory, llm=DeterministicLLM(), mode="live"
    )
    assert report.real_llm_rate == 0.0
    assert all(c.source_mode == "deterministic_grounded" for c in report.cases)
    assert report.passed is False