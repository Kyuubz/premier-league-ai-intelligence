import pytest

from evals.run_eval import run_evaluation


@pytest.mark.asyncio
async def test_eval_suite(throwaway_session_factory):
    report = await run_evaluation(throwaway_session_factory)
    assert report.total_cases >= 1
    assert report.grounding_rate == 1.0
    assert report.hallucination_rate == 0.0
    assert report.vector_recall_at_3 >= 0.80
    assert report.passed is True