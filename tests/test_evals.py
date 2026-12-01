import pytest

from evals.run_eval import run_evaluation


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