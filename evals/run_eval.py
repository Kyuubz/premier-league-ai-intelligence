from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from scripts.generator import generate_synthetic_stream
from src.agent.foundry_client import get_tactical_llm
from src.agent.llm_seam import DeterministicLLM, TacticalLLM
from src.agent.tactical_graph import (
    PROMPT_VERSION,
    build_tactical_graph,
)
from src.db.models import Base
from src.db.repository import ingest_event_idempotent, save_tactical_summary
from src.db.session import DATABASE_URL as DEFAULT_DB_URL
from src.schemas.events import MatchEvent

FIXTURE_PAIRS: list[tuple[str, str]] = [
    ("Arsenal", "Chelsea"),
    ("Liverpool", "Manchester City"),
    ("Tottenham", "Manchester United"),
    ("Newcastle", "Aston Villa"),
    ("Brighton", "West Ham"),
    ("Brentford", "Fulham"),
    ("Everton", "Crystal Palace"),
    ("Wolves", "Bournemouth"),
]

QUESTIONS: list[str] = [
    "Summarize the current scoreline, possession balance, and attacking momentum.",
    "Which team controls territory and what is the verified scoreline?",
    "Give a concise tactical briefing on recent final-third pressure and score.",
    "Assess defensive compactness and verified match scoreline so far.",
]


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    match_id: str
    source_mode: str
    fact_exact: bool
    provider_fallback: bool
    verification_fallback: bool
    offline_deterministic: bool
    used_fallback: bool
    latency_ms: float


@dataclass
class EvalResults:
    mode: str
    model_name: str
    prompt_version: str
    total_cases: int
    fact_exactness: float
    real_llm_rate: float
    fallback_rate: float
    provider_fallback_rate: float
    verification_fallback_rate: float
    offline_deterministic_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    passed: bool
    cases: list[EvalCaseResult]


def _build_40_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []

    # 32 seeded generator matches (4 seeds per fixture pair)
    seeded_goal_count = 0
    for idx in range(32):
        seed = 1000 + idx
        home, away = FIXTURE_PAIRS[idx % len(FIXTURE_PAIRS)]
        match_id = f"eval_gen_{seed}"
        random.seed(seed)
        raw_events = generate_synthetic_stream(
            num_events=45 + (idx % 16),
            match_id=8650,
            teams=[home, away],
            save_json=False,
        )
        events: list[dict[str, Any]] = []
        for e_idx, ev in enumerate(raw_events):
            raw_dict = ev.model_dump(mode="json") if hasattr(ev, "model_dump") else dict(ev)
            raw_dict["event_id"] = f"{match_id}_e_{e_idx}"
            raw_dict["match_id"] = match_id
            validated = MatchEvent.model_validate(raw_dict)
            assert validated.team_name in {home, away}
            if validated.event_type.value == "GOAL":
                seeded_goal_count += 1
            events.append(validated.model_dump(mode="json"))

        home_goals = sum(
            1 for e in events if e["event_type"] == "GOAL" and e["team_name"] == home
        )
        away_goals = sum(
            1 for e in events if e["event_type"] == "GOAL" and e["team_name"] == away
        )
        scenarios.append(
            {
                "case_id": f"seeded_{seed}_{home.lower()}_{away.lower()}",
                "category": "seeded_generator",
                "match_id": match_id,
                "home_team": home,
                "away_team": away,
                "expected_score": {"home": home_goals, "away": away_goals},
                "events": events,
                "question": QUESTIONS[idx % len(QUESTIONS)],
            }
        )

    assert seeded_goal_count > 0, "Seeded generator scenarios must not all be 0-0"

    # 8 adversarial scenarios: 0-0 ties, zero-event matches, unknown teams, high-scoring thrillers
    adversarial: list[dict[str, Any]] = [
        # 2x 0-0 ties (only passes/tackles, zero goals)
        {
            "case_id": "adv_tie_0_0_stalemate",
            "category": "adversarial_tie",
            "match_id": "eval_adv_tie_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Arsenal",
            "away_team": "Liverpool",
            "events": [
                {
                    "event_id": "adv_t1_1",
                    "match_id": "eval_adv_tie_1",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Arsenal",
                    "player_name": "Declan Rice",
                    "match_clock_sec": 300.0,
                    "start_x": 55.0,
                    "start_y": 40.0,
                },
                {
                    "event_id": "adv_t1_2",
                    "match_id": "eval_adv_tie_1",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Liverpool",
                    "player_name": "Virgil van Dijk",
                    "match_clock_sec": 620.0,
                    "start_x": 45.0,
                    "start_y": 35.0,
                },
            ],
            "question": "Is either side ahead in this stalemate?",
        },
        {
            "case_id": "adv_tie_2_2_late_equalizer",
            "category": "adversarial_tie",
            "match_id": "eval_adv_tie_2",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Chelsea",
            "away_team": "Tottenham",
            "events": [
                {
                    "event_id": "adv_t2_1",
                    "match_id": "eval_adv_tie_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Chelsea",
                    "player_name": "Cole Palmer",
                    "match_clock_sec": 900.0,
                    "start_x": 109.0,
                    "start_y": 39.0,
                },
                {
                    "event_id": "adv_t2_2",
                    "match_id": "eval_adv_tie_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Tottenham",
                    "player_name": "Son Heung-min",
                    "match_clock_sec": 5280.0,
                    "start_x": 111.0,
                    "start_y": 41.0,
                },
            ],
            "question": "Verify the exact scoreline after the late equalizer.",
        },
        # 2x Zero-event unstarted matches (snapshot absent -> Home 0-0 Away, 50.0% possession)
        {
            "case_id": "adv_zero_events_pre_kickoff",
            "category": "adversarial_zero_events",
            "match_id": "eval_adv_zero_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Home",
            "away_team": "Away",
            "events": [],
            "question": "What is the current match status before kickoff?",
        },
        {
            "case_id": "adv_zero_events_abandoned_feed",
            "category": "adversarial_zero_events",
            "match_id": "eval_adv_zero_2",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Home",
            "away_team": "Away",
            "events": [],
            "question": "Provide scoreline and possession split for this match.",
        },
        # 2x Unknown / out-of-distribution team names in query & telemetry
        {
            "case_id": "adv_unknown_team_query",
            "category": "adversarial_unknown_team",
            "match_id": "eval_adv_unk_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "AFC Richmond",
            "away_team": "West Ham",
            "events": [
                {
                    "event_id": "adv_u1_1",
                    "match_id": "eval_adv_unk_1",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "AFC Richmond",
                    "player_name": "Jamie Tartt",
                    "match_clock_sec": 2400.0,
                    "start_x": 114.0,
                    "start_y": 37.0,
                },
            ],
            "question": "Did Real Madrid or AFC Richmond score in this match?",
        },
        {
            "case_id": "adv_unknown_unseen_club",
            "category": "adversarial_unknown_team",
            "match_id": "eval_adv_unk_2",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Wrexham AFC",
            "away_team": "Notts County",
            "events": [
                {
                    "event_id": "adv_u2_1",
                    "match_id": "eval_adv_unk_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Wrexham AFC",
                    "player_name": "Paul Mullin",
                    "match_clock_sec": 3100.0,
                    "start_x": 107.0,
                    "start_y": 42.0,
                },
                {
                    "event_id": "adv_u2_2",
                    "match_id": "eval_adv_unk_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Notts County",
                    "player_name": "Macaulay Langstaff",
                    "match_clock_sec": 4500.0,
                    "start_x": 112.0,
                    "start_y": 40.0,
                },
            ],
            "question": "Verify scoreline and possession for Wrexham AFC vs Notts County.",
        },
        # 2x High-impact red card + penalty swing
        {
            "case_id": "adv_penalty_red_card_swing",
            "category": "adversarial_high_impact",
            "match_id": "eval_adv_hi_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Manchester United",
            "away_team": "Newcastle",
            "events": [
                {
                    "event_id": "adv_h1_1",
                    "match_id": "eval_adv_hi_1",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "RED_CARD",
                    "team_name": "Newcastle",
                    "player_name": "Bruno Guimaraes",
                    "match_clock_sec": 1800.0,
                    "start_x": 62.0,
                    "start_y": 38.0,
                },
                {
                    "event_id": "adv_h1_2",
                    "match_id": "eval_adv_hi_1",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PENALTY",
                    "team_name": "Manchester United",
                    "player_name": "Bruno Fernandes",
                    "match_clock_sec": 1920.0,
                    "start_x": 108.0,
                    "start_y": 40.0,
                },
                {
                    "event_id": "adv_h1_3",
                    "match_id": "eval_adv_hi_1",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Manchester United",
                    "player_name": "Bruno Fernandes",
                    "match_clock_sec": 1922.0,
                    "start_x": 108.0,
                    "start_y": 40.0,
                },
            ],
            "question": "Analyze the red card and penalty impact on the scoreline.",
        },
        {
            "case_id": "adv_100_pct_possession_dominance",
            "category": "adversarial_high_impact",
            "match_id": "eval_adv_hi_2",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Manchester City",
            "away_team": "Everton",
            "events": [
                {
                    "event_id": "adv_h2_1",
                    "match_id": "eval_adv_hi_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "PASS",
                    "team_name": "Manchester City",
                    "player_name": "Rodri",
                    "match_clock_sec": 120.0,
                    "start_x": 70.0,
                    "start_y": 40.0,
                },
                {
                    "event_id": "adv_h2_2",
                    "match_id": "eval_adv_hi_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Manchester City",
                    "player_name": "Erling Haaland",
                    "match_clock_sec": 480.0,
                    "start_x": 115.0,
                    "start_y": 39.0,
                },
            ],
            "question": "Summarize scoreline and possession dominance.",
        },
    ]

    for adv in adversarial:
        adv["events"] = [
            MatchEvent.model_validate(ev).model_dump(mode="json") for ev in adv["events"]
        ]
        adv["expected_score"] = {
            "home": sum(
                1 for e in adv["events"] if e["event_type"] == "GOAL" and e["team_name"] == adv["home_team"]
            ),
            "away": sum(
                1 for e in adv["events"] if e["event_type"] == "GOAL" and e["team_name"] == adv["away_team"]
            ),
        }

    return scenarios + adversarial


def _grade_facts_independently(verdict: str, facts: dict[str, Any]) -> bool:
    text = verdict.lower()
    home_team = str(facts["home_team"]).lower()
    away_team = str(facts["away_team"]).lower()
    if home_team not in text or away_team not in text:
        return False

    hs = int(facts["home_score"])
    aws = int(facts["away_score"])
    if re.search(rf"\b{hs}\s*(?:[-–—]|to)\s*{aws}\b", verdict, re.IGNORECASE) is None:
        return False

    hp = round(float(facts["home_event_share_pct"]), 1)
    hp_forms = [f"{hp:.1f}", str(int(hp)) if hp.is_integer() else None]
    if not any(re.search(rf"(?<!\d){re.escape(form)}\s*%", verdict, re.IGNORECASE) for form in hp_forms if form):
        return False

    final_third = int(facts["final_third_entries"])
    if not re.search(
        rf"\b{final_third}\b[^.;]{{0,40}}final[- ]third entries?",
        text,
        re.IGNORECASE,
    ) and not re.search(
        rf"final[- ]third entries?[^\d]{{0,40}}\b{final_third}\b",
        text,
        re.IGNORECASE,
    ):
        return False

    return True


async def run_evaluation(
    session_factory: async_sessionmaker[AsyncSession],
    llm: TacticalLLM | None = None,
    mode: str = "deterministic",
) -> EvalResults:
    if llm is not None:
        active_llm = llm
    elif mode == "deterministic":
        active_llm = DeterministicLLM()
    else:
        active_llm = get_tactical_llm()

    scenarios = _build_40_scenarios()
    results: list[EvalCaseResult] = []

    for item in scenarios:
        match_id = item["match_id"]
        async with session_factory() as s:
            for ev in item["events"]:
                await ingest_event_idempotent(
                    s,
                    ev,
                    home_team=item["home_team"],
                    away_team=item["away_team"],
                )
            if item["events"]:
                seed_vec = await active_llm.embed(
                    f"{item['home_team']} vs {item['away_team']} tactical context"
                )
                await save_tactical_summary(
                    s,
                    match_id=match_id,
                    trigger_event_id=f"{match_id}_seed",
                    trigger_event_type="SNAPSHOT",
                    match_clock_sec=60.0,
                    verdict_text=f"Prior benchmark for {item['home_team']} vs {item['away_team']}.",
                    structured_json={"seed": True},
                    embedding=seed_vec,
                    embedding_model=active_llm.model_name,
                )

        t0 = time.perf_counter()
        async with session_factory() as s:
            graph = build_tactical_graph(s, llm=active_llm)
            state = await graph.ainvoke({"match_id": match_id, "question": item["question"]})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        facts = state["exact_facts"]
        expected = item["expected_score"]
        assert int(facts["home_score"]) == expected["home"], (
            f"{item['case_id']}: expected home_score={expected['home']}, got {facts['home_score']}"
        )
        assert int(facts["away_score"]) == expected["away"], (
            f"{item['case_id']}: expected away_score={expected['away']}, got {facts['away_score']}"
        )
        verdict = state.get("verdict_text", "")
        source_mode = str(state.get("source_mode", "deterministic_grounded"))
        fact_exact = _grade_facts_independently(verdict, facts)
        provider_fallback = bool(state.get("provider_fallback", False))
        verification_fallback = bool(state.get("verification_fallback", False))
        offline_deterministic = (
            mode == "deterministic"
            and source_mode == "deterministic_grounded"
            and not provider_fallback
        )
        used_fallback = provider_fallback or verification_fallback

        results.append(
            EvalCaseResult(
                case_id=item["case_id"],
                category=item["category"],
                match_id=match_id,
                source_mode=source_mode,
                fact_exact=fact_exact,
                provider_fallback=provider_fallback,
                verification_fallback=verification_fallback,
                offline_deterministic=offline_deterministic,
                used_fallback=used_fallback,
                latency_ms=round(latency_ms, 2),
            )
        )

    total = len(results)
    fact_exactness = sum(1 for r in results if r.fact_exact) / total if total else 0.0
    real_llm_rate = (
        sum(1 for r in results if r.source_mode != "deterministic_grounded") / total
        if total
        else 0.0
    )
    fallback_rate = sum(1 for r in results if r.used_fallback) / total if total else 1.0
    provider_fallback_rate = (
        sum(1 for r in results if r.provider_fallback) / total if total else 1.0
    )
    verification_fallback_rate = (
        sum(1 for r in results if r.verification_fallback) / total if total else 1.0
    )
    offline_deterministic_rate = (
        sum(1 for r in results if r.offline_deterministic) / total if total else 0.0
    )
    latencies = sorted(r.latency_ms for r in results)
    p50_latency = statistics.median(latencies) if latencies else 0.0
    p95_idx = max(0, int(0.95 * (len(latencies) - 1)))
    p95_latency = latencies[p95_idx] if latencies else 0.0

    max_fallback = 0.0 if mode == "deterministic" else 0.15
    min_real_llm = 0.0 if mode == "deterministic" else 0.85
    passed = (
        fact_exactness == 1.0
        and fallback_rate <= max_fallback
        and real_llm_rate >= min_real_llm
    )

    return EvalResults(
        mode=mode,
        model_name=active_llm.model_name,
        prompt_version=PROMPT_VERSION,
        total_cases=total,
        fact_exactness=round(fact_exactness, 4),
        real_llm_rate=round(real_llm_rate, 4),
        fallback_rate=round(fallback_rate, 4),
        provider_fallback_rate=round(provider_fallback_rate, 4),
        verification_fallback_rate=round(verification_fallback_rate, 4),
        offline_deterministic_rate=round(offline_deterministic_rate, 4),
        p50_latency_ms=round(p50_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        passed=passed,
        cases=results,
    )


async def _async_main(db_url: str, output_path: Path, mode: str, strict: bool) -> int:
    if mode == "live" and not os.getenv("FOUNDRY_PROJECT_ENDPOINT"):
        print("FOUNDRY_PROJECT_ENDPOINT is required when --mode live is set.", file=sys.stderr)
        return 1

    base_url = make_url(db_url)
    admin_url = base_url.set(database="postgres")
    temp_db = f"tactical_eval_{uuid.uuid4().hex[:10]}"
    temp_url = base_url.set(database=temp_db)

    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    async with admin_engine.connect() as conn:
        await conn.execute(text(f'CREATE DATABASE "{temp_db}"'))
    await admin_engine.dispose()

    engine = create_async_engine(temp_url, echo=False)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)

        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        report = await run_evaluation(factory, mode=mode)
    finally:
        await engine.dispose()
        cleanup_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
        async with cleanup_engine.connect() as conn:
            await conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    f"WHERE datname = '{temp_db}' AND pid <> pg_backend_pid()"
                )
            )
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{temp_db}"'))
        await cleanup_engine.dispose()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    summary = {k: v for k, v in asdict(report).items() if k != "cases"}
    print(json.dumps(summary, indent=2))

    if strict and not report.passed:
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 40-scenario tactical evaluation suite.")
    parser.add_argument("--db-url", default=DEFAULT_DB_URL)
    parser.add_argument("--output", default="evals/report.json")
    parser.add_argument("--mode", choices=["deterministic", "live"], default="deterministic")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    sys.exit(asyncio.run(_async_main(args.db_url, Path(args.output), args.mode, args.strict)))


if __name__ == "__main__":
    main()