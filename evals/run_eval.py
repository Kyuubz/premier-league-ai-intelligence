from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agent.foundry_client import get_tactical_llm
from src.agent.llm_seam import TacticalLLM
from src.agent.tactical_graph import build_tactical_graph
from src.db.models import Base
from src.db.repository import ingest_event_idempotent, save_tactical_summary
from src.db.session import DATABASE_URL as DEFAULT_DB_URL


@dataclass
class EvalCaseResult:
    case_id: str
    match_id: str
    scoreline_grounded: bool
    no_hallucination: bool
    retrieved_relevant: bool
    latency_ms: float


@dataclass
class EvalReport:
    model_name: str
    total_cases: int
    grounding_rate: float
    hallucination_rate: float
    vector_recall_at_3: float
    p95_latency_ms: float
    passed: bool
    cases: list[EvalCaseResult]


def _load_real_match_slices(max_matches: int = 3) -> list[dict[str, Any]]:
    raw_dir = Path("data/raw/wc2018")
    parquet_files = sorted(raw_dir.glob("*.parquet")) if raw_dir.exists() else []
    slices: list[dict[str, Any]] = []

    for pf in parquet_files[:max_matches]:
        df = pd.read_parquet(pf)
        if df.empty:
            continue
        match_id = f"eval_{pf.stem}"
        teams = [str(t) for t in df["team"].dropna().unique()[:2]] if "team" in df.columns else []
        home_team = teams[0] if len(teams) > 0 else "Home"
        away_team = teams[1] if len(teams) > 1 else "Away"

        events: list[dict[str, Any]] = []
        for idx, row in df.head(40).iterrows():
            etype = str(row.get("type", "PASS")).upper().replace(" ", "_")
            events.append(
                {
                    "event_id": f"{match_id}_evt_{idx}",
                    "match_id": match_id,
                    "event_type": etype,
                    "team_name": str(row.get("team", home_team)),
                    "player_name": str(row.get("player", "Unknown")),
                    "match_clock_sec": float(idx * 15.0),
                    "start_x": 60.0,
                    "start_y": 40.0,
                }
            )
        slices.append(
            {
                "case_id": f"wc2018_{pf.stem}",
                "match_id": match_id,
                "home_team": home_team,
                "away_team": away_team,
                "events": events,
                "question": f"Assess tactical momentum and scoreline for {home_team} vs {away_team}.",
            }
        )

    if slices:
        return slices

    return [
        {
            "case_id": "wc2018_final_checkpoint",
            "match_id": "eval_wc2018_final",
            "home_team": "France",
            "away_team": "Croatia",
            "events": [
                {
                    "event_id": "eval_wc_1",
                    "match_id": "eval_wc2018_final",
                    "event_type": "GOAL",
                    "team_name": "France",
                    "player_name": "Antoine Griezmann",
                    "match_clock_sec": 1080.0,
                    "start_x": 108.0,
                    "start_y": 40.0,
                },
                {
                    "event_id": "eval_wc_2",
                    "match_id": "eval_wc2018_final",
                    "event_type": "GOAL",
                    "team_name": "Croatia",
                    "player_name": "Ivan Perisic",
                    "match_clock_sec": 1680.0,
                    "start_x": 104.0,
                    "start_y": 32.0,
                },
                {
                    "event_id": "eval_wc_3",
                    "match_id": "eval_wc2018_final",
                    "event_type": "GOAL",
                    "team_name": "France",
                    "player_name": "Paul Pogba",
                    "match_clock_sec": 3540.0,
                    "start_x": 101.0,
                    "start_y": 42.0,
                },
            ],
            "question": "What is the current scoreline and attacking momentum between France and Croatia?",
        },
        {
            "case_id": "wc2018_semi_checkpoint",
            "match_id": "eval_wc2018_semi",
            "home_team": "Croatia",
            "away_team": "England",
            "events": [
                {
                    "event_id": "eval_semi_1",
                    "match_id": "eval_wc2018_semi",
                    "event_type": "GOAL",
                    "team_name": "England",
                    "player_name": "Kieran Trippier",
                    "match_clock_sec": 300.0,
                    "start_x": 98.0,
                    "start_y": 45.0,
                },
                {
                    "event_id": "eval_semi_2",
                    "match_id": "eval_wc2018_semi",
                    "event_type": "GOAL",
                    "team_name": "Croatia",
                    "player_name": "Ivan Perisic",
                    "match_clock_sec": 4080.0,
                    "start_x": 113.0,
                    "start_y": 38.0,
                },
            ],
            "question": "Summarize scoreline and pressing balance for Croatia vs England.",
        },
    ]


async def run_evaluation(
    session_factory: async_sessionmaker[AsyncSession],
    llm: TacticalLLM | None = None,
) -> EvalReport:
    active_llm = llm or get_tactical_llm()
    slices = _load_real_match_slices()
    results: list[EvalCaseResult] = []

    for item in slices:
        match_id = item["match_id"]
        async with session_factory() as s:
            for ev in item["events"]:
                await ingest_event_idempotent(
                    s,
                    ev,
                    home_team=item["home_team"],
                    away_team=item["away_team"],
                )
            seed_vec = await active_llm.embed(f"{item['home_team']} vs {item['away_team']} goal momentum")
            await save_tactical_summary(
                s,
                match_id=match_id,
                trigger_event_id=f"{match_id}_seed",
                trigger_event_type="GOAL",
                match_clock_sec=60.0,
                verdict_text=f"Prior tactical benchmark for {item['home_team']} vs {item['away_team']}.",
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
        verdict = state.get("verdict_text") or (state.get("briefing") or {}).get("verdict_text", "")
        retrieved = state.get("similar_moments", [])

        scoreline_grounded = facts["scoreline"] in verdict and (
            item["home_team"] in verdict or item["away_team"] in verdict
        )
        no_hallucination = (
            state.get("source_mode") != "deterministic_fallback"
            or "unverified" not in verdict.lower()
        )
        retrieved_relevant = len(retrieved) >= 1

        results.append(
            EvalCaseResult(
                case_id=item["case_id"],
                match_id=match_id,
                scoreline_grounded=scoreline_grounded,
                no_hallucination=no_hallucination,
                retrieved_relevant=retrieved_relevant,
                latency_ms=round(latency_ms, 2),
            )
        )

    total = len(results)
    grounding_rate = sum(1 for r in results if r.scoreline_grounded) / total if total else 0.0
    hallucination_rate = sum(1 for r in results if not r.no_hallucination) / total if total else 1.0
    vector_recall = sum(1 for r in results if r.retrieved_relevant) / total if total else 0.0
    sorted_lat = sorted(r.latency_ms for r in results)
    p95_idx = max(0, int(0.95 * (len(sorted_lat) - 1)))
    p95_latency = sorted_lat[p95_idx] if sorted_lat else 0.0

    passed = grounding_rate == 1.0 and hallucination_rate == 0.0 and vector_recall >= 0.80
    return EvalReport(
        model_name=active_llm.model_name,
        total_cases=total,
        grounding_rate=round(grounding_rate, 4),
        hallucination_rate=round(hallucination_rate, 4),
        vector_recall_at_3=round(vector_recall, 4),
        p95_latency_ms=round(p95_latency, 2),
        passed=passed,
        cases=results,
    )


async def _async_main(db_url: str, output_path: Path, strict: bool) -> int:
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
        report = await run_evaluation(factory)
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
    print(json.dumps(asdict(report), indent=2))

    if strict and not report.passed:
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tactical RAG evaluation suite.")
    parser.add_argument("--db-url", default=DEFAULT_DB_URL)
    parser.add_argument("--output", default="evals/report.json")
    parser.add_argument("--strict", action="store_true", default=True)
    args = parser.parse_args()
    sys.exit(asyncio.run(_async_main(args.db_url, Path(args.output), args.strict)))


if __name__ == "__main__":
    main()