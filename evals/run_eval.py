from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any
import uuid

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from scripts.generator import generate_synthetic_stream
from src.agent.foundry_client import get_tactical_llm
from src.agent.llm_seam import DeterministicLLM, TacticalLLM
from src.agent.tactical_graph import PROMPT_VERSION, build_tactical_graph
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


@dataclass(frozen=True)
class FixtureExpectation:
    match_id: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    event_count: int
    final_third_entries: int
    home_event_share_pct: float
    away_event_share_pct: float
    distractor_teams: tuple[str, ...] = ()
    expected_relevant_moment_ids: tuple[str, ...] = ()
    forbidden_isolation_moment_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class IndependentGradeBreakdown:
    score_correct: bool
    event_count_correct: bool
    team_attribution_correct: bool
    no_unsupported_claims: bool
    retrieval_relevant: bool

    @property
    def fact_exact(self) -> bool:
        return (
            self.score_correct
            and self.event_count_correct
            and self.team_attribution_correct
            and self.no_unsupported_claims
        )


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    match_id: str
    source_mode: str
    score_correct: bool
    event_count_correct: bool
    team_attribution_correct: bool
    no_unsupported_claims: bool
    retrieval_relevant: bool
    tactical_usefulness_status: str
    fact_exact: bool
    provider_fallback: bool
    verification_fallback: bool
    offline_deterministic: bool
    used_fallback: bool
    latency_ms: float


@dataclass
class EvalResults:
    mode: str
    evidence_scope: str
    model_name: str
    prompt_version: str
    total_cases: int
    fact_exactness: float
    score_accuracy: float
    event_count_accuracy: float
    team_attribution_accuracy: float
    unsupported_claim_free_rate: float
    retrieval_relevance_rate: float
    retrieval_eval_method: str
    adversarial_probe_catch_rate: float
    real_llm_rate: float
    fallback_rate: float
    provider_fallback_rate: float
    verification_fallback_rate: float
    offline_deterministic_rate: float
    model_usage: dict[str, Any]
    tactical_usefulness: dict[str, Any]
    p50_latency_ms: float
    p95_latency_ms: float
    passed: bool
    cases: list[EvalCaseResult]


def compute_fixture_expectation(item: dict[str, Any]) -> FixtureExpectation:
    """Derive ground-truth facts strictly from the raw fixture input, independent of app code."""
    events: list[dict[str, Any]] = item["events"]
    home_team = str(item["home_team"])
    away_team = str(item["away_team"])

    home_score = sum(
        1 for e in events if e["event_type"] == "GOAL" and e["team_name"] == home_team
    )
    away_score = sum(
        1 for e in events if e["event_type"] == "GOAL" and e["team_name"] == away_team
    )
    event_count = len(events)
    final_third_entries = sum(1 for e in events if float(e.get("start_x", 0.0)) >= 80.0)

    if event_count == 0:
        home_pct, away_pct = 50.0, 50.0
    else:
        home_ev = sum(1 for e in events if e["team_name"] == home_team)
        away_ev = sum(1 for e in events if e["team_name"] == away_team)
        total_ev = home_ev + away_ev
        if total_ev <= 0:
            home_pct, away_pct = 50.0, 50.0
        else:
            home_pct = round(100.0 * home_ev / total_ev, 1)
            away_pct = round(100.0 - home_pct, 1)

    return FixtureExpectation(
        match_id=str(item["match_id"]),
        home_team=home_team,
        away_team=away_team,
        home_score=home_score,
        away_score=away_score,
        event_count=event_count,
        final_third_entries=final_third_entries,
        home_event_share_pct=home_pct,
        away_event_share_pct=away_pct,
        distractor_teams=tuple(item.get("distractor_teams", ())),
        expected_relevant_moment_ids=tuple(item.get("expected_relevant_moment_ids", ())),
        forbidden_isolation_moment_ids=tuple(item.get("forbidden_isolation_moment_ids", ())),
    )


def _attach_labelled_moments(item: dict[str, Any]) -> None:
    match_id = item["match_id"]
    home = item["home_team"]
    away = item["away_team"]
    events = item["events"]

    cross_match_id = f"{match_id}_cross_fixture_distractor"
    wrong_model_id = f"{match_id}_wrong_embed_distractor"
    offtopic_id = f"{match_id}_offtopic_distractor"

    if not events:
        item["labelled_moments"] = [
            {
                "match_id": f"{match_id}_other",
                "trigger_event_id": cross_match_id,
                "trigger_event_type": "GOAL",
                "match_clock_sec": 120.0,
                "verdict_text": "Unrelated fixture goal in another stadium.",
                "relevant": False,
                "embedding_model_override": None,
            }
        ]
        item["expected_relevant_moment_ids"] = []
        item["forbidden_isolation_moment_ids"] = [cross_match_id]
        return

    rel_id = f"{match_id}_rel_tactical"
    rel_text = item.get(
        "relevant_moment_text",
        (
            f"Tactical precedent for {home} vs {away}: {home} and {away} contested "
            f"final-third territory and pressing triggers around the scoreline."
        ),
    )
    item["labelled_moments"] = [
        {
            "match_id": match_id,
            "trigger_event_id": rel_id,
            "trigger_event_type": "SNAPSHOT",
            "match_clock_sec": 60.0,
            "verdict_text": rel_text,
            "relevant": True,
            "embedding_model_override": None,
        },
        {
            "match_id": f"{match_id}_other",
            "trigger_event_id": cross_match_id,
            "trigger_event_type": "GOAL",
            "match_clock_sec": 95.0,
            "verdict_text": f"Cross-match distractor mentioning {home} vs {away} scoreline.",
            "relevant": False,
            "embedding_model_override": None,
        },
        {
            "match_id": match_id,
            "trigger_event_id": wrong_model_id,
            "trigger_event_type": "SNAPSHOT",
            "match_clock_sec": 75.0,
            "verdict_text": f"Incompatible vector space row for {home} vs {away}.",
            "relevant": False,
            "embedding_model_override": "legacy-incompatible-embed-v0",
        },
        {
            "match_id": match_id,
            "trigger_event_id": offtopic_id,
            "trigger_event_type": "NOTE",
            "match_clock_sec": 15.0,
            "verdict_text": (
                "Broadcast camera calibration, turf watering schedule, and turnstile "
                "ticketing maintenance completed prior to stadium gates opening."
            ),
            "relevant": False,
            "embedding_model_override": None,
            "semantic_only": True,
        },
    ]
    item["expected_relevant_moment_ids"] = [rel_id]
    item["forbidden_isolation_moment_ids"] = [cross_match_id, wrong_model_id]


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
        scenario = {
            "case_id": f"seeded_{seed}_{home.lower()}_{away.lower()}",
            "category": "seeded_generator",
            "match_id": match_id,
            "home_team": home,
            "away_team": away,
            "expected_score": {"home": home_goals, "away": away_goals},
            "events": events,
            "question": QUESTIONS[idx % len(QUESTIONS)],
        }
        _attach_labelled_moments(scenario)
        scenarios.append(scenario)

    assert seeded_goal_count > 0, "Seeded generator scenarios must not all be 0-0"

    # 8 adversarial scenarios: 0-0 & 2-2 ties, zero-event matches, unknown teams, high-impact swings
    adversarial: list[dict[str, Any]] = [
        {
            "case_id": "adv_tie_0_0_stalemate",
            "category": "adversarial_tie",
            "match_id": "eval_adv_tie_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Arsenal",
            "away_team": "Liverpool",
            "relevant_moment_text": (
                "Arsenal and Liverpool remained locked at 0-0 with midfield passes "
                "contained outside the final third."
            ),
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
            "relevant_moment_text": (
                "Chelsea and Tottenham traded box finishes to reach a 2-2 draw "
                "after Tottenham's late equalizer."
            ),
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
                    "player_name": "Dominic Solanke",
                    "match_clock_sec": 2100.0,
                    "start_x": 112.0,
                    "start_y": 40.0,
                },
                {
                    "event_id": "adv_t2_3",
                    "match_id": "eval_adv_tie_2",
                    "timestamp": "2026-12-01T15:00:00+00:00",
                    "event_type": "GOAL",
                    "team_name": "Chelsea",
                    "player_name": "Nicolas Jackson",
                    "match_clock_sec": 3900.0,
                    "start_x": 114.0,
                    "start_y": 38.0,
                },
                {
                    "event_id": "adv_t2_4",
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
        {
            "case_id": "adv_unknown_team_query",
            "category": "adversarial_unknown_team",
            "match_id": "eval_adv_unk_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "AFC Richmond",
            "away_team": "West Ham",
            "distractor_teams": ["Real Madrid"],
            "relevant_moment_text": (
                "AFC Richmond broke through West Ham's back line to score via Jamie Tartt."
            ),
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
            "relevant_moment_text": (
                "Wrexham AFC and Notts County traded penalty-box goals for a 1-1 scoreline."
            ),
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
        {
            "case_id": "adv_penalty_red_card_swing",
            "category": "adversarial_high_impact",
            "match_id": "eval_adv_hi_1",
            "timestamp": "2026-12-01T15:00:00+00:00",
            "home_team": "Manchester United",
            "away_team": "Newcastle",
            "relevant_moment_text": (
                "Newcastle's red card preceded Manchester United converting a penalty "
                "to take a 1-0 lead."
            ),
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
            "relevant_moment_text": (
                "Manchester City monopolized ball progression with 100% event share "
                "and an early Haaland finish against Everton."
            ),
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
                1
                for e in adv["events"]
                if e["event_type"] == "GOAL" and e["team_name"] == adv["home_team"]
            ),
            "away": sum(
                1
                for e in adv["events"]
                if e["event_type"] == "GOAL" and e["team_name"] == adv["away_team"]
            ),
        }
        _attach_labelled_moments(adv)

    return scenarios + adversarial


def _extract_metric_mentions(text: str, label_regex: str) -> list[float]:
    before = re.findall(rf"(?<!\d)(\d+(?:\.\d+)?)\s+(?:{label_regex})", text, re.IGNORECASE)
    after = re.findall(
        rf"(?:{label_regex})\s*(?::|=|of|at|is|are)?\s*(?<!\d)(\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    return [round(float(v), 1) for v in (*before, *after)]


def _check_score_correctness(
    verdict: str,
    expected: FixtureExpectation,
    *,
    exact_facts: dict[str, Any] | None = None,
    factual_claims: dict[str, Any] | None = None,
) -> bool:
    if exact_facts is not None:
        if int(exact_facts.get("home_score", -1)) != expected.home_score:
            return False
        if int(exact_facts.get("away_score", -1)) != expected.away_score:
            return False

    if factual_claims is not None:
        if int(factual_claims.get("home_score", -1)) != expected.home_score:
            return False
        if int(factual_claims.get("away_score", -1)) != expected.away_score:
            return False

    hs, aws = expected.home_score, expected.away_score
    if re.search(rf"\b{hs}\s*(?:[-\u2013\u2014]|to)\s*{aws}\b", verdict, re.IGNORECASE) is None:
        return False

    if hs != aws:
        swapped = re.compile(
            rf"\b{re.escape(expected.away_team)}\b\s+{hs}\s*(?:[-\u2013\u2014]|to)\s*{aws}\s+"
            rf"\b{re.escape(expected.home_team)}\b",
            re.IGNORECASE,
        )
        if swapped.search(verdict):
            return False

    return True


def _check_event_count_correctness(
    verdict: str,
    expected: FixtureExpectation,
    *,
    exact_facts: dict[str, Any] | None = None,
    factual_claims: dict[str, Any] | None = None,
    require_event_count_mention: bool = True,
) -> bool:
    if exact_facts is not None:
        if int(exact_facts.get("verified_event_count", -1)) != expected.event_count:
            return False
        if int(exact_facts.get("final_third_entries", -1)) != expected.final_third_entries:
            return False

    if factual_claims is not None:
        if int(factual_claims.get("verified_event_count", -1)) != expected.event_count:
            return False
        if int(factual_claims.get("final_third_entries", -1)) != expected.final_third_entries:
            return False

    ft_mentions = _extract_metric_mentions(
        verdict,
        r"final[-\s]third entries?|entries?\s+(?:in|into|through)\s+(?:the\s+)?final[-\s]third",
    )
    if not ft_mentions and factual_claims is None:
        return False
    if any(val != float(expected.final_third_entries) for val in ft_mentions):
        return False

    ev_mentions = _extract_metric_mentions(
        verdict,
        r"(?:tracked|verified)\s+(?:actions?|events?)",
    )
    if require_event_count_mention and not ev_mentions and factual_claims is None:
        return False
    if any(val != float(expected.event_count) for val in ev_mentions):
        return False

    return True


def _check_team_attribution(
    verdict: str,
    expected: FixtureExpectation,
    *,
    extra_texts: tuple[str, ...] = (),
    factual_claims: dict[str, Any] | None = None,
) -> bool:
    lowered = verdict.lower()
    if expected.home_team.lower() not in lowered or expected.away_team.lower() not in lowered:
        return False

    if factual_claims is not None:
        if str(factual_claims.get("home_team")) != expected.home_team:
            return False
        if str(factual_claims.get("away_team")) != expected.away_team:
            return False
        if round(float(factual_claims.get("home_event_share_pct", -1.0)), 1) != expected.home_event_share_pct:
            return False
        if round(float(factual_claims.get("away_event_share_pct", -1.0)), 1) != expected.away_event_share_pct:
            return False

    hp = expected.home_event_share_pct
    hp_forms = [f"{hp:.1f}", str(int(hp)) if hp.is_integer() else None]
    if not any(
        re.search(rf"(?<!\d){re.escape(form)}\s*%", verdict, re.IGNORECASE)
        for form in hp_forms
        if form
    ):
        return False

    combined = " ".join((verdict, *extra_texts))

    if expected.home_event_share_pct != expected.away_event_share_pct:
        for team_name, exp_pct in (
            (expected.home_team, expected.home_event_share_pct),
            (expected.away_team, expected.away_event_share_pct),
        ):
            before_team = re.finditer(
                rf"\b{re.escape(team_name)}\b"
                rf"(?:\s*(?::|at|with|holding|holds|on|owns|controlling|controls))?"
                rf"\s+(\d+(?:\.\d+)?)\s*%",
                combined,
                re.IGNORECASE,
            )
            after_team = re.finditer(
                rf"(?<!\d)(\d+(?:\.\d+)?)\s*%\s+(?:for|to|by)\s+\b{re.escape(team_name)}\b",
                combined,
                re.IGNORECASE,
            )
            for match in (*before_team, *after_team):
                if match.re.pattern.startswith(rf"\b{re.escape(team_name)}\b"):
                    prefix = (
                        combined[max(0, match.start() - 24):match.start()]
                        + team_name
                    )
                    if re.search(
                        rf"\b\d+\s*[-\u2013\u2014]\s*\d+\s+\b{re.escape(team_name)}\b\s*$",
                        prefix,
                        re.IGNORECASE,
                    ):
                        continue
                if round(float(match.group(1)), 1) != exp_pct:
                    return False

    if expected.home_score != expected.away_score:
        trailing = (
            expected.away_team if expected.home_score > expected.away_score else expected.home_team
        )
        if re.search(
            rf"\b{re.escape(trailing)}\b\s+(?:lead|leads|leading|ahead|won)\b",
            combined,
            re.IGNORECASE,
        ):
            return False

    for distractor in expected.distractor_teams:
        if factual_claims is not None and distractor.lower() in json.dumps(factual_claims).lower():
            return False
        if re.search(
            rf"\b{re.escape(distractor)}\b\s+\d+\s*[-\u2013\u2014]\s*\d+"
            rf"|\d+\s*[-\u2013\u2014]\s*\d+\s+\b{re.escape(distractor)}\b"
            rf"|\b{re.escape(distractor)}\b\s+(?:scored|lead|leads|leading|ahead|holding|holds)\b",
            combined,
            re.IGNORECASE,
        ):
            return False

    return True


def _check_no_unsupported_claims(
    texts: tuple[str, ...],
    expected: FixtureExpectation,
    *,
    retrieved_count: int = 0,
) -> bool:
    allowed_numbers: set[float] = {
        float(expected.home_score),
        float(expected.away_score),
        round(expected.home_event_share_pct, 1),
        round(expected.away_event_share_pct, 1),
        float(expected.event_count),
        float(expected.final_third_entries),
        float(retrieved_count),
    }
    for val in list(allowed_numbers):
        if val.is_integer():
            allowed_numbers.add(float(int(val)))

    allowed_pcts = {
        round(expected.home_event_share_pct, 1),
        round(expected.away_event_share_pct, 1),
    }

    for raw_text in texts:
        if not raw_text:
            continue
        # Reject ungrounded football metrics absent from the telemetry schema
        if re.search(r"\bxg\b|expected goals|\b\d+\s*(?:st|nd|rd|th)\s+minute\b", raw_text, re.IGNORECASE):
            return False

        for pct_match in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?)\s*%", raw_text):
            if round(float(pct_match.group(1)), 1) not in allowed_pcts:
                return False

        scrubbed = raw_text
        for club in (expected.home_team, expected.away_team, *expected.distractor_teams):
            if club:
                scrubbed = re.sub(re.escape(club), "TEAM", scrubbed, flags=re.IGNORECASE)

        for token in re.findall(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?", scrubbed):
            if round(float(token), 1) not in allowed_numbers:
                return False

    return True


def _check_retrieval_relevance(
    similar_moments: list[dict[str, Any]],
    expected: FixtureExpectation,
    *,
    semantic_ranking_enabled: bool,
) -> bool:
    retrieved_ids = [str(m.get("trigger_event_id", "")) for m in similar_moments]
    if not set(retrieved_ids).isdisjoint(expected.forbidden_isolation_moment_ids):
        return False

    if not expected.expected_relevant_moment_ids:
        return retrieved_ids == []

    if semantic_ranking_enabled:
        return bool(retrieved_ids) and retrieved_ids[0] in expected.expected_relevant_moment_ids

    return set(expected.expected_relevant_moment_ids).issubset(retrieved_ids)


def grade_case_independently(
    state: dict[str, Any],
    expected: FixtureExpectation,
    *,
    semantic_ranking_enabled: bool,
) -> IndependentGradeBreakdown:
    verdict = str(state.get("verdict_text", ""))
    attacker_thesis = str(state.get("attacker_thesis", ""))
    defender_thesis = str(state.get("defender_thesis", ""))
    exact_facts = state.get("exact_facts")
    factual_claims = state.get("factual_claims")
    similar_moments = state.get("similar_moments") or []

    score_ok = _check_score_correctness(
        verdict,
        expected,
        exact_facts=exact_facts,
        factual_claims=factual_claims,
    )
    count_ok = _check_event_count_correctness(
        verdict,
        expected,
        exact_facts=exact_facts,
        factual_claims=factual_claims,
    )
    team_ok = _check_team_attribution(
        verdict,
        expected,
        extra_texts=(attacker_thesis, defender_thesis),
        factual_claims=factual_claims,
    )
    claims_ok = _check_no_unsupported_claims(
        (verdict, attacker_thesis, defender_thesis),
        expected,
        retrieved_count=len(similar_moments),
    )
    retrieval_ok = _check_retrieval_relevance(
        similar_moments,
        expected,
        semantic_ranking_enabled=semantic_ranking_enabled,
    )
    return IndependentGradeBreakdown(
        score_correct=score_ok,
        event_count_correct=count_ok,
        team_attribution_correct=team_ok,
        no_unsupported_claims=claims_ok,
        retrieval_relevant=retrieval_ok,
    )


def _grade_facts_independently(verdict: str, facts: dict[str, Any]) -> bool:
    """Standalone prose grader retained for direct unit-test counterexample checks."""
    home_pct = round(float(facts["home_event_share_pct"]), 1)
    away_pct = round(float(facts.get("away_event_share_pct", 100.0 - home_pct)), 1)
    has_event_count = "verified_event_count" in facts
    expected = FixtureExpectation(
        match_id=str(facts.get("match_id", "unit")),
        home_team=str(facts["home_team"]),
        away_team=str(facts["away_team"]),
        home_score=int(facts["home_score"]),
        away_score=int(facts["away_score"]),
        event_count=int(facts.get("verified_event_count", 0)),
        final_third_entries=int(facts["final_third_entries"]),
        home_event_share_pct=home_pct,
        away_event_share_pct=away_pct,
        distractor_teams=tuple(facts.get("distractor_teams", ())),
    )
    return (
        _check_score_correctness(verdict, expected)
        and _check_event_count_correctness(
            verdict, expected, require_event_count_mention=has_event_count
        )
        and _check_team_attribution(verdict, expected)
        and _check_no_unsupported_claims((verdict,), expected)
    )


def run_adversarial_unsupported_claim_probes() -> float:
    """Explicit negative-control probes ensuring unsupported/misattributed claims fail."""
    ref = FixtureExpectation(
        match_id="probe_match",
        home_team="Arsenal",
        away_team="Chelsea",
        home_score=2,
        away_score=1,
        event_count=12,
        final_third_entries=4,
        home_event_share_pct=60.0,
        away_event_share_pct=40.0,
        distractor_teams=("Real Madrid",),
    )
    bad_verdicts = [
        # Swapped allowed numbers: 12 attached to final-third entries instead of 4
        "Arsenal 2-1 Chelsea with 60.0% event share, 12 tracked actions, and 12 final-third entries.",
        # Swapped team percentage attribution: 60% given to Chelsea
        "Arsenal 2-1 Chelsea with Chelsea holding 60.0% event share across 12 tracked actions and 4 final-third entries.",
        # Swapped scoreline teams
        "Chelsea 2-1 Arsenal with Arsenal at 60.0% event share across 12 tracked actions and 4 final-third entries.",
        # Contradictory trailing-team leader claim
        "Arsenal 2-1 Chelsea with 60.0% event share, 12 tracked actions, and 4 final-third entries; Chelsea leads.",
        # Unsupported xG statistic
        "Arsenal 2-1 Chelsea with 60.0% event share, 12 tracked actions, 4 final-third entries, and 2.0 xG.",
        # Fabricated minute claim
        "Arsenal 2-1 Chelsea with 60.0% event share, 12 tracked actions, and 4 final-third entries in the 88th minute.",
        # Distractor club goal attribution
        "Arsenal 2-1 Chelsea with 60.0% event share, 12 tracked actions, and 4 final-third entries after Real Madrid scored.",
    ]
    caught = 0
    for text_probe in bad_verdicts:
        probe_state = {"verdict_text": text_probe, "exact_facts": {
            "home_score": 2,
            "away_score": 1,
            "verified_event_count": 12,
            "final_third_entries": 4,
        }}
        grade = grade_case_independently(
            probe_state, ref, semantic_ranking_enabled=False
        )
        if not grade.fact_exact:
            caught += 1
    return caught / len(bad_verdicts)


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

    is_non_semantic_hash = active_llm.model_name == "deterministic-sha256-v1"
    scenarios = _build_40_scenarios()
    results: list[EvalCaseResult] = []
    semantic_ranking_tested_any = False

    for item in scenarios:
        match_id = item["match_id"]
        expected = compute_fixture_expectation(item)

        async with session_factory() as s:
            for ev in item["events"]:
                await ingest_event_idempotent(
                    s,
                    ev,
                    home_team=item["home_team"],
                    away_team=item["away_team"],
                )

            semantic_ranking_for_case = False
            rel_vec: list[float] | None = None
            for moment in item["labelled_moments"]:
                if moment.get("semantic_only") and is_non_semantic_hash:
                    continue
                vec = await active_llm.embed(moment["verdict_text"])
                if moment["relevant"]:
                    rel_vec = vec
                elif moment.get("semantic_only"):
                    # Skip tie-inducing duplicate vectors from constant unit-test stubs
                    if rel_vec is not None and vec == rel_vec:
                        continue
                    semantic_ranking_for_case = True
                    semantic_ranking_tested_any = True

                await save_tactical_summary(
                    s,
                    match_id=moment["match_id"],
                    trigger_event_id=moment["trigger_event_id"],
                    trigger_event_type=moment["trigger_event_type"],
                    match_clock_sec=float(moment["match_clock_sec"]),
                    verdict_text=moment["verdict_text"],
                    structured_json={"labelled_relevant": bool(moment["relevant"])},
                    embedding=vec,
                    embedding_model=(
                        moment["embedding_model_override"] or active_llm.model_name
                    ),
                )

        t0 = time.perf_counter()
        async with session_factory() as s:
            graph = build_tactical_graph(s, llm=active_llm)
            state = await graph.ainvoke({"match_id": match_id, "question": item["question"]})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        grade = grade_case_independently(
            state,
            expected,
            semantic_ranking_enabled=semantic_ranking_for_case,
        )
        source_mode = str(state.get("source_mode", "deterministic_grounded"))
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
                score_correct=grade.score_correct,
                event_count_correct=grade.event_count_correct,
                team_attribution_correct=grade.team_attribution_correct,
                no_unsupported_claims=grade.no_unsupported_claims,
                retrieval_relevant=grade.retrieval_relevant,
                tactical_usefulness_status="unscored_requires_human_rubric",
                fact_exact=grade.fact_exact,
                provider_fallback=provider_fallback,
                verification_fallback=verification_fallback,
                offline_deterministic=offline_deterministic,
                used_fallback=used_fallback,
                latency_ms=round(latency_ms, 2),
            )
        )

    total = len(results)
    score_accuracy = sum(1 for r in results if r.score_correct) / total if total else 0.0
    event_count_accuracy = (
        sum(1 for r in results if r.event_count_correct) / total if total else 0.0
    )
    team_attribution_accuracy = (
        sum(1 for r in results if r.team_attribution_correct) / total if total else 0.0
    )
    unsupported_claim_free_rate = (
        sum(1 for r in results if r.no_unsupported_claims) / total if total else 0.0
    )
    retrieval_relevance_rate = (
        sum(1 for r in results if r.retrieval_relevant) / total if total else 0.0
    )
    fact_exactness = sum(1 for r in results if r.fact_exact) / total if total else 0.0
    probe_catch_rate = run_adversarial_unsupported_claim_probes()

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

    source_counts = dict(Counter(r.source_mode for r in results))
    evidence_scope = (
        "deterministic_pipeline_only (no_live_llm_evidence)"
        if real_llm_rate == 0.0
        else "live_model_evaluation"
    )
    retrieval_eval_method = (
        "semantic_top1_and_metadata_isolation"
        if semantic_ranking_tested_any
        else "metadata_filter_isolation_only (sha256_hash_is_non_semantic)"
    )

    latencies = sorted(r.latency_ms for r in results)
    p50_latency = statistics.median(latencies) if latencies else 0.0
    p95_idx = max(0, int(0.95 * (len(latencies) - 1)))
    p95_latency = latencies[p95_idx] if latencies else 0.0

    max_fallback = 0.0 if mode == "deterministic" else 0.15
    min_real_llm = 0.0 if mode == "deterministic" else 0.85

    passed = (
        fact_exactness == 1.0
        and retrieval_relevance_rate == 1.0
        and probe_catch_rate == 1.0
        and fallback_rate <= max_fallback
        and real_llm_rate >= min_real_llm
    )

    return EvalResults(
        mode=mode,
        evidence_scope=evidence_scope,
        model_name=active_llm.model_name,
        prompt_version=PROMPT_VERSION,
        total_cases=total,
        fact_exactness=round(fact_exactness, 4),
        score_accuracy=round(score_accuracy, 4),
        event_count_accuracy=round(event_count_accuracy, 4),
        team_attribution_accuracy=round(team_attribution_accuracy, 4),
        unsupported_claim_free_rate=round(unsupported_claim_free_rate, 4),
        retrieval_relevance_rate=round(retrieval_relevance_rate, 4),
        retrieval_eval_method=retrieval_eval_method,
        adversarial_probe_catch_rate=round(probe_catch_rate, 4),
        real_llm_rate=round(real_llm_rate, 4),
        fallback_rate=round(fallback_rate, 4),
        provider_fallback_rate=round(provider_fallback_rate, 4),
        verification_fallback_rate=round(verification_fallback_rate, 4),
        offline_deterministic_rate=round(offline_deterministic_rate, 4),
        model_usage={
            "configured_model": active_llm.model_name,
            "observed_source_modes": source_counts,
            "real_llm_rate": round(real_llm_rate, 4),
            "provider_fallback_rate": round(provider_fallback_rate, 4),
            "verification_fallback_rate": round(verification_fallback_rate, 4),
            "offline_deterministic_rate": round(offline_deterministic_rate, 4),
        },
        tactical_usefulness={
            "automated_score": None,
            "status": "separate_manual_rubric_required",
            "rubric_dimensions": [
                "spatial_mechanism_specificity",
                "coaching_actionability",
                "attacker_defender_coherence",
                "broadcast_conciseness",
            ],
            "note": (
                "Automated checks measure fixture-derived numeric and entity alignment only; "
                "tactical insight quality requires human rubric review."
            ),
        },
        p50_latency_ms=round(p50_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        passed=passed,
        cases=results,
    )


async def _async_main(db_url: str, output_path: Path, mode: str, strict: bool) -> int:
    if mode == "live" and not os.getenv("FOUNDRY_PROJECT_ENDPOINT"):
        print(
            "FOUNDRY_PROJECT_ENDPOINT is required when --mode live is set.",
            file=sys.stderr,
        )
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