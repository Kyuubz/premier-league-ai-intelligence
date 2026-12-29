from __future__ import annotations

import logging
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.llm_seam import (
    DeterministicLLM,
    EmbeddingUnavailableError,
    TacticalBriefing,
    TacticalLLM,
    claims_from_exact_facts,
    compose_grounded_verdict,
)
from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.db.repository import compute_event_share, find_similar_tactical_moments

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v2.2-structured-guardrails"


class TacticalGraphState(TypedDict, total=False):
    match_id: str
    question: str
    exact_facts: dict[str, Any]
    recent_events: list[dict[str, Any]]
    similar_moments: list[dict[str, Any]]
    attacker_notes: str
    defender_notes: str
    attacker_thesis: str
    defender_thesis: str
    tactical_commentary: str
    verdict_text: str
    source_mode: str
    factual_claims: dict[str, Any]
    verification_passed: bool
    facts_version: int
    final_output_valid: bool
    used_fallback: bool
    fallback_reason: str | None
    verification_attempts: int
    provider_fallback: bool
    verification_fallback: bool


def _allowed_fact_numbers(exact_facts: dict[str, Any]) -> set[float]:
    allowed: set[float] = set()
    numeric_keys = (
        "home_score",
        "away_score",
        "home_event_share_pct",
        "away_event_share_pct",
        "verified_event_count",
        "final_third_entries",
    )
    for key in numeric_keys:
        val = exact_facts.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = round(float(val), 1)
            allowed.add(fval)
            if fval.is_integer():
                allowed.add(float(int(fval)))
    return allowed


def _strip_team_names(text: str, exact_facts: dict[str, Any]) -> str:
    cleaned = text
    for key in ("home_team", "away_team"):
        team = str(exact_facts.get(key, "")).strip()
        if team:
            cleaned = re.sub(re.escape(team), "TEAM", cleaned, flags=re.IGNORECASE)
    return cleaned


def _verify_metric_context_bindings(
    text: str,
    exact_facts: dict[str, Any],
    *,
    retrieved_count: int | None = None,
) -> bool:
    if not text or not text.strip():
        return True

    home_team = str(exact_facts.get("home_team", "")).strip()
    away_team = str(exact_facts.get("away_team", "")).strip()

    if "home_score" in exact_facts and "away_score" in exact_facts:
        hs = int(exact_facts["home_score"])
        aws = int(exact_facts["away_score"])
        if hs != aws and home_team and away_team:
            swapped_pat = re.compile(
                rf"\b{re.escape(away_team)}\b\s+{hs}\s*(?:[-\u2013\u2014]|to)\s*{aws}\s+"
                rf"\b{re.escape(home_team)}\b",
                re.IGNORECASE,
            )
            if swapped_pat.search(text):
                return False

            trailing_team = away_team if hs > aws else home_team
            trail_lead_pat = re.compile(
                rf"\b{re.escape(trailing_team)}\b\s+(?:lead|leads|leading|ahead)\b",
                re.IGNORECASE,
            )
            if trail_lead_pat.search(text):
                return False

    if home_team and away_team and "home_event_share_pct" in exact_facts and "away_event_share_pct" in exact_facts:
        hp = round(float(exact_facts["home_event_share_pct"]), 1)
        ap = round(float(exact_facts["away_event_share_pct"]), 1)
        if hp != ap:
            for team_name, expected_pct in ((home_team, hp), (away_team, ap)):
                team_pct_before = re.compile(
                    rf"\b{re.escape(team_name)}\b"
                    rf"(?:\s+(?:at|with|holding|holds|on|owns|controlling|controls))?"
                    rf"\s+(\d+(?:\.\d+)?)\s*%",
                    re.IGNORECASE,
                )
                team_pct_after = re.compile(
                    rf"(?<!\d)(\d+(?:\.\d+)?)\s*%\s+(?:for|to|by)\s+\b{re.escape(team_name)}\b",
                    re.IGNORECASE,
                )
                for match in (*team_pct_before.finditer(text), *team_pct_after.finditer(text)):
                    if round(float(match.group(1)), 1) != expected_pct:
                        return False

    metric_bindings = (
        ("final_third_entries", (r"final[-\s]third entries?", r"entries?\s+(?:in|into|through)\s+(?:the\s+)?final[-\s]third")),
        ("verified_event_count", (r"tracked (?:actions?|events?)", r"verified (?:actions?|events?)")),
    )
    for metric_key, patterns in metric_bindings:
        if metric_key not in exact_facts:
            continue
        expected_val = round(float(exact_facts[metric_key]), 1)
        for pattern in patterns:
            before_pat = re.compile(rf"(?<!\d)(\d+(?:\.\d+)?)\s+(?:{pattern})", re.IGNORECASE)
            after_pat = re.compile(rf"(?:{pattern})\s*(?::|of|=|at|is|are)?\s*(?<!\d)(\d+(?:\.\d+)?)", re.IGNORECASE)
            for match in (*before_pat.finditer(text), *after_pat.finditer(text)):
                if round(float(match.group(1)), 1) != expected_val:
                    return False

    if retrieved_count is not None:
        prec_before = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s+retrieved precedents?", re.IGNORECASE)
        prec_after = re.compile(r"retrieved precedents?\s*(?::|of|=)?\s*(?<!\d)(\d+(?:\.\d+)?)", re.IGNORECASE)
        for match in (*prec_before.finditer(text), *prec_after.finditer(text)):
            if round(float(match.group(1)), 1) != round(float(retrieved_count), 1):
                return False

    allowed_pcts = {
        round(float(exact_facts[key]), 1)
        for key in ("home_event_share_pct", "away_event_share_pct")
        if key in exact_facts
    }
    for pct_match in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?)\s*%", text):
        if round(float(pct_match.group(1)), 1) not in allowed_pcts:
            return False

    allowed_nums = _allowed_fact_numbers(exact_facts)
    if retrieved_count is not None:
        allowed_nums.add(float(retrieved_count))
    scrubbed = _strip_team_names(text, exact_facts)
    for raw_num in re.findall(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?", scrubbed):
        if round(float(raw_num), 1) not in allowed_nums:
            return False
    return True


def _verify_claims_against_facts(
    text: str,
    exact_facts: dict[str, Any],
    *,
    retrieved_count: int | None = None,
) -> bool:
    if not text or not text.strip():
        return False

    lowered = text.lower()
    home_team = str(exact_facts.get("home_team", "")).strip()
    away_team = str(exact_facts.get("away_team", "")).strip()
    if home_team and home_team.lower() not in lowered:
        return False
    if away_team and away_team.lower() not in lowered:
        return False

    if "home_score" in exact_facts and "away_score" in exact_facts:
        hs = int(exact_facts["home_score"])
        aws = int(exact_facts["away_score"])
        score_pat = re.compile(rf"\b{hs}\s*(?:[-\u2013\u2014]|to)\s*{aws}\b", re.IGNORECASE)
        if not score_pat.search(text):
            return False
        if hs != aws and home_team and away_team:
            swapped_pat = re.compile(
                rf"\b{re.escape(away_team)}\b\s+{hs}\s*(?:[-\u2013\u2014]|to)\s*{aws}\s+\b{re.escape(home_team)}\b",
                re.IGNORECASE,
            )
            if swapped_pat.search(text):
                return False

    if "home_event_share_pct" in exact_facts:
        hp = round(float(exact_facts["home_event_share_pct"]), 1)
        hp_forms = [re.escape(f"{hp:.1f}")]
        if hp.is_integer():
            hp_forms.append(re.escape(str(int(hp))))
        poss_pat = re.compile(rf"(?<!\d)(?:{'|'.join(hp_forms)})\s*%", re.IGNORECASE)
        if not poss_pat.search(text):
            return False

    return _verify_metric_context_bindings(
        text,
        exact_facts,
        retrieved_count=retrieved_count,
    )


def _verify_structured_claims(
    claims: dict[str, Any] | None,
    exact_facts: dict[str, Any],
    *,
    require_present: bool = False,
) -> bool:
    if claims is None:
        return not require_present

    required_keys = {
        "scoreline",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_event_share_pct",
        "away_event_share_pct",
        "verified_event_count",
        "final_third_entries",
    }
    if not required_keys.issubset(claims):
        return False

    expected = {
        "scoreline": str(exact_facts["scoreline"]),
        "home_team": str(exact_facts["home_team"]),
        "away_team": str(exact_facts["away_team"]),
        "home_score": int(exact_facts["home_score"]),
        "away_score": int(exact_facts["away_score"]),
        "home_event_share_pct": round(float(exact_facts["home_event_share_pct"]), 1),
        "away_event_share_pct": round(float(exact_facts["away_event_share_pct"]), 1),
        "verified_event_count": int(exact_facts["verified_event_count"]),
        "final_third_entries": int(exact_facts["final_third_entries"]),
    }
    try:
        actual = {
            "scoreline": str(claims["scoreline"]),
            "home_team": str(claims["home_team"]),
            "away_team": str(claims["away_team"]),
            "home_score": int(claims["home_score"]),
            "away_score": int(claims["away_score"]),
            "home_event_share_pct": round(float(claims["home_event_share_pct"]), 1),
            "away_event_share_pct": round(float(claims["away_event_share_pct"]), 1),
            "verified_event_count": int(claims["verified_event_count"]),
            "final_third_entries": int(claims["final_third_entries"]),
        }
    except (TypeError, ValueError):
        return False
    return actual == expected


def _finalize_and_validate_candidate(
    *,
    factual_claims: dict[str, Any] | None,
    tactical_commentary: str,
    raw_verdict_text: str,
    attacker_thesis: str,
    defender_thesis: str,
    exact_facts: dict[str, Any],
    retrieved_count: int,
) -> tuple[bool, str, dict[str, Any]]:
    if factual_claims is not None:
        if not _verify_structured_claims(
            factual_claims,
            exact_facts,
            require_present=True,
        ):
            return False, "", {}
        commentary = tactical_commentary.strip() or raw_verdict_text.strip()
        if not _verify_metric_context_bindings(
            commentary,
            exact_facts,
            retrieved_count=retrieved_count,
        ):
            return False, "", {}
        rendered_verdict = compose_grounded_verdict(factual_claims, commentary)
        resolved_claims = factual_claims
    else:
        if not _verify_claims_against_facts(
            raw_verdict_text,
            exact_facts,
            retrieved_count=retrieved_count,
        ):
            return False, "", {}
        rendered_verdict = raw_verdict_text
        resolved_claims = claims_from_exact_facts(exact_facts).model_dump()

    for field_text in (attacker_thesis, defender_thesis):
        if not _verify_metric_context_bindings(
            field_text,
            exact_facts,
            retrieved_count=retrieved_count,
        ):
            return False, "", {}

    if not _verify_claims_against_facts(
        rendered_verdict,
        exact_facts,
        retrieved_count=retrieved_count,
    ):
        return False, "", {}

    return True, rendered_verdict, resolved_claims


def build_tactical_graph(db_session: AsyncSession, llm: TacticalLLM | None = None):
    active_llm: TacticalLLM = llm or DeterministicLLM()
    fallback_llm = DeterministicLLM()

    async def fetch_facts(state: TacticalGraphState) -> dict[str, Any]:
        match_id = state["match_id"]
        async with db_session.begin():
            snap = (
                await db_session.execute(
                    select(MatchStateSnapshot)
                    .where(MatchStateSnapshot.match_id == match_id)
                    .with_for_update()
                )
            ).scalar_one_or_none()

            events = (
                await db_session.execute(
                    select(MatchEventRecord)
                    .where(MatchEventRecord.match_id == match_id)
                    .order_by(MatchEventRecord.match_clock_sec.asc(), MatchEventRecord.id.asc())
                )
            ).scalars().all()

        facts_version = int(snap.event_count) if snap is not None else 0

        recent = [
            {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "team_name": e.team_name,
                "player_name": e.player_name,
                "match_clock_sec": e.match_clock_sec,
                "start_x": e.start_x,
                "start_y": e.start_y,
                "outcome": e.outcome,
            }
            for e in events[-15:]
        ]

        if snap is None:
            exact_facts = {
                "match_id": match_id,
                "home_team": "Home",
                "away_team": "Away",
                "scoreline": "Home 0-0 Away",
                "home_score": 0,
                "away_score": 0,
                "verified_event_count": 0,
                "home_event_share_pct": 50.0,
                "away_event_share_pct": 50.0,
                "final_third_entries": 0,
                "latest_event_type": "NONE",
                "latest_key_player": "N/A",
                "facts_version": facts_version,
            }
        else:
            home_events = sum(1 for e in events if e.team_name == snap.home_team)
            away_events = sum(1 for e in events if e.team_name == snap.away_team)
            home_pct, away_pct = compute_event_share(home_events, away_events)
            final_third = sum(1 for e in events if e.start_x >= 80.0)
            latest = recent[-1] if recent else {}
            exact_facts = {
                "match_id": match_id,
                "home_team": snap.home_team,
                "away_team": snap.away_team,
                "scoreline": f"{snap.home_team} {snap.home_score}-{snap.away_score} {snap.away_team}",
                "home_score": snap.home_score,
                "away_score": snap.away_score,
                "verified_event_count": snap.event_count,
                "home_event_share_pct": home_pct,
                "away_event_share_pct": away_pct,
                "final_third_entries": final_third,
                "latest_event_type": latest.get("event_type", "NONE"),
                "latest_key_player": latest.get("player_name", "N/A"),
                "facts_version": facts_version,
            }

        return {"exact_facts": exact_facts, "recent_events": recent}

    async def retrieve_moments(state: TacticalGraphState) -> dict[str, Any]:
        facts = state["exact_facts"]
        query_text = f"{state.get('question', '')} | {facts['scoreline']} | {facts['latest_event_type']}"
        try:
            query_vec = await active_llm.embed(query_text)
        except EmbeddingUnavailableError as exc:
            logger.warning("Skipping vector retrieval due to embedding fallback: %s", exc)
            return {"similar_moments": []}
        rows = await find_similar_tactical_moments(
            db_session,
            query_vec,
            limit=3,
            match_id=state["match_id"],
            embedding_model=active_llm.model_name,
        )
        moments = [
            {
                "trigger_event_id": r.trigger_event_id,
                "trigger_event_type": r.trigger_event_type,
                "match_clock_sec": r.match_clock_sec,
                "verdict_text": r.verdict_text,
            }
            for r in rows
        ]
        if db_session.in_transaction():
            await db_session.rollback()
        return {"similar_moments": moments}

    async def attacker_lens(state: TacticalGraphState) -> dict[str, Any]:
        facts = state["exact_facts"]
        notes = (
            f"{facts['home_team']} vs {facts['away_team']} registered {facts['final_third_entries']} "
            f"final-third entries; latest threat via {facts['latest_event_type']} ({facts['latest_key_player']})."
        )
        return {"attacker_notes": notes}

    async def defender_lens(state: TacticalGraphState) -> dict[str, Any]:
        facts = state["exact_facts"]
        notes = (
            f"Defensive block faces {facts['home_event_share_pct']}%/{facts['away_event_share_pct']}% "
            f"territory split across {facts['verified_event_count']} tracked actions."
        )
        return {"defender_notes": notes}

    async def synthesizer(state: TacticalGraphState) -> dict[str, Any]:
        briefing: TacticalBriefing = await active_llm.synthesize(
            question=state.get("question", "Provide live tactical analysis"),
            exact_facts=state["exact_facts"],
            similar_moments=state.get("similar_moments", []),
            attacker_notes=state.get("attacker_notes", ""),
            defender_notes=state.get("defender_notes", ""),
        )
        return {
            "attacker_thesis": briefing.attacker_thesis,
            "defender_thesis": briefing.defender_thesis,
            "tactical_commentary": briefing.tactical_commentary,
            "verdict_text": briefing.verdict_text,
            "source_mode": briefing.source_mode,
            "factual_claims": (
                briefing.factual_claims.model_dump()
                if briefing.factual_claims is not None
                else None
            ),
            "provider_fallback": briefing.provider_fallback,
        }

    async def verify_claims(state: TacticalGraphState) -> dict[str, Any]:
        facts = state["exact_facts"]
        retrieved_count = len(state.get("similar_moments", []))

        ok, rendered_verdict, resolved_claims = _finalize_and_validate_candidate(
            factual_claims=state.get("factual_claims"),
            tactical_commentary=state.get("tactical_commentary", ""),
            raw_verdict_text=state.get("verdict_text", ""),
            attacker_thesis=state.get("attacker_thesis", ""),
            defender_thesis=state.get("defender_thesis", ""),
            exact_facts=facts,
            retrieved_count=retrieved_count,
        )
        if ok:
            return {
                "verdict_text": rendered_verdict,
                "factual_claims": resolved_claims,
                "verification_passed": True,
                "final_output_valid": True,
                "used_fallback": False,
                "verification_fallback": False,
                "provider_fallback": bool(state.get("provider_fallback", False)),
                "fallback_reason": None,
                "verification_attempts": 1,
            }

        retry_briefing = await active_llm.synthesize(
            question=(
                f"{state.get('question', '')} "
                f"(STRICT: Populate factual_claims exactly from exact_facts for "
                f"'{facts['scoreline']}' and '{facts['home_event_share_pct']}%' event share, "
                f"and keep tactical_commentary qualitative without mismatched numbers.)"
            ),
            exact_facts=facts,
            similar_moments=state.get("similar_moments", []),
            attacker_notes=state.get("attacker_notes", ""),
            defender_notes=state.get("defender_notes", ""),
        )
        retry_claims_dict = (
            retry_briefing.factual_claims.model_dump()
            if retry_briefing.factual_claims is not None
            else None
        )
        retry_ok, retry_verdict, retry_resolved_claims = _finalize_and_validate_candidate(
            factual_claims=retry_claims_dict,
            tactical_commentary=retry_briefing.tactical_commentary,
            raw_verdict_text=retry_briefing.verdict_text,
            attacker_thesis=retry_briefing.attacker_thesis,
            defender_thesis=retry_briefing.defender_thesis,
            exact_facts=facts,
            retrieved_count=retrieved_count,
        )
        if retry_ok:
            return {
                "attacker_thesis": retry_briefing.attacker_thesis,
                "defender_thesis": retry_briefing.defender_thesis,
                "tactical_commentary": retry_briefing.tactical_commentary,
                "verdict_text": retry_verdict,
                "source_mode": retry_briefing.source_mode,
                "factual_claims": retry_resolved_claims,
                "verification_passed": True,
                "final_output_valid": True,
                "used_fallback": False,
                "verification_fallback": False,
                "provider_fallback": (
                    bool(state.get("provider_fallback", False))
                    or retry_briefing.provider_fallback
                ),
                "fallback_reason": None,
                "verification_attempts": 2,
            }

        safe_briefing = await fallback_llm.synthesize(
            question=state.get("question", ""),
            exact_facts=facts,
            similar_moments=state.get("similar_moments", []),
            attacker_notes=state.get("attacker_notes", ""),
            defender_notes=state.get("defender_notes", ""),
        )
        return {
            "attacker_thesis": safe_briefing.attacker_thesis,
            "defender_thesis": safe_briefing.defender_thesis,
            "tactical_commentary": safe_briefing.tactical_commentary,
            "verdict_text": safe_briefing.verdict_text,
            "source_mode": safe_briefing.source_mode,
            "factual_claims": (
                safe_briefing.factual_claims.model_dump()
                if safe_briefing.factual_claims is not None
                else None
            ),
            "verification_passed": False,
                "final_output_valid": True,
                "used_fallback": True,
                "verification_fallback": True,
                "provider_fallback": bool(state.get("provider_fallback", False)),
                "fallback_reason": "model_output_failed_verification",
                "verification_attempts": 2,
        }

    builder = StateGraph(TacticalGraphState)
    builder.add_node("fetch_facts", fetch_facts)
    builder.add_node("retrieve_moments", retrieve_moments)
    builder.add_node("attacker_lens", attacker_lens)
    builder.add_node("defender_lens", defender_lens)
    builder.add_node("synthesizer", synthesizer)
    builder.add_node("verify_claims", verify_claims)

    builder.add_edge(START, "fetch_facts")
    builder.add_edge("fetch_facts", "retrieve_moments")
    builder.add_edge("retrieve_moments", "attacker_lens")
    builder.add_edge("retrieve_moments", "defender_lens")
    builder.add_edge(["attacker_lens", "defender_lens"], "synthesizer")
    builder.add_edge("synthesizer", "verify_claims")
    builder.add_edge("verify_claims", END)

    return builder.compile()

async def generate_and_persist_tactical_brief(
    db_session: AsyncSession,
    match_id: str,
    question: str = "Provide live tactical analysis",
    llm: TacticalLLM | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    from src.db.repository import persist_latest_briefing, save_tactical_summary

    active_llm: TacticalLLM = llm or DeterministicLLM()
    graph = build_tactical_graph(db_session, llm=active_llm)
    state = await graph.ainvoke({"match_id": match_id, "question": question})

    facts = state.get("exact_facts", {})
    facts_version = int(facts.get("facts_version", facts.get("verified_event_count", 0)))
    verdict_text = state.get("verdict_text", "")
    recent = state.get("recent_events") or []
    latest = recent[-1] if recent else {}
    source_mode = state.get("source_mode", "deterministic_grounded")
    verification_passed = bool(state.get("verification_passed", True))
    final_output_valid = bool(state.get("final_output_valid", True))
    used_fallback = bool(state.get("used_fallback", False))
    provider_fallback = bool(state.get("provider_fallback", False))
    verification_fallback = bool(state.get("verification_fallback", used_fallback))
    fallback_reason = state.get("fallback_reason")
    verification_attempts = int(state.get("verification_attempts", 1))
    facts_version = int(state.get("facts_version", facts.get("facts_version", facts.get("verified_event_count", 0))))
    debate = {
        "attack": state.get("attacker_thesis") or state.get("attacker_notes", ""),
        "defense": state.get("defender_thesis") or state.get("defender_notes", ""),
    }

    structured_json = {
        **facts,
        "debate": debate,
        "source_mode": source_mode,
        "verification_passed": verification_passed,
        "final_output_valid": final_output_valid,
        "used_fallback": used_fallback,
        "fallback_reason": fallback_reason,
        "verification_attempts": verification_attempts,
        "provider_fallback": provider_fallback,
        "verification_fallback": verification_fallback,
        "facts_version": facts_version,
    }

    if persist and verdict_text:
        await persist_latest_briefing(
            db_session,
            match_id=match_id,
            briefing_payload={
                "verdict_text": verdict_text,
                "debate": debate,
                "source_mode": source_mode,
                "trigger_event_id": str(latest.get("event_id", "latest")),
                "trigger_event_type": str(latest.get("event_type", "SNAPSHOT")),
                "match_clock_sec": float(latest.get("match_clock_sec", 0.0)),
                "verification_passed": verification_passed,
                "final_output_valid": final_output_valid,
                "used_fallback": used_fallback,
                "fallback_reason": fallback_reason,
                "verification_attempts": verification_attempts,
                "provider_fallback": provider_fallback,
                "verification_fallback": verification_fallback,
                "facts_version": facts_version,
            },
            verified_event_count=int(facts.get("verified_event_count", 0)),
            facts_version=facts_version,
        )

    if (
        persist
        and facts.get("verified_event_count", 0) > 0
        and verdict_text
        and source_mode != "deterministic_grounded"
    ):
        try:
            embedding = await active_llm.embed(verdict_text)
        except EmbeddingUnavailableError as exc:
            logger.warning("Skipping vector persistence due to embedding fallback: %s", exc)
        else:
            await save_tactical_summary(
                db_session,
                match_id=match_id,
                trigger_event_id=str(latest.get("event_id", "latest")),
                trigger_event_type=str(latest.get("event_type", "SNAPSHOT")),
                match_clock_sec=float(latest.get("match_clock_sec", 0.0)),
                verdict_text=verdict_text,
                structured_json=structured_json,
                embedding=embedding,
                embedding_model=active_llm.model_name,
            )

    return {**state, "structured_json": structured_json}
