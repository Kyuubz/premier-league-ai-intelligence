from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.llm_seam import DeterministicLLM, EmbeddingUnavailableError, TacticalLLM
from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.db.repository import find_similar_tactical_moments

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v2.1-grounded"

ATTACKER_SYSTEM_PROMPT = (
    "You are an elite Attacking Tactical Analyst (Pep Guardiola / Jürgen Klopp school). "
    "Analyze progressive entries, xG threat creation, half-space overloads, and counter-pressing triggers "
    "using ONLY verified match facts."
)

DEFENDER_SYSTEM_PROMPT = (
    "You are an elite Defensive & Structural Analyst (Diego Simeone / Carlo Ancelotti school). "
    "Analyze low-block compactness, transition vulnerability, rest-defense coverage, and pressing traps "
    "using ONLY verified match facts."
)

SYNTHESIZER_SYSTEM_PROMPT = (
    "You are the Head Match Intelligence Director. Synthesize the Attacker and Defender theses into a "
    "concise, authoritative tactical verdict without altering any verified scoreline, team name, or possession figure."
)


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
    verdict_text: str
    source_mode: str
    verification_passed: bool


def _verify_claims_against_facts(text: str, exact_facts: dict[str, Any]) -> bool:
    scoreline = str(exact_facts.get("scoreline", ""))
    home_team = str(exact_facts.get("home_team", ""))
    away_team = str(exact_facts.get("away_team", ""))
    home_poss = str(exact_facts.get("home_possession_pct", ""))
    if scoreline and scoreline not in text:
        return False
    if home_team and home_team not in text:
        return False
    if away_team and away_team not in text:
        return False
    return not (home_poss and home_poss not in text)


def build_tactical_graph(db_session: AsyncSession, llm: TacticalLLM | None = None):
    active_llm: TacticalLLM = llm or DeterministicLLM()
    fallback_llm = DeterministicLLM()

    async def fetch_facts(state: TacticalGraphState) -> dict[str, Any]:
        match_id = state["match_id"]
        snap = (
            await db_session.execute(
                select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
            )
        ).scalar_one_or_none()

        events = (
            await db_session.execute(
                select(MatchEventRecord)
                .where(MatchEventRecord.match_id == match_id)
                .order_by(MatchEventRecord.match_clock_sec.asc(), MatchEventRecord.id.asc())
            )
        ).scalars().all()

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
                "home_possession_pct": 50.0,
                "away_possession_pct": 50.0,
                "final_third_entries": 0,
                "latest_event_type": "NONE",
                "latest_key_player": "N/A",
            }
        else:
            home_events = sum(1 for e in events if e.team_name == snap.home_team)
            away_events = sum(1 for e in events if e.team_name == snap.away_team)
            total_poss = (home_events + away_events) or 1
            home_pct = round(100.0 * home_events / total_poss, 1)
            away_pct = round(100.0 - home_pct, 1)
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
                "home_possession_pct": home_pct,
                "away_possession_pct": away_pct,
                "final_third_entries": final_third,
                "latest_event_type": latest.get("event_type", "NONE"),
                "latest_key_player": latest.get("player_name", "N/A"),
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
            f"Defensive block faces {facts['home_possession_pct']}%/{facts['away_possession_pct']}% "
            f"territory split across {facts['verified_event_count']} tracked actions."
        )
        return {"defender_notes": notes}

    async def synthesizer(state: TacticalGraphState) -> dict[str, Any]:
        briefing = await active_llm.synthesize(
            question=state.get("question", "Provide live tactical analysis"),
            exact_facts=state["exact_facts"],
            similar_moments=state.get("similar_moments", []),
            attacker_notes=state.get("attacker_notes", ""),
            defender_notes=state.get("defender_notes", ""),
        )
        return {
            "attacker_thesis": briefing.attacker_thesis,
            "defender_thesis": briefing.defender_thesis,
            "verdict_text": briefing.verdict_text,
            "source_mode": briefing.source_mode,
        }

    async def verify_claims(state: TacticalGraphState) -> dict[str, Any]:
        facts = state["exact_facts"]
        verdict = state.get("verdict_text", "")
        if _verify_claims_against_facts(verdict, facts):
            return {"verification_passed": True}

        retry_briefing = await active_llm.synthesize(
            question=(
                f"{state.get('question', '')} "
                f"(STRICT: Must cite exact scoreline '{facts['scoreline']}' and possession '{facts['home_possession_pct']}%')"
            ),
            exact_facts=facts,
            similar_moments=state.get("similar_moments", []),
            attacker_notes=state.get("attacker_notes", ""),
            defender_notes=state.get("defender_notes", ""),
        )
        if _verify_claims_against_facts(retry_briefing.verdict_text, facts):
            return {
                "attacker_thesis": retry_briefing.attacker_thesis,
                "defender_thesis": retry_briefing.defender_thesis,
                "verdict_text": retry_briefing.verdict_text,
                "source_mode": retry_briefing.source_mode,
                "verification_passed": True,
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
            "verdict_text": safe_briefing.verdict_text,
            "source_mode": safe_briefing.source_mode,
            "verification_passed": False,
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
) -> dict[str, Any]:
    from src.db.repository import save_tactical_summary

    active_llm: TacticalLLM = llm or DeterministicLLM()
    graph = build_tactical_graph(db_session, llm=active_llm)
    state = await graph.ainvoke({"match_id": match_id, "question": question})

    facts = state.get("exact_facts", {})
    verdict_text = state.get("verdict_text", "")
    recent = state.get("recent_events") or []
    latest = recent[-1] if recent else {}
    source_mode = state.get("source_mode", "deterministic_grounded")
    debate = {
        "attack": state.get("attacker_thesis") or state.get("attacker_notes", ""),
        "defense": state.get("defender_thesis") or state.get("defender_notes", ""),
    }

    structured_json = {
        **facts,
        "debate": debate,
        "source_mode": source_mode,
        "verification_passed": state.get("verification_passed", True),
    }

    if verdict_text:
        snap = (
            await db_session.execute(
                select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
            )
        ).scalar_one_or_none()
        if snap is not None:
            updated_stats = dict(snap.stats_json or {})
            updated_stats["latest_briefing"] = {
                "verdict_text": verdict_text,
                "debate": debate,
                "source_mode": source_mode,
                "trigger_event_id": str(latest.get("event_id", "latest")),
                "trigger_event_type": str(latest.get("event_type", "SNAPSHOT")),
                "match_clock_sec": float(latest.get("match_clock_sec", 0.0)),
            }
            snap.stats_json = updated_stats
        await db_session.commit()

    if (
        facts.get("verified_event_count", 0) > 0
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
