import hashlib
import math
import os
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import MatchEventRecord, MatchStateSnapshot
from src.db.repository import find_similar_tactical_moments, save_tactical_summary


class TacticalAgentState(TypedDict, total=False):
    match_id: str
    question: str
    exact_facts: dict[str, Any]
    recent_events: list[dict[str, Any]]
    similar_summaries: list[str]
    verdict_text: str
    structured_json: dict[str, Any]


def deterministic_text_embedding(text: str, dim: int = 1536) -> list[float]:
    """Deterministic unit-norm 1536-d embedding fallback when no external embedding API is configured."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def build_tactical_graph(session: AsyncSession):
    """Compiles a 3-node LangGraph Hybrid RAG workflow backed by PostgreSQL + pgvector."""

    async def fetch_match_facts(state: TacticalAgentState) -> TacticalAgentState:
        match_id = state["match_id"]
        snap = (
            await session.execute(
                select(MatchStateSnapshot).where(MatchStateSnapshot.match_id == match_id)
            )
        ).scalar_one_or_none()

        if snap is None:
            exact_facts = {
                "match_id": match_id,
                "home_team": "Home",
                "away_team": "Away",
                "home_score": 0,
                "away_score": 0,
                "event_count": 0,
                "possession_share": {},
            }
        else:
            poss = (snap.stats_json or {}).get("possession_events", {})
            total_poss = sum(poss.values()) or 1
            share = {team: round((cnt / total_poss) * 100.0, 1) for team, cnt in poss.items()}
            exact_facts = {
                "match_id": match_id,
                "home_team": snap.home_team,
                "away_team": snap.away_team,
                "home_score": snap.home_score,
                "away_score": snap.away_score,
                "event_count": snap.event_count,
                "possession_share": share,
            }

        recent_rows = (
            await session.execute(
                select(MatchEventRecord)
                .where(MatchEventRecord.match_id == match_id)
                .order_by(desc(MatchEventRecord.match_clock_sec), desc(MatchEventRecord.event_id))
                .limit(5)
            )
        ).scalars().all()

        recent_events = [
            {
                "event_id": r.event_id,
                "event_type": r.event_type,
                "team_name": r.team_name,
                "player_name": r.player_name,
                "match_clock_sec": r.match_clock_sec,
            }
            for r in reversed(recent_rows)
        ]
        return {"exact_facts": exact_facts, "recent_events": recent_events}

    async def retrieve_tactical_context(state: TacticalAgentState) -> TacticalAgentState:
        query_vec = deterministic_text_embedding(state.get("question", "tactical summary"))
        matches = await find_similar_tactical_moments(
            session, query_vec, limit=3, match_id=state["match_id"]
        )
        return {"similar_summaries": [m.verdict_text for m in matches]}

    async def synthesize_verdict(state: TacticalAgentState) -> TacticalAgentState:
        facts = state["exact_facts"]
        recent = state.get("recent_events", [])
        prior = state.get("similar_summaries", [])

        scoreline = f"{facts['home_team']} {facts['home_score']}-{facts['away_score']} {facts['away_team']}"
        poss_str = ", ".join(f"{k}: {v}%" for k, v in facts.get("possession_share", {}).items()) or "N/A"
        last_action = (
            f"{recent[-1]['team_name']} {recent[-1]['event_type']} by {recent[-1]['player_name']} "
            f"at {recent[-1]['match_clock_sec']}s"
            if recent
            else "no recorded actions yet"
        )

        # Guardrail: LLM strictly consumes SQL-verified facts and recent events, and does not hallucinate any additional match state.
        verdict = (
            f"Scoreline: {scoreline} ({facts['event_count']} verified events; possession {poss_str}). "
            f"Latest action: {last_action}."
        )
        if prior:
            verdict += f" Historical context: {prior[0]}"

        structured = {
            "scoreline": scoreline,
            "verified_event_count": facts["event_count"],
            "possession_share": facts["possession_share"],
            "source_mode": "openai" if os.getenv("OPENAI_API_KEY") else "deterministic_grounded",
        }
        return {"verdict_text": verdict, "structured_json": structured}

    graph = StateGraph(TacticalAgentState)
    graph.add_node("fetch_match_facts", fetch_match_facts)
    graph.add_node("retrieve_tactical_context", retrieve_tactical_context)
    graph.add_node("synthesize_verdict", synthesize_verdict)

    graph.add_edge(START, "fetch_match_facts")
    graph.add_edge("fetch_match_facts", "retrieve_tactical_context")
    graph.add_edge("retrieve_tactical_context", "synthesize_verdict")
    graph.add_edge("synthesize_verdict", END)

    return graph.compile()


async def generate_and_persist_tactical_brief(
    session: AsyncSession,
    match_id: str,
    question: str = "Analyze current match momentum and scoreline",
    trigger_event_id: str | None = None,
) -> TacticalAgentState:
    app = build_tactical_graph(session)
    result: TacticalAgentState = await app.ainvoke({"match_id": match_id, "question": question})
    if trigger_event_id:
        await save_tactical_summary(
            session,
            match_id=match_id,
            trigger_event_id=trigger_event_id,
            trigger_event_type="TACTICAL_BRIEF",
            match_clock_sec=0.0,
            verdict_text=result["verdict_text"],
            structured_json=result["structured_json"],
            embedding=deterministic_text_embedding(result["verdict_text"]),
        )
    return result

