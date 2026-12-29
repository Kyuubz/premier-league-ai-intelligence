from __future__ import annotations

import hashlib
import math
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class EmbeddingUnavailableError(RuntimeError):
    """Raised when a remote embedding provider fails so callers do not mix vector spaces."""


class TacticalFactualClaims(BaseModel):
    scoreline: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    home_event_share_pct: float
    away_event_share_pct: float
    verified_event_count: int
    final_third_entries: int


class TacticalBriefing(BaseModel):
    headline: str = Field(min_length=1)
    attacker_thesis: str = Field(min_length=1)
    defender_thesis: str = Field(min_length=1)
    tactical_commentary: str = Field(default="")
    verdict_text: str = Field(default="")
    source_mode: str = Field(default="deterministic_grounded")
    factual_claims: TacticalFactualClaims | None = None
    provider_fallback: bool = False


def claims_from_exact_facts(exact_facts: dict[str, Any]) -> TacticalFactualClaims:
    home_team = str(exact_facts.get("home_team", "Home"))
    away_team = str(exact_facts.get("away_team", "Away"))
    home_score = int(exact_facts.get("home_score", 0))
    away_score = int(exact_facts.get("away_score", 0))
    scoreline = str(
        exact_facts.get("scoreline")
        or f"{home_team} {home_score}-{away_score} {away_team}"
    )
    home_pct = float(exact_facts.get("home_event_share_pct", 50.0))
    away_pct = float(
        exact_facts.get(
            "away_event_share_pct",
            round(100.0 - home_pct, 1),
        )
    )
    return TacticalFactualClaims(
        scoreline=scoreline,
        home_team=home_team,
        away_team=away_team,
        home_score=home_score,
        away_score=away_score,
        home_event_share_pct=home_pct,
        away_event_share_pct=away_pct,
        verified_event_count=int(exact_facts.get("verified_event_count", 0)),
        final_third_entries=int(exact_facts.get("final_third_entries", 0)),
    )


def render_verified_facts_header(
    claims: TacticalFactualClaims | dict[str, Any],
) -> str:
    data = claims.model_dump() if isinstance(claims, TacticalFactualClaims) else claims
    home_pct = round(float(data["home_event_share_pct"]), 1)
    away_pct = round(float(data["away_event_share_pct"]), 1)
    return (
        f"Verified Scoreline: {data['home_team']} {int(data['home_score'])}-"
        f"{int(data['away_score'])} {data['away_team']}. "
        f"Event Share: {data['home_team']} {home_pct:.1f}% vs "
        f"{data['away_team']} {away_pct:.1f}%. "
        f"Tracked Actions: {int(data['verified_event_count'])}; "
        f"Final-Third Entries: {int(data['final_third_entries'])}."
    )


def compose_grounded_verdict(
    claims: TacticalFactualClaims | dict[str, Any],
    commentary: str,
) -> str:
    header = render_verified_facts_header(claims)
    clean_commentary = (commentary or "").strip()
    if not clean_commentary:
        return header
    return f"{header} Tactical Analysis: {clean_commentary}"


def render_trusted_verdict(
    exact_facts: dict[str, Any],
    *,
    attacker_notes: str,
    defender_notes: str,
    retrieved_count: int,
) -> str:
    claims = claims_from_exact_facts(exact_facts)
    header = render_verified_facts_header(claims)
    return (
        f"{header} "
        f"Attacker View: {attacker_notes} "
        f"Defender View: {defender_notes} "
        f"Retrieved Precedents: {retrieved_count}."
    )


@runtime_checkable
class TacticalLLM(Protocol):
    @property
    def model_name(self) -> str: ...

    async def embed(self, text: str) -> list[float]: ...

    async def synthesize(
        self,
        *,
        question: str,
        exact_facts: dict[str, Any],
        similar_moments: list[dict[str, Any]],
        attacker_notes: str,
        defender_notes: str,
    ) -> TacticalBriefing: ...


def deterministic_text_embedding(text: str, dims: int = 1536) -> list[float]:
    """Deterministic unit-normalized embedding for zero-cost offline tests and fallback."""
    seed = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [
        math.sin((i + 1) * (seed[i % len(seed)] + 1) / 17.0)
        for i in range(dims)
    ]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [round(v / norm, 6) for v in raw]


class DeterministicLLM:
    """Offline SQL-grounded tactical synthesizer with zero external API dependencies."""

    @property
    def model_name(self) -> str:
        return "deterministic-sha256-v1"

    async def embed(self, text: str) -> list[float]:
        return deterministic_text_embedding(text)

    async def synthesize(
        self,
        *,
        question: str,
        exact_facts: dict[str, Any],
        similar_moments: list[dict[str, Any]],
        attacker_notes: str,
        defender_notes: str,
    ) -> TacticalBriefing:
        scoreline = exact_facts.get("scoreline", "0-0")
        total_events = exact_facts.get("verified_event_count", 0)
        key_player = exact_facts.get("latest_key_player", "N/A")
        latest_type = exact_facts.get("latest_event_type", "N/A")

        claims = claims_from_exact_facts(exact_facts)
        headline = f"{scoreline} ({total_events} verified events)"
        commentary = (
            f"Attacker View: {attacker_notes} "
            f"Defender View: {defender_notes} "
            f"Retrieved Precedents: {len(similar_moments)}. "
            f"Latest Action: {latest_type} by {key_player}."
        )
        verdict = compose_grounded_verdict(claims, commentary)
        return TacticalBriefing(
            headline=headline,
            attacker_thesis=attacker_notes,
            defender_thesis=defender_notes,
            tactical_commentary=commentary,
            verdict_text=verdict,
            source_mode="deterministic_grounded",
            factual_claims=claims_from_exact_facts(exact_facts),
        )