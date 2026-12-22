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
    verdict_text: str = Field(min_length=1)
    source_mode: str = Field(default="deterministic_grounded")
    factual_claims: TacticalFactualClaims | None = None
    provider_fallback: bool = False


def claims_from_exact_facts(exact_facts: dict[str, Any]) -> TacticalFactualClaims:
    return TacticalFactualClaims(
        scoreline=str(exact_facts["scoreline"]),
        home_team=str(exact_facts["home_team"]),
        away_team=str(exact_facts["away_team"]),
        home_score=int(exact_facts["home_score"]),
        away_score=int(exact_facts["away_score"]),
        home_event_share_pct=float(exact_facts["home_event_share_pct"]),
        away_event_share_pct=float(exact_facts["away_event_share_pct"]),
        verified_event_count=int(exact_facts["verified_event_count"]),
        final_third_entries=int(exact_facts["final_third_entries"]),
    )


def render_trusted_verdict(
    exact_facts: dict[str, Any],
    *,
    attacker_notes: str,
    defender_notes: str,
    retrieved_count: int,
) -> str:
    return (
        f"Verified Scoreline: {exact_facts['scoreline']}. "
        f"Possession Split: {exact_facts['home_team']} "
        f"{exact_facts['home_event_share_pct']}% vs "
        f"{exact_facts['away_team']} {exact_facts['away_event_share_pct']}%. "
        f"Tracked Actions: {exact_facts['verified_event_count']}; "
        f"Final-Third Entries: {exact_facts['final_third_entries']}. "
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

        headline = f"{scoreline} ({total_events} verified events)"
        trusted_verdict = render_trusted_verdict(
            exact_facts,
            attacker_notes=attacker_notes,
            defender_notes=defender_notes,
            retrieved_count=len(similar_moments),
        )
        verdict = f"{trusted_verdict} Latest Action: {latest_type} by {key_player}."
        return TacticalBriefing(
            headline=headline,
            attacker_thesis=attacker_notes,
            defender_thesis=defender_notes,
            verdict_text=verdict,
            source_mode="deterministic_grounded",
            factual_claims=claims_from_exact_facts(exact_facts),
        )