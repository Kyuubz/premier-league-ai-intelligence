from __future__ import annotations

import hashlib
import math
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class EmbeddingUnavailableError(RuntimeError):
    """Raised when a remote embedding provider fails so callers do not mix vector spaces."""


class TacticalBriefing(BaseModel):
    headline: str = Field(min_length=1)
    attacker_thesis: str = Field(min_length=1)
    defender_thesis: str = Field(min_length=1)
    verdict_text: str = Field(min_length=1)
    source_mode: str = Field(default="deterministic_grounded")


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
        home_team = exact_facts.get("home_team", "Home")
        away_team = exact_facts.get("away_team", "Away")
        home_poss = exact_facts.get("home_event_share_pct", 50.0)
        away_poss = exact_facts.get("away_event_share_pct", 50.0)
        total_events = exact_facts.get("verified_event_count", 0)
        key_player = exact_facts.get("latest_key_player", "N/A")
        latest_type = exact_facts.get("latest_event_type", "N/A")

        headline = f"{scoreline} ({total_events} verified events)"
        verdict = (
            f"Verified Scoreline: {scoreline}. "
            f"Possession Split: {home_team} {home_poss}% vs {away_team} {away_poss}%. "
            f"Latest Action: {latest_type} by {key_player}. "
            f"Attacker View: {attacker_notes} "
            f"Defender View: {defender_notes} "
            f"Retrieved Precedents: {len(similar_moments)}."
        )
        return TacticalBriefing(
            headline=headline,
            attacker_thesis=attacker_notes,
            defender_thesis=defender_notes,
            verdict_text=verdict,
            source_mode="deterministic_grounded",
        )