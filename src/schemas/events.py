from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import AliasChoices, BaseModel, BeforeValidator, ConfigDict, Field


class EventType(str, Enum):
    KICK_OFF = "KICK_OFF"
    PASS = "PASS"
    CARRY = "CARRY"
    BALL_RECEIPT = "BALL_RECEIPT"
    PRESSURE = "PRESSURE"
    DUEL = "DUEL"
    TACKLE = "TACKLE"
    INTERCEPTION = "INTERCEPTION"
    CLEARANCE = "CLEARANCE"
    DISPOSSESSED = "DISPOSSESSED"
    SHOT = "SHOT"
    SAVE = "SAVE"
    GOAL = "GOAL"
    FOUL = "FOUL"
    YELLOW_CARD = "YELLOW_CARD"
    RED_CARD = "RED_CARD"
    OFFSIDE = "OFFSIDE"
    SUBSTITUTION = "SUBSTITUTION"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    THROW_IN = "THROW_IN"
    CORNER = "CORNER"
    GOAL_KICK = "GOAL_KICK"
    FREE_KICK = "FREE_KICK"
    PENALTY = "PENALTY"
    HALF_TIME = "HALF_TIME"
    FULL_TIME = "FULL_TIME"


def _coerce_event_id(value: object) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError("event_id must be a non-empty string or integer")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("event_id cannot be blank")
        return cleaned
    raise TypeError("event_id must be a string or integer")


def _normalize_event_type(value: object) -> object:
    if isinstance(value, str):
        return value.strip().upper()
    return value


EventIdStr = Annotated[str, BeforeValidator(_coerce_event_id)]
NormalizedEventType = Annotated[EventType, BeforeValidator(_normalize_event_type)]


class MatchEvent(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    event_id: EventIdStr
    match_id: str = Field(min_length=1, max_length=64)
    timestamp: str = Field(min_length=1)
    match_clock_sec: float = Field(default=0.0, ge=0.0)
    time_delta_sec: float = Field(default=0.0, ge=0.0)
    event_type: NormalizedEventType
    team_name: str = Field(
        min_length=1,
        max_length=64,
        validation_alias=AliasChoices("team_name", "team_id"),
    )
    player_name: str = Field(
        default="Unknown",
        min_length=1,
        max_length=128,
        validation_alias=AliasChoices("player_name", "player_id"),
    )
    start_x: float = Field(default=60.0, ge=0.0, le=120.0)
    start_y: float = Field(default=40.0, ge=0.0, le=80.0)
    end_x: float | None = Field(default=None, ge=0.0, le=120.0)
    end_y: float | None = Field(default=None, ge=0.0, le=80.0)
    outcome: str | None = Field(default=None, max_length=32)
    pressure_index: float = Field(default=0.0, ge=0.0, le=100.0)
    home_team: str | None = Field(default=None, max_length=64)
    away_team: str | None = Field(default=None, max_length=64)
    is_synthetic: bool = False
