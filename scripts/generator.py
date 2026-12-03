import argparse
import json
import math
import os
import random
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.schemas.events import EventType, MatchEvent

try:
    from scripts.unify_kloppy import standardize_coordinates
except ImportError:
    from unify_kloppy import standardize_coordinates

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


WEIGHTED_TRANSITIONS: dict[str, dict[str, float]] = {
    "KICK_OFF": {"PASS": 0.92, "CARRY": 0.08},
    "PASS": {
        "PASS": 0.52,
        "CARRY": 0.22,
        "PRESSURE": 0.11,
        "SHOT": 0.06,
        "FOUL": 0.05,
        "OUT_OF_BOUNDS": 0.04,
    },
    "CARRY": {"PASS": 0.52, "DUEL": 0.18, "PRESSURE": 0.14, "SHOT": 0.10, "FOUL": 0.06},
    "PRESSURE": {"PASS": 0.55, "DUEL": 0.28, "FOUL": 0.17},
    "DUEL": {"PASS": 0.50, "CARRY": 0.30, "FOUL": 0.20},
    "FREE_KICK": {"PASS": 0.72, "CARRY": 0.15, "SHOT": 0.13},
    "SAVE": {"PASS": 0.65, "CARRY": 0.35},
    "GOAL": {"KICK_OFF": 1.0},
    "OUT_OF_BOUNDS": {"THROW_IN": 0.70, "CORNER": 0.15, "GOAL_KICK": 0.15},
    "THROW_IN": {"PASS": 0.85, "CARRY": 0.15},
    "CORNER": {"PASS": 0.60, "SHOT": 0.40},
    "GOAL_KICK": {"PASS": 0.90, "CARRY": 0.10},
}

EVENT_DELAY_PARAMS: dict[str, tuple[float, float]] = {
    "PASS": (2.2, 0.45),
    "CARRY": (1.8, 0.40),
    "PRESSURE": (1.2, 0.35),
    "DUEL": (1.3, 0.35),
    "SHOT": (1.1, 0.35),
    "SAVE": (0.6, 0.25),
    "GOAL": (0.7, 0.20),
    "FOUL": (1.4, 0.35),
    "OUT_OF_BOUNDS": (1.5, 0.35),
    "THROW_IN": (11.0, 0.40),
    "CORNER": (18.0, 0.35),
    "GOAL_KICK": (16.0, 0.35),
    "FREE_KICK": (22.0, 0.45),
    "PENALTY": (38.0, 0.30),
    "KICK_OFF": (42.0, 0.25),
}


def sample_time_delta(next_event: str) -> float:
    mean_sec, sigma = EVENT_DELAY_PARAMS.get(next_event, (2.5, 0.45))
    mu = math.log(mean_sec) - (sigma**2) / 2
    return round(max(0.2, random.lognormvariate(mu, sigma)), 2)


def _choose_weighted_next(state: str, pitch_x: float = 60.0) -> str:
    options = dict(WEIGHTED_TRANSITIONS[state])
    if "SHOT" in options and pitch_x < 70.0:
        options.pop("SHOT")
    return random.choices(list(options.keys()), weights=list(options.values()), k=1)[0]


def _flip_pitch_coords(x: float, y: float) -> tuple[float, float]:
    """Mirror 120x80 coordinates when possession changes between teams."""
    return round(120.0 - x, 1), round(80.0 - y, 1)


def _infer_goalkeepers(df: pd.DataFrame, team_rosters: dict[str, list[str]]) -> dict[str, str]:
    valid_df = df.dropna(subset=["team", "player"])
    valid_df = valid_df[valid_df["player"] != "Unknown"]
    goalkeepers: dict[str, str] = {}

    for team, roster in team_rosters.items():
        if not roster:
            continue
        team_events = valid_df[valid_df["team"] == team]
        gk_events = (
            team_events[team_events["event_type"] == "GOALKEEPER"]
            if "event_type" in team_events.columns
            else pd.DataFrame()
        )
        if not gk_events.empty:
            goalkeepers[team] = str(gk_events["player"].mode().iloc[0])
            continue

        if "x_norm" in team_events.columns and not team_events.empty:
            counts = team_events["player"].value_counts()
            frequent = counts[counts >= 3].index
            sub = team_events[team_events["player"].isin(frequent)] if len(frequent) > 0 else team_events
            goalkeepers[team] = str(sub.groupby("player")["x_norm"].mean().idxmin())
        else:
            goalkeepers[team] = roster[0]

    return goalkeepers


def generate_synthetic_stream(
    num_events: int = 100,
    match_id: int = 8650,
    teams: list[str] | None = None,
    players: list[str] | None = None,
    team_rosters: dict[str, list[str]] | None = None,
    goalkeepers: dict[str, str] | None = None,
    save_json: bool = True,
) -> list[dict]:
    if team_rosters is None:
        if teams is None or players is None:
            kloppy_path = os.path.join(OUTPUT_DIR, f"kloppy_normalized_{match_id}.parquet")
            if not os.path.exists(kloppy_path):
                print(f"Normalized data for match {match_id} not found locally; fetching via Kloppy...")
                kloppy_path = standardize_coordinates(match_id=match_id)
            else:
                print(f"Loading historical Kloppy data for match {match_id} to seed synthetic engine...")

            df = pd.read_parquet(kloppy_path)
            valid_df = df.dropna(subset=["team", "player"])
            valid_df = valid_df[valid_df["player"] != "Unknown"]
            raw_rosters = (
                valid_df.groupby("team")["player"]
                .unique()
                .apply(list)
                .to_dict()
            )
            inferred_gks = _infer_goalkeepers(valid_df, raw_rosters)
            orig_teams = list(raw_rosters.keys())
            if teams is not None:
                team_rosters = {}
                mapped_gks: dict[str, str] = {}
                for idx, requested_team in enumerate(teams):
                    if idx < len(orig_teams):
                        src_team = orig_teams[idx]
                        team_rosters[requested_team] = raw_rosters[src_team]
                        if src_team in inferred_gks:
                            mapped_gks[requested_team] = inferred_gks[src_team]
                    else:
                        team_rosters[requested_team] = [f"{requested_team} Player {n}" for n in range(1, 12)]
                if goalkeepers is None:
                    goalkeepers = mapped_gks
            else:
                team_rosters = raw_rosters
                teams = orig_teams
                if goalkeepers is None:
                    goalkeepers = inferred_gks
        else:
            team_rosters = {team: players for team in teams}
    elif teams is None:
        teams = list(team_rosters.keys())

    if len(teams) < 2:
        teams = [*teams, "Opponent FC"]
        team_rosters.setdefault("Opponent FC", ["Opponent Player"])

    if goalkeepers is None:
        goalkeepers = {team: roster[0] for team, roster in team_rosters.items() if roster}

    home_team, away_team = teams[0], teams[1]
    outfield_rosters = {
        team: [p for p in roster if p != goalkeepers.get(team)] or roster
        for team, roster in team_rosters.items()
    }

    synth_match_id = f"SYNTH-{match_id}"
    current_state = "KICK_OFF"
    possession_idx = 0
    pitch_x, pitch_y = 60.0, 40.0
    sim_start = datetime.now(timezone.utc)  # noqa: UP017
    clock_sec = 0.0
    delta_sec = 0.0

    last_shooter: str | None = None
    stream: list[dict] = []
    for i in range(1, num_events + 1):
        team_name = teams[possession_idx]
        roster = team_rosters.get(team_name) or ["Unknown Player"]
        gk_id = goalkeepers.get(team_name)
        outfield = outfield_rosters.get(team_name) or roster

        if current_state == "GOAL" and last_shooter:
            player_name = last_shooter
        elif (
            current_state in {"SAVE", "GOAL_KICK"}
            or current_state in {"PASS", "FREE_KICK"}
            and pitch_x <= 18.0
            and random.random() < 0.35
        ):
            player_name = gk_id or random.choice(roster)
        else:
            player_name = random.choice(outfield)

        if current_state in {"SHOT", "PENALTY"}:
            last_shooter = player_name
        else:
            last_shooter = None

        start_x = round(pitch_x, 1)
        start_y = round(pitch_y, 1)
        end_x: float | None = None
        end_y: float | None = None
        outcome: str | None = None

        if current_state in {"PASS", "CARRY", "FREE_KICK", "THROW_IN", "CORNER", "GOAL_KICK"}:
            dx = (
                random.uniform(5.0, 28.0)
                if current_state in {"GOAL_KICK", "CORNER"}
                else random.uniform(-12.0, 24.0)
            )
            dy = random.uniform(-16.0, 16.0)
            end_x = max(0.0, min(120.0, round(pitch_x + dx, 1)))
            end_y = max(0.0, min(80.0, round(pitch_y + dy, 1)))
            pitch_x, pitch_y = end_x, end_y

            if current_state == "PASS":
                outcome = random.choices(
                    ["Successful", "Incomplete", "Intercepted"],
                    weights=[0.80, 0.12, 0.08],
                )[0]
                if outcome == "Intercepted":
                    possession_idx = 1 - possession_idx
                    pitch_x, pitch_y = _flip_pitch_coords(pitch_x, pitch_y)
            next_state = _choose_weighted_next(current_state, pitch_x)

        elif current_state == "DUEL":
            if random.random() < 0.50:
                possession_idx = 1 - possession_idx
                pitch_x, pitch_y = _flip_pitch_coords(pitch_x, pitch_y)
            next_state = _choose_weighted_next("DUEL", pitch_x)

        elif current_state == "SHOT":
            end_x = 120.0
            end_y = round(random.uniform(34.0, 46.0), 1)
            outcome = random.choices(
                ["Goal", "Saved", "Off Target"],
                weights=[0.11, 0.54, 0.35],
            )[0]
            if outcome == "Goal":
                next_state = "GOAL"
                pitch_x, pitch_y = end_x, end_y
            elif outcome == "Saved":
                next_state = "SAVE"
                possession_idx = 1 - possession_idx
                pitch_x, pitch_y = 6.0, round(80.0 - end_y, 1)
            else:
                next_state = "GOAL_KICK"
                possession_idx = 1 - possession_idx
                pitch_x, pitch_y = 6.0, 40.0

        elif current_state == "PENALTY":
            end_x = 120.0
            end_y = round(random.uniform(36.0, 44.0), 1)
            outcome = random.choices(["Goal", "Saved"], weights=[0.76, 0.24])[0]
            if outcome == "Goal":
                next_state = "GOAL"
                pitch_x, pitch_y = end_x, end_y
            else:
                next_state = "SAVE"
                possession_idx = 1 - possession_idx
                pitch_x, pitch_y = 6.0, round(80.0 - end_y, 1)

        elif current_state == "FOUL":
            fouled_in_own_box = pitch_x <= 18.0 and 18.0 <= pitch_y <= 62.0
            possession_idx = 1 - possession_idx
            if fouled_in_own_box:
                next_state = "PENALTY"
                pitch_x, pitch_y = 108.0, 40.0
            else:
                next_state = "FREE_KICK"
                pitch_x, pitch_y = _flip_pitch_coords(pitch_x, pitch_y)

        elif current_state == "GOAL":
            next_state = "KICK_OFF"
            possession_idx = 1 - possession_idx
            pitch_x, pitch_y = 60.0, 40.0

        elif current_state == "OUT_OF_BOUNDS":
            if pitch_x >= 118.0:
                next_state = random.choices(["CORNER", "GOAL_KICK"], weights=[0.45, 0.55])[0]
                if next_state == "CORNER":
                    pitch_x, pitch_y = 120.0, 0.0 if pitch_y < 40.0 else 80.0
                else:
                    possession_idx = 1 - possession_idx
                    pitch_x, pitch_y = 6.0, 40.0
            elif pitch_x <= 2.0:
                next_state = random.choices(["CORNER", "GOAL_KICK"], weights=[0.45, 0.55])[0]
                if next_state == "CORNER":
                    pitch_x, pitch_y = 120.0, 80.0 if pitch_y < 40.0 else 0.0
                else:
                    pitch_x, pitch_y = 6.0, 40.0
            else:
                next_state = "THROW_IN"
                if random.random() < 0.50:
                    possession_idx = 1 - possession_idx
                    pitch_x, pitch_y = _flip_pitch_coords(pitch_x, pitch_y)
                pitch_y = 0.0 if pitch_y < 40.0 else 80.0

        else:
            next_state = _choose_weighted_next(current_state, pitch_x)

        validated_event = MatchEvent(
            event_id=str(i),
            match_id=synth_match_id,
            timestamp=(sim_start + timedelta(seconds=clock_sec)).isoformat(),
            match_clock_sec=round(clock_sec, 2),
            time_delta_sec=delta_sec,
            event_type=EventType(current_state),
            team_name=team_name,
            player_name=player_name,
            start_x=start_x,
            start_y=start_y,
            end_x=end_x,
            end_y=end_y,
            outcome=outcome,
            pressure_index=round(random.uniform(0, 100), 2),
            home_team=home_team,
            away_team=away_team,
            is_synthetic=True,
        )
        stream.append(validated_event.model_dump(mode="json"))

        delta_sec = sample_time_delta(next_state)
        clock_sec += delta_sec
        current_state = next_state

    if save_json:
        output_path = os.path.join(OUTPUT_DIR, "live_synthetic_stream.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(stream, f, indent=4)
        print(
            f"Generated {num_events} synthetic events for match {match_id} "
            f"({round(clock_sec / 60, 1)} match mins)."
        )

    return stream


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic match event stream.")
    parser.add_argument("--match-id", type=int, default=8650, help="StatsBomb open-data match ID")
    parser.add_argument("--num-events", type=int, default=100, help="Number of events to generate")
    args = parser.parse_args()
    generate_synthetic_stream(num_events=args.num_events, match_id=args.match_id)