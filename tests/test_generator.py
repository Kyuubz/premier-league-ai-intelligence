import itertools

import pytest
from pydantic import ValidationError

from scripts.generator import SyntheticMatchEvent, generate_synthetic_stream


def test_synthetic_match_event_valid():
    event = SyntheticMatchEvent(
        event_id=1,
        event_type="PASS",
        team_id="England",
        player_id="Harry Kane",
        start_x=60.0,
        start_y=40.0,
        end_x=75.0,
        end_y=45.0,
        outcome="Successful",
        pressure_index=32.5,
    )
    assert event.is_synthetic is True
    assert event.start_x == 60.0


def test_synthetic_match_event_rejects_invalid_types():
    with pytest.raises(ValidationError):
        SyntheticMatchEvent(
            event_id="not-an-int",
            event_type="PASS",
            team_id="England",
            player_id="Harry Kane",
            start_x="bad-coord",
            start_y=40.0,
            pressure_index=10.0,
        )


def test_causal_transitions_and_monotonic_timing():
    rosters = {
        "England": ["Harry Kane", "Raheem Sterling"],
        "France": ["Kylian Mbappe", "Antoine Griezmann"],
    }
    events = generate_synthetic_stream(
        num_events=500,
        team_rosters=rosters,
        save_json=False,
    )
    assert len(events) == 500
    assert events[0]["player_id"] in rosters[events[0]["team_id"]]

    # Ball should flow across the pitch rather than getting pinned at the goal line
    pinned_ratio = sum(e["start_x"] >= 115.0 for e in events) / len(events)
    assert pinned_ratio < 0.15

    for prev, curr in itertools.pairwise(events):
        # 0. Player strictly belongs to the team in possession
        assert curr["player_id"] in rosters[curr["team_id"]]

        # 1. Match clock strictly increases
        assert curr["match_clock_sec"] > prev["match_clock_sec"]
        assert curr["time_delta_sec"] >= 0.2

        # 2. Pitch coordinates stay within 120x80 bounds
        assert 0.0 <= curr["start_x"] <= 120.0
        assert 0.0 <= curr["start_y"] <= 80.0

        # 3. Intercepted passes flip possession and mirror pitch coordinates
        if prev["event_type"] == "PASS" and prev["outcome"] == "Intercepted":
            assert curr["team_id"] != prev["team_id"]
            assert curr["start_x"] == pytest.approx(120.0 - prev["end_x"])
            assert curr["start_y"] == pytest.approx(80.0 - prev["end_y"])

        # 4. Domain invariants: causal sequences
        if curr["event_type"] == "GOAL":
            assert prev["event_type"] in {"SHOT", "PENALTY"}
            assert prev["outcome"] == "Goal"

        if prev["event_type"] == "GOAL":
            assert curr["event_type"] == "KICK_OFF"
            assert curr["start_x"] == 60.0
            assert curr["start_y"] == 40.0

        if curr["event_type"] == "PENALTY":
            assert prev["event_type"] == "FOUL"
            assert prev["start_x"] >= 102.0
            assert 18.0 <= prev["start_y"] <= 62.0