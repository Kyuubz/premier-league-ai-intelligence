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
        end_x=75.5,
        end_y=42.0,
        outcome="Successful",
        pressure_index=45.2,
    )
    assert event.is_synthetic is True
    assert 0.0 <= event.start_x <= 120.0
    assert 0.0 <= event.start_y <= 80.0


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
    events = generate_synthetic_stream(
        num_events=500,
        teams=["England", "France"],
        players=["Harry Kane", "Kylian Mbappe"],
        save_json=False,
    )
    assert len(events) == 500

    for prev, curr in itertools.pairwise(events):
        # 1. Match clock strictly increases
        assert curr["match_clock_sec"] > prev["match_clock_sec"]
        assert curr["time_delta_sec"] >= 0.2

        # 2. Pitch boundaries respected
        assert 0.0 <= curr["start_x"] <= 120.0
        assert 0.0 <= curr["start_y"] <= 80.0

        # 3. GOAL only follows a scored SHOT or PENALTY
        if curr["event_type"] == "GOAL":
            assert prev["event_type"] in {"SHOT", "PENALTY"}
            assert prev["outcome"] == "Goal"

        # 4. GOAL resets to KICK_OFF at center spot with flipped possession
        if prev["event_type"] == "GOAL":
            assert curr["event_type"] == "KICK_OFF"
            assert (curr["start_x"], curr["start_y"]) == (60.0, 40.0)
            assert curr["team_id"] != prev["team_id"]

        # 5. PENALTY only occurs after a FOUL inside the 18-yard box
        if curr["event_type"] == "PENALTY":
            assert prev["event_type"] == "FOUL"
            assert prev["start_x"] >= 102.0
            assert 18.0 <= prev["start_y"] <= 62.0