import itertools

import pandas as pd
import pytest
from pydantic import ValidationError

import scripts.generator as gen_module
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


def test_parameterized_match_id_loads_matching_parquet(tmp_path, monkeypatch):
    sample_df = pd.DataFrame(
        [
            {"team": "Croatia", "player": "Luka Modric"},
            {"team": "England", "player": "Jordan Henderson"},
        ]
    )
    parquet_path = tmp_path / "kloppy_normalized_9999.parquet"
    sample_df.to_parquet(parquet_path, index=False)

    monkeypatch.setattr(gen_module, "OUTPUT_DIR", str(tmp_path))
    events = generate_synthetic_stream(num_events=25, match_id=9999, save_json=False)

    assert len(events) == 25
    assert all(e["match_id"] == "SYNTH-9999" for e in events)
    assert {e["team_id"] for e in events}.issubset({"Croatia", "England"})


def test_causal_transitions_and_monotonic_timing():
    rosters = {
        "England": ["Jordan Pickford", "Harry Kane", "Raheem Sterling"],
        "France": ["Hugo Lloris", "Kylian Mbappe", "Antoine Griezmann"],
    }
    goalkeepers = {"England": "Jordan Pickford", "France": "Hugo Lloris"}
    events = generate_synthetic_stream(
        num_events=500,
        team_rosters=rosters,
        goalkeepers=goalkeepers,
        save_json=False,
    )
    assert len(events) == 500
    assert events[0]["player_id"] in rosters[events[0]["team_id"]]

    # Ball should flow across the pitch.
    pinned_ratio = sum(e["start_x"] >= 115.0 for e in events) / len(events)
    assert pinned_ratio < 0.25

    gk_names = set(goalkeepers.values())
    for event in events:
        if event["event_type"] == "SHOT":
            assert event["start_x"] >= 70.0
        if event["event_type"] in {"SAVE", "GOAL_KICK"}:
            assert event["player_id"] == goalkeepers[event["team_id"]]
        elif event["event_type"] in {"SHOT", "CARRY", "DUEL", "PRESSURE", "FOUL", "THROW_IN", "CORNER", "PENALTY"}:
            assert event["player_id"] not in gk_names
    for prev, curr in itertools.pairwise(events):
        # Player belongs to the team in possession
        assert curr["player_id"] in rosters[curr["team_id"]]

        #  Match clock increases
        assert curr["match_clock_sec"] > prev["match_clock_sec"]
        assert curr["time_delta_sec"] >= 0.2

        #  Pitch coordinates stay within bounds
        assert 0.0 <= curr["start_x"] <= 120.0
        assert 0.0 <= curr["start_y"] <= 80.0

        # Intercepted passes flip possession
        if prev["event_type"] == "PASS" and prev["outcome"] == "Intercepted":
            assert curr["team_id"] != prev["team_id"]
            assert curr["start_x"] == pytest.approx(120.0 - prev["end_x"])
            assert curr["start_y"] == pytest.approx(80.0 - prev["end_y"])

        # Causal sequences
        if curr["event_type"] == "GOAL":
            assert prev["event_type"] in {"SHOT", "PENALTY"}
            assert prev["outcome"] == "Goal"
            assert curr["player_id"] == prev["player_id"]
            assert curr["team_id"] == prev["team_id"]

        if prev["event_type"] == "GOAL":
            assert curr["event_type"] == "KICK_OFF"
            assert curr["start_x"] == 60.0
            assert curr["start_y"] == 40.0

        if prev["event_type"] == "FOUL":
            assert curr["event_type"] in {"FREE_KICK", "PENALTY"}
            assert curr["team_id"] != prev["team_id"]
            if curr["event_type"] == "PENALTY":
                assert prev["start_x"] <= 18.0
                assert 18.0 <= prev["start_y"] <= 62.0
                assert curr["start_x"] == 108.0
                assert curr["start_y"] == 40.0
            else:
                assert curr["start_x"] == pytest.approx(120.0 - prev["start_x"])
                assert curr["start_y"] == pytest.approx(80.0 - prev["start_y"])

        if prev["event_type"] == "OUT_OF_BOUNDS":
            if prev["start_x"] >= 118.0 or prev["start_x"] <= 2.0:
                assert curr["event_type"] in {"CORNER", "GOAL_KICK"}
            else:
                assert curr["event_type"] == "THROW_IN"