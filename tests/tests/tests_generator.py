import pytest
from pydantic import ValidationError

from scripts.generator import SyntheticMatchEvent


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