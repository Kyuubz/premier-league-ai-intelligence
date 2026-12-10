from hypothesis import given, strategies as st

from src.db.repository import _apply_event_to_team_stats, _empty_team_stats

_EVENT_TYPES = st.sampled_from(
    ["PASS", "SHOT", "PENALTY", "GOAL", "CORNER", "FOUL", "TACKLE", "CLEARANCE", "SAVE"]
)
_OUTCOMES = st.one_of(
    st.none(),
    st.sampled_from(["Complete", "Incomplete", "Goal", "Saved", "On Target", "Off Target", "Blocked"]),
)
_EVENT_STRATEGY = st.tuples(
    st.text(min_size=1, max_size=8, alphabet="abcdef0123456789"),
    _EVENT_TYPES,
    _OUTCOMES,
)


def _fold_events(events: list[tuple[str, str, str | None]]) -> dict[str, int]:
    stats = _empty_team_stats()
    seen_ids: set[str] = set()
    for event_id, event_type, outcome in events:
        if event_id in seen_ids:
            continue
        seen_ids.add(event_id)
        stats = _apply_event_to_team_stats(stats, event_type, outcome)
    return stats


@given(events=st.lists(_EVENT_STRATEGY, max_size=50), data=st.data())
def test_stats_invariant_under_shuffle_and_deduplication(
    events: list[tuple[str, str, str | None]],
    data: st.DataObject,
) -> None:
    canonical_by_id: dict[str, tuple[str, str, str | None]] = {}
    stream: list[tuple[str, str, str | None]] = []
    for event_id, event_type, outcome in events:
        canonical = canonical_by_id.setdefault(event_id, (event_id, event_type, outcome))
        stream.append(canonical)

    unique_events = list(canonical_by_id.values())
    shuffled_stream = data.draw(st.permutations(stream))

    from_original = _fold_events(stream)
    from_shuffled = _fold_events(shuffled_stream)
    from_deduped = _fold_events(unique_events)

    assert from_original == from_shuffled
    assert from_original == from_deduped
    assert from_original["possession_events"] == len(unique_events)
    assert from_original["shots_on_target"] <= from_original["shots"]