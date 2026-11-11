"""Possession lookups must follow each event, not its row number.

build_possessions sorts the feed by period and clock and renumbers the rows,
so its annotated frame cannot be indexed with the events' own index. A feed
whose rows are not already in clock order (late rows that sort to the top)
made "N box entries led to a shot" read other events' possessions.
"""

import pandas as pd

from football_analysis.metrics.match_metrics import (
    box_entry_mask,
    build_possessions,
    team_advanced_metrics,
)
from test_match_metrics import event

INFO = {"home_id": 1, "away_id": 2}


def _out_of_order_events(index=None):
    # Feed order differs from clock order: the away side's minute-10 rows come
    # first, the home side's minute-5 move (box entry, then a shot) comes last.
    rows = [
        event(2, "Pass", 10, 0, 20, 30, player="Away A"),
        event(2, "Pass", 10, 5, 30, 40, player="Away B"),
        event(1, "Pass", 5, 0, 20, 70, player="Alice"),
        event(1, "Pass", 5, 4, 70, 85, player="Bob"),
        event(1, "SavedShot", 5, 8, 88, player="Carol", xG=0.3),
    ]
    return pd.DataFrame(rows, index=index)


def test_box_entry_to_shot_counts_the_entry_whose_possession_shot():
    events = _out_of_order_events()
    assert int(box_entry_mask(events).sum()) == 1

    metrics = team_advanced_metrics(events, INFO)

    assert metrics["home"]["box_entries"] == 1
    assert metrics["home"]["box_entries_to_shot"] == 1, (
        "the home box entry was followed by a shot in the same possession, "
        f"got {metrics['home']['box_entries_to_shot']}"
    )
    assert metrics["away"]["box_entries_to_shot"] == 0


def test_possession_ids_for_maps_events_rows_through_their_source_position():
    from football_analysis.metrics.match_metrics import possession_ids_for

    # A non-default index too: labels are not positions.
    events = _out_of_order_events(index=[40, 41, 42, 43, 44])
    annotated, possessions = build_possessions(events)
    entries = events[box_entry_mask(events)]

    ids = possession_ids_for(annotated, events, entries.index)

    assert list(ids.index) == list(entries.index)
    shot_ids = set(possessions.loc[possessions["shots"].fillna(0) > 0, "possession_id"])
    assert ids.isin(shot_ids).tolist() == [True]
    # Each row gets its own possession: the home move and the away passes differ.
    every = possession_ids_for(annotated, events, events.index)
    assert every.loc[42] == every.loc[43] == every.loc[44]
    assert every.loc[40] == every.loc[41]
    assert every.loc[40] != every.loc[43]
