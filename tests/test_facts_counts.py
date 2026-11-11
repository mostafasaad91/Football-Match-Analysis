"""Counts in the facts must use the same rows as the totals they sit beside.

Two counts in ``_fill_from_events`` kept their own row filter:

* cards counted every ``Card`` row, so a booking shown to a coach or the bench
  (a row with no player) was printed as one of the side's cards, while the
  timeline beside it already skipped those rows;
* the per-half shot count and xG took every ``is_shot`` row, own goals
  included, while the match total (xg.csv) leaves own goals and shootout kicks
  out -- so Ipswich's halves added up to 11 shots against a total of 10.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_analysis.metrics.match_facts import Side, _fill_from_events

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "sample_data" / "France_vs_England_4-6" / "events.csv"
HOME_ID, AWAY_ID = 341, 345


@pytest.fixture(scope="module")
def events() -> pd.DataFrame:
    return pd.read_csv(EVENTS, encoding="utf-8-sig", low_memory=False)


def _sides() -> dict[str, Side]:
    return {
        "home": Side("home", HOME_ID, "France", "france", "#0000ff"),
        "away": Side("away", AWAY_ID, "England", "england", "#ffffff"),
    }


def _filled(frame: pd.DataFrame) -> Side:
    sides = _sides()
    _fill_from_events(sides["home"], frame, sides)
    return sides["home"]


def _row_like(events: pd.DataFrame, **changes) -> pd.DataFrame:
    """One new row copied from a home-side row, with ``changes`` applied."""
    template = events[events["team_id"] == HOME_ID].iloc[[0]].copy()
    for column, value in changes.items():
        template[column] = value
    template.index = [events.index.max() + 1]
    return template


def _append(events: pd.DataFrame, *rows: pd.DataFrame) -> pd.DataFrame:
    frame = events
    for row in rows:
        row = row.copy()
        row.index = [frame.index.max() + 1]
        frame = pd.concat([frame, row])
    return frame


def test_cards_leave_out_staff_bookings(events):
    player = events[events["team_id"] == HOME_ID]["player"].dropna().iloc[0]
    player_card = _row_like(
        events, type="Card", player=player, minute=30, period_code="1h", is_pass=False
    )
    staff_card = _row_like(
        events, type="Card", player=np.nan, minute=31, period_code="1h", is_pass=False
    )
    frame = _append(events, player_card, staff_card)

    side = _filled(frame)

    assert side.cards == 1, f"expected the player's card only, got {side.cards}"


def test_half_shots_leave_out_own_goals_and_shootout_kicks(events):
    before = _filled(events).half

    common = dict(
        type="Goal",
        is_shot=True,
        is_pass=False,
        is_goal=True,
        outcome="Successful",
        xG=0.5,
        x=95.0,
        y=50.0,
    )
    own_goal = _row_like(
        events,
        **common,
        minute=20,
        period_code="1h",
        is_own_goal=True,
        is_penalty_shootout=False,
    )
    shootout = _row_like(
        events,
        **common,
        minute=121,
        period_code="2h",
        is_own_goal=False,
        is_penalty_shootout=True,
    )
    frame = _append(events, own_goal, shootout)

    after = _filled(frame).half

    for label in ("first", "second"):
        assert after[label]["shots"] == before[label]["shots"], (
            f"{label} half shots {after[label]['shots']} vs {before[label]['shots']}: "
            "own goal or shootout kick counted"
        )
        assert after[label]["xG"] == pytest.approx(before[label]["xG"]), (
            f"{label} half xG {after[label]['xG']} vs {before[label]['xG']}"
        )


def test_half_shots_match_the_match_total_definition(events):
    """The halves add up to the shots the xg table counts (no extra time here)."""
    side = _filled(events)
    own = events[events["team_id"] == HOME_ID]
    flag = lambda col: own[col].astype(str).str.lower().isin(("true", "1", "yes"))  # noqa: E731
    total = int((flag("is_shot") & ~flag("is_own_goal") & ~flag("is_penalty_shootout")).sum())
    assert side.half["first"]["shots"] + side.half["second"]["shots"] == total
