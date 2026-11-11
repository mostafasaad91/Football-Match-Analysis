"""One shot, one set-piece classification, whichever module is asked.

The set-piece board, the article/story and the report narrative each decided
what a dead ball was on their own (possession origin; shot qualifiers; shot
plus lookback), and one Aston Villa package printed 30%, 2.22 of 3.43 xG and
3.01 for the same thing. They now share ``match_metrics.shot_situation``.
"""

import pandas as pd
import pytest

from football_analysis.metrics.match_extras import set_piece_summary, xg_by_situation
from football_analysis.metrics.match_facts import MatchFacts  # noqa: F401  (import check)
from football_analysis.metrics.match_metrics import (
    dead_ball_totals,
    is_set_piece_shot,
    set_piece_breakdown,
    shot_situation,
)

A, B = 1, 2
COLUMNS = [
    "minute",
    "second",
    "team_id",
    "type",
    "x",
    "qualifier_names",
    "is_shot",
    "is_goal",
    "is_penalty",
    "xG",
]


def ev(minute, team, qualifiers=(), x=60.0, shot=False, goal=False, xg=0.0, penalty=False):
    return {
        "minute": minute,
        "second": 0,
        "team_id": team,
        "type": "Goal" if goal else ("MissedShots" if shot else "Pass"),
        "x": x,
        "qualifier_names": list(qualifiers),
        "is_shot": shot,
        "is_goal": goal,
        "is_penalty": penalty,
        "xG": xg,
    }


@pytest.fixture()
def events():
    rows = [
        # (i) corner for A, header 0.20 xG
        ev(10, A, ["CornerTaken"], x=100),
        ev(10, A, []),
        ev(10, A, ["Head"], x=94, shot=True, xg=0.20),
        # (ii) A free kick in their own half, two passes, goal tagged SetPiece
        ev(30, A, ["FreekickTaken"], x=30),
        ev(30, A, [], x=45),
        ev(30, A, [], x=70),
        ev(30, A, ["SetPiece"], x=90, shot=True, goal=True, xg=0.30),
        # (iii) B corner, A wins it and counters
        ev(50, B, ["CornerTaken"], x=100),
        ev(50, A, [], x=20),
        ev(50, A, [], x=60),
        ev(50, A, ["FastBreak"], x=88, shot=True, xg=0.10),
        # (iv) A penalty, scored
        ev(70, A, ["Penalty"], x=88, shot=True, goal=True, xg=0.78, penalty=True),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def test_each_shot_is_classified_once_and_correctly(events):
    got = shot_situation(events).tolist()
    assert got == ["corner", "open_play", "open_play", "penalty"]


def test_dead_ball_is_corners_and_free_kicks_with_penalties_on_request(events):
    assert dead_ball_totals(events, A)["xG"] == 0.20
    assert dead_ball_totals(events, A)["goals"] == 0
    with_pens = dead_ball_totals(events, A, include_penalties=True)
    assert with_pens["xG"] == pytest.approx(0.98)
    assert with_pens["goals"] == 1


def test_the_three_consumers_agree(events):
    board = set_piece_breakdown(events, A)
    board_dead = board["corner"]["xG"] + board["free_kick"]["xG"]
    board_shots = board["corner"]["shots"] + board["free_kick"]["shots"]

    summary = set_piece_summary(events, A)
    situations = xg_by_situation(events, A)

    facts_shots = [
        i for i in events.index[events["is_shot"]] if is_set_piece_shot(events, i)
    ]

    assert board_dead == summary["set_piece_xg"] == 0.20
    assert board_shots == summary["set_piece_shots"] == len(facts_shots) == 1
    assert summary["set_piece_goals"] == 0
    # The article reads the situation table: corners and free kicks only.
    assert situations["Corner"]["xG"] + situations["Free kick"]["xG"] == 0.20
    assert situations["Penalty"]["shots"] == 1
    assert situations["Throw-in"]["shots"] == 0
    assert situations["Counter"]["shots"] == 1  # the counter is not B's corner
    assert board["penalty"]["shots"] == 1


def test_opponent_corner_does_not_make_a_counter_a_set_piece(events):
    assert shot_situation(events).iloc[2] == "open_play"


def test_own_half_free_kick_chain_is_open_play_everywhere(events):
    goal = events.index[events["is_goal"] & ~events["is_penalty"]][0]
    assert not is_set_piece_shot(events, goal)
    assert set_piece_breakdown(events, A)["free_kick"]["goals"] == 0
    assert xg_by_situation(events, A)["Free kick"]["shots"] == 0
