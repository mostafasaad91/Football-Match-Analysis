"""One definition, one label per idea.

Four things were each defined twice and read as errors beside each other:
defensive height (0-100 units printed as metres vs real metres on the board),
"won the ball" (ball-winning actions vs possession regains), corners
(CornerAwarded vs the CornerTaken qualifier) and the xT totals.
"""

import pandas as pd
import pytest

from football_analysis.metrics import match_metrics as mm


def _row(team, kind, minute, x, y=50.0, outcome="Successful", qualifiers=()):
    return {
        "event_id": f"{minute}-{team}-{kind}-{x}",
        "period_code": "1H",
        "minute": minute,
        "second": 0,
        "team_id": team,
        "player": f"P{team}",
        "type": kind,
        "outcome": outcome,
        "x": x,
        "y": y,
        "end_x": x,
        "end_y": y,
        "is_pass": kind == "Pass",
        "is_shot": False,
        "is_goal": False,
        "is_cross": False,
        "is_penalty_shootout": False,
        "qualifier_names": list(qualifiers),
        "xG": 0.0,
        "xT": 0.0,
    }


def _defensive_feed():
    return pd.DataFrame(
        [
            _row(1, "Tackle", 1, 20.0),
            _row(1, "Tackle", 2, 90.0, outcome="Unsuccessful"),  # lost: not a win
            _row(1, "Interception", 3, 40.0),
            _row(1, "BallRecovery", 4, 60.0),
            _row(1, "Clearance", 5, 5.0),  # stopped, not won
            _row(2, "Interception", 6, 80.0),
        ]
    )


# ── A: defensive height ────────────────────────────────────────────────
def test_defensive_height_is_real_metres_from_own_goal():
    # won set: x 20, 40, 60 -> mean 40 on the 0-100 scale -> 42 m of 105
    assert mm.defensive_height_m(_defensive_feed(), 1) == pytest.approx(42.0)
    assert mm.defensive_height_m(_defensive_feed(), 3) == 0.0


def test_the_board_prints_the_same_metres_as_the_function(monkeypatch):
    from football_analysis.visuals import visual_redesign_full as full

    class _Stop(Exception):
        pass

    seen = {}

    def header(fig, title, *a, **k):
        seen["title"] = title
        raise _Stop

    monkeypatch.setattr(full.base, "amoled_header", header)
    monkeypatch.setitem(full.TEAM_NAME, full.HOME_ID, "Reds")
    feed = _defensive_feed()
    feed["team_id"] = feed["team_id"].map({1: full.HOME_ID, 2: full.AWAY_ID})
    with pytest.raises(_Stop):
        full.defensive_activity(feed, full.HOME_ID, 1)
    metres = mm.defensive_height_m(feed, full.HOME_ID)
    assert f"{metres:.0f} m from their goal" in seen["title"]
    assert mm.LABEL_BALL_WINNING in seen["title"]  # B


def test_the_prose_prints_the_boards_metres_not_the_0_100_mean(sample_package_dir):
    from football_analysis.metrics.match_facts import load_match
    from football_analysis.prose import tactical_article as ta

    facts = load_match(sample_package_dir)
    events = pd.read_csv(sample_package_dir / "events.csv", encoding="utf-8-sig", low_memory=False)
    x = ta._Extras(facts, events)
    for side in facts.sides:
        metres = mm.defensive_height_m(events, side.team_id)
        assert side.ball_won_height_m == pytest.approx(metres)
        text = " ".join(ta._without_ball(facts, x, side))
        assert f"{metres:.0f} m" in text
        assert "metres up the pitch" not in text
        # the 0-100 mean is a different number and must not be printed as metres
        assert f"{side.def_action_avg_x:.0f} metres" not in text


# ── B: one label per count ─────────────────────────────────────────────
def test_ball_winning_actions_and_possession_regains_have_distinct_labels():
    from football_analysis.visuals import insight_visuals as iv

    assert mm.LABEL_BALL_WINNING != mm.LABEL_POSSESSIONS_WON_BACK
    regain_text = iv.regain_count_text(78)
    assert "78" in regain_text
    assert mm.LABEL_POSSESSIONS_WON_BACK in regain_text
    assert "ball won" not in regain_text and "balls won" not in regain_text
    assert "won the ball" not in mm.LABEL_BALL_WINNING


# ── C: corners ─────────────────────────────────────────────────────────
def _corner_feed():
    # Team 1: 3 CornerAwarded (Successful) but only 2 taken; team 2: 1 awarded, 2 taken.
    rows = [_row(1, "CornerAwarded", m, 100.0) for m in (1, 2, 3)]
    rows += [_row(2, "CornerAwarded", m, 0.0, outcome="Unsuccessful") for m in (1, 2, 3)]
    rows += [_row(2, "CornerAwarded", 9, 100.0)]
    rows += [_row(1, "Pass", m, 100.0, qualifiers=["CornerTaken"]) for m in (1, 2)]
    rows += [_row(2, "Pass", m, 100.0, qualifiers=["CornerTaken"]) for m in (5, 9)]
    return pd.DataFrame(rows)


def test_one_corner_count_for_every_consumer():
    from football_analysis.metrics.match_extras import set_piece_summary

    feed = _corner_feed()
    assert mm.corners_taken(feed, 1) == 2
    assert mm.corners_taken(feed, 2) == 2
    for team in (1, 2):
        assert set_piece_summary(feed, team)["corners"] == mm.corners_taken(feed, team)


def test_match_facts_and_extra_stats_use_the_same_corner_count(sample_package_dir):
    from football_analysis.metrics.match_facts import load_match

    events = pd.read_csv(sample_package_dir / "events.csv", encoding="utf-8-sig", low_memory=False)
    facts = load_match(sample_package_dir)
    for side in facts.sides:
        assert side.corners == mm.corners_taken(events, side.team_id)


# ── D: the statistics-board xT label ───────────────────────────────────
def test_the_statistics_board_names_its_xt_precisely():
    assert mm.LABEL_STATS_XT == "Positive pass & carry xT"
    assert mm.LABEL_STATS_XT not in ("xT", "Pass xT")
    import inspect

    from football_analysis.reports import match_report

    assert "mm.LABEL_STATS_XT" in inspect.getsource(match_report) or "LABEL_STATS_XT" in (
        inspect.getsource(match_report)
    )
