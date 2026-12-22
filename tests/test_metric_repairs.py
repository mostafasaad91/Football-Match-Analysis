"""Each test pins one defect found in the December 2026 audit of the metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from football_analysis.metrics import advanced_events as ae


def _rows(*rows: dict) -> pd.DataFrame:
    """Events with the columns the metrics read; each row states what differs."""
    base = {
        "period_code": "1h",
        "minute": 10,
        "second": 0,
        "team_id": 1,
        "player": "A",
        "type": "Pass",
        "outcome": "Successful",
        "x": 50.0,
        "y": 50.0,
        "end_x": 60.0,
        "end_y": 50.0,
        "xG": 0.0,
        "qualifier_names": "[]",
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    frame["event_id"] = range(len(frame))
    frame["is_pass"] = frame["type"].eq("Pass")
    frame["is_shot"] = frame["type"].isin(["Goal", "SavedShot", "MissedShots"])
    for column in ("is_goal", "is_own_goal", "is_penalty", "is_penalty_shootout"):
        if column not in frame:
            frame[column] = frame["type"].eq("Goal") if column == "is_goal" else False
        frame[column] = frame[column].fillna(False).astype(bool)
    return frame


def test_first_half_added_time_is_read_before_the_second_half():
    from football_analysis.metrics.match_metrics import pass_links, shot_situation

    events = _rows(
        {"minute": 47, "player": "A"},
        {"minute": 47, "second": 5, "player": "B"},
        {"minute": 47, "second": 6, "type": "MissedShots", "player": "C"},
        {"period_code": "2h", "minute": 47, "second": 2, "player": "D"},
        {
            "period_code": "2h",
            "minute": 47,
            "second": 5,
            "player": "E",
            "qualifier_names": "['CornerTaken']",
        },
    )
    links = pass_links(events, 1)
    assert links[("A", "B")] == 1
    assert ("A", "D") not in links
    # The second half's corner is not what led to the first half's shot.
    assert shot_situation(events).tolist() == ["open_play"]


def test_a_corner_played_back_is_a_set_piece_not_a_cutback():
    corner = {"x": 99.5, "y": 0.5, "end_x": 90.0, "end_y": 45.0, "is_cross": True}
    events = _rows({**corner, "qualifier_names": "['Cross', 'CornerTaken']"}, {**corner, "x": 95.0})
    assert ae.classify_crosses(events)["cross_type"].tolist() == ["Set-Piece", "Cutback"]


def test_a_substitution_row_does_not_start_a_build_up_sequence():
    on = {"type": "SubstitutionOn", "x": 0.0, "end_x": float("nan"), "second": 1}
    move = [{"second": 3 + i, "x": 60.0 + 5 * i, "end_x": 65.0 + 5 * i} for i in range(3)]
    with_sub = ae.buildup_sequences(_rows(on, *move))
    assert with_sub["progress_m"].tolist() == [pytest.approx(15.0 * 1.05)]
    pd.testing.assert_frame_equal(with_sub, ae.buildup_sequences(_rows(*move)))


def test_a_counterpress_wins_the_ball_only_when_it_is_won():
    loss = {"type": "Dispossessed", "x": 60.0, "outcome": "Unsuccessful"}

    def response(**row):
        found = ae.counterpress_windows(_rows(loss, {"second": 2, **row}))
        return found.iloc[0][["response_type", "success"]].tolist()

    assert response(type="Tackle") == ["Tackle", True]
    assert response(type="Interception") == ["Interception", True]
    assert response(type="Tackle", outcome="Unsuccessful") == ["Tackle", False]
    assert response(type="BlockedPass") == ["BlockedPass", False]
    assert response(type="Foul", outcome="Unsuccessful") == ["Foul", False]
    assert response(type="Foul") == ["None", False]  # a foul won is no response


def test_a_ball_that_went_out_is_not_a_loss_to_counterpress():
    out = {"outcome": "Unsuccessful", "end_x": 70.0}
    for restart in ("ThrowIn", "GoalKick"):
        restarted = {"second": 4, "team_id": 2, "qualifier_names": f"['{restart}']"}
        assert ae.counterpress_windows(_rows(out, restarted)).empty


def test_half_xg_is_split_by_period_and_leaves_own_goals_out():
    from football_analysis.prose.tactical_article import _half_xg

    shot = {"type": "MissedShots", "xG": 0.2}
    events = _rows(
        {**shot, "minute": 47},
        {**shot, "period_code": "2h", "minute": 45, "xG": 0.3},
        {**shot, "period_code": "2h", "minute": 80, "type": "Goal", "is_own_goal": True},
        {**shot, "period_code": "pso", "minute": 120, "is_penalty_shootout": True},
    )
    assert _half_xg(events, 1) == (pytest.approx(0.2), pytest.approx(0.3))
