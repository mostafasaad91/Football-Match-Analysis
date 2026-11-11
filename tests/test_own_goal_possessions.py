import warnings

import pandas as pd

from football_analysis.metrics.match_metrics import (
    box_entry_mask,
    build_possessions,
    deep_completion_mask,
    final_third_entry_mask,
)


def event(team_id, event_type, minute, second, x, end_x=None, **overrides):
    row = {
        "event_id": f"{minute}-{second}-{team_id}-{event_type}",
        "period_code": "1H",
        "minute": minute,
        "second": second,
        "team_id": team_id,
        "player": f"Player {team_id}",
        "type": event_type,
        "outcome": "Successful",
        "x": x,
        "y": 50.0,
        "end_x": x if end_x is None else end_x,
        "end_y": 50.0,
        "is_pass": event_type == "Pass",
        "is_shot": event_type in {"Goal", "SavedShot", "MissedShots"},
        "is_goal": event_type == "Goal",
        "is_cross": False,
        "is_penalty_shootout": False,
        "qualifier_names": [],
        "xG": 0.0,
        "xT": 0.0,
    }
    row.update(overrides)
    return row


def _events():
    return pd.DataFrame(
        [
            event(1, "Pass", 0, 1, 20, 30),
            event(2, "BallRecovery", 0, 10, 40),
            event(2, "Pass", 0, 12, 40, 70),
            event(2, "Goal", 0, 18, 88, xG=0.3),
            event(1, "Pass", 5, 0, 30, 40),
            event(1, "Goal", 5, 20, 5, is_own_goal=True, scoring_team=2),
        ]
    )


def test_own_goal_is_not_a_shot_or_goal_of_the_possession():
    _, possessions = build_possessions(_events())
    by_team = possessions.groupby("team_id")[["shots", "goals", "transition_goals"]].sum()
    assert by_team.loc[1, "shots"] == 0
    assert by_team.loc[1, "goals"] == 0
    assert by_team.loc[1, "transition_goals"] == 0
    assert by_team.loc[2, "shots"] == 1
    assert by_team.loc[2, "goals"] == 1


def test_own_goal_does_not_decide_possession_control():
    ev = pd.DataFrame(
        [
            event(2, "Pass", 0, 1, 40, 70),
            event(2, "Pass", 0, 5, 70, 80),
            event(1, "Goal", 0, 9, 5, is_own_goal=True, scoring_team=2),
        ]
    )
    annotated, possessions = build_possessions(ev)
    assert set(possessions["team_id"]) == {2}
    assert annotated["possession_id"].nunique() == 1


def test_entry_masks_with_string_outcomes_are_bool_and_warning_free():
    ev = pd.DataFrame(
        [
            event(1, "Pass", 1, 0, 50, 90),
            event(1, "Pass", 1, 5, 40, 60, outcome="Unsuccessful"),
        ]
    )
    ev["outcome"] = ev["outcome"].astype("category")
    for mask in (box_entry_mask, final_third_entry_mask, deep_completion_mask):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = mask(ev)
        assert result.dtype == bool


def test_entry_masks_on_an_empty_frame_are_bool():
    ev = pd.DataFrame([event(1, "Pass", 1, 0, 50, 90)]).iloc[0:0]
    for mask in (box_entry_mask, final_third_entry_mask, deep_completion_mask):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert mask(ev).dtype == bool


def test_missing_string_outcome_is_not_successful():
    ev = pd.DataFrame([event(1, "Pass", 1, 0, 50, 90), event(1, "Pass", 1, 5, 50, 90)])
    ev["outcome"] = pd.Series(["Successful", None], dtype="string")
    assert final_third_entry_mask(ev).tolist() == [True, False]
