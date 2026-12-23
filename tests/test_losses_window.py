"""The board and the article count the same losses.

Arsenal 3-2 Man Utd: the board printed "5 of Arsenal's 66 losses led to a shot
within 12 seconds" and the article 4. The fifth shot came after fifteen.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def test_a_shot_after_twelve_seconds_is_not_counted(tmp_path, monkeypatch):
    from football_analysis.visuals import visual_redesign_full as full

    sample = Path(__file__).resolve().parents[1] / "sample_data" / "France_vs_England_4-6"
    events = pd.read_csv(sample / "events.csv", low_memory=False)
    info = {"home_id": 341, "away_id": 345, "home_name": "France", "away_name": "England"}
    full.configure_match({**info, "score": "4 : 6", "date": "2026-01-01"}, tmp_path)
    losses = pd.DataFrame({"punished": [True, True, False], "seconds_to_shot": [9.0, 15.0, None]})
    monkeypatch.setattr(full, "turnover_events", lambda *_: losses)
    said = []

    def keep(fig, name):
        said.extend(t.get_text() for t in fig.findobj(plt.Text))
        plt.close(fig)
        return Path(name)

    monkeypatch.setattr(full, "save", keep)
    full.press_and_rest(events)
    row = said.index("Led to a shot within 12 seconds")
    assert said[row + 1] == "1", said[row : row + 3]


def test_an_own_goal_is_not_a_shot_after_the_loss(monkeypatch):
    """Home lose the ball and Away, who won it, put it in their own net: no shot followed."""
    from football_analysis.metrics import match_insights as mi

    actions = pd.DataFrame(
        {
            "possession_id": [1, 2],
            "team_id": [1, 2],
            "_clock_seconds": [10.0, 14.0],
            "type": ["Pass", "Goal"],
            "outcome": ["Unsuccessful", "Successful"],
            "x": [60.0, 5.0],
            "y": [50.0, 50.0],
            "is_shot": [False, True],
            "is_own_goal": [False, True],
            "xG": [0.0, 0.0],
        }
    )
    possessions = pd.DataFrame(
        {
            "possession_id": [1, 2],
            "team_id": [1, 2],
            "period_order": [1, 1],
            "start_time": [5.0, 11.0],
            "end_time": [10.0, 14.0],
            "end_x": [60.0, 5.0],
            "end_y": [50.0, 50.0],
            "start_reason": ["recovery", "recovery"],
        }
    )
    monkeypatch.setattr(mi, "possession_observations", lambda _events: (actions, possessions))
    for name in ("player_observations", "verified_receptions", "score_spells"):
        monkeypatch.setattr(mi, name, lambda *_: None)
    losses = mi.build_insights(actions, None, {"home_id": 1, "away_id": 2})["losses"]
    assert len(losses) == 1
    assert not losses.loc[0, "shot_within_12"]
