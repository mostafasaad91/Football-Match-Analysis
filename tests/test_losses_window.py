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
