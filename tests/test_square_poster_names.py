"""Long team names on the square poster stay clear of the score.

The names were drawn at fixed x (0.17 / 0.83) in 40 pt type with nothing
measured, so "Nottingham Forest" ran under "3–1". The board header already
fits names to the space they have; the poster now does the same.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure as mfig  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data" / "France_vs_England_4-6"


def test_long_names_do_not_run_under_the_score(tmp_path, monkeypatch):
    from football_analysis.metrics.expected_threat import rescore
    from football_analysis.metrics.match_metrics import advanced_metrics_frames
    from football_analysis.visuals import poster_square
    from football_analysis.visuals import visual_redesign_full as full

    info = {
        "home_id": 341,
        "away_id": 345,
        "home_name": "Nottingham Forest",
        "away_name": "Borussia Mönchengladbach",
        "score": "3 : 1",
        "competition": "Sample",
        "date": "2026-01-01",
    }
    events = rescore(pd.read_csv(SAMPLE / "events.csv", low_memory=False))
    xg = pd.read_csv(SAMPLE / "xg.csv")
    xg["team"] = xg["team"].replace({"France": info["home_name"], "England": info["away_name"]})
    team_metrics, _players = advanced_metrics_frames(events, info)
    full.configure_match(info, tmp_path)
    full.base.theme()

    boxes = {}
    original = mfig.Figure.savefig

    def record(self, *args, **kwargs):
        self.canvas.draw()
        renderer = self.canvas.get_renderer()
        for t in self.texts:
            label = t.get_text()
            if label in (info["home_name"], info["away_name"], "3–1"):
                boxes[label] = t.get_window_extent(renderer)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(mfig.Figure, "savefig", record)
    poster_square.build_square_poster(events, xg, team_metrics, info, tmp_path)

    score = boxes["3–1"]
    home, away = boxes[info["home_name"]], boxes[info["away_name"]]
    assert home.x1 < score.x0, (
        f"home name ends at {home.x1:.0f}px, score starts at {score.x0:.0f}px"
    )
    assert away.x0 > score.x1, (
        f"away name starts at {away.x0:.0f}px, score ends at {score.x1:.0f}px"
    )
