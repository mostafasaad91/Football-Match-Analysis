"""Situation labels on story slide 2 must fit the segment they name.

A segment was labelled whenever it was worth 0.4 xG or more, whatever its
width. Three neighbouring segments (Counter, Corner, Penalty) each cleared
that bar and their names overprinted: "CountCornerPenalty".
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure as mfig  # noqa: E402
import pytest  # noqa: E402


def test_segment_labels_do_not_overprint(sample_package_dir, tmp_path, monkeypatch):
    import json

    import pandas as pd

    from football_analysis.metrics.expected_threat import rescore
    from football_analysis.visuals import poster_story
    from football_analysis.visuals import visual_redesign_full as full
    from football_analysis.visuals.visualization_components import text_overlaps

    pkg = sample_package_dir
    info = json.loads((pkg / "match_info.json").read_text(encoding="utf-8-sig"))
    events = rescore(pd.read_csv(pkg / "events.csv", low_memory=False))
    xg = pd.read_csv(pkg / "xg.csv")
    players = pd.read_csv(pkg / "players.csv")
    full.configure_match(info, tmp_path)
    full.base.theme()

    # A match whose xG is spread over four situations, so neighbouring
    # segments are each wide enough for 0.4 xG but too narrow for their name.
    from football_analysis.metrics import match_extras as me

    real = me.match_extras(events, info)
    spread = {
        "Open play": {"xG": 1.8},
        "Counter": {"xG": 0.45},
        "Corner": {"xG": 0.45},
        "Free kick": {"xG": 0.0},
        "Throw-in": {"xG": 0.0},
        "Penalty": {"xG": 0.45},
    }
    for side in ("home", "away"):
        real[side]["xg_by_situation"] = {**real[side]["xg_by_situation"], **spread}
    monkeypatch.setattr(me, "match_extras", lambda *a, **k: real)

    clashes = []
    original = mfig.Figure.savefig

    def record(self, *args, **kwargs):
        self.canvas.draw()
        clashes.extend(
            p
            for p in text_overlaps(self, min_share=0.05)
            if {"Counter", "Corner", "Penalty", "Open"} & set(p)
        )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(mfig.Figure, "savefig", record)
    poster_story.build_story_posters(
        events,
        xg,
        players,
        info,
        tmp_path,
        home_color=full.HOME,
        away_color=full.AWAY,
        score="1 — 2",
        competition="Sample",
        date="2026-01-01",
        headline="Test",
    )
    assert not clashes, clashes
