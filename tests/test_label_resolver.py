"""Regression tests for the annotation-label nudger and where it is used.

Two ways the nudger made overlaps worse instead of better:

* a label it could not place within ``tries`` was left at its last trial
  offset, far from its anchor, instead of where it started;
* it ran after ``scatter_labels.label_players`` on the insight player
  scatters, moving labels the measured solver had already placed, which
  produced new overlaps and pushed names off the axes.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from football_analysis.visuals import visualization_components as vc


def _clashes(a, b):
    # Same tolerance the resolver uses.
    return min(a.x1, b.x1) > max(a.x0, b.x0) + 1 and min(a.y1, b.y1) > max(a.y0, b.y0) + 1


def test_label_that_cannot_be_placed_returns_to_its_original_offset():
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # Twelve labels on one anchor, each starting at the same offset: with
    # tries=2 there are only five vertical slots, so most cannot be placed.
    labels = [
        ax.annotate(f"Label number {i}", xy=(0.5, 0.5), xytext=(4, 0), textcoords="offset points")
        for i in range(12)
    ]
    originals = [tuple(t.xyann) for t in labels]
    step, tries = 7.0, 2
    vc.resolve_label_overlaps(ax, step=step, tries=tries)

    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in labels]
    stuck = 0
    for i, label in enumerate(labels):
        still_clashing = any(_clashes(boxes[i], boxes[j]) for j in range(i))
        moved = np.hypot(label.xyann[0] - originals[i][0], label.xyann[1] - originals[i][1])
        if still_clashing:
            stuck += 1
            # A label with no free slot stays where it was placed, not at the
            # last offset that was tried.
            assert tuple(label.xyann) == originals[i], (label.get_text(), label.xyann, originals[i])
        else:
            assert moved <= tries * step + 1e-9
    assert stuck > 0, "fixture must contain labels the resolver cannot place"
    plt.close(fig)


def test_insight_player_scatter_keeps_label_players_result(monkeypatch, tmp_path):
    from football_analysis.visuals import insight_visuals

    calls = []
    monkeypatch.setattr(vc, "resolve_label_overlaps", lambda ax, **kw: calls.append(ax))

    info = {"home_id": 1, "away_id": 2, "home_name": "Home FC", "away_name": "Away FC"}
    charts = insight_visuals.Charts(tmp_path, info)
    rng = np.random.default_rng(0)
    n = 12
    frame = pd.DataFrame(
        {
            "player": [f"Player Surname{i}" for i in range(n)],
            "team_id": [1, 2] * (n // 2),
            "minutes": [90] * n,
            "role": ["DC", "FW"] * (n // 2),
            "progression": rng.uniform(0, 10, n),
            "creation": rng.uniform(0, 1, n),
        }
    )
    path = charts.scatter(
        frame,
        "progression",
        "creation",
        "progression_creation.png",
        "Progression and creation",
        "Progression",
        "Creation",
        player=True,
    )
    assert path is not None and path.exists()
    assert calls == [], "resolve_label_overlaps must not move labels placed by label_players"
