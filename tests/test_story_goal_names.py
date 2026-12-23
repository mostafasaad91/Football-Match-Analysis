"""Scorers on the story cover: no name over another goal's dot or another name.

Arsenal 3-2 Man Utd had goals at 48', 48' and 52' within half an xG of each
other, and the names were printed across the neighbouring dots.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def test_goals_minutes_apart_keep_their_names_clear():
    from football_analysis.visuals.poster_story import DPI, H, W, Story

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0.08, 0.27, 0.84, 0.30])
    ax.set(xlim=(0, 94), ylim=(-0.1, 2.7))
    goals = [
        (6.0, 0.06, "Tzolis 6'"),
        (30.0, 0.50, "Hincapié 30'"),
        (36.0, 0.58, "Martinez 36'"),
        (48.0, 1.20, "Fernandes 48'"),
        (48.0, 1.41, "Havertz 48'"),
        (52.0, 1.61, "Fernandes 52'"),
    ]
    line = (np.array([g[0] for g in goals]), np.array([g[1] for g in goals]))
    Story._name_goals(None, fig, ax, goals, [line])
    fig.canvas.draw()

    layer = fig.axes[-1]
    boxes = [t.get_window_extent() for t in layer.texts]
    assert [t.get_text() for t in layer.texts] == [name for _, _, name in goals]
    radius = np.sqrt(260) / 2 * DPI / 72
    for box in boxes:
        for x, y, _ in goals:
            dot = ax.transData.transform((x, y))
            gap = np.hypot(*(np.clip(dot, box.min, box.max) - dot))
            assert gap > radius, (box, x, y)
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    plt.close(fig)
