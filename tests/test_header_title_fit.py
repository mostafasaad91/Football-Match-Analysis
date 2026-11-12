"""A long board title stops short of the header's context label.

amoled_header drew the title at a fixed size with no width limit; sentence
titles ("Nottingham Forest made 66 ball-winning actions, on average 43 m from their
goal") ran through "TEAM VIEW · NOTTINGHAM FOREST".
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def test_long_title_does_not_run_into_the_context_label(tmp_path):
    from football_analysis.visuals import visual_redesign_full as full
    from football_analysis.visuals.visualization_components import text_overlaps

    info = {
        "home_id": 174,
        "away_id": 167,
        "home_name": "Nottingham Forest",
        "away_name": "Man City",
        "score": "3 : 1",
        "competition": "Sample",
        "date": "2026-01-01",
    }
    full.configure_match(info, tmp_path)
    full.base.theme()
    fig = plt.figure(figsize=(14, 11))
    title = "Nottingham Forest made 66 ball-winning actions, on average 43 m from their goal"
    full.base.amoled_header(fig, title, "Defensive activity", active_team="Nottingham Forest")
    fig.canvas.draw()
    clashes = [
        p for p in text_overlaps(fig, min_share=0.05) if any(s.startswith(title[:20]) for s in p)
    ]
    plt.close(fig)
    assert not clashes, clashes
