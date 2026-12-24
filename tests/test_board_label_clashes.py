"""Fixed board chrome must not collide with itself.

The momentum board put the away team's name and the substitutions key at the
same anchor, so they overprinted on every match.
The pressing timeline put home values above their markers and away values
below, whatever the lines did, so a value landed on the other side's marker.
Both are drawn here from the committed sample match and checked for
overlapping text.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from football_analysis.visuals.visualization_components import text_overlaps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data" / "France_vs_England_4-6"
INFO = {
    "home_id": 341,
    "away_id": 345,
    "home_name": "France",
    "away_name": "England",
    "score": "4 : 6",
    "competition": "Sample",
    "date": "2026-01-01",
}


def _ink(fig, text):
    """The box of the pixels ``text`` itself puts on the page; None unless all of it shows."""
    whole = text.get_window_extent(fig.canvas.get_renderer())
    if whole.x0 < 0 or whole.y0 < 0 or whole.x1 > fig.bbox.width or whole.y1 > fig.bbox.height:
        return None
    alone = RendererAgg(int(fig.bbox.width), int(fig.bbox.height), fig.dpi)
    text.draw(alone)
    rows, columns = np.nonzero(np.asarray(alone.buffer_rgba())[..., 3])
    return (columns.min(), columns.max(), rows.min(), rows.max()) if rows.size else None


def _overprints(fig):
    """Pairs of texts whose letters meet, not only the boxes around them.

    How much empty room a text's box holds above and below the letters depends on
    the matplotlib version, so two lines of one title can have boxes that meet
    while the letters stay well apart. Where the letters cannot be measured, the
    boxes decide.
    """
    found = []
    for pair in text_overlaps(fig, min_share=0.05):
        first, second = (
            [
                _ink(fig, t)
                for t in fig.findobj(Text)
                if t.get_visible() and t.get_text().strip().replace("\n", " ")[:40] == label
            ]
            for label in pair
        )
        if any(
            not (a and b) or (a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3])
            for a in first
            for b in second
        ):
            found.append(pair)
    return found


@pytest.fixture
def boards(tmp_path, monkeypatch):
    from football_analysis.metrics.expected_threat import rescore
    from football_analysis.visuals import visual_redesign_full as full

    events = rescore(pd.read_csv(SAMPLE / "events.csv", low_memory=False))
    full.configure_match(INFO, tmp_path)
    full.base.theme()
    captured = []

    def keep(fig, name):
        fig.canvas.draw()
        captured.append((name, _overprints(fig)))
        plt.close(fig)
        return Path(name)

    monkeypatch.setattr(full, "save", keep)
    return full, events, captured


def test_momentum_names_and_figures_do_not_overprint(boards):
    """Ten goals in one match: every scorer named, and no name over another."""
    full, events, captured = boards
    full.momentum(events)
    _name, pairs = captured[-1]
    assert not pairs, pairs


def test_pressing_timeline_values_do_not_overprint(boards):
    full, events, captured = boards
    full.pressing_timeline(events)
    _name, pairs = captured[-1]
    numeric = [p for p in pairs if all(s.replace(".", "", 1).isdigit() for s in p)]
    assert not numeric, numeric


def test_the_spell_figures_sit_under_their_blocks(boards, monkeypatch):
    """Figures printed on the blocks took an ink chosen for the kit, not for the block drawn."""
    from matplotlib.patches import Rectangle

    full, events, _captured = boards
    found = []

    def measure(fig, name):
        fig.canvas.draw()
        for ax in fig.axes:
            blocks = [p.get_window_extent() for p in ax.patches if isinstance(p, Rectangle)]
            for label in ax.texts:
                if "\N{EN DASH}" in label.get_text():
                    box = label.get_window_extent()
                    found.append(any(box.overlaps(block) for block in blocks))
        plt.close(fig)
        return Path(name)

    monkeypatch.setattr(full, "save", measure)
    full.momentum(events)
    assert found and not any(found)
