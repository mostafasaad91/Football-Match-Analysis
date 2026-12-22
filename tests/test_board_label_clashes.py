"""Fixed board chrome must not collide with itself.

The momentum board put the away team's name and the substitutions key at the
same anchor (0.996, 0.03, right/bottom), so they overprinted on every match.
The pressing timeline put home values above their markers and away values
below, whatever the lines did, so a value landed on the other side's marker.
Both are drawn here from the committed sample match and checked for
overlapping text.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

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


@pytest.fixture
def boards(tmp_path, monkeypatch):
    from football_analysis.metrics.expected_threat import rescore
    from football_analysis.visuals import visual_redesign_full as full
    from football_analysis.visuals.visualization_components import text_overlaps

    events = rescore(pd.read_csv(SAMPLE / "events.csv", low_memory=False))
    full.configure_match(INFO, tmp_path)
    full.base.theme()
    captured = []

    def keep(fig, name):
        fig.canvas.draw()
        captured.append((name, text_overlaps(fig, min_share=0.05)))
        plt.close(fig)
        return Path(name)

    monkeypatch.setattr(full, "save", keep)
    return full, events, captured


def test_momentum_team_name_and_key_do_not_overprint(boards):
    full, events, captured = boards
    full.momentum(events)
    _name, pairs = captured[-1]
    clashes = [p for p in pairs if any("substitutions" in s for s in p)]
    assert not clashes, clashes


def test_pressing_timeline_values_do_not_overprint(boards):
    full, events, captured = boards
    full.pressing_timeline(events)
    _name, pairs = captured[-1]
    numeric = [p for p in pairs if all(s.replace(".", "", 1).isdigit() for s in p)]
    assert not numeric, numeric


def test_spell_figures_read_on_the_block_they_sit_on(boards, monkeypatch):
    """Arsenal's red took black figures: chosen for the kit, drawn on a darker block."""
    from matplotlib.colors import to_hex
    from matplotlib.patches import Rectangle

    from football_analysis.visuals.visualization_components import contrast_ratio

    full, events, _captured = boards
    kits = {full.HOME_ID: "#95BFE5", full.AWAY_ID: "#F10107"}
    monkeypatch.setattr(full, "TEAM_COLOR", kits)
    found = []

    def measure(fig, name):
        fig.canvas.draw()
        for ax in fig.axes:
            blocks = [p for p in ax.patches if isinstance(p, Rectangle)]
            for label in ax.texts:
                x, y = label.get_position()
                if not label.get_text().endswith("xG") or not 0 < y < 1:
                    continue
                under = [b for b in blocks if b.get_x() <= x <= b.get_x() + b.get_width()]
                top = max(under, key=lambda b: b.get_zorder())
                assert top.get_facecolor()[3] == 1.0
                found.append(contrast_ratio(label.get_color(), to_hex(top.get_facecolor())))
        plt.close(fig)
        return Path(name)

    monkeypatch.setattr(full, "save", measure)
    full.momentum(events)
    # The red block, not only some block: white on it is 5.5:1.
    assert found and min(found) >= 4.5, found
    assert any(ratio == pytest.approx(5.5, abs=0.1) for ratio in found), found
