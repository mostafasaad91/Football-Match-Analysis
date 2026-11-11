"""One prepared set of frames: the events a package ships carry the xT its boards use.

The scrape stamps every event with a hand-grid xT (team sums of 15-26); the
published boards and xg.csv use the learned surface (0.4-1.5). The package used
to write events.csv *before* rescoring, so the file sitting next to the boards
disagreed with them, and so did the history database. ``prepare_match_frames``
is the single step that turns raw frames into the ones every artefact reads.
"""

from __future__ import annotations

import pandas as pd
import pytest

from football_analysis.metrics.expected_threat import load_grid
from conftest import _SAMPLE_INFO, _SAMPLE_SRC

pytestmark = pytest.mark.skipif(
    not (_SAMPLE_SRC / "events.csv").exists() or load_grid() is None,
    reason="sample match or learned xT grid not available",
)


def _raw():
    read = lambda n: pd.read_csv(_SAMPLE_SRC / n, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    events, players, xg = read("events.csv"), read("players.csv"), read("xg.csv")
    return events, players, xg, pd.DataFrame(), pd.DataFrame()


def _team_sums(events: pd.DataFrame) -> dict[str, float]:
    by_id = events.groupby("team_id")["xT"].sum()
    return {
        "France": float(by_id[_SAMPLE_INFO["home_id"]]),
        "England": float(by_id[_SAMPLE_INFO["away_id"]]),
    }


def test_prepared_events_xt_matches_xg_xt():
    from football_analysis.metrics.prepare import prepare_match_frames

    events, players, xg, team, player = _raw()
    frames = prepare_match_frames(events, players, xg, team, player, dict(_SAMPLE_INFO))
    prepared = _team_sums(frames.events)
    for name, total in prepared.items():
        assert round(total, 3) == pytest.approx(
            float(frames.xg.loc[frames.xg.team.eq(name), "xT"].iloc[0]), abs=1e-3
        )
    assert not frames.team_metrics.empty and not frames.player_metrics.empty
    # The learned surface is far below the hand grid the scrape stamped.
    assert max(prepared.values()) < 5


def test_package_writes_rescored_events_csv(tmp_path, monkeypatch):
    """What generate_match_package persists as events.csv is the prepared frame."""
    from football_analysis.visuals import visual_redesign_full as full

    captured: dict = {}

    class _Stop(Exception):
        pass

    def _stop(*args, **kwargs):
        # Called after every frame is persisted, before any board is drawn.
        captured["events"] = pd.read_csv(full.OUT / "events.csv", low_memory=False)
        captured["xg"] = pd.read_csv(full.OUT / "xg.csv")
        raise _Stop

    monkeypatch.setattr(full, "non_pitch_pages", _stop)
    events, players, xg, team, player = _raw()
    with pytest.raises(_Stop):
        full.generate_match_package(
            events, players, xg, team, player, dict(_SAMPLE_INFO), tmp_path / "pkg"
        )
    written, published = captured["events"], captured["xg"]
    for name, total in _team_sums(written).items():
        assert round(total, 3) == pytest.approx(
            float(published.loc[published.team.eq(name), "xT"].iloc[0]), abs=1e-3
        )
