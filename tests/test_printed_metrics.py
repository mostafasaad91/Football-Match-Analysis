"""Every artefact records which facts.json numbers it printed.

A board title, a story slide, the cover, the square poster and the article each
print numbers that have an id in facts.json. They now also say so in
``printed_metrics.json`` beside it: which artefact printed which metric id for
which side, with the value it read. A verifier can then compare the record with
facts.json by id instead of regex-matching English. These tests build the
committed sample match and check the file is there, agrees with facts.json, and
follows facts.json when that is changed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from conftest import _SAMPLE_INFO, _SAMPLE_SRC  # noqa: E402
from football_analysis.metrics.expected_threat import load_grid  # noqa: E402
from football_analysis.metrics.metric_registry import METRICS  # noqa: E402
from football_analysis.metrics.vaep import load_model  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (_SAMPLE_SRC / "events.csv").exists() or load_grid() is None or load_model() is None,
    reason="sample match, learned xT grid or VAEP model not available",
)

PRINTED = "printed_metrics.json"
# One value in each family a consumer prints, changed after the build.
SENTINELS = {
    ("home", "box_entries"): 777,
    ("away", "high_regains"): 55,
    ("home", "xg"): 9.99,
    ("away", "shots"): 88,
    ("home", "ppda"): 1.23,
}


def _read(name):
    return pd.read_csv(_SAMPLE_SRC / name, encoding="utf-8-sig", low_memory=False)


def _load(folder: Path) -> list[dict]:
    return json.loads((folder / PRINTED).read_text(encoding="utf-8"))


def _facts(folder: Path) -> dict:
    return json.loads((folder / "facts.json").read_text(encoding="utf-8"))


def _by(rows, fragment):
    return [r for r in rows if fragment in r["artefact"]]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The sample match through generate_match_package (the pitch-free pages stubbed)."""
    from football_analysis.visuals import visual_redesign_full as full

    root = tmp_path_factory.mktemp("printed_metrics")
    target = root / "pkg"
    patch = pytest.MonkeyPatch()

    def non_pitch_pages(*args, **kwargs):
        fig = plt.figure(figsize=(2, 1))
        path = full.OUT / "01_xg_flow.png"
        fig.savefig(path)
        plt.close(fig)
        return {"01_xg_flow.png": path}

    patch.setattr(full, "non_pitch_pages", non_pitch_pages)
    # The player profile cards are the slow part of a build and print no side-keyed number.
    patch.setattr(
        "football_analysis.visuals.insight_visuals.build_insight_visuals", lambda *a, **k: ([], [])
    )
    patch.setenv("MATCH_ANALYSIS_LIGHT_COPY", "0")
    try:
        full.generate_match_package(
            _read("events.csv"),
            _read("players.csv"),
            _read("xg.csv"),
            pd.DataFrame(),
            pd.DataFrame(),
            dict(_SAMPLE_INFO),
            target,
        )
    finally:
        patch.undo()
    return target


@pytest.mark.slow
def test_a_package_leaves_printed_metrics_beside_facts_json(built):
    assert (built / "facts.json").exists()
    rows = _load(built)
    assert rows, "printed_metrics.json is empty"
    for row in rows:
        assert {"artefact", "metric", "side", "value"} <= set(row), row

    artefacts = {r["artefact"] for r in rows}
    for family in ("shot_map", "box_entries", "high_regains", "defensive_activity"):
        boards = _by(rows, family)
        assert boards, f"no {family} board recorded what it printed"
        # Both sides' boards, each its own artefact (a numbered PNG that exists).
        assert len({r["artefact"] for r in boards}) == 2, family
        for name in {r["artefact"] for r in boards}:
            assert name.endswith(".png") and (built / name).exists(), name
    # Slide 4 is the players' slide: per-player VAEP has no side-keyed id, so it
    # records nothing; the other three print team figures from the record.
    for slide in ("story_02", "story_03", "story_05"):
        assert _by(rows, slide), f"{slide} recorded nothing"
    assert not _by(rows, "story_04")
    assert "cover_art.png" in artefacts
    assert "match_summary_square.png" in artefacts
    assert "match_article.md" in artefacts


@pytest.mark.slow
def test_every_recorded_value_is_the_facts_json_value(built):
    facts = _facts(built)
    rows = _load(built)
    assert rows
    for row in rows:
        assert row["side"] in ("home", "away"), row
        assert row["metric"] in METRICS, f"{row['metric']} is not a registered id"
        recorded = facts["sides"][row["side"]][row["metric"]]
        assert row["value"] == recorded, row
    # The boards state specific figures, not just something.
    assert {"shots", "xg"} <= {r["metric"] for r in _by(rows, "shot_map")}
    assert {"box_entries", "box_entries_to_shot"} <= {r["metric"] for r in _by(rows, "box_entries")}
    assert {"high_regains", "high_regains_to_shot"} <= {
        r["metric"] for r in _by(rows, "high_regains")
    }
    assert {"ball_winning_actions", "ball_winning_height_m"} <= {
        r["metric"] for r in _by(rows, "defensive_activity")
    }
    article = {(r["metric"], r["side"]) for r in _by(rows, "match_article.md")}
    assert {("xg", "home"), ("xg", "away"), ("ppda", "home"), ("box_entries", "away")} <= article


@pytest.mark.slow
def test_the_record_follows_a_changed_facts_json(built, tmp_path):
    """Tamper facts.json, draw everything again: the record carries the new numbers."""
    from football_analysis.metrics.match_facts import load_match
    from football_analysis.metrics.prepare import prepare_match_frames
    from football_analysis.metrics import printed
    from football_analysis.visuals import visual_redesign_full as full
    from football_analysis.visuals.cover_art import build_cover_art
    from football_analysis.visuals.poster_square import build_square_poster
    from football_analysis.visuals.poster_story import build_story_posters

    folder = tmp_path / built.name
    shutil.copytree(built, folder)
    (folder / PRINTED).unlink()
    record = _facts(folder)
    honest = {key: record["sides"][key[0]][key[1]] for key in SENTINELS}
    for (side, metric), value in SENTINELS.items():
        assert honest[(side, metric)] != value
        record["sides"][side][metric] = value
    (folder / "facts.json").write_text(json.dumps(record), encoding="utf-8")

    read = lambda n: pd.read_csv(folder / n, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    info = json.loads((folder / "match_info.json").read_text(encoding="utf-8"))
    frames = prepare_match_frames(
        read("events.csv"),
        read("players.csv"),
        read("xg.csv"),
        pd.DataFrame(),
        pd.DataFrame(),
        info,
    )
    events, xg, players = frames.events, frames.xg, frames.players
    full.configure_match(info, folder)
    full.use_package_facts()
    full.base.theme()
    try:
        for team_id in (full.HOME_ID, full.AWAY_ID):
            full.shot_map(events, xg, team_id, 2)
            full.box_entries(events, team_id, 6)
            full.high_regains(events, team_id, 8)
            full.defensive_activity(events, team_id, 9)
        build_story_posters(
            events,
            xg,
            players,
            info,
            folder,
            home_color="#1f77b4",
            away_color="#d62728",
            score="4 — 6",
            competition="Test",
            date="2026-01-01",
            headline="A headline",
        )
        build_cover_art(
            events,
            xg,
            info,
            folder,
            home_color="#1f77b4",
            away_color="#d62728",
            headline="A headline",
        )
        build_square_poster(events, xg, frames.team_metrics, info, folder)
        load_match(folder)
        printed.flush(folder)
    finally:
        printed.end()

    rows = _load(folder)
    tampered = _facts(folder)
    for row in rows:
        assert row["value"] == tampered["sides"][row["side"]][row["metric"]], row

    def value(fragment, metric, side):
        found = [
            r["value"] for r in _by(rows, fragment) if (r["metric"], r["side"]) == (metric, side)
        ]
        assert found, f"{fragment} recorded no {metric} for {side}"
        return found

    # Each artefact carries the number it was given, not the one the events give.
    assert 777 in value("box_entries", "box_entries", "home")
    assert 55 in value("high_regains", "high_regains", "away")
    assert 88 in value("shot_map", "shots", "away")
    assert 9.99 in value("shot_map", "xg", "home")
    assert 9.99 in value("cover_art.png", "xg", "home")
    assert 9.99 in value("match_summary_square.png", "xg", "home")
    assert 88 in value("cover_art.png", "shots", "away")
    assert 88 in value("match_summary_square.png", "shots", "away")
    assert 777 in value("match_summary_square.png", "box_entries", "home")
    assert 777 in value("story_02", "box_entries", "home")
    assert 55 in value("story_03", "high_regains", "away")
    assert 1.23 in value("match_article.md", "ppda", "home")
    assert 777 in value("match_article.md", "box_entries", "home")


def test_nothing_is_recorded_when_no_build_is_active(tmp_path):
    from football_analysis.metrics import printed

    printed.end()
    printed.record("a.png", "xg", "home", 1.5)
    printed.pend("xg", "home", 1.5)
    printed.attach("a.png")
    assert printed.flush(tmp_path) is None
    assert not (tmp_path / PRINTED).exists()


def test_the_recorder_never_raises_and_merges_by_artefact(tmp_path):
    from football_analysis.metrics import printed

    printed.begin(tmp_path)
    try:
        printed.record("a.png", "xg", "home", object())  # not a number: dropped, no error
        printed.record("a.png", "xg", "home", None)
        printed.record("a.png", "xg", "home", 1.5, shown="1.50")
        printed.pend("shots", "away", 7)
        printed.attach("b.png")
        assert printed.flush(tmp_path / "elsewhere") is None  # not the active folder
        printed.flush(tmp_path)
        first = _load(tmp_path)
        assert {(r["artefact"], r["metric"], r["side"], r["value"]) for r in first} == {
            ("a.png", "xg", "home", 1.5),
            ("b.png", "shots", "away", 7),
        }
        assert next(r for r in first if r["artefact"] == "a.png")["shown"] == "1.50"
        # A later build records one artefact again: only that one is replaced.
        printed.begin(tmp_path)
        printed.record("a.png", "xg", "home", 2.5)
        printed.flush(tmp_path)
        second = _load(tmp_path)
        assert {(r["artefact"], r["value"]) for r in second} == {("a.png", 2.5), ("b.png", 7)}
    finally:
        printed.end()
