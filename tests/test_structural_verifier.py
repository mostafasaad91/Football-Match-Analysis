"""The structural package check compares printed numbers with facts.json by metric id.

A small package is fabricated in a temp folder: an events.csv, the facts.json
that goes with it, the artefact files, and a printed_metrics.json written by the
real recorder (``printed.record`` / ``printed.flush``). Nothing is built, so the
tests are fast. Each mutation of a clean package must be caught under its own code.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from football_analysis.metrics import printed
from football_analysis.metrics.facts import events_sha1
from football_analysis.metrics.metric_registry import SIDE_SPECS, format_metric
from football_analysis.verify import structural

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_structural.py"

FACTS = {
    "home": {
        "xg": 1.8765432,
        "shots": 14,
        "box_entries": 31,
        "box_entries_to_shot": 9,
        "high_regains": 12,
        "high_regains_to_shot": 3,
        "ball_winning_actions": 61,
        "ball_winning_height_m": 43.1234,
        "ppda": 8.4567,
    },
    "away": {
        "xg": 0.9123456,
        "shots": 7,
        "box_entries": 18,
        "box_entries_to_shot": 4,
        "high_regains": 5,
        "high_regains_to_shot": 1,
        "ball_winning_actions": 52,
        "ball_winning_height_m": 38.5,
        "ppda": 11.25,
    },
}
# What each artefact printed: (artefact, side, [metric ids]).
BOARDS = (
    ("03_shot_map_home.png", "home", ("shots", "xg")),
    ("04_shot_map_away.png", "away", ("shots", "xg")),
    ("17_box_entries_home.png", "home", ("box_entries", "box_entries_to_shot")),
    ("18_box_entries_away.png", "away", ("box_entries", "box_entries_to_shot")),
    ("19_high_regains_home.png", "home", ("high_regains", "high_regains_to_shot")),
    ("20_high_regains_away.png", "away", ("high_regains", "high_regains_to_shot")),
    ("14_defensive_activity_home.png", "home", ("ball_winning_actions", "ball_winning_height_m")),
    ("15_defensive_activity_away.png", "away", ("ball_winning_actions", "ball_winning_height_m")),
)
BOTH_SIDES = (
    ("story_02_attack.png", ("box_entries", "shots")),
    ("story_03_press.png", ("high_regains", "ppda")),
    ("story_05_takeaways.png", ("xg", "ppda")),
    ("cover_art.png", ("xg", "shots")),
    ("match_summary_square.png", ("xg", "box_entries")),
    ("match_article.md", ("xg", "ppda", "box_entries")),
)
ARTICLE = "# A title\n\nThe hosts created 1.88 expected goals to 0.91 and pressed hard.\n"


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [1, 2, 3],
            "minute": [1, 2, 3],
            "second": [0, 5, 9],
            "team_id": [10, 20, 10],
            "type": ["Pass", "Pass", "Shot"],
            "outcome": ["Successful", "Successful", "Goal"],
            "x": [40.0, 50.0, 90.0],
            "y": [30.0, 40.0, 50.0],
        }
    )


def _write_package(folder: Path, *, with_facts: bool = True, with_printed: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    events = _events()
    events.to_csv(folder / "events.csv", index=False)
    (folder / "match_info.json").write_text("{}", encoding="utf-8")
    if with_facts:
        facts = {
            "schema": 1,
            "meta": {"events_sha1": events_sha1(events), "metric_version": "test"},
            "sides": FACTS,
            "players": {},
        }
        (folder / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
        # The builder writes both files; one without the other is an incomplete package.
        manifest = json.dumps({"outputs": [], "inputs": {}})
        (folder / "package_manifest.json").write_text(manifest, encoding="utf-8")
    artefacts = [b[0] for b in BOARDS] + [b[0] for b in BOTH_SIDES]
    for name in artefacts:
        if name.endswith(".png"):
            (folder / name).write_bytes(b"\x89PNG")
    (folder / "match_article.md").write_text(ARTICLE, encoding="utf-8")
    if with_printed:
        printed.begin(folder)
        try:
            for name, side, metrics in BOARDS:
                for metric in metrics:
                    printed.record(name, metric, side, FACTS[side][metric])
            for name, metrics in BOTH_SIDES:
                for side in ("home", "away"):
                    for metric in metrics:
                        printed.record(name, metric, side, FACTS[side][metric])
            printed.flush(folder)
        finally:
            printed.end()
    return folder


def _rows(folder: Path) -> list[dict]:
    return json.loads((folder / "printed_metrics.json").read_text(encoding="utf-8"))


def _save(folder: Path, rows: list[dict]) -> None:
    (folder / "printed_metrics.json").write_text(json.dumps(rows), encoding="utf-8")


def _codes(folder: Path) -> set[str]:
    return {p.code for p in structural.check_package(folder)}


@pytest.fixture
def package(tmp_path) -> Path:
    return _write_package(tmp_path / "pkg")


def test_a_clean_package_has_no_problems(package):
    assert structural.check_package(package) == []


def test_a_clean_package_with_the_shown_text_has_no_problems(package):
    rows = _rows(package)
    for row in rows:
        row["shown"] = format_metric(row["metric"], FACTS[row["side"]][row["metric"]])
    _save(package, rows)
    assert structural.check_package(package) == []


def test_a_printed_value_that_is_off_by_a_hundredth_is_caught(package):
    rows = _rows(package)
    row = next(r for r in rows if r["metric"] == "xg" and r["side"] == "home")
    row["value"] = round(row["value"] + 0.01, 7)
    _save(package, rows)
    found = structural.check_package(package)
    hit = [p for p in found if p.code == "printed_mismatch"]
    assert hit
    assert {(p.metric, p.side) for p in hit} == {("xg", "home")}
    assert "1.8765432" in hit[0].detail  # both numbers are in the message
    assert "1.8865432" in hit[0].detail


def test_an_integer_that_is_off_by_one_is_caught(package):
    rows = _rows(package)
    next(r for r in rows if r["metric"] == "shots" and r["side"] == "away")["value"] = 8
    _save(package, rows)
    assert "printed_mismatch" in _codes(package)


def test_a_float_within_rounding_noise_is_not_a_mismatch(package):
    rows = _rows(package)
    next(r for r in rows if r["metric"] == "ppda" and r["side"] == "home")["value"] += 1e-12
    _save(package, rows)
    assert structural.check_package(package) == []


def test_a_shown_text_that_the_registry_would_not_print_is_caught(package):
    rows = _rows(package)
    row = next(r for r in rows if r["metric"] == "xg" and r["side"] == "home")
    row["shown"] = "1.99"
    _save(package, rows)
    assert "shown_mismatch" in _codes(package)


def test_an_artefact_that_recorded_nothing_is_caught(package):
    rows = [r for r in _rows(package) if r["artefact"] != "story_03_press.png"]
    _save(package, rows)
    found = [p for p in structural.check_package(package) if p.code == "coverage_missing"]
    assert any(p.artefact == "story_03_press.png" for p in found)


def test_a_board_family_that_recorded_one_side_only_is_caught(package):
    rows = [r for r in _rows(package) if r["artefact"] != "20_high_regains_away.png"]
    _save(package, rows)
    found = [p for p in structural.check_package(package) if p.code == "coverage_missing"]
    assert any(p.artefact == "20_high_regains_away.png" for p in found)
    assert any(p.artefact == "high_regains" and p.side == "away" for p in found)


def test_an_article_that_recorded_one_side_only_is_caught(package):
    rows = [
        r
        for r in _rows(package)
        if not (r["artefact"] == "match_article.md" and r["side"] == "away")
    ]
    _save(package, rows)
    found = [p for p in structural.check_package(package) if p.code == "coverage_missing"]
    assert any(p.artefact == "match_article.md" and p.side == "away" for p in found)


def test_a_missing_printed_metrics_file_is_caught_when_artefacts_exist(tmp_path):
    folder = _write_package(tmp_path / "pkg", with_printed=False)
    assert "printed_file_missing" in _codes(folder)


def test_two_artefacts_printing_different_values_for_one_metric_are_caught(package):
    rows = _rows(package)
    # The cover and the square poster both print xG for home; make them disagree
    # with each other (and with facts.json).
    next(
        r
        for r in rows
        if r["artefact"] == "cover_art.png" and r["metric"] == "xg" and r["side"] == "home"
    )["value"] = 2.5
    _save(package, rows)
    found = structural.check_package(package)
    codes = {p.code for p in found}
    assert "cross_artefact_mismatch" in codes
    assert "printed_mismatch" in codes
    cross = next(p for p in found if p.code == "cross_artefact_mismatch")
    assert (cross.metric, cross.side) == ("xg", "home")
    assert "cover_art.png" in cross.detail


def test_stale_facts_are_caught_by_the_events_fingerprint(package):
    facts = json.loads((package / "facts.json").read_text(encoding="utf-8"))
    facts["meta"]["events_sha1"] = "0" * 40
    (package / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    assert "facts_stale" in _codes(package)


def test_facts_changed_after_the_events_are_caught(package):
    events = _events()
    events.loc[0, "minute"] = 99
    events.to_csv(package / "events.csv", index=False)
    assert "facts_stale" in _codes(package)


def test_a_wrong_schema_is_caught(package):
    facts = json.loads((package / "facts.json").read_text(encoding="utf-8"))
    facts["schema"] = 2
    (package / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    assert "facts_schema" in _codes(package)


def test_an_unregistered_metric_is_caught(package):
    rows = _rows(package)
    rows.append({"artefact": "cover_art.png", "metric": "vibes", "side": "home", "value": 3})
    _save(package, rows)
    assert "printed_unregistered" in _codes(package)
    facts = json.loads((package / "facts.json").read_text(encoding="utf-8"))
    facts["sides"]["home"]["vibes2"] = 1
    (package / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    assert "facts_unregistered" in _codes(package)


def test_a_bad_side_and_a_metric_facts_does_not_have_are_caught(package):
    rows = _rows(package)
    rows.append({"artefact": "cover_art.png", "metric": "xg", "side": "left", "value": 1})
    rows.append({"artefact": "cover_art.png", "metric": "funnel_box", "side": "home", "value": 1})
    _save(package, rows)
    codes = _codes(package)
    assert "printed_bad_side" in codes
    assert "printed_no_fact" in codes


def test_two_ids_sharing_one_label_are_caught(package, monkeypatch):
    from dataclasses import replace

    twin = replace(SIDE_SPECS[1], key="shots_twin", alias_of="")
    # check_package scans the whole registry, so the twin goes in there.
    monkeypatch.setattr(structural, "SPECS", [*structural.SPECS, twin])
    found = [p for p in structural.check_package(package) if p.code == "label_duplicate"]
    assert found
    assert "shots_twin" in found[0].detail


def test_the_real_registry_has_no_duplicate_label_among_the_ids_facts_carries():
    assert structural.label_problems(SIDE_SPECS) == []
    # Across the whole registry too: the older per-player keys that restate a
    # facts id are declared aliases, so they may share its label; nothing else.
    from football_analysis.metrics.metric_registry import SPECS

    assert structural.label_problems(SPECS) == []


def test_an_undeclared_second_measure_with_the_same_label_is_caught():
    from dataclasses import replace

    from football_analysis.metrics.metric_registry import SPECS

    clash = replace(SPECS[0], key="not_xg_but_named_like_it", label="Expected goals", alias_of="")
    found = structural.label_problems([*SPECS, clash])
    assert any("Expected goals" in p.detail for p in found)


@pytest.mark.parametrize(
    "text, label",
    [
        ("It took 12 shots and nan of them went in.\n", "nan"),
        ("The keeper made None saves.\n", "None"),
        ("They had 1 shots on target.\n", "plural after 1"),
        ("They won the the ball back.\n", "repeated word"),
    ],
)
def test_the_writing_hygiene_scan_finds_these(package, text, label):
    (package / "match_article.md").write_text("# T\n\n" + text, encoding="utf-8")
    found = [p for p in structural.check_package(package) if p.code == "hygiene"]
    assert any(label in p.detail for p in found), found


def test_hygiene_leaves_a_decimal_one_alone_and_ignores_the_guide(package):
    text = "# T\n\nA ppda of 11.1 shots a game is fine.\n\n## Complete visual guide\n\nnan nan\n"
    (package / "match_article.md").write_text(text, encoding="utf-8")
    assert structural.check_package(package) == []


def test_a_package_without_facts_is_legacy_not_failed(tmp_path):
    folder = _write_package(tmp_path / "old", with_facts=False, with_printed=False)
    assert structural.is_legacy(folder)
    assert structural.check_package(folder) == []

    run = subprocess.run(
        [sys.executable, str(SCRIPT), str(folder)], capture_output=True, text=True, cwd=ROOT
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "LEGACY (no facts.json)" in run.stdout

    strict = subprocess.run(
        [sys.executable, str(SCRIPT), "--strict", str(folder)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert strict.returncode == 1
    assert "LEGACY (no facts.json)" in strict.stdout


def test_the_command_line_prints_ok_and_fails_with_the_problem(tmp_path):
    good = _write_package(tmp_path / "good")
    bad = _write_package(tmp_path / "bad")
    rows = _rows(bad)
    rows[0]["value"] = rows[0]["value"] + 0.01
    _save(bad, rows)

    ok = subprocess.run(
        [sys.executable, str(SCRIPT), str(good)], capture_output=True, text=True, cwd=ROOT
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert ok.stdout.startswith("OK") or "\nOK" in ok.stdout

    both = subprocess.run(
        [sys.executable, str(SCRIPT), str(good), str(bad)], capture_output=True, text=True, cwd=ROOT
    )
    assert both.returncode == 1
    assert "FAIL" in both.stdout
    assert "printed_mismatch" in both.stdout


def test_all_walks_an_output_root(tmp_path):
    _write_package(tmp_path / "a" / "one")
    _write_package(tmp_path / "a" / "two", with_facts=False, with_printed=False)
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--all", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("OK") >= 1
    assert "LEGACY (no facts.json)" in run.stdout
