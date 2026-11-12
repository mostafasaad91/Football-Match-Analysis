"""The story slides' numbers come from facts.json, the record the boards read.

Slides 2 to 5 used to recompute box entries, the funnel, high regains, PPDA, the
xG split and VAEP from the events. When the package carries facts.json, every
number on them that has an id in that record is read from it; geometry (arrow
endpoints, pitch dots) still comes from the events, and numbers without an id
(expected points, game control, counter-press, tactical fouls) still compute.
Without facts.json (an older package) the old computation stands.
"""

from __future__ import annotations

import json
import re
import shutil

import pandas as pd
import pytest

from conftest import _SAMPLE_SRC, sample_package
from football_analysis.metrics.expected_threat import load_grid
from football_analysis.metrics.vaep import load_model

pytestmark = pytest.mark.skipif(
    not (_SAMPLE_SRC / "events.csv").exists() or load_grid() is None or load_model() is None,
    reason="sample match, learned xT grid or VAEP model not available",
)


def _read(folder, name):
    return pd.read_csv(folder / name, encoding="utf-8-sig", low_memory=False)


def _write_facts_beside(folder):
    from football_analysis.metrics.facts import write_facts
    from football_analysis.metrics.prepare import prepare_match_frames

    frames = prepare_match_frames(
        _read(folder, "events.csv"),
        _read(folder, "players.csv"),
        _read(folder, "xg.csv"),
        pd.DataFrame(),
        pd.DataFrame(),
        json.loads((folder / "match_info.json").read_text(encoding="utf-8")),
    )
    write_facts(frames, folder)


def _render(folder) -> dict[str, list[str]]:
    """Build the five slides into ``folder``; return each slide's visible text."""
    from football_analysis.visuals.poster_story import build_story_posters

    info = json.loads((folder / "match_info.json").read_text(encoding="utf-8"))
    build_story_posters(
        _read(folder, "events.csv"),
        _read(folder, "xg.csv"),
        _read(folder, "players.csv"),
        info,
        folder,
        home_color="#1f77b4",
        away_color="#d62728",
        score="4 — 6",
        competition="Test",
        date="2026-01-01",
        headline="A headline",
    )
    return json.loads((folder / "board_text.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    source = sample_package()
    if source is None:
        pytest.skip("the committed sample match is missing")
    root = tmp_path_factory.mktemp("story_facts")
    without = root / "without" / source.name
    shutil.copytree(source, without)
    (without / "facts.json").unlink(missing_ok=True)
    (without / "board_text.json").unlink(missing_ok=True)
    with_facts = root / "with" / source.name
    shutil.copytree(without, with_facts)
    _write_facts_beside(with_facts)
    return without, with_facts


@pytest.fixture(scope="module")
def honest(packages):
    _without, folder = packages
    return _render(folder)


def _facts(folder):
    return json.loads((folder / "facts.json").read_text(encoding="utf-8"))


def _joined(texts) -> str:
    """The slide's text on one line (headlines are wrapped across lines)."""
    return " ".join(" ".join(texts).split())


def test_slide_two_entries_funnel_and_xg_are_the_facts_values(packages, honest):
    _without, folder = packages
    sides = _facts(folder)["sides"]
    text = honest["story_02_attack.png"]
    joined = _joined(text)
    for key in ("home", "away"):
        record = sides[key]
        pattern = rf"{record['box_entries']} ENTRIES\s+·\s+{record['box_entries_to_shot']} → SHOT"
        assert re.search(pattern, joined), f"{key}: {pattern}"
        assert f"{record['xg']:.2f}" in text
        assert str(record["progressive_passes"]) in text
    funnel = [
        (sides["home"][m], sides["away"][m])
        for m in ("funnel_possessions", "funnel_final_third", "funnel_box", "funnel_shot")
    ]
    for home, away in funnel:
        assert str(home) in text and str(away) in text


def test_slide_three_headline_and_regains_are_the_facts_values(packages, honest):
    _without, folder = packages
    sides = _facts(folder)["sides"]
    joined = _joined(honest["story_03_press.png"])
    for key in ("home", "away"):
        record = sides[key]
        pattern = (
            rf"{record['high_regains']} HIGH REGAINS\s+·\s+"
            rf"{record['high_regains_to_shot']} → SHOT"
        )
        assert re.search(pattern, joined), f"{key}: {pattern}"
    lo = min(sides["home"]["ppda"], sides["away"]["ppda"])
    hi = max(sides["home"]["ppda"], sides["away"]["ppda"])
    assert f"PPDA {lo:.1f} against {hi:.1f}" in joined


def test_player_and_takeaway_slides_carry_the_facts_vaep(packages, honest):
    _without, folder = packages
    record = _facts(folder)
    ranked = sorted(
        ((p["vaep"], n) for n, p in record["players"].items() if p["vaep"] is not None),
        reverse=True,
    )
    top = f"{ranked[0][0]:+.2f}"
    assert top in _joined(honest["story_04_players.png"])
    assert top in _joined(honest["story_05_takeaways.png"])


def _tampered(folder, tmp_path):
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy)
    (copy / "board_text.json").unlink(missing_ok=True)
    path = copy / "facts.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["sides"]["home"]["box_entries"] = 777
    record["sides"]["away"]["high_regains"] = 55
    record["sides"]["home"]["funnel_box"] = 888
    record["sides"]["away"]["xg"] = 8.88
    best = max(
        (n for n, p in record["players"].items() if p["vaep"] is not None),
        key=lambda n: record["players"][n]["vaep"],
    )
    record["players"][best]["vaep"] = 9.99
    path.write_text(json.dumps(record), encoding="utf-8")
    return copy


def test_the_slides_read_a_tampered_facts_json(packages, honest, tmp_path):
    _without, folder = packages
    sentinel = _render(_tampered(folder, tmp_path))

    attack = _joined(sentinel["story_02_attack.png"])
    assert "777 ENTRIES" in attack
    assert "888" in sentinel["story_02_attack.png"]
    assert "8.88" in sentinel["story_02_attack.png"]
    assert "777 ENTRIES" not in _joined(honest["story_02_attack.png"])

    press = _joined(sentinel["story_03_press.png"])
    assert "55 HIGH REGAINS" in press
    assert "55 HIGH REGAINS" not in _joined(honest["story_03_press.png"])

    assert "+9.99" in _joined(sentinel["story_04_players.png"])
    takeaways = _joined(sentinel["story_05_takeaways.png"])
    assert "+9.99" in takeaways
    assert "+9.99" not in _joined(honest["story_05_takeaways.png"])


def test_without_facts_json_the_old_computation_stands(packages, honest):
    without, folder = packages
    assert not (without / "facts.json").exists()
    old = _render(without)
    # The same package with and without the record prints the same slides: the
    # record holds the numbers the slides used to compute.
    for name in (
        "story_02_attack.png",
        "story_03_press.png",
        "story_04_players.png",
        "story_05_takeaways.png",
    ):
        assert old[name] == honest[name], name
