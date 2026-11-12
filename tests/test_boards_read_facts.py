"""Board titles, the cover and the square poster read their numbers from facts.json.

The shot map, box-entry, high-regain and defensive-activity boards, the cover
and the square poster each print numbers that have an id in the facts record
(shots, xG, goals, on target, box entries, high regains, ball-winning actions,
big chances, line-breaking passes, field tilt). They used to recompute them from
the events. With facts.json beside the package they read it; the pitch geometry
(arrows, dots, shading) still comes from the events. Without facts.json (an older
package) the old computation stands.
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
from matplotlib.text import Text  # noqa: E402

from conftest import _SAMPLE_SRC, sample_package  # noqa: E402
from football_analysis.metrics.expected_threat import load_grid  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (_SAMPLE_SRC / "events.csv").exists() or load_grid() is None,
    reason="sample match or learned xT grid not available",
)

SENTINELS = {
    ("home", "box_entries"): 777,
    ("away", "high_regains"): 55,
    ("home", "xg"): 9.99,
    ("away", "shots"): 88,
}


def _read(folder, name):
    return pd.read_csv(folder / name, encoding="utf-8-sig", low_memory=False)


def _prepared(folder):
    from football_analysis.metrics.prepare import prepare_match_frames

    return prepare_match_frames(
        _read(folder, "events.csv"),
        _read(folder, "players.csv"),
        _read(folder, "xg.csv"),
        pd.DataFrame(),
        pd.DataFrame(),
        json.loads((folder / "match_info.json").read_text(encoding="utf-8")),
    )


def _flat(texts) -> str:
    return " ".join(" ".join(texts).split())


def _render(folder: Path) -> dict[str, str]:
    """Draw the four boards for both sides, the cover and the square poster."""
    from football_analysis.visuals import visual_redesign_full as full
    from football_analysis.visuals.cover_art import COVER_NAME, build_cover_art
    from football_analysis.visuals.poster_square import FILENAME, build_square_poster

    frames = _prepared(folder)
    info = json.loads((folder / "match_info.json").read_text(encoding="utf-8"))
    events, xg, team_metrics = frames.events, frames.xg, frames.team_metrics
    full.configure_match(info, folder)
    full.use_package_facts()
    full.base.theme()
    out: dict[str, str] = {}
    last: list[str] = []

    def keep(fig, name):
        last[:] = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
        plt.close(fig)
        return Path(name)

    patch = pytest.MonkeyPatch()
    patch.setattr(full, "save", keep)
    try:
        for side, team_id in (("home", full.HOME_ID), ("away", full.AWAY_ID)):
            for label, draw in (
                ("shot_map", lambda t: full.shot_map(events, xg, t, 2)),
                ("box_entries", lambda t: full.box_entries(events, t, 6)),
                ("high_regains", lambda t: full.high_regains(events, t, 8)),
                ("defensive_activity", lambda t: full.defensive_activity(events, t, 9)),
            ):
                draw(team_id)
                out[f"{label}_{side}"] = _flat(last)
    finally:
        patch.undo()

    record = folder / "board_text.json"
    record.unlink(missing_ok=True)
    cover = build_cover_art(
        events,
        xg,
        info,
        folder,
        home_color="#1f77b4",
        away_color="#d62728",
        headline="A headline",
    )
    assert cover is not None, "the cover was not drawn"
    build_square_poster(events, xg, team_metrics, info, folder)
    texts = json.loads(record.read_text(encoding="utf-8"))
    out["cover"] = _flat(texts[COVER_NAME])
    out["square"] = _flat(texts[FILENAME])
    return out


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    from football_analysis.metrics.facts import write_facts

    source = sample_package()
    if source is None:
        pytest.skip("the committed sample match is missing")
    root = tmp_path_factory.mktemp("boards_facts")
    without = root / "without" / source.name
    shutil.copytree(source, without)
    for name in ("facts.json", "board_text.json"):
        (without / name).unlink(missing_ok=True)
    honest = root / "honest" / source.name
    shutil.copytree(without, honest)
    write_facts(_prepared(honest), honest)
    tampered = root / "tampered" / source.name
    shutil.copytree(honest, tampered)
    record = json.loads((tampered / "facts.json").read_text(encoding="utf-8"))
    for (side, metric), value in SENTINELS.items():
        record["sides"][side][metric] = value
    (tampered / "facts.json").write_text(json.dumps(record), encoding="utf-8")
    return without, honest, tampered


@pytest.fixture(scope="module")
def rendered(packages):
    without, honest, tampered = packages
    return {
        "without": _render(without),
        "honest": _render(honest),
        "tampered": _render(tampered),
    }


def _sides(folder):
    return json.loads((folder / "facts.json").read_text(encoding="utf-8"))["sides"]


def _plural(n, one, many):
    return one if n == 1 else many


def _expected(sides, team, side):
    """Each converted board's title/KPI texts, as the facts record words them."""
    f = sides[side]
    shots, goals = f["shots"], f["goals"]
    entries, regains = f["box_entries"], f["high_regains"]
    return {
        "shot_map": [
            f"{team}: {shots} {_plural(shots, 'shot', 'shots')} worth {f['xg']:.2f} xG, "
            f"{goals} {_plural(goals, 'goal', 'goals')}",
        ],
        "box_entries": [
            f"{team} got into the box {entries} {_plural(entries, 'time', 'times')} "
            f"· {f['box_entries_to_shot']} led to a shot"
        ],
        "high_regains": [
            f"{team} won the ball back high {regains} {_plural(regains, 'time', 'times')} "
            f"· {f['high_regains_to_shot']} led to a shot",
            f"{f['high_regains_to_shot']} · {f['high_regain_xg']:.2f} xG",
        ],
        "defensive_activity": [
            f"{team} made {f['ball_winning_actions']} ",
            f"on average {f['ball_winning_height_m']:.0f} m from their goal",
        ],
    }


def test_titles_and_kpis_are_the_facts_values(packages, rendered):
    _without, honest, _tampered = packages
    sides = _sides(honest)
    info = json.loads((honest / "match_info.json").read_text(encoding="utf-8"))
    for side in ("home", "away"):
        team = info[f"{side}_name"]
        for board, wanted in _expected(sides, team, side).items():
            text = rendered["honest"][f"{board}_{side}"]
            for piece in wanted:
                assert piece in text, f"{board}/{side}: {piece!r} not in {text[:300]!r}"
        assert f"{sides[side]['xg']:.2f}" in rendered["honest"][f"shot_map_{side}"]


def test_the_shot_map_kpis_are_the_facts_values(packages, rendered):
    _without, honest, _tampered = packages
    sides = _sides(honest)
    for side in ("home", "away"):
        text = rendered["honest"][f"shot_map_{side}"]
        assert f"SHOTS {sides[side]['shots']}" in text.upper() or str(sides[side]["shots"]) in text
        assert str(sides[side]["on_target"]) in text


def test_cover_and_square_poster_figures_are_the_facts_values(packages, rendered):
    _without, honest, _tampered = packages
    sides = _sides(honest)
    cover, square = rendered["honest"]["cover"], rendered["honest"]["square"]
    for side in ("home", "away"):
        f = sides[side]
        for value in (f"{f['xg']:.2f}", str(f["shots"]), str(f["big_chances"])):
            assert value in cover
        for value in (
            f"{f['xg']:.2f}",
            f"{f['xgot']:.2f}",
            str(f["shots"]),
            str(f["big_chances"]),
            str(f["box_entries"]),
            str(f["line_breaking_completed"]),
            f"{f['field_tilt']:.0f}%",
        ):
            assert value in square, f"{side}: {value!r}"


def test_tampered_facts_show_on_every_board_cover_and_poster(packages, rendered):
    """Sentinel values only appear if the surface reads facts.json."""
    _without, _honest, tampered = packages
    sides = _sides(tampered)
    assert sides["home"]["box_entries"] == 777
    got = rendered["tampered"]
    assert "got into the box 777 times" in got["box_entries_home"]
    assert "won the ball back high 55 times" in got["high_regains_away"]
    assert "55" in got["high_regains_away"]
    assert "9.99 xG" in got["shot_map_home"]
    assert "88 shots worth" in got["shot_map_away"]
    assert "88" in got["shot_map_away"].split("SHOT OUTPUT")[-1]
    assert "9.99" in got["cover"] and "88" in got["cover"]
    assert "9.99" in got["square"] and "88" in got["square"] and "777" in got["square"]
    # the untouched side is still the honest value
    assert rendered["honest"]["box_entries_home"] != got["box_entries_home"]


def test_without_facts_the_boards_compute_as_before(packages, rendered):
    without, honest, _tampered = packages
    assert not (without / "facts.json").exists()
    # The computed numbers agree with the record built from the same frames, so
    # the fallback draws what the record draws: the old figures, not a gap.
    for key, text in rendered["without"].items():
        if key != "square":
            assert text == rendered["honest"][key], key
    sides = _sides(honest)
    assert f"{sides['home']['shots']}" in rendered["without"]["shot_map_home"]
    # The square poster's xGoT is the one number whose two sources differ:
    # team_advanced_metrics' (the old source) and xg.csv's (the record's). Without
    # facts.json it is still team_advanced_metrics'.
    metrics = _prepared(without).team_metrics
    info = json.loads((without / "match_info.json").read_text(encoding="utf-8"))
    square = rendered["without"]["square"]
    for side in ("home", "away"):
        row = metrics[metrics["team_id"].eq(info[f"{side}_id"])].iloc[0]
        assert f"{float(row['xGoT']):.2f}" in square
