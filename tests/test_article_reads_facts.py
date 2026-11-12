"""The article's numbers come from facts.json, the record the boards read.

MatchFacts used to recompute the per-match figures from the CSVs and mix them
with team_advanced_metrics fields. When the package carries facts.json, the
Side attributes that have an id in that record are now read from it; without
one (an older package) the old computation stands.
"""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from conftest import _SAMPLE_INFO, _SAMPLE_SRC, sample_package
from football_analysis.metrics.expected_threat import load_grid

pytestmark = pytest.mark.skipif(
    not (_SAMPLE_SRC / "events.csv").exists() or load_grid() is None,
    reason="sample match or learned xT grid not available",
)

# Side attribute -> facts.json id. Ids with no attribute on Side (xgot is
# filled separately; line_breaking_*, penalty_xg, xt_* and ball_winning_actions
# are not carried by Side) are not listed.
MAPPED = {
    "xg": "xg",
    "shots": "shots",
    "on_target": "on_target",
    "goals": "goals",
    "big_chances": "big_chances",
    "box_entries": "box_entries",
    "box_entries_to_shot": "box_entries_to_shot",
    "high_regains": "high_regains",
    "high_regain_shots": "high_regains_to_shot",
    "high_regain_xg": "high_regain_xg",
    "ppda": "ppda",
    "possession_share": "possession_share",
    "field_tilt": "field_tilt",
    "final_third_entries": "final_third_entries",
    "regains": "possession_regains",
    "corners": "corners_taken",
    "set_piece_shots": "dead_ball_shots",
    "set_piece_xg": "dead_ball_xg",
    "ball_won_height_m": "ball_winning_height_m",
    "progressive_passes": "progressive_passes",
}
FUNNEL = (
    "funnel_possessions",
    "funnel_final_third",
    "funnel_box",
    "funnel_shot",
    "funnel_on_target",
)


def _write_facts_beside(folder):
    """Add facts.json to a package folder, as generate_match_package does."""
    from football_analysis.metrics.facts import write_facts
    from football_analysis.metrics.prepare import prepare_match_frames

    read = lambda n: pd.read_csv(folder / n, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    frames = prepare_match_frames(
        read("events.csv"),
        read("players.csv"),
        read("xg.csv"),
        pd.DataFrame(),
        pd.DataFrame(),
        json.loads((folder / "match_info.json").read_text(encoding="utf-8")),
    )
    write_facts(frames, folder)


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    source = sample_package()
    if source is None:
        pytest.skip("the committed sample match is missing")
    root = tmp_path_factory.mktemp("reads_facts")
    without = root / "without" / source.name
    shutil.copytree(source, without)
    (without / "facts.json").unlink(missing_ok=True)
    with_facts = root / "with" / source.name
    shutil.copytree(without, with_facts)
    _write_facts_beside(with_facts)
    return without, with_facts


def _article_text(folder) -> str:
    from football_analysis.prose.tactical_article import build_tactical_article

    info = json.loads((folder / "match_info.json").read_text(encoding="utf-8"))
    article = build_tactical_article(folder, info)
    assert article is not None
    parts = [article.title, article.standfirst]
    for section in article.sections:
        parts.append(section.heading)
        parts.extend(section.paragraphs)
        if section.pull_quote:
            parts.append(section.pull_quote)
    return "\n".join(parts)


def test_every_mapped_side_value_is_the_facts_json_value(packages):
    from football_analysis.metrics.match_facts import load_match

    _without, folder = packages
    recorded = json.loads((folder / "facts.json").read_text(encoding="utf-8"))
    match = load_match(folder)
    for key in ("home", "away"):
        side, record = getattr(match, key), recorded["sides"][key]
        for attribute, metric in MAPPED.items():
            if record.get(metric) is None:
                continue
            assert getattr(side, attribute) == pytest.approx(record[metric], abs=1e-12), (
                f"{key}.{attribute} is not facts.json {metric}"
            )
        assert side.funnel == tuple(int(record[m]) for m in FUNNEL), f"{key}.funnel"


def test_the_article_reads_a_tampered_facts_json(packages, tmp_path):
    from football_analysis.metrics.match_facts import load_match

    _without, folder = packages
    tampered = tmp_path / folder.name
    shutil.copytree(folder, tampered)
    path = tampered / "facts.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    honest_home_entries = record["sides"]["home"]["box_entries"]
    honest_away_ppda = record["sides"]["away"]["ppda"]
    assert honest_home_entries != 999
    record["sides"]["home"]["box_entries"] = 999
    record["sides"]["away"]["ppda"] = 1.23
    path.write_text(json.dumps(record), encoding="utf-8")

    match = load_match(tampered)
    assert match.home.box_entries == 999
    assert match.away.ppda == pytest.approx(1.23)
    assert match.home.box_entries != honest_home_entries
    assert match.away.ppda != honest_away_ppda

    honest, sentinel = _article_text(folder), _article_text(tampered)
    assert "999" in sentinel
    assert "999" not in honest
    assert sentinel != honest


def test_without_facts_json_the_old_computation_stands(packages):
    from football_analysis.metrics.match_facts import load_match

    without, with_facts = packages
    assert not (without / "facts.json").exists()
    old = load_match(without)
    team = pd.read_csv(without / "team_advanced_metrics.csv", encoding="utf-8-sig")
    for side in (old.home, old.away):
        row = team[team["team_id"].astype(int) == side.team_id].iloc[0]
        assert side.box_entries == int(row["box_entries"])
        assert side.high_regains == int(row["high_regains"])
        assert side.possession_share == pytest.approx(float(row["possession_share"]))
        assert side.ppda > 0
    assert _article_text(without)
