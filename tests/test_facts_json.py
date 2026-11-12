"""One facts record per match: facts.json carries every number a board or a sentence quotes.

This piece only produces and persists the file. Each value must be the
single-definition function's own answer at full precision, so a later consumer
that reads facts.json cannot disagree with the one that computes it.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from football_analysis.metrics.expected_threat import load_grid
from conftest import _SAMPLE_INFO, _SAMPLE_SRC

pytestmark = pytest.mark.skipif(
    not (_SAMPLE_SRC / "events.csv").exists() or load_grid() is None,
    reason="sample match or learned xT grid not available",
)

SIDE_IDS = (
    "xg",
    "xgot",
    "shots",
    "on_target",
    "goals",
    "big_chances",
    "box_entries",
    "box_entries_to_shot",
    "high_regains",
    "high_regains_to_shot",
    "high_regain_xg",
    "ppda",
    "possession_share",
    "field_tilt",
    "final_third_entries",
    "possession_regains",
    "ball_winning_actions",
    "ball_winning_height_m",
    "dead_ball_xg",
    "dead_ball_goals",
    "dead_ball_shots",
    "penalty_xg",
    "corners_taken",
    "xt_net_sequence",
    "xt_positive_pass_carry",
    "progressive_passes",
    "line_breaking_completed",
    "line_breaking_attempted",
    "funnel_possessions",
    "funnel_final_third",
    "funnel_box",
    "funnel_shot",
    "funnel_on_target",
)


def _frames():
    from football_analysis.metrics.prepare import prepare_match_frames

    read = lambda n: pd.read_csv(_SAMPLE_SRC / n, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    return prepare_match_frames(
        read("events.csv"),
        read("players.csv"),
        read("xg.csv"),
        pd.DataFrame(),
        pd.DataFrame(),
        dict(_SAMPLE_INFO),
    )


@pytest.fixture(scope="module")
def frames():
    return _frames()


@pytest.fixture(scope="module")
def facts(frames):
    from football_analysis.metrics.facts import build_facts

    return build_facts(frames)


def _ids(frames):
    return {
        "home": (frames.match_info["home_id"], frames.match_info["away_id"]),
        "away": (frames.match_info["away_id"], frames.match_info["home_id"]),
    }


def test_every_side_metric_is_present_for_both_sides(facts):
    assert facts["schema"] == 1
    for side in ("home", "away"):
        missing = [m for m in SIDE_IDS if m not in facts["sides"][side]]
        assert not missing, f"{side} lacks {missing}"


def test_meta_names_the_match_and_the_code(facts, frames):
    from football_analysis.metrics.metric_registry import METRIC_VERSION

    meta = facts["meta"]
    assert meta["metric_version"] == METRIC_VERSION
    assert len(meta["events_sha1"]) == 40
    assert meta["home"] == {"id": 341, "name": "France"}
    assert meta["away"] == {"id": 345, "name": "England"}
    assert meta["score"] == frames.match_info["score"]
    assert meta["date"] == frames.match_info["date"]
    assert "code_version" in meta  # a short hash, or null outside a git checkout


def test_values_are_the_single_definitions_own_answers(facts, frames):
    from football_analysis.metrics.match_metrics import (
        box_entry_mask,
        corners_taken,
        dead_ball_totals,
        defensive_height_m,
        ball_won_events,
        set_piece_breakdown,
        team_advanced_metrics,
        positive_pass_xt,
    )
    from football_analysis.reports.match_report import calculate_ppda

    events, xg = frames.events, frames.xg
    advanced = team_advanced_metrics(events, frames.match_info)
    for side, (tid, oid) in _ids(frames).items():
        got = facts["sides"][side]
        name = frames.match_info[f"{side}_name"]
        row = xg[xg["team"].eq(name)].iloc[0]
        own = events[events["team_id"].eq(tid)]

        assert got["xg"] == float(row["xG"])
        assert got["xgot"] == float(row["xGoT"])
        for column in ("shots", "on_target", "goals", "big_chances"):
            assert got[column] == int(row[column])
        assert got["xt_net_sequence"] == float(row["xT"])

        assert got["box_entries"] == int(box_entry_mask(own).sum())
        assert got["ppda"] == calculate_ppda(events, tid, oid)["ppda"]
        assert got["ball_winning_height_m"] == defensive_height_m(events, tid, kind="won")
        assert got["ball_winning_actions"] == len(ball_won_events(events, tid))
        assert got["corners_taken"] == corners_taken(events, tid)

        dead = dead_ball_totals(events, tid, include_penalties=False)
        assert got["dead_ball_xg"] == dead["xG"]
        assert got["dead_ball_goals"] == dead["goals"]
        assert got["dead_ball_shots"] == dead["shots"]
        assert got["penalty_xg"] == set_piece_breakdown(events, tid)["penalty"]["xG"]
        assert got["xt_positive_pass_carry"] == positive_pass_xt(events, tid)

        adv = advanced[side]
        for fact, source in (
            ("box_entries_to_shot", "box_entries_to_shot"),
            ("high_regains", "high_regains"),
            ("high_regains_to_shot", "high_regain_shots"),
            ("high_regain_xg", "high_regain_xG"),
            ("possession_share", "possession_share"),
            ("field_tilt", "field_tilt"),
            ("final_third_entries", "final_third_entries"),
            ("possession_regains", "possession_regains"),
            ("progressive_passes", "progressive_passes"),
            ("line_breaking_completed", "line_breaking_completed"),
            ("line_breaking_attempted", "line_breaking_passes"),
        ):
            assert got[fact] == adv[source], fact


def test_the_funnel_is_the_possession_funnel(facts, frames):
    from football_analysis.metrics.match_insights import possession_observations, stage_counts

    _actions, observed = possession_observations(frames.events)
    for side, (tid, _oid) in _ids(frames).items():
        stages = stage_counts(observed, tid)
        got = facts["sides"][side]
        assert [
            got["funnel_possessions"],
            got["funnel_final_third"],
            got["funnel_box"],
            got["funnel_shot"],
            got["funnel_on_target"],
        ] == stages


def test_players_carry_vaep_at_full_precision(facts, frames):
    from football_analysis.metrics.vaep import player_vaep

    table = player_vaep(frames.events, frames.players)
    assert facts["players"], "no players written"
    for _, row in table.iterrows():
        entry = facts["players"][str(row["player"])]
        assert entry["vaep"] == float(row["vaep"])
        assert entry["team_id"] == int(row["team_id"])
        assert {"minutes", "xG", "xA"} <= set(entry)


def test_the_file_round_trips_and_the_registry_knows_every_id(tmp_path, frames, facts):
    from football_analysis.metrics.facts import load_facts, write_facts
    from football_analysis.metrics.metric_registry import METRICS, format_metric

    path = write_facts(frames, tmp_path)
    assert path.name == "facts.json"
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(
        json.dumps(facts, default=str)
    )
    loaded = load_facts(tmp_path)
    assert loaded["sides"]["home"]["xg"] == facts["sides"]["home"]["xg"]
    assert load_facts(tmp_path / "missing") is None

    for metric in SIDE_IDS:
        spec = METRICS[metric]
        assert spec.label and spec.unit and spec.format, metric
        for side in ("home", "away"):
            value = facts["sides"][side][metric]
            if value is not None:
                assert format_metric(metric, value) != "Unavailable"
    assert format_metric("ppda", None) == "Unavailable"
    assert format_metric("xg", 2.16) == "2.16"
    assert format_metric("possession_share", 61.234) == "61%"


def test_package_leaves_facts_json_beside_the_frames(tmp_path, monkeypatch):
    from football_analysis.visuals import visual_redesign_full as full

    captured: dict = {}

    class _Stop(Exception):
        pass

    def _stop(*args, **kwargs):
        captured["facts"] = json.loads((full.OUT / "facts.json").read_text(encoding="utf-8"))
        captured["xg"] = pd.read_csv(full.OUT / "xg.csv")
        raise _Stop

    monkeypatch.setattr(full, "non_pitch_pages", _stop)
    read = lambda n: pd.read_csv(_SAMPLE_SRC / n, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    with pytest.raises(_Stop):
        full.generate_match_package(
            read("events.csv"),
            read("players.csv"),
            read("xg.csv"),
            pd.DataFrame(),
            pd.DataFrame(),
            dict(_SAMPLE_INFO),
            tmp_path / "pkg",
        )
    facts = captured["facts"]
    published = captured["xg"]
    assert facts["sides"]["home"]["xg"] == pytest.approx(
        float(published.loc[published.team.eq("France"), "xG"].iloc[0])
    )
    assert all(m in facts["sides"]["away"] for m in SIDE_IDS)
