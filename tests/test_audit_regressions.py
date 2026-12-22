"""Regression tests for bugs found and fixed in the codebase audit."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from football_analysis.metrics.aggregate import aggregate_teams
from football_analysis.metrics.extra_stats import player_extra
from football_analysis.metrics.match_extras import (
    expected_points,
    ppda_timeline,
    set_piece_summary,
    shot_profile,
    tactical_fouls,
)
from football_analysis.metrics.match_metrics import (
    _window_index,
    channel_creation_breakdown,
    high_turnovers_forced,
    receptions_between_lines,
    shot_breakdown_zones,
    shot_placement_zones,
    substitution_impact,
    team_errors_summary,
    turnover_events,
    xg_momentum,
)
from football_analysis.metrics.player_advanced import final_third_receptions
from football_analysis.metrics.store_enrichment import (
    enrich_player_store_frame,
    enrich_team_store_frame,
)
from football_analysis.metrics.vaep import actions, features
from football_analysis.pipeline.football_match_analysis import xg_stats
from football_analysis.pipeline.match_store import save_match
from football_analysis.visuals.advanced_profiles import _player_tactical_snapshot
from football_analysis.visuals.player_radar import (
    _creation_credits,
    goalkeeper_metrics,
    player_metrics,
)
from football_analysis.visuals.visualization_components import sync_board_text


def test_window_and_xg_momentum_keep_1h_stoppage_out_of_2h_start():
    events = pd.DataFrame(
        [
            {
                "period_code": "1h",
                "minute": 47,
                "second": 10,
                "team_id": 1,
                "player": "A",
                "is_shot": True,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "xG": 0.30,
            },
            {
                "period_code": "2h",
                "minute": 45,
                "second": 20,
                "team_id": 2,
                "player": "B",
                "is_shot": True,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "xG": 0.15,
            },
        ]
    )
    windows = (_window_index(events, 5) * 5).tolist()
    assert windows == [40, 45]

    mom = xg_momentum(events, 1, 2, window=5).set_index("window_start")
    assert mom.loc[40, "home_xG"] == pytest.approx(0.30)
    assert mom.loc[40, "away_xG"] == pytest.approx(0.0)
    assert mom.loc[45, "away_xG"] == pytest.approx(0.15)


def test_own_goals_are_excluded_from_shot_models_and_xg_stats_saves():
    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "period_code": "1h",
                "minute": 10,
                "second": 0,
                "team_id": 1,
                "player": "Home Shooter",
                "type": "SavedShot",
                "outcome": "Successful",
                "is_shot": True,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "shot_whoscored_type": "SavedShot",
                "shot_category": "On Target",
                "is_pass": False,
                "x": 90.0,
                "y": 50.0,
                "end_x": 100.0,
                "end_y": 50.0,
                "goal_mouth_y": 50.0,
                "goal_mouth_z": 10.0,
                "xG": 0.25,
                "scoring_team": np.nan,
            },
            {
                "event_id": 2,
                "period_code": "1h",
                "minute": 20,
                "second": 0,
                "team_id": 2,
                "player": "Away Defender",
                "type": "Goal",
                "outcome": "Successful",
                "is_shot": True,
                "is_goal": True,
                "is_own_goal": True,
                "is_penalty_shootout": False,
                "shot_whoscored_type": "Goal",
                "shot_category": "On Target",
                "is_pass": False,
                "x": 6.0,
                "y": 50.0,
                "end_x": 0.0,
                "end_y": 50.0,
                "goal_mouth_y": 50.0,
                "goal_mouth_z": 10.0,
                "xG": 0.80,
                "scoring_team": 1,
            },
        ]
    )
    info = {
        "home_id": 1,
        "away_id": 2,
        "home_name": "Home",
        "away_name": "Away",
        "matchcentre_stats": {
            "home": {"shots": 1, "on_target": 1},
            "away": {"shots": 0, "on_target": 0},
        },
    }

    zones = shot_placement_zones(events, 2)
    assert sum(zones.values()) == 0

    ep = expected_points(events, 1, 2)
    assert ep["away_win"] == pytest.approx(0.0)

    sp = shot_profile(events, 2)
    assert sp["big_chances"] == 0

    turnovers = turnover_events(events, 1)
    assert turnovers.empty or not bool(turnovers["punished"].any())

    xg_out = xg_stats(events, info)
    assert xg_out["Home"]["saved"] == 1


def test_cross_period_boundaries_do_not_bleed_into_sub_fouls_receptions_or_vaep():
    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "period_code": "1h",
                "minute": 47,
                "second": 58,
                "team_id": 1,
                "player": "P1",
                "type": "Pass",
                "outcome": "Unsuccessful",
                "is_pass": True,
                "x": 60.0,
                "y": 40.0,
                "end_x": 75.0,
                "end_y": 40.0,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "qualifier_names": "CornerTaken",
            },
            {
                "event_id": 2,
                "period_code": "2h",
                "minute": 45,
                "second": 0,
                "team_id": 1,
                "player": "SubIn",
                "type": "SubstitutionOn",
                "outcome": "Successful",
                "is_pass": False,
                "x": np.nan,
                "y": np.nan,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
            },
            {
                "event_id": 3,
                "period_code": "2h",
                "minute": 45,
                "second": 0,
                "team_id": 1,
                "player": "Starter",
                "type": "SubstitutionOff",
                "outcome": "Successful",
                "is_pass": False,
                "x": np.nan,
                "y": np.nan,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
            },
            {
                "event_id": 4,
                "period_code": "2h",
                "minute": 45,
                "second": 2,
                "team_id": 1,
                "player": "P1",
                "type": "Foul",
                "outcome": "Unsuccessful",
                "is_pass": False,
                "x": 60.0,
                "y": 40.0,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
            },
            {
                "event_id": 5,
                "period_code": "2h",
                "minute": 45,
                "second": 5,
                "team_id": 1,
                "player": "P2",
                "type": "Pass",
                "outcome": "Successful",
                "is_pass": True,
                "x": 30.0,
                "y": 50.0,
                "end_x": 72.0,
                "end_y": 50.0,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "xG": 0.0,
            },
        ]
    )
    assert tactical_fouls(events, 1, window=6.0) == 0

    set_sum = set_piece_summary(events, 1)
    assert set_sum["corners_to_shot"] == 0

    subs = substitution_impact(events, 1, 2)
    assert len(subs) == 1
    assert subs.loc[0, "player_on"] == "SubIn"
    assert subs.loc[0, "player_off"] == "Starter"

    receptions = final_third_receptions(events)
    assert "SubIn" not in receptions

    acts = actions(events)
    feat = features(acts)
    assert (feat["a1_dt"] >= 0).all()

    ppda_bins = ppda_timeline(events, 1, 2, step=15)
    assert ppda_bins[0]["start"] == 0

    between = receptions_between_lines(events, 1, 2)
    assert between.empty or "SubIn" not in set(between["player"])


def test_player_extra_ignores_empty_assist_and_non_live_goals():
    events = pd.DataFrame(
        [
            {
                "period_code": "1h",
                "minute": 10,
                "second": 0,
                "team_id": 1,
                "player": "Scorer",
                "assist_player": "",
                "type": "Goal",
                "outcome": "Successful",
                "is_pass": False,
                "is_key_pass": False,
                "is_cross": False,
                "is_shot": True,
                "is_goal": True,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "shot_whoscored_type": "Goal",
                "x": 92.0,
                "y": 50.0,
                "end_x": 100.0,
                "end_y": 50.0,
                "pass_length": np.nan,
                "qualifier_names": "",
            },
            {
                "period_code": "pso",
                "minute": 120,
                "second": 0,
                "team_id": 1,
                "player": "Scorer",
                "assist_player": "Ghost",
                "type": "Goal",
                "outcome": "Successful",
                "is_pass": False,
                "is_key_pass": False,
                "is_cross": False,
                "is_shot": True,
                "is_goal": True,
                "is_own_goal": False,
                "is_penalty_shootout": True,
                "shot_whoscored_type": "Goal",
                "x": 88.0,
                "y": 50.0,
                "end_x": 100.0,
                "end_y": 50.0,
                "pass_length": np.nan,
                "qualifier_names": "Penalty",
            },
        ]
    )
    pe = player_extra(events)
    assert "" not in set(pe["player"])
    assert "Ghost" not in set(pe["player"])


def test_radar_touches_exclude_markers_and_keeper_has_minutes():
    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "period_code": "1h",
                "minute": 1,
                "second": 0,
                "team_id": 1,
                "player": "KeeperA",
                "type": "Pass",
                "outcome": "Successful",
                "is_pass": True,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 10.0,
                "y": 50.0,
                "end_x": 30.0,
                "end_y": 50.0,
                "pass_length": 21.0,
                "qualifier_names": "",
            },
            {
                "event_id": 2,
                "period_code": "1h",
                "minute": 20,
                "second": 0,
                "team_id": 1,
                "player": "Outfield",
                "type": "Card",
                "outcome": "Successful",
                "is_pass": False,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": np.nan,
                "y": np.nan,
                "end_x": np.nan,
                "end_y": np.nan,
                "qualifier_names": "Yellow",
            },
            {
                "event_id": 3,
                "period_code": "2h",
                "minute": 90,
                "second": 0,
                "team_id": 1,
                "player": "Outfield",
                "type": "Pass",
                "outcome": "Successful",
                "is_pass": True,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 55.0,
                "y": 50.0,
                "end_x": 85.0,
                "end_y": 50.0,
                "pass_length": 31.5,
                "qualifier_names": "",
            },
        ]
    )
    pm = player_metrics(events, "Outfield")
    assert pm["Touches"] == 1
    assert pm["Deep\ncompl."] == 1

    gm = goalkeeper_metrics(events, "KeeperA")
    assert "Minutes" in gm
    assert gm["Minutes"] >= 85


def test_aggregate_teams_recomputes_weighted_team_ratios():
    rows = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "team": "Arsenal",
                "goals_for": 2,
                "goals_against": 0,
                "counterpress_regains": 1,
                "counterpress_attempts": 1,
                "counterpress_success_rate": 100.0,
                "build_up_successes": 1,
                "build_up_attempts": 1,
                "build_up_success_rate": 100.0,
                "rest_defence_dangerous_counters": 1,
                "rest_defence_exposures": 1,
                "rest_defence_vulnerability": 100.0,
                "sequence_xT": 1.0,
                "possession_count": 10,
                "sequence_xT_per_possession": 0.1,
            },
            {
                "match_id": "m2",
                "team": "Arsenal",
                "goals_for": 1,
                "goals_against": 0,
                "counterpress_regains": 0,
                "counterpress_attempts": 9,
                "counterpress_success_rate": 0.0,
                "build_up_successes": 0,
                "build_up_attempts": 9,
                "build_up_success_rate": 0.0,
                "rest_defence_dangerous_counters": 0,
                "rest_defence_exposures": 9,
                "rest_defence_vulnerability": 0.0,
                "sequence_xT": 1.0,
                "possession_count": 90,
                "sequence_xT_per_possession": 0.011,
            },
        ]
    )
    totals, per_match = aggregate_teams(rows)
    assert totals.loc[0, "counterpress_success_rate"] == pytest.approx(10.0)
    assert per_match.loc[0, "counterpress_success_rate"] == pytest.approx(10.0)
    assert per_match.loc[0, "build_up_success_rate"] == pytest.approx(10.0)
    assert per_match.loc[0, "rest_defence_vulnerability"] == pytest.approx(10.0)
    assert per_match.loc[0, "sequence_xT_per_possession"] == pytest.approx(0.02)


def test_save_match_persists_xg_fields_and_sync_board_text(tmp_path):
    db = tmp_path / "hist.sqlite"
    info = {
        "match_id": "ws-999",
        "home_name": "Home",
        "away_name": "Away",
        "home_score": 2,
        "away_score": 1,
        "score": "2-1",
    }
    team_metrics = pd.DataFrame(
        [
            {"side": "home", "team": "Home", "ppda": 7.1},
            {"side": "away", "team": "Away", "ppda": 11.3},
        ]
    )
    xg = pd.DataFrame(
        [
            {
                "team": "Home",
                "xG": 1.85,
                "xGoT": 2.05,
                "xT": 1.2,
                "shots": 14,
                "on_target": 6,
                "big_chances": 3,
            },
            {
                "team": "Away",
                "xG": 0.65,
                "xGoT": 0.40,
                "xT": 0.7,
                "shots": 7,
                "on_target": 2,
                "big_chances": 1,
            },
        ]
    )
    save_match(info, team_metrics, None, db_path=db, xg=xg)
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT team, metrics FROM team_match_stats").fetchall()
    by_team = {team: json.loads(blob) for team, blob in rows}
    assert by_team["Home"]["xG"] == pytest.approx(1.85)
    assert by_team["Home"]["xGoT"] == pytest.approx(2.05)
    assert by_team["Home"]["shots"] == 14
    assert by_team["Away"]["big_chances"] == 1

    board = tmp_path / "board_text.json"
    board.write_text(
        json.dumps({"15_xt_per_minute.png": ["drop"], "20_defensive_activity.png": ["keep"]}),
        encoding="utf-8",
    )
    sync_board_text(
        tmp_path,
        drop=("15_xt_per_minute.png",),
        rename={"20_defensive_activity.png": "14_defensive_activity.png"},
    )
    synced = json.loads(board.read_text(encoding="utf-8"))
    assert "15_xt_per_minute.png" not in synced
    assert synced["14_defensive_activity.png"] == ["keep"]


def test_tactical_snapshot_and_creation_credits_stay_consistent():
    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "period_code": "1h",
                "minute": 5,
                "second": 0,
                "team_id": 1,
                "player": "Rice",
                "type": "Pass",
                "outcome": "Successful",
                "is_pass": True,
                "is_key_pass": True,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 68.0,
                "y": 40.0,
                "end_x": 85.0,
                "end_y": 50.0,
                "xG": 0.0,
            },
            {
                "event_id": 2,
                "period_code": "1h",
                "minute": 5,
                "second": 3,
                "team_id": 2,
                "player": "Defender",
                "type": "Goal",
                "outcome": "Successful",
                "is_pass": False,
                "is_key_pass": False,
                "is_shot": True,
                "is_goal": True,
                "is_own_goal": True,
                "is_penalty_shootout": False,
                "x": 6.0,
                "y": 50.0,
                "end_x": 0.0,
                "end_y": 50.0,
                "xG": 0.75,
                "scoring_team": 1,
            },
            {
                "event_id": 3,
                "period_code": "1h",
                "minute": 10,
                "second": 0,
                "team_id": 1,
                "player": "Rice",
                "type": "BlockedPass",
                "outcome": "Successful",
                "is_pass": False,
                "is_key_pass": False,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 40.0,
                "y": 30.0,
                "xG": 0.0,
            },
            {
                "event_id": 4,
                "period_code": "1h",
                "minute": 12,
                "second": 0,
                "team_id": 1,
                "player": "Rice",
                "type": "Foul",
                "outcome": "Unsuccessful",
                "is_pass": False,
                "is_key_pass": False,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 45.0,
                "y": 30.0,
                "xG": 0.0,
            },
        ]
    )
    _, touches, def_actions, final_third, thirds = _player_tactical_snapshot(events, "Rice", 1)
    assert def_actions == 1
    assert final_third == 1
    assert thirds == "0 / 0 / 1"
    credits = _creation_credits(events)
    assert "Rice" not in credits


def test_new_tactical_metrics_and_store_enrichment():
    events = pd.DataFrame(
        [
            {
                "event_id": 1,
                "period_code": "1h",
                "minute": 5,
                "second": 0,
                "team_id": 1,
                "player": "Creator",
                "type": "Pass",
                "outcome": "Successful",
                "is_pass": True,
                "is_key_pass": False,
                "is_cross": False,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 55.0,
                "y": 48.0,
                "end_x": 74.0,
                "end_y": 50.0,
                "pass_length": 19.0,
                "qualifier_names": "Throughball",
                "xT": 0.05,
                "xG": 0.0,
            },
            {
                "event_id": 2,
                "period_code": "1h",
                "minute": 5,
                "second": 2,
                "team_id": 1,
                "player": "Striker",
                "type": "Goal",
                "outcome": "Successful",
                "is_pass": False,
                "is_key_pass": False,
                "is_cross": False,
                "is_shot": True,
                "is_goal": True,
                "is_own_goal": False,
                "is_penalty": False,
                "is_penalty_shootout": False,
                "shot_whoscored_type": "Goal",
                "shot_category": "On Target",
                "x": 96.0,
                "y": 50.0,
                "end_x": 100.0,
                "end_y": 50.0,
                "goal_mouth_y": 50.0,
                "goal_mouth_z": 10.0,
                "qualifier_names": "SmallBoxCentre, Head, FirstTouch",
                "xG": 0.45,
                "xT": 0.0,
                "assist_player": "Creator",
            },
            {
                "event_id": 3,
                "period_code": "1h",
                "minute": 10,
                "second": 0,
                "team_id": 2,
                "player": "OppDef",
                "type": "Error",
                "outcome": "Successful",
                "is_pass": False,
                "is_shot": False,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty_shootout": False,
                "x": 15.0,
                "y": 50.0,
                "qualifier_names": "",
                "xG": 0.0,
            },
            {
                "event_id": 4,
                "period_code": "1h",
                "minute": 10,
                "second": 6,
                "team_id": 1,
                "player": "Striker",
                "type": "MissedShots",
                "outcome": "Unsuccessful",
                "is_pass": False,
                "is_shot": True,
                "is_goal": False,
                "is_own_goal": False,
                "is_penalty": False,
                "is_penalty_shootout": False,
                "shot_whoscored_type": "MissedShots",
                "shot_category": "Off Target",
                "x": 75.0,
                "y": 50.0,
                "qualifier_names": "OutOfBoxCentre",
                "xG": 0.05,
                "xT": 0.0,
            },
        ]
    )
    ch = channel_creation_breakdown(events, team_id=1)
    assert ch["zone14_passes"] == 1

    sb = shot_breakdown_zones(events, team_id=1)
    assert sb["small_box_shots"] == 1
    assert sb["box_shots"] == 1
    assert sb["out_of_box_shots"] == 1
    assert sb["headed_shots"] == 1
    assert sb["first_touch_shots"] == 1
    assert sb["npxG"] == pytest.approx(0.50)

    err = team_errors_summary(events, team_id=2)
    assert err == {"errors": 1, "errors_to_shot": 1, "errors_to_goal": 0}

    ht = high_turnovers_forced(events, 1)
    assert "high_turnovers" in ht

    info = {
        "home_id": 1,
        "away_id": 2,
        "home_name": "Home",
        "away_name": "Away",
        "score": "1 - 0",
        "average_age": {"home": 25.4, "away": 26.8},
    }
    team_base = pd.DataFrame(
        [
            {"side": "home", "team": "Home", "xGoT": 0.50, "npxG": 0.50},
            {"side": "away", "team": "Away", "xGoT": 0.0, "npxG": 0.0},
        ]
    )
    xg = pd.DataFrame(
        [
            {
                "team": "Home",
                "xG": 0.50,
                "xGoT": 0.50,
                "xT": 0.05,
                "shots": 2,
                "on_target": 1,
                "big_chances": 1,
            },
            {
                "team": "Away",
                "xG": 0.0,
                "xGoT": 0.0,
                "xT": 0.0,
                "shots": 0,
                "on_target": 0,
                "big_chances": 0,
            },
        ]
    )
    t_enriched = enrich_team_store_frame(team_base, events, info, xg=xg).set_index("side")
    assert t_enriched.loc["home", "average_age"] == pytest.approx(25.4)
    assert t_enriched.loc["home", "goals_prevented"] == pytest.approx(0.0)
    # The keeper's figure on the match pages, not xGoT against minus all goals.
    from football_analysis.metrics.match_metrics import goalkeeper_shot_stopping

    keeper = goalkeeper_shot_stopping(events, 2)["goals_prevented"]
    assert keeper < 0
    assert t_enriched.loc["away", "goals_prevented"] == pytest.approx(keeper)
    assert t_enriched.loc["home", "xG_against"] == pytest.approx(0.0)
    assert t_enriched.loc["home", "through_balls"] == 1

    players_df = pd.DataFrame(
        [
            {"player": "Creator", "team_id": 1, "role": "MC", "isFirstEleven": True},
            {"player": "Striker", "team_id": 1, "role": "FW", "isFirstEleven": True},
            {"player": "OppDef", "team_id": 2, "role": "DC", "isFirstEleven": True},
        ]
    )
    p_seq = pd.DataFrame(
        [
            {
                "player": "Creator",
                "team_id": 1,
                "xGChain": 0.45,
                "xGBuildup": 0.0,
                "sequence_xT": 0.05,
                "sequences": 1,
            },
            {
                "player": "Striker",
                "team_id": 1,
                "xGChain": 0.50,
                "xGBuildup": 0.0,
                "sequence_xT": 0.05,
                "sequences": 2,
            },
        ]
    )
    p_enriched = enrich_player_store_frame(p_seq, events, players_df, info).set_index("player")
    assert p_enriched.loc["Creator", "zone14_passes"] == 1
    assert p_enriched.loc["Creator", "through_balls"] == 1
    assert p_enriched.loc["Striker", "small_box_shots"] == 1
    assert p_enriched.loc["Striker", "headed_shots"] == 1
    assert p_enriched.loc["Striker", "first_touch_shots"] == 1
