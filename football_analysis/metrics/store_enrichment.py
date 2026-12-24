"""Build rich team and player stat rows for persistent match storage."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _xg_lookup(xg: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    if xg is None or xg.empty or "team" not in xg.columns:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in xg.to_dict("records"):
        key = str(row.get("team") or "").strip().lower()
        if key:
            out[key] = row
    return out


def _team_name_for_id(team_id: Any, info: dict[str, Any] | None) -> str | None:
    if not info:
        return None
    if team_id == info.get("home_id"):
        return str(info.get("home_name") or "") or None
    if team_id == info.get("away_id"):
        return str(info.get("away_name") or "") or None
    return None


def _side_for_team(row: dict[str, Any], info: dict[str, Any] | None) -> str:
    side = str(row.get("side") or "").strip().lower()
    if side in {"home", "away"}:
        return side
    team = str(row.get("team") or "").strip().lower()
    if info:
        if team == str(info.get("home_name") or "").strip().lower():
            return "home"
        if team == str(info.get("away_name") or "").strip().lower():
            return "away"
    return ""


def _safe_float(value: Any) -> float | None:
    try:
        val = float(value)
        return val if np.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _score_pair(info: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not info:
        return None, None
    hg, ag = _safe_float(info.get("home_score")), _safe_float(info.get("away_score"))
    if hg is not None and ag is not None:
        return hg, ag
    import re

    nums = re.findall(r"\d+", str(info.get("score") or ""))
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None, None


def enrich_team_store_frame(
    team_metrics: pd.DataFrame | None,
    events: pd.DataFrame | None,
    info: dict[str, Any] | None,
    xg: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Attach xG, opponent conceded metrics, extra counts, and tactical splits onto team_metrics."""
    from football_analysis.metrics.match_metrics import goalkeeper_shot_stopping

    if team_metrics is None or team_metrics.empty:
        return team_metrics

    xg_by_team = _xg_lookup(xg)
    extra_by_team: dict[str, dict[str, Any]] = {}
    extras_bundle: dict[str, Any] = {}
    if events is not None and not events.empty and info:
        from football_analysis.metrics.extra_stats import team_extra
        from football_analysis.metrics.match_extras import match_extras

        te = team_extra(events, info)
        if te is not None and not te.empty and "team" in te.columns:
            extra_by_team = {
                str(r.get("team") or "").strip().lower(): r for r in te.to_dict("records")
            }
        extras_bundle = match_extras(events, info)

    rows = [dict(r) for r in team_metrics.to_dict("records")]
    by_side = {_side_for_team(r, info): r for r in rows if _side_for_team(r, info)}

    home_goals, away_goals = _score_pair(info)
    avg_ages = (info or {}).get("average_age") or {}

    for row in rows:
        side = _side_for_team(row, info)
        opp_side = "away" if side == "home" else "home" if side == "away" else ""
        team_name = str(
            row.get("team") or ((info or {}).get(f"{side}_name") if side else "") or ""
        ).strip()
        opp_name = str((info or {}).get(f"{opp_side}_name") or "").strip() if opp_side else ""
        t_key = team_name.lower()
        o_key = opp_name.lower()

        own_xg = xg_by_team.get(t_key, {})
        for col in ("xG", "xGoT", "xT", "shots", "on_target", "big_chances"):
            if col not in row or row.get(col) is None:
                if own_xg.get(col) is not None:
                    row[col] = own_xg[col]

        opp_xg = xg_by_team.get(o_key, {})
        opp_row = by_side.get(opp_side, {})
        against_map = {
            "xG_against": opp_xg.get("xG", row.get("xG_against")),
            "xGoT_against": opp_xg.get("xGoT", opp_row.get("xGoT", row.get("xGoT_against"))),
            "shots_against": opp_xg.get("shots", row.get("shots_against")),
            "on_target_against": opp_xg.get("on_target", row.get("on_target_against")),
            "big_chances_against": opp_xg.get("big_chances", row.get("big_chances_against")),
            "npxG_against": opp_row.get("npxG", row.get("npxG_against")),
        }
        for col, val in against_map.items():
            if val is not None:
                row[col] = val

        for key, val in extra_by_team.get(t_key, {}).items():
            if key != "team" and key not in row and val is not None:
                row[key] = val
        if o_key in extra_by_team:
            row["own_goals_against"] = extra_by_team[o_key]["own_goals_for"]
        if row.get("ppda_passes_allowed") is not None and row.get("ppda_defensive_actions"):
            row["ppda"] = round(
                float(row["ppda_passes_allowed"]) / float(row["ppda_defensive_actions"]),
                3,
            )

        if side and side in extras_bundle:
            sx = extras_bundle[side]
            xp = (extras_bundle.get("expected_points") or {}).get(f"{side}_xpts")
            if xp is not None:
                row["expected_points"] = float(xp)
            sp = sx.get("set_pieces") or {}
            for sp_k, dst_k in (
                ("corners_to_shot", "corners_to_shot"),
                ("set_piece_shots", "set_piece_shots"),
                ("set_piece_xg", "set_piece_xg"),
                ("set_piece_goals", "set_piece_goals"),
            ):
                if sp.get(sp_k) is not None:
                    row[dst_k] = sp[sp_k]
            row["long_throws"] = sp.get("long_throws", row.get("long_throws"))
            row["cutbacks"] = sx.get("cutbacks", row.get("cutbacks"))
            row["cutbacks_completed"] = sx.get("cutbacks_completed", row.get("cutbacks_completed"))
            tb_rows = sx.get("through_balls")
            if isinstance(tb_rows, list):
                row["through_balls"] = int(sum(int(item.get("attempted") or 0) for item in tb_rows))
                row["through_balls_completed"] = int(
                    sum(int(item.get("completed") or 0) for item in tb_rows)
                )
            row["tactical_fouls"] = sx.get("tactical_fouls", row.get("tactical_fouls"))
            offs = sx.get("offsides") or {}
            row["offsides_trap_sprung"] = offs.get("trap_sprung", row.get("offsides_trap_sprung"))
            row["offsides_caught"] = offs.get("caught", row.get("offsides_caught"))

        if side and avg_ages.get(side) is not None:
            age = _safe_float(avg_ages.get(side))
            if age is not None:
                row["average_age"] = age

        goals_for = away_goals if side == "away" else home_goals if side == "home" else None
        if row.get("xG") is not None and row.get("xG_against") is not None:
            row["xG_difference"] = round(float(row["xG"]) - float(row["xG_against"]), 3)
        if row.get("npxG") is not None and row.get("npxG_against") is not None:
            row["npxG_difference"] = round(float(row["npxG"]) - float(row["npxG_against"]), 3)
        gifts = row.get("own_goals_for")
        if goals_for is not None and row.get("xG") is not None and gifts is not None:
            # An own goal is in the score but is nobody's finishing.
            scored = goals_for - int(gifts)
            row["goals_minus_xG"] = round(scored - float(row["xG"]), 3)
        if side and events is not None and not events.empty:
            row["goals_prevented"] = goalkeeper_shot_stopping(
                events, (info or {}).get(f"{side}_id")
            )["goals_prevented"]

    return pd.DataFrame(rows)


def enrich_player_store_frame(
    player_metrics: pd.DataFrame | None,
    events: pd.DataFrame | None,
    players: pd.DataFrame | None,
    info: dict[str, Any] | None,
) -> pd.DataFrame | None:
    """Combine sequence, advanced, extra, radar, channel, and shot-zone stats per player."""
    if events is None or events.empty:
        return player_metrics

    from football_analysis.metrics.extra_stats import player_extra
    from football_analysis.metrics.match_insights import player_observations
    from football_analysis.metrics.match_metrics import (
        channel_creation_breakdown,
        shot_breakdown_zones,
    )
    from football_analysis.metrics.player_advanced import enrich as enrich_advanced
    from football_analysis.visuals.player_radar import (
        _get_credits,
        _player_xt,
        goalkeeper_metrics,
        player_metrics as radar_player_metrics,
    )

    records: dict[str, dict[str, Any]] = {}

    if player_metrics is not None and not player_metrics.empty:
        for row in player_metrics.to_dict("records"):
            name = str(row.get("player") or "").strip()
            if not name:
                continue
            entry = dict(row)
            if not entry.get("team") and entry.get("team_id") is not None:
                entry["team"] = _team_name_for_id(entry["team_id"], info)
            records[name] = entry

    try:
        obs = player_observations(events, players)
        adv = enrich_advanced(obs, events, players) if obs is not None and not obs.empty else obs
    except Exception:
        adv = pd.DataFrame()

    if adv is not None and not adv.empty:
        for row in adv.to_dict("records"):
            name = str(row.get("player") or "").strip()
            if not name:
                continue
            entry = records.setdefault(name, {"player": name})
            for k, v in row.items():
                if k == "player":
                    continue
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    entry[k] = v
            if not entry.get("team") and entry.get("team_id") is not None:
                entry["team"] = _team_name_for_id(entry["team_id"], info)

    pe = player_extra(events)
    if pe is not None and not pe.empty:
        for row in pe.to_dict("records"):
            name = str(row.get("player") or "").strip()
            if not name:
                continue
            entry = records.setdefault(name, {"player": name})
            for k, v in row.items():
                if k != "player" and v is not None:
                    entry.setdefault(k, v)
                    if k in {
                        "assists",
                        "key_passes",
                        "shots_on_target",
                        "crosses",
                        "crosses_completed",
                        "long_balls",
                        "long_balls_completed",
                        "passes_into_final_third",
                        "passes_into_box",
                        "tackles",
                        "fouls_committed",
                        "fouls_won",
                        "yellow_cards",
                        "red_cards",
                    }:
                        entry[k] = v
            if not entry.get("team") and entry.get("team_id") is not None:
                entry["team"] = _team_name_for_id(entry["team_id"], info)

    if "qualifier_names" in events.columns and "player" in events.columns:
        tb_mask = events["qualifier_names"].astype(str).str.contains("Throughball", regex=False)
        if tb_mask.any():
            tb = events.loc[tb_mask, ["player", "outcome"]].copy()
            tb["_ok"] = tb["outcome"].astype(str).str.lower().eq("successful").astype(int)
            for name, grp in tb.groupby("player"):
                pname = str(name or "").strip()
                if pname in records:
                    records[pname]["through_balls"] = int(len(grp))
                    records[pname]["through_balls_completed"] = int(grp["_ok"].sum())

    # Prime player_radar caches once, then attach radar/keeper, channel, and shot-zone stats.
    _get_credits(events)
    for name, entry in list(records.items()):
        entry.setdefault("through_balls", 0)
        entry.setdefault("through_balls_completed", 0)
        tid = entry.get("team_id")
        role = str(entry.get("role") or "").strip().upper()
        try:
            rm = radar_player_metrics(events, name)
            entry.update(
                {
                    "goals": rm.get("Goals", 0),
                    "shots": rm.get("Shots", 0),
                    "xG": rm.get("xG", 0.0),
                    "npxG": rm.get("npxG", 0.0),
                    "xGOT": rm.get("xGOT", 0.0),
                    "xA": rm.get("xA", 0.0),
                    "big_chances_created": rm.get("Big ch.\ncreated", 0),
                    "sca": rm.get("Shot-cr.\nactions", 0),
                    "deep_completions": rm.get("Deep\ncompl.", 0),
                    "touches_in_box": rm.get("Box\ntouches", 0),
                    "positive_xT": round(float(_player_xt(events, name)), 3),
                }
            )
            # A figure from player_observations marks a deputy keeper, filed as "Sub".
            if role == "GK" or pd.notna(entry.get("goals_prevented")):
                gm = goalkeeper_metrics(events, name)
                if gm:
                    entry.update(
                        {
                            "saves": gm.get("Saves", 0),
                            "psxg_faced": gm.get("PSxG\nfaced", 0.0),
                            "goals_conceded": gm.get("Goals\nconceded", 0),
                            "goals_prevented": gm.get("Goals\nprevented", 0.0),
                            "claims": gm.get("Claims", 0),
                            "sweeps": gm.get("Sweeps", 0),
                        }
                    )
        except Exception:
            pass
        entry.update(channel_creation_breakdown(events, team_id=tid, player=name))
        entry.update(shot_breakdown_zones(events, team_id=tid, player=name))

    if not records:
        return player_metrics
    return pd.DataFrame(list(records.values()))
