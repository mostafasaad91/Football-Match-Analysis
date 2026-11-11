"""The one step that turns a scrape's raw frames into the frames everything reads.

Until this existed the preparation (learned xT, frames recomputed from it,
placement-aware xGoT, shot counts from the events) lived inside
``generate_match_package``, so events.csv, the history database and each
rebuild script saw the raw numbers while the boards saw the prepared ones.
Every consumer now calls :func:`prepare_match_frames` and reads its result.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from football_analysis.metrics.expected_threat import rescore
from football_analysis.metrics.match_metrics import advanced_metrics_frames


@dataclass
class MatchFrames:
    events: pd.DataFrame
    players: pd.DataFrame
    xg: pd.DataFrame
    team_metrics: pd.DataFrame
    player_metrics: pd.DataFrame
    match_info: dict


def _corrected_xgot(events: pd.DataFrame, xg: pd.DataFrame, match_info: dict) -> pd.DataFrame:
    """Recompute xGoT from the events, so the package agrees with itself.

    xGoT used to be the sum of *pre-shot* xG over on-target attempts, which
    knows nothing about where the ball went. The collector now prices it from
    the placement, but a fixture parsed before that still carries the old
    number on disk — and the player radars, which read the events directly,
    would then disagree with the team card in the same document.

    Recomputing here means an old export and a new one produce the same
    package. Only touched when the events carry the placement the model needs.
    """
    if events is None or events.empty or xg is None or xg.empty:
        return xg
    if not {"goal_mouth_y", "goal_mouth_z"}.issubset(events.columns):
        return xg
    try:
        from football_analysis.metrics.match_metrics import team_post_shot_xg
    except Exception:
        return xg

    corrected = xg.copy()
    for side in ("home", "away"):
        try:
            team_id = int(match_info[f"{side}_id"])
        except (KeyError, TypeError, ValueError):
            continue
        name = str(match_info.get(f"{side}_name") or "")
        rows = corrected.index[corrected["team"].astype(str).str.lower().eq(name.lower())]
        if not len(rows):
            continue
        corrected.loc[rows, "xGoT"] = team_post_shot_xg(events, team_id)
    return corrected


def shot_counts_from_events(
    events: pd.DataFrame, xg: pd.DataFrame, match_info: dict
) -> pd.DataFrame:
    """Shot, on-target, blocked and off-target counts taken from the events.

    The scrape overwrote these with the match-centre header, which WhoScored
    computes differently from its own events: Roma 3-0 Sassuolo read 9 on
    target and 9 blocked in the header, 6 and 12 in the events. The shot maps
    and the article are drawn from the events, so the statistics board, the
    PDF and the article quoted different numbers for the same shots. One
    source now: the events, the same set every board draws.
    """
    if events is None or events.empty or xg is None or xg.empty:
        return xg
    if "shot_whoscored_type" not in events.columns:
        return xg
    flags = lambda col: (  # noqa: E731
        events[col].fillna(False).astype(str).str.lower().isin({"true", "1"})
        if col in events.columns
        else pd.Series(False, index=events.index)
    )
    shots = events[flags("is_shot") & ~flags("is_own_goal") & ~flags("is_penalty_shootout")]
    out = xg.copy()
    for side in ("home", "away"):
        try:
            team_id = int(match_info[f"{side}_id"])
        except (KeyError, TypeError, ValueError):
            continue
        name = str(match_info.get(f"{side}_name") or "")
        rows = out.index[out["team"].astype(str).str.lower().eq(name.lower())]
        if not len(rows):
            continue
        raw = shots.loc[shots["team_id"].eq(team_id), "shot_whoscored_type"].astype(str)
        goals, saved = int(raw.eq("Goal").sum()), int(raw.eq("SavedShot").sum())
        post, missed = int(raw.eq("ShotOnPost").sum()), int(raw.eq("MissedShots").sum())
        counts = {
            "shots": len(raw),
            "on_target": goals + saved,
            "saved": saved,
            "missed": missed + post,
            "off_target": missed + post,
            "blocked": int(raw.eq("BlockedShot").sum()),
            "post": post,
        }
        for column, value in counts.items():
            if column in out.columns:
                out.loc[rows, column] = value
        if "xG_per_shot" in out.columns and "xG" in out.columns:
            out.loc[rows, "xG_per_shot"] = round(
                float(pd.to_numeric(out.loc[rows, "xG"]).iloc[0]) / max(len(raw), 1), 3
            )
    return out


def prepare_match_frames(
    events: pd.DataFrame,
    players: pd.DataFrame,
    xg: pd.DataFrame,
    team_metrics: pd.DataFrame,
    player_metrics: pd.DataFrame,
    match_info: dict,
) -> MatchFrames:
    """Rescore the events and bring every dependent frame into line with them.

    Expected threat comes from the surface fitted on every stored match, not
    the hand-written grid the scrape stamps on each event. The team and player
    frames are recomputed from the rescored events, xg.xT is rebuilt from them,
    and xGoT and the shot counts are taken from the events. Idempotent: running
    it on its own output changes nothing.
    """
    events = rescore(events)
    if events.attrs.get("xt_model") == "learned":
        team_metrics, player_metrics = advanced_metrics_frames(events, match_info)
        if "xT" in xg.columns and "team" in xg.columns:
            by_id = events.groupby("team_id")["xT"].sum()
            names = {
                str(match_info.get("home_name")): match_info.get("home_id"),
                str(match_info.get("away_name")): match_info.get("away_id"),
            }
            xg = xg.copy()
            xg["xT"] = [round(float(by_id.get(names.get(str(t)), 0.0)), 3) for t in xg["team"]]
    xg = _corrected_xgot(events, xg, match_info)
    xg = shot_counts_from_events(events, xg, match_info)
    return MatchFrames(events, players, xg, team_metrics, player_metrics, match_info)
