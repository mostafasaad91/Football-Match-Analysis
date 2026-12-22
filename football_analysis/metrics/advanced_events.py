"""Canonical event-derived advanced metrics for the new match & player visuals.

Covers everything built directly from WhoScored/Opta ``events.csv`` without
optical tracking data:
- ``inferred_carries``: consecutive same-player ball progression between events
- ``classify_crosses``: Cutback / Low-Driven / Aerial / Early / Set-Piece crosses + target zones
- ``counterpress_windows``: 5-second loss -> recovery / defensive-action links
- ``buildup_sequences``: possession speed, directness, and phase classification
- ``set_piece_routines``: corner / FK swing type, landing zone, first & second contact
- ``gk_actions_profile``: goalkeeper sweeper/claim distance + pass length/xPass splits
- ``season_role_pool``: real league/season role distributions from ``output/match_history.db``
- ``infer_specific_role`` & ``player_style_tags``: richer player role & archetype labels
"""

from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_analysis.paths import OUTPUT_DIR

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
DEFAULT_DB = OUTPUT_DIR / "match_history.db"

_PERIOD_MAP = {"1h": 1, "firsthalf": 1, "2h": 2, "secondhalf": 2, "et1": 3, "et2": 4}
_SHOT_TYPES = {"Goal", "SavedShot", "MissedShots", "BlockedShot", "ShotOnPost"}
_DEF_TYPES = {"Tackle", "Interception", "BallRecovery", "Challenge", "BlockedPass"}
_REGAIN_TYPES = {"BallRecovery", "Interception", "Tackle", "KeeperPickup", "Claim", "Save"}
_NON_CARRY_START = {
    "CornerAwarded",
    "Foul",
    "Card",
    "SubstitutionOn",
    "SubstitutionOff",
    "Start",
    "End",
    "FormationSet",
    "FormationChange",
    "OffsideGiven",
    "OffsideProvoked",
}
_LOSS_TYPES = {"Dispossessed", "Turnover"}


def _truthy(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.fillna(False).to_numpy(dtype=bool)
    return series.astype(str).str.lower().isin({"true", "1", "yes", "1.0"}).to_numpy(dtype=bool)


def _ordered(events: pd.DataFrame) -> pd.DataFrame:
    if events is None or events.empty:
        return pd.DataFrame()
    work = events.copy()
    if "is_penalty_shootout" in work.columns:
        work = work.loc[~_truthy(work["is_penalty_shootout"])].copy()
    if work.empty:
        return work
    period = work.get("period_code", pd.Series("1h", index=work.index)).astype(str).str.lower()
    work["_period"] = period.map(_PERIOD_MAP).fillna(1).astype(int)
    minute = pd.to_numeric(work.get("minute", 0), errors="coerce").fillna(0.0)
    second = pd.to_numeric(work.get("second", 0), errors="coerce").fillna(0.0)
    work["_t"] = minute * 60.0 + second
    work["_orig_idx"] = np.arange(len(work))
    for col in ("x", "y", "end_x", "end_y"):
        work[col] = pd.to_numeric(work.get(col, np.nan), errors="coerce")
    return work.sort_values(["_period", "_t", "_orig_idx"], kind="stable").reset_index(drop=True)


def _xt_at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast local xT lookup using the repo's fitted xt_grid.json (or smooth fallback)."""
    try:
        from football_analysis.metrics.expected_threat import load_grid

        grid = np.asarray(load_grid(), dtype=float)
        # expected_threat.load_grid() returns shape (NX, NY) = (16, 12)
        nx, ny = grid.shape
        ix = np.clip((x / 100.0 * nx).astype(int), 0, nx - 1)
        iy = np.clip((y / 100.0 * ny).astype(int), 0, ny - 1)
        return grid[ix, iy]
    except Exception:
        # Smooth monotonic fallback increasing near opponent goal center.
        dist = np.hypot((100.0 - x) * 1.05, (50.0 - y) * 0.68)
        return np.clip(0.32 * np.exp(-dist / 18.0), 0.002, 0.35)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Inferred Carries
# ─────────────────────────────────────────────────────────────────────────────
def inferred_carries(
    events: pd.DataFrame,
    *,
    min_dist_m: float = 5.0,
    max_dist_m: float = 65.0,
    max_dt_s: float = 15.0,
) -> pd.DataFrame:
    """Infer ball carries between consecutive same-team, same-player events.

    Includes explicit ``Carry`` rows when present and infers missing carries
    where a player receives/recovers the ball at ``(sx, sy)`` and acts again
    at ``(ex, ey)`` without an intervening opponent touch.
    """
    cols = [
        "team_id",
        "player",
        "period",
        "minute",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
        "dist_m",
        "progress_m",
        "dt_s",
        "is_progressive",
        "is_final_third_entry",
        "is_box_entry",
        "xt_gained",
    ]
    w = _ordered(events)
    if w.empty or len(w) < 2:
        return pd.DataFrame(columns=cols)

    types = w["type"].astype(str).to_numpy()
    outcomes = w.get("outcome", pd.Series("", index=w.index)).astype(str).str.lower().to_numpy()
    teams = w["team_id"].to_numpy()
    players = w["player"].astype(str).to_numpy()
    periods = w["_period"].to_numpy()
    times = w["_t"].to_numpy()
    minutes = pd.to_numeric(w.get("minute", 0), errors="coerce").fillna(0).to_numpy()
    xs = w["x"].to_numpy()
    ys = w["y"].to_numpy()
    exs = w["end_x"].to_numpy()
    eys = w["end_y"].to_numpy()

    rows = []
    # Keep explicit Carry rows if provider supplied them
    explicit_mask = types == "Carry"
    if explicit_mask.any():
        for i in np.flatnonzero(explicit_mask):
            if np.isnan(xs[i]) or np.isnan(exs[i]):
                continue
            dx = (exs[i] - xs[i]) * 1.05
            dy = (eys[i] - ys[i]) * 0.68
            dist = float(np.hypot(dx, dy))
            if dist < min_dist_m:
                continue
            rows.append(
                {
                    "team_id": teams[i],
                    "player": players[i],
                    "period": int(periods[i]),
                    "minute": float(minutes[i]),
                    "start_x": float(xs[i]),
                    "start_y": float(ys[i]),
                    "end_x": float(exs[i]),
                    "end_y": float(eys[i]),
                    "dist_m": dist,
                    "progress_m": float(dx),
                    "dt_s": 1.0,
                }
            )

    # Infer carries from consecutive live events (Pass arrival -> next action, or recovery/touch -> next action)
    n = len(w)
    for i in range(n - 1):
        t_cur = types[i]
        t_nxt = types[i + 1]
        if t_cur in _NON_CARRY_START or t_nxt in _NON_CARRY_START:
            continue
        if periods[i] != periods[i + 1]:
            continue
        dt = float(times[i + 1] - times[i])
        if dt < 0 or dt > max_dt_s:
            continue
        if teams[i] != teams[i + 1]:
            continue

        # Case A: successful Pass by teammate -> receiver acts at (x_{i+1}, y_{i+1})
        if (
            t_cur == "Pass"
            and outcomes[i] == "successful"
            and not np.isnan(exs[i])
            and not np.isnan(eys[i])
        ):
            sx, sy = exs[i], eys[i]
            # Receiver is the player executing the next event
            carrier = players[i + 1]
            if not carrier or carrier == "nan":
                continue
        # Case B: same player had BallRecovery / Interception / Tackle / TakeOn / BallTouch
        elif (
            t_cur in {"BallRecovery", "Interception", "Tackle", "TakeOn", "BallTouch"}
            and players[i] == players[i + 1]
            and players[i]
            and players[i] != "nan"
        ):
            sx, sy = xs[i], ys[i]
            carrier = players[i]
        else:
            continue

        ex, ey = xs[i + 1], ys[i + 1]
        if np.isnan(sx) or np.isnan(sy) or np.isnan(ex) or np.isnan(ey):
            continue
        dx = (ex - sx) * 1.05
        dy = (ey - sy) * 0.68
        dist = float(np.hypot(dx, dy))
        if dist < min_dist_m or dist > max_dist_m:
            continue
        rows.append(
            {
                "team_id": teams[i + 1],
                "player": carrier,
                "period": int(periods[i + 1]),
                "minute": float(minutes[i + 1]),
                "start_x": float(sx),
                "start_y": float(sy),
                "end_x": float(ex),
                "end_y": float(ey),
                "dist_m": dist,
                "progress_m": float(dx),
                "dt_s": dt,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows)
    d_start = np.hypot((100.0 - out["start_x"]) * 1.05, (50.0 - out["start_y"]) * 0.68)
    d_end = np.hypot((100.0 - out["end_x"]) * 1.05, (50.0 - out["end_y"]) * 0.68)
    out["is_progressive"] = ((d_start - d_end) >= 10.0) | (
        (out["start_x"] < 66.7) & (out["end_x"] >= 66.7) & (out["progress_m"] >= 5.0)
    )
    out["is_final_third_entry"] = (out["start_x"] < 66.7) & (out["end_x"] >= 66.7)
    in_box_start = (out["start_x"] >= 83.0) & (out["start_y"].between(21.0, 79.0))
    in_box_end = (out["end_x"] >= 83.0) & (out["end_y"].between(21.0, 79.0))
    out["is_box_entry"] = (~in_box_start) & in_box_end
    xt_s = _xt_at(out["start_x"].to_numpy(), out["start_y"].to_numpy())
    xt_e = _xt_at(out["end_x"].to_numpy(), out["end_y"].to_numpy())
    out["xt_gained"] = np.maximum(xt_e - xt_s, 0.0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Crosses & Cutbacks Atlas
# ─────────────────────────────────────────────────────────────────────────────
def classify_crosses(events: pd.DataFrame) -> pd.DataFrame:
    """Classify every cross/cutback by delivery type, target zone, and shot outcome."""
    cols = [
        "team_id",
        "player",
        "minute",
        "x",
        "y",
        "end_x",
        "end_y",
        "successful",
        "cross_type",
        "target_zone",
        "led_to_shot",
        "shot_xg",
    ]
    w = _ordered(events)
    if w.empty:
        return pd.DataFrame(columns=cols)

    q_all = w.get("qualifier_names", pd.Series("", index=w.index)).fillna("").astype(str)
    is_cross = (
        (_truthy(w["is_cross"]) if "is_cross" in w.columns else np.zeros(len(w), bool))
        | q_all.str.contains("Cross", regex=False, case=False).to_numpy()
        | q_all.str.contains("Cutback", regex=False, case=False).to_numpy()
    )
    idxs = np.flatnonzero(is_cross & (w["type"].astype(str).to_numpy() == "Pass"))
    if len(idxs) == 0:
        return pd.DataFrame(columns=cols)

    types = w["type"].astype(str).to_numpy()
    teams = w["team_id"].to_numpy()
    times = w["_t"].to_numpy()
    periods = w["_period"].to_numpy()
    xgs = pd.to_numeric(w.get("xG", 0.0), errors="coerce").fillna(0.0).to_numpy()
    outcomes = w.get("outcome", pd.Series("", index=w.index)).astype(str).str.lower().to_numpy()

    rows = []
    for i in idxs:
        sx, sy, ex, ey = w.at[i, "x"], w.at[i, "y"], w.at[i, "end_x"], w.at[i, "end_y"]
        if np.isnan(sx) or np.isnan(sy) or np.isnan(ex) or np.isnan(ey):
            continue
        qi = q_all.iat[i]
        ql = qi.lower()
        # Read first: a corner starts on the byline, so it passes the cutback test.
        if "cornertaken" in ql or "freekicktaken" in ql:
            ctype = "Set-Piece"
        elif "cutback" in ql or (sx >= 88.0 and ex < sx - 1.5 and 21.0 <= ey <= 79.0):
            ctype = "Cutback"
        elif sx < 74.0:
            ctype = "Early Cross"
        elif (
            "lowcross" in ql
            or "driven" in ql
            or "chipped" not in ql
            and np.hypot((ex - sx) * 1.05, (ey - sy) * 0.68) < 16.0
        ):
            ctype = "Low / Driven"
        else:
            ctype = "Aerial"

        # Target zone relative to side of origin (near post = same wing side)
        from_left = sy >= 50.0
        if ex >= 94.0 and 36.8 <= ey <= 63.2:
            zone = "6-Yard Central"
        elif ex >= 83.0 and 36.8 <= ey <= 63.2:
            zone = "Penalty Spot"
        elif ex >= 83.0 and ey > 63.2:
            zone = "Near Post" if from_left else "Far Post"
        elif ex >= 83.0 and ey < 36.8:
            zone = "Far Post" if from_left else "Near Post"
        else:
            zone = "Edge / Wide"

        led_shot = False
        shot_xg = 0.0
        for j in range(i + 1, min(len(w), i + 7)):
            if periods[j] != periods[i] or (times[j] - times[i]) > 6.0:
                break
            if teams[j] == teams[i] and types[j] in _SHOT_TYPES:
                led_shot = True
                shot_xg = float(xgs[j])
                break

        rows.append(
            {
                "team_id": teams[i],
                "player": str(w.at[i, "player"]),
                "minute": float(pd.to_numeric(w.at[i, "minute"], errors="coerce") or 0),
                "x": float(sx),
                "y": float(sy),
                "end_x": float(ex),
                "end_y": float(ey),
                "successful": bool(outcomes[i] == "successful"),
                "cross_type": ctype,
                "target_zone": zone,
                "led_to_shot": led_shot,
                "shot_xg": shot_xg,
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Counterpress 5-Second Window
# ─────────────────────────────────────────────────────────────────────────────
def counterpress_windows(events: pd.DataFrame, *, window_s: float = 5.0) -> pd.DataFrame:
    """Link every open-play ball loss to the losing team's immediate response (<=5s).

    A response succeeds when it wins the ball, by the rule of ``ball_won_events``:
    a recovery, an interception or a tackle won. A block or a foul is a response
    and not a regain.
    """
    from football_analysis.metrics.match_metrics import REGAIN_TYPES

    cols = [
        "team_id",
        "minute",
        "loss_x",
        "loss_y",
        "resp_x",
        "resp_y",
        "elapsed_s",
        "response_type",
        "success",
    ]
    w = _ordered(events)
    if w.empty:
        return pd.DataFrame(columns=cols)
    q_all = w.get("qualifier_names", pd.Series("", index=w.index)).fillna("").astype(str)
    types = w["type"].astype(str).to_numpy()
    outcomes = w.get("outcome", pd.Series("", index=w.index)).astype(str).str.lower().to_numpy()
    teams = w["team_id"].to_numpy()
    periods = w["_period"].to_numpy()
    times = w["_t"].to_numpy()
    xs = w["x"].to_numpy()
    ys = w["y"].to_numpy()
    exs = w["end_x"].to_numpy()
    eys = w["end_y"].to_numpy()

    is_set = q_all.str.contains(
        "CornerTaken|FreekickTaken|ThrowIn|GoalKick", regex=True, case=False
    ).to_numpy()
    rows = []
    for i in range(len(w) - 1):
        if is_set[i]:
            continue
        t = types[i]
        is_loss = (
            t in _LOSS_TYPES
            or (t == "Pass" and outcomes[i] != "successful")
            or (t == "TakeOn" and outcomes[i] != "successful")
        )
        if not is_loss:
            continue
        lx = exs[i] if (t == "Pass" and not np.isnan(exs[i])) else xs[i]
        ly = eys[i] if (t == "Pass" and not np.isnan(eys[i])) else ys[i]
        if np.isnan(lx) or np.isnan(ly) or lx < 15.0:
            continue
        # Only track live losses where opponent is still in play (skip out-of-bounds dead balls)
        # A throw-in or goal kick is a pass that says so, not an event type.
        if types[i + 1] == "CornerAwarded" or is_set[i + 1]:
            continue

        losing_team = teams[i]
        found = None
        for j in range(i + 1, min(len(w), i + 14)):
            if periods[j] != periods[i]:
                break
            dt = float(times[j] - times[i])
            if dt > window_s:
                break
            # The side that fouled is the one whose foul reads unsuccessful.
            fouled = types[j] == "Foul" and outcomes[j] != "successful"
            if types[j] in _NON_CARRY_START and not fouled:
                continue
            if teams[j] == losing_team and (types[j] in _DEF_TYPES or fouled):
                rx = xs[j]
                ry = ys[j]
                if np.isnan(rx) or np.isnan(ry):
                    continue
                ok = types[j] in REGAIN_TYPES and (
                    types[j] != "Tackle" or outcomes[j] == "successful"
                )
                found = (rx, ry, dt, types[j], bool(ok))
                break
        if found is None:
            rows.append(
                {
                    "team_id": losing_team,
                    "minute": float(pd.to_numeric(w.at[i, "minute"], errors="coerce") or 0),
                    "loss_x": float(lx),
                    "loss_y": float(ly),
                    "resp_x": float("nan"),
                    "resp_y": float("nan"),
                    "elapsed_s": float("nan"),
                    "response_type": "None",
                    "success": False,
                }
            )
        else:
            rx, ry, dt, rt, ok = found
            rows.append(
                {
                    "team_id": losing_team,
                    "minute": float(pd.to_numeric(w.at[i, "minute"], errors="coerce") or 0),
                    "loss_x": float(lx),
                    "loss_y": float(ly),
                    "resp_x": float(rx),
                    "resp_y": float(ry),
                    "elapsed_s": dt,
                    "response_type": rt,
                    "success": ok,
                }
            )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Build-up Speed, Directness & Phase Classification
# ─────────────────────────────────────────────────────────────────────────────
def buildup_sequences(events: pd.DataFrame) -> pd.DataFrame:
    """Summarize each possession sequence by speed (m/s), directness, origin & outcome."""
    from football_analysis.metrics.match_metrics import MARKER_TYPES

    cols = [
        "team_id",
        "origin",
        "phase",
        "outcome",
        "passes",
        "duration_s",
        "progress_m",
        "speed_mps",
        "directness",
        "shot",
        "xg",
    ]
    w = _ordered(events)
    if not w.empty:
        # Cards and substitutions sit at (0, 0) and are nobody's touch.
        w = w[~w["type"].astype(str).isin(MARKER_TYPES)].reset_index(drop=True)
    if w.empty:
        return pd.DataFrame(columns=cols)
    q_all = w.get("qualifier_names", pd.Series("", index=w.index)).fillna("").astype(str).to_numpy()
    types = w["type"].astype(str).to_numpy()
    teams = w["team_id"].to_numpy()
    periods = w["_period"].to_numpy()
    times = w["_t"].to_numpy()
    xs = w["x"].to_numpy()
    exs = w["end_x"].to_numpy()
    xgs = pd.to_numeric(w.get("xG", 0.0), errors="coerce").fillna(0.0).to_numpy()

    seq_ids = np.zeros(len(w), dtype=int)
    cur = 0
    for i in range(1, len(w)):
        gap = times[i] - times[i - 1]
        is_restart = any(
            tok in q_all[i]
            for tok in ("CornerTaken", "FreekickTaken", "GoalKick", "ThrowIn", "Penalty")
        )
        if periods[i] != periods[i - 1] or teams[i] != teams[i - 1] or gap > 14.0 or is_restart:
            cur += 1
        seq_ids[i] = cur
    w["_seq"] = seq_ids

    rows = []
    for _sid, grp in w.groupby("_seq", sort=False):
        g_types = grp["type"].astype(str)
        n_passes = int((g_types == "Pass").sum())
        has_shot = bool(g_types.isin(_SHOT_TYPES).any())
        if n_passes < 2 and not has_shot:
            continue
        t0, t1 = float(grp["_t"].iloc[0]), float(grp["_t"].iloc[-1])
        dur = max(t1 - t0, 1.0)
        sx = float(np.nan_to_num(grp["x"].iloc[0], nan=50.0))
        end_candidates = grp["end_x"].dropna()
        ex = (
            float(end_candidates.iloc[-1])
            if len(end_candidates)
            else float(np.nan_to_num(grp["x"].iloc[-1], nan=sx))
        )
        prog_m = max((ex - sx) * 1.05, 0.0)
        speed = float(np.clip(prog_m / dur, 0.0, 12.0))
        direct = float(prog_m / max(n_passes, 1))
        xg = (
            float(pd.to_numeric(grp.get("xG", 0.0), errors="coerce").fillna(0.0).sum())
            if has_shot
            else 0.0
        )

        q0 = str(grp.get("qualifier_names", pd.Series("", index=grp.index)).iloc[0] or "")
        t_first = str(g_types.iloc[0])
        if any(k in q0 for k in ("CornerTaken", "FreekickTaken", "IndirectFreekickTaken")):
            origin = "Set Piece"
        elif t_first in _REGAIN_TYPES and sx >= 55.0:
            origin = "High Regain"
        elif sx >= 35.0:
            origin = "Mid Block"
        else:
            origin = "Own Third"

        if origin == "Set Piece":
            phase = "Set Piece"
        elif speed >= 2.2 and n_passes <= 5 and prog_m >= 22.0:
            phase = "Fast Counter"
        elif direct >= 10.0 and n_passes <= 4:
            phase = "Direct"
        elif n_passes >= 5:
            phase = "Slow Build-up"
        else:
            phase = "Short Attack"

        if has_shot:
            outcome = "Shot / Goal" if bool((g_types == "Goal").any()) else "Shot"
        elif ex >= 83.0:
            outcome = "Box Entry"
        elif ex >= 66.7:
            outcome = "Final Third"
        else:
            outcome = "Turnover / Stop"

        rows.append(
            {
                "team_id": grp["team_id"].iloc[0],
                "origin": origin,
                "phase": phase,
                "outcome": outcome,
                "passes": n_passes,
                "duration_s": dur,
                "progress_m": prog_m,
                "speed_mps": speed,
                "directness": direct,
                "shot": has_shot,
                "xg": xg,
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Set-Piece Routine Map
# ─────────────────────────────────────────────────────────────────────────────
def set_piece_routines(events: pd.DataFrame) -> pd.DataFrame:
    """Classify corners and attacking free kicks by routine type, zone & contacts."""
    cols = [
        "team_id",
        "player",
        "minute",
        "kind",
        "routine",
        "zone",
        "x",
        "y",
        "end_x",
        "end_y",
        "first_contact_won",
        "led_to_shot",
        "xg",
    ]
    w = _ordered(events)
    if w.empty:
        return pd.DataFrame(columns=cols)
    q_all = w.get("qualifier_names", pd.Series("", index=w.index)).fillna("").astype(str)
    types = w["type"].astype(str).to_numpy()
    teams = w["team_id"].to_numpy()
    times = w["_t"].to_numpy()
    periods = w["_period"].to_numpy()
    outcomes = w.get("outcome", pd.Series("", index=w.index)).astype(str).str.lower().to_numpy()
    xgs = pd.to_numeric(w.get("xG", 0.0), errors="coerce").fillna(0.0).to_numpy()

    is_corner = q_all.str.contains("CornerTaken", regex=False, case=False).to_numpy()
    is_fk = q_all.str.contains(
        "FreekickTaken|IndirectFreekickTaken", regex=True, case=False
    ).to_numpy()
    idxs = np.flatnonzero((is_corner | is_fk) & (types == "Pass"))
    rows = []
    for i in idxs:
        sx, sy, ex, ey = w.at[i, "x"], w.at[i, "y"], w.at[i, "end_x"], w.at[i, "end_y"]
        if np.isnan(sx) or np.isnan(sy) or np.isnan(ex) or np.isnan(ey):
            continue
        if not is_corner[i] and sx < 50.0:
            continue  # only attacking-half free kicks
        qi = q_all.iat[i].lower()
        dist = float(np.hypot((ex - sx) * 1.05, (ey - sy) * 0.68))
        kind = "Corner" if is_corner[i] else "Free Kick"
        if dist < 14.0:
            routine = "Short"
        elif "inswinger" in qi:
            routine = "In-swinger"
        elif "outswinger" in qi:
            routine = "Out-swinger"
        elif is_corner[i]:
            # Heuristic when swing qualifier is omitted
            routine = "In-swinger" if (ex >= 91.0 and 38.0 <= ey <= 62.0) else "Out-swinger"
        else:
            routine = "Delivered FK"

        from_left = sy >= 50.0
        if ex >= 94.0 and 36.8 <= ey <= 63.2:
            zone = "6-Yard"
        elif ex >= 83.0 and ey > 63.2:
            zone = "Near Post" if from_left else "Far Post"
        elif ex >= 83.0 and ey < 36.8:
            zone = "Far Post" if from_left else "Near Post"
        elif ex >= 83.0:
            zone = "Penalty Spot"
        else:
            zone = "Short / Edge"

        first_won = bool(outcomes[i] == "successful")
        led_shot = False
        shot_xg = 0.0
        for j in range(i + 1, min(len(w), i + 8)):
            if periods[j] != periods[i] or (times[j] - times[i]) > 10.0:
                break
            if teams[j] == teams[i] and types[j] in _SHOT_TYPES:
                led_shot = True
                shot_xg = float(xgs[j])
                break
        rows.append(
            {
                "team_id": teams[i],
                "player": str(w.at[i, "player"]),
                "minute": float(pd.to_numeric(w.at[i, "minute"], errors="coerce") or 0),
                "kind": kind,
                "routine": routine,
                "zone": zone,
                "x": float(sx),
                "y": float(sy),
                "end_x": float(ex),
                "end_y": float(ey),
                "first_contact_won": first_won,
                "led_to_shot": led_shot,
                "xg": shot_xg,
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Goalkeeper Distribution & Sweeper Footprint
# ─────────────────────────────────────────────────────────────────────────────
def gk_actions_profile(events: pd.DataFrame, players: pd.DataFrame, team_id: Any) -> dict:
    """Return goalkeeper action coordinates, average distance, and pass splits."""
    w = _ordered(events)
    if w.empty:
        return {
            "keeper": "",
            "actions": pd.DataFrame(),
            "passes": pd.DataFrame(),
            "avg_dist_m": np.nan,
            "dist_counts": {},
        }
    team_ev = w[w["team_id"] == team_id]
    keeper = ""
    if players is not None and not players.empty and "role" in players.columns:
        cand = players[
            (players["team_id"] == team_id)
            & (players["role"].astype(str).str.lower().str.contains("goalkeeper|gk"))
        ]
        if not cand.empty:
            keeper = str(cand.sort_values("minutes", ascending=False).iloc[0]["player"])
    if not keeper:
        ks = team_ev[
            team_ev["type"]
            .astype(str)
            .isin({"Save", "KeeperPickup", "KeeperSweeper", "Claim", "Punch"})
        ]
        if not ks.empty:
            keeper = str(ks["player"].mode().iloc[0])
    if not keeper:
        return {
            "keeper": "",
            "actions": pd.DataFrame(),
            "passes": pd.DataFrame(),
            "avg_dist_m": np.nan,
            "dist_counts": {},
        }

    k_ev = team_ev[team_ev["player"].astype(str) == keeper].copy()
    act_types = {"KeeperSweeper", "Claim", "Punch", "KeeperPickup", "Save"}
    actions = k_ev[k_ev["type"].astype(str).isin(act_types)].copy()
    if not actions.empty:
        actions["dist_from_goal_m"] = np.hypot(
            actions["x"].fillna(0) * 1.05, (actions["y"].fillna(50) - 50) * 0.68
        )
        avg_dist = float(actions["dist_from_goal_m"].mean())
        sweep_dist = (
            float(
                actions.loc[
                    actions["type"].isin({"KeeperSweeper", "Claim", "Punch"}), "dist_from_goal_m"
                ].mean()
            )
            if actions["type"].isin({"KeeperSweeper", "Claim", "Punch"}).any()
            else avg_dist
        )
    else:
        avg_dist = np.nan
        sweep_dist = np.nan

    from football_analysis.metrics.xpass import score_passes

    k_passes = score_passes(k_ev)
    if not k_passes.empty:
        k_passes["bucket"] = np.where(
            k_passes["dist_m"] < 25.0,
            "Short (<25m)",
            np.where(k_passes["dist_m"] < 45.0, "Medium (25–45m)", "Long (45m+)"),
        )
        dist_counts = (
            k_passes.groupby("bucket")
            .agg(
                att=("actual", "size"),
                cmp=("actual", "sum"),
                xpass_sum=("xpass", "sum"),
            )
            .to_dict(orient="index")
        )
    else:
        dist_counts = {}
    return {
        "keeper": keeper,
        "actions": actions,
        "passes": k_passes,
        "avg_dist_m": avg_dist,
        "sweep_dist_m": sweep_dist,
        "dist_counts": dist_counts,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. Season Role Pool (from output/match_history.db)
# ─────────────────────────────────────────────────────────────────────────────
def _role_group_simple(raw_role: Any) -> str:
    txt = str(raw_role or "").strip().lower()
    if not txt or txt in ("nan", "sub", "none"):
        return "Unknown"
    if txt in ("gk",) or any(k in txt for k in ("gk", "goal")):
        return "Goalkeeper"
    if txt in ("dc", "dl", "dr", "cb", "lb", "rb", "lwb", "rwb", "dml", "dmr") or any(
        k in txt for k in ("cb", "lb", "rb", "lwb", "rwb", "def", "back", "wb")
    ):
        return "Defender"
    if txt in ("fw", "fwr", "fwl", "st", "cf", "lw", "rw", "amr", "aml") or any(
        k in txt for k in ("fw", "st", "cf", "lw", "rw", "att", "forw", "striker", "wing")
    ):
        return "Forward"
    if txt in ("dm", "dmc", "mc", "cm", "mr", "ml", "am", "amc", "lm", "rm") or any(
        k in txt for k in ("dm", "cm", "am", "lm", "rm", "mid")
    ):
        return "Midfielder"
    return "Unknown"


@lru_cache(maxsize=16)
def _load_season_pool_cached(db_path: str, mtime: float, competition: str | None) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        if competition:
            rows = conn.execute(
                """
                SELECT p.player, p.team, m.competition, m.season, p.metrics
                FROM player_match_stats p
                JOIN matches m ON m.match_id = p.match_id
                WHERE lower(m.competition) = lower(?)
                """,
                (competition,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT p.player, p.team, m.competition, m.season, p.metrics
                FROM player_match_stats p
                JOIN matches m ON m.match_id = p.match_id
                """
            ).fetchall()
    finally:
        conn.close()
    if not rows:
        return pd.DataFrame()
    keep = (
        "role",
        "minutes",
        "xG",
        "xA",
        "xG_xA",
        "xGChain",
        "xGBuildup",
        "xA_per_100_passes",
        "progressive_pass_pct",
        "progression_metres",
        "line_breaking_passes",
        "padj_defensive_actions",
        "aerials_won",
        "defensive_height",
        "box_entries",
        "final_third_receptions",
        "xT_per_100_touches",
        "positive_xT",
        "pass_pct",
        "completed_passes",
        "saves",
        "claims",
        "sweeps",
        "goals_prevented",
    )
    records = []
    for player, team, comp, season, blob in rows:
        try:
            m = json.loads(blob)
        except Exception:
            continue
        rec = {"player": player, "team": team, "competition": comp, "season": season}
        for k in keep:
            rec[k] = m.get(k, np.nan)
        rec["role_group"] = _role_group_simple(m.get("role"))
        records.append(rec)
    df = pd.DataFrame(records)
    if df.empty:
        return df
    for k in keep:
        if k != "role":
            df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def season_role_pool(
    role_group: str,
    *,
    competition: str | None = None,
    min_minutes: float = 30.0,
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """Return all stored 30+ min appearances sharing ``role_group`` (league-first fallback)."""
    path = Path(db_path or DEFAULT_DB)
    if not path.is_file():
        return pd.DataFrame()
    try:
        mtime = path.stat().st_mtime
        if competition:
            df = _load_season_pool_cached(str(path), mtime, competition)
            sub = df[(df["role_group"] == role_group) & (df["minutes"] >= min_minutes)]
            if len(sub) >= 60:
                return sub.copy()
        df_all = _load_season_pool_cached(str(path), mtime, None)
        return df_all[
            (df_all["role_group"] == role_group) & (df_all["minutes"] >= min_minutes)
        ].copy()
    except Exception:
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# 8. Specific Role Label & Automatic Style Tags for Player Dossier
# ─────────────────────────────────────────────────────────────────────────────
def infer_specific_role(role_group: str, avg_x: float, avg_y: float) -> str:
    """Give a richer tactical label than Defender/Midfielder/Forward."""
    if role_group == "Goalkeeper":
        return "Sweeper Keeper" if (np.isfinite(avg_x) and avg_x >= 16.0) else "Goalkeeper"
    if not (np.isfinite(avg_x) and np.isfinite(avg_y)):
        return role_group
    side = "Left" if avg_y >= 62.0 else ("Right" if avg_y <= 38.0 else "Central")
    half = (
        "Left Half-Space"
        if 56.0 <= avg_y < 68.0
        else ("Right Half-Space" if 32.0 < avg_y <= 44.0 else side)
    )
    if role_group == "Defender":
        if side in ("Left", "Right"):
            return f"{side} Wing-Back" if avg_x >= 50.0 else f"{side} Full-Back"
        return "High-Line CB" if avg_x >= 44.0 else "Centre-Back"
    if role_group == "Midfielder":
        if avg_x >= 60.0:
            return f"{half} #10"
        if avg_x <= 46.0:
            return "Deep-Lying #6"
        return f"{half} #8"
    if role_group == "Forward":
        if side in ("Left", "Right"):
            return f"{side} Winger"
        return "Pressing #9" if avg_x < 68.0 else "Striker #9"
    return role_group


def player_style_tags(row: dict, xpass_row: dict | None = None, carry_m: float = 0.0) -> list[str]:
    """Return up to 3 honest, data-backed style badges for a player's Dossier header."""
    tags: list[tuple[float, str]] = []
    lb = float(row.get("line_breaking_passes", 0) or 0)
    if lb >= 3:
        tags.append((lb / 3.0, "Line-Breaker"))
    if carry_m >= 55.0:
        tags.append((carry_m / 55.0, "Ball Carrier"))
    if xpass_row:
        d = float(xpass_row.get("xpass_delta_pct", 0) or 0)
        diff = float(xpass_row.get("avg_difficulty", 0) or 0)
        if d >= 5.0 and xpass_row.get("passes", 0) >= 12:
            tags.append((d / 5.0, "Press-Resistant"))
        if diff >= 0.25 and float(xpass_row.get("xt_gained", 0) or 0) >= 0.08:
            tags.append((diff / 0.25, "High Risk/Reward"))
    be = float(row.get("box_entries", 0) or 0)
    if be >= 3:
        tags.append((be / 3.0, "Box Threat"))
    padj = float(row.get("padj_defensive_actions", 0) or 0)
    if padj >= 16.0:
        tags.append((padj / 16.0, "Pressing Engine"))
    aer = float(row.get("aerials_won", 0) or 0)
    if aer >= 4:
        tags.append((aer / 4.0, "Aerial Anchor"))
    xg_xa = float(row.get("xG_xA", 0) or 0)
    if xg_xa >= 0.45:
        tags.append((xg_xa / 0.45, "Final-Third Hub"))
    tags.sort(reverse=True)
    return [t for _s, t in tags[:3]]
