"""The facts record: every per-match number, computed once, written to facts.json.

Boards, the article, the poster and the PDF each used to compute the numbers
they print. Where two of them reached for different functions the same fact
came out two ways ("won the ball" 61 on one page, 78 on another). This module
is the first step toward one record every artefact reads: it takes no number
from anywhere but the existing single-definition functions, keeps them at full
precision, and persists them beside the frames they came from. The metric
registry's ``format`` says how a printer rounds each one.

The article, the posters and the boards read their match numbers from it.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_analysis.metrics.build_id import build_id
from football_analysis.metrics.metric_registry import METRIC_VERSION
from football_analysis.metrics.prepare import MatchFrames

SCHEMA = 1
FACTS_NAME = "facts.json"
_FINGERPRINT_COLUMNS = ("event_id", "minute", "second", "team_id", "type", "outcome", "x", "y")


# What a revision by the provider can also change. Kept apart from the columns
# above, because every facts.json already written holds the hash of those.
_DETAIL_COLUMNS = ("end_x", "end_y", "player_id", "is_own_goal", "period_code", "qualifier_names")


def events_sha1(events: pd.DataFrame, columns: tuple[str, ...] = _FINGERPRINT_COLUMNS) -> str:
    """A fingerprint of the raw events (the one events_fingerprint.json also uses)."""
    key = [c for c in columns if c in events.columns]
    return hashlib.sha1(
        pd.util.hash_pandas_object(events[key].astype(str), index=False).values.tobytes()
    ).hexdigest()


def events_record(events: pd.DataFrame) -> dict[str, Any]:
    """What events_fingerprint.json holds, to tell the next build the events changed."""
    return {
        "rows": int(len(events)),
        "sha1": events_sha1(events),
        "detail": events_sha1(events, _DETAIL_COLUMNS),
    }


def code_version() -> str | None:
    """Short hash of the checkout's git HEAD, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except Exception:
        return None
    return out or None


def _plain(value: Any) -> Any:
    """JSON-safe: numpy scalars to Python, NaN/inf to None. No rounding."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _cell(row: pd.Series | None, column: str, cast=float) -> Any:
    if row is None or column not in row.index:
        return None
    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
    return cast(value) if pd.notna(value) else None


def _side_facts(
    side: str,
    team_id: Any,
    opp_id: Any,
    frames: MatchFrames,
    advanced: dict,
    observed: pd.DataFrame,
) -> dict[str, Any]:
    from football_analysis.metrics.match_insights import stage_counts
    from football_analysis.metrics.match_metrics import (
        ball_won_events,
        corners_taken,
        dead_ball_totals,
        defensive_height_m,
        positive_pass_xt,
        set_piece_breakdown,
    )
    from football_analysis.reports.match_report import calculate_ppda

    events, info = frames.events, frames.match_info
    name = str(info.get(f"{side}_name") or "")
    rows = frames.xg[frames.xg["team"].astype(str).str.lower().eq(name.lower())]
    row = rows.iloc[0] if len(rows) else None
    adv = advanced[side]
    dead = dead_ball_totals(events, team_id, include_penalties=False)
    stages = (
        stage_counts(observed, team_id) if len(observed) else [0, 0, 0, 0, 0]
    )  # possessions, final third, box, shot, on target

    return {
        # xg.csv: the package's published chance-quality and shot counts.
        "xg": _cell(row, "xG"),
        "xgot": _cell(row, "xGoT"),
        "shots": _cell(row, "shots", int),
        "on_target": _cell(row, "on_target", int),
        "goals": _cell(row, "goals", int),
        "big_chances": _cell(row, "big_chances", int),
        # team_advanced_metrics: the one team-level calculation.
        "box_entries": adv["box_entries"],
        "box_entries_to_shot": adv["box_entries_to_shot"],
        "high_regains": adv["high_regains"],
        "high_regains_to_shot": adv["high_regain_shots"],
        "high_regain_xg": adv["high_regain_xG"],
        "ppda": calculate_ppda(events, team_id, opp_id)["ppda"],
        "possession_share": adv["possession_share"],
        "field_tilt": adv["field_tilt"],
        "final_third_entries": adv["final_third_entries"],
        "possession_regains": adv["possession_regains"],
        # ball-winning: one event set, one height.
        "ball_winning_actions": len(ball_won_events(events, team_id)),
        "ball_winning_height_m": defensive_height_m(events, team_id, kind="won"),
        # dead balls: corners + free kicks; penalties beside, never inside.
        "dead_ball_xg": dead["xG"],
        "dead_ball_goals": dead["goals"],
        "dead_ball_shots": dead["shots"],
        "penalty_xg": set_piece_breakdown(events, team_id)["penalty"]["xG"],
        "corners_taken": corners_taken(events, team_id),
        "xt_net_sequence": _cell(row, "xT"),
        "xt_positive_pass": positive_pass_xt(events, team_id),
        "progressive_passes": adv["progressive_passes"],
        "line_breaking_completed": adv["line_breaking_completed"],
        "line_breaking_attempted": adv["line_breaking_passes"],
        # the possession funnel, stage for stage as the board and article print it.
        "funnel_possessions": stages[0],
        "funnel_final_third": stages[1],
        "funnel_box": stages[2],
        "funnel_shot": stages[3],
        "funnel_on_target": stages[4],
    }


def _player_facts(frames: MatchFrames) -> dict[str, dict[str, Any]]:
    from football_analysis.metrics.match_insights import player_observations
    from football_analysis.metrics.vaep import player_vaep

    events, players = frames.events, frames.players
    out: dict[str, dict[str, Any]] = {}
    try:
        observed = player_observations(events, players)
    except Exception:
        observed = pd.DataFrame()
    for _, row in observed.iterrows():
        out[str(row["player"])] = {
            "team_id": row["team_id"],
            "vaep": None,
            "minutes": row.get("minutes"),
            "xG": row.get("xG"),
            "xA": row.get("xA"),
        }
    for _, row in player_vaep(events, players).iterrows():
        entry = out.setdefault(
            str(row["player"]),
            {
                "team_id": row["team_id"],
                "vaep": None,
                "minutes": row["minutes"],
                "xG": None,
                "xA": None,
            },
        )
        entry["vaep"] = row["vaep"]  # full precision: every page rounds once, when it prints
    return out


def build_facts(frames: MatchFrames) -> dict:
    """Every per-match fact, at full precision, from the single-definition functions."""
    from football_analysis.metrics.match_insights import possession_observations
    from football_analysis.metrics.match_metrics import team_advanced_metrics

    events, info = frames.events, frames.match_info
    advanced = team_advanced_metrics(events, info)
    _actions, observed = possession_observations(events)
    ids = {"home": info.get("home_id"), "away": info.get("away_id")}
    sides = {
        side: _side_facts(
            side, ids[side], ids["away" if side == "home" else "home"], frames, advanced, observed
        )
        for side in ("home", "away")
    }
    meta = {
        "events_sha1": events_sha1(events),
        "metric_version": METRIC_VERSION,
        "code_version": code_version(),
        "build": build_id(),
        "home": {"id": info.get("home_id"), "name": info.get("home_name")},
        "away": {"id": info.get("away_id"), "name": info.get("away_name")},
        "score": info.get("score"),
        "date": info.get("date"),
    }
    return _plain(
        {"schema": SCHEMA, "meta": meta, "sides": sides, "players": _player_facts(frames)}
    )


def write_facts(frames: MatchFrames, out_dir: Path | str) -> Path:
    """Write facts.json (UTF-8, indent 1, stable key order) into ``out_dir``."""
    path = Path(out_dir) / FACTS_NAME
    path.write_text(
        json.dumps(build_facts(frames), indent=1, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def load_facts(folder: Path | str) -> dict | None:
    """The folder's facts.json, or None when it has none (an older package)."""
    path = Path(folder) / FACTS_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
