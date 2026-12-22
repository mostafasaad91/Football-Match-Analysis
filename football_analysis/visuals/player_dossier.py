"""The Player Dossier — next-generation editorial player card (dark AMOLED).

Replaces the cramped legacy pizza + 15-row table with a cohesive 16×10 layout
where no metric is duplicated:
- Header: crest/accent bar, name, specific inferred role (e.g. Left Half-Space #8),
  up to 3 style tags, Hero Delta Strip (VAEP +att/+def, xPass Δ, xG+xA or
  Goals Prevented, Minutes).
- Left column:
  ① Action Clock (6 × 15-min radial wedges: touches + VAEP tint ring)
  ② Risk vs. Reward Pass Scatter (1−xPass vs +xT, peers faint, player highlighted)
- Center column:
  ③ Dual-Layer Tactical Canvas (105×68 pitch: touch KDE + progressive/line-break
     passes + inferred carries + xG-sized shots + defensive diamonds)
  ④ Season Beeswarm Strip (6 role-specific rows over the REAL Season Role Pool
     from ``output/match_history.db``, 30+ min appearances)
- Right column:
  ⑤ Mini Phase Flow (compact Sankey: Origin → Role Action → Outcome)
  ⑥ Top 3 Decisive Moments (VAEP-ranked)
  ⑦ Compact Stat Footer (raw match totals with denominators, zero repetition)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Wedge
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from football_analysis.metrics import advanced_events as ae
from football_analysis.metrics import xpass as xp
from football_analysis.metrics.frame_values import short_name
from football_analysis.metrics.match_insights import flags, numeric
from football_analysis.metrics.match_metrics import progressive_pass_mask, touch_mask
from football_analysis.metrics.player_advanced import _DEFENSIVE_TYPES
from football_analysis.visuals import visualization_components as vc
from football_analysis.visuals.typography import display

# 6 role-specific Season Beeswarm metrics (distinct from Hero Strip)
BEESWARM_METRICS: dict[str, list[tuple[str, str, str]]] = {
    "Defender": [
        ("padj_defensive_actions", "pAdj Def. Actions", "{:.1f}"),
        ("progression_metres", "Prog. Metres", "{:.0f}m"),
        ("line_breaking_passes", "Line-Break Passes", "{:.0f}"),
        ("aerials_won", "Aerials Won", "{:.0f}"),
        ("defensive_height", "Defensive Height", "{:.0f}m"),
        ("xGChain", "xGChain", "{:.2f}"),
    ],
    "Midfielder": [
        ("progression_metres", "Prog. Metres", "{:.0f}m"),
        ("line_breaking_passes", "Line-Break Passes", "{:.0f}"),
        ("padj_defensive_actions", "pAdj Def. Actions", "{:.1f}"),
        ("xA_per_100_passes", "xA / 100 Passes", "{:.2f}"),
        ("progressive_pass_pct", "Prog. Pass %", "{:.0f}%"),
        ("xGChain", "xGChain", "{:.2f}"),
    ],
    "Forward": [
        ("box_entries", "Box Entries", "{:.0f}"),
        ("final_third_receptions", "Final-3rd Recep.", "{:.0f}"),
        ("xGChain", "xGChain", "{:.2f}"),
        ("xT_per_100_touches", "xT / 100 Touches", "{:.1f}"),
        ("progression_metres", "Prog. Metres", "{:.0f}m"),
        ("padj_defensive_actions", "pAdj Def. Actions", "{:.1f}"),
    ],
    "Goalkeeper": [
        ("saves", "Saves", "{:.0f}"),
        ("claims", "Claims", "{:.0f}"),
        ("sweeps", "Sweeps", "{:.0f}"),
        ("completed_passes", "Completed Passes", "{:.0f}"),
        ("pass_pct", "Pass %", "{:.0f}%"),
        ("progression_metres", "Prog. Metres", "{:.0f}m"),
    ],
}
BEESWARM_METRICS["Unknown"] = BEESWARM_METRICS["Midfielder"]

# Compact Stat Footer (raw match totals with denominators, zero overlap with Hero or Beeswarm)
FOOTER_STATS: dict[str, list[tuple[str, str]]] = {
    "Defender": [
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Tackles Won", "tackles_won"),
        ("Interceptions", "interceptions"),
        ("Recoveries", "recoveries"),
        ("Aerials", "_aerials"),
        ("Clearances", "clearances"),
        ("Dispossessed", "dispossessed"),
        ("Shots", "shots"),
        ("Inferred Carries", "_carry_cnt"),
    ],
    "Midfielder": [
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Take-ons", "_takeons"),
        ("Tackles Won", "tackles_won"),
        ("Interceptions", "interceptions"),
        ("Recoveries", "recoveries"),
        ("Box Entries", "box_entries"),
        ("Final-3rd Recep.", "final_third_receptions"),
        ("Shots", "shots"),
        ("Carry Metres", "_carry_m"),
    ],
    "Forward": [
        ("Goals", "goals"),
        ("Shots", "shots"),
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Take-ons", "_takeons"),
        ("Aerials", "_aerials"),
        ("Recoveries", "recoveries"),
        ("Dispossessed", "dispossessed"),
        ("xGBuildup", "xGBuildup"),
        ("Carry Metres", "_carry_m"),
    ],
    "Goalkeeper": [
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Goals Prevented", "goals_prevented"),
        ("Clearances", "clearances"),
        ("Recoveries", "recoveries"),
        ("Long Passes", "_gk_long"),
        ("Line-Breaks", "line_breaking_passes"),
        ("Positive xT", "positive_xT"),
        ("xGBuildup", "xGBuildup"),
        ("Errors", "errors"),
    ],
}
FOOTER_STATS["Unknown"] = FOOTER_STATS["Midfielder"]


def _fmt_num(val: Any, fmt: str = "{:.0f}") -> str:
    try:
        v = float(val)
        if not np.isfinite(v):
            return "—"
        return fmt.format(v)
    except Exception:
        return "—"


def _paired_val(row: Any, key: str, carry_cnt: int, carry_m: float, gk_long_str: str) -> str:
    if key == "_carry_cnt":
        return str(carry_cnt)
    if key == "_carry_m":
        return f"{carry_m:.0f}m"
    if key == "_gk_long":
        return gk_long_str
    if key == "_passes_pct":
        att = pd.to_numeric(pd.Series([row.get("passes", np.nan)]), errors="coerce").iloc[0]
        cmp_ = pd.to_numeric(
            pd.Series([row.get("completed_passes", np.nan)]), errors="coerce"
        ).iloc[0]
        if pd.isna(att):
            return "—"
        att_i = int(round(att))
        if not att_i or pd.isna(cmp_):
            return f"{att_i}"
        return f"{int(round(cmp_))}/{att_i} ({100 * cmp_ / att_i:.0f}%)"
    if key in ("_takeons", "_aerials"):
        wk, tk = ("takeons_won", "takeons") if key == "_takeons" else ("aerials_won", "aerials")
        w = pd.to_numeric(pd.Series([row.get(wk, np.nan)]), errors="coerce").iloc[0]
        t = pd.to_numeric(pd.Series([row.get(tk, np.nan)]), errors="coerce").iloc[0]
        if pd.isna(w):
            return "—"
        return (
            f"{int(round(w))}"
            if pd.isna(t) or not int(round(t))
            else f"{int(round(w))} of {int(round(t))}"
        )
    if key in ("goals_prevented",):
        v = pd.to_numeric(pd.Series([row.get(key, np.nan)]), errors="coerce").iloc[0]
        return "—" if pd.isna(v) else f"{float(v):+.2f}".replace("-", "−")
    if key in ("positive_xT", "xGBuildup", "xGChain", "xG", "xA"):
        return _fmt_num(row.get(key, np.nan), "{:.2f}")
    return _fmt_num(row.get(key, np.nan), "{:.0f}")


def _action_clock(
    ax, p_ev: pd.DataFrame, p_vaep: pd.DataFrame, pal: dict[str, Any], team_col: str
) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.42, 1.42)
    ax.axis("off")

    mins = pd.to_numeric(p_ev.get("minute", 0), errors="coerce").fillna(0.0).to_numpy()
    bins = [
        (0, 15, "0–15'"),
        (15, 30, "15–30'"),
        (30, 45, "30–45'"),
        (45, 60, "45–60'"),
        (60, 75, "60–75'"),
        (75, 130, "75–90+'"),
    ]
    t_counts = []
    v_sums = []
    v_mins = (
        pd.to_numeric(p_vaep["minute"], errors="coerce").fillna(0.0).to_numpy()
        if not p_vaep.empty
        else np.array([])
    )
    v_vals = p_vaep["vaep"].to_numpy() if not p_vaep.empty else np.array([])
    v_pc = (
        p_vaep["period_code"].astype(str).str.lower().to_numpy()
        if (not p_vaep.empty and "period_code" in p_vaep.columns)
        else None
    )

    for lo, hi, _lbl in bins:
        if lo == 30:
            # include 45' first-half stoppage time in 30-45'
            mask = (mins >= lo) & (mins < 45.01)
            vm = (v_mins >= lo) & (v_mins < 45.01) if len(v_mins) else None
            if "period_code" in p_ev.columns:
                pc = p_ev["period_code"].astype(str).str.lower().to_numpy()
                mask = ((mins >= lo) & (mins < 45.0)) | ((mins >= 45.0) & (pc == "1h"))
            if v_pc is not None:
                vm = ((v_mins >= lo) & (v_mins < 45.0)) | ((v_mins >= 45.0) & (v_pc == "1h"))
        elif lo == 45:
            if "period_code" in p_ev.columns:
                pc = p_ev["period_code"].astype(str).str.lower().to_numpy()
                mask = (mins >= 45.0) & (mins < 60.0) & (pc != "1h")
            else:
                mask = (mins >= 45.0) & (mins < 60.0)
            if v_pc is not None:
                vm = (v_mins >= 45.0) & (v_mins < 60.0) & (v_pc != "1h")
            elif len(v_mins):
                vm = (v_mins >= 45.0) & (v_mins < 60.0)
            else:
                vm = None
        else:
            mask = (mins >= lo) & (mins < hi)
            vm = (v_mins >= lo) & (v_mins < hi) if len(v_mins) else None
        t_counts.append(int(mask.sum()))
        if vm is not None:
            v_sums.append(float(v_vals[vm].sum()))
        else:
            v_sums.append(0.0)

    peak = max(t_counts + [1])
    inner, outer = 0.28, 1.0
    for i, ((_lo, _hi, lbl), cnt, vs) in enumerate(zip(bins, t_counts, v_sums)):
        # clockwise starting at 12 o'clock
        t2 = 90 - i * 60
        t1 = t2 - 56
        # Track
        ax.add_patch(
            Wedge(
                (0, 0),
                outer,
                t1,
                t2,
                width=outer - inner,
                facecolor=pal["panel"],
                edgecolor=pal["grid"],
                lw=0.8,
                zorder=1,
            )
        )
        if cnt > 0:
            r = inner + (outer - inner) * (0.20 + 0.80 * cnt / peak)
            ax.add_patch(
                Wedge(
                    (0, 0),
                    r,
                    t1,
                    t2,
                    width=r - inner,
                    facecolor=team_col,
                    alpha=0.84,
                    edgecolor=pal["bg"],
                    lw=1.0,
                    zorder=2,
                )
            )
        # VAEP outer rim ring
        rim_c = pal["good"] if vs > 0.04 else (pal["bad"] if vs < -0.04 else pal["grid"])
        ax.add_patch(
            Wedge(
                (0, 0),
                1.08,
                t1,
                t2,
                width=0.055,
                facecolor=rim_c,
                edgecolor="none",
                alpha=0.9,
                zorder=3,
            )
        )
        mid = np.deg2rad((t1 + t2) / 2.0)
        lx, ly = 1.26 * np.cos(mid), 1.26 * np.sin(mid)
        ax.text(
            lx,
            ly,
            f"{lbl}\n{cnt}",
            color=pal["fg"] if cnt > 0 else pal["muted"],
            fontsize=6.5,
            ha="center",
            va="center",
            weight="bold",
            linespacing=1.15,
        )

    ax.text(
        0,
        0.04,
        f"{sum(t_counts)}",
        color=pal["fg"],
        fontsize=13,
        ha="center",
        va="center",
        weight="bold",
    )
    ax.text(0, -0.13, "ACTIONS", color=pal["muted"], fontsize=5.8, ha="center", va="center")
    ax.set_title(
        "① Action Clock  (rim = VAEP +/−)", color=pal["fg"], fontsize=9.0, weight="bold", pad=2
    )


def _risk_reward_mini(
    ax, xp_summary: pd.DataFrame, player_name: str, team_id: Any, pal: dict[str, Any], team_col: str
) -> None:
    ax.set_facecolor(pal["panel"])
    if xp_summary.empty:
        ax.text(
            0.5,
            0.5,
            "Insufficient passes",
            color=pal["muted"],
            fontsize=8,
            ha="center",
            va="center",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("② Risk vs. Reward", color=pal["fg"], fontsize=9.0, weight="bold", pad=6)
        return
    ax.axvline(
        float(xp_summary["avg_difficulty"].median()), color=pal["grid"], lw=0.9, ls="--", zorder=1
    )
    ax.axhline(float(xp_summary["pos_xt"].median()), color=pal["grid"], lw=0.9, ls="--", zorder=1)
    ax.scatter(
        xp_summary["avg_difficulty"],
        xp_summary["pos_xt"],
        s=28,
        color=pal["muted"],
        alpha=0.35,
        edgecolor="none",
        zorder=2,
    )
    me = xp_summary[(xp_summary["player"] == player_name) & (xp_summary["team_id"] == team_id)]
    if not me.empty:
        r = me.iloc[0]
        ax.scatter(
            [r["avg_difficulty"]],
            [r["pos_xt"]],
            s=140,
            color=team_col,
            edgecolor=pal["gold"],
            lw=1.8,
            zorder=5,
        )
        ax.annotate(
            f"Δ {r['xpass_delta_pct']:+.1f}%",
            (r["avg_difficulty"], r["pos_xt"]),
            xytext=(7, 7),
            textcoords="offset points",
            color=pal["fg"],
            fontsize=7.6,
            weight="bold",
            path_effects=vc.label_outline(pal["bg"], 1.8),
        )
    ax.set_xlabel("Difficulty (1 − xPass)", color=pal["muted"], fontsize=7.6, labelpad=4)
    ax.set_ylabel("Positive xT", color=pal["muted"], fontsize=7.6, labelpad=4)
    ax.tick_params(colors=pal["muted"], labelsize=6.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(pal["grid"])
    ax.set_title("② Pass Risk vs. Reward", color=pal["fg"], fontsize=9.0, weight="bold", pad=6)


def _dual_tactical_canvas(
    ax, p_ev: pd.DataFrame, p_carries: pd.DataFrame, pal: dict[str, Any], team_col: str
) -> None:
    vc.themed_pitch(ax)
    ax.set_facecolor(pal["panel"])
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_aspect(68 / 105)
    ax.set_xticks([])
    ax.set_yticks([])

    g = p_ev[numeric(p_ev, "x", np.nan).notna() & numeric(p_ev, "y", np.nan).notna()]
    touches = g[touch_mask(g)]
    if len(touches) >= 6:
        try:
            cmap = LinearSegmentedColormap.from_list(
                "dos_heat", [(0, "#0A2540"), (0.5, "#0EA5E9"), (1, "#7DD3FC")]
            )
            tx, ty = touches["x"].to_numpy(dtype=float), touches["y"].to_numpy(dtype=float)
            gx, gy = np.mgrid[0:100:44j, 0:100:34j]
            z = gaussian_kde(np.vstack([tx, ty]), bw_method=0.22)(
                np.vstack([gx.ravel(), gy.ravel()])
            ).reshape(gx.shape)
            peak = float(np.nanmax(z))
            if peak > 0:
                ax.contourf(
                    gx,
                    gy,
                    z,
                    levels=np.linspace(peak * 0.12, peak, 10),
                    cmap=cmap,
                    alpha=0.62,
                    zorder=1,
                )
        except Exception:
            pass
    if len(touches):
        ax.scatter(
            touches["x"],
            touches["y"],
            s=16,
            facecolor="none",
            edgecolor=pal["fg"],
            lw=0.5,
            alpha=0.45,
            zorder=2,
        )

    # Inferred carries (dashed teal)
    if not p_carries.empty:
        pc_prog = (
            p_carries[p_carries["is_progressive"]]
            if "is_progressive" in p_carries.columns
            else p_carries
        )
        for r in pc_prog.head(14).itertuples():
            ax.annotate(
                "",
                (r.end_x, r.end_y),
                (r.start_x, r.start_y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=pal["teal"],
                    lw=1.25,
                    ls="--",
                    alpha=0.82,
                    mutation_scale=8,
                ),
                zorder=4,
            )

    # Progressive passes (gold if entering box)
    prog_p = g[progressive_pass_mask(g)].dropna(subset=["end_x", "end_y"])
    for r in prog_p.itertuples():
        in_box = (r.end_x >= 83.0) and (21.0 <= r.end_y <= 79.0)
        c = pal["gold"] if in_box else pal["sky"]
        ax.annotate(
            "",
            (r.end_x, r.end_y),
            (r.x, r.y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=c,
                lw=1.7 if in_box else 1.0,
                alpha=0.95 if in_box else 0.58,
                mutation_scale=10 if in_box else 7,
            ),
            zorder=6 if in_box else 5,
        )

    # Defensive diamonds
    def_ev = g[g["type"].isin(_DEFENSIVE_TYPES)] if "type" in g.columns else g.iloc[0:0]
    if len(def_ev):
        ax.scatter(
            def_ev["x"],
            def_ev["y"],
            s=42,
            marker="D",
            color=pal["coral"],
            edgecolor=pal["bg"],
            lw=0.6,
            zorder=7,
        )
        mean_dx = float(def_ev["x"].mean())
        ax.axvline(mean_dx, color=pal["coral"], lw=1.1, ls=":", alpha=0.75, zorder=3)

    # Shots scaled by xG
    shots = g[flags(g, "is_shot")]
    if len(shots):
        s_xg = pd.to_numeric(shots.get("xG", 0.08), errors="coerce").fillna(0.08).to_numpy()
        is_goal = flags(shots, "is_goal")
        ax.scatter(
            shots["x"],
            shots["y"],
            s=75 + s_xg * 420,
            marker="*",
            color=np.where(is_goal, pal["good"], pal["gold"]),
            edgecolor=pal["bg"],
            lw=0.7,
            zorder=8,
        )

    ax.set_title(
        "③ Dual-Layer Tactical Canvas  (KDE + Passes + Carries + Def.)",
        color=pal["fg"],
        fontsize=9.2,
        weight="bold",
        pad=6,
    )
    handles = [
        Line2D([0], [0], color=pal["sky"], lw=1.5, label="Prog. pass"),
        Line2D([0], [0], color=pal["gold"], lw=1.8, label="Box pass"),
        Line2D([0], [0], color=pal["teal"], lw=1.4, ls="--", label="Prog. carry"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=pal["coral"],
            markersize=5,
            label="Defending",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=pal["gold"],
            markersize=7.5,
            label="Shot / Goal",
        ),
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=5,
        frameon=False,
        fontsize=7.0,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    for t in leg.get_texts():
        t.set_color(pal["muted"])


def _season_beeswarm(
    ax, row: Any, pool: pd.DataFrame, role_group: str, pal: dict[str, Any], team_col: str
) -> None:
    ax.set_facecolor(pal["panel"])
    metrics = BEESWARM_METRICS.get(role_group, BEESWARM_METRICS["Midfielder"])
    n_rows = len(metrics)
    ax.set_xlim(-0.37, 1.32)
    ax.set_ylim(-0.6, n_rows - 0.35)
    ax.axis("off")

    rng = np.random.default_rng(42)
    pool_n = len(pool) if pool is not None else 0
    for i, (key, lbl, fmt) in enumerate(reversed(metrics)):
        y = float(i)
        ax.plot([0.0, 1.0], [y, y], color=pal["grid"], lw=1.1, zorder=1)
        p_val = pd.to_numeric(pd.Series([row.get(key, np.nan)]), errors="coerce").iloc[0]
        vals = (
            pd.to_numeric(pool[key], errors="coerce").dropna().to_numpy(dtype=float)
            if (pool is not None and not pool.empty and key in pool.columns)
            else np.array([])
        )
        if len(vals) >= 10:
            lo, hi = np.nanpercentile(vals, [1, 99])
            span = max(hi - lo, 1e-6)
            norm = np.clip((vals - lo) / span, 0.0, 1.0)
            # Sample max 220 dots for crisp aesthetics & speed
            if len(norm) > 220:
                norm = rng.choice(norm, size=220, replace=False)
            jitter = rng.uniform(-0.18, 0.18, size=len(norm))
            ax.scatter(
                norm, y + jitter, s=6.5, color=pal["muted"], alpha=0.22, edgecolor="none", zorder=2
            )
            med_n = float(np.clip((np.nanmedian(vals) - lo) / span, 0.0, 1.0))
            ax.plot(
                [med_n, med_n], [y - 0.22, y + 0.22], color=pal["fg"], lw=1.1, alpha=0.55, zorder=3
            )
            if pd.notna(p_val):
                pct = 100.0 * ((vals < p_val).sum() + 0.5 * (vals == p_val).sum()) / len(vals)
                pn = float(np.clip((float(p_val) - lo) / span, 0.0, 1.0))
                ax.scatter([pn], [y], s=115, color=team_col, edgecolor=pal["fg"], lw=1.4, zorder=5)
                right_txt = f"{_fmt_num(p_val, fmt)}  ·  P{pct:.0f}"
            else:
                right_txt = "—"
        else:
            right_txt = _fmt_num(p_val, fmt)
        ax.text(
            -0.035, y, lbl, color=pal["fg"], fontsize=7.5, ha="right", va="center", weight="bold"
        )
        ax.text(
            1.060,
            y,
            right_txt,
            color=pal["fg"],
            fontsize=7.5,
            ha="left",
            va="center",
            weight="bold",
        )

    pool_lbl = f"n={pool_n} season apps (30+ min)" if pool_n else "match reference"
    ax.set_title(
        f"④ Season Role Beeswarm  ({role_group}s · {pool_lbl})",
        color=pal["fg"],
        fontsize=9.0,
        weight="bold",
        pad=6,
    )


def _mini_phase_flow(ax, p_ev: pd.DataFrame, pal: dict[str, Any], team_col: str) -> None:
    ax.set_facecolor(pal["panel"])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.08)
    ax.axis("off")
    ax.set_title(
        "⑤ Action Phase Flow  (Zone → Type → Result)",
        color=pal["fg"],
        fontsize=9.0,
        weight="bold",
        pad=6,
    )

    valid = p_ev.dropna(subset=["x"]).copy()
    if valid.empty:
        ax.text(0.5, 0.5, "No actions", color=pal["muted"], fontsize=8, ha="center", va="center")
        return
    valid["zone_col"] = np.where(
        valid["x"] < 33.3, "Own 3rd", np.where(valid["x"] < 66.7, "Mid 3rd", "Final 3rd")
    )
    types = valid["type"].astype(str)
    valid["act_col"] = np.where(
        types == "Pass",
        "Pass",
        np.where(
            types.isin({"Goal", "SavedShot", "MissedShots", "BlockedShot", "ShotOnPost"}),
            "Shot",
            np.where(types.isin(_DEFENSIVE_TYPES), "Def.", "Other"),
        ),
    )
    out = valid.get("outcome", pd.Series("", index=valid.index)).astype(str).str.lower()
    non_goal_shots = types.isin({"SavedShot", "MissedShots", "BlockedShot", "ShotOnPost"})
    valid["res_col"] = np.where(
        types == "Goal",
        "Goal",
        np.where((out == "successful") & ~non_goal_shots, "Retained", "Lost"),
    )

    total = max(len(valid), 1)
    gap = 0.045
    min_h = 0.125

    def layout(col, order, x0):
        c = valid[col].value_counts()
        ks = [k for k in order if c.get(k, 0) > 0]
        if not ks:
            return {}
        avail = max(0.92 - gap * max(len(ks) - 1, 0), 0.25)
        raw = np.array([float(c[k]) / total for k in ks], dtype=float)
        # Water-fill heights so every box is at least min_h tall and total stays exact.
        heights = raw / max(raw.sum(), 1e-6) * avail
        for _ in range(8):
            short = heights < min_h
            if not short.any():
                break
            deficit = float((min_h - heights[short]).sum())
            heights[short] = min_h
            big = ~short
            if not big.any():
                heights[:] = avail / len(ks)
                break
            spare = float((heights[big] - min_h).sum())
            if spare <= 1e-6:
                break
            heights[big] -= deficit * ((heights[big] - min_h) / spare)
        yc = 0.96
        boxes = {}
        for k, h in zip(ks, heights):
            boxes[k] = (x0, yc - float(h), float(h), int(c[k]))
            yc -= float(h) + gap
        return boxes

    b1 = layout("zone_col", ["Own 3rd", "Mid 3rd", "Final 3rd"], 0.02)
    b2 = layout("act_col", ["Pass", "Other", "Def.", "Shot"], 0.42)
    b3 = layout("res_col", ["Goal", "Retained", "Lost"], 0.815)

    def ribbons(bl, br, cl, cr, cfn):
        lo = {k: bl[k][1] for k in bl}
        ro = {k: br[k][1] for k in br}
        fl = valid.groupby([cl, cr]).size().reset_index(name="n")
        for r in fl.itertuples(index=False):
            lk, rk, n = getattr(r, cl), getattr(r, cr), r.n
            if lk not in bl or rk not in br:
                continue
            xl, _yl, hl, vl = bl[lk]
            xr, _yr, hr, vr = br[rk]
            dhl = hl * (n / max(vl, 1))
            dhr = hr * (n / max(vr, 1))
            y0, y1 = lo[lk], lo[lk] + dhl
            y2, y3 = ro[rk], ro[rk] + dhr
            lo[lk] += dhl
            ro[rk] += dhr
            x0, x1 = xl + 0.16, xr
            xm = (x0 + x1) / 2.0
            verts = [
                (x0, y0),
                (xm, y0),
                (xm, y2),
                (x1, y2),
                (x1, y3),
                (xm, y3),
                (xm, y1),
                (x0, y1),
                (x0, y0),
            ]
            codes = [
                MplPath.MOVETO,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.LINETO,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CURVE4,
                MplPath.CLOSEPOLY,
            ]
            ax.add_patch(
                PathPatch(
                    MplPath(verts, codes), facecolor=cfn(rk), edgecolor="none", alpha=0.36, zorder=1
                )
            )

    ribbons(b1, b2, "zone_col", "act_col", lambda _k: team_col)
    ribbons(
        b2,
        b3,
        "act_col",
        "res_col",
        lambda k: pal["gold"] if k == "Goal" else (pal["good"] if k == "Retained" else pal["bad"]),
    )

    for boxes, dx, ha in ((b1, 0.08, "center"), (b2, 0.08, "center"), (b3, 0.08, "center")):
        for k, (x, y, h, v) in boxes.items():
            fc = (
                pal["gold"]
                if k == "Goal"
                else (pal["good"] if k == "Retained" else (pal["bad"] if k == "Lost" else team_col))
            )
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    0.16,
                    h,
                    boxstyle="round,pad=0.002,rounding_size=0.01",
                    facecolor=fc,
                    edgecolor=pal["bg"],
                    lw=0.6,
                    alpha=0.88,
                    zorder=3,
                )
            )
            lbl_txt = f"{k}\n{v}"
            ax.text(
                x + dx,
                y + h / 2.0,
                lbl_txt,
                color=vc.text_on_fill(fc),
                fontsize=5.8,
                ha=ha,
                va="center",
                weight="bold",
                linespacing=1.08,
                zorder=4,
            )


_MOMENT_LABELS = {
    "SavedShot": "Saved Shot",
    "MissedShots": "Missed Shot",
    "BlockedShot": "Blocked Shot",
    "ShotOnPost": "Shot on Post",
    "BallRecovery": "Ball Recovery",
    "BallTouch": "Ball Touch",
    "TakeOn": "Take-On",
    "BlockedPass": "Blocked Pass",
    "KeeperPickup": "Keeper Pickup",
    "KeeperSweeper": "Sweeper Action",
    "Aerial": "Aerial Duel",
}


def _decisive_moments(ax, p_vaep: pd.DataFrame, pal: dict[str, Any]) -> None:
    ax.set_facecolor(pal["panel"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "⑥ Top 3 Decisive Moments  (by VAEP)", color=pal["fg"], fontsize=9.0, weight="bold", pad=6
    )

    if p_vaep.empty:
        ax.text(
            0.5,
            0.5,
            "VAEP model unavailable",
            color=pal["muted"],
            fontsize=8,
            ha="center",
            va="center",
        )
        return
    top = p_vaep.reindex(p_vaep["vaep"].abs().sort_values(ascending=False).index).head(3)
    for i, r in enumerate(top.itertuples()):
        y = 0.78 - i * 0.30
        pos = r.vaep >= 0
        badge_c = pal["good"] if pos else pal["bad"]
        lbl = _MOMENT_LABELS.get(str(r.type), str(r.type).replace("Shots", " Shot"))
        ax.add_patch(
            FancyBboxPatch(
                (0.02, y - 0.10),
                0.96,
                0.24,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                facecolor="#0E152C",
                edgecolor=badge_c,
                lw=0.9,
                alpha=0.95,
            )
        )
        ax.text(
            0.06,
            y + 0.02,
            f"{int(round(r.minute))}'",
            color=pal["gold"],
            fontsize=9.2,
            weight="bold",
            va="center",
        )
        ax.text(0.18, y + 0.05, lbl, color=pal["fg"], fontsize=8.4, weight="bold", va="center")
        ax.text(
            0.18,
            y - 0.04,
            f"Zone x={r.x:.0f}, y={r.y:.0f}",
            color=pal["muted"],
            fontsize=6.9,
            va="center",
        )
        ax.text(
            0.95,
            y + 0.02,
            f"{r.vaep:+.3f}".replace("-", "−"),
            color=badge_c,
            fontsize=9.5,
            weight="bold",
            ha="right",
            va="center",
        )


def _compact_footer_panel(
    ax,
    row: Any,
    role_group: str,
    pal: dict[str, Any],
    carry_cnt: int,
    carry_m: float,
    gk_long_str: str,
) -> None:
    ax.set_facecolor(pal["panel"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "⑦ Compact Match Totals  (no hero/beeswarm repeats)",
        color=pal["fg"],
        fontsize=8.6,
        weight="bold",
        pad=5,
    )

    items = FOOTER_STATS.get(role_group, FOOTER_STATS["Midfielder"])
    half = (len(items) + 1) // 2
    for idx, (lbl, key) in enumerate(items):
        col = 0 if idx < half else 1
        r = idx if idx < half else idx - half
        x0 = 0.03 + col * 0.50
        y = 0.84 - r * 0.175
        val = _paired_val(row, key, carry_cnt, carry_m, gk_long_str)
        ax.text(x0, y, lbl, color=pal["muted"], fontsize=7.6, va="center")
        ax.text(
            x0 + 0.45, y, val, color=pal["fg"], fontsize=8.0, weight="bold", ha="right", va="center"
        )
        ax.plot([x0, x0 + 0.45], [y - 0.075, y - 0.075], color=pal["grid"], lw=0.5, alpha=0.6)


def render_player_dossiers(charts, people: pd.DataFrame, events: pd.DataFrame) -> None:
    """Render one ``The Player Dossier`` PNG per participant into ``player_profiles/``."""
    from football_analysis.visuals.advanced_profiles import (
        _player_tactical_snapshot,
        _profile_reading,
        profile_percentiles,
        wedge_label,
    )

    info = getattr(charts, "info", {}) or {}
    comp = info.get("competition") or None
    pal = {
        "bg": getattr(vc, "BG_DARK", "#030616"),
        "panel": "#090F22",
        "grid": getattr(vc, "GRID_COL", "#1C2033"),
        "fg": getattr(vc, "TEXT_MAIN", "#FFFFFF"),
        "muted": getattr(vc, "TEXT_DIM", "#B4BACB"),
        "gold": getattr(vc, "C_GOLD", "#FFC23C"),
        "good": "#22C55E",
        "bad": "#EF4444",
        "teal": "#2DD4BF",
        "sky": "#38BDF8",
        "coral": "#FB7185",
    }

    # Precompute match-wide expensive frames ONCE
    scored_passes = xp.score_passes(events)
    if not scored_passes.empty:
        s_xt = ae._xt_at(scored_passes["x"].to_numpy(), scored_passes["y"].to_numpy())
        e_xt = ae._xt_at(scored_passes["end_x"].to_numpy(), scored_passes["end_y"].to_numpy())
        scored_passes = scored_passes.copy()
        scored_passes["pos_xt"] = np.where(
            scored_passes["actual"] == 1, np.maximum(e_xt - s_xt, 0.0), 0.0
        )
        xp_summary = xp.player_xpass_summary(scored_passes, min_passes=6)
        if not xp_summary.empty:
            xt_map = scored_passes.groupby(["team_id", "player"])["pos_xt"].sum()
            xp_summary["pos_xt"] = [
                float(xt_map.get((r.team_id, r.player), 0.0)) for r in xp_summary.itertuples()
            ]
    else:
        xp_summary = pd.DataFrame()

    all_carries = ae.inferred_carries(events)
    try:
        from football_analysis.metrics import vaep as vaep_mod

        vaep_actions = vaep_mod.action_values(events)
        if (
            not vaep_actions.empty
            and "period_code" not in vaep_actions.columns
            and "period_code" in events.columns
            and "event_index" in vaep_actions.columns
            and events.index.is_unique
        ):
            vaep_actions = vaep_actions.copy()
            vaep_actions["period_code"] = (
                events["period_code"].reindex(vaep_actions["event_index"]).to_numpy()
            )
    except Exception:
        vaep_actions = pd.DataFrame()

    pools: dict[str, pd.DataFrame] = {}
    for rg in ("Defender", "Midfielder", "Forward", "Goalkeeper"):
        pools[rg] = ae.season_role_pool(rg, competition=comp, min_minutes=30.0)

    for _, p in people[people.minutes > 0].sort_values(["team_id", "player"]).iterrows():
        team_name = charts.names[p.team_id]
        team_col = charts.colors[p.team_id]
        opp_names = [v for k, v in charts.names.items() if k != p.team_id]
        opp_name = opp_names[0] if opp_names else ""
        rg = str(p.role_group) if p.role_group in pools else "Midfielder"
        pool = pools.get(rg, pd.DataFrame())

        p_ev = events[
            (events["player"].astype(str) == str(p.player)) & (events["team_id"] == p.team_id)
        ].copy()
        p_carries = (
            all_carries[
                (all_carries["player"] == str(p.player)) & (all_carries["team_id"] == p.team_id)
            ]
            if not all_carries.empty
            else pd.DataFrame()
        )
        carry_cnt = int(len(p_carries))
        carry_m = float(p_carries["progress_m"].sum()) if not p_carries.empty else 0.0

        p_vaep = (
            vaep_actions[
                (vaep_actions["player"].astype(str) == str(p.player))
                & (vaep_actions["team_id"] == p.team_id)
            ]
            if not vaep_actions.empty
            else pd.DataFrame()
        )
        v_tot = float(p_vaep["vaep"].sum()) if not p_vaep.empty else float("nan")
        v_off = float(p_vaep["offensive"].sum()) if not p_vaep.empty else float("nan")
        v_def = float(p_vaep["defensive"].sum()) if not p_vaep.empty else float("nan")

        xp_row = None
        if not xp_summary.empty:
            xm = xp_summary[
                (xp_summary["player"] == str(p.player)) & (xp_summary["team_id"] == p.team_id)
            ]
            if not xm.empty:
                xp_row = xm.iloc[0].to_dict()

        # GK long passes helper
        gk_long_str = "—"
        if rg == "Goalkeeper" and not scored_passes.empty:
            kp = scored_passes[
                (scored_passes["player"] == str(p.player))
                & (scored_passes["team_id"] == p.team_id)
                & (scored_passes["dist_m"] >= 45.0)
            ]
            gk_long_str = f"{int(kp['actual'].sum())}/{len(kp)}" if len(kp) else "0/0"

        touches = p_ev[touch_mask(p_ev)] if not p_ev.empty else p_ev
        avg_x = (
            float(pd.to_numeric(touches.get("x"), errors="coerce").mean())
            if not touches.empty
            else float("nan")
        )
        avg_y = (
            float(pd.to_numeric(touches.get("y"), errors="coerce").mean())
            if not touches.empty
            else float("nan")
        )
        spec_role = ae.infer_specific_role(rg, avg_x, avg_y)
        tags = ae.player_style_tags(p.to_dict(), xp_row, carry_m)

        # Build Figure (16 × 10 AMOLED)
        fig = plt.figure(figsize=(16, 10), facecolor=pal["bg"], dpi=140)
        # Top team accent bar (explicit pad=0 so FancyBboxPatch doesn't use default pad=0.3!)
        fig.patches.append(
            FancyBboxPatch(
                (0.03, 0.962),
                0.94,
                0.006,
                boxstyle="square,pad=0",
                transform=fig.transFigure,
                facecolor=team_col,
                edgecolor="none",
            )
        )

        # Header left: Name, Role, Tags
        fig.text(0.03, 0.916, p.player, color=pal["fg"], ha="left", va="baseline", **display(25))
        sub_line = f"{team_name}  vs  {opp_name}  ·  {spec_role}"
        fig.text(0.03, 0.884, sub_line, color=pal["muted"], fontsize=10.2, ha="left", va="baseline")
        tx = 0.03
        for tag in tags:
            w = 0.015 + len(tag) * 0.0062
            fig.patches.append(
                FancyBboxPatch(
                    (tx, 0.842),
                    w,
                    0.028,
                    boxstyle="round,pad=0.002,rounding_size=0.008",
                    transform=fig.transFigure,
                    facecolor="#111A36",
                    edgecolor=team_col,
                    lw=0.8,
                )
            )
            fig.text(
                tx + w / 2.0,
                0.856,
                tag.upper(),
                color=pal["fg"],
                fontsize=6.6,
                weight="bold",
                ha="center",
                va="center",
            )
            tx += w + 0.010

        # Header right: Hero Delta Strip (4 crisp KPI cards)
        if rg == "Goalkeeper":
            gp = pd.to_numeric(pd.Series([p.get("goals_prevented", np.nan)]), errors="coerce").iloc[
                0
            ]
            third_kpi = (
                f"{gp:+.2f}".replace("-", "−") if pd.notna(gp) else "—",
                "GOALS PREVENTED",
                pal["good"] if (pd.notna(gp) and gp >= 0) else pal["bad"],
            )
        else:
            xg_xa = float(p.get("xG_xA", 0) or 0)
            third_kpi = (
                f"{xg_xa:.2f}",
                f"xG {float(p.get('xG', 0) or 0):.2f} + xA {float(p.get('xA', 0) or 0):.2f}",
                pal["gold"],
            )

        xp_txt = f"{xp_row['xpass_delta_pct']:+.1f}%".replace("-", "−") if xp_row else "—"
        xp_sub = f"vs {xp_row['expected_pct']:.0f}% exp." if xp_row else "low pass vol."
        v_txt = f"{v_tot:+.2f}".replace("-", "−") if np.isfinite(v_tot) else "—"
        v_sub = (
            f"att {v_off:+.2f} / def {v_def:+.2f}".replace("-", "−")
            if np.isfinite(v_tot)
            else "VAEP"
        )

        kpis = [
            (
                v_txt,
                f"VAEP  ({v_sub})",
                pal["good"] if (np.isfinite(v_tot) and v_tot >= 0) else pal["bad"],
            ),
            (
                xp_txt,
                f"xPass Δ  ({xp_sub})",
                pal["teal"] if (xp_row and xp_row["xpass_delta_pct"] >= 0) else pal["coral"],
            ),
            third_kpi,
            (f"{p.minutes:.0f}'", "MINUTES PLAYED", pal["fg"]),
        ]
        for k_i, (val, lbl, col) in enumerate(kpis):
            bx = 0.49 + k_i * 0.122
            fig.patches.append(
                FancyBboxPatch(
                    (bx, 0.840),
                    0.112,
                    0.100,
                    boxstyle="round,pad=0.002,rounding_size=0.010",
                    transform=fig.transFigure,
                    facecolor=pal["panel"],
                    edgecolor=pal["grid"],
                    lw=0.8,
                )
            )
            fig.text(bx + 0.056, 0.896, val, color=col, ha="center", va="center", **display(19))
            fig.text(
                bx + 0.056,
                0.858,
                lbl,
                color=pal["muted"],
                fontsize=6.4,
                ha="center",
                va="center",
                weight="bold",
            )

        # Left column: ① Action Clock + ② Risk vs Reward
        ax_clk = fig.add_axes([0.03, 0.47, 0.21, 0.33])
        _action_clock(ax_clk, p_ev, p_vaep, pal, team_col)
        ax_rr = fig.add_axes([0.058, 0.145, 0.172, 0.26])
        _risk_reward_mini(ax_rr, xp_summary, str(p.player), p.team_id, pal, team_col)

        # Center column: ③ Dual-Layer Tactical Canvas + ④ Season Beeswarm Strip
        ax_map = fig.add_axes([0.265, 0.46, 0.435, 0.345])
        _dual_tactical_canvas(ax_map, p_ev, p_carries, pal, team_col)
        ax_bee = fig.add_axes([0.265, 0.135, 0.435, 0.27])
        _season_beeswarm(ax_bee, p, pool, rg, pal, team_col)

        # Right column: ⑤ Mini Phase Flow + ⑥ Top 3 Decisive Moments + ⑦ Compact Footer
        ax_flw = fig.add_axes([0.725, 0.585, 0.245, 0.22])
        _mini_phase_flow(ax_flw, p_ev, pal, team_col)
        ax_mom = fig.add_axes([0.725, 0.335, 0.245, 0.21])
        _decisive_moments(ax_mom, p_vaep, pal)
        ax_ftr = fig.add_axes([0.725, 0.130, 0.245, 0.17])
        _compact_footer_panel(ax_ftr, p, rg, pal, carry_cnt, carry_m, gk_long_str)

        # Footnote text passed to charts.save() (no duplicate direct fig.text!)
        method = "The Player Dossier · Season Beeswarm uses stored 30+ min appearances from match_history.db; carries inferred from consecutive live events; xPass & VAEP learned on stored matches."

        # Keep exact filename & manifest contract
        filename = (
            "player_profiles/"
            + re.sub(r"[^\w.-]+", "_", team_name)
            + "/"
            + re.sub(r"[^\w.-]+", "_", str(p.player))
            + ".png"
        )
        keys, scores, rpool, basis, compare = profile_percentiles(people, p)
        ranked = sorted(
            (
                (v, wedge_label(k).replace("\n", " "))
                for k, v in zip(keys, scores)
                if np.isfinite(v)
            ),
            reverse=True,
        )
        _, _, def_cnt, ft_cnt, thirds = _player_tactical_snapshot(events, p.player, p.team_id)
        reading = _profile_reading(
            p, team_name, ranked[:3], keys, scores, rpool, compare, basis, def_cnt, ft_cnt, thirds
        )
        charts.save(
            fig,
            filename,
            f"{p.player} — The Player Dossier ({spec_role})",
            reading + " " + method,
            method,
            len(pool) if not pool.empty else len(rpool),
        )
