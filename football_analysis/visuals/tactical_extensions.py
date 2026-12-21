"""Eight event-data tactical extension visuals (dark AMOLED theme).

Every visual consumes WhoScored/Opta ``events.csv`` directly (no optical
tracking data required):
1. ``xpass_risk_reward.png``     — Risk vs. Reward Pass Matrix (1−xPass vs. +xT + top passers by xPass Δ)
2. ``crosses_cutbacks.png``      — Crosses & Cutbacks Atlas (delivery types, target zones, xG/cross)
3. ``carries_progression.png``   — Inferred Carries vs. Passes Progression (pitch + team bars + leaders)
4. ``pass_archetypes.png``       — 8-cluster K-Means Pass Archetypes share comparison
5. ``counterpress_5s.png``       — Counterpress 5-Second Window (loss → recovery links + win % / avg s)
6. ``buildup_tempo.png``         — Build-up Speed vs. Directness + simplified Phase Flow (Sankey)
7. ``set_piece_routines.png``    — Set-Piece Routine Map (corners & attacking FKs by swing/zone/outcome)
8. ``gk_distribution.png``       — GK Sweeper & Distribution Map (actions + short/med/long xPass splits)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

from football_analysis.metrics import advanced_events as ae
from football_analysis.metrics import xpass as xp
from football_analysis.metrics.frame_values import short_name
from football_analysis.visuals import visualization_components as vc
from football_analysis.visuals.typography import display


def _rgb_dist(c1: str, c2: str) -> float:
    try:
        from matplotlib.colors import to_rgb

        a = np.array(to_rgb(c1)) * 255.0
        b = np.array(to_rgb(c2)) * 255.0
        return float(np.linalg.norm(a - b))
    except Exception:
        return 255.0


def _palette(match_info: dict | None = None) -> dict[str, Any]:
    info = match_info or {}
    home_col = info.get("home_color") or vc.C_HOME
    away_col = info.get("away_color") or vc.C_AWAY
    if _rgb_dist(home_col, away_col) < 95.0:
        away_col = "#38BDF8" if _rgb_dist(home_col, "#38BDF8") > 140.0 else "#FFD400"
    bg = getattr(vc, "BG_DARK", "#030616")
    panel = "#0A1024" if not getattr(vc, "IS_LIGHT_THEME", False) else "#F3F4F6"
    grid = getattr(vc, "GRID_COL", "#1C2033")
    fg = getattr(vc, "TEXT_MAIN", "#FFFFFF")
    muted = getattr(vc, "TEXT_DIM", "#B4BACB")
    gold = getattr(vc, "C_GOLD", "#FFC23C")
    return {
        "bg": bg,
        "panel": panel,
        "grid": grid,
        "fg": fg,
        "muted": muted,
        "gold": gold,
        "home": home_col,
        "away": away_col,
        "good": "#22C55E",
        "bad": "#EF4444",
        "teal": "#2DD4BF",
        "violet": "#A78BFA",
        "coral": "#FB7185",
        "sky": "#38BDF8",
    }


def _new_fig(
    pal: dict[str, Any], title: str, subtitle: str, match_info: dict, *, figsize=(16, 9.6)
) -> plt.Figure:
    fig = plt.figure(figsize=figsize, facecolor=pal["bg"], dpi=140)
    hn = match_info.get("home_name", "Home")
    an = match_info.get("away_name", "Away")
    score = match_info.get("score", "")
    comp = match_info.get("competition", "")
    date = match_info.get("date", "")
    kicker = " · ".join(str(x) for x in [f"{hn} {score} {an}".strip(), comp, date] if x)
    fig.text(
        0.04,
        0.945,
        kicker.upper(),
        color=pal["gold"],
        fontsize=9.0,
        weight="bold",
        ha="left",
        va="baseline",
    )
    fig.text(0.04, 0.900, title, color=pal["fg"], ha="left", va="baseline", **display(22))
    fig.text(0.04, 0.870, subtitle, color=pal["muted"], fontsize=10.0, ha="left", va="baseline")
    return fig


def _footer(fig: plt.Figure, pal: dict[str, Any], text: str) -> None:
    fig.text(
        0.04, 0.024, text, color=pal["muted"], fontsize=8.0, ha="left", va="baseline", alpha=0.88
    )


def _save(fig: plt.Figure, out_dir: Path, filename: str, pal: dict[str, Any]) -> Path:
    out_path = Path(out_dir) / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor=pal["bg"])
    plt.close(fig)
    return out_path


def _pitch_axes(ax: plt.Axes, pal: dict[str, Any], *, half: str | None = None) -> None:
    vc.themed_pitch(ax)
    ax.set_facecolor(pal["panel"])
    if half == "attacking":
        ax.set_xlim(50, 102)
        ax.set_ylim(-2, 102)
        ax.set_aspect(0.68 / 1.05)
    elif half == "own":
        ax.set_xlim(-2, 65)
        ax.set_ylim(-2, 102)
        ax.set_aspect(0.68 / 1.05)
    else:
        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
        ax.set_aspect(68 / 105)
    ax.set_xticks([])
    ax.set_yticks([])


def _curved_arrow(
    ax, sx, sy, ex, ey, color, *, rad=0.14, lw=1.4, alpha=0.85, zorder=4, mutation=11
):
    patch = FancyArrowPatch(
        (sx, sy),
        (ex, ey),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)


# ─────────────────────────────────────────────────────────────────────────────
# 1. xPass Risk vs. Reward Pass Matrix
# ─────────────────────────────────────────────────────────────────────────────
def plot_xpass_risk_reward(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    scored = xp.score_passes(events)
    if scored.empty:
        return None
    summary = xp.player_xpass_summary(scored, min_passes=15)
    if summary.empty:
        summary = xp.player_xpass_summary(scored, min_passes=8)
    if summary.empty:
        return None

    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    fig = _new_fig(
        pal,
        "xPass Risk vs. Reward Matrix",
        "Average pass difficulty (1 − xPass) against positive threat added (+xT) · bubble size = pass volume",
        match_info,
    )
    ax = fig.add_axes([0.055, 0.12, 0.56, 0.69], facecolor=pal["panel"])
    ax_bar = fig.add_axes([0.67, 0.12, 0.29, 0.69], facecolor=pal["panel"])

    # Compute xT gained per pass using advanced_events._xt_at
    s_xt = ae._xt_at(scored["x"].to_numpy(), scored["y"].to_numpy())
    e_xt = ae._xt_at(scored["end_x"].to_numpy(), scored["end_y"].to_numpy())
    scored = scored.copy()
    scored["pos_xt"] = np.where(scored["actual"] == 1, np.maximum(e_xt - s_xt, 0.0), 0.0)
    xt_by_player = scored.groupby(["team_id", "player"])["pos_xt"].sum()
    summary = summary.copy()
    summary["pos_xt"] = [
        float(xt_by_player.get((r.team_id, r.player), 0.0)) for r in summary.itertuples()
    ]

    xm = float(summary["avg_difficulty"].median())
    ym = float(summary["pos_xt"].median())
    ax.axvline(xm, color=pal["grid"], lw=1.2, ls="--", zorder=1)
    ax.axhline(ym, color=pal["grid"], lw=1.2, ls="--", zorder=1)

    for tid, name, col in ((hid, hn, pal["home"]), (aid, an, pal["away"])):
        sub = summary[summary["team_id"] == tid]
        if sub.empty:
            continue
        sizes = 60 + sub["passes"].clip(upper=120) * 6.5
        ax.scatter(
            sub["avg_difficulty"],
            sub["pos_xt"],
            s=sizes,
            color=col,
            alpha=0.84,
            edgecolor=pal["fg"],
            linewidths=0.9,
            label=name,
            zorder=4,
        )

    # Label top outliers (risk, reward, or extreme delta)
    ranked = summary.assign(
        _score=(summary["avg_difficulty"] / max(xm, 0.01)) + (summary["pos_xt"] / max(ym, 0.01))
    ).sort_values("_score", ascending=False)
    label_rows = pd.concat(
        [ranked.head(8), summary.nlargest(4, "xpass_delta_pct")]
    ).drop_duplicates(subset=["team_id", "player"])
    # Greedy vertical de-overlap so close scatter labels (e.g. Ødegaard / White) stay crisp
    placed: list[tuple[float, float]] = []
    xr = max(float(summary["avg_difficulty"].max() - summary["avg_difficulty"].min()), 0.05)
    yr = max(float(summary["pos_xt"].max() - summary["pos_xt"].min()), 0.1)
    for r in label_rows.itertuples():
        dy_off = 5
        for px, py in placed:
            if abs(r.avg_difficulty - px) < xr * 0.12 and abs(r.pos_xt - py) < yr * 0.06:
                dy_off += 12 if r.pos_xt >= py else -12
        placed.append((r.avg_difficulty, r.pos_xt))
        ax.annotate(
            short_name(r.player),
            (r.avg_difficulty, r.pos_xt),
            xytext=(7, dy_off),
            textcoords="offset points",
            color=pal["fg"],
            fontsize=8.0,
            weight="bold",
            path_effects=vc.label_outline(pal["bg"], 2.0),
            zorder=6,
        )

    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    q_kw = dict(fontsize=7.8, color=pal["muted"], alpha=0.8, style="italic")
    ax.text(
        x_lo + (x_hi - x_lo) * 0.02,
        y_hi - (y_hi - y_lo) * 0.04,
        "Safe Progression",
        va="top",
        ha="left",
        **q_kw,
    )
    ax.text(
        x_hi - (x_hi - x_lo) * 0.02,
        y_hi - (y_hi - y_lo) * 0.04,
        "High Risk · High Reward",
        va="top",
        ha="right",
        **q_kw,
    )
    ax.text(
        x_lo + (x_hi - x_lo) * 0.02,
        y_lo + (y_hi - y_lo) * 0.03,
        "Low-Risk Recycling",
        va="bottom",
        ha="left",
        **q_kw,
    )
    ax.text(
        x_hi - (x_hi - x_lo) * 0.02,
        y_lo + (y_hi - y_lo) * 0.03,
        "High Risk · Low Payoff",
        va="bottom",
        ha="right",
        **q_kw,
    )

    ax.set_xlabel(
        "Average Pass Difficulty  (1 − xPass)", color=pal["muted"], fontsize=10, labelpad=8
    )
    ax.set_ylabel("Positive Threat Added  (Σ +xT)", color=pal["muted"], fontsize=10, labelpad=8)
    ax.tick_params(colors=pal["muted"], labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(pal["grid"])
    ax.grid(color=pal["grid"], lw=0.5, alpha=0.45)
    leg = ax.legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.075), ncol=2, frameon=False, fontsize=9.5
    )
    for t in leg.get_texts():
        t.set_color(pal["fg"])

    # Right panel: xPass Delta (Actual% - Expected%) top & bottom
    top_d = summary.sort_values("xpass_delta_pct", ascending=False).head(7)
    bot_d = summary.sort_values("xpass_delta_pct", ascending=True).head(5)
    board = (
        pd.concat([top_d, bot_d])
        .drop_duplicates(subset=["team_id", "player"])
        .sort_values("xpass_delta_pct")
    )
    ys = np.arange(len(board))
    colors = [pal["home"] if t == hid else pal["away"] for t in board["team_id"]]
    ax_bar.barh(
        ys, board["xpass_delta_pct"], color=colors, height=0.66, alpha=0.9, edgecolor="none"
    )
    ax_bar.axvline(0, color=pal["muted"], lw=1.0)
    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels(
        [f"{short_name(p)} ({int(n)})" for p, n in zip(board["player"], board["passes"])],
        color=pal["fg"],
        fontsize=8.3,
    )
    for y, v in zip(ys, board["xpass_delta_pct"]):
        ha = "left" if v >= 0 else "right"
        pad = 0.4 if v >= 0 else -0.4
        ax_bar.text(
            v + pad,
            y,
            f"{v:+.1f}%",
            color=pal["fg"],
            fontsize=8.0,
            va="center",
            ha=ha,
            weight="bold",
        )
    lim = max(abs(board["xpass_delta_pct"]).max() * 1.32, 8.0)
    ax_bar.set_xlim(-lim, lim)
    ax_bar.set_title(
        "xPass Δ  (Actual − Expected %)", color=pal["fg"], fontsize=11, weight="bold", pad=12
    )
    ax_bar.tick_params(axis="x", colors=pal["muted"], labelsize=8.2)
    ax_bar.set_xlabel(
        "Percentage points above / below xPass", color=pal["muted"], fontsize=8.8, labelpad=6
    )
    for sp in ("top", "right"):
        ax_bar.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_bar.spines[sp].set_color(pal["grid"])
    ax_bar.grid(axis="x", color=pal["grid"], lw=0.5, alpha=0.45)

    _footer(
        fig,
        pal,
        "Model: HistGradientBoosting xPass trained on stored WhoScored/Opta open-play & set-piece passes. Dashed lines show match medians. Pass count in parentheses.",
    )
    return _save(fig, out_dir, "70_xpass_risk_reward.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Crosses & Cutbacks Atlas
# ─────────────────────────────────────────────────────────────────────────────
def plot_crosses_cutbacks(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    crosses = ae.classify_crosses(events)
    if crosses.empty:
        return None
    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    type_colors = {
        "Cutback": pal["gold"],
        "Low / Driven": pal["sky"],
        "Aerial": pal["teal"],
        "Early Cross": pal["violet"],
        "Set-Piece": pal["coral"],
    }

    fig = _new_fig(
        pal,
        "Crosses & Cutbacks Atlas",
        "Delivery type, target box zone, and shot generation within 6 seconds (attacking half)",
        match_info,
    )

    for idx, (tid, name, col) in enumerate(((hid, hn, pal["home"]), (aid, an, pal["away"]))):
        ax = fig.add_axes([0.04 + idx * 0.48, 0.25, 0.44, 0.56])
        _pitch_axes(ax, pal, half="attacking")
        sub = crosses[crosses["team_id"] == tid]
        n = len(sub)
        n_ok = int(sub["successful"].sum()) if n else 0
        n_sh = int(sub["led_to_shot"].sum()) if n else 0
        xg_tot = float(sub["shot_xg"].sum()) if n else 0.0
        xg_per = xg_tot / n if n else 0.0

        # Subtle target zone labels
        ax.text(97, 50, "6Y", color=pal["muted"], fontsize=7, ha="center", va="center", alpha=0.35)
        ax.text(88, 50, "PEN", color=pal["muted"], fontsize=7, ha="center", va="center", alpha=0.35)

        for r in sub.itertuples():
            c = type_colors.get(r.cross_type, pal["sky"])
            lw = 2.4 if r.led_to_shot else (1.5 if r.successful else 0.9)
            al = 0.95 if r.led_to_shot else (0.78 if r.successful else 0.36)
            _curved_arrow(
                ax,
                r.x,
                r.y,
                r.end_x,
                r.end_y,
                c,
                rad=0.10,
                lw=lw,
                alpha=al,
                mutation=11 if r.led_to_shot else 8,
            )
            if r.led_to_shot:
                ax.scatter(
                    [r.end_x], [r.end_y], s=75, color=c, edgecolor=pal["fg"], lw=1.0, zorder=7
                )

        ax.set_title(
            f"{name}  ·  {n} crosses  ({n_ok} ok · {n_sh} shot · {xg_per:.3f} xG/cross)",
            color=col,
            fontsize=11.0,
            weight="bold",
            pad=10,
        )

        # Mini stacked zone breakdown strip underneath each pitch
        ax_z = fig.add_axes([0.05 + idx * 0.48, 0.130, 0.42, 0.105], facecolor=pal["panel"])
        zones = ["6-Yard Central", "Penalty Spot", "Near Post", "Far Post", "Edge / Wide"]
        counts = [int((sub["target_zone"] == z).sum()) if n else 0 for z in zones]
        xs = np.arange(len(zones))
        ax_z.bar(xs, counts, color=col, alpha=0.82, width=0.58)
        for xi, cv in zip(xs, counts):
            ax_z.text(
                xi,
                cv + 0.15,
                str(cv),
                color=pal["fg"],
                fontsize=8.0,
                ha="center",
                va="bottom",
                weight="bold",
            )
        ax_z.set_xticks(xs)
        ax_z.set_xticklabels(zones, color=pal["muted"], fontsize=7.6)
        ax_z.set_ylim(0, max(max(counts, default=1) + 1.5, 3))
        ax_z.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_z.spines[sp].set_visible(False)
        ax_z.spines["bottom"].set_color(pal["grid"])

    handles = [Line2D([0], [0], color=c, lw=2.3, label=lbl) for lbl, c in type_colors.items()] + [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=pal["fg"],
            markersize=6.5,
            label="Led to shot (≤6s)",
        )
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.056),
        ncol=6,
        frameon=False,
        fontsize=8.8,
    )
    for t in leg.get_texts():
        t.set_color(pal["fg"])
    _footer(
        fig,
        pal,
        "Brighter thick arrows completed or produced a shot within 6s; faint arrows were blocked/cleared. Cutback = pulled back from byline zone.",
    )
    return _save(fig, out_dir, "71_crosses_cutbacks.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Inferred Carries vs. Passes Progression
# ─────────────────────────────────────────────────────────────────────────────
def plot_carries_progression(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    carries = ae.inferred_carries(events)
    if carries.empty:
        return None
    prog_c = carries[carries["is_progressive"]].copy()
    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    # Also compute progressive pass distance per team
    scored = xp.score_passes(events)
    if not scored.empty:
        ds = np.hypot((100.0 - scored["x"]) * 1.05, (50.0 - scored["y"]) * 0.68)
        de = np.hypot((100.0 - scored["end_x"]) * 1.05, (50.0 - scored["end_y"]) * 0.68)
        scored = scored.copy()
        scored["prog_m"] = np.maximum((scored["end_x"] - scored["x"]) * 1.05, 0.0)
        scored["is_prog"] = (scored["actual"] == 1) & (
            ((ds - de) >= 10.0) | ((scored["x"] < 66.7) & (scored["end_x"] >= 66.7))
        )
    else:
        scored = pd.DataFrame(columns=["team_id", "is_prog", "prog_m"])

    fig = _new_fig(
        pal,
        "Inferred Carries vs. Passes Progression",
        "Progressive ball carries inferred from consecutive live events (≥5 m, ≤15 s) alongside progressive pass metres",
        match_info,
    )

    for idx, (tid, name, col) in enumerate(((hid, hn, pal["home"]), (aid, an, pal["away"]))):
        ax = fig.add_axes([0.04 + idx * 0.315, 0.25, 0.295, 0.56])
        _pitch_axes(ax, pal)
        sub = prog_c[prog_c["team_id"] == tid]
        for r in sub.itertuples():
            bright = pal["gold"] if r.is_box_entry else col
            lw = 2.1 if r.is_box_entry else (1.4 if r.is_final_third_entry else 1.0)
            al = 0.92 if r.is_box_entry else 0.62
            _curved_arrow(
                ax,
                r.start_x,
                r.start_y,
                r.end_x,
                r.end_y,
                bright,
                rad=0.0,
                lw=lw,
                alpha=al,
                mutation=9,
            )
        ax.set_title(
            f"{name}  ·  {len(sub)} prog. carries  ({sub['progress_m'].sum():.0f} m)",
            color=col,
            fontsize=10.2,
            weight="bold",
            pad=8,
        )

    # Right column: team comparison bar (Carry vs Pass progressive metres) + Top carriers
    ax_cmp = fig.add_axes([0.755, 0.56, 0.205, 0.23], facecolor=pal["panel"])
    c_m = [float(prog_c[prog_c["team_id"] == tid]["progress_m"].sum()) for tid in (hid, aid)]
    p_m = [
        float(scored[(scored["team_id"] == tid) & scored["is_prog"]]["prog_m"].sum())
        for tid in (hid, aid)
    ]
    ys = np.array([1, 0])
    ax_cmp.barh(ys + 0.16, c_m, height=0.30, color=[pal["home"], pal["away"]], label="Carries (m)")
    ax_cmp.barh(
        ys - 0.16,
        p_m,
        height=0.30,
        color=[pal["home"], pal["away"]],
        alpha=0.45,
        hatch="//",
        edgecolor=pal["fg"],
        lw=0.4,
        label="Passes (m)",
    )
    for y, cm, pm in zip(ys, c_m, p_m):
        ax_cmp.text(
            cm + 15,
            y + 0.16,
            f"{cm:.0f}m",
            color=pal["fg"],
            fontsize=7.8,
            va="center",
            weight="bold",
        )
        ax_cmp.text(pm + 15, y - 0.16, f"{pm:.0f}m", color=pal["muted"], fontsize=7.6, va="center")
    ax_cmp.set_yticks(ys)
    ax_cmp.set_yticklabels([hn[:14], an[:14]], color=pal["fg"], fontsize=8.5, weight="bold")
    ax_cmp.set_xlim(0, max(c_m + p_m + [100]) * 1.25)
    ax_cmp.set_title(
        "Progressive Metres  (solid=carry, hatched=pass)",
        color=pal["fg"],
        fontsize=9.0,
        weight="bold",
        pad=8,
    )
    for sp in ("top", "right"):
        ax_cmp.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_cmp.spines[sp].set_color(pal["grid"])
    ax_cmp.tick_params(axis="x", colors=pal["muted"], labelsize=7.5)

    # Bottom right: Top 10 carriers by progressive metres
    ax_top = fig.add_axes([0.755, 0.13, 0.205, 0.35], facecolor=pal["panel"])
    lead = (
        prog_c.groupby(["team_id", "player"])
        .agg(prog_m=("progress_m", "sum"), n=("progress_m", "size"), box=("is_box_entry", "sum"))
        .reset_index()
        .sort_values("prog_m", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    ly = np.arange(len(lead))
    ax_top.barh(
        ly,
        lead["prog_m"],
        color=[pal["home"] if t == hid else pal["away"] for t in lead["team_id"]],
        height=0.66,
        alpha=0.9,
    )
    ax_top.set_yticks(ly)
    ax_top.set_yticklabels([short_name(p) for p in lead["player"]], color=pal["fg"], fontsize=8.0)
    for y, r in zip(ly, lead.itertuples()):
        ax_top.text(
            r.prog_m + 2,
            y,
            f"{r.prog_m:.0f}m ({int(r.n)})",
            color=pal["fg"],
            fontsize=7.2,
            va="center",
        )
    ax_top.set_xlim(0, max(lead["prog_m"].max() * 1.38, 30))
    ax_top.set_title(
        "Top Progressive Carriers", color=pal["fg"], fontsize=10.2, weight="bold", pad=8
    )
    ax_top.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax_top.spines[sp].set_visible(False)
    ax_top.spines["left"].set_color(pal["grid"])

    # Bottom left KPI strip
    ax_kpi = fig.add_axes([0.04, 0.10, 0.615, 0.11], facecolor=pal["panel"])
    ax_kpi.axis("off")
    for idx, (tid, name, col) in enumerate(((hid, hn, pal["home"]), (aid, an, pal["away"]))):
        sub = carries[carries["team_id"] == tid]
        ps = prog_c[prog_c["team_id"] == tid]
        c_share = 100.0 * c_m[idx] / max(c_m[idx] + p_m[idx], 1.0)
        x0 = 0.03 + idx * 0.50
        ax_kpi.text(x0, 0.72, name.upper(), color=col, fontsize=8.5, weight="bold")
        ax_kpi.text(
            x0,
            0.34,
            f"Carries: {len(sub)} · Prog: {len(ps)} · Share: {c_share:.0f}%\nFinal-3rd Entries: {int(sub['is_final_third_entry'].sum())} · Box Entries: {int(sub['is_box_entry'].sum())}",
            color=pal["fg"],
            fontsize=8.2,
            va="center",
            linespacing=1.45,
        )

    _footer(
        fig,
        pal,
        "Gold arrows entered the opposition penalty area. Note: WhoScored/Opta lacks raw carry tracking; carries are inferred between consecutive live same-team events.",
    )
    return _save(fig, out_dir, "72_carries_progression.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Pass Archetypes Share (8 Clusters)
# ─────────────────────────────────────────────────────────────────────────────
def plot_pass_archetypes(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    scored = xp.score_passes(events)
    if scored.empty or "archetype" not in scored.columns:
        return None
    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    hs = scored[scored["team_id"] == hid]
    as_ = scored[scored["team_id"] == aid]
    if hs.empty or as_.empty:
        return None

    labels = sorted(set(scored["archetype"].dropna().astype(str)))
    h_cnt = hs["archetype"].value_counts()
    a_cnt = as_["archetype"].value_counts()
    rows = []
    for lbl in labels:
        hc = int(h_cnt.get(lbl, 0))
        ac = int(a_cnt.get(lbl, 0))
        h_pct = 100.0 * hc / max(len(hs), 1)
        a_pct = 100.0 * ac / max(len(as_), 1)
        rows.append((lbl, h_pct, a_pct, hc, ac, h_pct - a_pct))
    df_r = pd.DataFrame(
        rows, columns=["archetype", "h_pct", "a_pct", "hc", "ac", "diff"]
    ).sort_values("h_pct", ascending=True)

    fig = _new_fig(
        pal,
        "Pass Archetypes Share (K-Means + Overrides)",
        "Distribution of each side's passing menu across 8 learned spatial/directional pass clusters",
        match_info,
    )
    ax = fig.add_axes([0.21, 0.14, 0.50, 0.67], facecolor=pal["panel"])
    ax_d = fig.add_axes([0.76, 0.14, 0.20, 0.67], facecolor=pal["panel"])

    ys = np.arange(len(df_r))
    ax.barh(
        ys + 0.18,
        df_r["h_pct"],
        height=0.34,
        color=pal["home"],
        label=f"{hn} ({len(hs)})",
        alpha=0.92,
    )
    ax.barh(
        ys - 0.18,
        df_r["a_pct"],
        height=0.34,
        color=pal["away"],
        label=f"{an} ({len(as_)})",
        alpha=0.92,
    )
    for y, r in zip(ys, df_r.itertuples()):
        ax.text(
            r.h_pct + 0.4,
            y + 0.18,
            f"{r.h_pct:.1f}% ({r.hc})",
            color=pal["fg"],
            fontsize=7.8,
            va="center",
        )
        ax.text(
            r.a_pct + 0.4,
            y - 0.18,
            f"{r.a_pct:.1f}% ({r.ac})",
            color=pal["muted"],
            fontsize=7.8,
            va="center",
        )

    ax.set_yticks(ys)
    ax.set_yticklabels(df_r["archetype"], color=pal["fg"], fontsize=9.8, weight="bold")
    ax.set_xlim(0, max(df_r[["h_pct", "a_pct"]].to_numpy().max() * 1.28, 12.0))
    ax.set_xlabel("Share of Team Passes (%)", color=pal["muted"], fontsize=9.5, labelpad=8)
    ax.tick_params(axis="x", colors=pal["muted"], labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(pal["grid"])
    ax.grid(axis="x", color=pal["grid"], lw=0.5, alpha=0.45)
    leg = ax.legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.075), ncol=2, frameon=False, fontsize=9.5
    )
    for t in leg.get_texts():
        t.set_color(pal["fg"])

    # Right diverging delta chart
    dcols = [pal["home"] if d >= 0 else pal["away"] for d in df_r["diff"]]
    ax_d.barh(ys, df_r["diff"], height=0.58, color=dcols, alpha=0.9)
    ax_d.axvline(0, color=pal["muted"], lw=1.0)
    for y, d in zip(ys, df_r["diff"]):
        ha = "left" if d >= 0 else "right"
        pad = 0.25 if d >= 0 else -0.25
        ax_d.text(
            d + pad,
            y,
            f"{d:+.1f}pp",
            color=pal["fg"],
            fontsize=7.8,
            va="center",
            ha=ha,
            weight="bold",
        )
    lim = max(abs(df_r["diff"]).max() * 1.38, 4.0)
    ax_d.set_xlim(-lim, lim)
    ax_d.set_yticks([])
    ax_d.set_title(f"{hn[:10]} − {an[:10]}", color=pal["fg"], fontsize=10.2, weight="bold", pad=12)
    ax_d.set_xlabel("Difference (percentage points)", color=pal["muted"], fontsize=8.4, labelpad=8)
    for sp in ("top", "right", "left"):
        ax_d.spines[sp].set_visible(False)
    ax_d.spines["bottom"].set_color(pal["grid"])
    ax_d.tick_params(axis="x", colors=pal["muted"], labelsize=8.0)

    _footer(
        fig,
        pal,
        "Pass archetypes learned via K-Means (8 clusters) on start/end coordinates, distance, forward progress & lateral spread, with Wide Cross and Set-Piece overrides.",
    )
    return _save(fig, out_dir, "73_pass_archetypes.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Counterpress 5-Second Window
# ─────────────────────────────────────────────────────────────────────────────
def plot_counterpress_5s(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    cp = ae.counterpress_windows(events, window_s=5.0)
    if cp.empty:
        return None
    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    fig = _new_fig(
        pal,
        "Counterpress 5-Second Window",
        "Every open-play ball loss (x ≥ 15) linked to the losing team's immediate defensive response or regain within 5 seconds",
        match_info,
    )

    for idx, (tid, name, col) in enumerate(((hid, hn, pal["home"]), (aid, an, pal["away"]))):
        ax = fig.add_axes([0.04 + idx * 0.48, 0.255, 0.44, 0.555])
        _pitch_axes(ax, pal)
        sub = cp[cp["team_id"] == tid]
        n = len(sub)
        wins = sub[sub["success"]]
        engaged = sub[sub["response_type"] != "None"]
        win_pct = 100.0 * len(wins) / max(n, 1)
        eng_pct = 100.0 * len(engaged) / max(n, 1)
        avg_s = float(wins["elapsed_s"].mean()) if len(wins) else float("nan")

        # Losses without response (faint grey x)
        no_r = sub[sub["response_type"] == "None"]
        if not no_r.empty:
            ax.scatter(
                no_r["loss_x"],
                no_r["loss_y"],
                s=22,
                marker="x",
                color=pal["muted"],
                alpha=0.35,
                zorder=2,
            )

        # Link arrows colored by elapsed speed
        for r in engaged.itertuples():
            c = (
                pal["good"]
                if (r.success and r.elapsed_s <= 2.5)
                else (pal["gold"] if r.success else pal["bad"])
            )
            ax.scatter(
                [r.loss_x],
                [r.loss_y],
                s=26,
                facecolor="none",
                edgecolor=pal["fg"],
                lw=0.7,
                alpha=0.65,
                zorder=3,
            )
            if np.isfinite(r.resp_x) and np.isfinite(r.resp_y):
                ax.plot(
                    [r.loss_x, r.resp_x],
                    [r.loss_y, r.resp_y],
                    color=c,
                    lw=1.2,
                    alpha=0.75,
                    zorder=4,
                )
                ax.scatter(
                    [r.resp_x], [r.resp_y], s=42, color=c, edgecolor=pal["bg"], lw=0.6, zorder=5
                )

        avg_txt = f"{avg_s:.1f}s" if np.isfinite(avg_s) else "n/a"
        ax.set_title(
            f"{name}  ·  {n} losses  ·  5s Win: {win_pct:.1f}%  ·  Engaged: {eng_pct:.0f}%  ·  Avg Win: {avg_txt}",
            color=col,
            fontsize=9.8,
            weight="bold",
            pad=10,
        )

        # Mini zone recovery bars below pitch
        ax_b = fig.add_axes([0.05 + idx * 0.48, 0.135, 0.42, 0.095], facecolor=pal["panel"])
        zones = [
            ("Own 3rd\n(15–33)", 15, 33.3),
            ("Mid 3rd\n(33–67)", 33.3, 66.7),
            ("Final 3rd\n(67–100)", 66.7, 100.1),
        ]
        rates = []
        lbls = []
        for lbl, lo, hi in zones:
            zs = sub[sub["loss_x"].between(lo, hi)]
            rates.append(100.0 * zs["success"].sum() / max(len(zs), 1) if len(zs) else 0.0)
            lbls.append(f"{lbl}  (n={len(zs)})")
        xs = np.arange(3)
        ax_b.bar(xs, rates, width=0.52, color=col, alpha=0.82)
        for xi, rv in zip(xs, rates):
            ax_b.text(
                xi,
                rv + 1.5,
                f"{rv:.0f}%",
                color=pal["fg"],
                fontsize=8.0,
                ha="center",
                weight="bold",
            )
        ax_b.set_ylim(0, max(max(rates, default=20) + 12, 35))
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(lbls, color=pal["muted"], fontsize=7.6)
        ax_b.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_b.spines[sp].set_visible(False)
        ax_b.spines["bottom"].set_color(pal["grid"])

    handles = [
        Line2D([0], [0], marker="o", color=pal["good"], lw=1.4, markersize=6, label="Won ≤2.5s"),
        Line2D([0], [0], marker="o", color=pal["gold"], lw=1.4, markersize=6, label="Won 2.5–5.0s"),
        Line2D(
            [0],
            [0],
            marker="o",
            color=pal["bad"],
            lw=1.4,
            markersize=6,
            label="Challenge / foul ≤5s",
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            color="none",
            markeredgecolor=pal["muted"],
            markersize=6,
            label="No action ≤5s",
        ),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=4,
        frameon=False,
        fontsize=8.6,
    )
    for t in leg.get_texts():
        t.set_color(pal["fg"])
    _footer(
        fig,
        pal,
        "Loss point (hollow circle) connects to the team's first recovery, tackle, interception, or block inside 5 seconds. Dead-ball losses excluded.",
    )
    return _save(fig, out_dir, "74_counterpress_5s.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Build-up Speed vs. Directness + Simplified Phase Flow (Sankey)
# ─────────────────────────────────────────────────────────────────────────────
def _draw_sankey(ax, seqs: pd.DataFrame, pal: dict[str, Any], title: str, col: str) -> None:
    ax.set_facecolor(pal["panel"])
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.02, 1.08)
    ax.axis("off")
    if seqs.empty:
        ax.text(0.5, 0.5, "No sequences", color=pal["muted"], ha="center", va="center")
        return

    origins = ["Own Third", "Mid Block", "High Regain", "Set Piece"]
    phases = ["Slow Build-up", "Short Attack", "Direct", "Fast Counter", "Set Piece"]
    outcomes = ["Shot / Goal", "Shot", "Box Entry", "Final Third", "Turnover / Stop"]

    total = max(len(seqs), 1)
    gap = 0.032

    def layout_col(col_name, order, x_pos):
        cnts = seqs[col_name].value_counts()
        present = [k for k in order if cnts.get(k, 0) > 0]
        avail = 0.90 - gap * max(len(present) - 1, 0)
        y_cur = 0.96
        boxes = {}
        for k in present:
            v = int(cnts[k])
            h = max(avail * (v / total), 0.025)
            boxes[k] = (x_pos, y_cur - h, h, v)
            y_cur -= h + gap
        return boxes

    b_org = layout_col("origin", origins, 0.05)
    b_phs = layout_col("phase", phases, 0.45)
    b_out = layout_col("outcome", outcomes, 0.85)

    def draw_ribbons(left_boxes, right_boxes, c_left, c_right, color_fn):
        l_off = {k: left_boxes[k][1] for k in left_boxes}
        r_off = {k: right_boxes[k][1] for k in right_boxes}
        flows = seqs.groupby([c_left, c_right]).size().reset_index(name="n")
        for r in flows.itertuples():
            lk, rk, n = getattr(r, c_left), getattr(r, c_right), r.n
            if lk not in left_boxes or rk not in right_boxes:
                continue
            xl, _yl, hl, vl = left_boxes[lk]
            xr, _yr, hr, vr = right_boxes[rk]
            dh_l = hl * (n / max(vl, 1))
            dh_r = hr * (n / max(vr, 1))
            y0, y1 = l_off[lk], l_off[lk] + dh_l
            y2, y3 = r_off[rk], r_off[rk] + dh_r
            l_off[lk] += dh_l
            r_off[rk] += dh_r
            x0, x1 = xl + 0.06, xr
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
                    MplPath(verts, codes),
                    facecolor=color_fn(rk),
                    edgecolor="none",
                    alpha=0.34,
                    zorder=1,
                )
            )

    draw_ribbons(b_org, b_phs, "origin", "phase", lambda _k: col)
    draw_ribbons(
        b_phs,
        b_out,
        "phase",
        "outcome",
        lambda k: pal["gold"] if "Shot" in k else (pal["teal"] if "Box" in k else pal["muted"]),
    )

    for boxes, ha, dx in (
        (b_org, "right", -0.012),
        (b_phs, "center", 0.03),
        (b_out, "left", 0.072),
    ):
        for k, (x, y, h, v) in boxes.items():
            fc = pal["gold"] if "Shot" in k else col
            txt_c = vc.text_on_fill(fc) if ha == "center" else pal["fg"]
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    0.06,
                    h,
                    boxstyle="round,pad=0.002,rounding_size=0.008",
                    facecolor=fc,
                    edgecolor=pal["bg"],
                    lw=0.6,
                    alpha=0.9,
                    zorder=3,
                )
            )
            ax.text(
                x + dx,
                y + h / 2.0,
                f"{k}\n({v})",
                color=txt_c,
                fontsize=6.9,
                ha=ha,
                va="center",
                weight="bold",
                linespacing=1.1,
                path_effects=vc.label_outline(fc, 1.8) if ha == "center" else None,
                zorder=4,
            )

    ax.text(0.08, 1.01, "ORIGIN", color=pal["muted"], fontsize=7.2, ha="center", weight="bold")
    ax.text(0.48, 1.01, "PHASE", color=pal["muted"], fontsize=7.2, ha="center", weight="bold")
    ax.text(0.88, 1.01, "OUTCOME", color=pal["muted"], fontsize=7.2, ha="center", weight="bold")
    ax.set_title(title, color=col, fontsize=10.2, weight="bold", pad=6)


def plot_buildup_tempo(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    seqs = ae.buildup_sequences(events)
    if seqs.empty:
        return None
    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    fig = _new_fig(
        pal,
        "Build-Up Speed, Directness & Phase Flow",
        "How fast and direct each possession moved toward goal (m/s vs. forward m/pass) and how phases turned into shots",
        match_info,
    )

    # Top-left: Speed vs Directness scatter
    ax = fig.add_axes([0.055, 0.14, 0.42, 0.67], facecolor=pal["panel"])
    for tid, name, col in ((hid, hn, pal["home"]), (aid, an, pal["away"])):
        sub = seqs[seqs["team_id"] == tid]
        if sub.empty:
            continue
        no_sh = sub[~sub["shot"]]
        yes_sh = sub[sub["shot"]]
        ax.scatter(
            no_sh["speed_mps"],
            no_sh["directness"],
            s=28,
            color=col,
            alpha=0.28,
            edgecolor="none",
            zorder=2,
        )
        ax.scatter(
            yes_sh["speed_mps"],
            yes_sh["directness"],
            s=65 + yes_sh["xg"] * 380,
            color=col,
            alpha=0.92,
            edgecolor=pal["gold"],
            lw=1.3,
            label=f"{name} (shot)",
            zorder=4,
        )
        # Team median diamond
        ax.scatter(
            [sub["speed_mps"].median()],
            [sub["directness"].median()],
            s=190,
            marker="D",
            color=col,
            edgecolor=pal["fg"],
            lw=1.6,
            zorder=6,
        )
        off_xy = (-8, 13) if tid == hid else (9, -15)
        ha_lbl = "right" if tid == hid else "left"
        ax.annotate(
            f"{name[:10]} med.",
            (sub["speed_mps"].median(), sub["directness"].median()),
            xytext=off_xy,
            textcoords="offset points",
            color=pal["fg"],
            fontsize=8.0,
            weight="bold",
            ha=ha_lbl,
            path_effects=vc.label_outline(pal["bg"], 2.0),
            zorder=7,
        )

    ax.set_xlabel(
        "Build-Up Speed  (forward metres / second)", color=pal["muted"], fontsize=9.5, labelpad=8
    )
    ax.set_ylabel(
        "Directness  (forward metres / pass)", color=pal["muted"], fontsize=9.5, labelpad=8
    )
    ax.set_title(
        "Possession Tempo  (♦ = team median, gold ring = shot)",
        color=pal["fg"],
        fontsize=10.5,
        weight="bold",
        pad=10,
    )
    ax.tick_params(colors=pal["muted"], labelsize=8.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(pal["grid"])
    ax.grid(color=pal["grid"], lw=0.5, alpha=0.45)

    # Right side: stacked Phase Flow Sankeys (one per team)
    ax_s1 = fig.add_axes([0.515, 0.49, 0.45, 0.32])
    ax_s2 = fig.add_axes([0.515, 0.11, 0.45, 0.32])
    _draw_sankey(
        ax_s1,
        seqs[seqs["team_id"] == hid],
        pal,
        f"{hn} — Phase Flow ({int((seqs['team_id'] == hid).sum())} sequences)",
        pal["home"],
    )
    _draw_sankey(
        ax_s2,
        seqs[seqs["team_id"] == aid],
        pal,
        f"{an} — Phase Flow ({int((seqs['team_id'] == aid).sum())} sequences)",
        pal["away"],
    )

    _footer(
        fig,
        pal,
        "Possessions split on team change, restart, or >14s gap; minimum 2 passes or a shot. Shot bubbles scale with sequence xG.",
    )
    return _save(fig, out_dir, "75_buildup_tempo.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Set-Piece Routine Map
# ─────────────────────────────────────────────────────────────────────────────
def plot_set_piece_routines(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    sp_df = ae.set_piece_routines(events)
    if sp_df.empty:
        return None
    pal = _palette(match_info)
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")

    r_cols = {
        "In-swinger": pal["gold"],
        "Out-swinger": pal["sky"],
        "Short": pal["teal"],
        "Delivered FK": pal["violet"],
    }

    fig = _new_fig(
        pal,
        "Set-Piece Routine Map",
        "Corners and attacking-half free kicks by swing/routine type, target zone, first contact & resulting shots (≤10s)",
        match_info,
    )

    for idx, (tid, name, col) in enumerate(((hid, hn, pal["home"]), (aid, an, pal["away"]))):
        ax = fig.add_axes([0.04 + idx * 0.48, 0.25, 0.44, 0.56])
        _pitch_axes(ax, pal, half="attacking")
        sub = sp_df[sp_df["team_id"] == tid]
        n = len(sub)
        n_sh = int(sub["led_to_shot"].sum()) if n else 0
        xg_tot = float(sub["xg"].sum()) if n else 0.0
        n_fc = int(sub["first_contact_won"].sum()) if n else 0

        for r in sub.itertuples():
            c = r_cols.get(r.routine, pal["sky"])
            rad = (
                0.22
                if r.routine == "In-swinger"
                else (-0.22 if r.routine == "Out-swinger" else 0.08)
            )
            if r.y < 50:
                rad = -rad
            lw = 2.4 if r.led_to_shot else (1.4 if r.first_contact_won else 0.9)
            al = 0.95 if r.led_to_shot else (0.76 if r.first_contact_won else 0.38)
            _curved_arrow(
                ax,
                r.x,
                r.y,
                r.end_x,
                r.end_y,
                c,
                rad=rad,
                lw=lw,
                alpha=al,
                mutation=11 if r.led_to_shot else 8,
            )
            if r.led_to_shot:
                ax.scatter(
                    [r.end_x],
                    [r.end_y],
                    s=120,
                    marker="*",
                    color=c,
                    edgecolor=pal["fg"],
                    lw=0.6,
                    zorder=7,
                )
            elif r.first_contact_won:
                ax.scatter([r.end_x], [r.end_y], s=32, marker="o", color=c, lw=0.6, zorder=7)
            else:
                ax.scatter([r.end_x], [r.end_y], s=30, marker="x", color=c, lw=1.0, zorder=7)

        ax.set_title(
            f"{name}  ·  {n} routines  ·  1st contact: {n_fc}  ·  Shots: {n_sh} ({xg_tot:.2f} xG)",
            color=col,
            fontsize=10.6,
            weight="bold",
            pad=10,
        )

        # Zone counts bar below
        ax_z = fig.add_axes([0.05 + idx * 0.48, 0.11, 0.42, 0.11], facecolor=pal["panel"])
        zones = ["Near Post", "6-Yard", "Penalty Spot", "Far Post", "Short / Edge"]
        counts = [int((sub["zone"] == z).sum()) if n else 0 for z in zones]
        xs = np.arange(len(zones))
        ax_z.bar(xs, counts, color=col, width=0.56, alpha=0.84)
        for xi, cv in zip(xs, counts):
            ax_z.text(
                xi, cv + 0.12, str(cv), color=pal["fg"], fontsize=8.0, ha="center", weight="bold"
            )
        ax_z.set_xticks(xs)
        ax_z.set_xticklabels(zones, color=pal["muted"], fontsize=7.6)
        ax_z.set_ylim(0, max(max(counts, default=1) + 1.4, 3))
        ax_z.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_z.spines[sp].set_visible(False)
        ax_z.spines["bottom"].set_color(pal["grid"])

    handles = [Line2D([0], [0], color=c, lw=2.2, label=lbl) for lbl, c in r_cols.items()] + [
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=pal["fg"],
            markersize=9,
            label="Led to shot (≤10s)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=pal["fg"],
            markersize=5.5,
            label="1st contact won",
        ),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=6,
        frameon=False,
        fontsize=8.5,
    )
    for t in leg.get_texts():
        t.set_color(pal["fg"])
    _footer(
        fig,
        pal,
        "Swing type read from Opta qualifiers when provided, otherwise inferred from landing zone. Stars mark deliveries leading to a team shot within 10s.",
    )
    return _save(fig, out_dir, "76_set_piece_routines.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Goalkeeper Sweeper & Distribution Map
# ─────────────────────────────────────────────────────────────────────────────
def plot_gk_distribution(
    events: pd.DataFrame, players: pd.DataFrame, match_info: dict, out_dir: Path
) -> Path | None:
    hid, aid = match_info.get("home_id"), match_info.get("away_id")
    hn, an = match_info.get("home_name", "Home"), match_info.get("away_name", "Away")
    prof_h = ae.gk_actions_profile(events, players, hid)
    prof_a = ae.gk_actions_profile(events, players, aid)
    if (
        prof_h["passes"].empty
        and prof_a["passes"].empty
        and prof_h["actions"].empty
        and prof_a["actions"].empty
    ):
        return None

    pal = _palette(match_info)
    b_cols = {
        "Short (<25m)": pal["teal"],
        "Medium (25–45m)": pal["sky"],
        "Long (45m+)": pal["gold"],
    }
    fig = _new_fig(
        pal,
        "GK Sweeper & Distribution Map",
        "Goalkeeper action footprint (sweeps, claims, punches, pickups) and pass distribution colored by distance bucket",
        match_info,
    )

    for idx, (prof, team_name, col) in enumerate(
        ((prof_h, hn, pal["home"]), (prof_a, an, pal["away"]))
    ):
        ax = fig.add_axes([0.04 + idx * 0.48, 0.25, 0.44, 0.56])
        _pitch_axes(ax, pal)
        k_pass = prof["passes"]
        k_act = prof["actions"]
        keeper = prof["keeper"] or "Goalkeeper"

        if not k_pass.empty:
            for r in k_pass.itertuples():
                bc = b_cols.get(getattr(r, "bucket", "Short (<25m)"), pal["sky"])
                ls = "-" if r.actual == 1 else "--"
                al = 0.85 if r.actual == 1 else 0.35
                ax.annotate(
                    "",
                    (r.end_x, r.end_y),
                    (r.x, r.y),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=bc,
                        lw=1.3 if r.actual == 1 else 0.9,
                        ls=ls,
                        alpha=al,
                        mutation_scale=8,
                    ),
                    zorder=4 if r.actual == 1 else 2,
                )

        if not k_act.empty:
            for r in k_act.itertuples():
                m = "D" if r.type in ("KeeperSweeper", "Claim", "Punch") else "s"
                c = pal["coral"] if r.type in ("KeeperSweeper", "Claim", "Punch") else pal["fg"]
                ax.scatter(
                    [r.x], [r.y], s=68, marker=m, color=c, edgecolor=pal["bg"], lw=0.8, zorder=6
                )

        if np.isfinite(prof.get("avg_dist_m", np.nan)):
            avg_x = prof["avg_dist_m"] / 1.05
            ax.axvline(avg_x, color=pal["coral"], lw=1.3, ls=":", alpha=0.85, zorder=5)
            ax.text(
                avg_x + 1.0,
                96,
                f"avg {prof['avg_dist_m']:.1f}m",
                color=pal["coral"],
                fontsize=7.6,
                weight="bold",
                va="top",
            )

        n_att = len(k_pass)
        n_ok = int(k_pass["actual"].sum()) if n_att else 0
        xp_sum = float(k_pass["xpass"].sum()) if n_att else 0.0
        delta = (n_ok - xp_sum) if n_att else 0.0
        ax.set_title(
            f"{keeper} ({team_name})  ·  {n_ok}/{n_att} passes  ({delta:+.1f} vs xPass)",
            color=col,
            fontsize=10.2,
            weight="bold",
            pad=10,
        )

        # Distribution bucket bars underneath
        ax_b = fig.add_axes([0.05 + idx * 0.48, 0.125, 0.42, 0.105], facecolor=pal["panel"])
        buckets = ["Short (<25m)", "Medium (25–45m)", "Long (45m+)"]
        dc = prof.get("dist_counts", {})
        xs = np.arange(3)
        atts = [dc.get(b, {}).get("att", 0) for b in buckets]
        cmps = [dc.get(b, {}).get("cmp", 0) for b in buckets]
        ax_b.bar(xs, atts, width=0.52, color=[b_cols[b] for b in buckets], alpha=0.32)
        ax_b.bar(xs, cmps, width=0.52, color=[b_cols[b] for b in buckets], alpha=0.92)
        for xi, a_v, c_v in zip(xs, atts, cmps):
            pct = f"{100 * c_v / a_v:.0f}%" if a_v else "—"
            ax_b.text(
                xi,
                a_v + 0.4,
                f"{int(c_v)}/{int(a_v)} ({pct})",
                color=pal["fg"],
                fontsize=7.8,
                ha="center",
                weight="bold",
            )
        ax_b.set_ylim(0, max(max(atts, default=1) + 4, 8))
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(buckets, color=pal["muted"], fontsize=7.8)
        ax_b.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_b.spines[sp].set_visible(False)
        ax_b.spines["bottom"].set_color(pal["grid"])

    handles = [Line2D([0], [0], color=c, lw=2.0, label=lbl) for lbl, c in b_cols.items()] + [
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=pal["coral"],
            markersize=6,
            label="Sweep / Claim / Punch",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=pal["fg"],
            markersize=5.5,
            label="Save / Pickup",
        ),
        Line2D([0], [0], color=pal["muted"], lw=1.2, ls="--", label="Incomplete pass"),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=6,
        frameon=False,
        fontsize=8.4,
    )
    for t in leg.get_texts():
        t.set_color(pal["fg"])
    _footer(
        fig,
        pal,
        "Each goalkeeper attacks left to right from their own goal (x = 0). Solid arrows completed, dashed arrows incomplete. Dotted line = mean GK action distance from goal.",
    )
    return _save(fig, out_dir, "77_gk_distribution.png", pal)


# ─────────────────────────────────────────────────────────────────────────────
# Public Entrypoint
# ─────────────────────────────────────────────────────────────────────────────
def build_extension_visuals(
    events: pd.DataFrame,
    players: pd.DataFrame,
    match_info: dict,
    out_dir: Path | str,
) -> list[Path]:
    """Generate all 8 tactical extension boards; skip any that lacks data."""
    out = Path(out_dir)
    builders = [
        ("xpass_risk_reward", lambda: plot_xpass_risk_reward(events, match_info, out)),
        ("crosses_cutbacks", lambda: plot_crosses_cutbacks(events, match_info, out)),
        ("carries_progression", lambda: plot_carries_progression(events, match_info, out)),
        ("pass_archetypes", lambda: plot_pass_archetypes(events, match_info, out)),
        ("counterpress_5s", lambda: plot_counterpress_5s(events, match_info, out)),
        ("buildup_tempo", lambda: plot_buildup_tempo(events, match_info, out)),
        ("set_piece_routines", lambda: plot_set_piece_routines(events, match_info, out)),
        ("gk_distribution", lambda: plot_gk_distribution(events, players, match_info, out)),
    ]
    created: list[Path] = []
    for name, fn in builders:
        try:
            path = fn()
            if path is not None and path.exists():
                created.append(path)
        except Exception as exc:
            print(f"  ! extension visual {name} skipped — {type(exc).__name__}: {exc}")
    return created
