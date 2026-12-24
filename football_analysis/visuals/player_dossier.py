"""The player page: one per participant, on the report page the match boards use.

- Left panel: the player's name, club and role, and the four figures of his match.
- Middle: the whole pitch. Touches are shaded in the club's colour; progressive passes,
  carries, shots and defensive actions are drawn over them.
- Right: six measures of his role against every stored match of 30 minutes or more by a
  player of that role (``ae.season_role_pool``), the match totals that are printed nowhere
  else on the page, and his touches in every fifteen minutes.
"""

from __future__ import annotations

import re
from typing import Any

from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from football_analysis.metrics import advanced_events as ae
from football_analysis.metrics import xpass as xp
from football_analysis.metrics.match_insights import flags, numeric
from football_analysis.metrics.match_metrics import (
    event_period_order,
    progressive_pass_mask,
    touch_mask,
)
from football_analysis.metrics.player_advanced import _DEFENSIVE_TYPES
from football_analysis.visuals import report_board as rb

# Six measures of each role, set against the season's matches
SEASON_METRICS: dict[str, list[tuple[str, str, str]]] = {
    "Defender": [
        ("padj_defensive_actions", "Defensive actions (adjusted)", "{:.1f}"),
        ("progression_metres", "Ground gained on the ball", "{:.0f} m"),
        ("line_breaking_passes", "Line-breaking passes", "{:.0f}"),
        ("aerials_won", "Aerial duels won", "{:.0f}"),
        ("defensive_height", "Height of defending", "{:.0f} m"),
        ("xGChain", "xG of attacks he was part of", "{:.2f}"),
    ],
    "Midfielder": [
        ("progression_metres", "Ground gained on the ball", "{:.0f} m"),
        ("line_breaking_passes", "Line-breaking passes", "{:.0f}"),
        ("padj_defensive_actions", "Defensive actions (adjusted)", "{:.1f}"),
        ("xA_per_100_passes", "xA per 100 passes", "{:.2f}"),
        ("progressive_pass_pct", "Passes that were progressive", "{:.0f}%"),
        ("xGChain", "xG of attacks he was part of", "{:.2f}"),
    ],
    "Forward": [
        ("box_entries", "Entries into the box", "{:.0f}"),
        ("final_third_receptions", "Receptions in the final third", "{:.0f}"),
        ("xGChain", "xG of attacks he was part of", "{:.2f}"),
        ("xT_per_100_touches", "xT per 100 touches", "{:.1f}"),
        ("progression_metres", "Ground gained on the ball", "{:.0f} m"),
        ("padj_defensive_actions", "Defensive actions (adjusted)", "{:.1f}"),
    ],
    "Goalkeeper": [
        ("saves", "Saves", "{:.0f}"),
        ("claims", "Claims", "{:.0f}"),
        ("sweeps", "Sweeps", "{:.0f}"),
        ("completed_passes", "Passes completed", "{:.0f}"),
        ("pass_pct", "Pass accuracy", "{:.0f}%"),
        ("progression_metres", "Ground gained on the ball", "{:.0f} m"),
    ],
}
SEASON_METRICS["Unknown"] = SEASON_METRICS["Midfielder"]

# Match totals, none of them printed elsewhere on the page
MATCH_TOTALS: dict[str, list[tuple[str, str]]] = {
    "Defender": [
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Tackles won", "tackles_won"),
        ("Interceptions", "interceptions"),
        ("Recoveries", "recoveries"),
        ("Aerials", "_aerials"),
        ("Clearances", "clearances"),
        ("Dispossessed", "dispossessed"),
        ("Shots", "shots"),
        ("Carries", "_carry_cnt"),
    ],
    "Midfielder": [
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Take-ons", "_takeons"),
        ("Tackles won", "tackles_won"),
        ("Interceptions", "interceptions"),
        ("Recoveries", "recoveries"),
        ("Box entries", "box_entries"),
        ("Final-third receptions", "final_third_receptions"),
        ("Shots", "shots"),
        ("Carried (net)", "_carry_m"),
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
        ("Carried (net)", "_carry_m"),
    ],
    "Goalkeeper": [
        ("Touches", "touches"),
        ("Passes", "_passes_pct"),
        ("Clearances", "clearances"),
        ("Recoveries", "recoveries"),
        ("Long passes", "_gk_long"),
        ("Line-breaking passes", "line_breaking_passes"),
        ("Threat added (xT)", "positive_xT"),
        ("xGBuildup", "xGBuildup"),
    ],
}
MATCH_TOTALS["Unknown"] = MATCH_TOTALS["Midfielder"]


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
        return f"{carry_m:.0f} m".replace("-", "−")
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


def _signed(value: float, fmt: str = "{:+.2f}") -> str:
    text = fmt.format(value)
    # A loss too small to print is a plain zero, not "−0.00".
    return text.replace("-", "−") if float(text) else text.lstrip("+-")


def _own_goals(frame: pd.DataFrame) -> pd.Series:
    return flags(frame, "is_own_goal")


def _usual_role(p: Any, team: str, pools: dict[str, pd.DataFrame]) -> str:
    """The player's role; for a substitute, the one he has filled most often this season.

    The feed gives every substitute the position "Sub". An empty string means that no stored
    match says what he plays as.
    """
    if p.role_group in pools:
        return str(p.role_group)
    for wider in (False, True):  # this competition first, then every stored one
        seen = {}
        for role, pool in pools.items():
            pool = ae.season_role_pool(role) if wider else pool
            if not pool.empty:
                same = pool["player"].eq(str(p.player)) & pool["team"].eq(team)
                seen[role] = int(same.sum())
        if any(seen.values()):
            return max(seen, key=seen.get)
    return ""


def _touches_by_spell(touches: pd.DataFrame) -> list[tuple[str, int]]:
    """Touches in every fifteen minutes; added time counts in the spell it was added to."""
    minute = numeric(touches, "minute", 0.0).fillna(0.0)
    period = event_period_order(touches)
    rows = []
    for code, start, end in ((1, 0, 45), (2, 45, 90), (3, 90, 105), (4, 105, 120)):
        inside = minute[period.eq(code)]
        if start >= 90 and inside.empty:
            continue
        for low in range(start, end, 15):
            last = low + 15 >= end
            within = inside.ge(low) if low > start else inside.ge(-1)
            count = int((within & (True if last else inside.lt(low + 15))).sum())
            rows.append((f"{low}–{low + 15}{'+' if last else ''}", count))
    return rows


def _pitch(fig, played: pd.DataFrame, carries: pd.DataFrame, colour: str) -> None:
    """Where the player was on the ball and what was done with it, attacking up the page."""
    from football_analysis.visuals import visual_redesign_full as vrf

    left, wide = 0.335, 0.300
    placed = played[numeric(played, "x", np.nan).notna() & numeric(played, "y", np.nan).notna()]
    touches = placed[touch_mask(placed)]
    passes = placed[progressive_pass_mask(placed)].dropna(subset=["end_x", "end_y"])
    inside = [
        passes[f"{end}x"].ge(83.0) & passes[f"{end}y"].between(21.0, 79.0) for end in ("", "end_")
    ]
    boxed = inside[1] & ~inside[0]
    if not carries.empty and "is_progressive" in carries.columns:
        carries = carries[carries["is_progressive"]]
    defended = placed[placed["type"].isin(_DEFENSIVE_TYPES)]
    own = _own_goals(placed)
    shots = placed[flags(placed, "is_shot") & ~own].copy()
    shots["xG"] = numeric(shots, "xG", 0.0).fillna(0.0).clip(lower=0)
    scored = flags(shots, "is_goal")
    gifts = placed[own]

    rb.heading(fig, left, 0.942, f"On the ball  ·  {int(touch_mask(played).sum())} touches")
    key = rb.inches(fig, [left, 0.838, wide, 0.083])
    entries = [
        ("pass", len(passes), "progressive pass", "progressive passes"),
        ("box", int(boxed.sum()), "of them into the box", "of them into the box"),
        ("carry", len(carries), "carry forward", "carries forward"),
        ("defence", len(defended), "defensive action", "defensive actions"),
        ("shot", len(shots), "shot (size = xG)", "shots (size = xG)"),
        ("goal", int(scored.sum()), "goal", "goals"),
    ]
    if len(gifts):
        entries.append(("own", len(gifts), "own goal", "own goals"))
    entries = [entry for entry in entries if entry[1]]
    row = 0.26 if len(entries) <= 6 else 0.19
    for i, (kind, n, one, many) in enumerate(entries):
        x, y = 2.45 * (i % 2), 0.12 + row * (i // 2)
        if kind == "carry":
            key.plot([x, x + 0.33], [y, y], color=rb.INK, lw=1.7, ls=(0, (1.2, 1.6)))
            key.plot([x + 0.33], [y], marker="o", ms=3.4, color=rb.INK)
        elif kind in ("pass", "box"):
            tone, width = (rb.ACCENT, 2.2) if kind == "box" else (rb.INK, 1.1)
            vrf._move(key, (x, y), (x + 0.36, y), tone, width)
        else:
            face, edge = {
                "defence": (rb.PAGE, rb.INK),
                "shot": (rb.PAGE, rb.OUTLINE),
                "goal": (colour, rb.INK),
                "own": (rb.PAGE, rb.INK),
            }[kind]
            marker = {"defence": "D", "own": "X"}.get(kind, "o")
            size = 42 if kind == "defence" else 80
            key.scatter(
                [x + 0.17],
                [y],
                s=size,
                marker=marker,
                color=face,
                edgecolor=edge,
                lw=1.5,
                clip_on=False,
            )
        key.text(
            x + 0.45, y, f"{n} {one if n == 1 else many}", color=rb.SOFT, fontsize=11.5, va="center"
        )

    ax, inch = vrf._report_pitch(fig, [left, 0.03, wide, 0.795], -1.0, vrf.PITCH_LENGTH + 1)
    tx, ty = (np.asarray(v, dtype=float) for v in vrf.attack_xy(touches["x"], touches["y"]))
    if len(tx) >= 6:
        grid = gaussian_filter(vrf.cell_counts(tx, ty, columns=15, rows=23), 1.4)
        rgba = np.zeros(grid.shape + (4,))
        rgba[..., :3] = vrf.mcolors.to_rgb(colour)
        rgba[..., 3] = 0.80 * grid / (grid.max() or 1)
        ax.imshow(
            rgba,
            extent=[-vrf.PITCH_WIDTH / 2, vrf.PITCH_WIDTH / 2, 0, vrf.PITCH_LENGTH],
            origin="lower",
            aspect="equal",
            interpolation="bilinear",
            zorder=0,
        )
        ax.set_xlim(-vrf.PITCH_WIDTH / 2 - 1, vrf.PITCH_WIDTH / 2 + 1)
        ax.set_ylim(-1.0, vrf.PITCH_LENGTH + 1)
    ax.scatter(tx, ty, s=9, color=rb.INK, alpha=0.45, lw=0, zorder=2)

    ink = []

    def arrow(x0, y0, x1, y1, *look, **more):
        (sx, ex), (sy, ey) = vrf.attack_xy([x0, x1], [y0, y1])
        vrf._move(ax, (sx, sy), (ex, ey), *look, **more)
        ink.append(rb.points_along(sx, sy, ex, ey))

    if not carries.empty:
        for r in carries.itertuples():
            (sx, ex), (sy, ey) = vrf.attack_xy([r.start_x, r.end_x], [r.start_y, r.end_y])
            ax.plot([sx, ex], [sy, ey], color=rb.INK, lw=1.7, ls=(0, (1.2, 1.6)), zorder=3)
            ax.plot([ex], [ey], marker="o", ms=3.4, color=rb.INK, zorder=3)
            ink.append(rb.points_along(sx, sy, ex, ey))
    for r, box in zip(passes.itertuples(), boxed):
        look = (rb.ACCENT, 2.2, 1.0, 4.2, 13.0) if box else (rb.INK, 1.1, 0.72, 4.0, 9.0)
        arrow(r.x, r.y, r.end_x, r.end_y, *look)
    if len(defended):
        dx, dy = vrf.attack_xy(defended["x"], defended["y"])
        ax.scatter(dx, dy, s=42, marker="D", color=rb.PAGE, edgecolor=rb.INK, lw=1.5, zorder=5)
    if len(gifts):
        gx, gy = vrf.attack_xy(gifts["x"], gifts["y"])
        ax.scatter(gx, gy, s=130, marker="X", color=rb.PAGE, edgecolor=rb.INK, lw=1.5, zorder=7)

    shots["px"], shots["py"] = vrf.attack_xy(shots["x"], shots["y"])
    shots["r"] = 0.8 + 2.1 * np.sqrt(shots["xG"])
    shots["scored"] = scored
    # The biggest first, so a small shot is never hidden behind a big one.
    shots = shots.sort_values("xG", ascending=False, kind="stable")
    for order, r in enumerate(shots.itertuples()):
        face, edge = (colour, rb.INK) if r.scored else (rb.PAGE, rb.OUTLINE)
        rb.disc(ax, r.px, r.py, r.r, face, edge, 2.0, zorder=6 + order * 0.05, clip=False)
    points = np.vstack(ink) if ink else np.empty((0, 2))
    metre = rb.SIZE[0] / inch
    half = vrf.PITCH_WIDTH / 2
    bounds = (-half + 0.4, 0.4, half - 0.4, vrf.PITCH_LENGTH - 0.4)
    discs, taken = shots[["px", "py", "r"]].to_numpy(), []
    font = dict(fontsize=13, fontweight="bold")
    for r in shots[shots["scored"]].itertuples():
        text = f"{int(r.minute)}′  {r.xG:.2f} xG"
        size = (metre * rb.text_width(fig, text, **font) + 0.4, 13 * 1.25 / 72 / inch)
        anchor = (r.px, r.py, r.r + 0.35)
        spot = rb.place_label(
            anchor, size, discs, taken, bounds, points, np.full(len(points), 1.0), reach=22.0
        )
        spot = spot or rb.place_label(anchor, size, [(r.px, r.py, r.r)], taken, bounds, reach=40.0)
        if spot is None:
            continue
        box, align, gap = spot
        taken.append(box)
        if gap > 1.5:
            rb.leader(ax, anchor, box, rb.INK)
        ax.text(
            {"left": box[0], "right": box[2], "center": (box[0] + box[2]) / 2}[align],
            (box[1] + box[3]) / 2,
            text,
            color=rb.INK,
            ha=align,
            va="center",
            zorder=9,
            path_effects=rb.halo(),
            **font,
        )


def _season(fig, row: Any, pool: pd.DataFrame, role: str, rivals: str, colour: str) -> None:
    """Six measures on a line each: every stored match of the role, and this one."""
    left, wide, top, step = 0.675, 0.295, 0.942, 0.068
    rb.heading(fig, left, top, f"Against the season's {rivals}")
    ranked = float(row.minutes) >= 30
    if len(pool) >= 10:
        leagues = pool["competition"].dropna().unique() if "competition" in pool else []
        where = str(leagues[0]) if len(leagues) == 1 else "all competitions"
        note = (
            f"{len(pool):,} matches of 30 minutes or more, {where}. Upright line: the middle one."
        )
        if not ranked:
            note = "Under 30 minutes played, so not ranked against the full matches."
    else:
        note = "Too few stored matches to compare with."
    small = rb.fit(fig, note, 10.5, wide)
    fig.text(left, top - 0.027, note, color=rb.DIM, fontsize=small, va="center")
    draw = np.random.default_rng(42)
    across = wide * rb.SIZE[0]
    for i, (key, label, fmt) in enumerate(SEASON_METRICS[role]):
        y = top - 0.066 - i * step
        value = pd.to_numeric(pd.Series([row.get(key, np.nan)]), errors="coerce").iloc[0]
        stored = (
            pd.to_numeric(pool[key], errors="coerce").dropna().to_numpy(dtype=float)
            if key in pool
            else np.array([])
        )
        text = _fmt_num(value, fmt)
        ax = rb.inches(fig, [left, y - 0.045, wide, 0.030])
        middle = 0.015 * rb.SIZE[1]
        ax.plot([0, across], [middle, middle], color=rb.LINE, lw=0.8, zorder=1)
        if len(stored) >= 10:
            low, high = np.nanpercentile(stored, [1, 99])
            scale = ([low, max(high, low + 1e-6)], [0.09, across - 0.09])
            shown = stored if len(stored) <= 220 else draw.choice(stored, size=220, replace=False)
            ax.scatter(
                np.interp(shown, *scale),
                middle + draw.uniform(-0.09, 0.09, size=len(shown)),
                s=9,
                color=rb.SOFT,
                alpha=0.32,
                lw=0,
                zorder=2,
            )
            typical = np.interp(np.nanmedian(stored), *scale)
            ax.plot([typical] * 2, [middle - 0.12, middle + 0.12], color=rb.INK, lw=1.4, zorder=3)
            if pd.notna(value):
                rb.disc(
                    ax, np.interp(value, *scale), middle, 0.085, colour, rb.INK, 1.7, clip=False
                )
                if ranked:
                    share = int(100 * (stored < value).sum() / len(stored))
                    text += f"  ·  above {share}%"
        bold = dict(fontsize=12.5, fontweight="bold")
        room = wide - rb.text_width(fig, text, **bold) - 0.012
        size = rb.fit(fig, label, 12.5, room)
        fig.text(left, y, label, color=rb.SOFT, fontsize=size, va="center")
        fig.text(left + wide, y, text, color=rb.INK, ha="right", va="center", **bold)


def _totals(fig, rows: list[tuple[str, str]]) -> None:
    """The match totals in two columns."""
    from football_analysis.visuals import visual_redesign_full as vrf

    rb.heading(fig, 0.675, 0.462, "Match totals")
    half = (len(rows) + 1) // 2
    for left, part in ((0.675, rows[:half]), (0.830, rows[half:])):
        vrf._figure_rows(fig, left, 0.424, 0.140, part, step=0.040)


def _spells(fig, rows: list[tuple[str, int]], colour: str) -> None:
    """A column of touches for every fifteen minutes."""
    left, wide, low, tall = 0.675, 0.295, 0.030, 0.130
    rb.heading(fig, left, 0.198, "Touches every fifteen minutes")
    ax = rb.inches(fig, [left, low, wide, tall])
    across, down = wide * rb.SIZE[0], tall * rb.SIZE[1]
    step, most = across / len(rows), max([n for _, n in rows] + [1])
    base = down - 0.24
    for i, (label, n) in enumerate(rows):
        height = (base - 0.24) * n / most
        middle = (i + 0.5) * step
        ax.add_patch(
            Rectangle(
                (middle - step * 0.36, base - height), step * 0.72, height, color=colour, lw=0
            )
        )
        ax.text(
            middle,
            base - height - 0.11,
            str(n),
            color=rb.INK,
            fontsize=12.5,
            fontweight="bold",
            ha="center",
            va="center",
        )
        ax.text(middle, down - 0.09, label, color=rb.SOFT, fontsize=10.5, ha="center", va="center")
    ax.plot([0, across], [base, base], color=rb.LINE, lw=0.8)


def _headline_figures(p: Any, role: str, passing: dict | None, value: float) -> list:
    """The four figures of the left panel, each with what it counts."""
    rows = [(f"{p.minutes:.0f}′", "minutes played")]
    if role == "Goalkeeper":
        prevented = pd.to_numeric(pd.Series([p.get("goals_prevented")]), errors="coerce").iloc[0]
        rows.append(("–" if pd.isna(prevented) else _signed(prevented), "goals prevented"))
    else:
        total, xg, xa = (_fmt_num(p.get(key), "{:.2f}") for key in ("xG_xA", "xG", "xA"))
        rows.append((total, f"xG {xg} + xA {xa}"))
    if passing:
        rows.append(
            (
                _signed(passing["xpass_delta_pct"], "{:+.1f}"),
                f"points of pass accuracy against the {passing['expected_pct']:.0f}% expected",
            )
        )
    if np.isfinite(value):
        rows.append((_signed(value), "goals of value added (VAEP)"))
    return rows


def _figures(fig, y: float, rows) -> None:
    """The panel's figures; what a figure counts takes a second line when one is too short."""
    from football_analysis.visuals.typography import display

    gap = max([rb.text_width(fig, value, **display(34)) for value, _ in rows] + [0.05]) + 0.013
    y -= 0.046
    for value, label in rows:
        fig.text(rb.LEFT, y, value, color=rb.INK, va="center", **display(34))
        lines = rb.wrap(fig, label, rb.PANEL_RIGHT - rb.LEFT - gap, fontsize=12.5)
        for i, line in enumerate(lines):
            fig.text(
                rb.LEFT + gap,
                y - 0.002 + 0.024 * ((len(lines) - 1) / 2 - i),
                line,
                color=rb.SOFT,
                fontsize=12.5,
                va="center",
            )
        y -= 0.064


def render_player_dossiers(charts, people: pd.DataFrame, events: pd.DataFrame) -> None:
    """Draw one page per participant into ``player_profiles/<club>/``."""
    from football_analysis.visuals import visual_redesign_full as vrf
    from football_analysis.visuals.advanced_profiles import (
        _player_tactical_snapshot,
        _profile_reading,
        profile_percentiles,
        wedge_label,
    )

    competition = (getattr(charts, "info", {}) or {}).get("competition") or None
    # A shoot-out's kicks are not the match's shots, passes or touches.
    shootout = flags(events, "is_penalty_shootout") | event_period_order(events).isin([-1, 5, 6])
    whole, events = events, events[~shootout]
    scored_passes = xp.score_passes(events)
    passing_table = (
        pd.DataFrame()
        if scored_passes.empty
        else xp.player_xpass_summary(scored_passes, min_passes=6)
    )
    all_carries = ae.inferred_carries(events)
    try:
        from football_analysis.metrics.vaep import action_values

        values = action_values(events)
    except Exception:
        values = pd.DataFrame()
    pools = {
        role: ae.season_role_pool(role, competition=competition, min_minutes=30.0)
        for role in ("Defender", "Midfielder", "Forward", "Goalkeeper")
    }

    outfield = pd.concat([pools[role] for role in ("Defender", "Midfielder", "Forward")])

    def of(frame, p):
        """The rows of ``frame`` that belong to player ``p``."""
        if frame.empty:
            return frame
        return frame[frame["player"].astype(str).eq(str(p.player)) & frame["team_id"].eq(p.team_id)]

    for _, p in people[people.minutes > 0].sort_values(["team_id", "player"]).iterrows():
        team, colour = charts.names[p.team_id], charts.colors[p.team_id]
        usual = _usual_role(p, team, pools)
        # Without a known role: the outfield measures, against every outfield player.
        role = usual or "Midfielder"
        pool = pools[usual] if usual else outfield
        p["role_group"] = usual or p.role_group
        played, carries, worth = of(events, p), of(all_carries, p), of(values, p)
        carried = float(carries["progress_m"].sum()) if not carries.empty else 0.0
        found = of(passing_table, p)
        passing = found.iloc[0].to_dict() if not found.empty else None
        long = of(scored_passes, p)
        long = long[long["dist_m"].ge(45.0)] if not long.empty else long
        long_passes = f"{int(long['actual'].sum())}/{len(long)}" if len(long) else "0/0"
        touches = played[touch_mask(played)] if not played.empty else played
        average = [float(numeric(touches, axis, np.nan).mean()) for axis in ("x", "y")]
        spec_role = ae.infer_specific_role(usual, *average) if usual else "Substitute"
        tags = ae.player_style_tags(p.to_dict(), passing, carried)

        method = (
            "Carries are inferred from consecutive touches. Adjusted defending: actions per 100 "
            "opponent touches. Expected pass accuracy (xPass) and "
            "value added (VAEP) come from models fitted on the stored matches."
        )
        note = "Stronger colour = more touches. Attacking up the page."
        if tags:
            note = f"{', '.join(tags).capitalize()}. {note}"
        fig, y = rb.open_page(f"{team}  ·  {spec_role}", str(p.player), note, method, rule=colour)
        value = float(worth["vaep"].sum()) if not worth.empty else float("nan")
        _figures(fig, y, _headline_figures(p, role, passing, value))
        _pitch(fig, played, carries, colour)
        _season(fig, p, pool, role, f"{usual.lower() or 'outfield player'}s", colour)
        _totals(
            fig,
            [
                (label, _paired_val(p, key, len(carries), carried, long_passes))
                for label, key in MATCH_TOTALS[role]
            ],
        )
        _spells(fig, _touches_by_spell(touches), colour)

        folder, name = (re.sub(r"[^\w.-]+", "_", str(text)) for text in (team, p.player))
        (vrf.OUT / "player_profiles" / folder).mkdir(parents=True, exist_ok=True)
        path = vrf.save(fig, f"player_profiles/{folder}/{name}.png")
        keys, scores, rivals, basis, compare = profile_percentiles(people, p)
        ranked = sorted(
            (
                (v, wedge_label(k).replace("\n", " "))
                for k, v in zip(keys, scores)
                if np.isfinite(v)
            ),
            reverse=True,
        )
        _, _, def_cnt, ft_cnt, thirds = _player_tactical_snapshot(whole, p.player, p.team_id)
        reading = _profile_reading(
            p, team, ranked[:3], keys, scores, rivals, compare, basis, def_cnt, ft_cnt, thirds
        )
        charts.keep(
            path,
            f"{p.player} — {spec_role}",
            f"{reading} {method}",
            method,
            len(pool) if not pool.empty else len(rivals),
        )
