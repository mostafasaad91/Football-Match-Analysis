from __future__ import annotations

import os

from football_analysis.paths import PROJECT_ROOT

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd

from football_analysis.visuals import crests
from football_analysis.visuals.typography import display
from football_analysis.metrics.frame_values import surname as _surname
from football_analysis.visuals import visualization_components as _vc
from football_analysis.visuals.visualization_components import (
    C_AWAY,
    C_HOME,
    EVENT_HIGHLIGHT,
    IS_LIGHT_THEME,
    PITCH_LINE,
    PITCH_LINE_ALPHA,
    save_figure,
    sync_board_text,
)

from football_analysis.metrics.match_metrics import (
    advanced_metrics_frames,
    high_regain_events,
    progressive_pass_mask,
    team_post_shot_xg,
    touch_mask,
)


ROOT = PROJECT_ROOT
MATCH_KEY = "France_vs_England_4-6"
DATA_DIR = ROOT / "sample_data" / MATCH_KEY
BASELINE_DIR = ROOT / "baseline_visuals"
OUT_DIR = ROOT / "output" / MATCH_KEY
COMPARE_DIR = OUT_DIR / "comparisons"

# Page chrome follows the active theme. The AMOLED values stay byte-identical
# so the dark package renders exactly as before; the light branch is the white
# paper counterpart selected via MATCH_ANALYSIS_THEME=light.
if IS_LIGHT_THEME:
    BG = "#F5F5F5"
    PANEL = "#FFFFFF"
    PANEL_2 = "#FCFCFC"
    TEXT = "#333333"
    MUTED = "#666666"
    GRID = "#CCCCCC"
    VALUE = "#333333"
    FOCUS = EVENT_HIGHLIGHT
    NEUTRAL = "#888888"
elif not _vc.IS_BLACK_THEME:
    # Midnight: the page chrome comes from the one palette module, so this
    # file never drifts from it again.
    BG = _vc.BG_DARK
    PANEL = _vc.BG_PANEL
    PANEL_2 = "#07060E"
    TEXT = _vc.TEXT_MAIN
    MUTED = _vc.TEXT_DIM
    GRID = _vc.GRID_COL
    VALUE = "#FFFFFF"
    FOCUS = "#FFFFFF"
    NEUTRAL = "#666666"
else:
    BG = "#000000"
    PANEL = "#050505"
    PANEL_2 = "#080808"
    TEXT = "#F7F7F5"
    MUTED = "#A3A3A3"
    GRID = "#242424"
    VALUE = "#FFFFFF"
    FOCUS = "#FFFFFF"
    NEUTRAL = "#666666"
# Stable role colours used by every fixture and every comparison visual.
HOME = C_HOME
AWAY = C_AWAY

HOME_NAME = "France"
AWAY_NAME = "England"
HOME_ID = 341
AWAY_ID = 345

TEAM_COLOR = {HOME_ID: HOME, AWAY_ID: AWAY}
TEAM_NAME = {HOME_ID: HOME_NAME, AWAY_ID: AWAY_NAME}
MATCH_SCORE = "4 — 6"


def _bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes"})


def credited_team(events: pd.DataFrame) -> pd.Series:
    """Return the team each goal counts FOR, not the team that struck it.

    An own goal is logged on the scorer's own ``team_id``; crediting it there
    puts the goal on the wrong side of the scoreline, the wrong end of the
    timeline and the wrong colour on the chart. The parser records the real
    beneficiary in ``scoring_team``; where that is missing, an ``is_own_goal``
    flag means the other team.
    """
    team = pd.to_numeric(events.get("team_id"), errors="coerce")
    scoring = pd.to_numeric(
        events.get("scoring_team", pd.Series(np.nan, index=events.index)),
        errors="coerce",
    )
    own = _bool(events.get("is_own_goal", pd.Series(False, index=events.index)))
    flipped = team.where(~own, np.where(team.eq(HOME_ID), AWAY_ID, HOME_ID))
    return scoring.fillna(flipped)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(DATA_DIR / "events.csv", encoding="utf-8-sig")
    players = pd.read_csv(DATA_DIR / "players.csv", encoding="utf-8-sig")
    xg = pd.read_csv(DATA_DIR / "xg.csv", encoding="utf-8-sig")

    numeric_cols = [
        "minute",
        "second",
        "team_id",
        "player_id",
        "x",
        "y",
        "end_x",
        "end_y",
        "xG",
        "xT",
    ]
    for col in numeric_cols:
        if col in events.columns:
            events[col] = pd.to_numeric(events[col], errors="coerce")
    for col in ["team_id", "player_id", "touches", "passes"]:
        if col in players.columns:
            players[col] = pd.to_numeric(players[col], errors="coerce")

    info = {
        "home_id": HOME_ID,
        "away_id": AWAY_ID,
        "home_name": HOME_NAME,
        "away_name": AWAY_NAME,
    }
    team_metrics, player_metrics = advanced_metrics_frames(events, info)
    return events, players, xg, team_metrics, player_metrics


def theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
        }
    )


# ── the header's fixture cluster ──────────────────────────────────────────
# Crest, name, score, name, crest. Everything in it is placed from the
# measured width of the names, not from fixed coordinates: the first version
# put the crests at 0.600 and 0.933 and capped the names at twelve characters,
# but a character is not a width. "MAN CITY" measured 0.052 of the figure and
# "BLACKBURN RO" 0.083 at the same twelve characters, so the cap let the long
# ones run into the crest beside them while leaving the short ones adrift.

FIXTURE_Y = 0.954
FIXTURE_SCORE_X = 0.765
FIXTURE_CREST_W = 0.0245
FIXTURE_NAME_SIZE = 8.2
FIXTURE_SCORE_SIZE = 12
# Clear space between the score and a name, and between a name and its crest.
FIXTURE_GAP = 0.018
# The cluster may not cross these; the strip's own edge is 0.965.
FIXTURE_LEFT, FIXTURE_RIGHT = 0.578, 0.958
# Words a club name must never end on once its tail has been dropped.
_NAME_JOINERS = {"AND", "OF", "DE", "DEL", "THE", "&", "FC", "CF", "AFC"}


def _text_width(fig: plt.Figure, text: str, size: float) -> float:
    """Rendered width of one bold string, as a fraction of the figure width."""
    if not text:
        return 0.0
    try:
        renderer = fig.canvas.get_renderer()
        item = fig.text(0.5, 0.5, text, fontsize=size, fontweight="bold")
        width = item.get_window_extent(renderer=renderer).width
        item.remove()
        return width / (fig.get_figwidth() * fig.dpi)
    except Exception:
        # No renderer yet: fall back to an estimate wide enough to stay safe.
        return len(text) * size * 0.78 / 72.0 / fig.get_figwidth()


def _fit_name(fig: plt.Figure, name: str, budget: float) -> str:
    """The most of ``name`` that fits ``budget``, shortened the way a club is.

    Trailing words go first, because that is how these names actually shorten:
    "Tottenham" and "Borussia" are what people call those clubs, while cutting
    to a fixed width gives "TOTTENHAM HOTSP" and "BORUSSIA DORTMU". Only a
    single word too long for the space falls back to a cut, and that one is
    marked so it reads as an abbreviation rather than a rendering fault.
    """
    if budget <= 0:
        return ""
    words = name.upper().split()
    while len(words) > 1:
        if _text_width(fig, " ".join(words), FIXTURE_NAME_SIZE) <= budget:
            return " ".join(words)
        words = words[:-1]
        # Dropping a word can leave the joiner that led to it: "Brighton and
        # Hove Albion" cut to "BRIGHTON AND", which reads as an unfinished name.
        while len(words) > 1 and words[-1] in _NAME_JOINERS:
            words = words[:-1]

    label = words[0] if words else ""
    if _text_width(fig, label, FIXTURE_NAME_SIZE) <= budget:
        return label
    while label and _text_width(fig, label + "…", FIXTURE_NAME_SIZE) > budget:
        label = label[:-1]
    return label + "…" if label else ""


def fixture_cluster(fig: plt.Figure, glow) -> None:
    """Draw crest, name, score, name, crest across the header's right side."""
    score = str(MATCH_SCORE)
    score_half = _text_width(fig, score, FIXTURE_SCORE_SIZE) / 2
    crest_span = FIXTURE_CREST_W + FIXTURE_GAP

    # Each name gets whatever is left between the score and its own crest.
    home_right = FIXTURE_SCORE_X - score_half - FIXTURE_GAP
    away_left = FIXTURE_SCORE_X + score_half + FIXTURE_GAP
    home_budget = home_right - (FIXTURE_LEFT + crest_span)
    away_budget = (FIXTURE_RIGHT - crest_span) - away_left

    home_label = _fit_name(fig, HOME_NAME, home_budget)
    away_label = _fit_name(fig, AWAY_NAME, away_budget)
    home_width = _text_width(fig, home_label, FIXTURE_NAME_SIZE)
    away_width = _text_width(fig, away_label, FIXTURE_NAME_SIZE)

    fig.text(
        home_right,
        FIXTURE_Y,
        home_label,
        color=HOME,
        fontsize=FIXTURE_NAME_SIZE,
        fontweight="bold",
        ha="right",
        va="center",
        zorder=95,
    )
    fig.text(
        FIXTURE_SCORE_X,
        FIXTURE_Y,
        score,
        color=TEXT,
        fontsize=FIXTURE_SCORE_SIZE,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=95,
        path_effects=glow,
    )
    fig.text(
        away_left,
        FIXTURE_Y,
        away_label,
        color=AWAY,
        fontsize=FIXTURE_NAME_SIZE,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=95,
    )

    # Crests sit a fixed gap outboard of the name actually drawn, addressed by
    # the provider team id the event data already carries. A club whose crest
    # cannot be fetched falls back to a monogram roundel and the strip reads on.
    home_crest_x = home_right - home_width - FIXTURE_GAP - FIXTURE_CREST_W / 2
    away_crest_x = away_left + away_width + FIXTURE_GAP + FIXTURE_CREST_W / 2
    crests.place_crest(
        fig,
        home_crest_x,
        FIXTURE_Y + 0.0005,
        HOME_ID,
        monogram=HOME_NAME[:3].upper(),
        colour=HOME,
        width=FIXTURE_CREST_W,
        background=BG,
        zorder=95,
    )
    crests.place_crest(
        fig,
        away_crest_x,
        FIXTURE_Y + 0.0005,
        AWAY_ID,
        monogram=AWAY_NAME[:3].upper(),
        colour=AWAY,
        width=FIXTURE_CREST_W,
        background=BG,
        zorder=95,
    )


def amoled_header(
    fig: plt.Figure,
    title: str,
    subtitle: str = "",
    *,
    section: str = "MATCH VISUAL",
    active_team: str | None = None,
) -> None:
    """One neutral pure-black score strip shared by every chart."""
    strip = FancyBboxPatch(
        (0.035, 0.865),
        0.93,
        0.115,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=PANEL_2,
        edgecolor=GRID,
        linewidth=1.0,
        zorder=90,
    )
    fig.add_artist(strip)
    fig.add_artist(
        Rectangle(
            (0.035, 0.865),
            0.465,
            0.004,
            transform=fig.transFigure,
            color=HOME,
            linewidth=0,
            zorder=92,
        )
    )
    fig.add_artist(
        Rectangle(
            (0.500, 0.865),
            0.465,
            0.004,
            transform=fig.transFigure,
            color=AWAY,
            linewidth=0,
            zorder=92,
        )
    )
    glow = [path_effects.withStroke(linewidth=3.5, foreground=BG)]
    # The publisher's badge stands where a decorative bullet used to, so every
    # visual carries the same mark the report's cover does.
    title_x = 0.055
    if os.environ.get("MATCH_ANALYSIS_THEME", "dark").strip().lower() not in {
        "black",
        "amoled",
    } and crests.place_logo(fig, 0.071, 0.9215, width=0.046, background=BG):
        # The badge is a lock-up beside the three header lines, big enough to
        # read (at the old size its strokes went grey), with the text block
        # set to its right.
        title_x = 0.103
        eyebrow_x = title_x
    elif crests.place_logo(fig, 0.059, 0.9530, width=0.0235, background=BG):
        eyebrow_x = 0.081
    else:
        fig.text(
            0.055, 0.955, "●", color=FOCUS, fontsize=8.5, va="center", zorder=95, path_effects=glow
        )
        eyebrow_x = 0.070
    fig.text(
        eyebrow_x,
        0.955,
        section.upper(),
        color=MUTED,
        fontsize=7.2,
        fontweight="bold",
        va="center",
        zorder=95,
    )
    title_text = fig.text(
        title_x,
        0.912,
        title,
        color=TEXT,
        va="center",
        zorder=95,
        path_effects=glow,
        **display(22),
    )
    # A bare slice cut "…this shows who was on top and when" to "…who was",
    # which reads as a rendering fault rather than an abbreviation. Mark the
    # cut so an over-long subtitle is obviously shortened, not broken.
    trimmed = subtitle if len(subtitle) <= 115 else subtitle[:114].rstrip() + "…"
    fig.text(title_x, 0.877, trimmed, color=MUTED, fontsize=7.5, va="center", zorder=95)

    fixture_cluster(fig, glow)
    context = "FULL MATCH"
    if active_team in {HOME_NAME, AWAY_NAME}:
        context = f"TEAM VIEW  ·  {active_team.upper()}"
    context_text = fig.text(
        0.685,
        0.903,
        context,
        color=NEUTRAL,
        fontsize=6.7,
        fontweight="bold",
        ha="right",
        va="center",
        zorder=95,
    )
    # A sentence-style title ran straight through the context label. Shrink it
    # until it ends short of the label (measured, not counted in characters).
    try:
        renderer = fig.canvas.get_renderer()
        limit = context_text.get_window_extent(renderer).x0 - 0.01 * fig.bbox.width
        size = float(title_text.get_fontsize())
        while size > 13 and title_text.get_window_extent(renderer).x1 > limit:
            size -= 1
            title_text.set_fontsize(size)
    except Exception:
        pass
    fig.text(
        0.945,
        0.903,
        "CREATED BY MOSTAFA SAAD",
        color=NEUTRAL,
        fontsize=6.1,
        fontweight="bold",
        ha="right",
        va="center",
        zorder=95,
    )
    fig._amoled_header_applied = True


def page(title: str, subtitle: str, figsize=(14, 8)) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.94, top=0.78, bottom=0.12)
    active_team = (
        HOME_NAME
        if HOME_NAME.lower() in title.lower()
        else (AWAY_NAME if AWAY_NAME.lower() in title.lower() else None)
    )
    amoled_header(fig, title, subtitle, active_team=active_team)
    fig.text(
        0.94,
        0.035,
        "FULL VISUAL REDESIGN · REAL MATCH DATA",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return fig, ax


def save(fig: plt.Figure, name: str) -> Path:
    path = OUT_DIR / name
    from football_analysis.visuals.visual_guide import guide
    import textwrap

    fig.text(0.055, -0.015, textwrap.fill(guide(name), 140), color=MUTED, fontsize=9, va="top")
    save_figure(fig, path, dpi=155, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return path


def clean_ax(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def draw_pitch(ax: plt.Axes, line_color=None, lw=1.25, alpha=None) -> None:
    # Both themes now draw the shared pitch line. On AMOLED the old GRID value
    # (#242424) was almost invisible against the pure-black page; white held at
    # PITCH_LINE_ALPHA outlines the pitch without covering heatmaps drawn under
    # it. Call sites that used to pass their own slate grey get the same white.
    if line_color is None or str(line_color).upper() in ("#738090", "#8290A0", GRID.upper()):
        line_color = PITCH_LINE
    a = PITCH_LINE_ALPHA if alpha is None else alpha
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, ec=line_color, lw=lw, alpha=a))
    ax.plot([50, 50], [0, 100], color=line_color, lw=lw, alpha=a)
    ax.add_patch(Circle((50, 50), 10, fill=False, ec=line_color, lw=lw, alpha=a))
    ax.add_patch(Rectangle((0, 21), 16.5, 58, fill=False, ec=line_color, lw=lw, alpha=a))
    ax.add_patch(Rectangle((83.5, 21), 16.5, 58, fill=False, ec=line_color, lw=lw, alpha=a))
    ax.add_patch(Rectangle((0, 36), 5.5, 28, fill=False, ec=line_color, lw=lw, alpha=a))
    ax.add_patch(Rectangle((94.5, 36), 5.5, 28, fill=False, ec=line_color, lw=lw, alpha=a))
    ax.add_patch(Arc((11, 50), 18, 24, theta1=305, theta2=55, ec=line_color, lw=lw, alpha=a))
    ax.add_patch(Arc((89, 50), 18, 24, theta1=125, theta2=235, ec=line_color, lw=lw, alpha=a))
    ax.axis("off")


def row_dot_plot(
    ax: plt.Axes,
    rows: list[tuple[str, float, float, str]],
    title: str | None = None,
) -> None:
    """Opta-style bilateral comparison: home team | metric | away team."""
    row_count = max(len(rows), 1)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, row_count + 0.72)
    clean_ax(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(BG)
    if title:
        ax.set_title(title, loc="left", fontsize=11.5, color=MUTED, pad=15, fontweight="bold")

    axis_width = ax.get_position().width * ax.figure.get_figwidth()
    label_size = 8.6 if axis_width >= 5.0 else 7.4
    value_size = 9.5 if axis_width >= 5.0 else 8.2
    header_size = 7.4 if axis_width >= 5.0 else 6.7
    ax.text(
        0.125,
        row_count + 0.43,
        f"●  {HOME_NAME.upper()}",
        color=HOME,
        fontsize=header_size,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0.500,
        row_count + 0.43,
        "MATCH COMPARISON",
        color=NEUTRAL,
        fontsize=header_size - 0.2,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0.875,
        row_count + 0.43,
        f"◆  {AWAY_NAME.upper()}",
        color=AWAY,
        fontsize=header_size,
        fontweight="bold",
        ha="center",
        va="center",
    )

    for idx, (label, home, away, fmt) in enumerate(rows):
        y = row_count - idx - 0.58
        height = 0.67
        outer = FancyBboxPatch(
            (0.012, y - height / 2),
            0.976,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.085",
            facecolor=PANEL_2,
            edgecolor=GRID,
            linewidth=0.8,
            zorder=1,
        )
        ax.add_patch(outer)
        # Light theme: value cells take the team colour at full strength so each
        # side is unmistakably owned (black home / orange away) — a 0.17 wash on
        # light paper collapses into indistinct grey/pink. Dark keeps the wash.
        cell_alpha = 1.0 if IS_LIGHT_THEME else 0.17
        value_color = "#FFFFFF" if IS_LIGHT_THEME else TEXT
        ax.add_patch(
            Rectangle(
                (0.013, y - height / 2 + 0.01),
                0.224,
                height - 0.02,
                facecolor=HOME,
                edgecolor="none",
                alpha=cell_alpha,
                zorder=2,
            )
        )
        ax.add_patch(
            Rectangle(
                (0.763, y - height / 2 + 0.01),
                0.224,
                height - 0.02,
                facecolor=AWAY,
                edgecolor="none",
                alpha=cell_alpha,
                zorder=2,
            )
        )
        ax.plot(
            [0.237, 0.237],
            [y - height / 2 + 0.05, y + height / 2 - 0.05],
            color=HOME,
            lw=0.75,
            alpha=0.65,
            zorder=3,
        )
        ax.plot(
            [0.763, 0.763],
            [y - height / 2 + 0.05, y + height / 2 - 0.05],
            color=AWAY,
            lw=0.75,
            alpha=0.65,
            zorder=3,
        )
        ax.text(
            0.125,
            y,
            fmt.format(home),
            color=value_color,
            fontsize=value_size,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(
            0.500,
            y,
            label,
            color=TEXT,
            fontsize=label_size,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(
            0.875,
            y,
            fmt.format(away),
            color=value_color,
            fontsize=value_size,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )


def metric_lookup(team_metrics: pd.DataFrame, side: str, name: str, default=0.0) -> float:
    row = team_metrics[team_metrics["side"] == side]
    if row.empty or name not in row.columns:
        return float(default)
    value = pd.to_numeric(row.iloc[0][name], errors="coerce")
    return float(default if pd.isna(value) else value)


def shot_profile(xg: pd.DataFrame, events: pd.DataFrame) -> Path:
    def xg_value(team: str, col: str) -> float:
        row = xg[xg["team"].astype(str).str.lower() == team.lower()]
        return float(pd.to_numeric(row.iloc[0][col], errors="coerce")) if not row.empty else 0.0

    big = _bool(events.get("big_chance", pd.Series(False, index=events.index)))
    is_shot = _bool(events.get("is_shot", pd.Series(False, index=events.index)))
    pso = _bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
    rows = [
        ("Shots", xg_value(HOME_NAME, "shots"), xg_value(AWAY_NAME, "shots"), "{:.0f}"),
        (
            "Shots on target",
            xg_value(HOME_NAME, "on_target"),
            xg_value(AWAY_NAME, "on_target"),
            "{:.0f}",
        ),
        (
            "Big chances",
            float((big & is_shot & ~pso & events["team_id"].eq(HOME_ID)).sum()),
            float((big & is_shot & ~pso & events["team_id"].eq(AWAY_ID)).sum()),
            "{:.0f}",
        ),
        ("xG", xg_value(HOME_NAME, "xG"), xg_value(AWAY_NAME, "xG"), "{:.2f}"),
        ("xG on target", xg_value(HOME_NAME, "xGoT"), xg_value(AWAY_NAME, "xGoT"), "{:.2f}"),
    ]
    fig, ax = page(
        "Shot Profile",
        "Opta-style bilateral comparison · exact values from full-match shots",
    )
    row_dot_plot(ax, rows)
    fig.text(0.08, 0.075, f"● {HOME_NAME}", color=HOME, fontsize=10, fontweight="bold")
    fig.text(0.18, 0.075, f"◆ {AWAY_NAME}", color=AWAY, fontsize=10, fontweight="bold")
    fig.text(
        0.94,
        0.075,
        "VALUES LEFT · METRIC CENTRE · VALUES RIGHT",
        color=MUTED,
        ha="right",
        fontsize=8.5,
    )
    return save(fig, "01_shot_profile_redesign.png")


def advanced_metrics(team_metrics: pd.DataFrame) -> Path:
    groups = [
        (
            "VOLUME",
            [
                ("Transitions", "transitions", "{:.0f}"),
                ("Deep completions", "deep_completions", "{:.0f}"),
                ("Final-third entries", "final_third_entries", "{:.0f}"),
                ("Box entries", "box_entries", "{:.0f}"),
            ],
        ),
        (
            "EFFICIENCY",
            [
                ("Build-up success", "build_up_success_rate", "{:.1f}%"),
                ("Entry efficiency", "final_third_entry_efficiency", "{:.1f}%"),
                ("Box entry → shot", "box_entry_to_shot_rate", "{:.1f}%"),
                ("Counterpress success", "counterpress_success_rate", "{:.1f}%"),
            ],
        ),
        (
            "VALUE",
            [
                ("Sequence xT", "sequence_xT", "{:.2f}"),
                ("Transition xT", "transition_xT", "{:.2f}"),
                ("Directness", "directness", "{:.1f}%"),
            ],
        ),
        (
            "RISK · LOWER IS BETTER",
            [
                ("Rest-defence vulnerability", "rest_defence_vulnerability", "{:.1f}%"),
                ("Dangerous counters", "rest_defence_dangerous_counters", "{:.0f}"),
                ("Transition exposure", "rest_defence_exposures", "{:.0f}"),
            ],
        ),
    ]
    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    amoled_header(
        fig,
        "Advanced Team Metrics",
        "Volume, efficiency, value and risk separated into four exact-value comparisons",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.785, bottom=0.10, hspace=0.46, wspace=0.46)
    for ax, (group_name, specs) in zip(axes.flat, groups):
        rows = [
            (
                label,
                metric_lookup(team_metrics, "home", key),
                metric_lookup(team_metrics, "away", key),
                fmt,
            )
            for label, key, fmt in specs
        ]
        row_dot_plot(ax, rows, group_name)
    fig.text(0.06, 0.035, f"● {HOME_NAME}", color=HOME, fontsize=10, fontweight="bold")
    fig.text(0.16, 0.035, f"◆ {AWAY_NAME}", color=AWAY, fontsize=10, fontweight="bold")
    fig.text(
        0.94,
        0.035,
        "REAL MATCH EVENTS · CANONICAL MATCH_METRICS",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return save(fig, "02_advanced_metrics_redesign.png")


def _place_goal_labels(ax, goal_marks, curves) -> None:
    """Name each goal where the label covers neither curve nor another label.

    With one side's curve running just above the other's, a label fixed above its
    marker lands on the other line or on the next goal's label. Each label tries a
    ring of positions round its marker, nearest first, and keeps the one that covers
    the fewest curve points and no label already placed; one that had to move away
    is tied back to its marker with a hairline.
    """
    if not goal_marks:
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    scale = fig.dpi / 72.0
    # both step curves as a dense row of pixels: flat run, then the riser
    dots = []
    for minutes, cumulative in curves:
        for i in range(len(minutes) - 1):
            x0, y0 = to_px((minutes[i], cumulative[i]))
            x1, y1 = to_px((minutes[i + 1], cumulative[i + 1]))
            flat = max(int(abs(x1 - x0) / 3), 1)
            rise = max(int(abs(y1 - y0) / 3), 1)
            dots += [(x0 + (x1 - x0) * k / flat, y0) for k in range(flat + 1)]
            dots += [(x1, y0 + (y1 - y0) * k / rise) for k in range(rise + 1)]
    dots = np.asarray(dots)
    marks = np.asarray([to_px((minute, value)) for minute, value, _ in goal_marks])
    frame = ax.get_window_extent(renderer)
    choices = [
        (0, 12, "center", "bottom"),
        (0, -12, "center", "top"),
        (-11, 9, "right", "bottom"),
        (11, -9, "left", "top"),
        (-11, -9, "right", "top"),
        (11, 9, "left", "bottom"),
        (0, 30, "center", "bottom"),
        (0, -30, "center", "top"),
        (-26, 24, "right", "bottom"),
        (26, -24, "left", "top"),
        (-26, -24, "right", "top"),
        (26, 24, "left", "bottom"),
        (0, 50, "center", "bottom"),
        (0, -50, "center", "top"),
    ]
    taken = []
    for index, (minute, value, label) in enumerate(goal_marks):
        best = None
        for rank, (dx, dy, ha, va) in enumerate(choices):
            text = ax.annotate(
                label,
                (minute, value),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                **display(12.5),
            )
            box = text.get_window_extent(renderer)
            text.remove()
            pad = 3 * scale
            x0, y0, x1, y1 = box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad
            on_curve = int(
                (
                    (dots[:, 0] > x0) & (dots[:, 0] < x1) & (dots[:, 1] > y0) & (dots[:, 1] < y1)
                ).sum()
            )
            others = np.delete(marks, index, axis=0)
            on_mark = (
                int(
                    (
                        (others[:, 0] > x0 - 6 * scale)
                        & (others[:, 0] < x1 + 6 * scale)
                        & (others[:, 1] > y0 - 6 * scale)
                        & (others[:, 1] < y1 + 6 * scale)
                    ).sum()
                )
                if len(others)
                else 0
            )
            on_label = sum(x0 < o[2] and x1 > o[0] and y0 < o[3] and y1 > o[1] for o in taken)
            outside = not (x0 >= frame.x0 and x1 <= frame.x1 and y0 >= frame.y0 and y1 <= frame.y1)
            cost = on_label * 1000 + on_mark * 300 + (500 if outside else 0) + on_curve * 8 + rank
            if best is None or cost < best[0]:
                best = (cost, dx, dy, ha, va, (x0, y0, x1, y1))
        _, dx, dy, ha, va, box = best
        taken.append(box)
        ax.annotate(
            label,
            (minute, value),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            color=TEXT,
            zorder=8,
            path_effects=[path_effects.withStroke(linewidth=3, foreground=PANEL)],
            arrowprops=(
                {"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkA": 1, "shrinkB": 7}
                if abs(dy) >= 24
                else None
            ),
            **display(12.5),
        )


def xg_flow(events: pd.DataFrame) -> Path:
    work = events.copy()
    live = ~_bool(work.get("is_penalty_shootout", pd.Series(False, index=work.index)))
    shots = work[live & _bool(work.get("is_shot", pd.Series(False, index=work.index)))].copy()
    shots["xG"] = pd.to_numeric(shots["xG"], errors="coerce").fillna(0).clip(lower=0)
    shots["minute"] = pd.to_numeric(shots["minute"], errors="coerce").fillna(0)
    max_minute = max(90, int(shots["minute"].max()) + 3 if not shots.empty else 90)
    totals = shots.groupby("team_id")["xG"].sum()
    # An own goal is logged as a shot by the team that scored it, which made
    # this header read "18 SHOTS" for a side the cover, the posters and the
    # prose all credited with 17. The row has to stay in `shots` — the goal
    # timeline and the match-state band below are built from it — so only the
    # attempt count drops it. Nobody attempted anything on the opponent's goal.
    shot_counts = (
        shots[~_bool(shots.get("is_own_goal", pd.Series(False, index=shots.index)))]
        .groupby("team_id")
        .size()
    )
    home_total = float(totals.get(HOME_ID, 0.0))
    away_total = float(totals.get(AWAY_ID, 0.0))
    match_goals = (
        shots[_bool(shots.get("is_goal", pd.Series(False, index=shots.index)))]
        .sort_values(["minute", "second"])
        .copy()
    )
    # Own goals count for the opponent, so the scoreline, the match-state band
    # and the timeline all read from the credited team rather than team_id.
    match_goals["_credited_team"] = credited_team(match_goals)
    home_goals = int(match_goals["_credited_team"].eq(HOME_ID).sum())
    away_goals = int(match_goals["_credited_team"].eq(AWAY_ID).sum())

    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    amoled_header(
        fig,
        "Expected Goals Through the Match",
        "Cumulative shot xG · each step is one attempt · large filled markers are goals · shootout excluded",
    )

    # One card holds the curves, so the page reads as a panel with a header
    # rather than a plot on black; the area fill under each curve shows how much
    # of the match each side owned, not only where it ended.
    card = fig.add_axes([0.035, 0.225, 0.93, 0.605])
    card.axis("off")
    card.set_xlim(0, 1)
    card.set_ylim(0, 1)
    card.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0,rounding_size=0.014",
            mutation_aspect=0.595 * 8 / (0.93 * 14),
            facecolor=PANEL,
            edgecolor=GRID,
            linewidth=1.0,
        )
    )
    card.text(0.022, 0.93, "CUMULATIVE xG", color=MUTED, fontsize=9, fontweight="bold", va="center")
    peak = float(shots["xG"].max()) if not shots.empty else 0.0
    card.text(
        0.978,
        0.93,
        f"DOT SIZE = SHOT xG   ·   BIGGEST CHANCE {peak:.2f}",
        color=NEUTRAL,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="center",
    )

    ax = fig.add_axes([0.085, 0.275, 0.735, 0.465])
    ax.set_facecolor("none")
    clean_ax(ax)
    ymax = max(0.5, max(home_total, away_total) * 1.18)
    ax.set_xlim(0, max_minute + 2)
    ax.set_ylim(0, ymax)
    # The top tick label sat on the panel's "CUMULATIVE xG" heading in
    # high-scoring matches; keep tick labels below 88% of the axis.
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= ymax * 0.88])
    ax.grid(axis="y", color=GRID, lw=0.9, alpha=0.9)
    ax.set_axisbelow(True)
    ticks = [m for m in (0, 15, 30, 45, 60, 75, 90) if m <= max_minute]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{m}′" for m in ticks])
    ax.tick_params(labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    from football_analysis.pipeline.match_clock import event_label

    end_labels = []
    goal_marks = []  # (minute, cumulative xG at the goal, label)
    curves = []  # each side's step curve, to keep the goal labels off both
    for team_id, marker in [(HOME_ID, "o"), (AWAY_ID, "s")]:
        team = shots[shots["team_id"].eq(team_id)].sort_values(["minute", "second"])
        minutes = [0.0] + team["minute"].tolist() + [max_minute]
        cumulative = [0.0] + team["xG"].cumsum().tolist()
        cumulative += [cumulative[-1] if cumulative else 0.0]
        color = TEAM_COLOR[team_id]
        ax.step(
            minutes, cumulative, where="post", color=color, lw=3.0, solid_capstyle="round", zorder=3
        )
        ax.fill_between(minutes, cumulative, step="post", color=color, alpha=0.11, zorder=2)
        ax.scatter(
            team["minute"],
            team["xG"].cumsum(),
            s=16 + team["xG"].to_numpy() * 150,
            marker=marker,
            facecolor=BG,
            edgecolor=color,
            linewidth=1.4,
            zorder=4,
        )
        end_labels.append((team_id, cumulative[-1], color))
        # Only goals the team actually scored belong on its own xG curve: an
        # own goal is struck by this team but counts for the opponent.
        team_goals = team[
            _bool(team.get("is_goal", pd.Series(False, index=team.index)))
            & credited_team(team).eq(team_id)
        ]
        for _, goal in team_goals.iterrows():
            upto = team[team["minute"].le(goal["minute"])]["xG"].sum()
            ax.scatter(
                goal["minute"],
                upto,
                s=150,
                facecolor=color,
                edgecolor="white",
                linewidth=1.9,
                zorder=6,
            )
            # The scorer and the minute on the marker, so nothing has to be
            # looked up on a second strip. A missing name leaves the minute.
            surname = _surname(goal.get("player"))[:12]
            label = f"{surname}  {event_label(goal)}" if surname else event_label(goal)
            goal_marks.append((float(goal["minute"]), float(upto), label))
        curves.append((minutes, cumulative))
    ax.axvline(45, color=GRID, lw=1.0, ls=(0, (3, 4)), zorder=1)
    ax.text(45.6, ymax * 0.985, "HT", color=MUTED, fontsize=8.5, fontweight="bold", va="top")
    _place_goal_labels(ax, goal_marks, curves)

    # The totals are the headline of this page: large, in the team colour, with
    # the supporting counts underneath instead of a second row of captions. Two
    # sides that finish level would print one total on the other, so each block
    # (figure and caption) keeps its own height and a hairline ties it to its curve.
    block = ymax * 0.24
    spots = {team_id: total for team_id, total, _ in end_labels}
    if len(end_labels) == 2:
        (id_a, total_a, _), (id_b, total_b, _) = end_labels
        if abs(total_a - total_b) < block:
            upper, lower = (id_a, id_b) if total_a >= total_b else (id_b, id_a)
            middle = (total_a + total_b) / 2
            middle = min(max(middle, ymax * 0.12 + block / 2), ymax * 0.97 - block / 2)
            spots[upper], spots[lower] = middle + block / 2, middle - block / 2
    for team_id, total, color in end_labels:
        shots_n = int(shot_counts.get(team_id, 0))
        got = team_post_shot_xg(events, team_id)
        spot = spots[team_id]
        if abs(spot - total) > ymax * 0.01:
            ax.plot(
                [max_minute + 0.4, max_minute + 2.8],
                [total, spot],
                color=color,
                lw=1.0,
                alpha=0.7,
                clip_on=False,
                zorder=3,
            )
        ax.text(
            max_minute + 3.2,
            spot,
            f"{total:.2f}",
            color=color,
            ha="left",
            va="center",
            clip_on=False,
            **display(34),
        )
        ax.text(
            max_minute + 3.4,
            spot - ymax * 0.085,
            f"xG  ·  {shots_n} shots  ·  xGOT {got:.2f}",
            color=MUTED,
            fontsize=8.5,
            ha="left",
            va="top",
            clip_on=False,
        )
    ax.set_xlabel("MATCH MINUTE", fontsize=8, fontweight="bold", labelpad=8)

    edge = abs(home_total - away_total)
    if edge >= 0.005:
        leader_name = HOME_NAME if home_total >= away_total else AWAY_NAME
        edge_color = HOME if home_total >= away_total else AWAY
        card.text(
            0.5,
            0.93,
            f"{leader_name.upper()}  +{edge:.2f} xG",
            color=edge_color,
            ha="center",
            va="center",
            **display(15),
        )

    state_card = fig.add_axes([0.035, 0.09, 0.93, 0.105])
    state_card.axis("off")
    state_card.set_xlim(0, 1)
    state_card.set_ylim(0, 1)
    state_card.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0,rounding_size=0.02",
            mutation_aspect=0.105 * 8 / (0.93 * 14),
            facecolor=PANEL,
            edgecolor=GRID,
            linewidth=1.0,
        )
    )
    state_card.text(
        0.022, 0.80, "SCORE THROUGH THE MATCH", color=MUTED, fontsize=8.5, fontweight="bold"
    )
    state_ax = fig.add_axes([0.085, 0.108, 0.735, 0.044])
    state_ax.set_xlim(0, max_minute + 2)
    state_ax.set_ylim(0, 1)
    state_ax.axis("off")

    def _state_block(begin, finish, home_now, away_now):
        leader_color = HOME if home_now > away_now else (AWAY if away_now > home_now else "#555555")
        state_ax.add_patch(
            Rectangle(
                (begin, 0.05),
                max(finish - begin, 0.3),
                0.9,
                facecolor=leader_color,
                edgecolor=PANEL,
                lw=1.4,
                alpha=0.55,
            )
        )
        if finish - begin >= 4:
            state_ax.text(
                (begin + finish) / 2,
                0.5,
                f"{home_now}–{away_now}",
                color=TEXT,
                ha="center",
                va="center",
                **display(14),
            )
        elif finish - begin > 0:
            # Too short to hold the score: it goes above the strip instead of
            # nowhere. The two minutes at 2-2 in Paris were a blank grey slot.
            state_ax.text(
                (begin + finish) / 2,
                1.08,
                f"{home_now}–{away_now}",
                color=MUTED,
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    home_score = away_score = 0
    start = 0.0
    for _, goal in match_goals.iterrows():
        end = float(goal["minute"])
        _state_block(start, end, home_score, away_score)
        if int(goal["_credited_team"]) == HOME_ID:
            home_score += 1
        else:
            away_score += 1
        start = end
    _state_block(start, max_minute, home_score, away_score)
    fig.text(0.945, 0.030, "REAL EVENT DATA", ha="right", fontsize=7.5, color=NEUTRAL)
    return save(fig, "03_xg_flow_redesign.png")


def touches(team_metrics: pd.DataFrame) -> Path:
    home_touches = metric_lookup(team_metrics, "home", "touches")
    away_touches = metric_lookup(team_metrics, "away", "touches")
    total = max(home_touches + away_touches, 1)
    home_share = 100 * home_touches / total
    away_share = 100 * away_touches / total
    rows = [
        ("Total touches", home_touches, away_touches, "{:.0f}"),
        ("Share of match touches", home_share, away_share, "{:.1f}%"),
        (
            "Defensive-third share",
            metric_lookup(team_metrics, "home", "touch_def_pct"),
            metric_lookup(team_metrics, "away", "touch_def_pct"),
            "{:.0f}%",
        ),
        (
            "Middle-third share",
            metric_lookup(team_metrics, "home", "touch_mid_pct"),
            metric_lookup(team_metrics, "away", "touch_mid_pct"),
            "{:.0f}%",
        ),
        (
            "Final-third share",
            metric_lookup(team_metrics, "home", "touch_att_pct"),
            metric_lookup(team_metrics, "away", "touch_att_pct"),
            "{:.0f}%",
        ),
    ]
    fig, ax = page(
        "Ball Touches",
        "Opta-style bilateral read · third shares use each team's own touches as denominator",
    )
    row_dot_plot(ax, rows)
    return save(fig, "04_ball_touches_redesign.png")


def xt_per_minute(events: pd.DataFrame) -> Path:
    """Threat built through the match, drawn the way the xG flow is.

    Ninety-eight bars a side and two rolling lines on top of them asked the
    reader to average a bar chart by eye. A cumulative step reads like the xG
    flow beside it: a steep climb is a spell of pressure, a flat run is a side
    with nothing on the ball, and the end of each line is the total.
    """
    from football_analysis.metrics.frame_values import short_name

    work = events[~_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))]
    clock = (
        pd.to_numeric(work["minute"], errors="coerce").fillna(0)
        + pd.to_numeric(work.get("second", 0), errors="coerce").fillna(0) / 60
    )
    threat = pd.to_numeric(work["xT"], errors="coerce").fillna(0).clip(lower=0)
    end = float(max(clock.max(), 90))
    fig = plt.figure(figsize=(14, 8.4), facecolor=BG)
    amoled_header(
        fig,
        "Threat Built Through the Match",
        "Cumulative xT from successful passes and carries · a steep climb is a spell of pressure "
        "· stars are goals",
    )
    fig.text(
        0.94, 0.035, "FULL VISUAL REDESIGN · REAL MATCH DATA", ha="right", fontsize=8, color=MUTED
    )
    ax = fig.add_axes([0.07, 0.14, 0.74, 0.62])
    clean_ax(ax)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    goals = work[_bool(work.get("is_goal", pd.Series(False, index=work.index)))]
    credited = credited_team(goals) if len(goals) else pd.Series(dtype=float)
    totals = {}
    for team_id, colour in ((HOME_ID, HOME), (AWAY_ID, AWAY)):
        mask = work["team_id"].eq(team_id) & threat.gt(0)
        times = clock[mask].sort_values()
        running = threat[times.index].cumsum()
        xs = np.r_[0, times.to_numpy(), end]
        ys = np.r_[0, running.to_numpy(), running.iloc[-1] if len(running) else 0]
        ax.step(xs, ys, where="post", color=colour, lw=2.8)
        ax.fill_between(xs, ys, step="post", color=colour, alpha=0.10)
        totals[team_id] = float(ys[-1])
        for idx, goal in goals[credited.eq(team_id)].iterrows():
            at = float(clock.get(idx, goal["minute"]))
            height = float(np.interp(at, xs, ys))
            ax.scatter(
                [at], [height], marker="*", s=320, color=EVENT_HIGHLIGHT, edgecolor=BG, zorder=5
            )
            ax.annotate(
                f"{int(goal['minute'])}′ {short_name(goal.get('player'))}",
                (at, height),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                color=TEXT,
                fontsize=10,
                fontweight="bold",
            )
    ax.axvline(45, color=MUTED, lw=0.9, ls=(0, (3, 3)))
    ax.text(45.6, 0.97, "HT", color=MUTED, fontsize=9, va="top", transform=ax.get_xaxis_transform())
    ax.set_xlim(0, end)
    ax.set_ylim(bottom=0)
    ticks = list(range(0, int(end) + 1, 15))
    ax.set_xticks(ticks, [f"{m}′" for m in ticks], color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.set_xlabel("Match minute", color=MUTED)
    ax.set_ylabel("Cumulative xT", color=MUTED)
    for row, (team_id, colour, name) in enumerate(
        ((HOME_ID, HOME, HOME_NAME), (AWAY_ID, AWAY, AWAY_NAME))
    ):
        fig.text(0.84, 0.66 - row * 0.2, f"{totals[team_id]:.1f}", color=colour, **display(44))
        fig.text(0.84, 0.62 - row * 0.2, f"{name} · xT built", color=MUTED, fontsize=10)
    return save(fig, "15_xt_per_minute.png")


def xt_map(events: pd.DataFrame, team_id=HOME_ID) -> Path:
    team = events[events["team_id"].eq(team_id)].copy()
    passes = team[team["type"].astype(str).eq("Pass")].copy()
    passes["xT"] = pd.to_numeric(passes["xT"], errors="coerce").fillna(0).clip(lower=0)
    valid = passes.dropna(subset=["x", "y", "end_x", "end_y"])
    heat, xedges, yedges = np.histogram2d(
        valid["x"], valid["y"], bins=[12, 8], range=[[0, 100], [0, 100]], weights=valid["xT"]
    )
    cmap = LinearSegmentedColormap.from_list("xt", [BG, PANEL_2, VALUE])
    fig, ax = page(
        f"xT Map · {TEAM_NAME[team_id]}",
        "Sequential xT scale with only the five highest-value passes highlighted",
    )
    image = ax.imshow(
        heat.T, extent=[0, 100, 0, 100], origin="lower", cmap=cmap, aspect="equal", alpha=0.96
    )
    draw_pitch(ax, line_color="#738090", lw=1.05)
    top = valid.nlargest(5, "xT")
    for _, row in top.iterrows():
        ax.annotate(
            "",
            xy=(row["end_x"], row["end_y"]),
            xytext=(row["x"], row["y"]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=FOCUS,
                lw=2.5,
                mutation_scale=14,
                connectionstyle="arc3,rad=0.03",
            ),
        )
    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.025)
    cbar.outline.set_edgecolor(GRID)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.set_label("Accumulated xT from action origins", color=MUTED, fontsize=9)
    fig.text(0.08, 0.075, "Gold arrows = top five passes by xT added", color=FOCUS, fontsize=9)
    return save(fig, "06_xt_map_france_redesign.png")


def progressive_map(events: pd.DataFrame, team_id=HOME_ID) -> Path:
    mask = progressive_pass_mask(events)
    prog = (
        events[mask & events["team_id"].eq(team_id)]
        .copy()
        .dropna(subset=["x", "y", "end_x", "end_y"])
    )
    prog["xT"] = pd.to_numeric(prog["xT"], errors="coerce").fillna(0)
    fig, ax = page(
        f"Progressive Passes · {TEAM_NAME[team_id]}",
        "Canonical zone-aware distance thresholds · strongest actions highlighted by xT added",
    )
    draw_pitch(ax)
    for _, row in prog.iterrows():
        ax.annotate(
            "",
            xy=(row["end_x"], row["end_y"]),
            xytext=(row["x"], row["y"]),
            arrowprops=dict(arrowstyle="-|>", color=VALUE, alpha=0.20, lw=0.8, mutation_scale=8),
        )
    for _, row in prog.nlargest(10, "xT").iterrows():
        ax.annotate(
            "",
            xy=(row["end_x"], row["end_y"]),
            xytext=(row["x"], row["y"]),
            arrowprops=dict(arrowstyle="-|>", color=FOCUS, alpha=0.95, lw=2.0, mutation_scale=12),
        )
    legend = [
        Line2D(
            [0], [0], color=VALUE, alpha=0.45, lw=2, label=f"All progressive passes ({len(prog)})"
        ),
        Line2D([0], [0], color=FOCUS, lw=2.5, label="Top 10 by xT added"),
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False,
        labelcolor=TEXT,
        fontsize=9,
    )
    return save(fig, "07_progressive_france_redesign.png")


def defensive_activity(events: pd.DataFrame, team_id=HOME_ID) -> Path:
    actions = (
        events[
            events["team_id"].eq(team_id)
            & events["type"]
            .astype(str)
            .isin(["Tackle", "Interception", "BallRecovery", "Clearance", "BlockedShot", "Foul"])
        ]
        .dropna(subset=["x", "y"])
        .copy()
    )
    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    fig.text(
        0.06,
        0.93,
        f"Defensive Activity · {TEAM_NAME[team_id]}",
        fontsize=23,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.06,
        0.885,
        "Density and action type are separated so the heat layer never competes with event colours",
        fontsize=11,
        color=MUTED,
    )
    fig.add_artist(Line2D([0.06, 0.94], [0.84, 0.84], transform=fig.transFigure, color=GRID, lw=1))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.05, right=0.96, top=0.79, bottom=0.13, wspace=0.08)
    cmap = LinearSegmentedColormap.from_list("def", [BG, PANEL_2, VALUE])
    heat, _, _ = np.histogram2d(
        actions["x"], actions["y"], bins=[12, 8], range=[[0, 100], [0, 100]]
    )
    left.imshow(
        heat.T, extent=[0, 100, 0, 100], origin="lower", cmap=cmap, aspect="equal", alpha=0.95
    )
    draw_pitch(left, line_color="#738090", lw=1.0)
    left.set_title(
        "DEFENSIVE DENSITY · ONE SCALE", loc="left", color=MUTED, fontsize=10, fontweight="bold"
    )
    draw_pitch(right)
    marker_map = {
        "Tackle": "o",
        "Interception": "D",
        "BallRecovery": "s",
        "Clearance": "^",
        "BlockedShot": "P",
        "Foul": "X",
    }
    for event_type, marker in marker_map.items():
        subset = actions[actions["type"].astype(str).eq(event_type)]
        if not subset.empty:
            right.scatter(
                subset["x"],
                subset["y"],
                s=54,
                marker=marker,
                color=VALUE,
                edgecolor=BG,
                linewidth=0.8,
                label=f"{event_type} ({len(subset)})",
            )
    right.set_title(
        "ACTION TYPES · SHAPES, NOT SIX COLOURS",
        loc="left",
        color=MUTED,
        fontsize=10,
        fontweight="bold",
    )
    right.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        labelcolor=TEXT,
        fontsize=8,
    )
    fig.text(
        0.94,
        0.035,
        "FULL VISUAL REDESIGN · REAL MATCH DATA",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return save(fig, "08_defensive_activity_france_redesign.png")


def dominance(events: pd.DataFrame) -> Path:
    tmask = touch_mask(events)
    home = events[tmask & events["team_id"].eq(HOME_ID)].dropna(subset=["x", "y"])
    away = events[tmask & events["team_id"].eq(AWAY_ID)].dropna(subset=["x", "y"])
    hh, _, _ = np.histogram2d(home["x"], home["y"], bins=[5, 3], range=[[0, 100], [0, 100]])
    ah, _, _ = np.histogram2d(away["x"], away["y"], bins=[5, 3], range=[[0, 100], [0, 100]])
    total = hh + ah
    share_diff = np.divide(hh - ah, total, out=np.zeros_like(total), where=total > 0)
    cmap = LinearSegmentedColormap.from_list("dom", [AWAY, PANEL_2, HOME])
    fig, ax = page(
        "Dominating Zones",
        "Touch-share difference by zone · diverging scale centred on an even 50/50 split",
    )
    image = ax.imshow(
        share_diff.T,
        extent=[0, 100, 0, 100],
        origin="lower",
        cmap=cmap,
        vmin=-1,
        vmax=1,
        aspect="equal",
    )
    draw_pitch(ax, line_color="#8290A0", lw=1.1)
    for ix in range(5):
        for iy in range(3):
            diff = int(hh[ix, iy] - ah[ix, iy])
            ax.text(
                ix * 20 + 10,
                iy * (100 / 3) + 100 / 6,
                f"{diff:+d}",
                ha="center",
                va="center",
                color=TEXT,
                fontsize=10,
                fontweight="bold",
            )
    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.03, ticks=[-1, 0, 1])
    cbar.ax.set_yticklabels([AWAY_NAME, "Balanced", HOME_NAME])
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_edgecolor(GRID)
    fig.text(
        0.08,
        0.075,
        f"Cell labels = {HOME_NAME} touches minus {AWAY_NAME} touches",
        color=MUTED,
        fontsize=9,
    )
    return save(fig, "09_dominating_zones_redesign.png")


def _pass_network_data(events: pd.DataFrame, players: pd.DataFrame, team_id: int):
    work = events.sort_values(["period", "minute", "second", "event_id"], kind="stable").copy()
    work["clock"] = pd.to_numeric(work["minute"], errors="coerce").fillna(0) * 60 + pd.to_numeric(
        work["second"], errors="coerce"
    ).fillna(0)
    work["next_team"] = work["team_id"].shift(-1)
    work["next_player"] = work["player"].shift(-1)
    work["next_clock"] = work["clock"].shift(-1)
    passes = work[
        work["team_id"].eq(team_id)
        & work["type"].astype(str).eq("Pass")
        & work["outcome"].astype(str).str.lower().eq("successful")
        & work["next_team"].eq(team_id)
        & work["player"].notna()
        & work["next_player"].notna()
        & work["next_clock"].sub(work["clock"]).between(0, 20)
    ].copy()
    passes = passes[passes["player"].astype(str).ne(passes["next_player"].astype(str))]
    touches = events[touch_mask(events) & events["team_id"].eq(team_id)].dropna(
        subset=["player", "x", "y"]
    )
    positions = (
        touches.groupby("player")
        .agg(x=("x", "mean"), y=("y", "mean"), touches=("event_id", "count"))
        .sort_values("touches", ascending=False)
        .head(11)
    )
    names = set(positions.index.astype(str))
    passes = passes[
        passes["player"].astype(str).isin(names) & passes["next_player"].astype(str).isin(names)
    ]
    edges = (
        passes.groupby(["player", "next_player"])
        .size()
        .reset_index(name="passes")
        .sort_values("passes", ascending=False)
        .head(18)
    )
    starter_lookup = (
        players[players["team_id"].eq(team_id)].set_index("name")["is_first_xi"].to_dict()
    )
    return positions, edges, starter_lookup


def pass_network(events: pd.DataFrame, players: pd.DataFrame, team_id=HOME_ID) -> Path:
    positions, edges, starters = _pass_network_data(events, players, team_id)
    fig, ax = page(
        f"Pass Network · {TEAM_NAME[team_id]}",
        "Strongest 18 links only · node size = touches · line width = pass volume",
    )
    draw_pitch(ax)
    max_edge = max(float(edges["passes"].max()) if not edges.empty else 1, 1)
    for _, edge in edges.iterrows():
        if edge["player"] not in positions.index or edge["next_player"] not in positions.index:
            continue
        a, b = positions.loc[edge["player"]], positions.loc[edge["next_player"]]
        width = 0.8 + 5.2 * float(edge["passes"]) / max_edge
        ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color=HOME, lw=width, alpha=0.36, zorder=2)
    max_touch = max(float(positions["touches"].max()) if not positions.empty else 1, 1)
    for name, row in positions.iterrows():
        size = 130 + 560 * float(row["touches"]) / max_touch
        starter = str(starters.get(name, "True")).lower() in {"true", "1", "yes"}
        marker = "o" if starter else "s"
        ax.scatter(
            row["x"],
            row["y"],
            s=size,
            marker=marker,
            color=HOME,
            edgecolor=TEXT,
            linewidth=1.3,
            zorder=4,
        )
        short = _surname(name)
        xoff = 8 if row["x"] < 80 else -8
        ha = "left" if xoff > 0 else "right"
        ax.annotate(
            short,
            (row["x"], row["y"]),
            xytext=(xoff, 9),
            textcoords="offset points",
            ha=ha,
            va="bottom",
            color=TEXT,
            fontsize=8,
            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.7),
            zorder=5,
        )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=HOME,
            markeredgecolor=TEXT,
            markersize=8,
            label="Starter",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=HOME,
            markeredgecolor=TEXT,
            markersize=8,
            label="Substitute",
        ),
        Line2D([0], [0], color=HOME, lw=2, alpha=0.5, label="Fewer passes"),
        Line2D([0], [0], color=HOME, lw=6, alpha=0.5, label="More passes"),
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        labelcolor=TEXT,
        fontsize=8,
    )
    return save(fig, "10_pass_network_france_redesign.png")


def average_positions(events: pd.DataFrame, players: pd.DataFrame, team_id=HOME_ID) -> Path:
    positions, _edges, starters = _pass_network_data(events, players, team_id)
    fig, ax = page(
        f"Average Positions · {TEAM_NAME[team_id]}",
        "No unexplained links · offset labels with short leaders · node size = touches",
    )
    draw_pitch(ax)
    max_touch = max(float(positions["touches"].max()) if not positions.empty else 1, 1)
    offsets = [(8, 10), (-8, 12), (10, -14), (-10, -14)]
    for idx, (name, row) in enumerate(positions.iterrows()):
        size = 120 + 600 * float(row["touches"]) / max_touch
        starter = str(starters.get(name, "True")).lower() in {"true", "1", "yes"}
        marker = "o" if starter else "s"
        ax.scatter(
            row["x"],
            row["y"],
            s=size,
            marker=marker,
            color=HOME,
            edgecolor=TEXT,
            linewidth=1.3,
            zorder=4,
        )
        dx, dy = offsets[idx % len(offsets)]
        ha = "left" if dx > 0 else "right"
        ax.annotate(
            _surname(name),
            (row["x"], row["y"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            color=TEXT,
            fontsize=8,
            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.7),
        )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=HOME,
            markeredgecolor=TEXT,
            markersize=8,
            label="Starter",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=HOME,
            markeredgecolor=TEXT,
            markersize=8,
            label="Substitute",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=HOME,
            markersize=5,
            label="Fewer touches",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=HOME,
            markersize=11,
            label="More touches",
        ),
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        labelcolor=TEXT,
        fontsize=8,
    )
    return save(fig, "11_average_positions_france_redesign.png")


def high_regains(events: pd.DataFrame, team_id=HOME_ID) -> Path:
    regains = high_regain_events(events, team_id).dropna(subset=["x", "y"]).copy()
    fig, ax = page(
        f"High Regains · {TEAM_NAME[team_id]}",
        "Open-play possession regains at x ≥ 60 · event type encoded by shape",
    )
    draw_pitch(ax)
    ax.axvspan(60, 100, color=FOCUS, alpha=0.055)
    ax.axvline(60, color=FOCUS, lw=1.2, ls=(0, (5, 4)))
    marker_map = {"Tackle": "o", "Interception": "D", "BallRecovery": "s"}
    for event_type, marker in marker_map.items():
        subset = regains[regains["type"].astype(str).eq(event_type)]
        if not subset.empty:
            ax.scatter(
                subset["x"],
                subset["y"],
                marker=marker,
                s=85,
                color=VALUE,
                edgecolor=TEXT,
                linewidth=0.9,
                label=f"{event_type} ({len(subset)})",
                zorder=4,
            )
    other = regains[~regains["type"].astype(str).isin(marker_map)]
    if not other.empty:
        ax.scatter(
            other["x"],
            other["y"],
            marker="^",
            s=85,
            color=VALUE,
            edgecolor=TEXT,
            linewidth=0.9,
            label=f"Other controlled regain ({len(other)})",
            zorder=4,
        )
    ax.text(61, 96, "High-regain zone", color=FOCUS, fontsize=9, va="top")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        labelcolor=TEXT,
        fontsize=8,
    )
    return save(fig, "12_high_regains_france_redesign.png")


def summary_board(events: pd.DataFrame, team_metrics: pd.DataFrame, xg: pd.DataFrame) -> Path:
    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    fig.text(0.055, 0.94, "Match Analysis Snapshot", fontsize=24, fontweight="bold", color=TEXT)
    fig.text(
        0.055,
        0.898,
        f"{HOME_NAME} vs {AWAY_NAME} · rebuilt for summary-board size",
        fontsize=11,
        color=MUTED,
    )
    fig.add_artist(
        Line2D([0.055, 0.945], [0.86, 0.86], transform=fig.transFigure, color=GRID, lw=1)
    )
    gs = fig.add_gridspec(
        3, 4, left=0.055, right=0.945, top=0.82, bottom=0.09, hspace=0.5, wspace=0.38
    )
    kpis = [
        ("TRANSITIONS", "transitions", "{:.0f}"),
        ("HIGH REGAINS", "high_regains", "{:.0f}"),
        ("COUNTERPRESS", "counterpress_success_rate", "{:.1f}%"),
        ("SEQUENCE xT", "sequence_xT", "{:.2f}"),
    ]
    for idx, (label, key, fmt) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor(PANEL)
        clean_ax(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        hv = metric_lookup(team_metrics, "home", key)
        av = metric_lookup(team_metrics, "away", key)
        ax.text(
            0.05, 0.78, label, transform=ax.transAxes, color=MUTED, fontsize=8, fontweight="bold"
        )
        ax.text(
            0.05,
            0.38,
            fmt.format(hv),
            transform=ax.transAxes,
            color=TEXT,
            fontsize=19,
            fontweight="bold",
        )
        ax.text(
            0.55,
            0.38,
            fmt.format(av),
            transform=ax.transAxes,
            color=TEXT,
            fontsize=19,
            fontweight="bold",
        )
        ax.text(0.05, 0.10, HOME_NAME, transform=ax.transAxes, color=MUTED, fontsize=7)
        ax.text(0.55, 0.10, AWAY_NAME, transform=ax.transAxes, color=MUTED, fontsize=7)

    flow_ax = fig.add_subplot(gs[1:, :2])
    clean_ax(flow_ax)
    flow_ax.grid(axis="y", color=GRID, lw=0.7)
    live = ~_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
    shots = events[live & _bool(events.get("is_shot", pd.Series(False, index=events.index)))].copy()
    shots["xG"] = pd.to_numeric(shots["xG"], errors="coerce").fillna(0).clip(lower=0)
    max_min = max(90, int(pd.to_numeric(shots["minute"], errors="coerce").max()) + 2)
    for team_id, ls in [(HOME_ID, "-"), (AWAY_ID, (0, (7, 4)))]:
        team = shots[shots["team_id"].eq(team_id)].sort_values(["minute", "second"])
        vals = [0.0] + team["xG"].cumsum().tolist()
        mins = [0.0] + team["minute"].tolist()
        flow_ax.step(
            mins + [max_min],
            vals + [vals[-1]],
            where="post",
            color=TEAM_COLOR[team_id],
            lw=2.5,
            ls=ls,
        )
        flow_ax.text(
            max_min + 1,
            vals[-1],
            f"{TEAM_NAME[team_id]} {vals[-1]:.2f}",
            color=TEAM_COLOR[team_id],
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    flow_ax.set_title("CUMULATIVE xG", loc="left", color=MUTED, fontsize=9, fontweight="bold")
    flow_ax.set_xlim(0, max_min + 14)
    flow_ax.tick_params(labelsize=8)

    comp_ax = fig.add_subplot(gs[1:, 2:])
    rows = [
        (
            "Deep completions",
            metric_lookup(team_metrics, "home", "deep_completions"),
            metric_lookup(team_metrics, "away", "deep_completions"),
            "{:.0f}",
        ),
        (
            "Entry efficiency",
            metric_lookup(team_metrics, "home", "final_third_entry_efficiency"),
            metric_lookup(team_metrics, "away", "final_third_entry_efficiency"),
            "{:.1f}%",
        ),
        (
            "Transition xT",
            metric_lookup(team_metrics, "home", "transition_xT"),
            metric_lookup(team_metrics, "away", "transition_xT"),
            "{:.2f}",
        ),
        (
            "Rest-defence risk",
            metric_lookup(team_metrics, "home", "rest_defence_vulnerability"),
            metric_lookup(team_metrics, "away", "rest_defence_vulnerability"),
            "{:.1f}%",
        ),
    ]
    row_dot_plot(comp_ax, rows, "TACTICAL COMPARISON")
    fig.text(
        0.945,
        0.035,
        "NATIVE COMPACT CHARTS · NO FULL-PAGE SCREENSHOTS",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return save(fig, "13_summary_board_redesign.png")


def export_metrics(team_metrics: pd.DataFrame, player_metrics: pd.DataFrame) -> tuple[Path, Path]:
    team_path = OUT_DIR / "team_advanced_metrics_real_data.csv"
    player_path = OUT_DIR / "player_sequence_metrics_real_data.csv"
    team_metrics.to_csv(team_path, index=False, encoding="utf-8-sig")
    player_metrics.to_csv(player_path, index=False, encoding="utf-8-sig")
    return team_path, player_path


def comparisons(new_paths: list[Path]) -> list[Path]:
    mapping = [
        ("11_shot_comparison.png", new_paths[0], "Shot profile"),
        ("41_transition_summary.png", new_paths[1], "Advanced metrics"),
        ("1_xg_flow.png", new_paths[2], "xG flow"),
        ("20_possession.png", new_paths[3], "Ball touches"),
        ("23_xt_per_minute.png", new_paths[4], "xT per minute"),
        ("7_xt_map_home.png", new_paths[5], "xT map"),
        ("24_progressive_home.png", new_paths[6], "Progressive passes"),
        ("28_defensive_hm_home.png", new_paths[7], "Defensive activity"),
        ("33_dominating_zone.png", new_paths[8], "Dominating zones"),
        ("5_pass_network_home.png", new_paths[9], "Pass network"),
        ("31_avg_position_home.png", new_paths[10], "Average positions"),
        ("36_high_turnovers_home.png", new_paths[11], "High regains"),
        ("board_08_pressing_20260719_093127.png", new_paths[12], "Summary board"),
    ]
    results: list[Path] = []
    for idx, (old_name, new_path, label) in enumerate(mapping, start=1):
        old_path = BASELINE_DIR / old_name
        if not old_path.exists() or not new_path.exists():
            continue
        old_img = plt.imread(old_path)
        new_img = plt.imread(new_path)
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=BG)
        fig.suptitle(
            f"{label} · Before / Preview", color=TEXT, fontsize=20, fontweight="bold", y=0.97
        )
        for ax, img, title in zip(
            axes, [old_img, new_img], ["BEFORE · CURRENT OUTPUT", "PREVIEW · REAL DATA"]
        ):
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(title, color=MUTED, fontsize=11, fontweight="bold", pad=10)
        fig.subplots_adjust(left=0.015, right=0.985, top=0.91, bottom=0.02, wspace=0.035)
        path = COMPARE_DIR / f"{idx:02d}_{label.lower().replace(' ', '_')}_before_after.png"
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
        results.append(path)
    return results


def comparison_pdf(comparison_paths: list[Path]) -> Path:
    pdf_path = OUT_DIR / "visual_redesign_before_after.pdf"
    with PdfPages(pdf_path) as pdf:
        for path in comparison_paths:
            img = plt.imread(path)
            fig = plt.figure(figsize=(16, 9), facecolor=BG)
            ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig, dpi=120, facecolor=BG)
            plt.close(fig)
    return pdf_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    theme()
    events, players, xg, team_metrics, player_metrics = load_data()
    export_metrics(team_metrics, player_metrics)
    new_paths = [
        shot_profile(xg, events),
        advanced_metrics(team_metrics),
        xg_flow(events),
        touches(team_metrics),
        xt_per_minute(events),
        xt_map(events),
        progressive_map(events),
        defensive_activity(events),
        dominance(events),
        pass_network(events, players),
        average_positions(events, players),
        high_regains(events),
        summary_board(events, team_metrics, xg),
    ]
    comparison_paths = comparisons(new_paths)
    pdf_path = comparison_pdf(comparison_paths)
    print(f"Generated {len(new_paths)} redesigned visuals")
    print(f"Generated {len(comparison_paths)} before/after comparisons")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
