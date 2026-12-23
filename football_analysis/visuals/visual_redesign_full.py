from __future__ import annotations

from football_analysis.paths import PROJECT_ROOT

import colorsys
import gc
import hashlib
import json
import math
import os

from football_analysis.metrics.frame_values import surname as _surname
from football_analysis.metrics import printed
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patheffects as path_effects
from matplotlib import colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Patch, Polygon, Rectangle, Wedge
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from football_analysis.visuals.visualization_components import (
    slope_label_offsets,
    C_AWAY,
    C_HOME,
    EVENT_FAILURE,
    EVENT_HIGHLIGHT,
    EVENT_NEUTRAL,
    EVENT_SUCCESS,
    FAILURE_DASH,
    HIGHLIGHT_LABEL,
    IS_LIGHT_THEME,
    PITCH_LINE,
    QUIET_DASH,
    SHOT_BLOCKED,
    SHOT_GOAL,
    SHOT_MISS,
    SHOT_POST,
    SHOT_SAVED,
    USE_REAL_TEAM_KIT_COLORS,
    label_outline,
    network_link_palette,
    text_on_fill,
)

from football_analysis.visuals import crests, report_board
from football_analysis.visuals import visual_redesign_preview as base
from football_analysis.visuals.typography import display
from football_analysis.metrics.match_metrics import (
    BOX_X,
    FINAL_THIRD_X,
    LABEL_BALL_WINNING,
    ball_won_events,
    defensive_height_m,
    advanced_metrics_frames,
    defensive_line_height,
    duel_map,
    elapsed_match_seconds,
    event_period_order,
    goalkeeper_distribution,
    goalkeeper_shot_stopping,
    line_breaking_passes,
    pass_length_profile,
    play_order,
    average_positions as team_average_positions,
    field_tilt_timeline,
    goal_origin_chains,
    pitch_control,
    pressing_triggers,
    receptions_between_lines,
    rest_defence_structure,
    second_ball_recovery,
    sequence_typology,
    substitution_impact,
    switches_of_play,
    time_to_progress,
    player_action_value,
    post_shot_xg,
    press_resistance,
    DEAD_BALL_SITUATIONS,
    set_piece_breakdown,
    team_compactness,
    turnover_events,
    win_probability,
    xg_momentum,
    build_possessions,
    box_entry_mask,
    cross_mask,
    deep_completion_mask,
    defensive_block_events,
    defensive_blocks_count,
    final_third_entry_mask,
    fouls_committed_count,
    fouls_committed_mask,
    high_regain_events,
    possession_ids_for,
    progressive_pass_mask,
    touch_mask,
)
from football_analysis.reports.match_report import compute_ppda_both


ROOT = PROJECT_ROOT
MATCH_KEY = "France_vs_England_4-6"
OUT = ROOT / "output" / MATCH_KEY
DATA = ROOT / "sample_data" / MATCH_KEY

BG = base.BG
PANEL = base.PANEL
PANEL_2 = base.PANEL_2
TEXT = base.TEXT
MUTED = base.MUTED
GRID = base.GRID
HOME = base.HOME
AWAY = base.AWAY
VALUE = base.VALUE
FOCUS = base.FOCUS
NEUTRAL = base.NEUTRAL
# The went-off ring is drawn in FOCUS, which is white on AMOLED and petrol on
# paper. Keep the legend wording honest per theme.
_FOCUS_WORD = "petrol" if IS_LIGHT_THEME else "white"
# Translucent shaded regions lose presence on a light page; lift their alpha.
_SHADE_ALPHA = 0.24 if IS_LIGHT_THEME else 0.16
# Five lanes, five hues, left to right across the page. Away from red and sky
# blue so no lane reads as a team, and darker on the light page.
ZONE_LANE_COLOURS = (
    ("#7A4FD8", "#1F7BD8", "#0E9486", "#C98A00", "#D2452F")
    if IS_LIGHT_THEME
    else ("#A77BFF", "#4EA8FF", "#2FD3BE", "#FFC247", "#FF7A5C")
)
_HATCH_ALPHA = 0.20 if IS_LIGHT_THEME else 0.13

HOME_ID = base.HOME_ID
AWAY_ID = base.AWAY_ID
HOME_NAME = base.HOME_NAME
AWAY_NAME = base.AWAY_NAME
TEAM_COLOR = base.TEAM_COLOR
TEAM_NAME = base.TEAM_NAME
MATCH_SCORE = "4-6"

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

# Overlay accents for marks drawn on top of a team-colour heatmap.
_HEATMAP_ACCENT_WARM = "#FFC23C"
_HEATMAP_ACCENT_COOL = "#38BDF8"


def _safe_slug(value: str) -> str:
    """Return a filesystem-safe, stable slug for team-labelled exports."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(value or "team").strip().lower())
    return slug.strip("_") or "team"


def _team_slug(team_id: int) -> str:
    return _safe_slug(TEAM_NAME.get(team_id, str(team_id)))


def _display_score(value: object) -> str:
    """Normalize provider score strings such as ``*1 : 0`` for headers."""
    numbers = re.findall(r"\d+", str(value or ""))
    if len(numbers) >= 2:
        return f"{numbers[0]} — {numbers[1]}"
    return str(value or "-").lstrip("*").strip()


def _team_series_palette(team_color: str) -> tuple[str, str]:
    """Return primary and secondary shades from one team's identity colour."""
    primary = team_color
    try:
        primary_rgb = np.asarray(mcolors.to_rgb(primary), dtype=float)
    except ValueError:
        primary = "#94A3B8"
        primary_rgb = np.asarray(mcolors.to_rgb(primary), dtype=float)
    # A light tint stays recognisably within the same team identity while
    # separating origins from destinations on the pure-black background.
    secondary_rgb = primary_rgb * 0.58 + np.ones(3) * 0.42
    return mcolors.to_hex(primary_rgb), mcolors.to_hex(secondary_rgb)


# Minimum contrast a drawn mark must reach against the page. WCAG puts the
# floor for small text at 4.5:1, and the club colour is also the colour of names,
# figures and one-pixel links on these pages, so it has to clear that one.
MARK_CONTRAST_FLOOR = 4.5
DARK_PAGE = "#030616"  # the default page, whatever theme this process draws
FIXED_PAIR = ("#2F5BFF", "#FFD400")  # the approved roles on that page
# The least difference, in OKLab x100, at which two fills read as two colours.
TEAM_COLOUR_GAP = 15.0


def _relative_luminance(rgb) -> float:
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_on_bg(rgb, page: str | None = None) -> float:
    ground = _relative_luminance(mcolors.to_rgb(page or BG))
    bright, dark = sorted((_relative_luminance(rgb), ground))
    return (dark + 0.05) / (bright + 0.05)


def lift_to_floor(color: str, floor: float = MARK_CONTRAST_FLOOR, page: str | None = None) -> str:
    """Move a colour's lightness until it clears the floor, keeping its hue.

    Real kit colours are frequently dark — navy, claret, maroon, near-black.
    Drawn unmodified on a pure black page they measure under 2:1: PSG's
    #004170 rendered at 1.99 and Aston Villa's #7A003C at 1.89, roughly half
    the readable minimum, which is why arrows and network links looked muted.
    Hue and saturation are preserved, so the side is still recognisably itself.

    Which way lightness moves is decided by the page, not assumed. Written for
    the black page it only ever searched upward, which is correct there and
    exactly wrong on the light one: Manchester City's #6CABDD and Juventus'
    #DCE3EC were both driven to pure white against #F5F5F5, a contrast of
    1.09, and disappeared. A light page needs the same colours darkened.
    """
    page = page or BG
    if color in FIXED_PAIR and _relative_luminance(mcolors.to_rgb(page)) < 0.5:
        return color  # approved for the dark page as it is; not a kit
    try:
        rgb = mcolors.to_rgb(color)
    except ValueError:
        return color
    if _contrast_on_bg(rgb, page) >= floor:
        # Returned verbatim, not round-tripped through to_hex, so a colour that
        # already reads keeps the exact string the palette defined — including
        # its case, which callers compare against.
        return color

    hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
    # Move away from the page: brighten on a dark ground, darken on a light one.
    target = 0.0 if _relative_luminance(mcolors.to_rgb(page)) > 0.5 else 1.0
    # ``far`` is the end known to satisfy the floor, ``near`` the end known not
    # to; which of the two is numerically larger depends on the page.
    near, far = lightness, target
    for _ in range(24):
        mid = (near + far) / 2
        if _contrast_on_bg(colorsys.hls_to_rgb(hue, mid, saturation), page) >= floor:
            far = mid
        else:
            near = mid

    # The search runs on floats, but the returned colour is an 8-bit hex. That
    # rounding can drop the result a hundredth under the floor, which makes a
    # second call move it again — so step until the *rounded* value clears.
    step = 0.004 if target > lightness else -0.004
    for _ in range(12):
        hex_value = mcolors.to_hex(colorsys.hls_to_rgb(hue, far, saturation))
        if _contrast_on_bg(mcolors.to_rgb(hex_value), page) >= floor or far == target:
            return hex_value
        far = float(np.clip(far + step, 0.0, 1.0))
    return hex_value


def _oklab(color: str) -> np.ndarray:
    channels = np.asarray(mcolors.to_rgb(color), dtype=float)
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    cones = np.cbrt(
        np.array(
            [
                [0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005],
            ]
        )
        @ linear
    )
    return (
        np.array(
            [
                [0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660],
            ]
        )
        @ cones
    )


def drawn_apart(first: str, second: str) -> bool:
    """True when two club colours still read as two colours once both are lifted.

    Always on the dark page: a package keeps one pair for both of its copies, so
    a light build must not choose another.
    """
    lifted = (lift_to_floor(colour, page=DARK_PAGE) for colour in (first, second))
    gap = np.subtract(*(_oklab(colour) for colour in lifted))
    return float(np.linalg.norm(gap)) * 100 >= TEAM_COLOUR_GAP


def _team_mark_color(team_id: int) -> str:
    """The team's colour as drawn on the pitch, lifted to stay legible.

    The chrome — headers, rules, panel text — keeps the exact kit value,
    because it sits on a panel rather than on the black ground.
    """
    return lift_to_floor(TEAM_COLOR.get(team_id, "#94A3B8"))


def _on_team_heatmap_accent(team_color: str) -> str:
    """Return an accent that stays visible ON a team-colour heatmap.

    Heatmap ramps run black → team colour, so any overlay drawn in the team's
    own colour disappears into the hot cells. Pick a hue far from the team's
    instead: amber by default, cyan when the team itself is warm/amber.
    """
    try:
        team_rgb = np.asarray(mcolors.to_rgb(team_color), dtype=float)
    except ValueError:
        return _HEATMAP_ACCENT_WARM
    warm = np.asarray(mcolors.to_rgb(_HEATMAP_ACCENT_WARM), dtype=float)
    if float(np.linalg.norm(team_rgb - warm)) < 0.45:
        return _HEATMAP_ACCENT_COOL
    return _HEATMAP_ACCENT_WARM


def _team_density_palette(team_id: int) -> tuple[str, str, str]:
    """Sequential heatmap palette anchored to the visual's own team role."""
    return BG, PANEL_2, _team_mark_color(team_id)


def _resolve_fixture_colors(match_info: dict) -> tuple[str, str]:
    """Pick the two display colours for a fixture.

    Kit mode uses the colours the caller resolved (``home_color`` /
    ``away_color``), but only when both are present, parseable and visibly
    different from each other — a renderer that draws two sides in the same
    colour is worse than one that ignores the kits. Anything short of that
    falls back to the fixed role pair.
    """
    if not USE_REAL_TEAM_KIT_COLORS:
        return C_HOME, C_AWAY

    home = str(match_info.get("home_color") or "").strip()
    away = str(match_info.get("away_color") or "").strip()
    if not home or not away:
        return C_HOME, C_AWAY
    try:
        home_rgb = np.asarray(mcolors.to_rgb(home), dtype=float)
        away_rgb = np.asarray(mcolors.to_rgb(away), dtype=float)
    except ValueError:
        return C_HOME, C_AWAY
    if float(np.linalg.norm(home_rgb - away_rgb)) < 0.22:
        return C_HOME, C_AWAY
    # Return the caller's own strings, not a normalised form: downstream code
    # and tests compare these against the palette constants by value.
    return home, away


def configure_match(match_info: dict, output_dir: Path | str) -> None:
    """Inject one fixture's identity into the reusable AMOLED renderer.

    The sample renderer originally carried France/England module constants.
    Production calls now configure the same renderer from parsed match data,
    so every fixture receives the new identity rather than the legacy path.
    """
    global OUT, MATCH_KEY, MATCH_SCORE, FACTS
    FACTS = None
    global HOME_ID, AWAY_ID, HOME_NAME, AWAY_NAME, HOME, AWAY
    global TEAM_COLOR, TEAM_NAME

    HOME_ID = int(match_info["home_id"])
    AWAY_ID = int(match_info["away_id"])
    HOME_NAME = str(match_info.get("home_name") or "Home")
    AWAY_NAME = str(match_info.get("away_name") or "Away")
    # In kit mode each side keeps the real colours the caller resolved through
    # choose_matchup_colors (already clash- and contrast-checked). In roles mode
    # the visual roles are fixed instead: first-listed team is electric blue,
    # second-listed team is true yellow, for every fixture.
    # Lift once, here, rather than at each draw call. Most visuals reach for the
    # HOME/AWAY globals directly instead of going through _team_mark_color, so
    # lifting only there left arrows, bars and heatmap ramps on the raw kit
    # value — PSG's navy measured 1.99:1 against the black page and Aston
    # Villa's claret 1.89:1, against a readable minimum of 3.
    raw_home, raw_away = _resolve_fixture_colors(match_info)
    HOME, AWAY = (lift_to_floor(colour) for colour in (raw_home, raw_away))
    # The report cover draws kit colour inside its bars, where the colour the
    # club wears is the point, rather than the one lifted for text on the page.
    # It also names the venue, the managers and the shape, which only the parse
    # knows; build_pdf passes both on.
    global _MATCH_INFO, _KIT_COLORS
    _MATCH_INFO = dict(match_info or {})
    _KIT_COLORS = (raw_home, raw_away)
    MATCH_SCORE = _display_score(match_info.get("score"))
    OUT = Path(output_dir).resolve()
    MATCH_KEY = OUT.name
    TEAM_COLOR = {HOME_ID: HOME, AWAY_ID: AWAY}
    TEAM_NAME = {HOME_ID: HOME_NAME, AWAY_ID: AWAY_NAME}
    # A new build of this folder: start the record of which facts each artefact
    # prints (printed_metrics.json) afresh.
    printed.begin(OUT)

    # Shared sample helpers draw comparison pages and headers from their own
    # module globals, so update them at the same configuration boundary.
    base.MATCH_INFO = _MATCH_INFO
    base.HOME_ID = HOME_ID
    base.AWAY_ID = AWAY_ID
    base.HOME_NAME = HOME_NAME
    base.AWAY_NAME = AWAY_NAME
    base.HOME = HOME
    base.AWAY = AWAY
    base.TEAM_COLOR = {HOME_ID: base.HOME, AWAY_ID: base.AWAY}
    base.TEAM_NAME = dict(TEAM_NAME)
    base.MATCH_SCORE = MATCH_SCORE.replace("-", "—")
    base.MATCH_KEY = MATCH_KEY
    base.OUT_DIR = OUT
    base.COMPARE_DIR = OUT / "comparisons"


# The package's facts record (facts.json), set once per package build by
# generate_match_package and cleared by configure_match, so a board never reads
# a record left over from another match. None means "no record": every board then
# computes its numbers from the events as before.
FACTS: dict | None = None


def _fact(team_id, metric: str, computed):
    """facts.json's value of ``metric`` for the side, else ``computed``.

    A board states a number the record also holds (the title's shot count, the
    KPI's xG); it reads the record so the board, the article and the story slides
    quote one figure. Where the record is missing, or has no value for the id (an
    older package), the board's own count stands.
    """
    side = "home" if team_id == HOME_ID else "away"
    recorded = (((FACTS or {}).get("sides") or {}).get(side) or {}).get(metric)
    if recorded is None:
        return computed
    # Held for the board being drawn; save() names it (printed_metrics.json).
    printed.pend(metric, side, recorded)
    return recorded


def use_package_facts() -> None:
    """Read facts.json from the configured package folder into ``FACTS``."""
    global FACTS
    from football_analysis.metrics.facts import load_facts

    FACTS = load_facts(OUT)


def as_bool(series: pd.Series) -> pd.Series:
    return base._bool(series)


def load_all():
    return base.load_data()


def attack_xy(x, y):
    """Pitch coordinates for a board that attacks up the page.

    The feed numbers the width from the attacking side's RIGHT touchline: a right
    winger's touches average y near 18 and a left back's near 81. Drawn
    straight, a side's right flank landed on the left of every board that used
    this, the mirror image of the pass network beside it and of the lane names
    the rest of the package uses. The lateral axis is corrected here, once, so
    the right flank is on the right of the page everywhere.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    display_x = (50.0 - y_arr) * (PITCH_WIDTH / 100.0)
    display_y = x_arr * (PITCH_LENGTH / 100.0)
    return display_x, display_y


def player_position_xy(x, y):
    """Display positional maps with the provider's lateral axis corrected."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    display_x = (50.0 - y_arr) * (PITCH_WIDTH / 100.0)
    display_y = x_arr * (PITCH_LENGTH / 100.0)
    return display_x, display_y


def pitch_axes(title: str, subtitle: str):
    fig = plt.figure(figsize=(12, 9), facecolor=BG)
    active_team = (
        HOME_NAME
        if HOME_NAME.lower() in title.lower()
        else (AWAY_NAME if AWAY_NAME.lower() in title.lower() else None)
    )
    base.amoled_header(fig, title, subtitle, active_team=active_team)
    pitch = fig.add_axes([0.075, 0.105, 0.48, 0.72])
    side = fig.add_axes([0.615, 0.145, 0.325, 0.62])
    side.set_facecolor(PANEL)
    for spine in side.spines.values():
        spine.set_color(GRID)
    side.set_xticks([])
    side.set_yticks([])
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    fig.text(
        0.945,
        0.035,
        "FULL VISUAL REDESIGN · REAL MATCH DATA",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return fig, pitch, side


def draw_long_pitch(ax, line_color=PITCH_LINE, lw=1.15):
    half_w = PITCH_WIDTH / 2
    ax.set_xlim(-half_w - 5, half_w + 5)
    ax.set_ylim(-3, PITCH_LENGTH + 3)
    ax.set_aspect("equal")
    ax.add_patch(
        Rectangle((-half_w, 0), PITCH_WIDTH, PITCH_LENGTH, fill=False, ec=line_color, lw=lw)
    )
    ax.plot([-half_w, half_w], [PITCH_LENGTH / 2, PITCH_LENGTH / 2], color=line_color, lw=lw)
    ax.add_patch(
        Circle((0, PITCH_LENGTH / 2), PITCH_LENGTH * 0.0915, fill=False, ec=line_color, lw=lw)
    )
    penalty_w = PITCH_WIDTH * 0.595
    six_w = PITCH_WIDTH * 0.265
    box_l = PITCH_LENGTH * 0.157
    six_l = PITCH_LENGTH * 0.052
    for y0, direction in [(0, 1), (PITCH_LENGTH, -1)]:
        ax.add_patch(
            Rectangle(
                (-penalty_w / 2, y0 if direction > 0 else y0 - box_l),
                penalty_w,
                box_l,
                fill=False,
                ec=line_color,
                lw=lw,
            )
        )
        ax.add_patch(
            Rectangle(
                (-six_w / 2, y0 if direction > 0 else y0 - six_l),
                six_w,
                six_l,
                fill=False,
                ec=line_color,
                lw=lw,
            )
        )
        spot_y = y0 + direction * PITCH_LENGTH * 0.105
        ax.scatter([0], [spot_y], s=7, color=line_color)
        arc_center = y0 + direction * box_l
        if direction > 0:
            ax.add_patch(Arc((0, spot_y), 18.3, 18.3, theta1=37, theta2=143, ec=line_color, lw=lw))
        else:
            ax.add_patch(Arc((0, spot_y), 18.3, 18.3, theta1=217, theta2=323, ec=line_color, lw=lw))
    ax.annotate(
        "ATTACK",
        xy=(0, PITCH_LENGTH + 1.5),
        ha="center",
        va="bottom",
        color=FOCUS,
        fontsize=8,
        fontweight="bold",
    )
    ax.axis("off")


def crop_to_attack(pitch, side, low, bottom_in=1.1):
    """Show only the pitch from ``low`` (a distance up the pitch) to the goal line.

    Boards about the attacking end drew the whole pitch and used its last third,
    so most of the picture was empty grass and every mark was small. The pitch is
    cropped, widened, and the figure is cut down to fit it, so the part that
    holds data is larger and nothing below it is blank.

    ``bottom_in`` is the room, in inches, kept under the pitch for a key or a
    strip. Returns the figure fraction where the pitch now ends.
    """
    # Room above the goal line for the ATTACK label, which otherwise rose into
    # the header on a full-height pitch.
    top = PITCH_LENGTH + 7.0
    # Always the whole pitch. A cropped attacking half made the marks larger,
    # but it cut the reader off from where each move began and from the half
    # being defended, and boards did not match each other's framing. The
    # layout below still fits the figure to the pitch it draws.
    low = -3.0
    pitch.set_ylim(low, top)
    figure = pitch.figure
    fig_w = figure.get_size_inches()[0]
    span_x = (PITCH_WIDTH / 2 + 5) * 2
    width = 0.57
    pitch_in = min(6.4, width * fig_w * (top - low) / span_x)
    header_in = 1.45
    height_in = header_in + pitch_in + bottom_in
    figure.set_size_inches(fig_w, height_in)
    pitch_top = 1 - header_in / height_in
    pitch_bottom = pitch_top - pitch_in / height_in
    pitch.set_position([0.04, pitch_bottom, width, pitch_in / height_in])
    side.set_position([0.65, pitch_bottom, 0.295, pitch_in / height_in])
    return pitch_bottom


def side_title(ax, text: str):
    ax.text(0.07, 0.94, text.upper(), color=MUTED, fontsize=9, fontweight="bold", va="top")
    ax.plot([0.07, 0.93], [0.89, 0.89], color=GRID, lw=1)


def side_kpis(ax, items: list[tuple[str, str]], start=0.82, gap=0.14) -> float:
    """Draw the stacked KPI block and return the y its last value reaches.

    Callers used to place the next section at a hand-picked y, which held only
    for the number of KPIs they happened to have when it was written: a fourth
    KPI pushed its 16pt value straight through the heading below it. Returning
    the bottom lets the next block start from where this one actually ended.
    """
    bottom = start
    for idx, (label, value) in enumerate(items):
        y = start - idx * gap
        if y < 0.06:
            break
        ax.text(0.08, y, label.upper(), color=MUTED, fontsize=7.5, fontweight="bold", va="top")
        ax.text(0.08, y - 0.046, str(value), color=TEXT, va="top", **display(21))
        bottom = y - 0.055 - 0.045  # value baseline plus its own height
    return bottom


def pitch_legend(ax, items, ncol: int | None = None, y: float = -0.075):
    """Draw a key beneath a pitch for anything the marks encode.

    ``items`` are (kind, colour, label) where kind is "patch" for a filled
    swatch, or any matplotlib marker string for a point. Several visuals used
    colour or shape to carry meaning and then never said what the meaning was —
    a reader looking at Pitch Control had no way to learn that blue is one side,
    silver the other, and dark the space neither held.
    """
    handles = []
    for kind, colour, label in items:
        if kind == "patch":
            # A near-black swatch on a black page is invisible without an
            # outline — the "contested" key read as a gap in the legend.
            handles.append(
                Patch(facecolor=colour, edgecolor=EVENT_NEUTRAL, linewidth=0.7, label=label)
            )
        else:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker=kind,
                    markerfacecolor=colour,
                    markeredgecolor=BG,
                    markeredgewidth=0.9,
                    markersize=7,
                    label=label,
                )
            )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol or min(len(handles), 4),
        frameon=False,
        labelcolor=TEXT,
        fontsize=7.5,
        handletextpad=0.6,
        columnspacing=1.8,
    )


def side_rows(
    ax,
    rows: list[tuple[str, str]],
    start=0.82,
    gap=0.085,
    value_color=TEXT,
    label_color=TEXT,
    label_weight="normal",
):
    for idx, (label, value) in enumerate(rows):
        y = start - idx * gap
        if y < 0.04:
            break
        ax.text(
            0.08,
            y,
            str(label),
            color=label_color,
            fontsize=8.5,
            fontweight=label_weight,
            va="center",
        )
        ax.text(
            0.92,
            y,
            str(value),
            color=value_color,
            fontsize=8.5,
            fontweight="bold",
            ha="right",
            va="center",
        )
        ax.plot([0.08, 0.92], [y - gap * 0.45, y - gap * 0.45], color=GRID, lw=0.55, alpha=0.7)


def save(fig, filename: str) -> Path:
    printed.attach(filename)
    if getattr(fig, "_report_page", False):
        # Drawn on the report page (report_board): the canvas is the picture.
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / filename
        try:
            fig.savefig(path, dpi=report_board.DPI, facecolor=report_board.PAGE)
        finally:
            fig.clear()
            plt.close(fig)
            gc.collect()
        return path
    if not getattr(fig, "_amoled_header_applied", False):
        candidates = []
        for item in fig.texts:
            try:
                if item.get_visible() and item.get_position()[1] >= 0.84:
                    candidates.append(item)
            except Exception:
                continue
        title_item = max(candidates, key=lambda item: float(item.get_fontsize()), default=None)
        title = (
            title_item.get_text()
            if title_item is not None
            else filename.rsplit(".", 1)[0].replace("_", " ").title()
        )
        subtitle_items = [
            item for item in candidates if item is not title_item and item.get_text().strip()
        ]
        subtitle = (
            subtitle_items[0].get_text()
            if subtitle_items
            else f"{HOME_NAME} vs {AWAY_NAME} · real match data"
        )
        for item in candidates:
            item.set_visible(False)
        active_team = (
            HOME_NAME
            if HOME_NAME.lower() in title.lower()
            else (AWAY_NAME if AWAY_NAME.lower() in title.lower() else None)
        )
        base.amoled_header(fig, title, subtitle, active_team=active_team)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / filename
    from football_analysis.visuals.visual_guide import guide
    import textwrap

    fig.text(0.055, -0.015, textwrap.fill(guide(filename), 140), color=MUTED, fontsize=9, va="top")
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.16, facecolor=BG)
    finally:
        # Long match packages can contain 70+ figures.  Release every canvas
        # immediately so Windows does not retain Agg buffers until process exit.
        fig.clear()
        plt.close(fig)
        gc.collect()
    return path


def compact_player_label(name: str, limit: int = 7) -> str:
    """Return a readable surname, shortened only as far as the space demands.

    The default suits a name written next to a pitch marker, where anything
    longer starts colliding with its neighbours. Side-panel rows have most of
    a column to themselves and pass a larger limit — truncating "Locatelli" to
    "Locate…" there threw away a legible name to save space nothing needed.
    """
    surname = _surname(name, "?")
    return surname if len(surname) <= limit else f"{surname[: limit - 1]}…"


def shirt_number_map(players) -> dict[str, str]:
    """Return {player name: shirt number} for labelling nodes."""
    numbers: dict[str, str] = {}
    if players is None or getattr(players, "empty", True):
        return numbers
    if "name" not in players.columns or "shirt_no" not in players.columns:
        return numbers
    for row in players.itertuples():
        shirt = pd.to_numeric(pd.Series([row.shirt_no]), errors="coerce").iloc[0]
        if pd.notna(shirt):
            numbers[str(row.name)] = str(int(shirt))
    return numbers


# A name drawn at fontsize 5.9 on the long pitch measures about 0.48 pitch
# units per character either side of centre, and roughly 1.4 units tall. Good
# enough to keep a label off a neighbouring marker, which is all the placement
# search below needs to decide.
_LABEL_HALF_WIDTH_PER_CHAR = 0.48
_LABEL_HALF_HEIGHT = 1.4


def draw_node_label(
    ax,
    x: float,
    y: float,
    name: str,
    touches: float,
    max_touch: float,
    node_color: str | None = None,
    shirt: str | None = None,
    node_radius: float = 2.6,
    neighbours: "tuple[tuple[float, float, float], ...]" = (),
):
    """Put the shirt number inside the node and the player's name beside it.

    A surname squeezed inside the marker has to shrink to fit and gets clipped
    on longer names. A number always fits at a readable size, and the name then
    has the space outside the node to be written in full.

    ``neighbours`` carries every *other* node as (x, y, radius). Writing the
    name above its own marker clears that marker but says nothing about the one
    sitting just above it, which is how a midfield pair ends up with one man's
    name printed across the other's circle. With the neighbours known, the four
    sides are scored by how far the drawn label lands from any other marker and
    the roomiest one wins; above still wins ties, so an uncrowded network looks
    exactly as it did.
    """
    ratio = float(touches) / max(float(max_touch), 1.0)
    fill = node_color or BG
    inside = text_on_fill(fill)

    if shirt:
        number = ax.text(
            x,
            y,
            str(shirt),
            color=inside,
            fontsize=6.6 if ratio >= 0.25 else 5.8,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
            clip_on=True,
        )
        number.set_path_effects(
            [path_effects.withStroke(linewidth=1.6, foreground=fill, alpha=0.6)]
        )

    label = compact_player_label(name) if not shirt else _surname(name)[:12]

    # Offset, alignment, and where the label's centre ends up relative to the
    # anchor — the last part is what makes the clearance test meaningful, since
    # a centred label extends half its width to each side.
    half_width = _LABEL_HALF_WIDTH_PER_CHAR * len(label)
    placements = (
        (0.0, node_radius, "center", "bottom", 0.0, _LABEL_HALF_HEIGHT),
        (0.0, -node_radius, "center", "top", 0.0, -_LABEL_HALF_HEIGHT),
        (node_radius, 0.0, "left", "center", half_width, 0.0),
        (-node_radius, 0.0, "right", "center", -half_width, 0.0),
    )

    dx, dy, ha, va = placements[0][:4]
    if neighbours:
        best_score = None
        for cand_dx, cand_dy, cand_ha, cand_va, box_dx, box_dy in placements:
            centre_x = x + cand_dx + box_dx
            centre_y = y + cand_dy + box_dy
            score = min(
                math.hypot(centre_x - other_x, centre_y - other_y) - other_r
                for other_x, other_y, other_r in neighbours
            )
            # Clearing the neighbours is worthless if the label then runs off
            # the pitch: the axis clips it and the name loses its first letter,
            # which is how a wide player ended up labelled "ostic". Overflow is
            # penalised rather than forbidden so a node with no clean side
            # still gets the least bad one.
            overflow = max(0.0, abs(centre_x) + half_width - PITCH_WIDTH / 2)
            overflow += max(0.0, _LABEL_HALF_HEIGHT - centre_y)
            overflow += max(0.0, centre_y + _LABEL_HALF_HEIGHT - PITCH_LENGTH)
            score -= 10.0 * overflow
            if best_score is None or score > best_score + 1e-9:
                best_score = score
                dx, dy, ha, va = cand_dx, cand_dy, cand_ha, cand_va

    name_text = ax.text(
        x + dx,
        y + dy,
        label,
        color=TEXT,
        fontsize=5.9,
        fontweight="bold",
        ha=ha,
        va=va,
        zorder=7,
        clip_on=True,
    )
    name_text.set_path_effects([path_effects.withStroke(linewidth=2.2, foreground=BG, alpha=0.95)])


def _role_fallback_position(position: str) -> tuple[float, float]:
    role = str(position or "").upper()
    x = 50.0
    if "GK" in role:
        x = 8.0
    elif role in {"DC", "DL", "DR", "DLC", "DRC"} or role.startswith("D"):
        x = 30.0
    elif "DMC" in role:
        x = 43.0
    elif role in {"MC", "ML", "MR"} or role.startswith("M"):
        x = 55.0
    elif "AM" in role:
        x = 68.0
    elif role in {"FW", "ST", "CF"} or "FW" in role:
        x = 80.0
    y = 50.0
    if "L" in role and "LC" not in role:
        y = 22.0
    elif "R" in role and "RC" not in role:
        y = 78.0
    return x, y


def _network_node_radius(touches: float, max_touch: float) -> float:
    """Marker radius in pitch units for a node sized by touches.

    Marker area is set in points squared; the pitch axis runs at about 4.2
    points per unit, so convert before using it as a pitch-space offset.
    """
    area = 260 + 640 * float(touches) / max(float(max_touch), 1.0)
    return math.sqrt(area / math.pi) / 4.2 + 0.7


def _node_neighbours(
    display: dict[str, tuple[float, float, float]], radii: dict[str, float], exclude: str
):
    """Every node except ``exclude``, as the (x, y, radius) triples the label
    placement search needs."""
    return tuple(
        (float(x), float(y), radii[name])
        for name, (x, y, _touches) in display.items()
        if name != exclude
    )


def _separate_network_positions(display: dict[str, tuple[float, float, float]], min_gap=5.3):
    """Apply small collision-only nudges while preserving each player's anchor."""
    names = list(display)
    if len(names) < 2:
        return display
    anchors = np.array([[display[name][0], display[name][1]] for name in names], dtype=float)
    coords = anchors.copy()
    for _ in range(90):
        shift = np.zeros_like(coords)
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                vector = coords[i] - coords[j]
                distance = float(np.hypot(vector[0], vector[1]))
                if distance >= min_gap:
                    continue
                if distance < 1e-6:
                    angle = (i * 37 + j * 19) % 360
                    vector = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                    distance = 1.0
                push = (min_gap - distance) * 0.22 * vector / distance
                shift[i] += push
                shift[j] -= push
        coords += shift
        coords += (anchors - coords) * 0.025
        coords[:, 0] = np.clip(coords[:, 0], -PITCH_WIDTH / 2 + 2.4, PITCH_WIDTH / 2 - 2.4)
        coords[:, 1] = np.clip(coords[:, 1], 2.5, PITCH_LENGTH - 2.5)
    return {
        name: (float(coords[idx, 0]), float(coords[idx, 1]), display[name][2])
        for idx, name in enumerate(names)
    }


def team_event_counts(events, team_id):
    team = events[events["team_id"].eq(team_id)]
    types = team["type"].astype(str)
    opponent_id = AWAY_ID if team_id == HOME_ID else HOME_ID
    return {
        "Tackles": int(types.eq("Tackle").sum()),
        "Interceptions": int(types.eq("Interception").sum()),
        "Recoveries": int(types.eq("BallRecovery").sum()),
        "Clearances": int(types.eq("Clearance").sum()),
        "Blocks": defensive_blocks_count(events, team_id, opponent_id),
        "Fouls": fouls_committed_count(events, team_id),
    }


def xg_row(xg, team_name):
    row = xg[xg["team"].astype(str).str.lower().eq(team_name.lower())]
    return row.iloc[0] if not row.empty else pd.Series(dtype=float)


def _report_pitch(fig, rect, low, high=PITCH_LENGTH + 1.5, half_w=PITCH_WIDTH / 2 + 1):
    """The long pitch on the report page; returns its axes and how many inches a metre takes."""
    ax = fig.add_axes(rect)
    draw_long_pitch(ax, line_color=report_board.LINE)
    ax.set_facecolor("none")
    for text in list(ax.texts):
        text.remove()
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", anchor="N")
    wide, tall = rect[2] * report_board.SIZE[0], rect[3] * report_board.SIZE[1]
    return ax, min(wide / (2 * half_w), tall / (high - low))


def _dim(color, share=0.42):
    """``color`` sunk towards the page: the same club, a step back."""
    page = np.asarray(mcolors.to_rgb(report_board.PAGE))
    return mcolors.to_hex(np.asarray(mcolors.to_rgb(color)) * share + page * (1 - share))


def _move(ax, start, end, colour, lw, alpha=1.0, zorder=3.0, head=10.0):
    """One pass or carry as an arrow on a report pitch."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        zorder=zorder,
        arrowprops=dict(
            arrowstyle="-|>",
            color=colour,
            lw=lw,
            alpha=alpha,
            mutation_scale=head,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def _name_marks(fig, ax, inch, rows, discs, bounds, taken=(), size=11.5, reach=8.0):
    """Write each ``(anchor, text)`` beside its circle; one with no free spot stays unnamed."""
    rb = report_board
    metre, taken = rb.SIZE[0] / inch, list(taken)
    font = dict(fontsize=size, fontweight="bold")
    for anchor, text in rows:
        box_size = (metre * rb.text_width(fig, text, **font) + 0.3, size * 1.15 / 72 / inch)
        spot = rb.place_label(anchor, box_size, discs, taken, bounds, reach=reach, apart=0.3)
        if spot is None:
            continue
        box, _, gap = spot
        taken.append(box)
        if gap > 1.5:
            rb.leader(ax, anchor, box, rb.SOFT)
        ax.text(
            (box[0] + box[2]) / 2,
            (box[1] + box[3]) / 2,
            text,
            color=rb.INK,
            ha="center",
            va="center",
            zorder=9,
            path_effects=rb.halo(3.5),
            **font,
        )


def _keepers(events, players, team_id) -> list[str]:
    """Everyone who kept goal for a side, the starter first: about one match in fifty has two."""
    starter = _keeper_name(players, team_id)
    names = [starter] if starter else []
    if players is not None and "name" in players.columns:
        handled = events["team_id"].eq(team_id) & events["type"].isin(
            ["KeeperPickup", "Claim", "Punch", "KeeperSweeper", "Smother"]
        )
        squad = players.loc[players["team_id"].eq(team_id), "name"].astype(str)
        for name in events.loc[handled, "player"].dropna().astype(str).unique():
            if name not in names and name in set(squad):
                names.append(name)
    return names


def _sides_key(fig, y, rows, step=0.044) -> float:
    """Coloured squares in the left panel with what each stands for; returns where it ends."""
    rb = report_board
    for i, (colour, text) in enumerate(rows):
        y_ = y - 0.020 - step * i
        fig.add_artist(
            Rectangle(
                (rb.LEFT, y_ - 0.011),
                0.0125,
                0.022,
                transform=fig.transFigure,
                facecolor=colour,
                edgecolor="none",
            )
        )
        size = rb.fit(fig, text, 12.5, rb.PANEL_RIGHT - rb.LEFT - 0.024)
        fig.text(rb.LEFT + 0.024, y_, text, color=rb.SOFT, fontsize=size, va="center")
    return y - 0.020 - step * len(rows)


def _breaks(annotated, possessions, team_id) -> list[dict]:
    """A side's transitions, each from where the ball was won to the furthest it got in 12 seconds."""
    rows = possessions[
        possessions["team_id"].eq(team_id) & possessions["is_transition"].astype(bool)
    ]
    clock = pd.to_numeric(annotated["_clock_seconds"], errors="coerce")
    paths = []
    for move in rows.itertuples():
        window = annotated[
            annotated["possession_id"].eq(int(move.possession_id))
            & annotated["team_id"].eq(team_id)
            & (clock <= float(move.start_time) + 12.0)
        ]
        points = [(float(move.start_x), float(move.start_y))]
        for a, b in (("_x", "_y"), ("_end_x", "_end_y")):
            if a in window and b in window:
                points += list(
                    window[[a, b]].dropna().astype(float).itertuples(index=False, name=None)
                )
        goal = window[as_bool(window.get("is_goal", pd.Series(False, index=window.index)))]
        paths.append(
            {
                "start": points[0],
                "end": max(points, key=lambda p: p[0]),
                "shots": int(move.transition_shots),
                "goals": int(move.transition_goals),
                "xg": float(move.transition_xG) if pd.notna(move.transition_xG) else 0.0,
                "goal_by": (
                    _name_at(goal.iloc[-1]["player"], goal.iloc[-1]["minute"]) if len(goal) else ""
                )
                or "Goal",
            }
        )
    return paths


def _team_heading(fig, x, y, team_id, room, size=17) -> None:
    """A crest and the club's name, as the heading of its half of the page."""
    rb, name = report_board, TEAM_NAME[team_id]
    crests.place_crest(
        fig,
        x + 0.013,
        y,
        team_id,
        monogram=name[:3].upper(),
        colour=TEAM_COLOR.get(team_id),
        width=0.026,
        background=rb.PAGE,
    )
    size = rb.fit(fig, name, size, room - 0.036, fontweight="bold")
    fig.text(x + 0.036, y, name, color=rb.INK, fontsize=size, fontweight="bold", va="center")


def _figure_rows(fig, x, top, wide, rows, step=0.046) -> None:
    """Lines of a label on the left and its figure on the right, a hairline under each."""
    rb = report_board
    for i, (label, value) in enumerate(rows):
        y = top - step * i
        room = wide - rb.text_width(fig, value, fontsize=13.5, fontweight="bold") - 0.012
        fig.text(x, y, label, color=rb.SOFT, fontsize=rb.fit(fig, label, 13, room), va="center")
        fig.text(
            x + wide,
            y,
            value,
            color=rb.INK,
            fontsize=13.5,
            fontweight="bold",
            ha="right",
            va="center",
        )
        if i < len(rows) - 1:
            fig.add_artist(
                Line2D(
                    [x, x + wide],
                    [y - step / 2] * 2,
                    transform=fig.transFigure,
                    color=rb.LINE,
                    lw=0.6,
                    alpha=0.6,
                )
            )


def _two_halves(fig, low=50.0):
    """An attacking half for each side, side by side; yields ``(team, axes, inch, left)``."""
    for k, team in enumerate((HOME_ID, AWAY_ID)):
        left = 0.345 + k * 0.325
        _team_heading(fig, left, 0.936, team, 0.300)
        ax, inch = _report_pitch(
            fig, [left, 0.430, 0.300, 0.465], low, PITCH_LENGTH + 0.5, PITCH_WIDTH / 2 + 0.5
        )
        yield team, ax, inch, left


def _pitch_patch(ax, x0, x1, y0, y1, colour, alpha, edge=None) -> tuple[float, float]:
    """Shade feed coordinates ``x0``-``x1`` by ``y0``-``y1``; returns the middle of the patch."""
    (left, right), (bottom, top) = attack_xy([x0, x1], [y1, y0])
    ax.add_patch(
        Rectangle(
            (left, bottom),
            right - left,
            top - bottom,
            facecolor=mcolors.to_rgba(colour, alpha),
            edgecolor=edge or "none",
            lw=1.2,
            zorder=1,
        )
    )
    return float(left + right) / 2, float(bottom + top) / 2


def _pocket_passes(events, team_id) -> dict[str, pd.DataFrame]:
    """The passes channel_creation_breakdown counts, so the map draws the same ones."""
    from football_analysis.metrics.match_metrics import (
        BOX_X,
        FINAL_THIRD_X,
        is_restart_event,
        live_event_mask,
    )

    done = events["outcome"].astype(str).str.lower().eq("successful")
    own = events[
        events["team_id"].eq(team_id) & as_bool(events["is_pass"]) & done & live_event_mask(events)
    ].dropna(subset=["x", "y", "end_x", "end_y"])
    if len(own):
        own = own[~own.apply(is_restart_event, axis=1)]

    def inside(name, x, y):
        far = BOX_X if name == "centre" else 94.2
        wide = {
            "left": y.gt(63.2) & y.le(78.9),
            "centre": y.between(36.8, 63.2),
            "right": y.ge(21.1) & y.lt(36.8),
        }[name]
        return x.ge(FINAL_THIRD_X) & x.lt(far) & wide

    return {
        name: own[inside(name, own["end_x"], own["end_y"]) & ~inside(name, own["x"], own["y"])]
        for name in ("left", "centre", "right")
    }


def _name_at(player, minute) -> str:
    """``Rashford 51′``; either part is left out where the feed has none."""
    name = "" if pd.isna(player) or not str(player).strip() else _surname(str(player))
    minute = pd.to_numeric(minute, errors="coerce")
    return " ".join(part for part in (name, f"{int(minute)}′" if pd.notna(minute) else "") if part)


def _match_clock(events):
    """Minutes played at each event with first-half added time in its own place.

    Returns ``(elapsed, order, half_time, ahead_by)``; ``ahead_by`` holds, from each restart
    on, what that clock runs ahead of the match minute by.
    """
    elapsed = elapsed_match_seconds(events) / 60.0
    order = event_period_order(events)
    raw_min = pd.to_numeric(events.get("minute"), errors="coerce").fillna(0.0) + (
        pd.to_numeric(events.get("second", 0.0), errors="coerce").fillna(0.0).clip(0.0, 59.999)
        / 60.0
    )
    if order.eq(2).any():
        second = order.eq(2)
        shift = float((elapsed[second] - raw_min[second]).min())
    elif "period_code" in events.columns and order.eq(1).any():
        shift = max(0.0, float(elapsed[order.eq(1)].max()) - 45.0)
    else:
        shift = 0.0
    half_time = 45.0 + shift
    ahead_by = {45: (half_time, shift)} | {
        90 + 15 * (p - 3): (
            float(elapsed[order.eq(p)].min()),
            float((elapsed - raw_min)[order.eq(p)].min()),
        )
        for p in (3, 4)
        if order.eq(p).any()
    }
    return elapsed, order, half_time, ahead_by


def _clock_axis(fig, left, y, wide, last, ahead_by) -> None:
    """The minutes under a chart drawn on the clock of :func:`_match_clock`."""
    clock = fig.add_axes([left, y, wide, 0.001])
    clock.set_xlim(0, last)
    clock.set_yticks([])
    clock.patch.set_alpha(0)
    for spine in clock.spines.values():
        spine.set_visible(False)
    shift = ahead_by[45][1]
    ticks = [(float(t), str(t)) for t in (0, 15, 30, 45) if t <= last]
    ticks += [(t + shift, str(t)) for t in (60, 75, 90) if t + shift <= last]
    ticks += [
        (start + ahead_by[at][1], str(start))
        for at, start in ((90, 105), (105, 120))
        if at in ahead_by and start + ahead_by[at][1] <= last
    ]
    clock.set_xticks([at for at, _ in ticks])
    clock.set_xticklabels([f"{t}′" for _, t in ticks], fontsize=12, color=report_board.SOFT)
    clock.tick_params(length=0, pad=0)


def xg_flow(events):
    """What each side's chances added up to as the match went on, and the score at the time."""
    rb = report_board
    events = events[
        ~as_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
    ].reset_index(drop=True)
    elapsed, _, half_time, ahead_by = _match_clock(events)
    work = events.assign(
        elapsed_min=elapsed,
        _xg=pd.to_numeric(events.get("xG"), errors="coerce").fillna(0.0),
    )
    own = as_bool(work.get("is_own_goal", pd.Series(False, index=work.index)))
    shots = work[as_bool(work.get("is_shot", pd.Series(False, index=work.index))) & ~own]
    goals = play_order(
        work[as_bool(work.get("is_goal", pd.Series(False, index=work.index)))]
    ).dropna(subset=["elapsed_min"])
    goals = goals.assign(_credited=base.credited_team(goals))
    last = max(float(elapsed.max()) if len(work) else 0.0, 1.0)
    colours = {team: _team_mark_color(team) for team in (HOME_ID, AWAY_ID)}
    total = {
        team: float(
            _fact(
                team,
                "xg",
                float(shots.loc[shots["team_id"].eq(team), "_xg"].clip(lower=0).sum()),
            )
        )
        for team in colours
    }
    more, less = sorted(total, key=lambda team: -total[team])
    if not len(shots):
        title = "No shots"
    elif f"{total[more]:.2f}" == f"{total[less]:.2f}":
        title = "The chances were worth the same"
    else:
        title = f"{TEAM_NAME[more]} had the better chances"
    fig, y = rb.open_page(
        "Expected goals",
        title,
        "What each side's chances added up to. Every step up is a shot: the higher the step, the better the chance.",
        "xG: how often a chance like that is scored. Own goals are not chances, so they do not lift a line.",
    )
    y = rb.figures(fig, y, [(f"{total[team]:.2f}", f"xG, {TEAM_NAME[team]}") for team in colours])
    key = rb.inches(fig, [rb.LEFT, y - 0.052, 0.27, 0.048])
    for x, colour in zip((0.10, 0.34), colours.values()):
        rb.disc(key, x, 0.216, 0.09, colour, rb.INK, 2.0)
    key.text(0.60, 0.216, "Goal", color=rb.SOFT, fontsize=12.5, va="center")

    # ── the two lines, in tenths of an inch so the circles stay round ───────
    rect = [0.375, 0.230, 0.520, 0.700]
    wide, tall = rect[2] * rb.SIZE[0] * 10, rect[3] * rb.SIZE[1] * 10
    ax = fig.add_axes(rect)
    ax.set_xlim(0, wide)
    ax.set_ylim(0, tall)
    ax.patch.set_alpha(0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    top = max(max(total.values()) * 1.12, 0.5)

    def across(minute):
        return np.asarray(minute, dtype=float) / last * wide

    def up(value):
        return np.asarray(value, dtype=float) / top * tall

    ticks = [t for t in mticker.MaxNLocator(5).tick_values(0, top) if 0 <= t <= top]
    ax.set_xticks([])
    ax.set_yticks([float(up(t)) for t in ticks])
    ax.set_yticklabels([f"{t:.1f}" for t in ticks])
    ax.tick_params(length=0, labelsize=12, colors=rb.SOFT, pad=7)
    ax.grid(axis="y", color=rb.LINE, lw=0.8, alpha=0.40, zorder=0)
    ax.set_axisbelow(True)
    if half_time < last:
        ax.plot([across(half_time)] * 2, [0, tall], color=rb.LINE, lw=1.2, ls=(0, (4, 4)))
        ax.text(
            float(across(half_time)) - 0.7,
            tall - 0.2,
            "HT",
            color=rb.SOFT,
            fontsize=12,
            ha="right",
            va="top",
        )
    discs, named, ends = [], [], {}
    for team, colour in colours.items():
        side = shots[shots["team_id"].eq(team)].sort_values("elapsed_min", kind="stable")
        sums = np.concatenate([[0.0], side["_xg"].clip(lower=0).cumsum().to_numpy()])
        at = np.concatenate([[0.0], side["elapsed_min"].fillna(0.0).to_numpy(), [last]])
        xs, ys = across(at), up(np.append(sums, sums[-1]))
        ax.step(
            xs,
            ys,
            where="post",
            color=colour,
            lw=3.4,
            solid_joinstyle="miter",
            zorder=4,
        )
        ax.fill_between(xs, ys, step="post", color=colour, alpha=0.13, lw=0, zorder=2)
        ends[team] = float(ys[-1])
        # A name keeps off both lines: points along them count as circles of no size.
        grid = np.arange(0.0, wide, 0.8)
        level = ys[np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, len(ys) - 1)]
        discs += [(float(x), float(v), 0.25) for x, v in zip(grid, level)]
        for i in range(1, len(sums)):
            discs += [
                (float(xs[i]), float(v), 0.25) for v in np.arange(ys[i - 1], ys[i] + 0.1, 0.8)
            ]
        for row in goals[goals["_credited"].eq(team)].itertuples():
            gift = row.team_id != team
            x = float(across(row.elapsed_min))
            y_ = float(up(sums[int((side["elapsed_min"] <= row.elapsed_min).sum())]))
            rb.disc(ax, x, y_, 0.95, colour, rb.INK, 2.4, zorder=7, clip=False)
            discs.append((x, y_, 0.95))
            text = _name_at(row.player, row.minute) + (" (own goal)" if gift else "")
            named.append(((x, y_, 0.95), text))
    _name_marks(fig, ax, 0.1, named, discs, (0.3, 0.3, wide - 0.3, tall - 0.3), (), 13, 14.0)
    # The end of each line says whose it is; two that finish level are set apart.
    gap, spots = 7.2, dict(ends)
    high, low = sorted(spots, key=lambda team: -total[team])
    if spots[high] - spots[low] < gap:
        middle = min(max((spots[high] + spots[low]) / 2, gap / 2 + 2.4), tall - gap / 2 - 2.0)
        spots[high], spots[low] = middle + gap / 2, middle - gap / 2
    room = 0.985 - rect[0] - rect[2] - 0.012
    for team, spot in spots.items():
        made = int(shots["team_id"].eq(team).sum())
        y_ = rect[1] + rect[3] * max(spot, 2.4) / tall
        size = rb.fit(fig, TEAM_NAME[team], 14, room, fontweight="bold")
        x = rect[0] + rect[2] + 0.012
        fig.text(
            x,
            y_ + 0.014,
            TEAM_NAME[team],
            color=rb.INK,
            fontsize=size,
            fontweight="bold",
            va="center",
        )
        fig.text(
            x,
            y_ - 0.016,
            f"{made} {'shot' if made == 1 else 'shots'}",
            color=rb.SOFT,
            fontsize=12,
            va="center",
        )
    _clock_axis(fig, rect[0], 0.200, rect[2], last, ahead_by)

    # ── the score at the time, on the same clock ────────────────────────────
    rb.heading(fig, rect[0], 0.128, "The score")
    band = fig.add_axes([rect[0], 0.055, rect[2], 0.050])
    band.set_xlim(0, last)
    band.set_ylim(0, 1)
    band.axis("off")
    score, start, said = {HOME_ID: 0, AWAY_ID: 0}, 0.0, last * 0.10
    steps = [(float(at), team) for at, team in zip(goals["elapsed_min"], goals["_credited"])]
    for end, scorer in [*steps, (last, None)]:
        gap_ = score[HOME_ID] - score[AWAY_ID]
        face = rb.LINE if not gap_ else _dim(colours[HOME_ID if gap_ > 0 else AWAY_ID], 0.62)
        long = max(end - start - last * 0.003, 0.0)
        band.add_patch(Rectangle((start, 0), long, 1, color=face, lw=0))
        text = f"{score[HOME_ID]}–{score[AWAY_ID]}"
        if rb.text_width(fig, text, fontsize=13, fontweight="bold") < long / last * rect[2]:
            band.text(
                start + long / 2,
                0.46,
                text,
                color=rb.INK,
                fontsize=13,
                fontweight="bold",
                ha="center",
                va="center",
                path_effects=rb.halo(2.5),
            )
        elif long and start > said:
            # Too short to hold the score: it goes above the strip.
            band.text(
                start + long / 2, 1.10, text, color=rb.SOFT, fontsize=11, ha="center", va="bottom"
            )
            said = end + last * 0.03
        start = end
        if scorer in score:
            score[scorer] += 1
    return save(fig, "01_xg_flow.png")


def _player_scatter(fig, rect, rows, x_name, x_fmt, y_fmt, x_low=None) -> None:
    """A circle for each ``(x, y, weight, team, name)``, bigger for more ``weight``, and its name."""
    rb = report_board
    # Drawn in tenths of an inch, so the circles stay round.
    wide, tall = rect[2] * rb.SIZE[0] * 10, rect[3] * rb.SIZE[1] * 10
    ax = fig.add_axes(rect)
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(0, wide)
    ax.set_ylim(0, tall)
    span = max(row[0] for row in rows) - min(row[0] for row in rows) or 1.0
    low = min(row[0] for row in rows) - 0.09 * span if x_low is None else x_low - 0.06 * span
    high = max(row[0] for row in rows) + 0.09 * span
    high_y = max(max(row[1] for row in rows) * 1.08, 0.05)

    def spot(x, y):
        return (x - low) / (high - low) * wide, 2.4 + y / high_y * (tall - 4.8)

    xs = mticker.MaxNLocator(5, integer=True).tick_values(max(low, 0), high)
    ys = mticker.MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(0, high_y)
    xs, ys = (
        [t for t in xs if max(low, 0) <= t <= high],
        [t for t in ys if 0 <= t <= high_y],
    )
    ax.set_xticks([spot(t, 0)[0] for t in xs])
    ax.set_xticklabels([x_fmt.format(t) for t in xs])
    ax.set_yticks([spot(low, t)[1] for t in ys])
    ax.set_yticklabels([y_fmt.format(t) for t in ys])
    ax.tick_params(length=0, labelsize=12, colors=rb.SOFT, pad=7)
    ax.grid(axis="y", color=rb.LINE, lw=0.8, alpha=0.40, zorder=0)
    ax.set_axisbelow(True)
    middle = rect[0] + rect[2] / 2
    fig.text(middle, 0.045, x_name, color=rb.SOFT, fontsize=12, ha="center", va="center")
    # Counts tie often, and one circle hid the other: ties are set side by side.
    tied: dict = {}
    for i, row in enumerate(rows):
        tied.setdefault((round(row[0], 3), round(row[1], 3)), []).append(i)
    most = max(max(row[2] for row in rows), 1)
    discs = [None] * len(rows)
    for (x, y), found in tied.items():
        for k, i in enumerate(found):
            across, up = spot(x, y)
            discs[i] = (
                across + (k - (len(found) - 1) / 2) * 1.5,
                up,
                0.55 + 0.90 * float(np.sqrt(max(rows[i][2], 0) / most)),
            )
    for k, i in enumerate(sorted(range(len(rows)), key=lambda i: -rows[i][2])):
        rb.disc(
            ax,
            *discs[i],
            _team_mark_color(rows[i][3]),
            rb.PAGE,
            1.6,
            zorder=4 + k * 0.01,
        )
    order = sorted(
        range(len(rows)),
        key=lambda i: -(rows[i][1] / high_y + 0.5 * (rows[i][0] - low) / (high - low)),
    )
    named = [(discs[i], _surname(str(rows[i][4]))) for i in order]
    _name_marks(fig, ax, 0.1, named, discs, (0.3, 0.3, wide - 0.2, tall - 0.2), (), 11.5, 2.5)


def progression_and_creation(people):
    """Who took the ball forward by passing, and who made the chances; None with nobody to draw."""
    rb = report_board
    people = people.dropna(subset=["progressions", "xA", "team_id"])
    people = people[
        people["minutes"].ge(30)
        & ~people["role"].astype(str).str.upper().isin(["GK", "GOALKEEPER"])
    ]
    if people.empty:
        return None
    colours = {team: _team_mark_color(team) for team in (HOME_ID, AWAY_ID)}
    by_pass = people.sort_values(["progressions", "xA"], ascending=False, kind="stable")
    by_chance = people.sort_values(["xA", "progressions"], ascending=False, kind="stable")
    first, maker = by_pass.iloc[0], by_chance.iloc[0]
    mover, creator = _surname(str(first["player"])), _surname(str(maker["player"]))
    # Several players often share a small count; the title names one only when they led alone.
    alone = int(by_pass["progressions"].eq(first["progressions"]).sum()) == 1
    chances = float(maker["xA"]) >= 0.005
    if alone and chances and first["player"] == maker["player"]:
        title = f"{mover} led both for passes forward and for chances made"
    elif alone and chances:
        title = f"{mover} moved it forward most, {creator} made the best chances"
    elif chances:
        title = f"{creator} made the best chances"
    else:
        title = f"{mover} moved it forward most" if alone else "Nobody made a chance"
    fig, y = rb.open_page(
        "Moving it forward and making chances",
        title,
        "Further right = more passes that took the ball clearly closer to goal. Higher = better chances made for others. Bigger circle = more touches.",
        "Chances made (xA): the xG of the shots a player's passes set up. Players with 30 minutes "
        "or more, goalkeepers left out.",
    )
    _sides_key(fig, y - 0.006, [(colours[team], TEAM_NAME[team]) for team in colours])
    rb.heading(fig, 0.345, 0.942, "Chances made (xA)")
    _player_scatter(
        fig,
        [0.385, 0.110, 0.330, 0.790],
        [
            (float(r.progressions), float(r.xA), float(r.touches), r.team_id, r.player)
            for r in people.itertuples()
        ],
        "Passes that took it forward",
        "{:.0f}",
        "{:.2f}",
        x_low=0,
    )

    def block(name, frame, column, fmt):
        frame = frame[frame[column] >= 0.005].head(5)
        rows = [(_surname(str(p)), float(v)) for p, v in zip(frame["player"], frame[column])]
        return name, rows, [colours[t] for t in frame["team_id"]], fmt, ""

    blocks = [
        block("Passes forward", by_pass, "progressions", "{:.0f}"),
        block("Chances made (xA)", by_chance, "xA", "{:.2f}"),
    ]
    rb.lists(fig, [b for b in blocks if b[1]], x=0.760, wide=0.210)
    return save(fig, "50_player_progression_creation.png")


def possession_funnel(counts):
    """How far each side's possessions got; ``counts`` holds the five stages for each side."""
    rb = report_board

    def attacks(n):
        return "1 attack" if n == 1 else f"{n} attacks"

    box, all_ = {t: counts[t][2] for t in counts}, {t: counts[t][0] for t in counts}
    more, less = sorted(counts, key=lambda team: -box[team])
    title = (
        f"Both reached the box in {attacks(box[more])}"
        if box[more] == box[less]
        else f"{TEAM_NAME[more]} reached the box in {attacks(box[more])}, {TEAM_NAME[less]} in {box[less]}"
    )
    fig, y = rb.open_page(
        "From having the ball to a shot",
        title,
        "How many of each side's possessions got as far as each stage. The share is of the stage above it.",
        "Each stage counts only the possessions that passed the one above it, so a shot from a "
        "possession that never reached the box is not here.",
    )
    rb.figures(
        fig,
        y,
        [(str(all_[team]), f"possessions, {TEAM_NAME[team]}") for team in counts],
    )
    _mirror_heads(fig)
    rows = []
    stages = (
        "Possessions",
        "Reached the final third",
        "Then the box",
        "Then a shot",
        "On target",
    )
    for i, name in enumerate(stages):
        pair = tuple(int(counts[team][i]) for team in counts)
        said = tuple(
            str(n)
            + (f"  ·  {100 * n / counts[team][i - 1]:.0f}%" if i and counts[team][i - 1] else "")
            for team, n in zip(counts, pair)
        )
        rows.append((name, pair, said))
    _mirrored(fig, [0.345, 0.075, 0.625, 0.800], rows)
    return save(fig, "55_possession_funnel.png")


def entry_routes_board(routes):
    """Where each side's ways into the box began, and which of them a shot followed."""
    rb = report_board
    lanes = {"Left": "left", "Centre": "middle", "Right": "right"}
    count = routes.groupby(["team_id", "lane"]).size() if len(routes) else pd.Series(dtype=int)
    if len(count) and int(count.eq(count.max()).sum()) == 1:
        (team, lane), n = count.idxmax(), int(count.max())
        often = "once" if n == 1 else f"{n} times"
        title = f"{TEAM_NAME[team]} went into the box from the {lanes[lane]} {often}"
    elif len(count):
        both = [int(routes["team_id"].eq(team).sum()) for team in (HOME_ID, AWAY_ID)]
        title = f"Passes into the box: {HOME_NAME} {both[0]}, {AWAY_NAME} {both[1]}"
    else:
        title = "Nobody passed it into the box"
    fig, y = rb.open_page(
        "Ways into the box",
        title,
        "Every completed pass into the box from outside it. The lane is the one it was played from.",
        "A shot followed: in the same possession, by any player, so two passes can lead to one shot.",
    )
    colours = {team: _team_mark_color(team) for team in (HOME_ID, AWAY_ID)}
    key = rb.inches(fig, [rb.LEFT, y - 0.096, 0.27, 0.088])
    for i, (kind, text) in enumerate(((True, "A shot followed"), (False, "No shot followed"))):
        at = 0.396 * (i + 0.5)
        for x, colour in zip((0.0, 0.62), colours.values()):
            _route(key, (x, at), (x + 0.46, at), kind, colour)
        key.text(1.30, at, text, color=rb.SOFT, fontsize=12, va="center")
    most = int(count.max()) if len(count) else 1
    for team, ax, inch, left in _two_halves(fig):
        own = routes[routes["team_id"].eq(team)]
        for lane, low, high in (
            ("Right", 0, 33.3),
            ("Centre", 33.3, 66.7),
            ("Left", 66.7, 100),
        ):
            n = int(own["lane"].eq(lane).sum())
            _pitch_patch(ax, 50, 100, low, high, colours[team], 0.04 + 0.22 * n / most)
        for row in own.sort_values("shot_followed", kind="stable").itertuples():
            (x0, x1), (y0, y1) = attack_xy([row.x, row.end_x], [row.y, row.end_y])
            _route(ax, (x0, y0), (x1, y1), bool(row.shot_followed), colours[team])
        for text in ax.texts:
            if getattr(text, "arrow_patch", None) is not None:
                text.arrow_patch.set_clip_on(True)
                text.arrow_patch.set_clip_box(ax.bbox)

        def told(part):
            if not len(part):
                return "none"
            shots = int(part["shot_followed"].sum())
            return f"{len(part)}  ·  {shots or 'none'} with a shot after"

        kinds = own["kind"].astype(str)
        rows = [
            ("All", told(own)),
            ("From the left", told(own[own["lane"].eq("Left")])),
            ("From the middle", told(own[own["lane"].eq("Centre")])),
            ("From the right", told(own[own["lane"].eq("Right")])),
            (
                "Crosses and cutbacks",
                told(own[kinds.isin(["Cross", "Cut-back candidate"])]),
            ),
            ("Other passes", told(own[~kinds.isin(["Cross", "Cut-back candidate"])])),
        ]
        _figure_rows(fig, left + 0.004, 0.370, 0.292, rows, 0.052)
    return save(fig, "56_entry_routes.png")


def _route(ax, start, end, shot, colour) -> None:
    if shot:
        _move(ax, start, end, colour, 2.6, 1.0, 5, 14)
    else:
        _move(ax, start, end, _dim(colour, 0.55), 1.3, 1.0, 3, 9)


def season_board(hist, today, x, y, words, filename):
    """This match against the season's others: ``x`` across, ``y`` up, a circle for each side of each.

    ``words`` holds the page's text and says which end of each axis is the better one.
    """
    rb = report_board
    colours = {team: _team_mark_color(team) for team in (HOME_ID, AWAY_ID)}
    hist = hist.dropna(subset=[x, y])
    today = today.dropna(subset=[x, y]) if len(today) else today
    title, told = words["title"], []
    for team in colours:
        now = today[today["team"].eq(TEAM_NAME[team])] if len(today) else today
        rest = hist.loc[hist["team"].eq(TEAM_NAME[team]), words["told"]].dropna()
        if len(now) and len(rest) >= 3:
            value = float(now[words["told"]].iloc[0])
            above, below = int((rest > value).sum()), int((rest < value).sum())
            told += [
                (above, len(rest), words["below"], team),
                (below, len(rest), words["above"], team),
            ]
    if told:
        beaten, n, did, team = max(told, key=lambda item: item[0] / item[1])
        title = f"{TEAM_NAME[team]} {did} than in {beaten if beaten < n else 'any'} of their other {n} matches"
    fig, y_ = rb.open_page(words["kind"], title, words["note"], words["foot"])
    key = rb.inches(fig, [rb.LEFT, y_ - 0.230, 0.27, 0.220])
    for i, team in enumerate(colours):
        at = 0.396 * (2 * i + 0.5)
        rb.disc(key, 0.14, at, 0.13, colours[team], rb.INK, 2.2)
        rb.disc(key, 0.14, at + 0.396, 0.075, colours[team], rb.PAGE, 0.8)
        for text, dy in (
            (f"{TEAM_NAME[team]}, this match", 0),
            ("Their other matches", 0.396),
        ):
            size = rb.fit(fig, text, 12, 0.235)
            key.text(0.42, at + dy, text, color=rb.SOFT, fontsize=size, va="center")
    at = 0.396 * 4.5
    rb.disc(key, 0.14, at, 0.065, rb.PAGE, rb.DIM, 1.2)
    key.text(0.42, at, "Other teams", color=rb.SOFT, fontsize=12, va="center")

    rect = [0.385, 0.110, 0.590, 0.790]
    wide, tall = rect[2] * rb.SIZE[0] * 10, rect[3] * rb.SIZE[1] * 10
    ax = fig.add_axes(rect)
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(0, wide)
    ax.set_ylim(0, tall)
    every = pd.concat([hist[[x, y]], today[[x, y]]]) if len(today) else hist[[x, y]]
    limits = {}
    for name in (x, y):
        low, high = float(every[name].min()), float(every[name].max())
        edge = 0.05 * ((high - low) or 1.0)
        limits[name] = max(low - edge, 0.0), high + edge

    def spot(name, value, room, turned):
        low, high = limits[name]
        share = (np.asarray(value, dtype=float) - low) / (high - low)
        return 1.4 + (1 - share if turned else share) * (room - 2.8)

    def place(frame):
        return spot(x, frame[x], wide, words["turn_x"]), spot(y, frame[y], tall, words["turn_y"])

    for name, room, turned, fmt, put in (
        (x, wide, words["turn_x"], words["x_fmt"], (ax.set_xticks, ax.set_xticklabels)),
        (y, tall, words["turn_y"], words["y_fmt"], (ax.set_yticks, ax.set_yticklabels)),
    ):
        low, high = limits[name]
        ticks = [t for t in mticker.MaxNLocator(6).tick_values(low, high) if low <= t <= high]
        put[0]([float(spot(name, t, room, turned)) for t in ticks])
        put[1]([fmt.format(t) for t in ticks])
    ax.tick_params(length=0, labelsize=12, colors=rb.SOFT, pad=7)
    ax.grid(color=rb.LINE, lw=0.8, alpha=0.40, zorder=0)
    ax.set_axisbelow(True)
    middle = rect[0] + rect[2] / 2
    fig.text(
        middle,
        0.045,
        words["x_name"],
        color=rb.SOFT,
        fontsize=12,
        ha="center",
        va="center",
    )
    rb.heading(fig, 0.345, 0.942, words["y_name"])
    names = {TEAM_NAME[team]: team for team in colours}
    # Hollow: filled grey dots read as the matches of a side whose colour is grey.
    others = hist[~hist["team"].isin(names)]
    ax.scatter(
        *place(others),
        s=34,
        facecolors="none",
        edgecolors=rb.DIM,
        lw=1.2,
        label="Other teams",
    )
    for name, team in names.items():
        frame = hist[hist["team"].eq(name)]
        ax.scatter(
            *place(frame),
            s=70,
            color=colours[team],
            edgecolors=rb.PAGE,
            lw=0.8,
            label=name,
            zorder=4,
        )
    discs, named = [], []
    for name, team in names.items():
        for frame in [today[today["team"].eq(name)]] if len(today) else []:
            for at_x, at_y in zip(*place(frame)):
                rb.disc(
                    ax,
                    float(at_x),
                    float(at_y),
                    1.15,
                    colours[team],
                    rb.INK,
                    2.6,
                    zorder=7,
                )
                discs.append((float(at_x), float(at_y), 1.15))
                named.append((discs[-1], f"{name}, this match"))
    dots = [(float(a), float(b), 0.4) for a, b in zip(*place(hist[hist["team"].isin(names)]))]
    _name_marks(
        fig,
        ax,
        0.1,
        named,
        discs + dots,
        (0.3, 0.3, wide - 0.3, tall - 0.3),
        (),
        13,
        9.0,
    )
    return save(fig, filename)


def _mirrored(fig, rect, rows) -> None:
    """Rows of ``(label, (home, away), (home text, away text))``: one scale, home to the left."""
    rb = report_board
    sides = [_team_mark_color(HOME_ID), _team_mark_color(AWAY_ID)]
    ax = rb.inches(fig, rect)
    wide, step = rect[2] * rb.SIZE[0], rect[3] * rb.SIZE[1] / max(len(rows), 1)
    size = min(14.0, step * 24)
    label = max(rb.text_width(fig, name, fontsize=size) for name, _, _ in rows) * rb.SIZE[0]
    texts = [text for *_, pair in rows for text in pair]
    said = max(rb.text_width(fig, t, fontsize=size, fontweight="bold") for t in texts)
    middle, gap = wide / 2, label / 2 + 0.18
    reach = middle - gap - said * rb.SIZE[0] - 0.12
    most = max((v for _, pair, _ in rows for v in pair), default=0) or 1
    for i, (name, pair, texts) in enumerate(rows):
        at = (i + 0.5) * step
        ax.text(middle, at, name, color=rb.INK, fontsize=size, ha="center", va="center")
        for colour, way, value, text in zip(sides, (-1, 1), pair, texts):
            edge, long = middle + way * gap, reach * value / most
            tall = min(step * 0.52, 0.42)
            ax.add_patch(
                Rectangle(
                    (edge + min(0, way * long), at - tall / 2),
                    long,
                    tall,
                    color=colour,
                    lw=0,
                )
            )
            ax.text(
                edge + way * (long + 0.10),
                at,
                text,
                color=rb.INK if value == max(pair) else rb.SOFT,
                fontsize=size,
                fontweight="bold",
                ha="left" if way > 0 else "right",
                va="center",
            )


def _mirror_heads(fig, y=0.936, left=0.345, wide=0.625) -> None:
    """The two clubs over a mirrored block, each over its own bars."""
    for team, at in zip((HOME_ID, AWAY_ID), (left, left + wide / 2 + 0.085)):
        _team_heading(fig, at, y, team, wide / 2 - 0.085)


SHOT_OUTCOMES = (
    ("Goal", "Goal"),
    ("SavedShot", "Saved"),
    ("BlockedShot", "Blocked"),
    ("MissedShots", "Off target"),
    ("ShotOnPost", "Woodwork"),
)


def shot_map(events, xg, team_id, number):
    """Every shot on one large half pitch, the goals and the best other chances named.

    A filled circle is a goal, a dark one a save, an open one a block or a miss (crossed),
    and its size is the chance's xG. The key in the left panel counts each outcome.
    """
    rb = report_board
    pso = as_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
    # An own goal is logged as a shot by the side that put it in: it is no shot of
    # theirs, and no shot of the side it counted for either.
    own_goal = as_bool(events.get("is_own_goal", pd.Series(False, index=events.index)))
    shots = (
        events[events["team_id"].eq(team_id) & as_bool(events["is_shot"]) & ~pso & ~own_goal]
        .copy()
        .dropna(subset=["x", "y"])
    )
    shots["xG"] = pd.to_numeric(shots["xG"], errors="coerce").fillna(0).clip(lower=0)
    # The classified shot type, not the raw event type: the feed logs a blocked shot
    # as a SavedShot.
    outcome = (
        shots["shot_whoscored_type"].astype(str)
        if "shot_whoscored_type" in shots
        else pd.Series("", index=shots.index)
    )
    outcome = outcome.where(~outcome.isin(["", "nan", "None"]), shots["type"].astype(str))
    known = [key for key, _ in SHOT_OUTCOMES]
    shots["outcome"] = outcome.where(outcome.isin(known), "MissedShots")

    team_name, color = TEAM_NAME[team_id], _team_mark_color(team_id)
    gifts = events[own_goal & ~pso & events["team_id"].ne(team_id) & events["team_id"].notna()]
    count = int(_fact(team_id, "shots", len(shots)))
    scored = int(shots["outcome"].eq("Goal").sum())
    # The record's goals include own goals; the title counts what the shots brought.
    goals = scored if len(gifts) else int(_fact(team_id, "goals", scored))
    if count:
        title = (
            f"{goals or 'No'} {'goal' if goals == 1 else 'goals'} from "
            f"{count} {'shot' if count == 1 else 'shots'}"
        )
    else:
        title = "No shots"
    foot = "xG: how often a chance like this is scored, from 0 to 1. Named: the goals and the best other chances."
    if len(gifts):
        by = " and ".join(_surname(str(n)) for n in gifts["player"].fillna("an opponent"))
        foot += (
            f" The score also counts {'an own goal' if len(gifts) == 1 else 'own goals'} by {by}."
        )
    fig, y = rb.open_page(
        f"Shot map  ·  {team_name}",
        title,
        "Where every shot was taken. Bigger circle = better chance (xG).",
        foot,
        rule=color,
    )
    xr = xg_row(xg, team_name)
    big = _fact(team_id, "big_chances", xr.get("big_chances", 0))
    y = rb.figures(
        fig,
        y,
        [
            (f"{float(_fact(team_id, 'xg', shots['xG'].sum())):.2f}", "Expected goals"),
            (
                f"{int(_fact(team_id, 'on_target', shots['outcome'].isin(['Goal', 'SavedShot']).sum()))}",
                "Shots on target",
            ),
            (f"{int(big) if pd.notna(big) else 0}", "Big chances"),
        ],
    )

    looks = {
        "Goal": (color, rb.INK, 2.8),
        "SavedShot": (_dim(color), color, 2.0),
        "BlockedShot": (rb.PAGE, rb.OUTLINE, 2.0),
        "MissedShots": (rb.PAGE, rb.OUTLINE, 2.0),
        "ShotOnPost": (rb.PAGE, rb.INK, 2.0),
    }

    def mark(ax, x, y_, radius, kind, zorder=5.0):
        face, edge, width = looks[kind]
        rb.disc(ax, x, y_, radius, face, edge, width, cross=kind == "MissedShots", zorder=zorder)

    shots["px"], shots["py"] = attack_xy(shots["x"], shots["y"])
    shots["r"] = 0.62 + 1.95 * np.sqrt(shots["xG"])
    # The biggest first, so a small shot is never hidden behind a big one.
    shots = shots.sort_values("xG", ascending=False, kind="stable")
    low = min(52.4, float(shots["py"].min()) - 3) if len(shots) else 52.4
    # Room over the goal line for a big chance taken almost on it.
    high = PITCH_LENGTH + 0.5
    high = max(high, float((shots["py"] + shots["r"]).max()) + 0.3) if len(shots) else high
    ax, inch = _report_pitch(fig, [0.322, 0.035, 0.660, 0.930], low, high, PITCH_WIDTH / 2 + 0.6)
    for order, row in enumerate(shots.itertuples()):
        mark(ax, row.px, row.py, row.r, row.outcome, 5 + order * 0.05)

    # ── names: every goal, then the best four of the rest ───────────────────
    box_w, box_l = PITCH_WIDTH * 0.595 / 2, PITCH_LENGTH * (1 - 0.157)
    six_w, six_l = PITCH_WIDTH * 0.265 / 2, PITCH_LENGTH * (1 - 0.052)
    pitch_ink = np.vstack(
        [
            rb.points_along(*line)
            for w, l in ((box_w, box_l), (six_w, six_l))
            for line in ((-w, l, -w, PITCH_LENGTH), (w, l, w, PITCH_LENGTH), (-w, l, w, l))
        ]
    )
    light = np.full(len(pitch_ink), 1.2)
    discs = shots[["px", "py", "r"]].to_numpy()
    bounds = (-PITCH_WIDTH / 2 + 0.4, low + 0.5, PITCH_WIDTH / 2 - 0.4, PITCH_LENGTH - 0.4)
    metre = rb.SIZE[0] / inch  # pitch metres across the page's full width
    taken = []
    is_goal = shots["outcome"].eq("Goal")
    chances = shots[~is_goal & shots["xG"].ge(0.12)].head(4)
    for group, first in ((shots[is_goal], True), (chances, False)):
        for row in group.itertuples():
            surname = _surname(str(row.player))
            name = f"{surname} {int(row.minute)}′" if first else surname
            worth = f"{row.xG:.2f} xG"
            if "is_penalty" in shots and str(row.is_penalty).lower() in ("true", "1", "1.0"):
                worth += " (pen)"
            fonts = (
                dict(fontsize=15, fontweight="bold", color=rb.INK),
                dict(fontsize=12, color=rb.SOFT),
            )
            if not first:
                fonts = (
                    dict(fontsize=12, color=rb.INK, alpha=0.8),
                    dict(fontsize=10.5, color=rb.SOFT),
                )
            wide = metre * max(rb.text_width(fig, t, **f) for t, f in zip((name, worth), fonts))
            line = [f["fontsize"] * 1.18 / 72 / inch for f in fonts]
            anchor = (row.px, row.py, row.r)
            spot = rb.place_label(
                anchor, (wide + 0.3, sum(line)), discs, taken, bounds, pitch_ink, light
            )
            if spot is None and first:  # crowded: a goal keeps its name, over the lesser marks
                spot = rb.place_label(anchor, (wide + 0.3, sum(line)), [anchor], taken, bounds)
            if spot is None:
                continue
            box, align, gap = spot
            taken.append(box)
            if gap > 1.5:
                rb.leader(ax, anchor, box, rb.INK if first else rb.SOFT)
            tx = {"left": box[0], "right": box[2], "center": (box[0] + box[2]) / 2}[align]
            for text, font, ty in zip(
                (name, worth), fonts, (box[3] - line[0] / 2, box[1] + line[1] / 2)
            ):
                ax.text(
                    tx, ty, text, ha=align, va="center", zorder=9, path_effects=rb.halo(), **font
                )

    # ── key, with how many shots ended each way ─────────────────────────────
    kinds = [(key, label, int(shots["outcome"].eq(key).sum())) for key, label in SHOT_OUTCOMES]
    kinds = [item for item in kinds if item[2]]
    top, bottom = y - 0.018, 0.150
    key = rb.inches(fig, [rb.LEFT, bottom, 0.27, max(top - bottom, 0.10)])
    step = min(key.get_ylim()[0] / 3, 0.42)
    for i, (kind, label, total) in enumerate(kinds):
        x, y_ = 0.13 + 1.95 * (i // 3), step * (i % 3 + 0.5)
        mark(key, x, y_, 0.105, kind)
        key.text(x + 0.27, y_, label, color=rb.SOFT, fontsize=12, va="center")
        key.text(
            x + 1.42,
            y_,
            str(total),
            color=rb.INK,
            fontsize=12.5,
            fontweight="bold",
            ha="right",
            va="center",
        )
    return save(fig, f"{number:02d}_shot_map_{_team_slug(team_id)}.png")


def goals_breakdown(events):
    pso = as_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
    goals = events[as_bool(events["is_goal"]) & ~pso].copy()
    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    fig.text(0.055, 0.94, "Goal Breakdown", fontsize=23, fontweight="bold", color=TEXT)
    fig.text(
        0.055,
        0.898,
        "Scoring timeline and goal profile · penalty shootout excluded",
        fontsize=11,
        color=MUTED,
    )
    fig.add_artist(
        Line2D([0.055, 0.945], [0.86, 0.86], transform=fig.transFigure, color=GRID, lw=1)
    )
    ax = fig.add_axes([0.08, 0.18, 0.84, 0.56])
    base.clean_ax(ax)
    max_min = max(90, int(pd.to_numeric(events["minute"], errors="coerce").max()) + 2)
    ax.set_xlim(0, max_min)
    ax.set_ylim(-1.4, 1.4)
    ax.axhline(0, color=GRID, lw=1.5)
    ax.set_yticks([0.75, -0.75])
    ax.set_yticklabels([HOME_NAME, AWAY_NAME], fontsize=11)
    ax.set_xlabel("Match minute")
    ordered = play_order(events).copy()
    ordered["_period_ord"] = event_period_order(ordered)
    ordered["_clock"] = pd.to_numeric(ordered["minute"], errors="coerce").fillna(
        0
    ) * 60 + pd.to_numeric(ordered["second"], errors="coerce").fillna(0)

    def assist_for(goal):
        explicit = goal.get("assist_player", np.nan)
        if pd.notna(explicit) and str(explicit).strip():
            return str(explicit)
        goal_clock = float(goal["_clock"])
        key_pass = as_bool(ordered.get("is_key_pass", pd.Series(False, index=ordered.index)))
        candidates = ordered[
            ordered["team_id"].eq(goal["team_id"])
            & ordered["_period_ord"].eq(int(goal["_period_ord"]))
            & ordered["type"].astype(str).eq("Pass")
            & ordered["outcome"].astype(str).str.lower().eq("successful")
            & key_pass
            & ordered["_clock"].between(goal_clock - 15, goal_clock, inclusive="left")
            & ordered["player"].notna()
        ]
        return str(candidates.iloc[-1]["player"]) if not candidates.empty else "UNASSISTED"

    goals = play_order(ordered.loc[goals.index]).copy()
    # An own goal is logged on the scorer's own team_id; it belongs on the
    # opponent's side of this timeline.
    goals["_credited_team"] = base.credited_team(goals)
    team_goal_count = {HOME_ID: 0, AWAY_ID: 0}
    for _, goal in goals.iterrows():
        tid = int(goal["_credited_team"])
        y = 0.75 if tid == HOME_ID else -0.75
        minute = float(goal["minute"])
        team_goal_count[tid] += 1
        ax.vlines(minute, 0, y, color=_team_mark_color(tid), lw=2)
        ax.scatter(minute, y, s=150, marker="*", color=FOCUS, edgecolor=BG, linewidth=1.2, zorder=4)
        player = _surname(goal.get("player"), "Goal")
        is_own = bool(as_bool(pd.Series([goal.get("is_own_goal", False)])).iloc[0])
        assist = assist_for(goal)
        assist_label = (
            "OWN GOAL"
            if is_own
            else ("UNASSISTED" if assist == "UNASSISTED" else f"ASSIST · {assist.split()[-1]}")
        )
        label = f"{int(minute)}′  {player}\n{assist_label}"
        horizontal_nudge = -10 if team_goal_count[tid] % 2 else 10
        ax.annotate(
            label,
            (minute, y),
            xytext=(horizontal_nudge, 18 if y > 0 else -18),
            textcoords="offset points",
            ha="center",
            va="bottom" if y > 0 else "top",
            color=TEXT,
            fontsize=7.2,
            linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=PANEL, edgecolor=GRID, linewidth=0.65),
        )
    ax.grid(axis="x", color=GRID, lw=0.7, alpha=0.65)
    return save(fig, "04_goals_breakdown.png")


def _half_network_data(events, players, team_id, half):
    """One half's positions, links and changes.

    A change made at the interval belongs to the second half, where the feed logs it: the
    man taken off played the whole of the first, so nothing marks him there.
    """
    period_code = "1h" if half == 1 else "2h"
    frame = events[events["period_code"].astype(str).str.lower().eq(period_code)].copy()
    frame = frame.sort_values(["minute", "second", "event_id"], kind="stable")
    team_frame = frame[frame["team_id"].eq(team_id)].copy()

    work = frame.copy()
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

    touches = team_frame[touch_mask(team_frame)].dropna(subset=["player", "x", "y"]).copy()
    sub_events = team_frame[
        team_frame["type"].astype(str).isin(["SubstitutionOn", "SubstitutionOff"])
    ].copy()
    sub_on = set(
        sub_events[sub_events["type"].astype(str).eq("SubstitutionOn")]["player"]
        .dropna()
        .astype(str)
    )
    sub_off = set(
        sub_events[sub_events["type"].astype(str).eq("SubstitutionOff")]["player"]
        .dropna()
        .astype(str)
    )
    participants = set(touches["player"].dropna().astype(str)) | sub_on
    if half == 1:
        starters = players[
            players["team_id"].eq(team_id)
            & players["is_first_xi"].astype(str).str.lower().isin(["true", "1", "yes"])
        ]["name"]
        participants |= set(starters.dropna().astype(str))

    player_info = players[players["team_id"].eq(team_id)].set_index("name")
    all_touches = events[touch_mask(events) & events["team_id"].eq(team_id)].dropna(
        subset=["player", "x", "y"]
    )
    position_rows = []
    for name in sorted(participants):
        player_touches = touches[touches["player"].astype(str).eq(name)]
        coords = player_touches[["x", "y"]].apply(pd.to_numeric, errors="coerce").dropna()
        if coords.empty:
            event_coords = (
                team_frame[team_frame["player"].astype(str).eq(name)][["x", "y"]]
                .apply(pd.to_numeric, errors="coerce")
                .dropna()
            )
            coords = event_coords
        if coords.empty:
            whole_coords = (
                all_touches[all_touches["player"].astype(str).eq(name)][["x", "y"]]
                .apply(pd.to_numeric, errors="coerce")
                .dropna()
            )
            coords = whole_coords
        if coords.empty:
            role = player_info.at[name, "position"] if name in player_info.index else ""
            x, y = _role_fallback_position(role)
        else:
            x, y = float(coords["x"].mean()), float(coords["y"].mean())
        position_rows.append({"player": name, "x": x, "y": y, "touches": int(len(player_touches))})
    positions = (
        pd.DataFrame(position_rows).set_index("player")
        if position_rows
        else pd.DataFrame(columns=["x", "y", "touches"])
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
        .head(22)
    )

    substitutions = []
    events_sorted = sub_events.sort_values(["minute", "second", "event_id"], kind="stable")
    pending_off = []
    for _, row in events_sorted.iterrows():
        minute = int(float(row.get("minute", 0) or 0))
        # These names are read in a side-panel row that spans most of the
        # column, not next to a pitch marker, so the pitch default clipped
        # "Marmoush" and "Aït-Nouri" for space that was never contested.
        name = compact_player_label(str(row.get("player", "")), 12)
        if str(row.get("type")) == "SubstitutionOff":
            pending_off.append((minute, name))
        else:
            match_idx = next(
                (idx for idx, item in enumerate(pending_off) if item[0] == minute), None
            )
            off_name = pending_off.pop(match_idx)[1] if match_idx is not None else "—"
            substitutions.append((minute, name, off_name))
    for minute, off_name in pending_off:
        substitutions.append((minute, "—", off_name))
    return positions, edges, sub_on, sub_off, substitutions, int(len(passes))


def _network_resolve(label, names):
    """Map a compact substitution label back to a full player name."""
    stem = str(label).rstrip("…").strip()
    if not stem or stem == "—":
        return None
    parts = {name: (name.split() or [name])[-1] for name in names}
    for test in (
        lambda n, last: last == stem,
        lambda n, last: last.startswith(stem),
        lambda n, last: stem in n,
    ):
        for name, last in parts.items():
            if test(name, last):
                return name
    return None


def _network_repel(anchor, radii, half_w, length, gap=1.6, steps=600):
    """Push overlapping nodes apart while keeping each near its true position."""
    names = list(anchor)
    pos = {n: np.array(anchor[n], dtype=float) for n in names}
    for _ in range(steps):
        moved = False
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                d = pos[a] - pos[b]
                dist = float(np.hypot(*d))
                if dist < 1e-6:
                    d, dist = np.array([1.0, 0.0]), 1.0
                need = radii[a] + radii[b] + gap
                if dist < need:
                    push = (need - dist) / 2 * (d / dist)
                    pos[a] += push
                    pos[b] -= push
                    moved = True
        for n in names:
            pos[n] += (np.array(anchor[n]) - pos[n]) * 0.006
            pos[n][0] = float(np.clip(pos[n][0], -half_w + radii[n], half_w - radii[n]))
            pos[n][1] = float(np.clip(pos[n][1], radii[n], length - radii[n]))
        if not moved:
            break
    return pos


def pass_network(events, players, team_id, number, half):
    """Who linked with whom in one half, with the changes marked where they happened.

    A circle is a player at his average touch position; a faded one with a ring went off,
    a square came on, and a short dotted line joins each to the player he replaced. Links
    carry no arrowheads: the picture is the shape of the team's connections, and each pair
    is the sum of both ways.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    rb = report_board
    positions, edges, sub_on, sub_off, substitutions, completed_links = _half_network_data(
        events, players, team_id, half
    )
    team_name, team_color = TEAM_NAME[team_id], _team_mark_color(team_id)
    names = [str(n) for n in positions.index]
    last = {n: _surname(n) for n in names}
    # Two men of one surname keep their initials, or the lists name neither.
    said = {
        n: f"{n[0]}. {last[n]}"
        if list(last.values()).count(last[n]) > 1 and n != last[n]
        else last[n]
        for n in names
    }

    # ── who came on and off, and for whom ───────────────────────────────────
    on_min, replaced, instead = {}, {}, {}
    for minute, on_label, off_label in substitutions:
        off_name = _network_resolve(off_label, names)
        on_name = _network_resolve(on_label, names)
        if on_name:
            on_min[on_name] = minute
            # An interval change stands at the first minute of the second half.
            if half == 2:
                on_min[on_name] = max(minute, 46)
            instead[on_name] = off_label
        if off_name and on_name:
            replaced[on_name] = off_name
    went_off = {n for n in names if n in sub_off}
    came_on = {n for n in names if n in sub_on}

    # ── links: one line per pair, both ways summed ──────────────────────────
    pair_total = {}
    for _, edge in edges.iterrows():
        key = tuple(sorted((str(edge["player"]), str(edge["next_player"]))))
        pair_total[key] = pair_total.get(key, 0) + int(edge["passes"])
    ranked = sorted(pair_total.items(), key=lambda item: -item[1])
    top_count = float(ranked[0][1]) if ranked else 1.0
    # The strongest nine, and then each player's own strongest link if the nine
    # left him unconnected.
    shown = list(ranked[:9])
    linked = {name for (a, b), _ in shown for name in (a, b)}
    for name in names:
        own = [(pair, count) for pair, count in ranked if name in pair and count >= 3]
        if name not in linked and own:
            shown.append(own[0])
            linked.update(own[0][0])

    tied = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
    if ranked and not tied:
        a, b = ranked[0][0]
        title = f"{said[a]} and {said[b]} linked up most"
    else:
        touched = positions["touches"].sort_values(ascending=False)
        alone = len(touched) > 1 and touched.iloc[0] > touched.iloc[1]
        title = f"{said[touched.index[0]]} saw most of the ball" if alone else "Who passed to whom"
    fig, y = rb.open_page(
        f"Pass network  ·  {team_name}  ·  {'First' if half == 1 else 'Second'} half",
        title,
        "Each circle is a player's average position. Thicker line = more passes between the two.",
        "Circle size = touches in the half. Only the strongest links are drawn.",
        rule=team_color,
    )
    y = rb.figures(
        fig, y, [(str(completed_links), "completed links"), (str(len(names)), "players used")]
    )

    # ── geometry ────────────────────────────────────────────────────────────
    pitch, inch = _report_pitch(fig, [0.335, 0.03, 0.375, 0.94], -1.5)
    anchor, touches = {}, {}
    for name in names:
        px, py = player_position_xy([positions.at[name, "x"]], [positions.at[name, "y"]])
        anchor[name] = (float(px[0]), float(py[0]))
        touches[name] = float(positions.at[name, "touches"])
    max_touch = max(touches.values() or [1.0]) or 1.0
    radii = {n: 1.9 + 1.7 * np.sqrt(touches[n] / max_touch) for n in names}
    pos = _network_repel(anchor, radii, PITCH_WIDTH / 2, PITCH_LENGTH)

    ink, weights = [], []
    for (a, b), count in shown:
        share = count / top_count
        pitch.plot(
            [pos[a][0], pos[b][0]],
            [pos[a][1], pos[b][1]],
            color=rb.INK,
            lw=1.2 + 6 * share**1.3,
            alpha=0.18 + 0.5 * share,
            solid_capstyle="round",
            zorder=2,
        )
        points = rb.points_along(*pos[a], *pos[b])
        ink.append(points)
        weights.append(np.full(len(points), 1.0 + 4.0 * share))

    def dotted(ax, start, end, shrink=(0.0, 0.0), bend=-0.25):
        ax.add_patch(
            FancyArrowPatch(
                tuple(start),
                tuple(end),
                connectionstyle=f"arc3,rad={bend}",
                arrowstyle="-",
                lw=2.0,
                linestyle=(0, (1.0, 2.0)),
                color=rb.ACCENT,
                shrinkA=shrink[0],
                shrinkB=shrink[1],
                zorder=3,
            )
        )

    for on_name, off_name in replaced.items():
        gap = np.hypot(*(pos[off_name] - pos[on_name])) - radii[off_name] - radii[on_name]
        if gap >= 0.6:
            shrink = [radii[n] * inch * 72 + 2 for n in (off_name, on_name)]
            dotted(pitch, pos[off_name], pos[on_name], shrink)

    faded = _dim(team_color)

    def node(ax, x, y_, r, kind, zorder=5.0):
        """One player's mark: "on" a square, "off" faded with a ring, else a plain circle."""
        if kind == "on":
            ax.add_patch(
                FancyBboxPatch(
                    (x - r * 0.93, y_ - r * 0.93),
                    2 * r * 0.93,
                    2 * r * 0.93,
                    boxstyle=f"round,pad=0,rounding_size={r * 0.38}",
                    facecolor=team_color,
                    edgecolor=rb.INK,
                    lw=2.0,
                    zorder=zorder,
                )
            )
            return team_color
        face, edge, width = (faded, rb.ACCENT, 2.2) if kind == "off" else (team_color, rb.PAGE, 2.2)
        rb.disc(ax, x, y_, r, face, edge, width, zorder=zorder)
        return face

    shirts = shirt_number_map(players)
    for name in names:
        kind = "on" if name in came_on else "off" if name in went_off else "start"
        fill = node(pitch, *pos[name], radii[name], kind)
        pitch.text(
            pos[name][0],
            pos[name][1] - 0.2,  # the display face sits a little high in its box
            str(shirts.get(name) or ""),
            color=text_on_fill(fill),
            ha="center",
            va="center",
            zorder=6,
            **display(15 + 5 * (radii[name] - 1.9) / 1.7),
        )

    discs = [(*pos[n], radii[n]) for n in names]
    metre, taken = rb.SIZE[0] / inch, []
    lines = (np.vstack(ink), np.concatenate(weights)) if ink else (None, None)
    bounds = (-PITCH_WIDTH / 2 - 0.8, -1.0, PITCH_WIDTH / 2 + 0.8, PITCH_LENGTH + 1)
    font = dict(fontsize=11.5, fontweight="bold")
    for name in sorted(names, key=lambda n: -radii[n]):
        size = (metre * rb.text_width(fig, said[name], **font) + 0.3, 11.5 * 1.15 / 72 / inch)
        own = (*pos[name], radii[name])
        # A name must read as its own circle's, so it keeps clear of the others; where the
        # crowd leaves no such spot it only has to stay off them.
        spot = next(
            (
                found
                for clear, apart in ((1.1, 1.0), (1.1, 0.2), (0.3, 0.2))
                if (
                    found := rb.place_label(
                        own, size, discs, taken, bounds, *lines, clear, 6.0, apart
                    )
                )
            ),
            None,
        )
        if spot is None:
            continue
        box, _, gap = spot
        taken.append(box)
        if gap > 2.4:
            rb.leader(pitch, own, box, rb.SOFT)
        pitch.text(
            (box[0] + box[2]) / 2,
            (box[1] + box[3]) / 2,
            said[name],
            color=rb.INK,
            ha="center",
            va="center",
            zorder=9,
            path_effects=rb.halo(3.5),
            **font,
        )

    # ── key: only the shapes this half uses ─────────────────────────────────
    marks = [("start", "Started, stayed on")] if went_off or came_on else []
    marks += [("off", "Went off")] if went_off else []
    marks += [("on", "Came on")] if came_on else []
    marks += [("for", "Who replaced whom")] if replaced else []
    key = rb.inches(fig, [rb.LEFT, y - 0.02 - 0.042 * len(marks), 0.27, 0.042 * len(marks) or 0.01])
    for i, (kind, label) in enumerate(marks):
        y_ = 0.042 * rb.SIZE[1] * (i + 0.5)
        if kind == "for":
            dotted(key, (0.02, y_), (0.34, y_), bend=0)
        else:
            node(key, 0.15, y_, 0.115, kind)
        key.text(0.45, y_, label, color=rb.SOFT, fontsize=12, va="center")

    # ── right: the busiest pairs, the busiest men, the changes ──────────────
    x0, wide = 0.745, 0.225
    changes = sorted(came_on, key=lambda n: (on_min.get(n, 999), said[n]))
    pairs = ranked[: 5 if changes else 6]
    rb.heading(fig, x0, 0.942, "Most passes between two")
    step = 0.074
    top = 0.918 - step * len(pairs)
    if pairs:
        rows = [(f"{said[a]} – {said[b]}", count) for (a, b), count in pairs]
        rb.bar_list(fig, [x0, top, wide, step * len(pairs)], rows, team_color)
    busiest = sorted(touches.items(), key=lambda item: -item[1])[: 3 if changes else 5]
    rb.heading(fig, x0, top - 0.040, "Most involved")
    head = top - 0.064
    top = head - step * len(busiest)
    if busiest:
        rows = [(said[name], count) for name, count in busiest]
        rb.bar_list(fig, [x0, top, wide, step * len(busiest)], rows, team_color, " touches")
    if changes:
        rb.heading(fig, x0, top - 0.040, "Changes")
        line = min(0.031, (top - 0.075) / len(changes))
        for i, name in enumerate(changes):
            y_ = top - 0.073 - i * line
            fig.text(
                x0,
                y_,
                f"{on_min[name]}′" if name in on_min else "",
                color=rb.SOFT,
                fontsize=12,
                va="center",
            )
            who = fig.text(
                x0 + 0.030,
                y_,
                said[name],
                color=rb.INK,
                fontsize=12,
                fontweight="bold",
                va="center",
            )
            gone = said.get(replaced.get(name)) or instead.get(name, "—")
            if gone != "—":
                right = who.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width
                text = f"for {gone}"
                room = x0 + wide + 0.005 - right - 0.008
                fig.text(
                    right + 0.008,
                    y_,
                    text,
                    color=rb.SOFT,
                    fontsize=rb.fit(fig, text, 12, room),
                    va="center",
                )

    suffix = "1h" if half == 1 else "2h"
    return save(
        fig,
        f"{number:02d}{'a' if half == 1 else 'b'}_pass_network_{_team_slug(team_id)}_{suffix}.png",
    )


def smooth_heat(px, py, weights=None, sigma=3.4):
    """A point pattern as a surface: counts on a one-metre grid, then blurred.

    Returns an array indexed ``[y, x]`` over the pitch, ready for ``imshow`` with
    ``extent=[-W/2, W/2, 0, L]``. A grid of boxes shows where the counting
    stopped; the blur shows where the play was, which is what a heat map is for.
    ``px, py`` are pitch metres, as ``attack_xy`` returns them.
    """

    grid, _, _ = np.histogram2d(
        np.asarray(py, dtype=float),
        np.asarray(px, dtype=float),
        bins=[int(PITCH_LENGTH), int(PITCH_WIDTH)],
        range=[[0, PITCH_LENGTH], [-PITCH_WIDTH / 2, PITCH_WIDTH / 2]],
        weights=None if weights is None else np.asarray(weights, dtype=float),
    )
    return gaussian_filter(grid, sigma=sigma, mode="constant")


def _heat_cmap(team_mark, name):
    """Page colour to the team's own colour, lifted at the top so the hot core reads."""
    rgb = np.asarray(mcolors.to_rgb(team_mark), dtype=float)
    dark = mcolors.to_hex(rgb * 0.38)
    mid = mcolors.to_hex(rgb * 0.78)
    light = mcolors.to_hex(rgb + (1.0 - rgb) * 0.55)
    return LinearSegmentedColormap.from_list(name, [BG, dark, mid, team_mark, light])


CELL_COLUMNS = 8
CELL_ROWS = 12


def cell_counts(px, py, weights=None, columns=CELL_COLUMNS, rows=CELL_ROWS):
    """Points in equal squares over the whole pitch, indexed ``[row, column]``.

    ``px, py`` are pitch metres from ``attack_xy``, so a column is a strip of the
    pitch's width and a row a strip of its length, and the cells are close to
    square: eight across 68 m, twelve along 105 m, 8.5 by 8.75 m. Counting in
    the same frame the board is drawn in keeps left on the left; counting raw
    feed width put the wings the wrong way round.
    """
    grid, _, _ = np.histogram2d(
        np.asarray(py, dtype=float),
        np.asarray(px, dtype=float),
        bins=[rows, columns],
        range=[[0, PITCH_LENGTH], [-PITCH_WIDTH / 2, PITCH_WIDTH / 2]],
        weights=None if weights is None else np.asarray(weights, dtype=float),
    )
    return grid


def draw_cell_heat(
    pitch, grid, cmap, vmax, labels=8, fmt="{:.0f}", every_value=False, lines=True, size=8.5
):
    """Paint ``grid`` as squares over the pitch and number the hottest ``labels``.

    Returns the mesh, for a colour bar. Exactly ``labels`` cells are numbered in
    bold on a chip, ties broken by position. With ``every_value`` every other
    lit square is numbered too, in small plain type. ``lines=False`` leaves the pitch
    markings to the caller; ``size`` is the bold figures' size.
    """
    rows, columns = grid.shape
    x_edges = np.linspace(-PITCH_WIDTH / 2, PITCH_WIDTH / 2, columns + 1)
    y_edges = np.linspace(0, PITCH_LENGTH, rows + 1)
    mesh = pitch.pcolormesh(
        x_edges,
        y_edges,
        grid,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        shading="flat",
        edgecolors=GRID,
        linewidth=0.58,
        alpha=0.98,
        zorder=1,
    )
    if lines:
        draw_long_pitch(pitch)
    hottest = set(np.argsort(grid.ravel(), kind="stable")[::-1][:labels].tolist())
    for row in range(rows):
        for column in range(columns):
            value = float(grid[row, column])
            if value <= 0:
                continue
            fill = mcolors.to_hex(cmap(min(value / vmax, 1.0)))
            if (row * columns + column) not in hottest:
                # Every other lit square still carries its number, smaller and
                # without a chip, so the whole map can be read without the
                # colour bar. Squares that round to nothing stay blank.
                if not every_value or fmt.format(value) in {"0", "0.0", "0.00"}:
                    continue
                pitch.text(
                    (x_edges[column] + x_edges[column + 1]) / 2,
                    (y_edges[row] + y_edges[row + 1]) / 2,
                    fmt.format(value),
                    color=text_on_fill(fill),
                    alpha=0.82,
                    fontsize=6.6,
                    ha="center",
                    va="center",
                    zorder=6,
                )
                continue
            pitch.text(
                (x_edges[column] + x_edges[column + 1]) / 2,
                (y_edges[row] + y_edges[row + 1]) / 2,
                fmt.format(value),
                color=text_on_fill(fill),
                fontsize=size,
                fontweight="bold",
                ha="center",
                va="center",
                # Above the arrows drawn over the cells, on a chip of the cell's
                # own colour: an arrow through "1.34" printed it as "1.‹4".
                zorder=7,
                bbox=dict(facecolor=fill, edgecolor="none", pad=1.2, alpha=0.95),
                path_effects=label_outline(fill),
            )
    return mesh


def xt_map(events, team_id, number):
    """Where a side's passes and carries added danger, its three best moves drawn on top."""
    rb = report_board
    eligible = events[
        events["type"].isin(["Pass", "Carry"])
        & events["outcome"].astype(str).str.lower().eq("successful")
    ].dropna(subset=["x", "y", "end_x", "end_y"])
    eligible = eligible.assign(
        xT=pd.to_numeric(eligible["xT"], errors="coerce").fillna(0).clip(lower=0)
    )
    team = eligible[eligible["team_id"].eq(team_id)].copy()
    team["px"], team["py"] = attack_xy(team["x"], team["y"])
    team_name, colour = TEAM_NAME[team_id], _team_mark_color(team_id)

    total = float(team["xT"].sum())
    lane = pd.cut(
        team["px"],
        [-np.inf, -PITCH_WIDTH / 6, PITCH_WIDTH / 6, np.inf],
        labels=["left", "middle", "right"],
    )
    lanes = team.groupby(lane, observed=False)["xT"].sum()
    best = str(lanes.idxmax()) if total > 0 else ""
    share = float(lanes.max()) / total if total > 0 else 0.0
    if total <= 0:
        title = "No pass or carry added danger"
    elif round(100 * share) > 50:
        title = (
            f"Most danger came {'through the middle' if best == 'middle' else f'down the {best}'}"
        )
    elif share >= 0.4:
        title = f"The {best} was the main source of danger"
    else:
        title = "Danger came from all across the pitch"
    fig, y = rb.open_page(
        f"Danger map  ·  {team_name}",
        title,
        "Where the passes and carries that raised the chance of a goal began. Stronger colour = more danger (xT).",
        "xT: how much a move raises the chance of a goal. Both teams share one colour scale.",
        rule=colour,
    )
    rows = [(f"{total:.2f}", "xT from passes and carries")]
    if best:
        rows.append((f"{100 * share:.0f}%", f"of it from the {best}"))
    y = rb.figures(fig, y, rows)

    cmap = LinearSegmentedColormap.from_list(
        f"xt_report_{team_id}", [rb.PAGE, _dim(colour, 0.45), colour]
    )

    def squares(frame):
        px, py = attack_xy(frame["x"].to_numpy(), frame["y"].to_numpy())
        return cell_counts(px, py, frame["xT"].to_numpy())

    grids = [squares(g) for _, g in eligible.groupby("team_id")]
    # The scale tops out at the 95th percentile of the lit squares, not at the
    # hottest one: a single square worth 3.79 beside a median of 0.14 took the
    # whole ramp and left every other square the colour of the page.
    lit = np.concatenate([grid[grid > 0] for grid in grids] + [np.array([0.001])])
    vmax = max(float(np.percentile(lit, 95)), 0.001)
    pitch, inch = _report_pitch(fig, [0.335, 0.03, 0.375, 0.94], -1.5)
    heat = squares(team) if len(team) else np.zeros((CELL_ROWS, CELL_COLUMNS))
    mesh = draw_cell_heat(pitch, heat, cmap, vmax, labels=5, fmt="{:.2f}", lines=False, size=12)
    mesh.set_zorder(0.5)

    # The strongest three are drawn; the list on the right carries the next ones.
    top = team[team["xT"] >= 0.005].nlargest(5, "xT")
    named = [f"{_surname(str(r.player))} {int(r.minute)}′".strip() for r in top.itertuples()]
    starts = []
    for row in top.head(3).itertuples():
        end = attack_xy([row.end_x], [row.end_y])
        _move(pitch, (row.px, row.py), (end[0][0], end[1][0]), rb.INK, 2.4, zorder=5, head=15)
        rb.disc(pitch, row.px, row.py, 0.75, rb.INK, rb.PAGE, 1.2, zorder=6)
        starts.append((row.px, row.py, 0.75))
    figures_ = [t.get_position() for t in pitch.texts if t.get_text()]
    taken = [(x - 3.6, y_ - 2.2, x + 3.6, y_ + 2.2) for x, y_ in figures_]
    bounds = (-PITCH_WIDTH / 2, 0, PITCH_WIDTH / 2, PITCH_LENGTH)
    _name_marks(fig, pitch, inch, list(zip(starts, named)), starts, bounds, taken, reach=14.0)

    # ── key ─────────────────────────────────────────────────────────────────
    key = rb.inches(fig, [rb.LEFT, y - 0.112, 0.27, 0.10])
    for i, step in enumerate(np.linspace(0.08, 1, 6)):
        key.add_patch(Rectangle((0.62 + 0.3 * i, 0.12), 0.27, 0.22, color=cmap(step), lw=0))
    key.text(0, 0.23, "Less", color=rb.SOFT, fontsize=12, va="center")
    key.text(2.55, 0.23, "More", color=rb.SOFT, fontsize=12, va="center")
    if len(top):
        _move(key, (0, 0.66), (0.44, 0.66), rb.INK, 2.4, head=15)
        drawn = min(3, len(top))
        said = f"The {drawn} most dangerous moves" if drawn > 1 else "The most dangerous move"
        key.text(0.62, 0.66, said, color=rb.SOFT, fontsize=12, va="center")

    players = team.groupby("player")["xT"].sum().sort_values(ascending=False)
    players = players[players >= 0.005].head(5)
    rb.lists(
        fig,
        [
            ("Most dangerous moves", list(zip(named, top["xT"])), colour, "{:.2f}", " xT"),
            (
                "Most danger added",
                [(_surname(str(n)), v) for n, v in players.items()],
                colour,
                "{:.2f}",
                " xT",
            ),
        ],
    )
    return save(fig, f"{number:02d}_xt_map_{_team_slug(team_id)}.png")


def draw_zone_flow(
    pitch, frame, done, colour, columns=5, rows_n=7, min_count=4, labels=True, scale=1.0
):
    """One arrow per zone: the way the passes from it went, on average.

    Hundreds of origin-destination lines are a texture, not a map. A zone of a
    ``columns`` x ``rows_n`` grid is drawn once instead: an arrow in the
    direction its passes went on average, as thick as it is busy and as solid as
    its completion rate, so a side that circulates and a side that launches
    read differently at a glance. ``done`` flags each row of ``frame`` as
    completed. Arrows are kept on the pitch; zones with fewer than ``min_count``
    passes are left out.
    """
    if frame is None or len(frame) == 0:
        return 0
    start_x, start_y = attack_xy(frame["x"].to_numpy(), frame["y"].to_numpy())
    end_x, end_y = attack_xy(frame["end_x"].to_numpy(), frame["end_y"].to_numpy())
    work = pd.DataFrame(
        {
            "sx": np.asarray(start_x, dtype=float),
            "sy": np.asarray(start_y, dtype=float),
            "ex": np.asarray(end_x, dtype=float),
            "ey": np.asarray(end_y, dtype=float),
            "done": np.asarray(done, dtype=bool),
        }
    )
    work["col"] = np.clip(
        ((work["sx"] + PITCH_WIDTH / 2) / PITCH_WIDTH * columns).astype(int), 0, columns - 1
    )
    work["row"] = np.clip((work["sy"] / PITCH_LENGTH * rows_n).astype(int), 0, rows_n - 1)
    zones = work.groupby(["col", "row"])
    busiest = max(int(zones.size().max()), 1)
    cell_w, cell_h = PITCH_WIDTH / columns, PITCH_LENGTH / rows_n
    drawn = 0
    for (col, row_), group in zones:
        if len(group) < min_count:
            continue
        cx = -PITCH_WIDTH / 2 + (col + 0.5) * cell_w
        cy = (row_ + 0.5) * cell_h
        dx = float(group["ex"].mean() - group["sx"].mean())
        dy = float(group["ey"].mean() - group["sy"].mean())
        length = float(np.hypot(dx, dy))
        if length < 1.0:
            continue
        reach = min(length, cell_h * 1.55)
        dx, dy = dx / length * reach, dy / length * reach
        # Keep the whole arrow on the pitch: a goalkeeper's zone pointing
        # upfield would otherwise start behind his own goal line.
        cx = float(
            np.clip(cx, -PITCH_WIDTH / 2 + abs(dx) / 2 + 1, PITCH_WIDTH / 2 - abs(dx) / 2 - 1)
        )
        cy = float(np.clip(cy, abs(dy) / 2 + 1.5, PITCH_LENGTH - abs(dy) / 2 - 1.5))
        rate = float(group["done"].mean())
        share = len(group) / busiest
        arrow = pitch.annotate(
            "",
            xy=(cx + dx / 2, cy + dy / 2),
            xytext=(cx - dx / 2, cy - dy / 2),
            arrowprops=dict(
                arrowstyle="-|>",
                color=colour,
                alpha=0.30 + 0.62 * rate,
                lw=(1.6 + 5.0 * share) * scale,
                mutation_scale=(10 + 14 * share) * scale,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=3,
        )
        if arrow.arrow_patch is not None:
            arrow.arrow_patch.set_path_effects(
                [
                    path_effects.Stroke(linewidth=(2 + 5.0 * share) * scale + 1.6, foreground=BG),
                    path_effects.Normal(),
                ]
            )
        if labels:
            pitch.text(
                cx - dx / 2,
                cy - dy / 2 - 2.2,
                str(len(group)),
                color=TEXT,
                fontsize=7.5,
                ha="center",
                va="top",
                zorder=6,
                path_effects=[path_effects.withStroke(linewidth=2.4, foreground=BG)],
            )
        drawn += 1
    return drawn


def pass_map(events, team_id, number):
    """Every pass, split by the third it was played from, one full pitch each.

    Five hundred arrows on one pitch were a texture: the build-up from the back,
    the circulation through midfield and the final-third combinations all lay
    on top of one another. An averaged arrow per zone was tried and cancelled
    passes going opposite ways into stubs. Splitting the real passes by where
    they were played keeps every pass and gives each phase its own pitch.
    """
    rb = report_board
    frame = events[events["team_id"].eq(team_id) & events["type"].astype(str).eq("Pass")].copy()
    frame = frame.dropna(subset=["x", "y", "end_x", "end_y"])
    completed = frame["outcome"].astype(str).str.lower().eq("successful")
    key_pass = as_bool(frame.get("is_key_pass", pd.Series(False, index=frame.index)))
    team_name, colour = TEAM_NAME[team_id], _team_mark_color(team_id)
    share = 100 * completed.sum() / max(len(frame), 1)
    fig, y = rb.open_page(
        f"Pass map  ·  {team_name}",
        f"{share:.0f}% of passes found a team-mate" if len(frame) else "No passes",
        "Every pass, on three pitches: played from their own third, from midfield, and from the final third.",
        "Key pass: the pass before a shot. Forward: at least 5% of the pitch closer to the other goal.",
        rule=colour,
    )
    y = rb.figures(
        fig,
        y,
        [(f"{len(frame)}", "passes"), (f"{int(key_pass.sum())}", "key passes")],
    )
    looks = (
        ("Completed", colour, 1.1, 0.75),
        ("Not completed", rb.DIM, 0.9, 0.55),
        ("Key pass", rb.INK, 2.2, 1.0),
    )
    key = rb.inches(fig, [rb.LEFT, y - 0.146, 0.27, 0.136])
    for i, (label, c, lw, alpha) in enumerate(looks):
        _move(key, (0, 0.2 + 0.4 * i), (0.5, 0.2 + 0.4 * i), c, lw + 0.6, alpha, head=12)
        key.text(0.68, 0.2 + 0.4 * i, label, color=rb.SOFT, fontsize=12, va="center")

    edges = [0, 100 / 3, 200 / 3, 100.01]
    for k, name in enumerate(("Own third", "Midfield", "Final third")):
        left = 0.330 + k * 0.2215
        part = frame[frame["x"].between(edges[k], edges[k + 1], inclusive="left")]
        done, keys = completed[part.index], key_pass[part.index]
        n = len(part)
        if k < 2:
            onward = int((part.loc[done, "end_x"] >= edges[k + 1]).sum())
            reach = "reached the next third"
        else:
            # Into it, not about in it: a pass that began in the box did not reach it.
            onward = int(box_entry_mask(part).sum())
            reach = "reached the box"
        forward = int((part["end_x"] > part["x"] + 5).sum())
        rb.heading(fig, left, 0.942, name)
        value = f"{100 * done.sum() / n:.0f}%" if n else "–"
        fig.text(left, 0.888, value, color=rb.INK, va="center", **display(34))
        beside = left + rb.text_width(fig, value, **display(34)) + 0.010
        fig.text(
            beside, 0.899, f"of {n} passes completed", color=rb.SOFT, fontsize=11.5, va="center"
        )
        fig.text(
            beside,
            0.873,
            f"{100 * forward / max(n, 1):.0f}% played forward",
            color=rb.SOFT,
            fontsize=11.5,
            va="center",
        )
        fig.text(left, 0.832, f"{onward} {reach}", color=rb.INK, fontsize=12.5, va="center")

        ax, _ = _report_pitch(
            fig, [left, 0.222, 0.2085, 0.583], -0.8, PITCH_LENGTH + 0.8, PITCH_WIDTH / 2 + 0.5
        )
        lo, hi = (min(edge, 100) * PITCH_LENGTH / 100 for edge in edges[k : k + 2])
        ax.add_patch(
            Rectangle(
                (-PITCH_WIDTH / 2, lo),
                PITCH_WIDTH,
                hi - lo,
                facecolor=colour,
                alpha=0.13,
                lw=0,
                zorder=0,
            )
        )
        layers = (
            (part[~done], looks[1], 2),
            (part[done & ~keys], looks[0], 3),
            (part[keys], looks[2], 4),
        )
        for subset, (_, c, lw, alpha), z in layers:
            starts = np.column_stack(attack_xy(subset["x"], subset["y"]))
            ends = np.column_stack(attack_xy(subset["end_x"], subset["end_y"]))
            for start, end in zip(starts, ends):
                _move(ax, tuple(start), tuple(end), c, lw, alpha, z, 12 if z == 4 else 6)
        busiest = part.groupby("player").size().sort_values(ascending=False, kind="stable").head(3)
        if len(busiest):
            rows = [(_surname(str(name)), int(count)) for name, count in busiest.items()]
            tall = 0.056 * len(rows)
            rb.bar_list(fig, [left, 0.204 - tall, 0.2, tall], rows, colour, " passes")
    return save(fig, f"{number:02d}_pass_map_{_team_slug(team_id)}.png")


# ── Goalkeeper goal-frame plot ──────────────────────────────────────────
# Opta reports the crossing point in the same 0-100 scale as pitch width:
# the posts sit at 45.2 and 54.8, and the crossbar at a height of 38.
_OPTA_POST_LEFT = 45.2
_OPTA_POST_RIGHT = 54.8
_OPTA_CROSSBAR = 38.0

# Placement qualifiers, used when the provider gives the zone but not the exact
# crossing point. Values are fractions of the goal: x in -1..1 across the width,
# y in 0..1 up the height. Off-target zones deliberately sit outside that range.
_PLACEMENT_ZONES = {
    "lowleft": (-0.62, 0.18),
    "lowcentre": (0.00, 0.16),
    "lowright": (0.62, 0.18),
    "highleft": (-0.62, 0.76),
    "highcentre": (0.00, 0.80),
    "highright": (0.62, 0.76),
    "missleft": (-1.45, 0.42),
    "missright": (1.45, 0.42),
    "misshigh": (0.00, 1.20),
    "missleftandhigh": (-1.30, 1.14),
    "missrightandhigh": (1.30, 1.14),
    "missleftandlow": (-1.45, 0.14),
    "missrightandlow": (1.45, 0.14),
}
_BODY_PART_MARKERS = {
    "rightfoot": ("o", "Right foot"),
    "leftfoot": ("s", "Left foot"),
    "head": ("^", "Header"),
}


def _placement_xy(row) -> tuple[float, float] | None:
    """Return a shot's crossing point as (x in -1..1, y in 0..1) of the goal.

    Prefers the provider's exact GoalMouthY/GoalMouthZ. Falls back to the
    placement qualifier when only the zone was recorded, spreading shots inside
    the zone with a deterministic offset so repeat placements stay separable
    without moving between runs.
    """
    gy = pd.to_numeric(pd.Series([row.get("goal_mouth_y")]), errors="coerce").iloc[0]
    gz = pd.to_numeric(pd.Series([row.get("goal_mouth_z")]), errors="coerce").iloc[0]
    if pd.notna(gy) and pd.notna(gz):
        span = (_OPTA_POST_RIGHT - _OPTA_POST_LEFT) / 2.0
        x = (float(gy) - (_OPTA_POST_LEFT + span)) / span
        y = float(gz) / _OPTA_CROSSBAR
        return x, y

    tokens = {
        token.strip().strip("'\"").lower()
        for token in re.split(r"[,\[\]]", str(row.get("qualifier_names") or ""))
    }
    for token in tokens:
        if token in _PLACEMENT_ZONES:
            base_x, base_y = _PLACEMENT_ZONES[token]
            # Deterministic jitter keyed on the event so the same shot always
            # lands in the same spot.
            seed = int(hashlib.md5(str(row.get("event_id")).encode()).hexdigest(), 16)
            return base_x + ((seed % 100) / 100 - 0.5) * 0.30, base_y + (
                ((seed // 100) % 100) / 100 - 0.5
            ) * 0.22
    return None


def _draw_goal_frame(ax, accent: str) -> None:
    """Goal posts, crossbar, net grid and the surrounding off-target margin.

    Limits are kept just wide enough for the off-target zones; any more
    headroom renders as dead space above the crossbar.
    """
    ax.set_xlim(-1.78, 1.78)
    ax.set_ylim(-0.20, 1.40)
    ax.set_aspect("equal")
    ax.axis("off")

    # Net: a light grid inside the frame only.
    for gx in np.linspace(-1, 1, 13):
        ax.plot([gx, gx], [0, 1], color=PITCH_LINE, lw=0.35, alpha=0.13, zorder=1)
    for gy in np.linspace(0, 1, 7):
        ax.plot([-1, 1], [gy, gy], color=PITCH_LINE, lw=0.35, alpha=0.13, zorder=1)

    # Posts + crossbar, drawn thick the way a real goal frame reads.
    ax.plot([-1, -1], [0, 1], color=PITCH_LINE, lw=3.4, solid_capstyle="round", zorder=3)
    ax.plot([1, 1], [0, 1], color=PITCH_LINE, lw=3.4, solid_capstyle="round", zorder=3)
    ax.plot([-1, 1], [1, 1], color=PITCH_LINE, lw=3.4, solid_capstyle="round", zorder=3)
    # Ground line runs past the posts so off-target shots have context.
    ax.plot([-1.74, 1.74], [0, 0], color=PITCH_LINE, lw=1.0, alpha=0.45, zorder=2)
    ax.add_patch(Rectangle((-1, 0), 2, 1, facecolor=accent, alpha=0.045, lw=0, zorder=0))


def _keeper_name(players: pd.DataFrame, team_id: int) -> str:
    """Return the team's goalkeeper, preferring the starter."""
    if players is None or players.empty or "position" not in players.columns:
        return "Goalkeeper"
    keepers = players[
        players["team_id"].eq(team_id) & players["position"].astype(str).str.upper().eq("GK")
    ]
    if keepers.empty:
        return "Goalkeeper"
    if "is_first_xi" in keepers.columns:
        starters = keepers[as_bool(keepers["is_first_xi"])]
        if not starters.empty:
            keepers = starters
    return str(keepers.iloc[0]["name"])


def gk_saves(events, xg, players):
    """One goal frame per keeper: where each shot he faced crossed the line, and how he did."""
    rb = report_board
    is_pso = pd.Series(False, index=events.index, dtype=bool)
    if "is_penalty_shootout" in events.columns:
        is_pso |= as_bool(events["is_penalty_shootout"])
    if "period_code" in events.columns:
        is_pso |= (
            events["period_code"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(("pso", "penaltyshootout"))
        )
    events = events[~is_pso]
    shots = events[as_bool(events["is_shot"])].copy()
    shots["xG"] = pd.to_numeric(shots["xG"], errors="coerce").fillna(0).clip(lower=0)
    # Which goal a shot was heading for is the credited team's opponent's goal,
    # not the striker's opponent's. An own goal is logged on the scorer's own
    # team_id but entered their OWN net, so it belongs on their keeper's frame,
    # never on the opposition keeper's.
    shots["_credited_team"] = base.credited_team(shots)

    sides = []
    for keeper_team, shooting_team in ((HOME_ID, AWAY_ID), (AWAY_ID, HOME_ID)):
        keepers = _keepers(events, players, keeper_team)
        faced = shots[shots["_credited_team"].eq(shooting_team)]
        # The keeper's own saves, as his profile and the poster count them.
        # "SavedShot" is the shot's outcome, not who stopped it: at Paris it
        # credited Safonov with Neves's block of Yamal at 65:00 and missed his
        # save from Cancelo eleven seconds later, filed as a missed shot -- 3
        # here against 4 on his card. The keeper's Save events, without the
        # outfielder blocks the feed files under the same type, are what he did.
        saves = int(
            (
                events["team_id"].eq(keeper_team)
                & events["type"].astype(str).eq("Save")
                & events["player"].astype(str).isin(keepers)
                & ~events.get("qualifier_names", pd.Series("", index=events.index))
                .astype(str)
                .str.contains("OutfielderBlock", na=False)
            ).sum()
        )
        sides.append((keeper_team, shooting_team, keepers, faced, saves))

    (_, _, first, _, a), (_, _, second, _, b) = sides
    if a == b:
        title = f"{a or 'No'} save{'' if a == 1 else 's'} for each keeper"
    else:
        (more, most), (less, least) = sorted(((first, a), (second, b)), key=lambda s: -s[1])
        more, less = (" and ".join(_surname(name) for name in side) for side in (more, less))
        title = f"{more} made {most} save{'' if most == 1 else 's'}, {less} {least or 'none'}"
    fig, y = rb.open_page(
        "Goalkeepers",
        title,
        "Where each shot crossed the goal line, seen from behind the shooter. Bigger circle = better chance (xG).",
        "Goals prevented: goals an average keeper would have let in from these shots, minus goals let in. "
        "Penalties and own goals are left out. Blocked shots never reached the keeper, so they are not drawn.",
    )
    kinds = [
        ("Goal", "Goal"),
        ("SavedShot", "Saved"),
        ("MissedShots", "Off target"),
        ("ShotOnPost", "Hit the woodwork"),
    ]

    def mark(ax, x, y_, radius, kind, colour, zorder=5.0):
        face, edge, width = {
            "Goal": (colour, rb.INK, 2.6),
            "SavedShot": (_dim(colour), colour, 2.0),
            "MissedShots": (rb.PAGE, rb.OUTLINE, 1.8),
            "ShotOnPost": (rb.PAGE, rb.INK, 2.0),
        }[kind]
        rb.disc(ax, x, y_, radius, face, edge, width, cross=kind == "MissedShots", zorder=zorder)

    key = rb.inches(fig, [rb.LEFT, y - 0.194, 0.27, 0.184])
    tones = [_team_mark_color(shooting) for _, shooting, *_ in sides]
    for i, (kind, label) in enumerate(kinds):
        y_ = 0.2 + 0.4 * i
        for j, tone in enumerate(tones if i < 2 else tones[:1]):
            mark(key, 0.13 + 0.3 * j, y_, 0.105, kind, tone)
        key.text(0.68, y_, label, color=rb.SOFT, fontsize=12, va="center")

    for (keeper_team, shooting_team, keepers, faced, saves), top in zip(sides, (0.965, 0.480)):
        colour = _team_mark_color(shooting_team)
        shot_type = faced["shot_whoscored_type"].astype(str)
        crests.place_crest(
            fig,
            0.350,
            top - 0.030,
            keeper_team,
            monogram=TEAM_NAME[keeper_team][:3].upper(),
            colour=TEAM_COLOR.get(keeper_team, rb.OUTLINE),
            width=0.024,
            background=rb.PAGE,
        )
        keeper = "  ·  ".join(keepers)
        size = rb.fit(fig, keeper, 17, 0.40, fontweight="bold")
        fig.text(
            0.370, top - 0.030, keeper, color=rb.INK, fontsize=size, fontweight="bold", va="center"
        )

        # The frame in quarter metres, so the marks and the label spacing of the shot map hold.
        post, bar = 14.64, 9.76
        rect = [0.335, top - 0.375, 0.445, 0.310]
        ax = fig.add_axes(rect)
        ax.set_xlim(-26, 26)
        ax.set_ylim(-1.4, 14.4)
        ax.set_aspect("equal", anchor="C")
        ax.axis("off")
        inch = min(rect[2] * rb.SIZE[0] / 52, rect[3] * rb.SIZE[1] / 15.8)
        for gx in np.linspace(-post, post, 13)[1:-1]:
            ax.plot([gx, gx], [0, bar], color=rb.LINE, lw=0.6, alpha=0.45, zorder=1)
        for gy in np.linspace(0, bar, 5)[1:-1]:
            ax.plot([-post, post], [gy, gy], color=rb.LINE, lw=0.6, alpha=0.45, zorder=1)
        ax.plot([-24.5, 24.5], [0, 0], color=rb.LINE, lw=1.2, zorder=2)
        ax.plot(
            [-post, -post, post, post],
            [0, bar, bar, 0],
            color=rb.INK,
            lw=4,
            solid_joinstyle="round",
            zorder=3,
        )
        drawn = []
        for kind, _ in kinds:
            for row in faced[shot_type.eq(kind)].itertuples():
                point = _placement_xy(faced.loc[row.Index])
                if point is None:
                    continue
                # A wide or high miss is recorded well outside the frame; it is
                # kept at the edge of the drawing, since leaving the axes made
                # it vanish and the board then counted shots it did not show.
                x = float(np.clip(point[0], -1.6, 1.6)) * post
                y_ = float(np.clip(point[1], 0.0, 1.28)) * bar
                radius = 0.55 + 1.7 * np.sqrt(float(row.xG))
                drawn.append((x, max(y_, radius * 0.6), radius, kind, row))
        # Goals on top; under them the biggest first, so a small shot is never hidden.
        drawn.sort(key=lambda d: (d[3] == "Goal", -d[2]))
        for order, (x, y_, radius, kind, _) in enumerate(drawn):
            mark(ax, x, y_, radius, kind, colour, 5 + order * 0.05)
        discs = [d[:3] for d in drawn]
        named = []
        for x, y_, radius, kind, row in drawn:
            if kind == "Goal":
                own = str(getattr(row, "is_own_goal", "")).lower() in ("true", "1", "1.0")
                text = (
                    f"{_surname(str(row.player))} {int(row.minute)}′{' (own goal)' if own else ''}"
                )
                named.append(((x, y_, radius), text.strip()))
        if named:
            _name_marks(fig, ax, inch, named, discs, (-25, -0.6, 25, 13.4), size=12.5)
        unseen = int(shot_type.isin([kind for kind, _ in kinds]).sum()) - len(drawn)
        if not drawn:
            ax.text(
                0, bar / 2, "No shot to draw", color=rb.SOFT, fontsize=13, ha="center", va="center"
            )

        conceded = int(shot_type.eq("Goal").sum())
        # A team-mate's own goal was no shot he could be said to have faced.
        own_goal = as_bool(faced.get("is_own_goal", pd.Series(False, index=faced.index)))
        own_goals = (own_goal & shot_type.eq("Goal")).sum()
        on_target = saves + conceded - int(own_goals)
        each = [goalkeeper_shot_stopping(events, keeper_team, name) for name in keepers]
        stopping = {
            key: sum(record[key] for record in each)
            for key in ("caught", "parried_safe", "parried_danger", "errors_to_shot")
        }
        stopping["goals_prevented"] = goalkeeper_shot_stopping(events, keeper_team)[
            "goals_prevented"
        ]
        prevented = f"{stopping['goals_prevented']:+.2f}".replace("-", "\N{MINUS SIGN}")
        prevented = "0.00" if prevented[1:] == "0.00" else prevented
        # Goals prevented comes from the post-shot model over the shots he faced;
        # penalties and own goals are out, so it is not the goals row subtracted.
        rows = [
            (str(saves), f"of {on_target} on target saved"),
            (str(conceded), f"goal{'' if conceded == 1 else 's'} let in"),
            (prevented, "goals prevented"),
        ]
        wide = max(rb.text_width(fig, value, **display(34)) for value, _ in rows)
        for i, (value, label) in enumerate(rows):
            at = top - 0.120 - 0.078 * i
            fig.text(0.800, at, value, color=rb.INK, va="center", **display(34))
            fig.text(
                0.800 + wide + 0.012, at - 0.002, label, color=rb.SOFT, fontsize=12.5, va="center"
            )

        # Shot-stopping is half a keeper's match: the other half is his passing, and
        # whether a save was held, pushed safe or pushed back to an attacker.
        mine = events["team_id"].eq(keeper_team)
        each = [goalkeeper_distribution(events, keeper_team, name) for name in keepers]
        passes = sum(record["distributions"] for record in each)
        passing = {
            key: sum(record[key] * record["distributions"] for record in each) / max(passes, 1)
            for key in ("completion", "launch_share")
        }
        lines = []
        if stopping["caught"] + stopping["parried_safe"] + stopping["parried_danger"]:
            lines.append(
                f"After the save: {stopping['caught']} held, {stopping['parried_safe']} pushed to safety, "
                f"{stopping['parried_danger']} pushed into danger"
            )
        if passes:
            lines.append(
                f"Passing: {passes} passes, {passing['completion']:.0f}% completed, "
                f"{passing['launch_share']:.0f}% long"
            )
        claims = int((mine & events["type"].eq("Claim")).sum())
        sweeps = int((mine & events["type"].eq("KeeperSweeper")).sum())
        lines.append(
            f"Off the line: {claims} high ball{'' if claims == 1 else 's'} claimed, "
            f"{sweeps} sweep{'' if sweeps == 1 else 's'} behind the defence"
        )
        errors = stopping["errors_to_shot"]
        if errors:
            lines[-1] += f"   ·   {errors} error{'' if errors == 1 else 's'} led to a shot"
        if unseen:
            lines.append(
                f"Not drawn: {unseen} shot{'' if unseen == 1 else 's'} with no spot on record"
            )
        for i, text in enumerate(lines):
            fig.text(
                0.341, top - 0.392 - 0.026 * i, text, color=rb.SOFT, fontsize=11.5, va="center"
            )
    return save(fig, "11_goalkeeper_saves.png")


def zone14(events, team_id, number):
    team = events[events["team_id"].eq(team_id)].copy()
    successful = team["outcome"].astype(str).str.lower().eq("successful")
    zone = (
        successful
        & pd.to_numeric(team["end_x"], errors="coerce").between(
            FINAL_THIRD_X, BOX_X, inclusive="left"
        )
        & pd.to_numeric(team["end_y"], errors="coerce").between(36.8, 63.2)
    )
    actions = team[zone].dropna(subset=["x", "y", "end_x", "end_y"])
    final_third = team[successful & (pd.to_numeric(team["end_x"], errors="coerce") >= 66.7)].copy()
    final_third["end_y_num"] = pd.to_numeric(final_third["end_y"], errors="coerce")
    final_third = final_third.dropna(subset=["end_y_num"])
    # Left to right across the page, which is high to low in the feed's width.
    lane_defs = [
        ("Left wing", 80, 100.0001),
        ("Left half-space", 60, 80),
        ("Central lane", 40, 60),
        ("Right half-space", 20, 40),
        ("Right wing", 0, 20),
    ]
    team_mark = _team_mark_color(team_id)
    # One colour a lane, none of them the team's own: the board used to paint
    # all five in the kit colour, so nothing told a wing from the centre.
    lane_colors = list(ZONE_LANE_COLOURS)
    lane_counts = [
        int(final_third["end_y_num"].between(lo, hi, inclusive="left").sum())
        for _, lo, hi in lane_defs
    ]
    fig, pitch, side = pitch_axes(
        f"Zone 14 & Five Lanes · {TEAM_NAME[team_id]}",
        "Completed actions ending in the final third, per lane · arrows = Zone 14 access, by starting lane",
    )
    draw_long_pitch(pitch)
    crop_to_attack(pitch, side, 62.0)
    third_y = 66.7 * PITCH_LENGTH / 100
    for (label, lo, hi), color in zip(lane_defs, lane_colors):
        x1, _ = attack_xy([66.7], [lo])
        x2, _ = attack_xy([66.7], [min(hi, 100)])
        pitch.add_patch(
            Rectangle(
                (min(x1[0], x2[0]), third_y),
                abs(x2[0] - x1[0]),
                PITCH_LENGTH - third_y,
                facecolor=color,
                edgecolor=color,
                lw=0.9,
                alpha=0.30 if IS_LIGHT_THEME else 0.24,
                zorder=0,
            )
        )
    for idx, ((_, lo, hi), count, color) in enumerate(zip(lane_defs, lane_counts, lane_colors)):
        center_y = (lo + min(hi, 100)) / 2
        cx, cy = attack_xy([68.8], [center_y])
        pitch.text(
            cx[0],
            cy[0],
            str(count),
            ha="center",
            va="center",
            color=TEXT,
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc=PANEL, ec=color, lw=1.15, alpha=0.97),
            zorder=6,
        )
    zx1, zy1 = attack_xy([FINAL_THIRD_X], [36.8])
    zx2, zy2 = attack_xy([BOX_X], [63.2])
    pitch.add_patch(
        Rectangle(
            (min(zx1[0], zx2[0]), min(zy1[0], zy2[0])),
            abs(zx2[0] - zx1[0]),
            abs(zy2[0] - zy1[0]),
            facecolor=FOCUS,
            alpha=_HATCH_ALPHA,
            edgecolor=FOCUS,
            lw=1.8,
            hatch="//",
            zorder=1,
        )
    )
    # Above the arrows and on a plate: seventeen accesses into the box the label
    # names buried it under their lines.
    pitch.text(
        0,
        min(zy1[0], zy2[0]) + 0.9,
        "ZONE 14",
        color=FOCUS,
        fontsize=6.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc=PANEL, ec="none", alpha=0.85),
        zorder=7,
    )

    def lane_index(width_value):
        for index, (_, low, high) in enumerate(lane_defs):
            if low <= width_value < high:
                return index
        return len(lane_defs) // 2

    # Each arrow takes the colour of the lane it started in, so the board says
    # where the Zone 14 access came from as well as that it happened.
    for _, row in actions.iterrows():
        sx, sy = attack_xy([row["x"]], [row["y"]])
        ex, ey = attack_xy([row["end_x"]], [row["end_y"]])
        arrow = pitch.annotate(
            "",
            xy=(ex[0], ey[0]),
            xytext=(sx[0], sy[0]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=lane_colors[lane_index(float(row["y"]))],
                alpha=0.95,
                lw=1.9,
                mutation_scale=12,
            ),
            zorder=5,
        )
        if arrow.arrow_patch is not None:
            arrow.arrow_patch.set_path_effects(
                [path_effects.Stroke(linewidth=3.6, foreground=BG), path_effects.Normal()]
            )
            # The pitch is cropped to the attacking end and an annotation is not
            # clipped by default, so an access that began in the team's own half
            # ran off the crop and through the caption at the foot of the page
            # (PSG 4-2 Barcelona drew one to the bottom of the figure). Cut it at
            # the crop: the arrow then enters from the edge, which is what it did.
            arrow.arrow_patch.set_clip_box(pitch.bbox)
            arrow.arrow_patch.set_clip_on(True)
    top = actions.groupby("player").size().sort_values(ascending=False).head(3)
    side_title(side, "FIVE ATTACKING LANES")
    for idx, ((label, _, _), value, color) in enumerate(zip(lane_defs, lane_counts, lane_colors)):
        y = 0.81 - idx * 0.083
        side.add_patch(
            Rectangle(
                (0.08, y - 0.016), 0.035, 0.032, facecolor=color, edgecolor=TEXT, lw=0.4, alpha=0.9
            )
        )
        side.text(0.15, y, label, color=TEXT, fontsize=8.5, va="center")
        side.text(
            0.92,
            y,
            str(value),
            color=TEXT,
            fontsize=8.8,
            fontweight="bold",
            ha="right",
            va="center",
        )
        side.plot([0.08, 0.92], [y - 0.037, y - 0.037], color=GRID, lw=0.55, alpha=0.7)
    side.text(0.08, 0.34, "ZONE 14 CONTRIBUTORS", color=MUTED, fontsize=7.5, fontweight="bold")
    for idx, (name, value) in enumerate(top.items()):
        y = 0.285 - idx * 0.06
        side.text(0.08, y, _surname(name), color=TEXT, fontsize=8, va="center")
        side.text(
            0.92,
            y,
            str(int(value)),
            color=TEXT,
            fontsize=8,
            fontweight="bold",
            ha="right",
            va="center",
        )
    # The list stops at three names, so say who it leaves out: "9 entries" under
    # a list adding to four read as a count that did not reconcile.
    rest = len(actions) - int(top.sum())
    if rest > 0:
        y = 0.285 - len(top) * 0.06
        side.text(0.08, y, "Others", color=MUTED, fontsize=8, va="center")
        side.text(0.92, y, str(rest), color=MUTED, fontsize=8, ha="right", va="center")
    side.text(
        0.08, 0.04, f"Zone 14 entries: {len(actions)}", color=TEXT, fontsize=9.5, fontweight="bold"
    )
    return save(fig, f"{number:02d}_zone14_{_team_slug(team_id)}.png")


def _post_match_metric_panel(ax, title, rows):
    """Use the shared Opta-style comparison contract inside dashboard panels."""
    display_rows = [
        (f"{label} ↓" if lower_better else label, home_value, away_value, fmt)
        for label, home_value, away_value, fmt, lower_better in rows
    ]
    base.row_dot_plot(ax, display_rows, title.upper())


def _derived_expected_assists(events: pd.DataFrame, team_id: int) -> float:
    """Team xA proxy: xG of the shot following each provider-tagged key pass."""
    work = events.copy()
    work["minute_num"] = pd.to_numeric(work.get("minute"), errors="coerce").fillna(0)
    work["second_num"] = pd.to_numeric(work.get("second"), errors="coerce").fillna(0)
    work["period_num"] = pd.to_numeric(work.get("period"), errors="coerce").fillna(0)
    work = work.sort_values(["period_num", "minute_num", "second_num", "event_id"]).reset_index(
        drop=True
    )
    live = ~as_bool(work.get("is_penalty_shootout", pd.Series(False, index=work.index)))
    key_pass = as_bool(work.get("is_key_pass", pd.Series(False, index=work.index))) & live
    shot = as_bool(work.get("is_shot", pd.Series(False, index=work.index))) & live
    total = 0.0
    for idx in work.index[key_pass & work["team_id"].eq(team_id)]:
        source = work.loc[idx]
        source_time = float(source["minute_num"]) * 60 + float(source["second_num"])
        for next_idx in range(idx + 1, len(work)):
            candidate = work.loc[next_idx]
            if candidate["period_num"] != source["period_num"]:
                break
            elapsed = (
                float(candidate["minute_num"]) * 60 + float(candidate["second_num"]) - source_time
            )
            if elapsed > 20:
                break
            if candidate["team_id"] == team_id and bool(shot.loc[next_idx]):
                total += float(pd.to_numeric(candidate.get("xG"), errors="coerce") or 0.0)
                break
    return total


def post_match_advanced_dashboard(events, xg, team_metrics):
    """The report's single numeric reference: attack, creation, defence and process.

    This absorbed four pages that repeated its rows in a different arrangement —
    the shot profile, the xG summary, the match-statistics page and the separate
    advanced-metrics page — plus the unique rows of the defensive summary. Every
    exact match value now lives here once.
    """
    home_xg, away_xg = xg_row(xg, HOME_NAME), xg_row(xg, AWAY_NAME)
    info = {"home_id": HOME_ID, "away_id": AWAY_ID, "home_name": HOME_NAME, "away_name": AWAY_NAME}
    try:
        ppda = compute_ppda_both(info, events)
        home_ppda = float(ppda["home"]["ppda"] or 0)
        away_ppda = float(ppda["away"]["ppda"] or 0)
    except Exception:
        home_ppda = away_ppda = 0.0

    metric = lambda side, key: float(base.metric_lookup(team_metrics, side, key))
    home_counts, away_counts = (
        team_event_counts(events, HOME_ID),
        team_event_counts(events, AWAY_ID),
    )
    home_xa = _derived_expected_assists(events, HOME_ID)
    away_xa = _derived_expected_assists(events, AWAY_ID)
    attack_rows = [
        ("Shots", float(home_xg.get("shots", 0)), float(away_xg.get("shots", 0)), "{:.0f}", False),
        (
            "Shots on target",
            float(home_xg.get("on_target", 0)),
            float(away_xg.get("on_target", 0)),
            "{:.0f}",
            False,
        ),
        (
            "Big chances",
            float(home_xg.get("big_chances", 0)),
            float(away_xg.get("big_chances", 0)),
            "{:.0f}",
            False,
        ),
        (
            "Expected goals (xG)",
            float(home_xg.get("xG", 0)),
            float(away_xg.get("xG", 0)),
            "{:.2f}",
            False,
        ),
        (
            "Post-shot xG",
            float(home_xg.get("xGoT", 0)),
            float(away_xg.get("xGoT", 0)),
            "{:.2f}",
            False,
        ),
        (
            "xG per shot",
            float(home_xg.get("xG_per_shot", 0)),
            float(away_xg.get("xG_per_shot", 0)),
            "{:.3f}",
            False,
        ),
        (
            "Transition xG",
            metric("home", "transition_xG"),
            metric("away", "transition_xG"),
            "{:.2f}",
            False,
        ),
        (
            "Transition shot rate",
            metric("home", "transition_shot_rate"),
            metric("away", "transition_shot_rate"),
            "{:.1f}%",
            False,
        ),
    ]
    creation_rows = [
        (
            "Possession share",
            metric("home", "possession_share"),
            metric("away", "possession_share"),
            "{:.1f}%",
            False,
        ),
        ("Expected assists (xA)", home_xa, away_xa, "{:.2f}", False),
        ("Open-play xT", float(home_xg.get("xT", 0)), float(away_xg.get("xT", 0)), "{:.2f}", False),
        (
            "Field tilt",
            metric("home", "field_tilt"),
            metric("away", "field_tilt"),
            "{:.1f}%",
            False,
        ),
        (
            "Progressive passes",
            metric("home", "progressive_passes"),
            metric("away", "progressive_passes"),
            "{:.0f}",
            False,
        ),
        (
            "Final-third entries",
            metric("home", "final_third_entries"),
            metric("away", "final_third_entries"),
            "{:.0f}",
            False,
        ),
        (
            "Deep completions",
            metric("home", "deep_completions"),
            metric("away", "deep_completions"),
            "{:.0f}",
            False,
        ),
        (
            "Box entries",
            metric("home", "box_entries"),
            metric("away", "box_entries"),
            "{:.0f}",
            False,
        ),
    ]
    defence_rows = [
        ("PPDA", home_ppda, away_ppda, "{:.2f}", True),
        ("Tackles", float(home_counts["Tackles"]), float(away_counts["Tackles"]), "{:.0f}", False),
        (
            "Interceptions",
            float(home_counts["Interceptions"]),
            float(away_counts["Interceptions"]),
            "{:.0f}",
            False,
        ),
        (
            "Possession regains",
            metric("home", "possession_regains"),
            metric("away", "possession_regains"),
            "{:.0f}",
            False,
        ),
        (
            "High regains",
            metric("home", "high_regains"),
            metric("away", "high_regains"),
            "{:.0f}",
            False,
        ),
        (
            "Counterpress success",
            metric("home", "counterpress_success_rate"),
            metric("away", "counterpress_success_rate"),
            "{:.1f}%",
            False,
        ),
        # Absorbed from the former standalone defensive-summary page: these are
        # the rows it carried that were not already here.
        (
            "Recoveries",
            float(home_counts["Recoveries"]),
            float(away_counts["Recoveries"]),
            "{:.0f}",
            False,
        ),
        (
            "Clearances",
            float(home_counts["Clearances"]),
            float(away_counts["Clearances"]),
            "{:.0f}",
            False,
        ),
        ("Blocks", float(home_counts["Blocks"]), float(away_counts["Blocks"]), "{:.0f}", False),
        ("Fouls", float(home_counts["Fouls"]), float(away_counts["Fouls"]), "{:.0f}", True),
    ]
    # Absorbed from the former standalone advanced-metrics page: process,
    # sequence value and the risk carried behind the ball.
    process_rows = [
        (
            "Transitions",
            metric("home", "transitions"),
            metric("away", "transitions"),
            "{:.0f}",
            False,
        ),
        (
            "Build-up success",
            metric("home", "build_up_success_rate"),
            metric("away", "build_up_success_rate"),
            "{:.1f}%",
            False,
        ),
        (
            "Final-third entry efficiency",
            metric("home", "final_third_entry_efficiency"),
            metric("away", "final_third_entry_efficiency"),
            "{:.1f}%",
            False,
        ),
        (
            "Box entry → shot",
            metric("home", "box_entry_to_shot_rate"),
            metric("away", "box_entry_to_shot_rate"),
            "{:.1f}%",
            False,
        ),
        (
            "Sequence xT",
            metric("home", "sequence_xT"),
            metric("away", "sequence_xT"),
            "{:.2f}",
            False,
        ),
        (
            "Transition xT",
            metric("home", "transition_xT"),
            metric("away", "transition_xT"),
            "{:.2f}",
            False,
        ),
        (
            "Directness",
            metric("home", "directness"),
            metric("away", "directness"),
            "{:.1f}%",
            False,
        ),
        (
            "Transition exposure",
            metric("home", "rest_defence_exposures"),
            metric("away", "rest_defence_exposures"),
            "{:.0f}",
            True,
        ),
    ]

    fig = plt.figure(figsize=(19, 9), facecolor=BG)
    base.amoled_header(
        fig,
        "Post-Match Advanced Dashboard",
        "32 indicators · attack, creation, defence and process · shootout excluded",
        active_team=None,
    )

    panels = [
        ("Attacking output", attack_rows),
        ("Creation & control", creation_rows),
        ("Defensive control", defence_rows),
        ("Process & risk", process_rows),
    ]
    for left, (title, rows) in zip([0.035, 0.275, 0.515, 0.755], panels):
        ax = fig.add_axes([left, 0.18, 0.22, 0.61])
        _post_match_metric_panel(ax, title, rows)

    territory_team = (
        HOME_NAME if metric("home", "field_tilt") > metric("away", "field_tilt") else AWAY_NAME
    )
    quality_team = (
        HOME_NAME
        if float(home_xg.get("xG_per_shot", 0)) > float(away_xg.get("xG_per_shot", 0))
        else AWAY_NAME
    )
    secure_team = (
        HOME_NAME
        if metric("home", "rest_defence_vulnerability")
        < metric("away", "rest_defence_vulnerability")
        else AWAY_NAME
    )
    fig.text(0.035, 0.112, "MATCH READ", color=FOCUS, fontsize=7.5, fontweight="bold")
    fig.text(
        0.093,
        0.112,
        f"{territory_team} controlled more territory; {quality_team} created the cleaner average shot and {secure_team} protected attacking possessions more securely.",
        color=TEXT,
        fontsize=8.5,
    )
    fig.text(
        0.035,
        0.066,
        "xA = xG of the shot following each provider-tagged key pass (within 20 seconds).",
        color=MUTED,
        fontsize=7,
    )
    fig.text(
        0.965,
        0.066,
        "↓ LOWER IS BETTER   ·   REAL MATCH EVENTS",
        color=NEUTRAL,
        fontsize=7,
        ha="right",
    )
    return save(fig, "14_post_match_advanced_dashboard.png")


def progressive(events, team_id, number):
    prog = (
        events[progressive_pass_mask(events) & events["team_id"].eq(team_id)]
        .copy()
        .dropna(subset=["x", "y", "end_x", "end_y"])
    )
    prog["xT"] = pd.to_numeric(prog["xT"], errors="coerce").fillna(0)
    fig, pitch, side = pitch_axes(
        f"Progressive Passes · {TEAM_NAME[team_id]}",
        "Average progressive pass from each zone · the five strongest by xT added are drawn on top",
    )
    draw_long_pitch(pitch)
    # The volume is a flow map, one arrow per zone, so sixty-odd progressive
    # passes read as the routes the side used rather than as a tangle. The five
    # strongest by xT stand out on top, each with its xT figure.
    draw_zone_flow(
        pitch,
        prog,
        np.ones(len(prog), dtype=bool),
        _team_mark_color(team_id),
        min_count=3,
        labels=False,
    )
    # Labelled at the start of each pass, where the five rarely meet. At the end
    # they converge on the box and the figures printed over one another
    # ("0:38", a "0.58" twice).
    placed_labels = []
    for _, row in prog.nlargest(5, "xT").iterrows():
        sx, sy = attack_xy([row["x"]], [row["y"]])
        ex, ey = attack_xy([row["end_x"]], [row["end_y"]])
        arrow = pitch.annotate(
            "",
            xy=(ex[0], ey[0]),
            xytext=(sx[0], sy[0]),
            arrowprops=dict(
                arrowstyle="-|>", color=EVENT_HIGHLIGHT, alpha=0.97, lw=2.2, mutation_scale=13
            ),
            zorder=6,
        )
        if arrow.arrow_patch is not None:
            arrow.arrow_patch.set_path_effects(
                [path_effects.Stroke(linewidth=4.2, foreground=BG), path_effects.Normal()]
            )
        lx, ly = sx[0], sy[0] - 2.4
        while any(abs(lx - qx) < 9 and abs(ly - qy) < 3 for qx, qy in placed_labels):
            ly -= 3.2
        placed_labels.append((lx, ly))
        pitch.text(
            lx,
            ly,
            f"{_surname(row.get('player'))} {row['xT']:.2f}",
            color=TEXT,
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="top",
            zorder=8,
            path_effects=[path_effects.withStroke(linewidth=2.6, foreground=BG)],
        )
    top = prog.groupby("player").size().sort_values(ascending=False).head(7)
    side_title(side, "TOP PROGRESSORS")
    side_rows(side, [(_surname(name), str(int(value))) for name, value in top.items()])
    side.text(
        0.08,
        0.14,
        f"Team-colour arrows = average of all {len(prog)} progressive passes",
        color=_team_mark_color(team_id),
        fontsize=8.2,
    )
    side.text(
        0.08, 0.09, f"{HIGHLIGHT_LABEL} = top 5 by xT added", color=EVENT_HIGHLIGHT, fontsize=8.4
    )
    return save(fig, f"{number:02d}_progressive_{_team_slug(team_id)}.png")


def crosses(events, team_id, number):
    mask = cross_mask(events)
    frame = (
        events[mask & events["team_id"].eq(team_id)]
        .copy()
        .dropna(subset=["x", "y", "end_x", "end_y"])
    )
    success = frame["outcome"].astype(str).str.lower().eq("successful")
    fig, pitch, side = pitch_axes(
        f"Crosses · {TEAM_NAME[team_id]}",
        "Cross origins and targets · completed deliveries use filled arrowheads",
    )
    draw_long_pitch(pitch)
    if not frame.empty:
        pitch.set_ylim(
            max(-3, min(48, float(frame[["x", "end_x"]].min().min()) * 1.05 - 5)), PITCH_LENGTH + 3
        )
    team_mark = _team_mark_color(team_id)
    for idx, row in frame.iterrows():
        sx, sy = attack_xy([row["x"]], [row["y"]])
        ex, ey = attack_xy([row["end_x"]], [row["end_y"]])
        good = bool(success.loc[idx])
        pitch.annotate(
            "",
            xy=(ex[0], ey[0]),
            xytext=(sx[0], sy[0]),
            arrowprops=dict(
                arrowstyle="-|>" if good else "->",
                color=team_mark,
                alpha=0.82 if good else 0.38,
                lw=1.15 if good else 0.68,
                linestyle="-" if good else FAILURE_DASH,
                mutation_scale=9,
            ),
        )
    completed = int(success.sum())
    rate = 100 * completed / max(len(frame), 1)
    side_title(side, "CROSSING OUTPUT")
    side_kpis(
        side,
        [
            ("Crosses", len(frame)),
            ("Completed", completed),
            ("Completion", f"{rate:.1f}%"),
            (
                "Open-play",
                int(
                    (~frame["qualifier_names"].astype(str).str.lower().str.contains("corner")).sum()
                ),
            ),
        ],
    )
    side.plot([0.09, 0.24], [0.12, 0.12], color=team_mark, lw=1.35)
    side.text(0.28, 0.12, "Completed", color=TEXT, fontsize=7.5, va="center")
    side.plot([0.55, 0.70], [0.12, 0.12], color=team_mark, lw=1.0, linestyle=FAILURE_DASH)
    side.text(0.74, 0.12, "Incomplete", color=TEXT, fontsize=7.5, va="center")
    return save(fig, f"{number:02d}_crosses_{_team_slug(team_id)}.png")


def defensive_activity(events, team_id, number):
    """Where the side won the ball, and where it only stopped the attack.

    The tactical question is two questions: where does this side take the ball
    back, and where is it forced to clear, foul or block instead. Each gets its
    own pitch, its own shading, and the average height of the actions on it.
    """
    rb = report_board
    own = events[events["team_id"].eq(team_id)].dropna(subset=["x", "y"])
    won = ball_won_events(events, team_id).dropna(subset=["x", "y"])
    opponent_id = AWAY_ID if team_id == HOME_ID else HOME_ID
    stopped = pd.concat(
        [
            own[own["type"].astype(str).eq("Clearance")],
            events[fouls_committed_mask(events) & events["team_id"].eq(team_id)].dropna(
                subset=["x", "y"]
            ),
            defensive_block_events(events, team_id, opponent_id).dropna(subset=["x", "y"]),
        ],
        sort=False,
    )
    team_name, colour = TEAM_NAME[team_id], _team_mark_color(team_id)
    won_height = float(_fact(team_id, "ball_winning_height_m", defensive_height_m(events, team_id)))
    n_won = int(_fact(team_id, "ball_winning_actions", len(won)))
    thirds = np.histogram(won["x"], bins=[0, 100 / 3, 200 / 3, 100.01])[0]
    where = ("in their own third", "in midfield", "high up the pitch")[int(np.argmax(thirds))]
    if not len(won):
        title = "No ball won back"
    elif thirds.max() * 2 > len(won):
        title = f"Most balls were won {where}"
    elif np.sort(thirds)[-1] > np.sort(thirds)[-2]:
        title = f"They won the ball most often {where}"
    else:
        title = f"They won the ball {n_won} times"
    fig, y = rb.open_page(
        f"Defending  ·  {team_name}",
        title,
        "Left: where they took the ball back. Right: where they only stopped the attack. Stronger colour = more often.",
        "The shading compares areas inside each pitch, not the two pitches with each other.",
        rule=colour,
    )
    rb.figures(
        fig,
        y,
        [
            (str(n_won), LABEL_BALL_WINNING),
            (f"{won_height:.0f} m" if n_won else "–", "from their goal, on average"),
            (str(len(stopped)), "clearances, fouls and blocks"),
        ],
    )
    looks = {
        "BallRecovery": ("recoveries", "o", rb.INK, rb.PAGE),
        "Interception": ("interceptions", "D", rb.ACCENT, rb.PAGE),
        "Tackle": ("tackles won", "^", rb.PAGE, rb.INK),
        "Clearance": ("clearances", "o", rb.INK, rb.PAGE),
        "Foul": ("fouls", "s", rb.ACCENT, rb.PAGE),
        "BlockedShot": ("blocked shots", "^", rb.PAGE, rb.INK),
        "BlockedPass": ("blocked passes", "D", rb.PAGE, rb.INK),
    }
    shade = np.asarray(mcolors.to_rgb(colour))
    for name, frame, left in (("Won the ball", won, 0.335), ("Stopped, not won", stopped, 0.668)):
        rb.heading(fig, left, 0.942, f"{name}  ·  {len(frame)}")
        kinds = frame["type"].astype(str).replace({"Save": "BlockedShot"})
        key = rb.inches(fig, [left, 0.855, 0.30, 0.066])
        for i, (kind, n) in enumerate(kinds.value_counts().items()):
            label, marker, face, edge = looks.get(kind, (kind.lower(), "o", rb.SOFT, rb.PAGE))
            x, y_ = 0.09 + 2.3 * (i % 2), 0.15 + 0.29 * (i // 2)
            key.scatter([x], [y_], s=60, marker=marker, color=face, edgecolor=edge, linewidth=1.3)
            key.text(x + 0.2, y_, f"{int(n)} {label}", color=rb.SOFT, fontsize=12, va="center")
        ax, _ = _report_pitch(fig, [left, 0.03, 0.30, 0.812], -1.0, PITCH_LENGTH + 1)
        px, py = (np.asarray(v, dtype=float) for v in attack_xy(frame["x"], frame["y"]))
        if len(px) >= 3:
            grid = gaussian_filter(cell_counts(px, py, columns=15, rows=23), 1.4)
            rgba = np.zeros(grid.shape + (4,))
            rgba[..., :3] = shade
            rgba[..., 3] = 0.85 * grid / (grid.max() or 1)
            ax.imshow(
                rgba,
                extent=[-PITCH_WIDTH / 2, PITCH_WIDTH / 2, 0, PITCH_LENGTH],
                origin="lower",
                aspect="equal",
                interpolation="bilinear",
                zorder=0,
            )
            ax.set_xlim(-PITCH_WIDTH / 2 - 1, PITCH_WIDTH / 2 + 1)
            ax.set_ylim(-1.0, PITCH_LENGTH + 1)
        for kind in kinds.unique():
            _, marker, face, edge = looks.get(kind, (kind, "o", rb.SOFT, rb.PAGE))
            here = kinds.eq(kind).to_numpy()
            ax.scatter(
                px[here],
                py[here],
                s=62,
                marker=marker,
                color=face,
                edgecolor=edge,
                linewidth=1.3,
                zorder=4,
            )
        if len(py):
            # The pitch of balls won draws the recorded height, the same as the panel prints.
            height = won_height if frame is won else float(np.mean(py))
            ax.plot(
                [-PITCH_WIDTH / 2, PITCH_WIDTH / 2],
                [height, height],
                color=rb.INK,
                lw=1.6,
                ls=(0, (4, 3)),
                zorder=5,
            )
            ax.text(
                PITCH_WIDTH / 2 - 0.8,
                height + 0.8,
                f"average {height:.0f} m",
                color=rb.INK,
                fontsize=11.5,
                fontweight="bold",
                ha="right",
                va="bottom",
                zorder=9,
                path_effects=rb.halo(3.5),
            )
    return save(fig, f"{number:02d}_defensive_activity_{_team_slug(team_id)}.png")


def average_positions(events, players, team_id, number, half):
    positions, _edges, sub_on, sub_off, substitutions, _completed_links = _half_network_data(
        events, players, team_id, half
    )
    half_label = "First Half" if half == 1 else "Second Half"
    fig, pitch, side = pitch_axes(
        f"Average Positions · {TEAM_NAME[team_id]} · {half_label}",
        f"All {len(positions)} participants shown · corrected left/right orientation · square = came on · {_FOCUS_WORD} outline = went off",
    )
    draw_long_pitch(pitch)
    display = {}
    for name, row in positions.iterrows():
        px, py = player_position_xy([row["x"]], [row["y"]])
        display[str(name)] = (float(px[0]), float(py[0]), float(row["touches"]))
    display = _separate_network_positions(display, min_gap=6.3)
    _link_low, outline_color, _link_strong = network_link_palette(TEAM_COLOR[team_id])
    max_touch = max([value[2] for value in display.values()] or [1])
    shirts = shirt_number_map(players)
    radii = {
        name: _network_node_radius(touches, max_touch)
        for name, (_x, _y, touches) in display.items()
    }
    for name, (px, py, touches) in display.items():
        entered = name in sub_on
        left = name in sub_off
        pitch.scatter(
            px,
            py,
            s=260 + 640 * touches / max_touch,
            marker="s" if entered else "o",
            color=_team_mark_color(team_id),
            edgecolor=FOCUS if left else outline_color,
            linewidth=2.3 if left else 1.15,
            zorder=4,
        )
        draw_node_label(
            pitch,
            px,
            py,
            name,
            touches,
            max_touch,
            node_color=_team_mark_color(team_id),
            shirt=shirts.get(str(name)),
            node_radius=radii[name],
            neighbours=_node_neighbours(display, radii, name),
        )

    side_title(side, "HALF PARTICIPATION")
    side.text(
        0.92,
        0.94,
        f"{len(positions)} players",
        color=TEXT,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="top",
    )
    active = positions.sort_values("touches", ascending=False).head(5)
    side_rows(
        side,
        [
            (compact_player_label(name, 16), str(int(row["touches"])))
            for name, row in active.iterrows()
        ],
        start=0.81,
        gap=0.075,
    )
    side.text(0.08, 0.40, "SUBSTITUTIONS", color=MUTED, fontsize=7.5, fontweight="bold")
    if substitutions:
        for idx, (minute, on_name, off_name) in enumerate(substitutions[:5]):
            y = 0.35 - idx * 0.052
            side.text(
                0.08, y, f"{minute}′", color=TEXT, fontsize=7.5, fontweight="bold", va="center"
            )
            change = (
                f"{off_name} OFF AT INTERVAL"
                if on_name == "—"
                else f"{on_name} IN  ·  {off_name} OFF"
            )
            side.text(0.19, y, change, color=TEXT, fontsize=7.2, va="center")
    else:
        side.text(0.08, 0.34, "No in-half changes", color=MUTED, fontsize=8)
    side.scatter(
        [0.06, 0.34],
        [0.075, 0.075],
        s=[65, 65],
        marker="o",
        color=_team_mark_color(team_id),
        edgecolor=[TEXT, FOCUS],
        linewidth=[1.0, 2.1],
    )
    side.scatter(
        [0.60],
        [0.075],
        s=65,
        marker="s",
        color=_team_mark_color(team_id),
        edgecolor=TEXT,
        linewidth=1.0,
    )
    side.text(0.10, 0.075, "Began half", color=TEXT, fontsize=6.8, va="center")
    side.text(0.38, 0.075, "Went off", color=TEXT, fontsize=6.8, va="center")
    side.text(0.64, 0.075, "Came on", color=TEXT, fontsize=6.8, va="center")
    suffix = "1h" if half == 1 else "2h"
    return save(
        fig,
        f"{number:02d}{'a' if half == 1 else 'b'}_average_positions_{_team_slug(team_id)}_{suffix}.png",
    )


def dominating_zones(events):
    """Who touched the ball more in each part of the pitch, the home side attacking up.

    The feed gives both teams their own attacking direction, so the away side's touches
    are turned round before they are counted: a square is one place on the grass.
    """
    rb = report_board
    touches = events[touch_mask(events)].dropna(subset=["x", "y"]).copy()
    touches[["x", "y"]] = touches[["x", "y"]].clip(0, 100)
    # Six rows, so each third on the right is exactly two of them.
    columns, rows = 5, 6
    home, away = (touches[touches["team_id"].eq(team)] for team in (HOME_ID, AWAY_ID))
    hh = cell_counts(*attack_xy(home["x"], home["y"]), columns=columns, rows=rows)
    ah = cell_counts(*attack_xy(100 - away["x"], 100 - away["y"]), columns=columns, rows=rows)
    ahead = hh - ah
    led = {HOME_NAME: int((ahead > 0).sum()), AWAY_NAME: int((ahead < 0).sum())}
    leader = max(led, key=led.get)
    if led[HOME_NAME] == led[AWAY_NAME]:
        title = f"Each side led in {led[HOME_NAME]} zones"
    else:
        title = f"{leader} led in {led[leader]} of {columns * rows} zones"
    fig, y = rb.open_page(
        "Zones of control",
        title,
        "Who touched the ball more in each part of the pitch. The number is how many touches more.",
        "Stronger colour = a bigger share of the touches in that zone. Touches do not show who created chances.",
    )
    total = len(home) + len(away)
    tones = {HOME_NAME: _team_mark_color(HOME_ID), AWAY_NAME: _team_mark_color(AWAY_ID)}
    counts = {HOME_NAME: len(home), AWAY_NAME: len(away)}
    y = rb.figures(
        fig,
        y,
        [
            (str(n), f"{name} touches ({100 * n / max(total, 1):.0f}%)")
            for name, n in counts.items()
        ],
    )
    key = rb.inches(fig, [rb.LEFT, y - 0.150, 0.27, 0.140])
    if (ahead == 0).any():
        key.text(0.12, 1.01, "=", color=rb.INK, ha="center", va="center", **display(22))
        key.text(0.42, 1.01, "Level", color=rb.SOFT, fontsize=12, va="center")
    for i, (name, tone) in enumerate(tones.items()):
        key.add_patch(Rectangle((0, 0.09 + 0.4 * i), 0.24, 0.24, color=tone, lw=0))
        label = f"{name} had more touches"
        size = rb.fit(fig, label, 12, 0.245)
        key.text(0.42, 0.21 + 0.4 * i, label, color=rb.SOFT, fontsize=size, va="center")

    ax, _ = _report_pitch(fig, [0.335, 0.03, 0.375, 0.895], -1.0, PITCH_LENGTH + 1)
    ax.apply_aspect()
    box = ax.get_position()
    inset = box.width / (PITCH_WIDTH + 2)
    ways = {name: f"{arrow}  {name} attack" for name, arrow in zip(tones, "▲▼")}
    size = min(rb.fit(fig, text, 12, box.width * 0.45, fontweight="bold") for text in ways.values())
    for (name, text), align in zip(ways.items(), ("left", "right")):
        fig.text(
            box.x0 + inset if align == "left" else box.x1 - inset,
            0.944,
            text,
            color=tones[name],
            fontsize=size,
            fontweight="bold",
            ha=align,
            va="center",
        )
    wide, tall = PITCH_WIDTH / columns, PITCH_LENGTH / rows
    share = np.divide(ahead, hh + ah, out=np.zeros_like(ahead), where=(hh + ah) > 0)
    for row in range(rows):
        for column in range(columns):
            gap = int(ahead[row, column])
            x, y_ = -PITCH_WIDTH / 2 + column * wide, row * tall
            fill = rb.PAGE
            if gap:
                strength = 0.16 + 0.84 * min(abs(float(share[row, column])) / 0.6, 1.0)
                fill = _dim(tones[HOME_NAME if gap > 0 else AWAY_NAME], strength)
            ax.add_patch(
                Rectangle(
                    (x, y_), wide, tall, facecolor=fill, edgecolor=rb.PAGE, lw=1.5, zorder=0.5
                )
            )
            ax.text(
                x + wide / 2,
                y_ + tall / 2,
                f"+{abs(gap)}" if gap else "=",
                color=text_on_fill(fill),
                ha="center",
                va="center",
                zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc=fill, ec="none"),
                **display(22),
            )

    blocks = []
    for k, area in (
        (2, f"In {AWAY_NAME}'s third"),
        (1, "In midfield"),
        (0, f"In {HOME_NAME}'s third"),
    ):
        found = [
            (name, int(grid[2 * k : 2 * k + 2].sum()))
            for name, grid in ((HOME_NAME, hh), (AWAY_NAME, ah))
        ]
        found.sort(key=lambda item: -item[1])
        blocks.append((area, found, [tones[name] for name, _ in found], "{:.0f}", " touches"))
    rb.lists(fig, blocks)
    return save(fig, "24_dominating_zones.png")


# The lateral thirds, in the provider's width units. This feed numbers the
# width from the RIGHT touchline: a right back's touches average y≈19 and a
# left back's y≈81, which is the opposite of the reading the axis name
# suggests. Every corridor decision below goes through these two bounds rather
# than restating the convention, so there is one place to be wrong.
_RIGHT_CORRIDOR_MAX = 100.0 / 3.0
_LEFT_CORRIDOR_MIN = 200.0 / 3.0


def _attacking_corridors(events, team_id):
    """How one side's final-third entries split across the three corridors.

    An entry is the unit rather than a touch. Touches count the same posession
    many times over and reward a side that circulates in front of the block;
    an entry is one arrival in the final third, which is the thing a corridor
    share is meant to describe.

    The corridor is read off where the entry LANDED (``end_y``), not where it
    started. A switch that begins on the right and arrives on the left is an
    attack down the left, and the receiving end is the side the opponent had
    to defend.
    """
    frame = events[final_third_entry_mask(events) & events["team_id"].eq(team_id)]
    frame = frame.dropna(subset=["end_y"])
    landing = pd.to_numeric(frame["end_y"], errors="coerce").dropna()
    counts = (
        int((landing >= _LEFT_CORRIDOR_MIN).sum()),
        int(((landing > _RIGHT_CORRIDOR_MAX) & (landing < _LEFT_CORRIDOR_MIN)).sum()),
        int((landing <= _RIGHT_CORRIDOR_MAX).sum()),
    )
    total = sum(counts)
    shares = tuple(100.0 * c / total for c in counts) if total else (0.0, 0.0, 0.0)
    return counts, shares, total


def _corridor_arrow(ax, x_tail, x_head, y, half_height, colour):
    """One chevron, filled with a gradient that brightens towards the goal.

    A flat fill would say the same thing at both ends. The ramp runs dim at the
    halfway line to full colour at the head, so the direction of play is in the
    shape itself and the arrow does not need a second mark to carry it.

    Matplotlib fills a polygon with one colour, so the gradient is an image
    clipped to the chevron rather than a property of the patch.
    """
    pointing_left = x_head < x_tail
    depth = abs(x_tail - x_head) * 0.16
    direction = -1.0 if pointing_left else 1.0
    # Head tip, its two shoulders, the two tail corners, and the notch pulled
    # in from the tail edge towards the head -- the same chevron either way up.
    outline = [
        (x_head, y),
        (x_head - direction * depth, y + half_height),
        (x_tail, y + half_height),
        (x_tail + direction * depth, y),
        (x_tail, y - half_height),
        (x_head - direction * depth, y - half_height),
    ]
    # A hairline in the team colour around the whole shape. The fill fades
    # towards the page at the tail, and on the light page that end reached the
    # background before the chevron ended: the arrow lost its own outline.
    chevron = Polygon(
        outline, closed=True, facecolor="none", edgecolor=colour, linewidth=0.9, zorder=4
    )
    ax.add_patch(chevron)
    dim = mcolors.to_hex(_mix(colour, BG, 0.55 if IS_LIGHT_THEME else 0.72))
    ramp = LinearSegmentedColormap.from_list("corridor", [dim, colour])
    gradient = np.linspace(0.0, 1.0, 256).reshape(1, -1)
    if pointing_left:
        gradient = gradient[:, ::-1]
    left, right = min(x_head, x_tail), max(x_head, x_tail)
    image = ax.imshow(
        gradient,
        extent=[left, right, y - half_height, y + half_height],
        cmap=ramp,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        zorder=3,
        interpolation="bilinear",
    )
    image.set_clip_path(chevron)
    return chevron


def _mix(colour, other, weight):
    """``weight`` of ``other`` mixed into ``colour``."""
    a = np.array(mcolors.to_rgb(colour))
    b = np.array(mcolors.to_rgb(other))
    return tuple(a * (1.0 - weight) + b * weight)


# (heading, [(label, facts.json metric, format)]); PPDA is the one where lower is better.
MATCH_STATISTICS = (
    (
        "Chances",
        (
            ("Goals", "goals", "{:.0f}"),
            ("Expected goals", "xg", "{:.2f}"),
            ("xG on target", "xgot", "{:.2f}"),
            ("Shots", "shots", "{:.0f}"),
            ("Shots on target", "on_target", "{:.0f}"),
            ("Big chances", "big_chances", "{:.0f}"),
        ),
    ),
    (
        "With the ball",
        (
            ("Possession", "possession_share", "{:.0f}%"),
            ("Field tilt", "field_tilt", "{:.0f}%"),
            ("Progressive passes", "progressive_passes", "{:.0f}"),
            ("Line-breaking passes", "line_breaking_completed", "{:.0f}"),
            ("Final-third entries", "final_third_entries", "{:.0f}"),
            ("Box entries", "box_entries", "{:.0f}"),
        ),
    ),
    (
        "Without the ball",
        (
            ("PPDA", "ppda", "{:.1f}"),
            ("High regains", "high_regains", "{:.0f}"),
            ("Ball-winning actions", "ball_winning_actions", "{:.0f}"),
        ),
    ),
)


def _statistics_title(home, away) -> str:
    """The result against the chances: who won, and whose xG was the higher."""
    goals = [int(float(n)) for n in re.findall(r"\d+", str(MATCH_SCORE))[:2]]
    if len(goals) < 2 or home is None or away is None:
        return "The match in numbers"
    close = abs(home - away) < 0.15
    leader = HOME_NAME if home > away else AWAY_NAME
    if goals[0] == goals[1]:
        return "Level on goals, close on xG" if close else f"Level score, {leader} led on xG"
    winner = HOME_NAME if goals[0] > goals[1] else AWAY_NAME
    if close:
        return f"{winner} won, xG was close"
    return f"{winner} won and led on xG" if leader == winner else f"{winner} won with the lower xG"


def match_statistics(frames):
    """The whole match as rows of two bars from one middle line, a scale to each row."""
    from football_analysis.metrics.facts import build_facts

    rb = report_board
    record = (FACTS or build_facts(frames))["sides"]

    def value(metric):
        pair = [
            _fact(team, metric, record[side].get(metric))
            for team, side in ((HOME_ID, "home"), (AWAY_ID, "away"))
        ]
        return None if None in pair else tuple(float(v) for v in pair)

    groups = []
    for heading, rows in MATCH_STATISTICS:
        found = [(label, value(metric), fmt) for label, metric, fmt in rows]
        groups.append((heading, [row for row in found if row[1] is not None]))
    groups = [group for group in groups if group[1]]

    fig, y = rb.open_page(
        "Match statistics",
        _statistics_title(record["home"].get("xg"), record["away"].get("xg")),
        "The match in numbers, side by side. Each row has one scale for both teams.",
        "PPDA: opponent passes allowed per defensive action. A lower figure is a harder press.",
    )
    sides = ((HOME_NAME, _team_mark_color(HOME_ID)), (AWAY_NAME, _team_mark_color(AWAY_ID)))
    for i, (name, color) in enumerate(sides):
        y_ = y - 0.028 - i * 0.048
        fig.text(rb.LEFT, y_, "◀▶"[i], color=color, fontsize=14, va="center")
        size = rb.fit(fig, name, 13, rb.PANEL_RIGHT - rb.LEFT - 0.029, fontweight="bold")
        fig.text(
            rb.LEFT + 0.029, y_, name, color=rb.INK, fontsize=size, fontweight="bold", va="center"
        )

    ax = fig.add_axes([0.36, 0.045, 0.61, 0.91])
    ax.axis("off")
    ax.set_xlim(-1.98, 1.2)
    ax.set_ylim(sum(len(rows) for _, rows in groups) + 0.95 * len(groups), 0)
    y_ = 0.0
    for heading, rows in groups:
        y_ += 0.62
        ax.text(
            -1.97, y_, heading.upper(), color=rb.ACCENT, fontsize=11, fontweight="bold", va="center"
        )
        y_ += 0.33
        top = y_
        for label, pair, fmt in rows:
            most, middle = max(*pair, 1e-9), y_ + 0.5
            best = min(pair) if label == "PPDA" else max(pair)
            ax.text(-1.97, middle, label, color=rb.SOFT, fontsize=13.5, va="center")
            for number_, (_, color), way in zip(pair, sides, (-1, 1)):
                length = number_ / most
                ax.add_patch(
                    Rectangle(
                        (min(0, way * length), middle - 0.34), length, 0.68, color=color, lw=0
                    )
                )
                ax.text(
                    way * (length + 0.03),
                    middle,
                    fmt.format(number_),
                    color=rb.INK if number_ == best else rb.SOFT,
                    fontsize=13.5,
                    fontweight="bold",
                    ha="left" if way > 0 else "right",
                    va="center",
                )
            y_ += 1
        ax.plot([0, 0], [top + 0.04, y_ - 0.04], color=rb.INK, lw=1.4)
    return save(fig, "01b_match_statistics.png")


def attacking_zones(events):
    """Which corridor each side attacked through, both sides on one pitch.

    The package already located attacks -- box entries, final-third entries,
    the xT map -- but each of those answers where the ball went with a cloud of
    marks the reader has to average by eye. The one question a coach asks first
    of an opponent is which side they come down, and no page answered it as a
    number.

    Each side is drawn attacking its own way, so the corridors sit where the
    players stood: a team attacking towards the left of the page has its own
    left along the bottom touchline. Arrow length carries the share, and every
    arrow is named as well, because a reader should not have to derive which
    touchline was whose left from the direction of the chevrons.
    """
    fig = plt.figure(figsize=(13.0, 8.6), facecolor=BG)
    base.amoled_header(
        fig,
        "Attacking Zones",
        "Passes and carries from outside into the final third · share by the corridor where each landed",
    )
    ax = fig.add_axes([0.055, 0.105, 0.89, 0.68])
    base.draw_pitch(ax)
    # Room under the touchline for the two team names.
    ax.set_ylim(-11, 100)

    rows = (78.0, 50.0, 22.0)
    # Attacking towards the left of the page, a side's own left hand is the
    # bottom touchline; attacking towards the right it is the top one. The
    # corridor names are drawn either way, so the geometry only has to be right
    # rather than also obvious.
    layouts = (
        (HOME_ID, HOME_NAME, -1.0, 48.0, 4.0, ("Right", "Centre", "Left")),
        (AWAY_ID, AWAY_NAME, 1.0, 52.0, 96.0, ("Left", "Centre", "Right")),
    )
    summary = {}
    for team_id, team_name, direction, x_tail, x_limit, row_names in layouts:
        counts, shares, total = _attacking_corridors(events, team_id)
        by_name = dict(zip(("Left", "Centre", "Right"), zip(shares, counts)))
        # What each corridor produced, so the share of entries can be set beside
        # the share of chances: shots are filed by the lane they were taken from,
        # the feed's width running from the attacking side's right touchline.
        team_shots = events[
            events["team_id"].eq(team_id)
            & as_bool(events["is_shot"])
            & ~as_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
            & ~as_bool(events.get("is_own_goal", pd.Series(False, index=events.index)))
        ].dropna(subset=["y"])
        shot_lane = pd.cut(
            pd.to_numeric(team_shots["y"], errors="coerce"),
            [-1, 100 / 3, 200 / 3, 101],
            labels=["Right", "Centre", "Left"],
        )
        shot_xg = pd.to_numeric(team_shots["xG"], errors="coerce").fillna(0)
        lane_output = {
            lane: (int((shot_lane == lane).sum()), float(shot_xg[shot_lane == lane].sum()))
            for lane in ("Left", "Centre", "Right")
        }
        summary[team_id] = (counts, shares, total)
        colour = _team_mark_color(team_id)
        span = abs(x_limit - x_tail)
        for row_y, name in zip(rows, row_names):
            share, count = by_name[name]
            # A corridor that carried nothing still gets its row, so the three
            # always read as one split. It gets a rule rather than an arrow,
            # because a zero-length chevron is a smudge.
            reach = span * (0.30 + 0.70 * (share / 100.0)) if total else 0.0
            if total and reach > 1.0:
                x_head = x_tail + direction * reach
                _corridor_arrow(ax, x_tail, x_head, row_y, 7.4, colour)
            else:
                ax.plot(
                    [x_tail, x_tail + direction * span * 0.22],
                    [row_y, row_y],
                    color=GRID,
                    lw=1.2,
                    zorder=3,
                )
            label = f"{share:.0f}%" if total else "—"
            ax.text(
                x_tail + direction * 3.0,
                row_y,
                label,
                ha="left" if direction > 0 else "right",
                va="center",
                color=text_on_fill(colour),
                fontsize=13,
                fontweight="bold",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.42", facecolor=colour, edgecolor="none"),
            )
            shots_n, lane_xg = lane_output[name]
            ax.text(
                x_tail + direction * (span * 0.30),
                row_y - 10.6,
                f"{shots_n} {'shot' if shots_n == 1 else 'shots'}  ·  {lane_xg:.2f} xG",
                ha="center",
                va="center",
                color=TEXT,
                fontsize=8.5,
                zorder=6,
            )
            ax.text(
                x_tail + direction * (span * 0.30),
                row_y + 10.4,
                f"{name.upper()}  ·  {count} {'entry' if count == 1 else 'entries'}",
                ha="center",
                va="center",
                color=MUTED,
                fontsize=8.5,
                fontweight="bold",
                zorder=6,
            )
        # Under the touchline rather than inside it: at the foot of its own
        # half the name landed on the penalty-area lines.
        ax.text(
            (x_tail + x_limit) / 2.0,
            -5.5,
            team_name.upper(),
            ha="center",
            va="center",
            color=colour,
            fontsize=11.5,
            fontweight="bold",
            zorder=6,
        )
        ax.annotate(
            "",
            xy=(x_limit - direction * 2.0, 95.0),
            xytext=(x_limit - direction * 14.0, 95.0),
            arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.4),
            zorder=6,
        )
        ax.text(
            x_limit - direction * 15.5,
            95.0,
            "ATTACKS",
            ha="right" if direction > 0 else "left",
            va="center",
            color=MUTED,
            fontsize=8,
            fontweight="bold",
            zorder=6,
        )

    home_total = summary[HOME_ID][2]
    away_total = summary[AWAY_ID][2]
    fig.text(
        0.055,
        0.045,
        f"Denominator · {HOME_NAME} {home_total} final-third "
        f"{'entry' if home_total == 1 else 'entries'}, {AWAY_NAME} {away_total}. "
        "A share of a small count moves a long way on one entry. "
        "Shots and xG under each arrow are the shots taken from that lane.",
        color=MUTED,
        fontsize=9,
    )
    return save(fig, "24b_attacking_zones.png")


def box_entries(events, team_id, number):
    """Every completed pass or carry into the box, the ones a shot followed drawn stronger."""
    rb = report_board
    frame = (
        events[box_entry_mask(events) & events["team_id"].eq(team_id)]
        .copy()
        .dropna(subset=["x", "y", "end_x", "end_y"])
    )
    # Which entries became a shot in the same possession. Twenty-three arrows
    # in one colour said where the side got in, never whether getting in there
    # was worth anything.
    annotated, possessions = build_possessions(events)
    shot_ids = set(possessions.loc[possessions["shots"].fillna(0) > 0, "possession_id"])
    led_to_shot = possession_ids_for(annotated, events, frame.index).isin(shot_ids)
    n_entries = int(_fact(team_id, "box_entries", len(frame)))
    n_shot = int(_fact(team_id, "box_entries_to_shot", int(led_to_shot.sum())))
    team_name, colour = TEAM_NAME[team_id], _team_mark_color(team_id)
    fig, y = rb.open_page(
        f"Into the box  ·  {team_name}",
        f"Got into the box {n_entries} {'time' if n_entries == 1 else 'times'}"
        if n_entries
        else "Never got into the box",
        "Every completed pass or carry into the box. The circle is where the ball arrived.",
        "Led to a shot: the same attack ended in a shot. Two entries in one attack count twice.",
        rule=colour,
    )
    y = rb.figures(fig, y, [(str(n_shot), "led to a shot")])

    starts = np.column_stack(attack_xy(frame["x"], frame["y"]))
    ends = np.column_stack(attack_xy(frame["end_x"], frame["end_y"]))
    low = min(52.4, float(starts[:, 1].min()) - 2) if len(frame) else 52.4
    ax, inch = _report_pitch(
        fig, [0.322, 0.035, 0.660, 0.930], low, PITCH_LENGTH + 0.5, PITCH_WIDTH / 2 + 0.6
    )
    faded, radius = _dim(colour, 0.6), 0.16 / inch * 0.62
    is_pass = frame["type"].astype(str).eq("Pass").to_numpy()

    def entry(axes, start, end, shot, passed, size, zorder=3.0):
        # A plain line: the circle at its end already says where the ball arrived.
        axes.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=colour if shot else faded,
            lw=2.6 if shot else 1.5,
            ls="-" if passed else (0, (3, 2)),
            zorder=zorder,
        )
        face, edge = (colour, rb.INK) if shot else (rb.PAGE, faded)
        rb.disc(axes, *end, size, face, edge, 2.0 if shot else 1.6, zorder=zorder + 2)

    shots = led_to_shot.to_numpy(dtype=bool)
    for i in np.argsort(shots, kind="stable"):
        entry(ax, tuple(starts[i]), tuple(ends[i]), shots[i], is_pass[i], radius, 3.0 + shots[i])
    named = [
        ((*ends[i], radius), f"{_surname(str(row.player))} {int(row.minute)}′".strip())
        for i, row in enumerate(frame.itertuples())
        if shots[i]
    ]
    bounds = (-PITCH_WIDTH / 2 + 0.4, low + 0.5, PITCH_WIDTH / 2 - 0.4, PITCH_LENGTH - 0.3)
    _name_marks(fig, ax, inch, named, [(*end, radius) for end in ends], bounds, size=12, reach=10.0)

    # ── key and the men who got them in ─────────────────────────────────────
    marks = [(True, True, "A shot followed"), (False, True, "No shot followed")]
    if not is_pass.all():
        marks.append((False, False, f"Dashed: carried in ({int((~is_pass).sum())})"))
    key = rb.inches(fig, [rb.LEFT, y - 0.010 - 0.042 * len(marks), 0.27, 0.042 * len(marks)])
    for i, (shot, passed, label) in enumerate(marks):
        y_ = 0.042 * rb.SIZE[1] * (i + 0.5)
        entry(key, (0, y_), (0.42, y_), shot, passed, 0.09)
        key.text(0.68, y_, label, color=rb.SOFT, fontsize=12, va="center")
    y -= 0.010 + 0.042 * len(marks) + 0.034
    leaders = frame.groupby("player").size().sort_values(ascending=False, kind="stable").head(5)
    if len(leaders):
        rb.heading(fig, rb.LEFT, y, "Who got them in")
        text = "  ·  ".join(f"{_surname(str(n))} {int(v)}" for n, v in leaders.items())
        others = len(frame) - int(leaders.sum())
        text += f"  ·  Others {others}" if others > 0 else ""
        for i, line in enumerate(rb.wrap(fig, text, rb.PANEL_RIGHT - rb.LEFT, fontsize=12.5)[:3]):
            fig.text(rb.LEFT, y - 0.032 - 0.028 * i, line, color=rb.INK, fontsize=12.5, va="center")
    return save(fig, f"{number:02d}_box_entries_{_team_slug(team_id)}.png")


def _with_others(rows, total):
    """A leader list plus one line for everyone it leaves out.

    A top-five beside a total reads as a list that should add up to it: eight
    named entries under "Total entries: 9" looked like a lost entry, not a
    sixth player and an action the feed credited to no one.
    """
    shown = sum(int(value) for _, value in rows)
    if total > shown:
        rows = list(rows) + [("Others", str(int(total - shown)))]
    return rows


def high_regains(events, team_id, number):
    """Every ball won back high up, marked by what the attack that followed came to."""
    rb = report_board
    frame = high_regain_events(events, team_id).dropna(subset=["x", "y"]).copy()
    annotated, possessions = build_possessions(events)
    by_id = possessions.set_index("possession_id")
    pid = annotated.loc[frame.index, "possession_id"]
    shots_after = pid.map(by_id["shots"]).fillna(0)
    box_after = pid.map(by_id["box_entries"]).fillna(0)
    xg_after = pid.map(by_id["xG"]).fillna(0)
    outcome = np.where(shots_after > 0, "shot", np.where(box_after > 0, "box", "none"))
    n_regains = int(_fact(team_id, "high_regains", len(frame)))
    n_shot = int(_fact(team_id, "high_regains_to_shot", int((shots_after > 0).sum())))
    worth = float(_fact(team_id, "high_regain_xg", xg_after[outcome == "shot"].sum()))
    team_name, colour = TEAM_NAME[team_id], _team_mark_color(team_id)
    fig, y = rb.open_page(
        f"Won back high  ·  {team_name}",
        f"Won it back high {n_regains} {'time' if n_regains == 1 else 'times'}"
        if n_regains
        else "Never won it back high",
        "Every ball won back in open play beyond the dashed line, in the 40% of the pitch nearest the other goal.",
        rule=colour,
    )
    y = rb.figures(
        fig, y, [(str(n_shot), "led to a shot"), (f"{worth:.2f}", "xG from those shots")]
    )

    looks = {
        "shot": ("Led to a shot", colour, rb.INK, 2.4),
        "box": ("Reached the box, no shot", _dim(colour), colour, 2.0),
        "none": ("Nothing followed", rb.PAGE, rb.OUTLINE, 1.8),
    }
    key = rb.inches(fig, [rb.LEFT, y - 0.132, 0.27, 0.126])
    for i, (kind, (label, face, edge, width)) in enumerate(looks.items()):
        y_ = 0.378 * (i + 0.5)
        rb.disc(key, 0.13, y_, 0.105, face, edge, width)
        key.text(0.40, y_, label, color=rb.SOFT, fontsize=12, va="center")
        key.text(
            3.05,
            y_,
            str(int((outcome == kind).sum())),
            color=rb.INK,
            fontsize=12.5,
            fontweight="bold",
            ha="right",
            va="center",
        )
    y -= 0.132 + 0.034
    leaders = frame.groupby("player").size().sort_values(ascending=False, kind="stable").head(5)
    if len(leaders):
        rb.heading(fig, rb.LEFT, y, "Who won it back")
        text = "  ·  ".join(f"{_surname(str(n))} {int(v)}" for n, v in leaders.items())
        others = len(frame) - int(leaders.sum())
        text += f"  ·  Others {others}" if others > 0 else ""
        for i, line in enumerate(rb.wrap(fig, text, rb.PANEL_RIGHT - rb.LEFT, fontsize=12.5)[:3]):
            fig.text(rb.LEFT, y - 0.032 - 0.028 * i, line, color=rb.INK, fontsize=12.5, va="center")

    line_y = 0.60 * PITCH_LENGTH
    ax, inch = _report_pitch(
        fig, [0.322, 0.035, 0.660, 0.930], 52.4, PITCH_LENGTH + 0.5, PITCH_WIDTH / 2 + 0.6
    )
    half = PITCH_WIDTH / 2
    ax.add_patch(
        Rectangle(
            (-half, line_y),
            PITCH_WIDTH,
            PITCH_LENGTH - line_y,
            facecolor=colour,
            alpha=0.10,
            lw=0,
            zorder=0,
        )
    )
    ax.plot([-half, half], [line_y, line_y], color=rb.SOFT, lw=1.4, ls=(0, (5, 4)), zorder=1)
    px, py = attack_xy(frame["x"], frame["y"])
    radius = 0.17 / inch * 0.8
    for kind, z in (("none", 4), ("box", 5), ("shot", 6)):
        _, face, edge, width = looks[kind]
        for i in np.flatnonzero(outcome == kind):
            rb.disc(ax, px[i], py[i], radius, face, edge, width, zorder=z)
    named = [
        ((px[i], py[i], radius), _name_at(row.player, row.minute))
        for i, row in enumerate(frame.itertuples())
        if outcome[i] == "shot"
    ]
    bounds = (-half + 0.4, 53.0, half - 0.4, PITCH_LENGTH - 0.3)
    discs = [(x, y_, radius) for x, y_ in zip(px, py)]
    _name_marks(fig, ax, inch, named, discs, bounds, size=13, reach=10.0)
    return save(fig, f"{number:02d}_high_regains_{_team_slug(team_id)}.png")


def pass_targets(events, team_id, number):
    frame = (
        events[
            events["team_id"].eq(team_id)
            & events["type"].astype(str).eq("Pass")
            & events["outcome"].astype(str).str.lower().eq("successful")
        ]
        .dropna(subset=["end_x", "end_y"])
        .copy()
    )
    fig, pitch, side = pitch_axes(
        f"Pass Target Zones · {TEAM_NAME[team_id]}",
        "Completed-pass destinations in 8 × 12 squares over the whole pitch · one sequential scale",
    )
    cmap = LinearSegmentedColormap.from_list(f"targets_{team_id}", _team_density_palette(team_id))
    px, py = attack_xy(frame["end_x"].to_numpy(), frame["end_y"].to_numpy())
    heat = cell_counts(px, py)
    # The ramp tops out at the 95th percentile of the squares that were hit, so
    # one busy corner does not turn every other square the colour of the page.
    hit = heat[heat > 0]
    max_cell = max(float(np.percentile(hit, 95)) if hit.size else 1.0, 1.0)
    image = draw_cell_heat(pitch, heat, cmap, max_cell, labels=8, fmt="{:.0f}")
    cbar = fig.colorbar(image, ax=pitch, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(colors=MUTED, labelsize=7)
    cbar.outline.set_edgecolor(GRID)
    cbar.set_label(
        "Completed-pass targets · scale tops out at the 95th percentile", color=MUTED, fontsize=8
    )
    top = frame.groupby("player").size().sort_values(ascending=False).head(7)
    side_title(side, "TOP PASSERS")
    side_rows(side, [(_surname(name), str(int(value))) for name, value in top.items()])
    side.text(
        0.08, 0.14, f"Completed passes: {len(frame)}", color=TEXT, fontsize=9, fontweight="bold"
    )
    return save(fig, f"{number:02d}_pass_targets_{_team_slug(team_id)}.png")


def _ppda_by_state(events, info):
    """PPDA for each side inside each score state.

    One PPDA for a whole match hides the thing a coach wants. Chelsea led for
    ninety-four of the ninety-eight minutes, so their 16.41 describes a side
    protecting a lead rather than a pressing plan. Splitting it says whether a
    press was abandoned once the game turned or was never there at all.
    """
    from football_analysis.reports.match_report import calculate_ppda
    from football_analysis.metrics.match_insights import score_spells

    spells = score_spells(events, info)
    if spells is None or spells.empty:
        return {}

    minute = pd.to_numeric(events.get("minute"), errors="coerce").fillna(0)
    second = pd.to_numeric(events.get("second"), errors="coerce").fillna(0).clip(0, 59)
    clock = minute * 60 + second
    # The spells number their periods 1, 2, 3, 4; the events column spells them
    # "FirstHalf". Reading it as a number made every window empty and the panel
    # printed "not enough exposure" six times over a match with 645 passes in
    # it. PERIOD_ORDER is the same map score_spells sorted by.
    from football_analysis.metrics.match_metrics import PERIOD_ORDER, _normalise_period

    period = (
        events.get("period_code", events.get("period")).map(_normalise_period).map(PERIOD_ORDER)
    )

    out = {}
    for side, team_id, opponent_id in [
        ("home", info["home_id"], info["away_id"]),
        ("away", info["away_id"], info["home_id"]),
    ]:
        for state in ("level", "leading", "trailing"):
            windows = spells[spells.team_id.eq(team_id) & spells.state.eq(state)]
            # A state the side was never in is recorded as None, so the board
            # can say "never led" instead of blaming a thin sample: Barcelona
            # lost 4-2 without leading and were told they had "under 30
            # opponent passes" while ahead.
            if windows.empty or float(windows.minutes.sum()) <= 0:
                out[(side, state)] = None
                continue
            mask = pd.Series(False, index=events.index)
            for row in windows.itertuples():
                mask |= period.eq(row.period) & clock.between(
                    row.start * 60, row.end * 60, inclusive="left"
                )
            if not mask.any():
                continue
            result = calculate_ppda(events[mask], team_id, opponent_id)
            value = result.get("ppda")
            # A handful of opponent passes gives a ratio that swings on one
            # tackle. Thirty is the floor at which it starts describing a
            # press rather than a sample.
            if value and result.get("passes_allowed", 0) >= 30:
                out[(side, state)] = (float(value), float(windows.minutes.sum()))
    return out


def ppda(events):
    """How hard each side pressed, on one scale, and how the score changed it.

    This was two semicircular gauges. A dial is the wrong mark for a
    comparison: the reader has to turn two needle angles into two numbers and
    then difference them, and the ink spent on bands, ticks and hubs was larger
    than the two figures it carried.

    What replaced the dials had its own faults, and this is the second pass.
    The board carried two charts on two axes even though both plotted PPDA, so
    a length in one could not be carried to the other. The axis ran to 21 while
    the data stopped at 12, spending two fifths of the plot on nothing. The
    value sat in a bubble at the end of its own bar and the bubble overlapped
    the bar, so the figure was struck through by the line that produced it. The
    zone names were column headers over empty plot rather than ground behind
    the data, and a score state with too little exposure to rate still spent a
    labelled row saying so.

    One axis for everything now, ending just past the largest value; the zones
    shaded behind the bars; the figure outside the end of its own bar; and a
    state with nothing to report says so in one grey line instead of a row.
    """
    from football_analysis.reports.match_report import compute_ppda_both

    info = {"home_id": HOME_ID, "away_id": AWAY_ID}
    data = compute_ppda_both(info, events)
    hp = float(data["home"]["ppda"] or 0)
    ap = float(data["away"]["ppda"] or 0)

    by_state = _ppda_by_state(events, info)
    rows = [("Full match", hp or None, 0.0, ap or None, 0.0)]
    for state in ("level", "leading", "trailing"):
        home = by_state.get(("home", state))
        away = by_state.get(("away", state))
        if not home and not away:
            continue
        rows.append(
            (
                state.capitalize(),
                home[0] if home else None,
                home[1] if home else 0.0,
                away[0] if away else None,
                away[1] if away else 0.0,
            )
        )

    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    fig.text(0.055, 0.95, "Pressing Intensity", fontsize=23, fontweight="bold", color=TEXT)
    gap = abs(hp - ap)
    lead = HOME_NAME if hp < ap else AWAY_NAME
    fig.text(
        0.055,
        0.905,
        f"{lead} pressed harder over the match, by {gap:.1f} PPDA"
        if gap >= 0.2 and hp and ap
        else "Neither side pressed measurably harder over the match",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )

    every = [v for row in rows for v in (row[1], row[3]) if v]
    ceiling = (max(every) if every else 20.0) * 1.26

    ax = fig.add_axes([0.135, 0.225, 0.60, 0.585])
    base.clean_ax(ax)
    ax.set_xlim(0, ceiling)
    ax.set_ylim(-0.6, len(rows) - 0.22)
    ax.set_yticks([])

    # The zones as ground: they interpret the number, so they sit behind it. As
    # headers they were labelling stretches of empty plot.
    for index, (low, high, label) in enumerate(
        [
            (0, 8, "Elite press"),
            (8, 11, "High press"),
            (11, 14, "Mid block"),
            (14, ceiling, "Low block"),
        ]
    ):
        if low >= ceiling:
            continue
        high = min(high, ceiling)
        ax.axvspan(low, high, color=PANEL_2 if index % 2 else PANEL, alpha=0.9, lw=0, zorder=0)
        ax.text(
            (low + high) / 2,
            len(rows) - 0.33,
            label.upper(),
            color=MUTED,
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=2,
        )

    height = 0.30
    never = {"level": "was never level", "leading": "never led", "trailing": "never trailed"}
    for row, (label, home, home_min, away, away_min) in enumerate(rows):
        y = len(rows) - 1 - row
        state = label.lower()
        for value, minutes, colour, name, offset, key in (
            (home, home_min, HOME, HOME_NAME, +height / 1.85, "home"),
            (away, away_min, AWAY, AWAY_NAME, -height / 1.85, "away"),
        ):
            if not value:
                absent = (key, state) in by_state and by_state[(key, state)] is None
                ax.text(
                    ceiling * 0.012,
                    y + offset,
                    f"{name} {never[state]}"
                    if absent
                    else f"{name} — under 30 opponent passes in this state",
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=NEUTRAL,
                    style="italic",
                    zorder=3,
                )
                continue
            ax.barh(y + offset, value, height=height, color=colour, zorder=3)
            # Outside the end of its own bar. In a bubble at the end it was
            # overlapped by the bar that produced it.
            ax.text(
                value + ceiling * 0.014,
                y + offset,
                f"{value:.1f}",
                va="center",
                ha="left",
                fontsize=11.5,
                fontweight="bold",
                color=TEXT,
                zorder=4,
            )
            ax.text(
                value + ceiling * 0.075,
                y + offset,
                f"{name} · {minutes:.0f} min" if minutes else name,
                va="center",
                ha="left",
                fontsize=8.5,
                color=MUTED,
                zorder=4,
            )
        ax.text(
            -ceiling * 0.014,
            y,
            label,
            va="center",
            ha="right",
            fontsize=10.5,
            fontweight="bold" if row == 0 else "normal",
            color=TEXT,
        )
        if row == 0 and len(rows) > 1:
            ax.axhline(y - 0.5, color=GRID, lw=0.8, zorder=2)

    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5, length=0)
    ax.set_xlabel(
        "PPDA  —  opponent passes allowed per defensive action, lower is a harder press",
        color=MUTED,
        fontsize=9,
        labelpad=10,
    )

    # The denominators, beside the plot. Floating inside it they read as data.
    fig.text(0.775, 0.755, "WHAT EACH RATIO DIVIDES", color=MUTED, fontsize=7.5, fontweight="bold")
    top = 0.715
    for name, colour, side in ((HOME_NAME, HOME, "home"), (AWAY_NAME, AWAY, "away")):
        entry = data[side]
        fig.text(0.775, top, name.upper(), color=colour, fontsize=10, fontweight="bold")
        for step, (figure, caption) in enumerate(
            (
                (entry.get("passes_allowed", 0), "opponent\npasses"),
                (entry.get("defensive_actions", 0), "defensive\nactions"),
            )
        ):
            row_y = top - 0.042 - step * 0.054
            fig.text(
                0.775,
                row_y,
                f"{float(figure or 0):.0f}",
                color=TEXT,
                fontsize=15,
                fontweight="bold",
            )
            fig.text(0.832, row_y + 0.006, caption, color=MUTED, fontsize=7.5, linespacing=1.3)
        top -= 0.170

    fig.text(
        0.135,
        0.105,
        "Opponent passes ÷ tackles + interceptions + fouls + challenges + recoveries, "
        "in the opponent 60% of the pitch. A state under 30 opponent passes is left "
        "unrated: one tackle would move it.",
        color=NEUTRAL,
        fontsize=8.5,
    )
    return save(fig, "31_ppda_pressing.png")


def press_profile(events, xg=None, team_metrics=None):
    """The whole press as one shape, beside the board that measures its rate.

    PPDA is one number, and the board before this one plots it four times --
    the match and three score states. That is one measure under four
    conditions, so a radar of it encloses an area meaning nothing, and because
    a lower PPDA is a harder press the smaller shape would be the better side.

    Six different questions do make a shape worth reading: how early the ball
    is contested, how often it is won in the last third, how often that becomes
    a shot, how often it is won straight back, how far up the side plays at
    all, and how much of the risk it takes is punished. The two that are better
    when low are inverted, so on every axis further out is better -- the one
    rule a radar has to obey to be read at a glance.

    Every axis is scaled between a floor and a ceiling fixed here rather than
    against the two sides on the day: a radar normalised to its own match makes
    the better side touch the rim whatever it did, and two matches cannot then
    be compared.
    """
    from football_analysis.reports.match_report import compute_ppda_both

    info = {"home_id": HOME_ID, "away_id": AWAY_ID}
    ppda_data = compute_ppda_both(info, events)

    def metric(side, key, default=0.0):
        frame = team_metrics
        if frame is None or key not in getattr(frame, "columns", []):
            return default
        team_id = HOME_ID if side == "home" else AWAY_ID
        rows = frame[frame.get("team_id").eq(team_id)] if "team_id" in frame else frame
        if rows.empty:
            return default
        try:
            return float(pd.to_numeric(rows[key], errors="coerce").iloc[0])
        except Exception:
            return default

    def counted(team_id, kinds, high_only=False):
        own = events[events["team_id"].eq(team_id)]
        if "type" in own:
            own = own[own["type"].isin(kinds)]
        if high_only:
            x = pd.to_numeric(own.get("x"), errors="coerce")
            own = own[x >= 66.7]
        return int(len(own))

    axes = []
    for label, floor, ceiling, lower_better, digits, home, away in (
        (
            "Press\nintensity",
            6.0,
            20.0,
            True,
            1,
            ppda_data["home"]["ppda"],
            ppda_data["away"]["ppda"],
        ),
        # high_regains is the pipeline own count, used by every other
        # board. Counting final-third recoveries again here produced a
        # second, quieter definition of the same thing.
        (
            "High\nrecoveries",
            0.0,
            22.0,
            False,
            0,
            metric("home", "high_regains"),
            metric("away", "high_regains"),
        ),
        (
            "Regain\nconversion",
            0.0,
            20.0,
            False,
            1,
            metric("home", "regain_to_shot_rate"),
            metric("away", "regain_to_shot_rate"),
        ),
        (
            "Counter\npress",
            0.0,
            25.0,
            False,
            1,
            metric("home", "counterpress_success_rate"),
            metric("away", "counterpress_success_rate"),
        ),
        (
            "Territory",
            0.0,
            100.0,
            False,
            1,
            metric("home", "field_tilt"),
            metric("away", "field_tilt"),
        ),
        (
            "Rest\ndefence",
            0.0,
            30.0,
            True,
            1,
            _punished_share(
                metric("home", "rest_defence_dangerous_counters"),
                metric("home", "rest_defence_exposures"),
            ),
            _punished_share(
                metric("away", "rest_defence_dangerous_counters"),
                metric("away", "rest_defence_exposures"),
            ),
        ),
    ):
        axes.append(
            (label, float(home or 0), float(away or 0), floor, ceiling, lower_better, digits)
        )

    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    fig.text(0.055, 0.95, "Pressing Profile", fontsize=23, fontweight="bold", color=TEXT)
    fig.text(
        0.055,
        0.905,
        "Six questions about the same press · further from the centre is better on every axis",
        fontsize=11,
        color=MUTED,
    )

    ax = fig.add_axes([0.345, 0.245, 0.295, 0.455], projection="polar")
    ax.set_facecolor(BG)
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, len(axes), endpoint=False)

    for ring in (0.25, 0.5, 0.75, 1.0):
        ax.plot(np.linspace(0, 2 * np.pi, 200), [ring] * 200, color=GRID, lw=0.7, zorder=1)
    for angle in angles:
        ax.plot([angle, angle], [0, 1], color=GRID, lw=0.7, zorder=1)

    for colour, index in ((HOME, 1), (AWAY, 2)):
        values = []
        for row in axes:
            share = (row[index] - row[3]) / (row[4] - row[3]) if row[4] != row[3] else 0.0
            share = min(max(share, 0.0), 1.0)
            values.append(1.0 - share if row[5] else share)
        loop = list(angles) + [angles[0]]
        ax.plot(loop, values + values[:1], color=colour, lw=2.4, zorder=4)
        ax.fill(loop, values + values[:1], color=colour, alpha=0.16, zorder=3)
        ax.scatter(angles, values, color=colour, s=34, zorder=5, edgecolors=BG, linewidths=1.2)

    for angle, row in zip(angles, axes):
        ax.text(
            angle,
            1.22,
            row[0].upper(),
            ha="center",
            va="center",
            color=TEXT,
            fontsize=8.5,
            fontweight="bold",
            linespacing=1.25,
        )
        # The two raw figures sit side by side on one line, each in its own
        # side's colour, on the outer side of the name: above it at the top of
        # the ring, below it at the bottom, so they never run into the shape.
        outward = 1 if np.sin(angle) >= -0.05 else -1
        for dx, value, colour in ((-17, row[1], HOME), (17, row[2], AWAY)):
            ax.annotate(
                f"{value:.{row[6]}f}",
                (angle, 1.22),
                xytext=(dx, outward * 27),
                textcoords="offset points",
                ha="center",
                va="center",
                color=colour,
                fontsize=11,
                fontweight="bold",
                annotation_clip=False,
            )

    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)

    top = 0.72
    for name, colour, side in ((HOME_NAME, HOME, "home"), (AWAY_NAME, AWAY, "away")):
        fig.text(0.055, top, name.upper(), color=colour, fontsize=11, fontweight="bold")
        # A club name on its own is a key, not a reading. Two figures under it
        # say what its shape is made of.
        fig.text(
            0.055,
            top - 0.052,
            f"{metric(side, 'field_tilt'):.0f}% of the territory"
            + chr(10)
            + f"{metric(side, 'high_regains'):.0f} high recoveries",
            color=MUTED,
            fontsize=8.5,
            linespacing=1.5,
        )
        top -= 0.14

    fig.text(0.055, 0.46, "HOW TO READ IT", color=MUTED, fontsize=7.5, fontweight="bold")
    fig.text(
        0.055,
        0.30,
        "Press intensity is PPDA inverted and rest\n"
        "defence is the share of advanced losses\n"
        "punished, also inverted, so that further\n"
        "out is better on all six.\n\n"
        "The two figures on each axis are the raw\n"
        "values, each in its own side's colour.",
        color=MUTED,
        fontsize=8.5,
        linespacing=1.6,
    )

    fig.text(
        0.055,
        0.062,
        "A shape that reaches on intensity and recoveries but not on conversion is a side "
        "winning the ball back without threatening from it.\nAxis floors and ceilings are "
        "fixed, not scaled to this fixture, so two matches can be compared.",
        color=NEUTRAL,
        fontsize=8.5,
        linespacing=1.6,
    )
    return save(fig, "31b_press_profile.png")


def _punished_share(dangerous, exposures):
    """The share of a side's advanced losses that became a dangerous counter."""
    try:
        exposures = float(exposures or 0)
        return 100.0 * float(dangerous or 0) / exposures if exposures else 0.0
    except (TypeError, ValueError):
        return 0.0


def transition_outcomes(events):
    """Every break by both sides, those that ended in a shot drawn stronger."""
    rb = report_board
    annotated, possessions = build_possessions(events)
    data = {team: _breaks(annotated, possessions, team) for team in (HOME_ID, AWAY_ID)}
    worth = {team: sum(p["xg"] for p in paths) for team, paths in data.items()}
    first, second = sorted((HOME_ID, AWAY_ID), key=lambda team: -worth[team])
    if not any(data.values()):
        title = "Neither side broke forward"
    elif not any(p["shots"] for paths in data.values() for p in paths):
        title = "No break led to a shot"
    elif round(worth[first], 2) == 0:
        title = "No break led to a real chance"
    elif round(worth[first], 2) == round(worth[second], 2):
        title = "Breaks were worth the same to both sides"
    else:
        title = f"{TEAM_NAME[first]} made more of their breaks"
    fig, y = rb.open_page(
        "Breaks forward",
        title,
        "Every break, as a line from where the ball was won to the furthest it got in the next 12 seconds.",
        "Break: the ball won in open play and, within 12 seconds, carried or passed 20 metres "
        "forward, into the final third, or a shot taken. xG counts shots inside the 12 seconds.",
    )
    y = rb.figures(
        fig,
        y,
        [
            (f"{worth[team]:.2f}", f"xG from {TEAM_NAME[team]} breaks")
            for team in (HOME_ID, AWAY_ID)
        ],
    )
    colours = {team: _team_mark_color(team) for team in data}

    def line(ax, start, end, team, kind, size, z):
        colour = colours[team]
        quiet = kind == "none"
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=_dim(colour, 0.55) if quiet else colour,
            lw=1.3 if quiet else 2.8,
            zorder=z,
            solid_capstyle="round",
        )
        if quiet:
            rb.disc(ax, *end, size * 0.55, rb.PAGE, _dim(colour, 0.55), 1.3, zorder=z + 0.5)
        elif kind == "shot":
            rb.disc(ax, *end, size, _dim(colour), colour, 2.2, zorder=z + 0.5)
        else:
            rb.disc(ax, *end, size * 1.25, colour, rb.INK, 2.8, zorder=z + 0.5)

    key = rb.inches(fig, [rb.LEFT, y - 0.142, 0.27, 0.132])
    for i, (kind, label) in enumerate(
        (("goal", "Ended in a goal"), ("shot", "Ended in a shot"), ("none", "No shot"))
    ):
        y_ = 0.396 * (i + 0.5)
        line(key, (0, y_), (0.48, y_), HOME_ID, kind, 0.09, 3)
        line(key, (0.80, y_), (1.28, y_), AWAY_ID, kind, 0.09, 3)
        key.text(1.55, y_, label, color=rb.SOFT, fontsize=12, va="center")

    for k, team in enumerate((HOME_ID, AWAY_ID)):
        left, paths = 0.345 + k * 0.325, data[team]
        crests.place_crest(
            fig,
            left + 0.013,
            0.936,
            team,
            monogram=TEAM_NAME[team][:3].upper(),
            colour=TEAM_COLOR.get(team),
            width=0.026,
            background=rb.PAGE,
        )
        size = rb.fit(fig, TEAM_NAME[team], 17, 0.25, fontweight="bold")
        fig.text(
            left + 0.036,
            0.936,
            TEAM_NAME[team],
            color=rb.INK,
            fontsize=size,
            fontweight="bold",
            va="center",
        )
        shots = sum(p["shots"] > 0 for p in paths)
        goals = sum(p["goals"] for p in paths)
        said = f"{len(paths)} break{'' if len(paths) == 1 else 's'}  ·  {shots} led to a shot"
        said += f"  ·  {goals} goal{'' if goals == 1 else 's'}" if goals else ""
        fig.text(left, 0.888, said, color=rb.SOFT, fontsize=13, va="center")
        ax, inch = _report_pitch(
            fig, [left, 0.040, 0.300, 0.820], -0.8, PITCH_LENGTH + 0.8, PITCH_WIDTH / 2 + 0.5
        )
        radius, discs, named = 0.085 / inch, [], []
        order = sorted(paths, key=lambda p: (p["goals"] > 0, p["shots"] > 0))
        for n, path in enumerate(order):
            start, end = (
                tuple(float(v[0]) for v in attack_xy([p[0]], [p[1]]))
                for p in (path["start"], path["end"])
            )
            kind = "goal" if path["goals"] else "shot" if path["shots"] else "none"
            line(ax, start, end, team, kind, radius, 3 + n * 0.01 + (kind != "none"))
            reach = radius * (1.25 if kind == "goal" else 1.0)
            if kind != "none":
                discs.append((*end, reach))
            if kind == "goal":
                named.append(((*end, reach), path["goal_by"]))
        half = PITCH_WIDTH / 2
        bounds = (-half + 0.6, 0.6, half - 0.6, PITCH_LENGTH + 0.6)
        _name_marks(fig, ax, inch, named, discs, bounds, size=12.5, reach=12.0)
    return save(fig, "32_transition_outcomes.png")


def _game_state_durations(events):
    """Seconds spent level, home ahead and away ahead, period by period.

    Read from score_spells, the same spells the pressing board splits PPDA by.
    This used to run one clock from the first event to the last, and the
    second half restarts at 45:00, so first-half added time was laid over the
    second half and lost: Paris totalled 93.1 minutes here and 96 on the PPDA
    board, with PSG ahead for 36.9 and 40 of them.
    """
    from football_analysis.metrics.match_insights import score_spells

    durations = {"drawing": 0.0, "home_ahead": 0.0, "away_ahead": 0.0}
    spells = score_spells(events, {"home_id": HOME_ID, "away_id": AWAY_ID})
    if spells is None or spells.empty:
        return durations, 0.0
    home = spells[spells.side.eq("home")]
    key = {"level": "drawing", "leading": "home_ahead", "trailing": "away_ahead"}
    for state, minutes in home.groupby("state")["minutes"].sum().items():
        durations[key[state]] += float(minutes) * 60
    return durations, float(home["minutes"].sum()) * 60


def game_state(events, team_metrics):
    """What each side made while level, ahead and behind, and how long each lasted."""
    rb = report_board
    durations, _ = _game_state_durations(events)
    level = "#8A8F98" if not base.IS_LIGHT_THEME else "#9AA3AD"
    states = [
        ("Level", "drawing", "drawing", "drawing", level),
        (f"{HOME_NAME} ahead", "home_ahead", "leading", "trailing", _team_mark_color(HOME_ID)),
        (f"{AWAY_NAME} ahead", "away_ahead", "trailing", "leading", _team_mark_color(AWAY_ID)),
    ]
    minutes = {key: durations[key] / 60 for _, key, *_ in states}
    longest = max(states, key=lambda s: minutes[s[1]])
    spent = f"{minutes[longest[1]]:.0f} minutes"
    title = (
        f"Level for {spent}"
        if longest[1] == "drawing"
        else f"{longest[0].removesuffix(' ahead')} led for {spent}"
    )
    if durations[longest[1]] < 3:
        title = "No match time on record"
    never = [
        f"{name.removesuffix(' ahead')} never led"
        if key != "drawing"
        else "The score was never level"
        for name, key, *_ in states
        if durations[key] < 3
    ]
    fig, y = rb.open_page(
        "By the score",
        title,
        "What each side made while the match was level and while one of them was ahead.",
        "Break: the ball won in open play and taken 20 metres forward, into the final third or to a shot within "
        "12 seconds. An attack belongs to the score it began at; added time is included.",
    )
    y = _sides_key(
        fig,
        y - 0.006,
        [(_team_mark_color(HOME_ID), HOME_NAME), (_team_mark_color(AWAY_ID), AWAY_NAME)],
    )
    for i, line in enumerate(never):
        fig.text(rb.LEFT, y - 0.022 - 0.032 * i, line, color=rb.INK, fontsize=13, va="center")

    active = [s for s in states if durations[s[1]] >= 3]
    left, wide = 0.345, 0.625
    rb.heading(fig, left, 0.942, "Minutes at each score")
    x = left
    for name, key, _, _, colour in active:
        share = wide * durations[key] / max(sum(durations[s[1]] for s in active), 1)
        fig.add_artist(
            Rectangle(
                (x, 0.872),
                max(share - 0.002, 0.001),
                0.042,
                transform=fig.transFigure,
                facecolor=colour,
                edgecolor="none",
            )
        )
        label = f"{minutes[key]:.0f}"
        if rb.text_width(fig, label, fontsize=14, fontweight="bold") < share - 0.008:
            fig.text(
                x + share / 2,
                0.892,
                label,
                color=text_on_fill(colour),
                fontsize=14,
                fontweight="bold",
                ha="center",
                va="center",
            )
        x += share

    specs = [
        ("Shots", "shots", "{:.0f}"),
        ("xG", "xG", "{:.2f}"),
        ("Breaks forward", "transitions", "{:.0f}"),
        ("Times into the box", "box_entries", "{:.0f}"),
        ("xG per 30 minutes", None, "{:.2f}"),
    ]
    table = {}
    for name, key, home_state, away_state, _ in active:
        for label, metric, _fmt in specs:
            pair = [
                base.metric_lookup(team_metrics, side, f"game_state_{state}_{metric or 'xG'}")
                for side, state in (("home", home_state), ("away", away_state))
            ]
            if metric is None:
                # Under five minutes the rate says more about the clock than the football.
                pair = [v * 30 / minutes[key] for v in pair] if round(minutes[key]) >= 5 else None
            table[name, label] = pair
    gap = 0.035
    each = (wide - gap * (len(active) - 1)) / max(len(active), 1)
    each = min(each, 0.40)
    for k, (name, key, *_, colour) in enumerate(active):
        x0 = left + k * (each + gap)
        size = rb.fit(fig, name, 17, each * 0.72, fontweight="bold")
        fig.text(x0, 0.808, name, color=rb.INK, fontsize=size, fontweight="bold", va="center")
        fig.text(
            x0 + each,
            0.808,
            f"{minutes[key]:.0f} min",
            color=rb.SOFT,
            fontsize=13,
            ha="right",
            va="center",
        )
        fig.add_artist(
            Rectangle((x0, 0.778), each, 0.004, transform=fig.transFigure, facecolor=colour, lw=0)
        )
        ax = rb.inches(fig, [x0, 0.060, each, 0.700])
        span, step = each * rb.SIZE[0], 0.700 * rb.SIZE[1] / len(specs)
        room = span / 2 - 0.62
        for i, (label, _metric, fmt) in enumerate(specs):
            top, pair = i * step, table[name, label]
            ax.text(
                span / 2, top + 0.30, label, color=rb.SOFT, fontsize=13, ha="center", va="center"
            )
            if pair is None:
                ax.text(
                    span / 2,
                    top + 0.72,
                    "too short to say",
                    color=rb.DIM,
                    fontsize=12,
                    ha="center",
                    va="center",
                )
                continue
            most = max((max(table[s[0], label] or [0]) for s in active), default=0) or 1
            for value, team, way in zip(pair, (HOME_ID, AWAY_ID), (-1, 1)):
                long = room * value / most
                ax.add_patch(
                    Rectangle(
                        (span / 2 + min(0, way * long), top + 0.53),
                        long,
                        0.36,
                        color=_team_mark_color(team),
                        lw=0,
                    )
                )
                ax.text(
                    span / 2 + way * (long + 0.08),
                    top + 0.71,
                    fmt.format(value),
                    color=rb.INK if value == max(pair) else rb.SOFT,
                    fontsize=14,
                    fontweight="bold",
                    ha="left" if way > 0 else "right",
                    va="center",
                )
            ax.plot([span / 2] * 2, [top + 0.49, top + 0.93], color=rb.INK, lw=1.4, zorder=5)
    return save(fig, "33_game_state_splits.png")


def player_sequence(player_metrics):
    metrics = [("xGChain", "xGChain"), ("xGBuildup", "xGBuildup"), ("Sequence xT", "sequence_xT")]
    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    fig.text(
        0.055, 0.95, "Player Sequence Contribution", fontsize=23, fontweight="bold", color=TEXT
    )
    fig.text(
        0.055,
        0.91,
        "Top players by xGChain, xGBuildup and sequence xT involvement",
        fontsize=11,
        color=MUTED,
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.075, right=0.96, top=0.82, bottom=0.10, wspace=0.42)
    for ax, (title, column) in zip(axes, metrics):
        top = player_metrics.sort_values(column, ascending=False).head(5).sort_values(column)
        colors = [HOME if str(team).lower() == HOME_NAME.lower() else AWAY for team in top["team"]]
        ax.barh(top["player"].astype(str).str.split().str[-1], top[column], color=colors, alpha=0.9)
        base.clean_ax(ax)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.set_title(title.upper(), loc="left", color=MUTED, fontsize=10, fontweight="bold")
        # Room for the value that sits past the end of the bar, or the
        # longest one prints outside the axes and over its neighbour.
        widest = max(float(top[column].max()), 0.01)
        ax.set_xlim(0, widest * 1.22)
        for idx, value in enumerate(top[column]):
            ax.text(
                value + widest * 0.025, idx, f"{value:.2f}", color=TEXT, va="center", fontsize=8
            )
    fig.text(
        0.945,
        0.035,
        f"{HOME_NAME.upper()} · {AWAY_NAME.upper()}",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return save(fig, "34_player_sequence_leaders.png")


def _momentum_rolling(events, column, mask, window=8.0, step=0.25):
    """A triangular-weighted rolling total per side of whatever ``column`` measures.

    The board this replaced binned into fixed five-minute blocks. Two shots
    forty seconds apart landed in different bars whenever a block boundary fell
    between them, and every event inside a block counted the same wherever it
    sat, which is what made the page a row of plateaus rather than a shape.

    The window slides instead, and the weight falls off towards its edges, so
    every point is the same length of football measured from where it actually
    happened.
    """
    elapsed = elapsed_match_seconds(events) / 60.0
    frame = events.assign(elapsed_min=elapsed)[mask].copy()
    frame[column] = pd.to_numeric(frame.get(column), errors="coerce").fillna(0.0)
    frame = frame.dropna(subset=["elapsed_min"])
    last = float(elapsed.max()) if len(elapsed) else 90.0
    if not np.isfinite(last) or last <= 0:
        last = 90.0
    grid = np.arange(0.0, last + step, step)
    series = {}
    for team_id in (HOME_ID, AWAY_ID):
        side = frame[frame["team_id"].eq(team_id)]
        totals = np.zeros_like(grid)
        for minute, value in zip(side["elapsed_min"].to_numpy(), side[column].to_numpy()):
            totals += np.clip(1.0 - np.abs(grid - minute) / (window / 2.0), 0, None) * float(value)
        series[team_id] = totals
    return grid, series[HOME_ID], series[AWAY_ID], last


def _momentum_spells(grid, signal, last, floor=8.0):
    """The passages the match divided into, as ``[start, end, sign]``.

    Two mistakes are worth recording, because both produced something that
    looked plausible.

    Folding every run shorter than ``floor`` into the one before it, in a
    single left-to-right pass, collapses the whole match: the run after the one
    just absorbed now matches its neighbour's sign, so it merges too, and the
    cascade reaches the end. The output was one block covering the fixture. The
    shortest run is absorbed first here, into whichever neighbour is longer,
    and same-sign neighbours are coalesced after each step.

    Segmenting on the sign of the lead is the other one. One side's threat sat
    above the other's for ninety-eight per cent of the fixture this was built
    on, which is true and tells a reader nothing. The caller passes the share
    measured against its own match average instead, so the boundaries fall
    where the balance turned rather than where the lead did.
    """
    sign = np.sign(np.where(np.abs(signal) < 1e-4, 0, signal))
    runs, start, current = [], 0, sign[0]
    for i in range(1, len(sign)):
        if sign[i] != current:
            runs.append([grid[start], grid[i], current])
            start, current = i, sign[i]
    runs.append([grid[start], last, current])

    def coalesce(items):
        out = []
        for run in items:
            if out and out[-1][2] == run[2]:
                out[-1][1] = run[1]
            else:
                out.append(list(run))
        return out

    runs = coalesce(runs)
    while len(runs) > 1:
        lengths = [hi - lo for lo, hi, _ in runs]
        shortest = int(np.argmin(lengths))
        if lengths[shortest] >= floor:
            break
        before = lengths[shortest - 1] if shortest > 0 else -1.0
        after = lengths[shortest + 1] if shortest + 1 < len(runs) else -1.0
        into = shortest - 1 if before >= after else shortest + 1
        runs[into][0] = min(runs[into][0], runs[shortest][0])
        runs[into][1] = max(runs[into][1], runs[shortest][1])
        runs.pop(shortest)
        runs = coalesce(runs)
    return runs


def momentum(events):
    """Who was on top, minute to minute, and the spells the match divided into.

    The window slides rather than binning, so the page is a shape and not a row of
    blocks whose edges were decided by the clock. It reads threat rather than shots: a
    side can pin the other in its own box for ten minutes and not get a shot away. Each
    side keeps its own area, because ten minutes in which nothing happened and ten in
    which both traded chances both come out near zero once one is taken from the other.

    The strip underneath names the passages and prices them in chances, each split by
    the share of threat inside it.
    """
    rb = report_board
    # A shootout is not play: its kicks stretched the clock past the final whistle.
    events = events[
        ~as_bool(events.get("is_penalty_shootout", pd.Series(False, index=events.index)))
    ].reset_index(drop=True)
    elapsed, order, half_time, ahead_by = _match_clock(events)

    def match_minute(at, opening=False) -> int:
        # A spell that opens on a restart takes the new period's clock; one that closes on it, the old.
        begun = [s for start, s in ahead_by.values() if at > start or (opening and at == start)]
        return int(round(at - (begun[-1] if begun else 0.0)))

    work = events.assign(elapsed_min=elapsed, _period_ord=order)
    threat = pd.to_numeric(work.get("xT"), errors="coerce").fillna(0.0)
    grid, home, away, last = _momentum_rolling(events, "xT", threat > 0)
    colours = {HOME_ID: _team_mark_color(HOME_ID), AWAY_ID: _team_mark_color(AWAY_ID)}
    made = {team: float(threat[(threat > 0) & work["team_id"].eq(team)].sum()) for team in colours}
    both = sum(made.values())
    ahead = max(made, key=made.get)
    share_ahead = round(100 * made[ahead] / both) if both else 0
    if not both:
        title = "No danger on record"
    elif share_ahead == 50:
        title = "The danger was shared evenly"
    else:
        title = f"{TEAM_NAME[ahead]} made {share_ahead}% of the danger"
    fig, y = rb.open_page(
        "Momentum",
        title,
        "How much danger each side was making, minute by minute. The bigger the shape, the more danger.",
        "Danger (xT): how much completed passes raised the chance of a goal, over a rolling eight minutes; the spells are cut from sixteen.",
    )
    y = _sides_key(
        fig,
        y - 0.006,
        [
            (colours[HOME_ID], f"{HOME_NAME}, above the line"),
            (colours[AWAY_ID], f"{AWAY_NAME}, below the line"),
        ],
    )
    key = rb.inches(fig, [rb.LEFT, y - 0.092, 0.27, 0.088])
    rb.disc(key, 0.10, 0.20, 0.09, rb.SOFT, rb.INK, 2.0)
    key.text(0.384, 0.20, "Goal", color=rb.SOFT, fontsize=12.5, va="center")
    for x, marker in ((0.05, "v"), (0.17, "^")):
        key.scatter([x], [0.60], marker=marker, s=46, color=rb.SOFT, lw=0)
    key.text(0.384, 0.60, "Substitution", color=rb.SOFT, fontsize=12.5, va="center")
    if not len(grid) or not both:
        fig.text(0.65, 0.5, "No recorded movement", color=rb.SOFT, fontsize=16, ha="center")
        return save(fig, "35_match_momentum.png")

    # ── the shape. Units are tenths of an inch, so marks stay round ─────────
    rect = [0.340, 0.330, 0.640, 0.620]
    wide, tall = rect[2] * rb.SIZE[0] * 10, rect[3] * rb.SIZE[1] * 10
    ax = fig.add_axes(rect)
    ax.set_xlim(0, wide)
    ax.set_ylim(-tall / 2, tall / 2)
    ax.axis("off")
    room = tall / 2 - 6.0
    top = max(float(home.max()), float(away.max()), 1e-6)

    def across(minute):
        return np.asarray(minute, dtype=float) / last * wide

    xs, up, down = across(grid), home / top * room, -away / top * room
    for heights, team in ((up, HOME_ID), (down, AWAY_ID)):
        ax.fill_between(xs, 0, heights, color=colours[team], lw=0, zorder=3)
    ax.plot([0, wide], [0, 0], color=rb.PAGE, lw=2.4, zorder=4)
    if half_time < last:
        ht = float(across(half_time))
        ax.plot([ht] * 2, [-tall / 2, tall / 2], color=rb.SOFT, lw=1.2, ls=(0, (4, 4)))
        ax.text(
            ht - 0.7,
            tall / 2 - 0.2,
            "HT",
            color=rb.SOFT,
            fontsize=12,
            ha="right",
            va="top",
        )

    is_goal = as_bool(work.get("is_goal", pd.Series(False, index=work.index)))
    own = as_bool(work.get("is_own_goal", pd.Series(False, index=work.index)))
    goals = work[is_goal].dropna(subset=["minute", "elapsed_min"])
    discs, named, taken = [], [], []
    for row in goals.itertuples():
        side = row.team_id
        gift = bool(own.loc[row.Index])
        if gift:
            side = AWAY_ID if side == HOME_ID else HOME_ID
        x = float(across(row.elapsed_min))
        y_ = float(np.interp(x, xs, up if side == HOME_ID else down))
        rb.disc(ax, x, y_, 0.95, colours[side], rb.INK, 2.4, zorder=7)
        discs.append((x, y_, 0.95))
        text = _name_at(row.player, row.minute) + (" (own goal)" if gift else "")
        named.append((side, ((x, y_, 0.95), text)))
    # A name keeps off the coloured shapes: points inside them count as circles of no size.
    for heights in (up, down):
        for x, h in list(zip(xs, heights))[::3]:
            discs += [(x, v, 0.0) for v in np.arange(0, h, 1.2 if h > 0 else -1.2)] + [(x, h, 0.0)]

    # Sendings-off and substitutions on the same clock: a surge after a red card or a
    # double change is the first thing a reader asks about.
    kinds = work.get("type", pd.Series("", index=work.index)).astype(str)
    marks = work.get("qualifier_names", pd.Series("", index=work.index)).astype(str)
    subs = work[kinds.eq("SubstitutionOn")].dropna(subset=["minute", "elapsed_min"])
    for (_, _, team), group in subs.groupby(["_period_ord", "minute", "team_id"]):
        sign = 1 if team == HOME_ID else -1
        x, y_ = float(across(group["elapsed_min"].iloc[0])), sign * (tall / 2 - 1.2)
        ax.scatter(
            [x],
            [y_],
            marker="v" if sign > 0 else "^",
            s=60,
            color=colours.get(team),
            lw=0,
            zorder=8,
        )
        taken.append((x - 1.2, y_ - 1.2, x + 1.2, y_ + 1.2))
        if len(group) > 1:
            ax.text(
                x + 1.1,
                y_,
                f"×{len(group)}",
                color=rb.SOFT,
                fontsize=11,
                va="center",
                zorder=8,
            )
            taken.append((x, y_ - 1.2, x + 4.0, y_ + 1.2))
    reds = work[
        kinds.eq("Card")
        & (marks.str.contains("SecondYellow") | marks.str.contains(r"['\"]Red['\"]", regex=True))
    ].dropna(subset=["elapsed_min"])
    for row in reds.itertuples():
        x, sign = float(across(row.elapsed_min)), 1 if row.team_id == HOME_ID else -1
        ax.plot(
            [x, x],
            [0, sign * tall / 2],
            color="#EF4444",
            lw=1.8,
            ls=(0, (4, 3)),
            zorder=6,
        )
        text = f"{_name_at(row.player, None) or 'Player'} sent off"
        long = rb.text_width(fig, text, fontsize=12, fontweight="bold") * rb.SIZE[0] * 10
        left_of = x + 0.8 + long > wide
        y_ = sign * (tall / 2 - 4.0)
        ax.text(
            x - 0.8 if left_of else x + 0.8,
            y_,
            text,
            color=rb.INK,
            fontsize=12,
            fontweight="bold",
            ha="right" if left_of else "left",
            va="center",
            zorder=9,
            path_effects=rb.halo(3.5),
        )
        x0 = x - 0.8 - long if left_of else x + 0.8
        taken.append((x0, y_ - 1.1, x0 + long, y_ + 1.1))
    if half_time < last:
        taken.append((ht - 3.6, tall / 2 - 2.2, ht, tall / 2))
    # Each name stays on its own side of the line.
    for team, low, high in (
        (HOME_ID, 0.4, tall / 2 - 0.2),
        (AWAY_ID, -tall / 2 + 0.2, -0.4),
    ):
        mine = [item for side, item in named if side == team]
        _name_marks(fig, ax, 0.1, mine, discs, (0.2, low, wide - 0.2, high), taken, 13, 20.0)

    _clock_axis(fig, rect[0], 0.290, rect[2], last, ahead_by)

    # ── spells, cut from a wider window: a lead that flips every ninety seconds
    # is not a passage of play ──────────────────────────────────────────────
    _, slow_home, slow_away, _ = _momentum_rolling(events, "xT", threat > 0, window=16.0)
    pair = slow_home + slow_away
    share = np.divide(slow_home, pair, out=np.full_like(slow_home, 0.5), where=pair > 0)
    runs = _momentum_spells(grid, share - float(share.mean()), last)
    shots = work[as_bool(work.get("is_shot", pd.Series(False, index=work.index))) & ~own]
    xg = pd.to_numeric(shots.get("xG"), errors="coerce").fillna(0.0)
    rb.heading(fig, rect[0], 0.222, "The match in spells")
    fig.text(
        rect[0] + rect[2],
        0.222,
        "each block is split by who made the danger; under it, the xG of both sides",
        color=rb.SOFT,
        fontsize=11.5,
        ha="right",
        va="center",
    )
    band = fig.add_axes([rect[0], 0.060, rect[2], 0.140])
    band.set_xlim(0, last)
    band.set_ylim(0, 1)
    band.axis("off")
    for lo, hi, _sign in runs:
        window = (grid >= lo) & (grid < hi)
        parts = float(slow_home[window].sum()), float(slow_away[window].sum())
        held = parts[0] / sum(parts) if sum(parts) else 0.5
        inside = shots["elapsed_min"].between(lo, hi, inclusive="left" if hi < last else "both")
        worth = [float(xg[inside & shots["team_id"].eq(team)].sum()) for team in colours]
        block = max(hi - lo - 0.25, 0.01)
        band.add_patch(Rectangle((lo, 0.62), block * held, 0.38, color=colours[HOME_ID], lw=0))
        band.add_patch(
            Rectangle(
                (lo + block * held, 0.62),
                block * (1 - held),
                0.38,
                color=colours[AWAY_ID],
                lw=0,
            )
        )
        ends = [match_minute(lo, opening=True), match_minute(hi)]
        cell = block / last * rect[2]
        for text, at, size, ink, weight in (
            (f"{ends[0]}–{ends[1]}′", 0.40, 12.5, rb.INK, "bold"),
            (f"{worth[0]:.2f} – {worth[1]:.2f}", 0.12, 11.5, rb.SOFT, "normal"),
        ):
            band.text(
                lo + block / 2,
                at,
                text,
                color=ink,
                fontsize=rb.fit(fig, text, size, cell, fontweight=weight),
                fontweight=weight,
                ha="center",
                va="center",
            )
    return save(fig, "35_match_momentum.png")


NOTE_STRUCK_AS_DESERVED = "struck as well as" + chr(10) + "the chance was worth"


def finishing_quality(events):
    """What the chances were worth, what the strikes were worth, and what went in.

    Post-shot xG prices an attempt again once its placement is known, so the step from xG to
    it is how well the ball was struck, and the step from it to goals is what the keepers did.
    An attempt off target has no placement to price and is worth nothing there: a side that
    misses the target has already spent the chance.
    """
    rb = report_board
    shots = events[as_bool(events.get("is_shot"))].copy()
    for flag in ("is_penalty_shootout", "is_own_goal"):
        shots = shots[~as_bool(shots.get(flag, pd.Series(False, index=shots.index)))]
    shots["_psxg"] = (
        pd.to_numeric(post_shot_xg(events), errors="coerce").reindex(shots.index).fillna(0.0)
        if len(shots)
        else 0.0
    )
    shots["xG"] = pd.to_numeric(shots["xG"], errors="coerce").fillna(0).clip(lower=0)
    framed = shots["shot_whoscored_type"].astype(str).isin(["Goal", "SavedShot"])
    scored = as_bool(shots.get("is_goal", pd.Series(False, index=shots.index)))

    def stages(team):
        own = shots["team_id"].eq(team)
        return [
            float(shots.loc[own, "xG"].sum()),
            float(shots.loc[own & framed, "xG"].sum()),
            float(shots.loc[own & framed, "_psxg"].sum()),
            float((own & scored).sum()),
        ]

    found = {team: stages(team) for team in (HOME_ID, AWAY_ID)}
    # The side whose goals were furthest from what its chances were worth.
    told = max(found, key=lambda team: abs(found[team][3] - found[team][0]))
    goals, worth = int(found[told][3]), found[told][0]
    title = (
        f"{TEAM_NAME[told]} scored {goals or 'none'} from chances worth {worth:.2f}"
        if len(shots)
        else "No shots"
    )
    published = (
        int(pd.to_numeric(shots.loc[framed, "xgot_reference"], errors="coerce").notna().sum())
        if "xgot_reference" in shots
        else 0
    )
    source = (
        "published values, which know how hard the ball was hit and where the keeper stood."
        if framed.any() and published == int(framed.sum())
        else f"published values for {published} of {int(framed.sum())} shots on target, an estimate from where the ball went for the rest."
        if published
        else "an estimate from where the ball went; it does not know the pace of the shot."
    )
    fig, y = rb.open_page(
        "Finishing",
        title,
        "What the chances were worth before the shot, and again once we know where the ball was heading.",
        f"Value once struck (post-shot xG): {source} Own goals are left out.",
    )

    def verdict(team):
        gap = found[team][2] - found[team][0]
        return "as well as" if abs(gap) < 0.15 else "better than" if gap > 0 else "worse than"

    y = _sides_key(
        fig,
        y - 0.006,
        [(_team_mark_color(HOME_ID), HOME_NAME), (_team_mark_color(AWAY_ID), AWAY_NAME)],
    )
    for team in found:
        if not shots["team_id"].eq(team).any():
            continue
        text = f"{TEAM_NAME[team]} struck the ball {verdict(team)} the chances were worth."
        for line in rb.wrap(fig, text, rb.PANEL_RIGHT - rb.LEFT, fontsize=13):
            fig.text(rb.LEFT, y - 0.024, line, color=rb.INK, fontsize=13, va="center")
            y -= 0.030
        y -= 0.014

    left, wide = 0.345, 0.265
    rb.heading(fig, left, 0.942, "From chance to goal")
    ax = rb.inches(fig, [left, 0.055, wide, 0.855])
    most = max([v for side in found.values() for v in side] + [0.5])
    reach, step = wide * rb.SIZE[0] - 0.75, 0.855 * rb.SIZE[1] / 4
    labels = (
        ("Chances created", "xG of every shot"),
        ("Shots on target", "xG of those shots only"),
        ("Value once struck", "post-shot xG"),
        ("Goals", ""),
    )
    for i, (label, small) in enumerate(labels):
        top = i * step
        ax.text(0, top + 0.18, label, color=rb.INK, fontsize=15, fontweight="bold", va="center")
        if small:
            ax.text(0, top + 0.44, small, color=rb.SOFT, fontsize=11.5, va="center")
        for k, team in enumerate(found):
            value, at = found[team][i], top + 0.66 + 0.44 * k
            ax.add_patch(
                Rectangle((0, at), reach * value / most, 0.34, color=_team_mark_color(team), lw=0)
            )
            ax.text(
                reach * value / most + 0.10,
                at + 0.17,
                f"{value:.2f}" if i < 3 else f"{value:.0f}",
                color=rb.INK,
                fontsize=14.5,
                fontweight="bold",
                va="center",
            )

    x0, x1 = 0.665, 0.970
    rb.heading(fig, x0, 0.942, "Every shot on target")
    rows = shots[framed].sort_values("_psxg", ascending=False, kind="stable")
    if rows.empty:
        fig.text(x0, 0.880, "None", color=rb.SOFT, fontsize=14, va="center")
        return save(fig, "44_finishing_quality.png")
    size = 13 if len(rows) <= 14 else 11 if len(rows) <= 20 else 9
    texts = [_name_at(r.player, r.minute) for r in rows.itertuples()]
    margin = max(rb.text_width(fig, t, fontsize=size, fontweight="bold") for t in texts) + 0.022
    ax = rb.inches(fig, [x0, 0.055, x1 - x0, 0.860])
    base_x, span = margin * rb.SIZE[0], (x1 - x0 - margin) * rb.SIZE[0] - 0.16
    top_value = max(float(rows["xG"].max()), float(rows["_psxg"].max()), 0.4)
    step = min(0.860 * rb.SIZE[1] / len(rows), 0.62)
    radius = min(0.105, step * 0.30)
    ax.plot([base_x, base_x], [0, step * len(rows)], color=rb.LINE, lw=1)
    for i, (row, text) in enumerate(zip(rows.itertuples(), texts)):
        at, goal = (i + 0.5) * step, bool(scored.loc[row.Index])
        colour = _team_mark_color(int(row.team_id))
        ax.text(
            0,
            at,
            text,
            color=rb.INK if goal else rb.SOFT,
            fontsize=size,
            fontweight="bold" if goal else "normal",
            va="center",
        )
        a, b = (
            base_x + span * float(rows[column].iloc[i]) / top_value for column in ("xG", "_psxg")
        )
        ax.plot([a, b], [at, at], color=colour, lw=2.6, zorder=3)
        rb.disc(ax, a, at, radius * 0.8, rb.PAGE, colour, 1.8, zorder=4)
        rb.disc(
            ax,
            b,
            at,
            radius * (1.25 if goal else 1),
            colour,
            rb.INK if goal else colour,
            2.4 if goal else 1,
            zorder=5,
        )
    said = "Open circle: xG.  Filled: once struck.  Bold name: a goal."
    fig.text(x0, 0.033, said, color=rb.SOFT, fontsize=rb.fit(fig, said, 11.5, x1 - x0), va="center")
    return save(fig, "44_finishing_quality.png")


def pass_sonar(events):
    """Which way each side passed, how far, and how often it came off.

    ``pass_angle`` and ``pass_length`` arrive on every pass in the feed and
    nothing in the package read them. A pass network says who connected to
    whom and a progression map says which passes went forward, but neither
    answers the first question asked of a build-up: what shape was it. A side
    that plays 40-metre diagonals and one that plays 8-metre triangles can
    produce the same network.

    One wedge per direction. Its length is the median pass in that direction,
    so a long wedge is a long ball rather than a frequent one; its opacity is
    the completion rate, so a pale wedge is a direction that did not come off;
    and the count sits outside it, because volume is the one thing the wedge
    geometry cannot also carry without becoming unreadable.

    The median rather than the mean: one goal-kick hoofed clear drags a mean
    into claiming the whole direction was long.
    """
    BINS = 16
    edges = np.linspace(0, 2 * np.pi, BINS + 1)
    width = edges[1] - edges[0]
    centres = edges[:-1] + width / 2

    passes = events[as_bool(events.get("is_pass"))].copy()
    passes["pass_angle"] = pd.to_numeric(passes.get("pass_angle"), errors="coerce")
    passes["pass_length"] = pd.to_numeric(passes.get("pass_length"), errors="coerce")
    passes = passes.dropna(subset=["pass_angle", "pass_length"])
    completed = (
        passes.get("outcome", pd.Series("", index=passes.index))
        .astype(str)
        .str.lower()
        .eq("successful")
    )
    passes["_ok"] = completed

    # The scale ends just past the longest wedge, which is a median: set at the
    # 92nd percentile of single passes it ran to 34 m while no wedge passed 23,
    # and a third of each sonar was empty rings.
    if passes.empty:
        reach = 30.0
    else:
        sector = np.clip(
            np.searchsorted(edges, np.mod(passes["pass_angle"].to_numpy(), 2 * np.pi), side="right")
            - 1,
            0,
            BINS - 1,
        )
        medians = passes.groupby([passes["team_id"].to_numpy(), sector])["pass_length"].median()
        reach = float(medians.max()) * 1.18
    reach = max(reach, 12.0)

    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    base.amoled_header(
        fig,
        "Passing Sonar",
        "Direction, distance and completion of every recorded pass · attacking direction is to the right",
    )

    for column, (team_id, team_name, colour) in enumerate(
        [(HOME_ID, HOME_NAME, HOME), (AWAY_ID, AWAY_NAME, AWAY)]
    ):
        own = passes[passes["team_id"].eq(team_id)]
        ax = fig.add_axes([0.08 + column * 0.47, 0.19, 0.34, 0.49], projection="polar")
        ax.set_facecolor(BG)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_ylim(0, reach)
        ax.set_yticks([reach / 3, 2 * reach / 3, reach])
        ax.set_yticklabels(
            [f"{reach / 3:.0f}m", f"{2 * reach / 3:.0f}m", f"{reach:.0f}m"],
            color=MUTED,
            fontsize=7.5,
        )
        # The distance ticks default to the forward axis, which is where the
        # longest wedges are, so the metre labels sat on top of them.
        ax.set_rlabel_position(112)
        ax.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False))
        ax.set_xticklabels(
            ["FORWARD", "", "LEFT", "", "BACK", "", "RIGHT", ""],
            color=MUTED,
            fontsize=8,
            fontweight="bold",
        )
        ax.grid(color=GRID, lw=0.6, alpha=0.8)
        ax.spines["polar"].set_color(GRID)
        # Direction names stand clear of the outer ring: the forward wedge is
        # often the longest and ran straight under its own "FORWARD" label. The
        # distance labels get a halo so a wedge behind one does not swallow it.
        ax.tick_params(axis="x", pad=16)
        for tick in ax.get_yticklabels():
            tick.set_path_effects([path_effects.withStroke(linewidth=3, foreground=BG)])

        binned = pd.cut(
            own["pass_angle"] % (2 * np.pi), bins=edges, labels=False, include_lowest=True
        )
        for index in range(BINS):
            slice_rows = own[binned.eq(index)]
            if slice_rows.empty:
                continue
            median_length = float(slice_rows["pass_length"].median())
            rate = float(slice_rows["_ok"].mean())
            # Opacity carries completion. The floor keeps a direction that was
            # tried and always lost from disappearing, which would read as a
            # direction nobody tried.
            ax.bar(
                centres[index],
                min(median_length, reach),
                width=width * 0.88,
                bottom=0,
                color=colour,
                alpha=0.25 + 0.65 * rate,
                edgecolor=BG,
                linewidth=0.8,
                zorder=3,
            )
            if len(slice_rows) >= max(3, len(own) * 0.03):
                ax.text(
                    centres[index],
                    min(median_length, reach) + reach * 0.07,
                    str(len(slice_rows)),
                    color=TEXT,
                    fontsize=7.5,
                    ha="center",
                    va="center",
                    fontweight="bold",
                )

        forward = own[(own["pass_angle"] < np.pi / 2) | (own["pass_angle"] > 3 * np.pi / 2)]
        share = 100 * len(forward) / max(len(own), 1)
        # Clear of the polar frame's own direction labels, which are drawn
        # outside the axes box and were landing on this subtitle.
        fig.text(
            0.08 + column * 0.47 + 0.17,
            0.795,
            team_name.upper(),
            color=colour,
            fontsize=15,
            fontweight="bold",
            ha="center",
        )
        fig.text(
            0.08 + column * 0.47 + 0.17,
            0.772,
            f"{len(own)} passes · {share:.0f}% forward · "
            f"median {own['pass_length'].median():.0f} m · "
            f"{100 * own['_ok'].mean():.0f}% completed",
            color=MUTED,
            fontsize=9,
            ha="center",
        )

    fig.text(
        0.5,
        0.088,
        "Wedge length = median pass distance in that direction · "
        "opacity = completion rate · figure outside the wedge = passes attempted",
        color=MUTED,
        fontsize=9,
        ha="center",
    )
    fig.text(
        0.5,
        0.062,
        "Direction is the recorded pass angle, not the player's body orientation. "
        "A short wedge is a short pass, not a rare one.",
        color=NEUTRAL,
        fontsize=8.5,
        ha="center",
    )
    fig.text(
        0.945,
        0.035,
        "FULL VISUAL REDESIGN · REAL MATCH DATA",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return save(fig, "43_pass_sonar.png")


def set_pieces(events):
    """Where each side's shots came from, and what the dead ball was worth."""
    rb = report_board
    names = [
        ("open_play", "Open play"),
        ("corner", "Corners"),
        ("free_kick", "Free kicks"),
        ("throw_in", "Throw-ins"),
        ("penalty", "Penalties"),
    ]
    data = {team: set_piece_breakdown(events, team) for team in (HOME_ID, AWAY_ID)}
    # A source neither side shot from is an empty row twice over.
    sources = [
        (key, label) for key, label in names if any(side[key]["shots"] for side in data.values())
    ] or names[:1]
    goals = sum(side[key]["goals"] for side in data.values() for key, _ in names)
    # A throw is a restart, not a dead ball: the defence is not set and nothing is rehearsed.
    # Its row stays, but it is no part of the claim in the title.
    dead = sum(side[key]["goals"] for side in data.values() for key in DEAD_BALL_SITUATIONS)
    if not goals:
        title = "No goals from any source"
    elif not dead:
        title = "No goal came from a corner or free kick"
    else:
        title = f"{dead} of {goals} goals came from a corner or free kick"
    fig, y = rb.open_page(
        "Set pieces",
        title,
        "Every shot, by how the attack it ended began. The bars count shots.",
        "Own goals are not shots, so they are not counted here.",
    )
    shares = []
    for team, side in data.items():
        total = sum(side[key]["xG"] for key, _ in names)
        worth = sum(side[key]["xG"] for key in DEAD_BALL_SITUATIONS)
        if total:
            shares.append((f"{100 * worth / total:.0f}%", f"of {TEAM_NAME[team]}'s xG from both"))
    if shares:
        y = rb.figures(fig, y, shares)
        rows = "Corners and free kicks together."
        fig.text(rb.LEFT, y - 0.012, rows, color=rb.SOFT, fontsize=12.5, va="center")

    left, middle, wide = 0.345, 0.660, 0.630
    for team, at in ((HOME_ID, left), (AWAY_ID, middle + 0.054)):
        _team_heading(fig, at, 0.936, team, 0.220)
    most = max(side[key]["shots"] for side in data.values() for key, _ in sources) or 1
    step = min(0.80 / len(sources), 0.200)
    ax = rb.inches(fig, [left, 0.055, wide, 0.820])
    centre, half_gap = (middle - left) * rb.SIZE[0], 0.84
    reach = centre - half_gap - 0.45
    for i, (key, label) in enumerate(sources):
        at = (i + 0.5) * step * rb.SIZE[1]
        ax.text(centre, at, label, color=rb.INK, fontsize=15, ha="center", va="center")
        for team, way in ((HOME_ID, -1), (AWAY_ID, 1)):
            found, edge = data[team][key], centre + way * half_gap
            count = found["shots"]
            align = "left" if way > 0 else "right"
            if not count:
                ax.text(edge, at, "none", color=rb.DIM, fontsize=13, ha=align, va="center")
                continue
            long = reach * count / most
            ax.add_patch(
                Rectangle(
                    (edge + min(0, way * long), at - 0.24),
                    long,
                    0.48,
                    color=_team_mark_color(team),
                    lw=0,
                )
            )
            ax.text(
                edge + way * (long + 0.10),
                at,
                str(count),
                color=rb.INK,
                fontsize=17,
                fontweight="bold",
                ha=align,
                va="center",
            )
            said = f"{found['xG']:.2f} xG"
            if found["goals"]:
                said += f"  ·  {found['goals']} goal{'' if found['goals'] == 1 else 's'}"
            ax.text(edge, at + 0.43, said, color=rb.SOFT, fontsize=12.5, ha=align, va="center")
    return save(fig, "36_set_pieces.png")


def turnovers(events, team_id, number):
    """Where a team lost the ball, and which losses the opponent punished."""
    frame = turnover_events(events, team_id)
    fig, pitch, side = pitch_axes(
        f"Ball Losses \u00b7 {TEAM_NAME[team_id]}",
        "Every possession lost \u00b7 filled marks were punished with a shot inside 15 seconds",
    )
    draw_long_pitch(pitch)
    team_mark = _team_mark_color(team_id)

    if not frame.empty:
        safe = frame[~frame["punished"]]
        punished = frame[frame["punished"]]
        if not safe.empty:
            px, py = attack_xy(safe["x"], safe["y"])
            pitch.scatter(
                px,
                py,
                s=34,
                marker="o",
                facecolors="none",
                edgecolors=team_mark,
                linewidths=0.9,
                alpha=0.55,
                zorder=4,
            )
        if not punished.empty:
            px, py = attack_xy(punished["x"], punished["y"])
            pitch.scatter(
                px,
                py,
                s=70 + punished["conceded_xG"].to_numpy() * 900,
                marker="o",
                facecolors=SHOT_GOAL,
                edgecolors=BG,
                linewidths=0.9,
                alpha=0.95,
                zorder=6,
            )

    total = len(frame)
    punished_count = int(frame["punished"].sum()) if not frame.empty else 0
    conceded = float(frame["conceded_xG"].sum()) if not frame.empty else 0.0
    own_half = int((frame["x"] < 50).sum()) if not frame.empty else 0
    side_title(side, "LOSS PROFILE")
    side_kpis(
        side,
        [
            ("Possessions lost", f"{total}"),
            ("Punished", f"{punished_count}"),
            ("Punish rate", f"{100 * punished_count / max(total, 1):.0f}%"),
            ("xG conceded from losses", f"{conceded:.2f}"),
            ("Lost in own half", f"{own_half}"),
        ],
    )
    return save(fig, f"{number:02d}_ball_losses_{_team_slug(team_id)}.png")


def _smoothed(frame, column, window=3):
    """Rolling median of a five-minute series, centred, with short ends kept.

    A five-minute window holds a handful of defensive actions, so the mean of
    their x swings ten metres on one clearance. Plotted raw, both teams became
    zigzags of equal amplitude and the eye could not separate the trend from
    the sampling. The median rather than the mean because the thing being
    smoothed away is exactly the single long clearance.
    """
    if frame.empty:
        return frame
    out = frame.copy()
    out["_smooth"] = out[column].rolling(window, center=True, min_periods=1).median()
    return out


def shape_over_time(events):
    """How high each side defended and how stretched it was, and when either changed.

    The lines are a rolling median of three five-minute windows, because one long clearance
    moves a single window by ten metres; the windows themselves stay on the page as dots. The
    band between the lines takes the colour of whichever side is above.
    """
    from football_analysis.metrics.match_metrics import DEFENSIVE_ACTION_TYPES

    rb = report_board
    metres = PITCH_LENGTH / 100
    colours = {HOME_ID: _team_mark_color(HOME_ID), AWAY_ID: _team_mark_color(AWAY_ID)}
    panels = [
        ("How high they defended", defensive_line_height, "height", "metres from their own goal"),
        ("How stretched they were", team_compactness, "vertical_spread", "metres"),
    ]
    data = {
        column: {team: _smoothed(source(events, team), column) for team in colours}
        for _, source, column, _ in panels
    }
    own = events[events["type"].astype(str).isin(DEFENSIVE_ACTION_TYPES)]
    mean = {
        team: float(pd.to_numeric(own.loc[own["team_id"].eq(team), "x"], errors="coerce").mean())
        * metres
        for team in colours
    }
    known = [team for team in colours if mean[team] == mean[team]]
    if len(known) < 2:
        title = "Too little on record"
    elif round(mean[HOME_ID]) == round(mean[AWAY_ID]):
        title = "Both sides defended at the same height"
    else:
        title = f"{TEAM_NAME[max(known, key=mean.get)]} defended higher up the pitch"
    fig, y = rb.open_page(
        "Shape through the match",
        title,
        "Above: where each side made its defensive actions. Below: how far up and down the pitch its touches were spread.",
        "Stretched: the length of pitch that holds the middle half of a side's touches. "
        "Line: median of three five-minute windows; dots: each window.",
    )
    y = rb.figures(
        fig,
        y,
        [(f"{mean[team]:.0f} m", f"{TEAM_NAME[team]}, on average") for team in known]
        or [("–", "")],
    )
    _sides_key(fig, y - 0.004, [(colours[team], TEAM_NAME[team]) for team in colours])

    last = max(
        [float(f["window_start"].max()) for side in data.values() for f in side.values() if len(f)]
        or [85.0]
    )
    for k, (name, _, column, unit) in enumerate(panels):
        rect = [0.375, 0.545 - k * 0.455, 0.595, 0.345]
        rb.heading(fig, 0.345, rect[1] + rect[3] + 0.040, name)
        wide = rb.text_width(fig, name.upper(), fontsize=11.5, fontweight="bold")
        fig.text(
            0.345 + wide + 0.010,
            rect[1] + rect[3] + 0.040,
            unit,
            color=rb.SOFT,
            fontsize=11.5,
            va="center",
        )
        ax = fig.add_axes(rect)
        ax.set_facecolor("none")
        for spine in ax.spines.values():
            spine.set_visible(False)
        lines, seen = {}, []
        for team, frame in data[column].items():
            if frame.empty:
                continue
            at = frame["window_start"] + 2.5
            raw, smooth = frame[column] * metres, frame["_smooth"] * metres
            seen += list(raw) + list(smooth)
            ax.scatter(at, raw, s=26, color=colours[team], alpha=0.40, lw=0, zorder=2)
            ax.plot(at, smooth, color=colours[team], lw=3.6, solid_capstyle="round", zorder=4)
            lines[team] = pd.Series(smooth.to_numpy(), index=at.to_numpy())
        if len(lines) == 2:
            # Every window either side has: on the shared ones alone a gap in one line cut
            # straight through the other's curve.
            every = sorted(set(lines[HOME_ID].index) | set(lines[AWAY_ID].index))
            h, a = (
                lines[t].reindex(every).interpolate(method="index", limit_direction="both")
                for t in (HOME_ID, AWAY_ID)
            )
            for team, above in ((HOME_ID, h >= a), (AWAY_ID, h < a)):
                ax.fill_between(
                    every,
                    h,
                    a,
                    where=above,
                    interpolate=True,
                    color=colours[team],
                    alpha=0.20,
                    lw=0,
                )
        seen = [v for v in seen if v == v]
        low, high = (min(seen), max(seen)) if seen else (0, 60)
        if column == "height":
            low = min(low, PITCH_LENGTH / 2 - 3)
            high = max(high, PITCH_LENGTH / 2 + 3)
            ax.axhline(PITCH_LENGTH / 2, color=rb.SOFT, lw=1.0, ls=(0, (2, 3)), zorder=1)
            ax.text(
                1.0,
                PITCH_LENGTH / 2,
                "halfway line",
                transform=ax.get_yaxis_transform(),
                color=rb.SOFT,
                fontsize=11,
                ha="right",
                va="bottom",
                path_effects=rb.halo(3),
                zorder=6,
            )
        ax.set_ylim(max(low - 4, 0), high + 4)
        ax.set_xlim(0, last + 5)
        if last + 5 > 45:
            ax.axvline(45, color=rb.LINE, lw=1.2, ls=(0, (4, 4)), zorder=1)
            ax.text(
                45,
                1.01,
                "HT",
                transform=ax.get_xaxis_transform(),
                color=rb.SOFT,
                fontsize=11.5,
                ha="center",
                va="bottom",
            )
        ticks = [t for t in range(0, 121, 15) if t <= last + 5]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}′" for t in ticks])
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4, integer=True))
        ax.tick_params(length=0, labelsize=12, colors=rb.SOFT, pad=7)
        ax.grid(axis="y", color=rb.LINE, lw=0.8, alpha=0.40, zorder=0)
        ax.set_axisbelow(True)
    return save(fig, "39_defensive_shape.png")


def win_probability_curve(events):
    """How the result hardened: the same goal is worth more the later it lands."""
    frame = win_probability(events, HOME_ID, AWAY_ID, window=5)
    fig, ax = base.page(
        "Win Probability",
        "Modelled from the scoreline, the time still to play and each side's xG rate \u00b7 a heuristic, not a market price",
    )
    base.clean_ax(ax)
    if frame.empty:
        ax.text(0.5, 0.5, "No live events", color=MUTED, ha="center", va="center")
        return save(fig, "40_win_probability.png")

    minutes = frame["minute"].to_numpy()
    home = frame["home_win"].to_numpy() * 100
    draw = frame["draw"].to_numpy() * 100
    away = frame["away_win"].to_numpy() * 100

    ax.stackplot(
        minutes,
        home,
        draw,
        away,
        colors=[HOME, NEUTRAL, AWAY],
        alpha=0.88,
        labels=[HOME_NAME, "Draw", AWAY_NAME],
    )
    ax.set_xlim(minutes.min(), minutes.max())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Match minute", fontsize=9, color=MUTED)
    ax.set_ylabel("Probability (%)", fontsize=9, color=MUTED)
    ax.tick_params(labelsize=8)
    ax.axvline(45, color=BG, lw=1.1, ls=(0, (3, 4)))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        labelcolor=TEXT,
        fontsize=8.5,
    )

    # Mark every goal: the step in the curve is the point of the chart.
    goals = events[as_bool(events["is_goal"])].copy()
    if not goals.empty:
        goals["_credited"] = base.credited_team(goals)
        for _, goal in goals.sort_values("minute").iterrows():
            minute = float(goal["minute"])
            color = HOME if int(goal["_credited"]) == HOME_ID else AWAY
            ax.axvline(minute, color=BG, lw=2.4, alpha=0.9)
            ax.axvline(minute, color=color, lw=1.1)
            ax.text(
                minute,
                102,
                f"{int(minute)}\u2032",
                color=color,
                fontsize=6.4,
                fontweight="bold",
                ha="center",
                va="bottom",
            )
    return save(fig, "40_win_probability.png")


def playing_through(events, team_id, opponent_id, number):
    """Passes that beat the opponent's line, and how the side held up when pressed."""
    breaks = line_breaking_passes(events, team_id, opponent_id)
    fig, pitch, side = pitch_axes(
        f"Reception and Progression Routes \u00b7 {TEAM_NAME[team_id]}",
        # The line is measured per five-minute window but drawn once, at its
        # average; the subtitle promised the windows the board never showed.
        "Passes from behind the opponent's defensive line to beyond it \u00b7 dashed line = that line's average height",
    )
    draw_long_pitch(pitch)
    team_mark = _team_mark_color(team_id)

    if not breaks.empty:
        # The line being broken, at its average height over the match. Each
        # arrow starts behind it and ends beyond it, so drawing it shows what
        # "line-breaking" meant instead of leaving the reader to take it on trust.
        line_y = float(breaks["line_height"].mean()) * PITCH_LENGTH / 100
        pitch.axhline(line_y, color=FOCUS, lw=1.2, ls=(0, (5, 4)), zorder=1, alpha=0.9)
        for _, row in breaks.iterrows():
            sx, sy = attack_xy([row["x"]], [row["y"]])
            ex, ey = attack_xy([row["end_x"]], [row["end_y"]])
            if bool(row["successful"]):
                arrow = pitch.annotate(
                    "",
                    xy=(ex[0], ey[0]),
                    xytext=(sx[0], sy[0]),
                    arrowprops=dict(
                        arrowstyle="-|>", color=team_mark, alpha=0.95, lw=2.0, mutation_scale=12
                    ),
                    zorder=5,
                )
                if arrow.arrow_patch is not None:
                    arrow.arrow_patch.set_path_effects(
                        [path_effects.Stroke(linewidth=3.8, foreground=BG), path_effects.Normal()]
                    )
            else:
                # A pass that did not arrive is a mark where it started, not a
                # second tangle of lines under the ones that worked.
                pitch.scatter(
                    sx,
                    sy,
                    s=46,
                    marker="o",
                    facecolors="none",
                    edgecolors=EVENT_NEUTRAL,
                    linewidths=1.3,
                    zorder=4,
                )

    resistance = press_resistance(events, team_id)
    completed = int(breaks["successful"].sum()) if not breaks.empty else 0
    side_title(side, "PLAYING THROUGH")
    side_kpis(
        side,
        [
            ("Line-breaking passes", f"{len(breaks)}"),
            ("Completed", f"{completed}"),
            ("Completion", f"{100 * completed / max(len(breaks), 1):.0f}%"),
        ],
        start=0.82,
        gap=0.13,
    )

    side.text(0.08, 0.40, "UNDER PRESSURE", color=MUTED, fontsize=7.5, fontweight="bold")
    for idx, (label, value) in enumerate(
        [
            ("Passes pressed", f"{resistance['passes_under_pressure']}"),
            ("Share of passes", f"{resistance['pressed_share']:.0f}%"),
            ("Completion pressed", f"{resistance['pressed_completion']:.0f}%"),
            ("Completion free", f"{resistance['free_completion']:.0f}%"),
            ("Resistance gap", f"{resistance['resistance_gap']:+.0f} pts"),
        ]
    ):
        y = 0.35 - idx * 0.048
        side.text(0.08, y, label, color=TEXT, fontsize=8, va="center")
        side.text(
            0.92, y, value, color=TEXT, fontsize=8.5, fontweight="bold", ha="right", va="center"
        )

    duels = duel_map(events, team_id)
    if not duels.empty:
        won = int(duels["won"].sum())
        aerial = duels[duels["kind"] == "aerial"]
        side.text(0.08, 0.085, "DUELS", color=MUTED, fontsize=7.5, fontweight="bold")
        side.text(
            0.08,
            0.04,
            # Ground and air apart: one "16/46" beside the statistics page's
            # 14/34 take-on contests and 2/6 aerials could not be reconciled.
            f"ground {won - int(aerial['won'].sum())}/{len(duels) - len(aerial)}"
            f"  \u00b7  aerial {int(aerial['won'].sum())}/{len(aerial)}",
            color=TEXT,
            fontsize=8,
            va="center",
        )

    pitch.plot([], [], color=FOCUS, lw=1.2, ls=(0, (5, 4)), label="Opponent line (average)")
    pitch.plot([], [], color=team_mark, lw=2.0, label="Completed line-breaking pass")
    pitch.scatter(
        [],
        [],
        s=46,
        facecolors="none",
        edgecolors=EVENT_NEUTRAL,
        linewidths=1.3,
        label="Incomplete (origin)",
    )
    pitch.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=3,
        frameon=False,
        labelcolor=TEXT,
        fontsize=7.5,
    )
    return save(fig, f"{number:02d}_playing_through_{_team_slug(team_id)}.png")


def action_value_leaders(events):
    """The players whose actions were worth the most, and the single actions that were.

    VAEP when the fitted model is present (scripts/fit_vaep.py): every action on the ball
    priced by how much it changed the chance of scoring and of conceding in the next ten.
    The explicit zone-value surface is the fallback for a clone without the model.
    """
    from football_analysis.metrics.vaep import action_values, load_model, player_vaep
    from football_analysis.visuals.vaep_visuals import _ACTION_WORDS, top_actions

    rb = report_board
    fitted = load_model() is not None
    if fitted:
        ranked = player_vaep(events).rename(
            columns={
                "offensive": "offensive_value",
                "defensive": "defensive_value",
                "vaep": "total_value",
            }
        )
    else:
        ranked = player_action_value(events)
    # An event with no player attached is not a player: it printed as a nameless row.
    if not ranked.empty:
        ranked = ranked[
            ranked["player"].notna()
            & ~ranked["player"].astype(str).str.strip().isin(["", "nan", "None"])
        ].sort_values("total_value", ascending=False, kind="stable")
    fig, y = rb.open_page(
        "Value added",
        f"{_surname(ranked.iloc[0]['player'])} did the most for {TEAM_NAME[ranked.iloc[0]['team_id']]}"
        if len(ranked)
        else "No valued actions",
        "Every action on the ball, priced in goals: how much it raised the chance of scoring or lowered the chance of conceding.",
        "Value (VAEP): the change in both chances over the next ten actions, from a model fitted on "
        "every stored match. A goalkeeper's saves count as defending. Bars show what was gained; the "
        "figure is after what was lost."
        if fitted
        else "Value: threat gained and lost on the ball, plus the threat denied by defending.",
    )
    if ranked.empty:
        return save(fig, "43_action_value.png")
    values = action_values(events) if fitted else None
    if fitted:
        y = rb.figures(
            fig,
            y,
            [
                (
                    f"{values.loc[values['team_id'] == team, 'vaep'].sum():+.2f}".replace("-", "−"),
                    f"goals of value, {TEAM_NAME[team]}",
                )
                for team in (HOME_ID, AWAY_ID)
            ],
        )
    y = _sides_key(
        fig,
        y - 0.004,
        [(_team_mark_color(HOME_ID), HOME_NAME), (_team_mark_color(AWAY_ID), AWAY_NAME)],
    )

    left, wide = 0.345, 0.345 if fitted else 0.625
    top = ranked.head(10)
    rb.heading(fig, left, 0.942, "Most value added")
    fig.text(
        left + wide,
        0.942,
        "solid: attacking   dark: defending",
        color=rb.SOFT,
        fontsize=11.5,
        ha="right",
        va="center",
    )
    ax = rb.inches(fig, [left, 0.050, wide, 0.865])
    step = 0.865 * rb.SIZE[1] / max(len(top), 6)
    gain = [
        (max(float(r.offensive_value), 0), max(float(r.defensive_value), 0))
        for r in top.itertuples()
    ]
    most = max(sum(pair) for pair in gain) or 1
    reach = wide * rb.SIZE[0] - 0.85
    for i, (row, (attack, defend)) in enumerate(zip(top.itertuples(), gain)):
        colour, at = _team_mark_color(int(row.team_id)), i * step
        ax.text(
            0,
            at + step * 0.27,
            _surname(str(row.player)),
            color=rb.INK if i == 0 else rb.SOFT,
            fontsize=13.5,
            fontweight="bold" if i == 0 else "normal",
            va="center",
        )
        x = 0.0
        for part, face in ((attack, colour), (defend, _dim(colour, 0.5))):
            ax.add_patch(
                Rectangle((x, at + step * 0.48), reach * part / most, step * 0.30, color=face, lw=0)
            )
            x += reach * part / most
        ax.text(
            x + 0.10,
            at + step * 0.63,
            f"{float(row.total_value):+.2f}".replace("-", "−"),
            color=rb.INK,
            fontsize=13.5,
            fontweight="bold",
            va="center",
        )
    if fitted:
        x, room = 0.735, 0.235
        rb.heading(fig, x, 0.942, "Actions worth the most")
        best = top_actions(values, 10)
        gap = 0.865 / max(len(best), 6)
        for i, (_, row) in enumerate(best.iterrows()):
            at = 0.915 - gap * (i + 0.45)
            colour = _team_mark_color(int(row["team_id"]))
            word = _ACTION_WORDS.get(str(row["type"]), str(row["type"]).lower())
            if word == "foul" and row["event_index"] in events.index:
                # A foul is logged once for each side; this is the player who was fouled.
                feed = events.loc[row["event_index"]]
                if str(feed.get("outcome")).lower() == "successful":
                    spot = "'Penalty'" in str(feed.get("qualifier_names"))
                    word = "penalty won" if spot else "foul won"
            fig.add_artist(
                Rectangle(
                    (x, at - 0.026), 0.004, 0.052, transform=fig.transFigure, color=colour, lw=0
                )
            )
            name = _name_at(row["player"], row["minute"])
            fig.text(
                x + 0.016,
                at + 0.013,
                name,
                color=rb.INK,
                fontsize=rb.fit(fig, name, 13.5, room - 0.075, fontweight="bold"),
                fontweight="bold",
                va="center",
            )
            fig.text(x + 0.016, at - 0.015, word, color=rb.SOFT, fontsize=12, va="center")
            fig.text(
                x + room,
                at,
                f"{float(row['vaep']):+.2f}".replace("-", "−"),
                color=rb.INK,
                ha="right",
                va="center",
                **display(24),
            )
    return save(fig, "43_action_value.png")


def pressing_timeline(events):
    """PPDA in 15-minute bins for both sides: when each side pressed, and when it stopped."""
    from football_analysis.metrics.match_extras import ppda_timeline

    rb = report_board
    rows = {
        HOME_ID: ppda_timeline(events, HOME_ID, AWAY_ID),
        AWAY_ID: ppda_timeline(events, AWAY_ID, HOME_ID),
    }

    def whole(team):
        passes = sum(r["passes"] for r in rows[team])
        actions = sum(r["actions"] for r in rows[team])
        return float(_fact(team, "ppda", passes / actions if actions else float("nan")))

    capped = any((r["ppda"] or 0) > 30 for side in rows.values() for r in side)
    match = {team: whole(team) for team in rows}
    known = [(r["ppda"], team, r) for team in rows for r in rows[team] if r["ppda"] is not None]
    # The hardest quarter-hour of the match, whichever side it belonged to.
    best = min(known, key=lambda item: item[0], default=None)
    title = (
        f"{TEAM_NAME[best[1]]} pressed hardest in minutes {best[2]['start']}–{best[2]['end']}"
        if best
        else "No pressing on record"
    )
    fig, y = rb.open_page(
        "Pressing through the match",
        title,
        "How many passes each side let the other make before stepping in. Fewer passes = a harder press, "
        "so the line goes up when a side presses harder.",
        "PPDA: opponent passes in their own 60% of the pitch for each tackle, interception, "
        "challenge, recovery or foul there."
        + (" Points above 30 are drawn at 30." if capped else ""),
    )
    y = rb.figures(
        fig,
        y,
        [
            (f"{value:.1f}" if value == value else "–", f"{TEAM_NAME[team]}, whole match")
            for team, value in match.items()
        ],
    )
    colours = {team: _team_mark_color(team) for team in rows}
    _sides_key(fig, y - 0.004, [(colours[team], TEAM_NAME[team]) for team in rows])

    if not known:
        return save(fig, "70_pressing_timeline.png")
    ax = fig.add_axes([0.375, 0.105, 0.595, 0.815])
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    drawn = {
        team: [min(r["ppda"], 30) if r["ppda"] is not None else np.nan for r in rows[team]]
        for team in rows
    }
    count = len(rows[HOME_ID])
    values = [v for series in drawn.values() for v in series if v == v] or [10]
    low, high = min(values), max(values)
    pad = max((high - low) * 0.12, 1.2)
    ax.set_xlim(-0.35, count - 0.65)
    ax.set_ylim(high + pad, max(low - pad, 0))
    after = next((i for i, r in enumerate(rows[HOME_ID]) if r["start"] >= 45), None)
    if after:
        ax.axvline(after - 0.5, color=rb.LINE, lw=1.2, ls=(0, (4, 4)), zorder=1)
        ax.text(
            after - 0.5,
            1.015,
            "HT",
            transform=ax.get_xaxis_transform(),
            color=rb.SOFT,
            fontsize=12,
            ha="center",
            va="bottom",
        )
    for team, other in ((HOME_ID, AWAY_ID), (AWAY_ID, HOME_ID)):
        ax.plot(
            range(count),
            drawn[team],
            color=colours[team],
            lw=4,
            marker="o",
            ms=13,
            mec=rb.PAGE,
            mew=2.5,
            zorder=4,
        )
        for i, value in enumerate(drawn[team]):
            if value != value:
                continue
            # The higher point takes its figure above, the lower one below.
            said, rival = rows[team][i]["ppda"], rows[other][i]["ppda"]
            above = rival is None or said < rival or (said == rival and team == HOME_ID)
            # Off to the side its own line does not leave from.
            near = [drawn[team][j] if 0 <= j < count else np.nan for j in (i - 1, i + 1)]
            crosses = [(v < value) if above else (v > value) for v in near]
            aside = 17 * (crosses[0] - crosses[1])
            ax.annotate(
                f"{said:.1f}",
                (i, value),
                xytext=(aside, 15 if above else -15),
                textcoords="offset points",
                color=rb.INK,
                fontsize=14,
                fontweight="bold",
                ha="center",
                va="bottom" if above else "top",
                zorder=6,
                path_effects=rb.halo(4),
            )
    ax.set_xticks(range(count))
    ax.set_xticklabels([f"{r['start']}–{r['end']}′" for r in rows[HOME_ID]])
    ax.tick_params(length=0, labelsize=13, colors=rb.SOFT, pad=10)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5, integer=True))
    ax.grid(axis="y", color=rb.LINE, lw=0.8, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    fig.text(
        0.345,
        0.952,
        "▲  Harder press",
        color=rb.ACCENT,
        fontsize=12,
        fontweight="bold",
        va="center",
    )
    return save(fig, "70_pressing_timeline.png")


def control_and_points(events):
    """What the chances deserved, and who was the likelier winner as the match went on."""
    from football_analysis.metrics.match_extras import expected_points, game_control
    from football_analysis.metrics.match_metrics import win_probability

    rb = report_board
    xp = expected_points(events, HOME_ID, AWAY_ID)
    control = game_control(events, HOME_ID, AWAY_ID)
    curve = win_probability(events, HOME_ID, AWAY_ID)
    level = "#8A8F98" if not base.IS_LIGHT_THEME else "#9AA3AD"
    ends = [
        (xp["home_win"], _team_mark_color(HOME_ID), f"{HOME_NAME} win"),
        (xp["draw"], level, "Draw"),
        (xp["away_win"], _team_mark_color(AWAY_ID), f"{AWAY_NAME} win"),
    ]
    likely = max(ends, key=lambda e: e[0])
    title = (
        f"On these chances a draw comes up {likely[0]:.0%} of the time"
        if likely[2] == "Draw"
        else f"On these chances {likely[2]} {likely[0]:.0%} of the time"
    )
    fig, y = rb.open_page(
        "Expected points",
        title,
        "Every shot replayed at its xG: how often each side would win, and the points it would take on average.",
        "The curve is a simple estimate from the score, the time left and the chances so far. "
        "It is not a betting model.",
    )
    y = rb.figures(
        fig,
        y,
        [
            (f"{xp['home_xpts']:.2f}", f"expected points, {HOME_NAME}"),
            (f"{xp['away_xpts']:.2f}", f"expected points, {AWAY_NAME}"),
        ],
    )
    _sides_key(fig, y - 0.004, [(colour, label) for _, colour, label in ends])

    left, wide = 0.345, 0.625
    rb.heading(fig, left, 0.942, "If the chances were played again")
    x = left
    for share, colour, _label in ends:
        cell = wide * share
        fig.add_artist(
            Rectangle(
                (x, 0.800),
                max(cell - 0.002, 0.0005),
                0.108,
                transform=fig.transFigure,
                facecolor=colour,
                edgecolor="none",
            )
        )
        text = f"{share:.0%}"
        if rb.text_width(fig, text, **display(34)) < cell - 0.008:
            fig.text(
                x + cell / 2,
                0.852,
                text,
                color=text_on_fill(colour),
                ha="center",
                va="center",
                **display(34),
            )
        x += cell

    rb.heading(fig, left, 0.725, "Who was likelier to win, minute by minute")
    said = [
        f"{name} {control[side]:.0f}% of the match"
        for side, name in (("home", HOME_NAME), ("away", AWAY_NAME))
    ]
    said.append(f"neither {control['level']:.0f}%")
    text = "Likelier winner:  " + "  ·  ".join(said)
    size = rb.fit(fig, text, 13, wide)
    fig.text(left, 0.688, text, color=rb.SOFT, fontsize=size, va="center")
    ax = fig.add_axes([left + 0.040, 0.095, wide - 0.040, 0.560])
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for column, (_, colour, _label), lw in zip(("home_win", "draw", "away_win"), ends, (4, 2.2, 4)):
        if not curve.empty:
            ax.plot(
                curve["minute"],
                curve[column],
                color=colour,
                lw=lw,
                ls="-" if lw > 3 else (0, (4, 3)),
                zorder=4 if lw > 3 else 3,
                solid_capstyle="round",
                clip_on=False,
            )
    last = max(1.0, float(curve["minute"].max())) if not curve.empty else 90.0
    ax.set_xlim(0, last)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ticks = [t for t in (0, 15, 30, 45, 60, 75, 90, 105, 120) if t <= last]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}′" for t in ticks])
    ax.tick_params(length=0, labelsize=12.5, colors=rb.SOFT, pad=8)
    ax.grid(axis="y", color=rb.LINE, lw=0.8, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    return save(fig, "71_control_and_points.png")


def creation_corridors_map(events):
    """Passes into the three pockets round the edge of the box, cutbacks and through balls."""
    from football_analysis.metrics.match_extras import cutbacks as get_cutbacks
    from football_analysis.metrics.match_metrics import (
        BOX_X,
        FINAL_THIRD_X,
        _qualifier_tokens,
        channel_creation_breakdown,
        live_event_mask,
    )

    rb = report_board
    counts = {team: channel_creation_breakdown(events, team) for team in (HOME_ID, AWAY_ID)}
    total = {
        team: found["zone14_passes"] + found["half_space_passes"] for team, found in counts.items()
    }
    more, less = sorted(total, key=lambda team: -total[team])
    title = (
        f"{total[more]} passes each into the pockets"
        if total[more] == total[less]
        else f"{TEAM_NAME[more]} found the pockets {total[more]} times, {TEAM_NAME[less]} {total[less]}"
    )
    fig, y = rb.open_page(
        "Passes into the pockets",
        title,
        "Completed passes into the three shaded areas: in front of the box and down each side of it.",
        "The areas are known as Zone 14 and the half-spaces. Corners, free kicks and throws are left "
        "out of their count. Cutback: a pass pulled back from near the goal line. Cutbacks and "
        "through balls are drawn whether completed or not.",
    )
    key = rb.inches(fig, [rb.LEFT, y - 0.140, 0.27, 0.132])
    colours = {team: _team_mark_color(team) for team in counts}
    kinds = (("pass", "Pass into a pocket"), ("cut", "Cutback"), ("through", "Through ball"))

    def draw(ax, start, end, kind, colour, z=3.0):
        if kind == "pass":
            _move(ax, start, end, _dim(colour, 0.75), 1.4, 0.95, z, 8)
        else:
            ink = rb.INK if kind == "cut" else rb.ACCENT
            _move(ax, start, end, ink, 2.4, 1.0, z + 2, 13)

    for i, (kind, label) in enumerate(kinds):
        at = 0.396 * (i + 0.5)
        if kind == "pass":
            draw(key, (0, at), (0.36, at), kind, colours[HOME_ID])
            draw(key, (0.46, at), (0.82, at), kind, colours[AWAY_ID])
        else:
            draw(key, (0, at), (0.82, at), kind, rb.INK)
        size = rb.fit(fig, label, 12, 0.200)
        key.text(1.02, at, label, color=rb.SOFT, fontsize=size, va="center")

    for team, ax, _inch, left in _two_halves(fig):
        colour, found = colours[team], counts[team]
        pockets = _pocket_passes(events, team)
        spots = {
            "left": (63.2, 78.9, 94.2, found["left_half_space_passes"]),
            "centre": (36.8, 63.2, BOX_X, found["zone14_passes"]),
            "right": (21.1, 36.8, 94.2, found["right_half_space_passes"]),
        }
        for name, (y0, y1, far, n) in spots.items():
            x, _ = _pitch_patch(ax, FINAL_THIRD_X, far, y0, y1, colour, 0.22, _dim(colour, 0.7))
            ax.text(
                x,
                FINAL_THIRD_X * PITCH_LENGTH / 100 - 3.4,
                str(n),
                color=rb.INK,
                ha="center",
                va="center",
                zorder=9,
                path_effects=rb.halo(4),
                **display(26),
            )
            for row in pockets[name].itertuples():
                start, end = (
                    tuple(float(v[0]) for v in attack_xy([a], [b]))
                    for a, b in ((row.x, row.y), (row.end_x, row.end_y))
                )
                draw(ax, start, end, "pass", colour)
        cuts = get_cutbacks(events, team)
        live = events[
            events["team_id"].eq(team) & live_event_mask(events) & as_bool(events["is_pass"])
        ]
        names = live.get("qualifier_names", pd.Series("", index=live.index)).map(_qualifier_tokens)
        through = live[names.map(lambda t: "throughball" in t)].dropna(
            subset=["x", "y", "end_x", "end_y"]
        )
        for kind, frame in (("cut", cuts), ("through", through)):
            for row in frame.dropna(subset=["x", "y", "end_x", "end_y"]).itertuples():
                start, end = (
                    tuple(float(v[0]) for v in attack_xy([a], [b]))
                    for a, b in ((row.x, row.y), (row.end_x, row.end_y))
                )
                draw(ax, start, end, kind, colour)
        for artist in list(ax.texts):
            if getattr(artist, "arrow_patch", None) is not None:
                artist.arrow_patch.set_clip_on(True)
                artist.arrow_patch.set_clip_box(ax.bbox)
        _figure_rows(
            fig,
            left + 0.004,
            0.372,
            0.292,
            [
                ("In front of the box", str(found["zone14_passes"])),
                ("Left strip", str(found["left_half_space_passes"])),
                ("Right strip", str(found["right_half_space_passes"])),
                ("Cutbacks", str(len(cuts))),
                ("Through balls tried", str(len(through))),
            ],
            0.058,
        )
    return save(fig, "72_creation_corridors.png")


def shot_zones_map(events):
    """How close each side's shots were taken from, and how they were struck."""
    from football_analysis.metrics.match_metrics import shot_breakdown_zones

    rb = report_board
    zones = {team: shot_breakdown_zones(events, team) for team in (HOME_ID, AWAY_ID)}
    inside = sum(z["box_shots"] for z in zones.values())
    total = inside + sum(z["out_of_box_shots"] for z in zones.values())
    mask = as_bool(events["is_shot"])
    for flag in ("is_own_goal", "is_penalty_shootout"):
        mask &= ~as_bool(events.get(flag, pd.Series(False, index=events.index)))
    shots = events[mask].dropna(subset=["x", "y"]).copy()
    shots["_worth"] = pd.to_numeric(shots["xG"], errors="coerce").fillna(0).clip(lower=0)
    shots["_goal"] = as_bool(shots.get("is_goal", pd.Series(False, index=shots.index)))
    fig, y = rb.open_page(
        "Where the shots came from",
        f"{inside} of {total} shots came from inside the box" if total else "No shots",
        "Every shot by how close it was. Bigger circle = better chance (xG).",
        "Penalties count as shots inside the box. First-time: hit without a touch to control it. "
        "Own goals are left out.",
    )
    y = rb.figures(
        fig,
        y,
        [
            (f"{zones[team]['npxG']:.2f}", f"{TEAM_NAME[team]}, xG without penalties")
            for team in zones
        ],
    )
    key = rb.inches(fig, [rb.LEFT, y - 0.096, 0.27, 0.088])
    for i, (goal, label) in enumerate(((True, "Goal"), (False, "No goal"))):
        at = 0.396 * (i + 0.5)
        for k, team in enumerate(zones):
            colour = _team_mark_color(team)
            face, edge = (colour, rb.INK) if goal else (_dim(colour), colour)
            rb.disc(key, 0.13 + 0.32 * k, at, 0.105, face, edge, 2.4 if goal else 1.8)
        key.text(0.72, at, label, color=rb.SOFT, fontsize=12, va="center")

    for team, ax, _inch, left in _two_halves(fig):
        colour, found = _team_mark_color(team), zones[team]
        for deep, wide, shade in ((16.5, 40.32, 0.12), (5.5, 18.32, 0.22)):
            ax.add_patch(
                Rectangle(
                    (-wide / 2, PITCH_LENGTH - deep),
                    wide,
                    deep,
                    facecolor=mcolors.to_rgba(colour, shade),
                    edgecolor="none",
                    zorder=1,
                )
            )
        own = shots[shots["team_id"].eq(team)].sort_values("_worth", ascending=False, kind="stable")
        px, py = attack_xy(own["x"], own["y"])
        for i, row in enumerate(own.itertuples()):
            goal, worth = bool(own["_goal"].iloc[i]), float(own["_worth"].iloc[i])
            face, edge = (colour, rb.INK) if goal else (_dim(colour), colour)
            radius = 0.85 + 2.1 * np.sqrt(worth)
            rb.disc(
                ax,
                px[i],
                py[i],
                radius,
                face,
                edge,
                2.4 if goal else 1.7,
                zorder=5 + i * 0.02 + goal,
            )

        # The box counts penalties and the figure in the panel does not: say so, or a part
        # reads as larger than its whole.
        spots = own.get("qualifier_names", pd.Series("", index=own.index)).astype(str)
        pens = as_bool(own.get("is_penalty", pd.Series(False, index=own.index)))
        pens = int((pens | spots.str.contains("'Penalty'")).sum())
        with_pens = f", {pens} {'penalty' if pens == 1 else 'penalties'}" if pens else ""

        def said(name, found=found):
            n = found[f"{name}_shots"]
            return f"{n}  ·  {found[f'{name}_xg']:.2f} xG" if n else "none"

        _figure_rows(
            fig,
            left + 0.004,
            0.372,
            0.292,
            [
                (f"Inside the box{with_pens}", said("box")),
                ("   of them, in the six-yard box", said("small_box")),
                ("Outside the box", said("out_of_box")),
                ("Headers", said("headed")),
                ("First-time shots", said("first_touch")),
            ],
            0.058,
        )
    return save(fig, "73_shot_zones_map.png")


def high_turnovers_errors_map(events, match_info=None):
    """Balls won in the final third, the mistakes that gave one away, and what followed."""
    from football_analysis.metrics.match_metrics import (
        FINAL_THIRD_X,
        high_turnovers_forced,
        live_event_mask,
        team_errors_summary,
    )

    rb = report_board
    tagged, possessions = build_possessions(events)
    ages = (match_info or {}).get("average_age") or {}
    won = {team: high_turnovers_forced(events, team) for team in (HOME_ID, AWAY_ID)}
    count = {team: won[team]["high_turnovers"] for team in won}
    more, less = sorted(count, key=lambda team: -count[team])
    title = (
        f"{count[more]} each won in the final third"
        if count[more] == count[less]
        else f"{TEAM_NAME[more]} won it {count[more]} times in the final third, {TEAM_NAME[less]} {count[less]}"
    )
    fig, y = rb.open_page(
        "Won in the final third",
        title,
        "Balls won beyond the dashed line, and mistakes by the other side that the data marks as errors.",
        "Led to a shot: a shot in the attack that began with the ball won. The errors in the list are "
        "the side's own; the ones on its pitch are the other side's, made in that half.",
    )
    colours = {team: _team_mark_color(team) for team in won}
    key = rb.inches(fig, [rb.LEFT, y - 0.140, 0.27, 0.132])

    def mark(ax, x, y_, radius, kind, colour, z=5.0):
        if kind == "error":
            rb.disc(ax, x, y_, radius, rb.PAGE, rb.INK, 2.0, cross=True, zorder=z + 1, clip=False)
        elif kind == "shot":
            rb.disc(ax, x, y_, radius, colour, rb.INK, 2.4, zorder=z + 0.5, clip=False)
        else:
            rb.disc(ax, x, y_, radius, rb.PAGE, rb.OUTLINE, 1.8, zorder=z, clip=False)

    for i, (kind, label) in enumerate(
        (
            ("shot", "Won, and a shot followed"),
            ("none", "Won, no shot"),
            ("error", "Error by the other side"),
        )
    ):
        at = 0.396 * (i + 0.5)
        mark(key, 0.13, at, 0.105, kind, colours[HOME_ID])
        if kind == "shot":
            mark(key, 0.45, at, 0.105, kind, colours[AWAY_ID])
        key.text(0.72, at, label, color=rb.SOFT, fontsize=12, va="center")

    live = events[live_event_mask(events)]
    for team, ax, inch, left in _two_halves(fig):
        other = AWAY_ID if team == HOME_ID else HOME_ID
        colour, half = colours[team], PITCH_WIDTH / 2
        line_y = FINAL_THIRD_X * PITCH_LENGTH / 100
        _pitch_patch(ax, FINAL_THIRD_X, 100, 0, 100, colour, 0.10)
        ax.plot([-half, half], [line_y, line_y], color=rb.SOFT, lw=1.3, ls=(0, (5, 4)), zorder=1)
        radius, discs, named = 0.105 / inch, [], []
        rows = possessions.reindex(
            columns=["team_id", "start_reason", "start_x", "start_y", "shots", "possession_id"]
        )
        rows = rows[
            rows["team_id"].eq(team)
            & rows["start_reason"].astype(str).isin({"opponent_turnover", "recovery"})
            & pd.to_numeric(rows["start_x"], errors="coerce").ge(FINAL_THIRD_X)
        ].dropna(subset=["start_x", "start_y"])
        for row in rows.itertuples():
            (x,), (y_,) = attack_xy([row.start_x], [row.start_y])
            shot = float(row.shots or 0) > 0
            mark(ax, x, y_, radius, "shot" if shot else "none", colour)
            discs.append((x, y_, radius))
            if shot:
                first = tagged[
                    tagged["possession_id"].eq(row.possession_id) & tagged["team_id"].eq(team)
                ]
                who = first["player"].dropna()
                if len(who):
                    text = _name_at(who.iloc[0], first.loc[who.index[0], "minute"])
                    named.append(((x, y_, radius), text))
        slips = live[live["type"].astype(str).eq("Error") & live["team_id"].eq(other)].dropna(
            subset=["x", "y"]
        )
        for row in slips.itertuples():
            (x,), (y_,) = attack_xy([100 - float(row.x)], [100 - float(row.y)])
            if y_ < 50.5:
                continue
            mark(ax, x, y_, radius, "error", colour)
            discs.append((x, y_, radius))
            if pd.notna(row.player):
                named.append(((x, y_, radius), _name_at(row.player, row.minute)))
        _name_marks(
            fig,
            ax,
            inch,
            named,
            discs,
            (-half + 0.4, 50.6, half - 0.4, PITCH_LENGTH - 0.3),
            [(-half, line_y - 0.2, half, line_y + 0.2)],
            size=11.5,
        )
        found, own = won[team], team_errors_summary(events, team)
        slip = f"{own['errors']}"
        if own["errors"]:
            slip += f"  ·  {own['errors_to_shot']} led to a shot, {own['errors_to_goal']} to a goal"
        age = ages.get("home" if team == HOME_ID else "away")
        table = [
            ("Won in the final third", str(found["high_turnovers"])),
            (
                "Led to a shot",
                f"{found['high_turnovers_to_shot']}  ·  {found['high_turnover_xG']:.2f} xG",
            ),
            ("Led to a goal", str(found["high_turnover_goals"])),
            ("Own errors", slip),
        ]
        if age is not None:
            table.append(("Average age of the side", f"{float(age):.1f}"))
        _figure_rows(fig, left + 0.004, 0.372, 0.292, table, 0.058)
    return save(fig, "74_high_turnovers_errors.png")


def control_surface(events, players=None):
    """Which side held which parts of the pitch, one pitch per side.

    Both teams on one pitch put thirty discs, a two-colour field and five
    legend entries in one frame, and the space the board exists to show was
    hidden under the people. Each side now gets its own pitch, attacking up
    the page, shaded only where it held the space, with its own players named.
    """
    from matplotlib.colors import to_rgb
    from football_analysis.metrics.frame_values import short_name

    grid, shares = pitch_control(events, HOME_ID, AWAY_ID)
    fig = plt.figure(figsize=(14, 10), facecolor=BG)
    base.amoled_header(
        fig,
        "Average-position Influence",
        "Shaded = space the side held · disc = starter, square = substitute · each side attacks up the page",
    )
    fig.text(
        0.945, 0.03, "FULL VISUAL REDESIGN · REAL MATCH DATA", ha="right", fontsize=8, color=NEUTRAL
    )
    came_on = set(events.loc[events["type"].astype(str).eq("SubstitutionOn"), "player"].astype(str))
    numbers = {}
    if players is not None and "shirt_no" in players.columns:
        numbers = dict(zip(players["name"].astype(str), players["shirt_no"]))
    # The grid is in the home side's attacking frame; the away pitch is the
    # same field turned round, so its own attack also runs up the page.
    home_view = grid.T
    panels = [
        (HOME_ID, HOME, HOME_NAME, home_view - 0.5, shares["home"], 0.05),
        (AWAY_ID, AWAY, AWAY_NAME, np.rot90(0.5 - home_view, 2), shares["away"], 0.53),
    ]
    for team_id, colour, name, lead, share, left in panels:
        pitch = fig.add_axes([left, 0.09, 0.42, 0.66])
        pitch.set_facecolor(BG)
        strength = np.clip(lead / 0.25, 0, 1)
        rgba = np.zeros(strength.shape + (4,))
        rgba[..., :3] = to_rgb(colour)
        rgba[..., 3] = 0.78 * strength
        pitch.imshow(
            rgba,
            extent=[-PITCH_WIDTH / 2, PITCH_WIDTH / 2, 0, PITCH_LENGTH],
            origin="lower",
            aspect="equal",
            zorder=1,
            interpolation="bilinear",
        )
        draw_long_pitch(pitch)
        pitch.axis("off")
        positions = team_average_positions(events, team_id)
        marks = []
        if not positions.empty:
            px, py = attack_xy(positions["x"], positions["y"])
            marks = [
                [float(a), float(b), str(n), str(n) in came_on]
                for n, a, b in zip(positions["player"], px, py)
            ]

        # Each mark claims its disc and the name under it, so the push works on
        # boxes, not points: separating discs alone left "Lewis-Skelly" printed
        # through "Ødegaard" in Arsenal's midfield.
        def box(mark):
            return max(5.2, 1.05 * len(short_name(mark[2]))) / 2, 4.2

        for _ in range(200):
            moved = False
            for i in range(len(marks)):
                for j in range(i + 1, len(marks)):
                    (wi, hi_), (wj, hj) = box(marks[i]), box(marks[j])
                    dx = marks[j][0] - marks[i][0]
                    dy = marks[j][1] - marks[i][1]
                    over_x = wi + wj - abs(dx)
                    over_y = hi_ + hj - abs(dy)
                    if over_x > 0 and over_y > 0:
                        if over_y <= over_x:
                            step = (over_y / 2 + 0.05) * (1 if dy >= 0 else -1)
                            marks[i][1] -= step
                            marks[j][1] += step
                        else:
                            step = (over_x / 2 + 0.05) * (1 if dx >= 0 else -1)
                            marks[i][0] -= step
                            marks[j][0] += step
                        moved = True
            if not moved:
                break
        for x_, y_, player, substitute in marks:
            pitch.scatter(
                [x_],
                [y_],
                s=260 if not substitute else 210,
                marker="s" if substitute else "o",
                facecolors=colour,
                edgecolors=FOCUS if substitute else BG,
                linewidths=1.4,
                zorder=6,
            )
            shirt = numbers.get(player)
            if shirt is not None and not pd.isna(shirt):
                pitch.text(
                    x_,
                    y_,
                    str(int(float(shirt))),
                    color=text_on_fill(colour),
                    fontsize=8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=7,
                )
            pitch.text(
                x_,
                y_ - 2.6,
                short_name(player),
                color=TEXT,
                fontsize=7.2,
                ha="center",
                va="top",
                zorder=7,
                path_effects=[path_effects.withStroke(linewidth=2.4, foreground=BG)],
            )
        fig.text(left + 0.01, 0.80, name.upper(), color=colour, fontsize=14, fontweight="bold")
        fig.text(
            left + 0.01,
            0.775,
            f"Held {share:.0f}% of the pitch \u00b7 contested {shares['contested']:.0f}%",
            color=MUTED,
            fontsize=9.5,
        )
    return save(fig, "44_pitch_control.png")


def sequence_types(events):
    """How each side actually built its danger, not just how much."""
    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    base.amoled_header(
        fig,
        "How the Danger Was Built",
        # Under the header's 115-character cap; the longer wording was cut to
        # "...completely different ro\u2026".
        "Every possession classified by how it was built \u00b7 two sides can reach the same xG by different routes",
    )
    labels = {
        "build_up": "Build-up",
        "sustained": "Sustained",
        "direct": "Direct",
        "counter": "Counter",
        "set_piece": "Set piece",
        "other": "Other",
    }
    order = ["sustained", "build_up", "direct", "counter", "set_piece", "other"]

    # One shared x-scale. Two panels auto-scaled to their own maximum make a
    # 0.29 bar look identical to a 1.05 bar, which inverts the comparison the
    # page exists to make.
    both = {
        team_id: sequence_typology(events, team_id).set_index("type")
        for team_id in (HOME_ID, AWAY_ID)
    }
    scale_max = (
        max([float(frame["xG"].max()) for frame in both.values() if not frame.empty] or [0.1])
        * 1.45
    )
    # A route neither side used is an empty row on both panels; drop it from both.
    order = [
        key
        for key in order
        if any(
            key in frame.index and float(frame.loc[key, "sequences"]) > 0 for frame in both.values()
        )
    ] or order[:1]

    # One butterfly, not two panels: the route in the middle, each side's xG
    # out to its own edge on one scale, so the comparison the page exists for
    # -- which way each side was dangerous -- is a glance across one row.
    labels["other"] = "Short attack"
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.62])
    ax.axis("off")
    peak = scale_max / 1.45 or 0.1
    gap = 0.11
    for i, key in enumerate(order):
        y = len(order) - i
        ax.text(
            0,
            y,
            labels[key],
            ha="center",
            va="center",
            color=TEXT,
            fontsize=11.5,
            fontweight="bold",
        )
        for team_id, sign in ((HOME_ID, -1), (AWAY_ID, 1)):
            frame = both[team_id]
            row = frame.loc[key] if key in frame.index else None
            value = float(row["xG"]) if row is not None else 0.0
            count = int(row["sequences"]) if row is not None else 0
            goals_n = int(row.get("goals", 0) or 0) if row is not None else 0
            width = 0.40 * value / peak
            colour = HOME if team_id == HOME_ID else AWAY
            ax.barh(y, sign * width, left=sign * gap, height=0.56, color=colour, alpha=0.92)
            edge = sign * (gap + width + 0.012)
            ha = "left" if sign > 0 else "right"
            ax.text(
                edge,
                y + 0.10,
                f"{value:.2f} xG" + ("  ★" * goals_n),
                ha=ha,
                va="center",
                color=TEXT,
                fontsize=11,
                fontweight="bold",
            )
            ax.text(
                edge,
                y - 0.22,
                f"{count} possession{'' if count == 1 else 's'}",
                ha=ha,
                va="center",
                color=MUTED,
                fontsize=8.5,
            )
    ax.set_xlim(-0.68, 0.68)
    ax.set_ylim(0.35, len(order) + 1.0)
    for team_id, x in ((HOME_ID, -0.32), (AWAY_ID, 0.32)):
        frame = both[team_id]
        colour = HOME if team_id == HOME_ID else AWAY
        ax.text(
            x,
            len(order) + 0.85,
            TEAM_NAME[team_id].upper(),
            color=colour,
            ha="center",
            fontsize=13,
            fontweight="bold",
        )
        if not frame.empty and float(frame["xG"].sum()) > 0:
            best = frame["xG"].idxmax()
            ax.text(
                x,
                len(order) + 0.55,
                f"Most dangerous: {labels.get(best, best).lower()} "
                f"({frame.loc[best, 'share_of_xG']:.0f}% of xG)",
                color=MUTED,
                ha="center",
                fontsize=9,
            )
    fig.text(
        0.06,
        0.07,
        "★ = a goal from that route · one scale for both sides, so the longest bar is "
        "the most dangerous route on the pitch",
        color=MUTED,
        fontsize=8.5,
    )

    fig.text(
        0.945,
        0.035,
        "FULL VISUAL REDESIGN \u00b7 REAL MATCH DATA",
        ha="right",
        fontsize=8,
        color=NEUTRAL,
    )
    return save(fig, "45_sequence_types.png")


def _goal_sequence(annotated, goal_row, possessions=None):
    """The scoring side's own touches in the possession a goal ended, in order.

    Passes and carries that reached a team-mate, plus the shot itself. Events by
    the opponent inside the same possession window (a clearance that dropped to
    the scorer, say) are not part of the build-up and are left out. A goal
    scored from a second ball is traced back through the opponent's touch to
    the possession that built it, as goal_origin_chains does.
    """
    from football_analysis.metrics.match_metrics import goal_build_possession

    goal_id = int(goal_row["possession_id"])
    built_id = goal_build_possession(possessions, goal_id, goal_row["team_id"])
    window = annotated[annotated["possession_id"].between(built_id, goal_id)]
    window = window[window["team_id"].eq(goal_row["team_id"])]
    shot = window[as_bool(window["is_goal"])].tail(1)
    moves = window[window["type"].astype(str).isin(["Pass", "Carry"])].dropna(
        subset=["x", "y", "end_x", "end_y"]
    )
    moves = moves[moves["outcome"].astype(str).str.lower().eq("successful")]
    return moves, shot


def goal_origins(events):
    """The attack behind every goal, drawn on the pitch it travelled over."""
    rb = report_board
    chains = goal_origin_chains(events, HOME_ID, AWAY_ID)
    count = len(chains)
    gifts = as_bool(events.get("is_own_goal", pd.Series(False, index=events.index))).any()
    longest = chains.loc[chains["passes"].astype(int).idxmax()] if count else None
    if not count:
        title = "Only own goals were scored" if gifts else "No goals were scored"
    elif int(longest["passes"]) >= 8:
        title = f"{_surname(str(longest['scorer']))} finished a {int(longest['passes'])}-pass move"
    else:
        title = "How the goal was made" if count == 1 else f"How the {count} goals were made"
    fig, y = rb.open_page(
        "Goals",
        title,
        "Each goal from where the attack began. The numbers follow the ball, and the filled circle is the shot.",
        "Own goals are not drawn." if count or gifts else "",
    )
    if not count:
        return save(fig, "46_goal_origins.png")
    _sides_key(
        fig,
        y - 0.006,
        [(_team_mark_color(HOME_ID), HOME_NAME), (_team_mark_color(AWAY_ID), AWAY_NAME)],
    )
    annotated, possessions = build_possessions(events)
    goals = annotated[as_bool(annotated["is_goal"]) & ~as_bool(annotated["is_own_goal"])]
    goals = play_order(goals.dropna(subset=["possession_id"]))

    rows_n = 1 if count <= 3 else 2
    columns = int(np.ceil(count / rows_n))
    left, wide, bottom, tall = 0.345, 0.630, 0.040, 0.925
    cell_w, cell_h = wide / columns, tall / rows_n
    small = columns > 3
    caption, gap = 0.142 if small else 0.112, 0.018
    pitch_h = cell_h - caption - gap
    shape = 9 / 16 * (PITCH_WIDTH + 3) / (PITCH_LENGTH + 3)
    pitch_w = min(pitch_h * shape, cell_w - gap)
    pitch_h = pitch_w / shape
    for index, (row, goal) in enumerate(zip(chains.itertuples(), goals.itertuples())):
        r, c = divmod(index, columns)
        x0, top = left + cell_w * c, bottom + tall - r * cell_h
        colour = _team_mark_color(int(row.team_id))
        ax, inch = _report_pitch(
            fig,
            [x0, top - pitch_h, pitch_w, pitch_h],
            -1.5,
            PITCH_LENGTH + 1.5,
            PITCH_WIDTH / 2 + 1.5,
        )
        ax.set_anchor("NW")
        moves, shot = _goal_sequence(annotated, goal._asdict(), possessions)
        radius = (0.088 if small else 0.105) / inch
        starts = np.column_stack(attack_xy(moves["x"], moves["y"])) if len(moves) else []
        ends = np.column_stack(attack_xy(moves["end_x"], moves["end_y"])) if len(moves) else []
        for start, end in zip(starts, ends):
            _move(ax, tuple(start), tuple(end), colour, 1.5, 0.9, 4, 8)
        if len(shot):
            gx, gy = (float(v[0]) for v in attack_xy(shot["x"].to_numpy(), shot["y"].to_numpy()))
            if len(ends):
                ax.plot(
                    [ends[-1][0], gx], [ends[-1][1], gy], color=rb.INK, lw=1.3, ls=":", zorder=5
                )
            rb.disc(ax, gx, gy, radius * 1.15, colour, rb.INK, 2.2, zorder=8)
        # The first and last touch are always numbered; one that would sit on a number
        # already there is a plain dot, so a long move stays readable.
        numbered = []
        for step in sorted(range(1, len(starts) + 1), key=lambda n: (n not in (1, len(starts)), n)):
            start = starts[step - 1]
            crowded = [np.hypot(*(start - other)) < 2.1 * radius for other in numbered]
            if len(shot):
                crowded.append(np.hypot(start[0] - gx, start[1] - gy) < 2.2 * radius)
            if any(crowded):
                rb.disc(ax, *start, radius * 0.35, colour, colour, 1.0, zorder=5.5, clip=False)
                continue
            numbered.append(start)
            rb.disc(ax, *start, radius, rb.PAGE, colour, 1.3, zorder=6 + step * 0.01, clip=False)
            ax.text(
                *start,
                str(step),
                color=rb.INK,
                fontsize=7.5 if small else 9,
                fontweight="bold",
                ha="center",
                va="center_baseline",
                zorder=6.005 + step * 0.01,
            )

        # A goal from the spot or straight from a free kick has no build-up to draw, and
        # "0 passes, 0 s" read as a missing chain.
        tokens = str(getattr(goal, "qualifier_names", "")).lower()
        direct = (
            "Penalty"
            if "'penalty'" in tokens
            else "Direct free kick"
            if "directfreekick" in tokens
            else ""
        )
        first = str(moves["qualifier_names"].iloc[0]).lower() if len(moves) else ""
        restart = next(
            (
                f"Began with a {name}"
                for tag, name in (
                    ("freekicktaken", "free kick"),
                    ("cornertaken", "corner"),
                    ("throwin", "throw-in"),
                    ("goalkick", "goal kick"),
                )
                if tag in first
            ),
            "Short attack",
        )
        route = {
            "build_up": "Built from the back",
            "sustained": "Sustained attack",
            "direct": "Direct attack",
            "counter": "Counter-attack",
            "set_piece": restart if restart != "Short attack" else "Set piece",
            "other": "Quick attack"
            if "recover" in str(row.started_from)
            else restart
            if "restart" in str(row.started_from)
            else "Short attack",
        }.get(str(row.sequence_type), str(row.sequence_type).replace("_", " ").capitalize())
        passes = int(row.passes)
        assist = str(getattr(goal, "assist_player", "") or "")
        worth = pd.to_numeric(getattr(goal, "xG", None), errors="coerce")
        body = {"RightFoot": "right foot", "LeftFoot": "left foot", "Head": "header"}.get(
            str(getattr(goal, "body_part", "") or ""), ""
        )
        made = f"{passes} pass{'' if passes == 1 else 'es'}, {float(row.duration):.0f} seconds"
        made = "" if direct else made
        helped = f"Assist: {_surname(assist)}" if assist and assist.lower() != "nan" else ""
        value = f"{float(worth):.2f} xG" if pd.notna(worth) else ""
        # Four narrow columns stack what three wide ones say on one line.
        rows_ = [[direct or route], [made], [helped], [body, value]]
        rows_ = rows_ if small else [[direct or route, made], [helped, body, value]]
        lines = [(_name_at(row.scorer, row.minute) or "Goal", rb.INK, 15, "bold")] + [
            ("  ·  ".join(part for part in parts if part), rb.SOFT, 12, "normal") for parts in rows_
        ]
        at = top - pitch_h - 0.018
        for text, ink, size, weight in (line for line in lines if line[0]):
            size = rb.fit(fig, text, size, cell_w - 0.012, fontweight=weight)
            fig.text(x0 + 0.004, at, text, color=ink, fontsize=size, fontweight=weight, va="center")
            at -= 0.027 if weight == "bold" else 0.0235
    return save(fig, "46_goal_origins.png")


def unlocking_the_block(events, team_id, opponent_id, number):
    """Receptions in the pocket in front of the opponent's defensive line."""
    pockets = receptions_between_lines(events, team_id, opponent_id)
    switches = switches_of_play(events, team_id)
    tempo = time_to_progress(events, team_id)

    fig, pitch, side = pitch_axes(
        f"Unlocking the Block \u00b7 {TEAM_NAME[team_id]}",
        "Passes received just in front of the opponent's defensive line \u00b7 through a block, not around it",
    )
    draw_long_pitch(pitch)
    team_mark = _team_mark_color(team_id)

    if not pockets.empty:
        px, py = attack_xy(pockets["x"], pockets["y"])
        pitch.scatter(
            px,
            py,
            s=52,
            marker="o",
            facecolors=team_mark,
            edgecolors=BG,
            linewidths=0.9,
            alpha=0.9,
            zorder=6,
        )
        # The estimated line the receptions were taken behind.
        mean_line = float(pockets["line_height"].mean())
        line_y = mean_line * PITCH_LENGTH / 100.0
        pitch.plot(
            [-PITCH_WIDTH / 2, PITCH_WIDTH / 2],
            [line_y, line_y],
            color=EVENT_NEUTRAL,
            lw=1.1,
            ls=(0, (5, 4)),
            alpha=0.7,
            zorder=3,
        )
        pitch.text(
            PITCH_WIDTH / 2,
            line_y + 0.8,
            "avg line",
            color=MUTED,
            fontsize=6.4,
            ha="right",
            va="bottom",
        )
        # Neither mark said what it was: one dot is a single reception, and
        # "avg line" alone does not tell the reader whose line it is.
        pitch_legend(
            pitch,
            [
                ("o", team_mark, "Reception in the pocket"),
                ("_", EVENT_NEUTRAL, f"{TEAM_NAME[opponent_id]} average defensive line"),
            ],
            ncol=2,
        )

    side_title(side, "PLAYING THROUGH")
    side_kpis(
        side,
        [
            ("Receptions in pocket", f"{len(pockets)}"),
            ("Switches of play", f"{len(switches)}"),
            ("Reached final third", f"{tempo['reach_rate']:.0f}%"),
        ],
        start=0.82,
        gap=0.13,
    )

    side.text(0.08, 0.40, "TEMPO", color=MUTED, fontsize=7.5, fontweight="bold")
    side.text(0.08, 0.355, "Median regain to final third", color=TEXT, fontsize=8, va="center")
    side.text(
        0.92,
        0.355,
        f"{tempo['median_seconds']:.1f}s",
        color=TEXT,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="center",
    )

    if not pockets.empty:
        receivers = pockets[pockets["player"] != ""]["player"].value_counts().head(4)
        side.text(
            0.08, 0.28, "MOST OFTEN IN THE POCKET", color=MUTED, fontsize=7.5, fontweight="bold"
        )
        for index, (name, count) in enumerate(receivers.items()):
            y = 0.235 - index * 0.048
            side.text(0.08, y, _surname(name)[:14], color=TEXT, fontsize=8, va="center")
            side.text(
                0.92,
                y,
                str(int(count)),
                color=TEXT,
                fontsize=8.5,
                fontweight="bold",
                ha="right",
                va="center",
            )
    return save(fig, f"{number:02d}_unlocking_{_team_slug(team_id)}.png")


def press_and_rest(events):
    """What each side won the ball high from, and what losing it cost."""
    rb = report_board
    lost = {team: turnover_events(events, team) for team in (HOME_ID, AWAY_ID)}
    # The frame marks a shot up to 15 seconds later; this board and the article say twelve.
    hurt = {team: int(frame["seconds_to_shot"].le(12).sum()) for team, frame in lost.items()}
    told = max(hurt, key=hurt.get)
    title = (
        f"{hurt[told]} of {TEAM_NAME[told]}'s {len(lost[told])} losses of the ball led to a shot"
        if hurt[told]
        else "No loss of the ball led to a quick shot"
    )
    fig, _ = rb.open_page(
        "Winning and losing the ball",
        title,
        "What the other side did just before each ball won back high, and what happened after losing it.",
        "Won back high: in open play, in the 40% of the pitch nearest the other goal. "
        "Second ball: the loose ball after a long pass or a restart.",
    )
    listed = {team: pressing_triggers(events, team) for team in (HOME_ID, AWAY_ID)}
    step = min(0.440 / max([min(len(t), 6) for t in listed.values()] + [1]), 0.110)
    words = {
        "opponent pass": "a pass",
        "loose touch": "a loose touch",
        "error": "an error",
        "clearance": "a clearance",
        "interception": "an interception",
        "tackle": "a tackle",
        "challenge": "a missed tackle",
        "blockedpass": "a blocked pass",
        "dispossessed": "a lost dribble",
        "dribble attempt": "a dribble",
        "backward pass": "a backward pass",
        "throw-in": "a throw-in",
        "goal kick": "a goal kick",
        "aerial": "a header duel",
        "ballrecovery": "a loose ball",
    }
    most = max([int(t["regains"].max()) for t in listed.values() if len(t)] or [1])
    for k, team in enumerate((HOME_ID, AWAY_ID)):
        left, wide = 0.345 + k * 0.325, 0.290
        colour = _team_mark_color(team)
        _team_heading(fig, left, 0.936, team, wide)
        triggers = listed[team]
        covered = int(triggers["regains"].sum()) if len(triggers) else 0
        rb.heading(fig, left, 0.862, "Won it back high after")
        shown = triggers.head(6)
        if shown.empty:
            fig.text(
                left, 0.810, "No ball won back high", color=rb.SOFT, fontsize=13.5, va="center"
            )
        else:
            rows = [
                (words.get(str(t), str(t)).capitalize(), int(n))
                for t, n in zip(shown["trigger"], shown["regains"])
            ]
            tall = step * len(rows)
            rb.bar_list(fig, [left, 0.836 - tall, wide, tall], rows, colour, " times", most=most)
            note = f"{covered} of {len(high_regain_events(events, team))} followed something the other side did"
            size = rb.fit(fig, note, 12, wide)
            fig.text(left, 0.818 - tall, note, color=rb.SOFT, fontsize=size, va="center")
            if len(triggers) > len(shown):
                note = f"The {len(shown)} most frequent of {len(triggers)} are shown"
                fig.text(left, 0.792 - tall, note, color=rb.SOFT, fontsize=size, va="center")
        second = second_ball_recovery(events, team)
        rb.heading(fig, left, 0.300, "After losing it")
        _figure_rows(
            fig,
            left,
            0.250,
            wide,
            [
                ("Times they lost it in open play", f"{len(lost[team])}"),
                ("Led to a shot within 12 seconds", f"{hurt[team]}"),
                (
                    "Second balls won",
                    f"{second['won']} of {second['contests']} ({second['win_rate']:.0f}%)",
                ),
            ],
            0.056,
        )
    return save(fig, "49_press_triggers.png")


def non_pitch_pages(events, xg, team_metrics):
    """Render the xG page and the chart-only page that lives in visual_redesign_preview.

    The shot-profile, ball-touches and advanced-metrics pages used to be built
    here too. All three repeated rows of the post-match dashboard in a
    different arrangement, so they were dropped and their unique rows folded
    into that one page.
    """
    base.OUT_DIR = OUT
    sources = {
        "01_xg_flow.png": xg_flow(events),
        "15_xt_per_minute.png": base.xt_per_minute(events),
    }
    result = {}
    for filename, src in sources.items():
        dst = OUT / filename
        if src != dst:
            shutil.copy2(src, dst)
            src.unlink(missing_ok=True)
        result[filename] = dst
    return result


def build_pdf(
    paths: list[Path],
    events: pd.DataFrame | None = None,
    xg: pd.DataFrame | None = None,
    team_metrics: pd.DataFrame | None = None,
    player_metrics: pd.DataFrame | None = None,
):
    """Build one connected tactical report followed by the full player appendix."""
    if any(value is None for value in [events, xg, team_metrics, player_metrics]):
        loaded_events, _players, loaded_xg, loaded_team_metrics, loaded_player_metrics = load_all()
        events = loaded_events if events is None else events
        xg = loaded_xg if xg is None else xg
        team_metrics = loaded_team_metrics if team_metrics is None else team_metrics
        player_metrics = loaded_player_metrics if player_metrics is None else player_metrics

    from football_analysis.reports.tactical_pdf_report import build_tactical_pdf

    return build_tactical_pdf(
        paths,
        OUT / "full_visual_redesign_real_data.pdf",
        events,
        xg,
        team_metrics,
        player_metrics,
        {
            "home_id": HOME_ID,
            "away_id": AWAY_ID,
            "home_name": HOME_NAME,
            "away_name": AWAY_NAME,
            "home_color": HOME,
            "away_color": AWAY,
            "score": MATCH_SCORE,
            "date": events.attrs.get("match_date", ""),
            # What the cover names beyond the scoreline. Read with defaults, so
            # a renderer configured before these existed still builds a report.
            **{
                key: globals().get("_MATCH_INFO", {}).get(key)
                for key in (
                    "venue",
                    "managers",
                    "formations",
                    "round_name",
                    "home_form",
                    "away_form",
                )
            },
            "home_kit": (globals().get("_KIT_COLORS") or (None, None))[0],
            "away_kit": (globals().get("_KIT_COLORS") or (None, None))[1],
        },
    )


_CATALOG_DISPLAY_TITLES = {
    "xg_flow": "xG Flow",
    "match_statistics": "Match Statistics",
    "goalkeeper_saves": "Goalkeeper Saves & Goals Prevented",
    "dominating_zones": "Territory Dominance (15-Zone Pitch)",
    "transition_outcomes": "Transition Outcomes",
    "game_state_splits": "Game State Splits",
    "match_momentum": "Match Momentum",
    "set_pieces": "Set-Piece Summary",
    "defensive_shape": "Defensive Shape Over Time",
    "action_value": "Action Value (VAEP)",
    "finishing_quality": "Finishing Quality (xG vs. xGOT)",
    "goal_origins": "Goal Origins & Buildup",
    "press_triggers": "Pressing Triggers & Rest Defence",
    "player_progression_creation": "Player Progression & Creation",
    "possession_funnel": "Possession Funnel",
    "entry_routes": "Entry Routes & Corridors",
    "history_territory_chances": "Season Context: Territory vs. Chances",
    "history_pressing_risk": "Season Context: Pressing & Risk",
    "pressing_timeline": "Pressing Timeline (PPDA)",
    "control_and_points": "Field Control & Expected Points",
    "creation_corridors": "Creation Corridors & Half-Spaces",
    "shot_zones_map": "Shot Zones & Finishing Map",
    "high_turnovers_errors": "High Turnovers & Forced Errors",
    "xpass_risk_reward": "xPass Risk vs. Reward Matrix",
    "crosses_cutbacks": "Crosses & Cutbacks Atlas",
    "carries_progression": "Inferred Carries vs. Passes Progression",
    "pass_archetypes": "Pass Archetypes Share (8 Clusters)",
    "counterpress_5s": "Counterpress 5-Second Window",
    "buildup_tempo": "Build-Up Speed, Directness & Phase Flow",
    "set_piece_routines": "Set-Piece Routine Map",
    "gk_distribution": "GK Sweeper & Distribution Map",
}

_ACRONYMS = {
    "xg": "xG",
    "xt": "xT",
    "xa": "xA",
    "xgot": "xGOT",
    "xpass": "xPass",
    "vaep": "VAEP",
    "ppda": "PPDA",
    "gk": "GK",
    "fk": "FK",
    "1h": "(1H)",
    "2h": "(2H)",
    "and": "&",
}


def _format_catalog_title(title_source: str) -> str:
    key = title_source.lower().strip()
    if key in _CATALOG_DISPLAY_TITLES:
        return _CATALOG_DISPLAY_TITLES[key]
    for prefix, label in (
        ("shot_map_", "Shot Map — "),
        ("xt_map_", "xT Map — "),
        ("pass_map_", "Pass Map — "),
        ("pass_network_", "Pass Network — "),
        ("defensive_activity_", "Defensive Activity — "),
        ("box_entries_", "Box Entries — "),
        ("high_regains_", "High Regains — "),
    ):
        if key.startswith(prefix):
            raw_rest = title_source[len(prefix) :].replace("_", " ").replace("-", " ").split()
            rest = " ".join(_ACRONYMS.get(tok.lower(), tok.capitalize()) for tok in raw_rest)
            return f"{label}{rest}"
    words = title_source.replace("_", " ").replace("-", " ").split()
    return " ".join(_ACRONYMS.get(w.lower(), w.title()) for w in words)


def build_catalog(paths: list[Path]):
    rows = []
    for order, path in enumerate(paths, start=1):
        stem = path.stem
        prefix, separator, remainder = stem.partition("_")
        if separator and re.fullmatch(r"\d+[a-z]?", prefix, flags=re.IGNORECASE):
            number = prefix
            title_source = remainder
        else:
            # Player radar/dossier exports use the player's display name directly.
            number = f"P{order:02d}"
            title_source = stem
        try:
            file_name = path.relative_to(OUT.resolve()).as_posix()
        except ValueError:
            file_name = path.name
        rows.append(
            {
                "_order": order,
                "number": number,
                "title": _format_catalog_title(title_source),
                "file": file_name,
                "has_pitch": any(
                    token in stem
                    for token in [
                        "shot_map",
                        "pass_network",
                        "pass_map",
                        "xt_map",
                        "danger",
                        "zone14",
                        "progressive",
                        "crosses",
                        "defensive_activity",
                        "average_positions",
                        "dominating",
                        "box_entries",
                        "high_regains",
                        "pass_targets",
                        "transition_outcomes",
                        "creation_corridors",
                        "shot_zones_map",
                        "high_turnovers",
                        "carries_progression",
                        "counterpress_5s",
                        "set_piece_routines",
                        "gk_distribution",
                    ]
                ),
            }
        )
    catalog = pd.DataFrame(rows).sort_values("_order").drop(columns="_order")
    catalog.to_csv(OUT / "visual_catalog.csv", index=False, encoding="utf-8-sig")
    return catalog


# How many player radars the report carries per side. Every participant is
# still exported to the team folders; this is only what reaches the PDF.
PDF_RADARS_PER_TEAM = 5


def player_pizzas(events: pd.DataFrame, players: pd.DataFrame | None = None) -> list[Path]:
    """Export every player's radar, and return the five per side for the report."""
    from football_analysis.visuals.player_radar import export_player_radars

    info = {
        "home_id": HOME_ID,
        "away_id": AWAY_ID,
        "home_name": HOME_NAME,
        "away_name": AWAY_NAME,
        "home_color": HOME,
        "away_color": AWAY,
        "score": MATCH_SCORE,
    }
    # The squad is handed down rather than left to be found on disk. The radar
    # falls back to reading players.csv out of the folder it writes into, which
    # the dark package has and the light one did not, so every light radar lost
    # its position and printed the player's substitution role instead — "sub_out"
    # where the black copy of the same player said "Defensive midfielder".
    ranking = export_player_radars(events, info, str(OUT), dpi=135, squad=players)

    # Every participant's radar is written to disk — the folders are the
    # reference and the article picks its own three a side from them. The
    # report carries the five that mattered most per team instead of all
    # thirty-odd, which was half the document.
    source_root = OUT / "player_radars"
    exported = []
    for side, team in (("home", HOME_NAME), ("away", AWAY_NAME)):
        team_dir = source_root / team.replace(" ", "_")
        if not team_dir.exists():
            team_dir = source_root / team
        if not team_dir.exists():
            continue
        best = [name for name, _rating in (ranking or {}).get(side, [])][:PDF_RADARS_PER_TEAM]
        for name in best:
            candidate = team_dir / (str(name).replace(" ", "_") + ".png")
            if candidate.exists():
                exported.append(candidate)
                continue
            wanted = str(name).replace(" ", "_").lower()
            match = next((f for f in team_dir.glob("*.png") if f.stem.lower() == wanted), None)
            if match is not None:
                exported.append(match)
    return exported


from football_analysis.metrics.prepare import (  # noqa: E402,F401
    _corrected_xgot,
    prepare_match_frames,
    shot_counts_from_events,
)
from football_analysis.pipeline.package_io import transactional_package


@transactional_package
def generate_match_package(
    events: pd.DataFrame,
    players: pd.DataFrame,
    xg: pd.DataFrame,
    team_metrics: pd.DataFrame,
    player_metrics: pd.DataFrame,
    match_info: dict,
    output_dir: Path | str,
    *,
    clean: bool = True,
) -> dict:
    """Generate the production AMOLED package for any parsed fixture."""
    configure_match(match_info, output_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    # One preparation step for every artefact (see metrics/prepare.py). The
    # decorator staged the raw events.csv before this ran, so the prepared
    # events replace it: the file shipped beside the boards must carry the xT
    # the boards were drawn from.
    prepared = prepare_match_frames(events, players, xg, team_metrics, player_metrics, match_info)
    events, players, xg = prepared.events, prepared.players, prepared.xg
    team_metrics, player_metrics = prepared.team_metrics, prepared.player_metrics
    events.to_csv(OUT / "events.csv", index=False, encoding="utf-8-sig")
    if clean:
        for pattern in ("*.png", "*.pdf", "board_text.json", printed.PRINTED_NAME):
            for old in OUT.glob(pattern):
                old.unlink(missing_ok=True)
        for generated_dir in (OUT / "player_radars", OUT / "comparisons"):
            if generated_dir.exists():
                shutil.rmtree(generated_dir)
    base.theme()
    # Persist it beside the other frames. The documents were built from the
    # corrected value while xg.csv kept the old one, so anything re-reading the
    # folder — the tests, a second render, the article — disagreed with the PDF
    # it sat next to.
    xg.to_csv(OUT / "xg.csv", index=False, encoding="utf-8-sig")
    team_metrics.to_csv(OUT / "team_advanced_metrics.csv", index=False, encoding="utf-8-sig")
    player_metrics.to_csv(OUT / "player_sequence_metrics.csv", index=False, encoding="utf-8-sig")
    # The squad too. It is what carries each player's position, and anything
    # reading the folder back — the radars first among them — has no other
    # source for it. The light package went without one and its radars named
    # every substitute "sub_out".
    players.to_csv(OUT / "players.csv", index=False, encoding="utf-8-sig")
    # The fixture's identity, next to the frames it describes. Without it the
    # output folder held every number about the match and no record of which
    # match it was, so nothing downstream could re-render from it.
    (OUT / "match_info.json").write_text(
        json.dumps(match_info, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    # The match's facts record: every per-match number at full precision, from
    # the same prepared frames the boards read. The boards, cover, poster and article
    # read it; a failure here is reported and they fall back to computing.
    try:
        from football_analysis.metrics.facts import write_facts

        write_facts(prepared, OUT)
        # Written before any board is drawn: the boards read it.
        use_package_facts()
    except Exception as exc:
        print(f"  ! facts.json was not written: {exc!r}")
    # A fingerprint of the raw events. WhoScored revises events after a match,
    # so a rebuild can publish different numbers from the same fixture (a PPDA
    # of 5.40 became 5.68 between two builds of Arsenal v Hull). The package
    # wrapper carries the old fingerprint into the staging folder, to compare
    # against here before it is replaced.
    from football_analysis.metrics.facts import events_record

    _new = events_record(events)
    _fp_path = OUT / "events_fingerprint.json"
    try:
        _old = json.loads(_fp_path.read_text(encoding="utf-8"))
        # A fingerprint written before 2026-12-22 has no "detail" to compare.
        if any(_old.get(key, _new[key]) != _new[key] for key in ("sha1", "detail")):
            print(
                f"  ! the events changed since the last build ({_old.get('rows')} rows then, "
                f"{len(events)} now): published numbers may move"
            )
    except Exception:
        pass
    _fp_path.write_text(json.dumps(_new), encoding="utf-8")
    generated = non_pitch_pages(events, xg, team_metrics)
    # xT per minute is drawn by non_pitch_pages but no longer published.
    for _dropped in ("15_xt_per_minute.png",):
        _p = generated.get(_dropped)
        if _p is not None:
            Path(_p).unlink(missing_ok=True)
    plt.close("all")
    gc.collect()
    paths = [
        generated["01_xg_flow.png"],
        match_statistics(prepared),
        shot_map(events, xg, HOME_ID, 2),
        shot_map(events, xg, AWAY_ID, 3),
        pass_network(events, players, HOME_ID, 5, 1),
        pass_network(events, players, HOME_ID, 5, 2),
        pass_network(events, players, AWAY_ID, 6, 1),
        pass_network(events, players, AWAY_ID, 6, 2),
        xt_map(events, HOME_ID, 7),
        xt_map(events, AWAY_ID, 8),
        pass_map(events, HOME_ID, 9),
        pass_map(events, AWAY_ID, 10),
        gk_saves(events, xg, players),
        # November 2026 review: 56 boards became about 33. Dropped because
        # another board already carries the finding, or because a lay reader
        # could not read it: zone 14 (box entries and entry routes carry it),
        # xT per minute and progressive passes (the xT maps), attacking zones
        # (dominating zones), pass targets (pass maps and networks), the PPDA
        # bars and press radar (pressing timeline), player sequence leaders and
        # playing through the lines (VAEP), pass sonar (hard to read), pitch
        # control (its shading followed the goalkeepers, not the space held)
        # and sequence types (the possession funnel).
        # Crosses were dropped earlier: nine deliveries drew two arrows on an
        # otherwise empty pitch, and the crossing totals sit on the posters.
        defensive_activity(events, HOME_ID, 20),
        defensive_activity(events, AWAY_ID, 21),
        dominating_zones(events),
        box_entries(events, HOME_ID, 25),
        box_entries(events, AWAY_ID, 26),
        high_regains(events, HOME_ID, 27),
        high_regains(events, AWAY_ID, 28),
        pressing_timeline(events),
        transition_outcomes(events),
        game_state(events, team_metrics),
        momentum(events),
        control_and_points(events),
        creation_corridors_map(events),
        shot_zones_map(events),
        high_turnovers_errors_map(events, match_info),
        set_pieces(events),
        finishing_quality(events),
        shape_over_time(events),
        action_value_leaders(events),
        goal_origins(events),
        press_and_rest(events),
    ]
    # Role profiles supersede the old pizza/radar export in new packages.
    from football_analysis.visuals.insight_visuals import build_insight_visuals

    new_paths, _insights = build_insight_visuals(events, players, match_info, OUT)
    # The insight boards the review folded into others: involvement value and
    # shot quality (VAEP and the finishing board), possession speed and regain
    # speed (transition outcomes), loss consequences (transition outcomes) and
    # substitution windows (the momentum board marks the changes).
    dropped = {
        "51_player_involvement_value.png",
        "52_player_shot_quality.png",
        "53_possession_speed_value.png",
        "54_regain_speed.png",
        "60_loss_consequences.png",
        "61_substitution_windows.png",
    }
    for path in list(new_paths):
        if Path(path).name in dropped:
            Path(path).unlink(missing_ok=True)
            new_paths.remove(path)
    paths.extend(new_paths)
    # 8 event-data tactical extension visuals (xPass risk/reward, crosses & cutbacks,
    # inferred carries, pass archetypes, 5s counterpress, build-up tempo & phase flow,
    # set-piece routines, GK sweeper & distribution).
    try:
        from football_analysis.visuals.tactical_extensions import build_extension_visuals

        ext_info = dict(match_info or {})
        ext_info.setdefault("home_id", HOME_ID)
        ext_info.setdefault("away_id", AWAY_ID)
        ext_info.setdefault("home_name", HOME_NAME)
        ext_info.setdefault("away_name", AWAY_NAME)
        ext_info.setdefault("home_color", HOME)
        ext_info.setdefault("away_color", AWAY)
        ext_info.setdefault("score", MATCH_SCORE)
        ext_paths = build_extension_visuals(events, players, ext_info, OUT)
        paths.extend(ext_paths)
    except Exception as exc:
        print(f"  ! tactical extensions skipped — {type(exc).__name__}: {exc}")
    events.attrs["match_date"] = match_info.get("date", "")
    paths = sorted({path.resolve() for path in paths}, key=lambda path: path.name)
    from football_analysis.visuals.visual_numbering import number_visuals

    renumbered = number_visuals(paths, OUT, events.attrs.get("chart_contracts", {}))
    rename_map = {a.name: b.name for a, b in zip(paths, renumbered) if a.name != b.name}
    # The boards were recorded under the names they were saved with.
    printed.rename(rename_map)
    base.sync_board_text(OUT, drop={"15_xt_per_minute.png", *dropped}, rename=rename_map)
    paths = renumbered
    catalog = build_catalog(paths)
    # The article PDF is the publication. The board-by-board report used to be
    # rendered here first and then overwritten by the article: a full PDF built
    # in every package only to be thrown away, and left standing as if it were
    # the article whenever anything before render_pdf failed. It is now built
    # only when the article PDF is missing at the end.
    pdf = OUT / "full_visual_redesign_real_data.pdf"
    if pdf.exists():
        pdf.unlink()
    try:
        from football_analysis.reports.tactical_pdf_report import build_cover_page

        build_cover_page(OUT, events, xg, team_metrics, player_metrics, match_info)
    except Exception as error:
        print(f"  ! cover page not written — {type(error).__name__}: {error}")
    # The five-slide story carousel replaced the four dashboard posters in the
    # November 2026 review. The dashboards stay as the fallback, so a package
    # never ships without posters.
    try:
        from football_analysis.prose.publication_v2 import cover_headline
        from football_analysis.visuals.poster_story import build_story_posters

        try:
            headline = cover_headline(events, xg, team_metrics, player_metrics, match_info, OUT)
        except Exception:
            headline = f"{HOME_NAME} {MATCH_SCORE} {AWAY_NAME}"
        posters = build_story_posters(
            events,
            xg,
            players,
            match_info,
            OUT,
            home_color=HOME,
            away_color=AWAY,
            score=MATCH_SCORE.replace("-", "—"),
            competition=str(match_info.get("competition") or "MATCH ANALYSIS"),
            date=str(match_info.get("date") or ""),
            headline=headline,
        )
    except Exception as error:
        print(
            f"  ! story posters not written ({type(error).__name__}: {error}); using the dashboards"
        )
        from football_analysis.visuals.poster_dashboard import build_match_posters

        posters = build_match_posters(
            events,
            xg,
            team_metrics,
            player_metrics,
            players,
            out_dir=OUT,
            home_id=HOME_ID,
            away_id=AWAY_ID,
            home_name=HOME_NAME,
            away_name=AWAY_NAME,
            home_color=HOME,
            away_color=AWAY,
            score=MATCH_SCORE.replace("-", "—"),
            competition=str(match_info.get("competition") or "MATCH ANALYSIS"),
            match_date=str(match_info.get("date") or ""),
        )
    # The same match on one 1:1 page, for timelines that crop to a square.
    from football_analysis.visuals.poster_square import build_square_poster

    build_square_poster(events, xg, team_metrics, match_info, OUT)

    # The publishable read, beside the reference report. Never fatal: a package
    # that cannot write its article still has every visual and the PDF.
    from football_analysis.prose.match_article import build_match_article

    article = build_match_article(
        events, xg, team_metrics, player_metrics, match_info, OUT, players
    )
    printed.flush(OUT)
    if not pdf.exists():
        print("  ! article PDF missing — writing the board-by-board report in its place")
        pdf = build_pdf(paths, events, xg, team_metrics, player_metrics)

    print(f"Generated {len(paths)} full redesigned visuals")
    print(f"Pitch visuals: {int(catalog['has_pitch'].sum())}")
    print(f"Posters: {len(posters)}")
    print(f"Article: {article}" if article else "Article: not written")
    print(f"PDF: {pdf}")
    result = {
        "visuals": paths,
        "catalog": OUT / "visual_catalog.csv",
        "pdf": pdf,
        "posters": posters,
        "article": article,
        "output_dir": OUT,
    }

    # The light copy belongs here, not in the collector that used to call it.
    # Re-rendering a fixture from its saved frames only rebuilt the black
    # package, so a corrected report could sit next to a light one carrying
    # numbers fixed weeks earlier, and nothing said so.
    #
    # The theme is fixed when visualization_components is first imported, so
    # this runs in a child process. That child is given LIGHT_COPY=0, which is
    # what stops this from recursing. A failure here never costs the package
    # that is already written.
    # Light copy generation is disabled by default; opt in explicitly via
    # MATCH_ANALYSIS_LIGHT_COPY=1 if a light package is ever needed.
    if os.environ.get("MATCH_ANALYSIS_LIGHT_COPY", "0").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
        "",
    }:
        # Release the dark render before the light one starts.
        #
        # The light copy is a second full render in a child process, and it was
        # being launched while this process still held every figure it had just
        # drawn -- fifty-one boards, four posters and a profile card per player.
        # On a machine without several spare gigabytes the child could not
        # allocate its first canvas and died inside matplotlib's Agg backend:
        #
        #     MemoryError: bad allocation
        #       backend_agg.py, in __init__
        #       self._renderer = _RendererAgg(int(width), int(height), dpi)
        #
        # The package was already written by then, so the failure looked like
        # "the light copy does not generate" rather than like running out of
        # memory. Nothing below needs the figures, so they are dropped first.
        # gc and plt are module-level imports. Importing them again here made
        # both names local to the whole function, and the plt.close/gc.collect
        # pair a hundred lines above -- which had been running on the module
        # ones -- died on UnboundLocalError before the boards were drawn.
        plt.close("all")
        gc.collect()
        try:
            from football_analysis.render.render_light import render_light_package

            light_out = render_light_package(OUT)
            if light_out is not None:
                result["light_output_dir"] = light_out
                print(f"Light package: {light_out}")
        except Exception as error:
            print(f"  ! light package not written — {type(error).__name__}: {error}")

    return result


def _sample_kit_colors() -> tuple[str, str]:
    """Resolve the sample fixture's kit colours the same way production does.

    Imported lazily: football_match_analysis imports this module, so a
    top-level import here would be circular.
    """
    if not USE_REAL_TEAM_KIT_COLORS:
        return HOME, AWAY
    try:
        from football_analysis.pipeline.football_match_analysis import choose_matchup_colors

        return choose_matchup_colors(HOME_NAME, AWAY_NAME)
    except Exception:
        return HOME, AWAY


def main():
    events, players, xg, team_metrics, player_metrics = load_all()
    home_color, away_color = _sample_kit_colors()
    return generate_match_package(
        events,
        players,
        xg,
        team_metrics,
        player_metrics,
        {
            "home_id": HOME_ID,
            "away_id": AWAY_ID,
            "home_name": HOME_NAME,
            "away_name": AWAY_NAME,
            "home_color": home_color,
            "away_color": away_color,
            "score": MATCH_SCORE,
        },
        OUT,
    )


if __name__ == "__main__":
    main()
