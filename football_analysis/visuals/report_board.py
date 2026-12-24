"""The page a match board is drawn on: 16:9, black, a title panel on the left.

The season report's graphics set this look and the match boards follow it. A board opens
its page with :func:`open_page`, draws in the space right of ``PANEL_RIGHT`` and is saved by
the package's ``save``, which leaves such a figure exactly as it was drawn: no score strip,
no caption under it, no tight crop, no gradient. Boards not moved over yet keep all four.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Circle, Rectangle

from football_analysis.visuals import crests
from football_analysis.visuals import visual_redesign_preview as base
from football_analysis.visuals.typography import display
from football_analysis.visuals.visualization_components import IS_LIGHT_THEME

SIZE, DPI = (16, 9), 150  # 2400 x 1350
LEFT, PANEL_RIGHT = 0.035, 0.305

if IS_LIGHT_THEME:
    PAGE, INK, SOFT, DIM = base.BG, base.TEXT, base.MUTED, base.NEUTRAL
    LINE, OUTLINE, ACCENT = "#9AA3AD", "#6B7280", "#0F766E"
else:
    PAGE, INK, SOFT, DIM = "#000000", "#F7F7F5", "#A6A6A6", "#7A7A7A"
    LINE, OUTLINE, ACCENT = "#5A5A5A", "#9A9A9A", "#2DD4BF"


def halo(width: float = 4) -> list:
    """The page's colour round a label, so a line under it does not cut it."""
    return [patheffects.withStroke(linewidth=width, foreground=PAGE)]


def text_width(fig, text: str, **font) -> float:
    """Width of ``text`` as a fraction of the page."""
    artist = fig.text(0, 0, text, **font)
    width = artist.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    artist.remove()
    return width


def fit(fig, text: str, size: float, room: float, smallest: float = 8.0, **font) -> float:
    """The largest size up to ``size`` at which ``text`` is no wider than ``room``."""
    wide = text_width(fig, text, fontsize=size, **font)
    return size if wide <= room else max(smallest, size * room / wide)


def wrap(fig, text: str, room: float, **font) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and text_width(fig, joined, **font) <= room:
            lines[-1] = joined
        else:
            lines.append(word)
    return lines


def _round_label(info: dict) -> str:
    competition = str(info.get("competition") or "").strip()
    name = str(info.get("round_name") or "").replace("_", " ").strip()
    if name.isdigit():
        name = f"Matchweek {int(name)}"
    head, _, tail = name.rpartition(" ")
    if head and tail.isdigit():
        name = f"{head} {int(tail)}"
    return "  ·  ".join(part.upper() for part in (competition, name) if part)


def open_page(kind: str, title: str, note: str, foot: str = "", rule: str | None = None):
    """A page with its left panel drawn; returns the figure and the height the panel ends at.

    Every block is placed from the measured bottom of the one above it, and the title gets
    smaller until it fits, so a long club name cannot run into the chart.
    """
    fig = plt.figure(figsize=SIZE, facecolor=PAGE)
    fig._report_page = fig._plain_page = True
    room = PANEL_RIGHT - LEFT

    def small(text, y):
        size = fit(fig, text, 11.5, room, fontweight="bold")
        return dict(x=LEFT, y=y, s=text, fontsize=size, fontweight="bold", va="center")

    where = _round_label(base.MATCH_INFO)
    if where:
        fig.text(**small(where, 0.942), color=ACCENT)
    fig.text(**small(kind.upper(), 0.913), color=SOFT)

    score = str(base.MATCH_SCORE).replace("—", "–").replace(" ", "")
    wide = text_width(fig, score, **display(46))
    y, crest = 0.834, 0.040
    x = LEFT + 0.001 + crest / 2
    for team, name, colour in (
        (base.HOME_ID, base.HOME_NAME, base.HOME),
        (base.AWAY_ID, base.AWAY_NAME, base.AWAY),
    ):
        crests.place_crest(
            fig,
            x,
            y,
            team,
            monogram=name[:3].upper(),
            colour=colour,
            width=crest,
            background=PAGE,
        )
        x += crest + 0.028 + wide
    fig.text(
        LEFT + crest + 0.015 + wide / 2,
        y - 0.003,
        score,
        color=INK,
        ha="center",
        va="center",
        **display(46),
    )

    size, words = 50, title.upper().replace("XG", "xG")
    while True:
        lines = wrap(fig, words, room, **display(size))
        fits = all(text_width(fig, line, **display(size)) <= room for line in lines)
        if size <= 24 or (fits and len(lines) <= (2 if size > 42 else 3)):
            break
        size -= 2
    # Even lines: the narrowest wrap that keeps the count, so no word is left alone.
    for share in np.arange(0.5, 1.0, 0.05):
        even = wrap(fig, words, room * share, **display(size))
        if len(even) == len(lines) and fits:
            lines = even
            break
    y = 0.762
    for line in lines:
        fig.text(LEFT - 0.001, y, line, color=INK, va="top", **display(size))
        y -= 0.00148 * size
    y -= 0.018
    fig.add_artist(
        Rectangle((LEFT, y), 0.07, 0.0065, transform=fig.transFigure, color=rule or ACCENT, lw=0)
    )
    y -= 0.028
    for line in wrap(fig, note, room, fontsize=12.5):
        fig.text(LEFT, y, line, color=SOFT, fontsize=12.5, va="top")
        y -= 0.030
    if foot:
        fig.text(
            LEFT,
            0.068,
            textwrap.fill(foot, 58),
            color=DIM,
            fontsize=9.5,
            va="bottom",
            linespacing=1.45,
        )
    fig.text(LEFT, 0.033, "MOSTAFA SAAD", color=SOFT, va="center", **display(20))
    return fig, y


def figures(fig, y: float, rows, step: float = 0.064, size: float = 34) -> float:
    """Large figures with what each one is beside it; returns where the block ends."""
    gap = max(text_width(fig, value, **display(size)) for value, _ in rows) + 0.013
    gap = max(gap, 0.062)
    y -= 0.046
    for value, label in rows:
        fig.text(LEFT, y, value, color=INK, va="center", **display(size))
        fig.text(LEFT + gap, y - 0.002, label, color=SOFT, fontsize=13, va="center")
        y -= step
    return y + step / 2


def heading(fig, x: float, y: float, text: str) -> None:
    fig.text(x, y, text.upper(), color=ACCENT, fontsize=11.5, fontweight="bold", va="center")


def inches(fig, rect):
    """An empty axes over ``rect`` whose data units are inches, y down: circles stay round."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, rect[2] * SIZE[0])
    ax.set_ylim(rect[3] * SIZE[1], 0)
    ax.axis("off")
    return ax


def bar_list(
    fig, rect, rows, colour, unit: str = "", fmt: str = "{:.0f}", most: float | None = None
) -> None:
    """Named bars from the left, the figure at the end of each; the first name stands out.

    ``colour`` is one colour for every bar, or a list with one for each. ``most`` is the figure
    a full bar stands for, when two lists are read against each other.
    """
    colours = [colour] * len(rows) if isinstance(colour, str) else colour
    ax = inches(fig, rect)
    wide, step = rect[2] * SIZE[0], rect[3] * SIZE[1] / max(len(rows), 1)
    most = most or max((value for _, value in rows), default=1) or 1
    tail = f"{fmt.format(rows[0][1])}{unit}" if rows else ""
    reach = wide - text_width(fig, tail, fontsize=13, fontweight="bold") * SIZE[0] - 0.12
    for i, (name, value) in enumerate(rows):
        top, weight = i * step, "bold" if i == 0 else "normal"
        ax.text(
            0,
            top + step * 0.27,
            name,
            color=INK if i == 0 else SOFT,
            fontsize=fit(fig, name, 13, rect[2], fontweight=weight),
            fontweight=weight,
            va="center",
        )
        length = reach * value / most
        ax.add_patch(Rectangle((0, top + step * 0.48), length, step * 0.29, color=colours[i], lw=0))
        ax.text(
            length + 0.1,
            top + step * 0.63,
            tail if i == 0 else fmt.format(value),
            color=INK,
            fontsize=13,
            fontweight="bold",
            va="center",
        )


def lists(fig, blocks, x: float = 0.745, wide: float = 0.225, step: float = 0.074) -> None:
    """Bar lists down the right edge, each ``(heading, rows, colour, format, unit)``."""
    top = 0.942
    for name, rows, colour, fmt, unit in blocks:
        if not rows:
            continue
        for i, line in enumerate(wrap(fig, name.upper(), wide, fontsize=11.5, fontweight="bold")):
            top -= 0.024 * (i > 0)
            heading(fig, x, top, line)
        tall = step * len(rows)
        bar_list(fig, [x, top - 0.024 - tall, wide, tall], rows, colour, unit, fmt)
        top -= 0.024 + tall + 0.040


def disc(ax, x, y, radius, face, edge, width, cross=False, zorder=5.0, clip=True) -> None:
    """A ringed circle; ``clip=False`` lets one on a touchline stay whole."""
    ax.add_patch(
        Circle(
            (x, y), radius, facecolor=face, edgecolor=edge, lw=width, zorder=zorder, clip_on=clip
        )
    )
    if cross:
        arm = radius * 0.5
        for sign in (1, -1):
            ax.plot(
                [x - arm, x + arm],
                [y - sign * arm, y + sign * arm],
                color=edge,
                lw=1.7,
                zorder=zorder,
            )


def place_label(
    anchor,
    size,
    discs,
    taken,
    bounds,
    ink=None,
    weights=None,
    clear: float = 0.15,
    reach: float = 14.0,
    apart: float = 0.0,
):
    """The best box for a label beside a circle, or None when every spot covers something.

    ``anchor`` is the circle ``(x, y, radius)`` and ``discs`` every circle on the pitch, the
    anchor among them. It keeps ``clear`` of the other circles and ``apart`` from the labels
    already ``taken``. ``ink`` holds points along the lines already drawn; a box over them is
    allowed, at the cost of their ``weights``. Returns ``(box, align, gap)``.
    """
    x, y, radius = anchor
    w, h = size
    discs = np.asarray(discs, dtype=float).reshape(-1, 3)
    other = np.hypot(discs[:, 0] - x, discs[:, 1] - y) > 1e-6
    best, least = None, 500.0
    for gap in np.arange(0.5, reach, 0.6):
        if gap * 3 >= least:
            break
        for angle in range(0, 360, 10):
            ux, uy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            align = "left" if ux > 0.35 else "right" if ux < -0.35 else "center"
            tip = x + ux * (radius + gap)
            x0 = tip - {"left": 0, "right": w, "center": w / 2}[align]
            middle = y + uy * (radius + gap + (h / 2 if align == "center" else 0))
            box = (x0, middle - h / 2, x0 + w, middle + h / 2)
            if box[0] < bounds[0] or box[1] < bounds[1] or box[2] > bounds[2] or box[3] > bounds[3]:
                continue
            room = (box[0] - apart, box[1] - apart, box[2] + apart, box[3] + apart)
            if any(boxes_meet(room, b) for b in taken):
                continue
            away = np.hypot(
                np.clip(discs[:, 0], box[0], box[2]) - discs[:, 0],
                np.clip(discs[:, 1], box[1], box[3]) - discs[:, 1],
            )
            if (away < discs[:, 2] + np.where(other, clear, 0.1)).any():
                continue
            cost = gap * 3 + abs(uy) * 0.8
            edges = away - discs[:, 2]
            # Nearer another circle than its own, a label is read as the other's.
            if other.any() and edges[other].min() < edges[~other].min():
                cost += 6
            if gap > 1.5 and other.any():
                along = np.linspace(radius, radius + gap, 14)[:, None]
                near = np.hypot(x + ux * along - discs[other, 0], y + uy * along - discs[other, 1])
                cost += 60 * int((near < discs[other, 2] + 0.1).any(axis=0).sum())
            if ink is not None and len(ink):
                under = (
                    (ink[:, 0] > box[0])
                    & (ink[:, 0] < box[2])
                    & (ink[:, 1] > box[1])
                    & (ink[:, 1] < box[3])
                )
                cost += float(weights[under].sum())
            if cost < least:
                best, least = (box, align, float(gap)), cost
    return best


def boxes_meet(a, b) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def leader(ax, anchor, box, colour) -> None:
    """A thin line from a circle to the nearest point of its label."""
    x, y, radius = anchor
    tx, ty = min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3])
    far = float(np.hypot(tx - x, ty - y))
    if far <= radius + 0.6:
        return
    ux, uy = (tx - x) / far, (ty - y) / far
    ax.plot(
        [x + ux * radius, tx - ux * 0.2],
        [y + uy * radius, ty - uy * 0.2],
        color=colour,
        lw=1.1,
        zorder=8,
    )


def points_along(x0, y0, x1, y1, step: float = 0.5):
    n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step))
    return np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)])
