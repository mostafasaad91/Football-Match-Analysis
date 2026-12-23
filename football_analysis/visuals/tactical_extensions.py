"""Eight tactical boards read straight from the event feed, on the report page.

Every board takes ``events.csv`` alone, no tracking data:

1. ``xpass_risk_reward``    how hard each player's passes were and the danger they added
2. ``crosses_cutbacks``     every cross and cutback, and those that led to a shot
3. ``carries_progression``  runs with the ball that took a side forward
4. ``pass_archetypes``      the mix of passes each side played
5. ``counterpress_5s``      balls lost in open play and what happened in the next 5 seconds
6. ``buildup_tempo``        how each side's attacks went forward and how far they got
7. ``set_piece_routines``   corners and free kicks into the attacking half
8. ``gk_distribution``      the goalkeepers' passes and where they handled the ball

The page, the pitch and the two club colours are those of ``visual_redesign_full``, which must
have been given the match (``configure_match``) before a board here is drawn.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from football_analysis.metrics import advanced_events as ae
from football_analysis.metrics import xpass as xp
from football_analysis.metrics.match_metrics import progressive_pass_mask
from football_analysis.visuals import report_board as rb
from football_analysis.visuals import visual_redesign_full as full

TOP = full.PITCH_LENGTH + 0.8


def _sides() -> dict:
    """The two sides, home first, each with the colour its marks are drawn in."""
    return {team: full._team_mark_color(team) for team in (full.HOME_ID, full.AWAY_ID)}


def _spot(x, y) -> tuple[float, float]:
    """A point of the feed on the long pitch, the attack going up."""
    (px,), (py,) = full.attack_xy([float(x)], [float(y)])
    return float(px), float(py)


def _pitches(fig, sides, rect=(0.275, 0.300, 0.620), low=-0.8):
    """A pitch for each side under its crest; yields ``(team, axes, inch, left)``."""
    bottom, wide, tall = rect
    for k, team in enumerate(sides):
        left = 0.345 + k * 0.325
        full._team_heading(fig, left, 0.936, team, wide)
        half = full.PITCH_WIDTH / 2 + 0.8
        ax, inch = full._report_pitch(fig, [left, bottom, wide, tall], low, TOP, half)
        yield team, ax, inch, left


def _names(fig, ax, inch, named, discs, low=0.0) -> None:
    half = full.PITCH_WIDTH / 2
    bounds = (-half + 0.4, low + 0.6, half - 0.4, full.PITCH_LENGTH - 0.3)
    full._name_marks(fig, ax, inch, named, discs, bounds, size=11.5)


def _expected(passes: pd.DataFrame) -> str:
    """The line that says where the expected completion comes from."""
    fitted = "xpass_source" in passes and passes["xpass_source"].eq("model").all()
    source = "a model fitted on stored matches" if fitted else "a formula on their length and kind"
    return f"Expected (xPass): how often passes like these are completed, from {source}. "


def _times(n: int, word: str, words: str | None = None) -> str:
    return f"{n} {word if n == 1 else words or word + 's'}"


def plot_xpass_risk_reward(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """How hard each player's passes were, the danger they added, and who beat the odds."""
    scored = xp.score_passes(events)
    if scored.empty:
        return None
    fewest = 15
    summary = xp.player_xpass_summary(scored, min_passes=fewest)
    if summary.empty:
        fewest = 8
        summary = xp.player_xpass_summary(scored, min_passes=fewest)
    if summary.empty:
        return None
    summary = summary.assign(danger=summary["xt_gained"], hard=100 * summary["avg_difficulty"])
    summary = summary[[bool(full._surname(str(name))) for name in summary["player"]]]
    if summary.empty:
        return None

    sides, best = _sides(), summary.iloc[0]
    over = round(float(best["xpass_delta_total"]))
    title = (
        f"{full._surname(str(best['player']))} completed {over} more {'pass' if over == 1 else 'passes'} than expected"
        if over >= 1
        else "Nobody passed much better than expected"
    )
    fig, y = rb.open_page(
        "Passing",
        title,
        "Further right = harder passes. Higher = the completed ones added more danger. Bigger circle = more passes.",
        _expected(scored)
        + f"Danger (xT): how much a pass raised the chance of a goal. Players with {fewest} "
        "passes or more"
        + (" (the list: the top 7 and the bottom 5)." if len(summary) > 12 else "."),
    )
    full._sides_key(fig, y - 0.006, [(sides[team], full.TEAM_NAME[team]) for team in sides])

    rb.heading(fig, 0.345, 0.942, "Danger added")
    full._player_scatter(
        fig,
        [0.385, 0.110, 0.330, 0.790],
        [
            (float(r.hard), float(r.danger), float(r.passes), r.team_id, r.player)
            for r in summary.itertuples()
        ],
        "Share of passes like these that go astray",
        "{:.0f}%",
        "{:.2f}",
    )

    # ── completed against expected ──────────────────────────────────────────
    left, room = 0.760, 0.210
    rb.heading(fig, left, 0.942, "Completed, against expected")
    top = summary.head(7)
    foot = summary.iloc[max(len(summary) - 5, len(top)) :]
    board = pd.concat([top, foot])
    span = rb.inches(fig, [left, 0.050, room, 0.865])
    step = 0.865 * rb.SIZE[1] / max(len(board), 8)
    most = float(board["xpass_delta_total"].abs().max()) or 1
    reach = room * rb.SIZE[0] - 0.80
    for i, row in enumerate(board.itertuples()):
        value, colour = float(row.xpass_delta_total), sides[row.team_id]
        name = full._surname(str(row.player))
        span.text(
            0,
            i * step + step * 0.26,
            name,
            color=rb.INK,
            fontsize=12.5,
            fontweight="bold",
            va="center",
        )
        told = f"{int(row.completed)} of {int(row.passes)}"
        span.text(
            room * rb.SIZE[0],
            i * step + step * 0.26,
            told,
            color=rb.SOFT,
            fontsize=11.5,
            ha="right",
            va="center",
        )
        long = reach * abs(value) / most
        face = colour if value >= 0 else full._dim(colour, 0.45)
        span.add_patch(Rectangle((0, i * step + step * 0.48), long, step * 0.28, color=face, lw=0))
        span.text(
            long + 0.08,
            i * step + step * 0.62,
            f"{value:+.1f}".replace("-", "−"),
            color=rb.INK,
            fontsize=12.5,
            fontweight="bold",
            va="center",
        )
    return full.save(fig, "70_xpass_risk_reward.png")


def _delivery_page(fig, y, frame, reached, seconds, table, filename) -> Path:
    """Every delivery on an attacking half for each side, with the table under it.

    ``reached`` names the column that says a team-mate got to it; ``table`` returns a side's rows.
    """
    sides = _sides()

    def draw(ax, start, end, kind, colour, radius, z=3.0):
        if kind == "shot":
            full._move(ax, start, end, colour, 3.0, 1.0, z + 2, 15)
            rb.disc(ax, *end, radius, colour, rb.INK, 2.2, zorder=z + 3)
        elif kind == "kept":
            full._move(ax, start, end, full._dim(colour, 0.80), 1.8, 1.0, z + 1, 11)
        else:
            full._move(ax, start, end, full._dim(colour, 0.42), 1.1, 1.0, z, 8)

    key = rb.inches(fig, [rb.LEFT, y - 0.142, 0.27, 0.132])
    for i, (kind, label) in enumerate(
        (
            ("shot", f"Led to a shot within {seconds} seconds"),
            ("kept", "Reached a team-mate"),
            ("lost", "Did not"),
        )
    ):
        at = 0.396 * (i + 0.5)
        for x, colour in zip((0.0, 0.62), sides.values()):
            draw(key, (x, at), (x + 0.46, at), kind, colour, 0.085)
        size = rb.fit(fig, label, 12, 0.185)
        key.text(1.30, at, label, color=rb.SOFT, fontsize=size, va="center")

    for team, ax, inch, left in full._two_halves(fig):
        own = frame[frame["team_id"].eq(team)]
        radius, discs, named = 0.085 / inch, [], []
        for row in own.itertuples():
            start, end = _spot(row.x, row.y), _spot(row.end_x, row.end_y)
            kind = "shot" if row.led_to_shot else "kept" if getattr(row, reached) else "lost"
            draw(ax, start, end, kind, sides[team], radius)
            if kind == "shot":
                # The name keeps off the arrow too: points along it count as circles of no size.
                along = np.linspace(0, 1, 40)[:, None] * (np.subtract(end, start)) + start
                discs += [(*end, radius), *((x, y_, 0.3) for x, y_ in along[:-3])]
                named.append(((*end, radius), full._name_at(row.player, row.minute)))
        for text in ax.texts:
            if getattr(text, "arrow_patch", None) is not None:
                text.arrow_patch.set_clip_on(True)
                text.arrow_patch.set_clip_box(ax.bbox)
        _names(fig, ax, inch, named, discs, low=50.0)
        rows = table(own)
        full._figure_rows(fig, left + 0.004, 0.376, 0.292, rows, 0.336 / len(rows))
    return full.save(fig, filename)


def plot_crosses_cutbacks(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """Every cross and cutback, and the ones that led to a shot."""
    crosses = ae.classify_crosses(events)
    if crosses.empty:
        return None
    count = {team: int(crosses["team_id"].eq(team).sum()) for team in _sides()}
    more, less = sorted(count, key=lambda team: -count[team])
    title = (
        f"{_times(count[more], 'cross', 'crosses')} each"
        if count[more] == count[less]
        else f"{full.TEAM_NAME[more]} crossed it {_times(count[more], 'time')}, {full.TEAM_NAME[less]} {count[less]}"
    )
    fig, y = rb.open_page(
        "Crosses",
        title,
        "Every pass the data marks as a cross or a cutback, corners and free kicks included.",
        "Cutback: pulled back from near the goal line. Early: hit from well short of the box. High "
        "or low is read from the length where the data does not say. xG: that of the side's first "
        "shot after the cross.",
    )

    def table(own):
        kind = own["cross_type"].value_counts()
        shots = own[own["led_to_shot"]]
        rows = [
            ("Reached a team-mate", f"{int(own['successful'].sum())} of {len(own)}"),
            (
                "Led to a shot",
                f"{len(shots)}  ·  {shots['shot_xg'].sum():.2f} xG" if len(shots) else "none",
            ),
        ]
        labels = (
            ("Aerial", "High"),
            ("Low / Driven", "Low"),
            ("Cutback", "Cutbacks"),
            ("Early Cross", "Early"),
            ("Set-Piece", "From corners and free kicks"),
        )
        return rows + [(label, str(int(kind.get(name, 0)))) for name, label in labels]

    return _delivery_page(fig, y, crosses, "successful", 6, table, "71_crosses_cutbacks.png")


def plot_set_piece_routines(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """Corners and free kicks into the attacking half, and what came of them."""
    routines = ae.set_piece_routines(events)
    if routines.empty:
        return None
    led = int(routines["led_to_shot"].sum())
    title = (
        f"{led} of {_times(len(routines), 'corner or free kick', 'corners and free kicks')} led to a shot"
        if led
        else "No corner or free kick led to a shot"
    )
    fig, y = rb.open_page(
        "Corners and free kicks",
        title,
        "Every corner, and every free kick passed from the attacking half.",
        "Swing is the feed's own where it gives one; a corner without one is read from where it "
        "landed. Short: under 14 metres. Free kicks shot straight at goal are not here. xG: that of the "
        "side's first shot after it.",
    )

    def table(own):
        swing = own["routine"].value_counts()
        shots = own[own["led_to_shot"]]
        return [
            ("Corners", str(int(own["kind"].eq("Corner").sum()))),
            ("Free kicks", str(int(own["kind"].ne("Corner").sum()))),
            ("Reached a team-mate", f"{int(own['first_contact_won'].sum())} of {len(own)}"),
            (
                "Led to a shot",
                f"{len(shots)}  ·  {shots['xg'].sum():.2f} xG" if len(shots) else "none",
            ),
            ("Swinging in", str(int(swing.get("In-swinger", 0)))),
            ("Swinging out", str(int(swing.get("Out-swinger", 0)))),
            ("Played short", str(int(swing.get("Short", 0)))),
            ("Other free kicks", str(int(swing.get("Delivered FK", 0)))),
        ]

    return _delivery_page(
        fig, y, routines, "first_contact_won", 10, table, "76_set_piece_routines.png"
    )


def plot_carries_progression(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """The runs with the ball that took a side forward, and who made them.

    The feed has no carries: one is read from where a player got the ball to where he next
    played it.
    """
    carries = ae.inferred_carries(events)
    if carries.empty:
        return None
    sides = _sides()
    forward = carries[carries["is_progressive"]]
    passes = events.loc[progressive_pass_mask(events)]
    gain = (
        pd.to_numeric(passes["end_x"], errors="coerce")
        - pd.to_numeric(passes["x"], errors="coerce")
    ).clip(lower=0) * 1.05
    metres = {
        team: float(forward.loc[forward["team_id"].eq(team), "progress_m"].sum()) for team in sides
    }
    by_pass = {team: float(gain[passes["team_id"].eq(team)].sum()) for team in sides}
    leaders = (
        forward.groupby(["team_id", "player"])["progress_m"]
        .agg(["sum", "size"])
        .reset_index()
        .sort_values("sum", ascending=False, kind="stable")
    )
    title = (
        f"{full._surname(str(leaders.iloc[0]['player']))} carried it {leaders.iloc[0]['sum']:.0f} metres forward"
        if len(leaders)
        else "Nobody carried the ball far forward"
    )
    fig, y = rb.open_page(
        "Carrying the ball",
        title,
        "Every run with the ball that took a side clearly closer to goal.",
        "The feed does not record carries: each is read from where a player got the ball to where "
        "it was next played. Counted when it gains 10 metres towards goal, or 5 into the final third.",
    )
    y = rb.figures(
        fig,
        y,
        [(f"{metres[team]:.0f} m", f"carried forward, {full.TEAM_NAME[team]}") for team in sides],
    )
    key = rb.inches(fig, [rb.LEFT, y - 0.096, 0.27, 0.088])
    for i, (inside, label) in enumerate(((True, "Into the box"), (False, "Other forward carries"))):
        at = 0.396 * (i + 0.5)
        for x, colour in zip((0.0, 0.62), sides.values()):
            _carry(key, (x, at), (x + 0.46, at), inside, colour, 0.075)
        key.text(1.30, at, label, color=rb.SOFT, fontsize=12, va="center")

    for k, team in enumerate(sides):
        left, wide = 0.345 + k * 0.215, 0.195
        full._team_heading(fig, left, 0.936, team, wide)
        ax, inch = full._report_pitch(
            fig, [left, 0.345, wide, 0.550], -0.8, TOP, full.PITCH_WIDTH / 2 + 0.8
        )
        own = forward[forward["team_id"].eq(team)]
        for row in own.itertuples():
            start, end = _spot(row.start_x, row.start_y), _spot(row.end_x, row.end_y)
            _carry(ax, start, end, bool(row.is_box_entry), sides[team], 0.075 / inch)
        both = metres[team] + by_pass[team]
        full._figure_rows(
            fig,
            left + 0.002,
            0.290,
            wide - 0.006,
            [
                ("Forward carries", str(len(own))),
                ("Of them, into the final third", str(int(own["is_final_third_entry"].sum()))),
                ("Of them, into the box", str(int(own["is_box_entry"].sum()))),
                ("Forward by pass", f"{by_pass[team]:.0f} m"),
                ("Share carried", f"{100 * metres[team] / both:.0f}%" if both else "–"),
            ],
            0.052,
        )
    top = leaders.head(10)
    rows = [(full._surname(str(p)), float(v)) for p, v in zip(top["player"], top["sum"])]
    if rows:
        rb.lists(
            fig,
            [("Metres carried forward", rows, [sides[t] for t in top["team_id"]], "{:.0f}", " m")],
            x=0.785,
            wide=0.185,
            step=0.082,
        )
    return full.save(fig, "72_carries_progression.png")


def _carry(ax, start, end, inside, colour, radius) -> None:
    if inside:
        full._move(ax, start, end, colour, 3.0, 1.0, 6, 13)
        rb.disc(ax, *end, radius, colour, rb.INK, 2.2, zorder=7)
    else:
        full._move(ax, start, end, full._dim(colour, 0.80), 1.7, 1.0, 4, 10)


# The clusters the pass model sorts every pass into, in words: beside the bars, in the title.
KINDS = {
    "Short Control": ("Short", "short passes"),
    "Deep Recycle": ("Back or sideways", "passes back or sideways"),
    "Right Channel Prog.": ("Forward on the right", "passes forward on the right"),
    "Left Channel Prog.": ("Forward on the left", "passes forward on the left"),
    "Line-Breaker": ("Forward through the middle", "passes forward through the middle"),
    "Long Direct": ("Long", "long passes"),
    "Switch of Play": ("Switched wing to wing", "switches of play"),
    "Box Entry": ("Into the box", "passes into the box"),
    "Wide Cross": ("Crosses in open play", "crosses"),
    "Set-Piece Delivery": ("Restarts", "restarts"),
}


def plot_pass_archetypes(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """The mix of passes each side played, as shares of its own total."""
    scored = xp.score_passes(events)
    if scored.empty or "archetype" not in scored.columns:
        return None
    sides = _sides()
    own = {team: scored[scored["team_id"].eq(team)] for team in sides}
    if any(frame.empty for frame in own.values()):
        return None
    count = {team: frame["archetype"].astype(str).value_counts() for team, frame in own.items()}
    share = {team: 100 * count[team] / len(own[team]) for team in sides}
    kinds = sorted(set().union(*(series.index for series in count.values())))
    kinds.sort(key=lambda kind: -sum(float(share[team].get(kind, 0)) for team in sides))
    # What told the two apart most, given to the side that did more of it. Restarts are won,
    # not chosen, so they are not a style.
    home, away = sides
    gap = {k: float(share[home].get(k, 0) - share[away].get(k, 0)) for k in kinds}
    styles = [k for k in kinds if k != "Set-Piece Delivery"]
    told = max(styles, key=lambda kind: abs(gap[kind]), default=None)
    title = (
        f"{full.TEAM_NAME[home if gap[told] > 0 else away]} played more {KINDS.get(told, ('', told.lower()))[1]}"
        if told and abs(gap[told]) >= 1
        else "Both sides passed the same way"
    )
    fig, y = rb.open_page(
        "Kinds of pass",
        title,
        "Every pass each side tried, sorted into kinds, as a share of all it tried.",
        "Restarts (corners, free kicks, throw-ins, goal kicks) and crosses are set apart. A model groups "
        "the rest by where they start, how far and which way they go, so the names describe the "
        "typical pass of each group.",
    )
    rb.figures(
        fig, y, [(str(len(own[team])), f"passes tried, {full.TEAM_NAME[team]}") for team in sides]
    )
    full._mirror_heads(fig)
    rows = []
    for kind in kinds:
        pair = tuple(float(share[team].get(kind, 0)) for team in sides)
        said = tuple(
            f"{value:.0f}%  ({int(count[team].get(kind, 0))})" for team, value in zip(sides, pair)
        )
        rows.append((KINDS.get(kind, (kind, ""))[0], pair, said))
    full._mirrored(fig, [0.345, 0.045, 0.625, 0.845], rows)
    return full.save(fig, "73_pass_archetypes.png")


def plot_buildup_tempo(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """How each side's attacks went forward, how many ended in a shot, and how far they got."""
    attacks = ae.buildup_sequences(events)
    if attacks.empty:
        return None
    sides = _sides()
    own = {team: attacks[attacks["team_id"].eq(team)] for team in sides}
    pace = {team: float(frame["speed_mps"].median()) for team, frame in own.items() if len(frame)}
    shown = [round(v, 1) for v in pace.values()]
    if len(shown) < 2:
        title = f"Only {full.TEAM_NAME[next(iter(pace))]} built an attack"
    elif max(shown) - min(shown) < 0.15:
        title = "Both sides went forward at much the same pace"
    else:
        title = f"{full.TEAM_NAME[max(pace, key=pace.get)]} went forward faster"
    fig, y = rb.open_page(
        "Pace of the attacks",
        title,
        "Every spell on the ball of two passes or more, or with a shot, by how it went forward and how far it got.",
        "Fast break: 22 metres or more in five passes or fewer, at 2.2 metres a second. Direct: four "
        "passes or fewer, 10 metres each on average. Patient: five passes or more. Short: the rest. Set "
        "piece: from a corner or free kick. A new spell "
        "starts at a restart, a change of side or a 14-second gap.",
    )
    rb.figures(
        fig,
        y,
        [
            (f"{pace[t]:.1f} m" if t in pace else "–", f"forward a second, {full.TEAM_NAME[t]}")
            for t in sides
        ],
    )
    full._mirror_heads(fig)

    def block(name, y_, tall, column, rows):
        rb.heading(fig, 0.345, y_, name)
        found = []
        for keys, label in rows:
            pair, said = [], []
            for team in sides:
                part = own[team][own[team][column].isin(keys)]
                shots = int(part["shot"].sum())
                pair.append(len(part))
                text = str(len(part))
                if shots and column == "phase":
                    text += f"  ·  {shots} with a shot, {part['xg'].sum():.2f} xG"
                said.append(text)
            if any(pair):
                found.append((label, tuple(pair), tuple(said)))
        if found:
            full._mirrored(fig, [0.345, y_ - 0.022 - tall, 0.625, tall], found)

    block(
        "How they went forward",
        0.868,
        0.395,
        "phase",
        [
            (["Slow Build-up"], "Patient"),
            (["Short Attack"], "Short"),
            (["Fast Counter"], "Fast break"),
            (["Direct"], "Direct"),
            (["Set Piece"], "Set piece"),
        ],
    )
    block(
        "How far they got",
        0.410,
        0.335,
        "outcome",
        [
            (["Shot / Goal", "Shot"], "A shot"),
            (["Box Entry"], "Level with the box"),
            (["Final Third"], "The final third"),
            (["Turnover / Stop"], "No further"),
        ],
    )
    return full.save(fig, "75_buildup_tempo.png")


def plot_counterpress_5s(events: pd.DataFrame, match_info: dict, out_dir: Path) -> Path | None:
    """Every ball lost in open play, and whether the side won it back within five seconds."""
    losses = ae.counterpress_windows(events, window_s=5.0)
    if losses.empty:
        return None
    sides = _sides()
    won = {team: int(losses.loc[losses["team_id"].eq(team), "success"].sum()) for team in sides}
    more, less = sorted(won, key=lambda team: -won[team])
    if won[more] == won[less]:
        title = (
            f"Both won it back at once {_times(won[more], 'time')}"
            if won[more]
            else "Neither side won it straight back"
        )
    else:
        title = f"{full.TEAM_NAME[more]} won it straight back {_times(won[more], 'time')}, {full.TEAM_NAME[less]} {won[less]}"
    fig, y = rb.open_page(
        "Winning it straight back",
        title,
        "Every ball lost in open play, with a line to where the side won it back in the next 5 seconds.",
        "Balls that went out of play, or were lost in the first 15% of the pitch, are left out. "
        "Challenged: the first thing the side did was a challenge, a block, a foul or a tackle it did not win.",
    )

    def draw(ax, row, kind, colour, radius):
        start, end = row
        if kind == "none":
            rb.disc(ax, *start, radius * 0.42, rb.DIM, rb.DIM, 0, zorder=2)
            return
        shade = colour if kind == "won" else full._dim(colour, 0.55)
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=shade,
            lw=2.6 if kind == "won" else 1.5,
            zorder=3,
        )
        rb.disc(ax, *start, radius * 0.42, rb.PAGE, shade, 1.4, zorder=4)
        if kind == "won":
            rb.disc(ax, *end, radius, colour, rb.INK, 2.2, zorder=6)
        else:
            rb.disc(ax, *end, radius * 0.75, full._dim(colour), shade, 1.6, zorder=5)

    key = rb.inches(fig, [rb.LEFT, y - 0.142, 0.27, 0.132])
    for i, (kind, label) in enumerate(
        (("won", "Won it back"), ("tried", "Challenged, not won"), ("none", "Neither"))
    ):
        at = 0.396 * (i + 0.5)
        for x, colour in zip((0.05, 0.67), sides.values()):
            draw(key, ((x, at), (x + 0.38, at)), kind, colour, 0.095)
        key.text(1.30, at, label, color=rb.SOFT, fontsize=12, va="center")

    for team, ax, inch, left in _pitches(fig, sides, (0.325, 0.300, 0.570)):
        own = losses[losses["team_id"].eq(team)]
        for row in own.sort_values("success").itertuples():
            kind = "won" if row.success else "none" if row.response_type == "None" else "tried"
            end = (row.resp_x, row.resp_y) if kind != "none" else (row.loss_x, row.loss_y)
            draw(ax, (_spot(row.loss_x, row.loss_y), _spot(*end)), kind, sides[team], 0.085 / inch)
        back = own[own["success"]]

        def share(part):
            n = int(part["success"].sum())
            return f"{n} of {len(part)}"

        low, high = own["loss_x"].lt(33.3), own["loss_x"].ge(66.7)
        pace = f"{back['elapsed_s'].mean():.1f} seconds" if len(back) else "–"
        full._figure_rows(
            fig,
            left + 0.004,
            0.284,
            0.292,
            [
                ("Won back within 5 seconds", share(own)),
                ("After losing it in the final third", share(own[high])),
                ("In the middle third", share(own[~low & ~high])),
                ("In their own third", share(own[low])),
                ("Average time to win it", pace),
            ],
            0.051,
        )
    return full.save(fig, "74_counterpress_5s.png")


def plot_gk_distribution(
    events: pd.DataFrame, players: pd.DataFrame, match_info: dict, out_dir: Path
) -> Path | None:
    """The goalkeepers' passes, and where they came for the ball or handled it."""
    sides = _sides()
    found = {team: ae.gk_actions_profile(events, players, team) for team in sides}
    if all(p["passes"].empty and p["actions"].empty for p in found.values()):
        return None
    name = {
        team: full._surname(str(p["keeper"])) if p["keeper"] else full.TEAM_NAME[team]
        for team, p in found.items()
    }
    tried = {team: len(p["passes"]) for team, p in found.items()}
    done = {
        team: int(p["passes"]["actual"].sum()) if tried[team] else 0 for team, p in found.items()
    }
    home, away = sides
    kept = [team for team in sides if tried[team]]
    if len(kept) == 2:
        title = f"{name[home]} completed {done[home]} of {_times(tried[home], 'pass', 'passes')}, {name[away]} {done[away]} of {tried[away]}"
    elif kept:
        title = f"{name[kept[0]]} completed {done[kept[0]]} of {_times(tried[kept[0]], 'pass', 'passes')}"
    else:
        title = "No passes by a goalkeeper"
    fig, y = rb.open_page(
        "Goalkeepers on the ball",
        title,
        "Each goalkeeper's passes, own goal at the bottom, and where they came for the ball or handled it.",
        _expected(pd.concat([p["passes"] for p in found.values()]))
        + "Came for the ball: a claim, a punch or a run out to clear it.",
    )

    def arrow(ax, start, end, ok, colour, z=3.0):
        full._move(
            ax,
            start,
            end,
            colour if ok else full._dim(colour, 0.42),
            1.7 if ok else 1.0,
            1.0,
            z + ok,
            10 if ok else 7,
        )

    def mark(ax, spot, came, colour, radius):
        face, edge = (rb.INK, rb.PAGE) if came else (rb.PAGE, rb.INK)
        rb.disc(ax, *spot, radius if came else radius * 0.75, face, edge, 1.6, zorder=7 + came)

    key = rb.inches(fig, [rb.LEFT, y - 0.186, 0.27, 0.176])
    for i, (kind, label) in enumerate(
        (
            (1, "Pass completed"),
            (0, "Pass not completed"),
            ("came", "Came for the ball"),
            ("held", "Save or pick-up"),
        )
    ):
        at = 0.396 * (i + 0.5)
        if kind in (0, 1):
            for x, colour in zip((0.0, 0.62), sides.values()):
                arrow(key, (x, at), (x + 0.46, at), bool(kind), colour)
        else:
            mark(key, (0.10, at), kind == "came", rb.INK, 0.085)
        key.text(1.30, at, label, color=rb.SOFT, fontsize=12, va="center")

    for team, ax, inch, left in _pitches(fig, sides, (0.325, 0.300, 0.570)):
        passes, actions = found[team]["passes"], found[team]["actions"]
        for row in passes.itertuples():
            arrow(
                ax, _spot(row.x, row.y), _spot(row.end_x, row.end_y), row.actual == 1, sides[team]
            )
        for row in actions.dropna(subset=["x", "y"]).itertuples() if len(actions) else ():
            came = row.type in ("KeeperSweeper", "Claim", "Punch")
            mark(ax, _spot(row.x, row.y), came, sides[team], 0.085 / inch)

        def of(low, high, passes=passes):
            part = (
                passes[passes["dist_m"].ge(low) & passes["dist_m"].lt(high)]
                if len(passes)
                else passes
            )
            return f"{int(part['actual'].sum())} of {len(part)}" if len(part) else "none"

        extra = float(passes["actual"].sum() - passes["xpass"].sum()) if len(passes) else 0.0
        far = found[team]["avg_dist_m"]
        rows = [
            ("Short passes, under 25 m", of(0, 25)),
            ("Medium, 25 to 45 m", of(25, 45)),
            ("Long, 45 m or more", of(45, 999)),
            (
                "Completed, against expected",
                f"{extra:+.1f}".replace("-", "−") if len(passes) else "–",
            ),
            ("Those actions, on average", f"{far:.0f} m from goal" if far == far else "–"),
        ]
        full._figure_rows(fig, left + 0.004, 0.284, 0.292, rows, 0.051)
    return full.save(fig, "77_gk_distribution.png")


def build_extension_visuals(
    events: pd.DataFrame,
    players: pd.DataFrame,
    match_info: dict,
    out_dir: Path | str,
) -> list[Path]:
    """Draw all eight boards; one the match has no data for is left out."""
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
    for name, draw in builders:
        try:
            path = draw()
            if path is not None and path.exists():
                created.append(path)
        except Exception as exc:
            print(f"  ! extension visual {name} skipped — {type(exc).__name__}: {exc}")
    return created
