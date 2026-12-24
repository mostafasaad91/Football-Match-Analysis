"""The match as a five-slide story carousel, 4:5 for X, LinkedIn and Instagram.

The November 2026 review found the four dashboard posters dense to the point
of being unreadable on a phone: one template, six small panels and four KPI
bars each, the same numbers repeated across boards and no sentence saying what
any of it meant. These slides carry one idea each, drawn large, under a
headline that states the finding:

    1  the cover      score, headline, the xG race, three numbers
    2  the attack     where each side got into the box
    3  the press      when each side pressed and where it won the ball back
    4  the players    who added the most value (VAEP), and the goalkeepers
    5  the takeaways  three sentences, the score and the crests again

2160 x 2700 px. The smallest type is about 28 px at 1080 wide.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from football_analysis.metrics import printed
from football_analysis.metrics.frame_values import surname
from football_analysis.visuals import crests
from football_analysis.visuals.report_board import halo, leader, place_label, text_width
from football_analysis.visuals.typography import display
from football_analysis.visuals.visualization_components import (
    BG_DARK,
    BG_PANEL,
    EVENT_HIGHLIGHT,
    GRID_COL,
    HIGHLIGHT_LABEL,
    PITCH_LINE,
    PITCH_LINE_ALPHA,
    TEXT_DIM,
    TEXT_MAIN,
    text_on_fill,
    themed_pitch,
)

W, H, DPI = 10.8, 13.5, 200
MARGIN = 0.06
SLIDES = 5


def _truthy(s: pd.Series) -> pd.Series:
    return (
        s.fillna(False) if s.dtype == bool else s.astype(str).str.lower().isin({"true", "1", "yes"})
    )


class Story:
    def __init__(
        self,
        events,
        xg,
        info,
        out_dir,
        home_color,
        away_color,
        score,
        competition,
        date,
        facts=None,
    ):
        self.e = events
        self.xg = xg
        self.info = info
        self.out = Path(out_dir)
        self.hid, self.aid = info.get("home_id"), info.get("away_id")
        self.hname, self.aname = str(info.get("home_name")), str(info.get("away_name"))
        self.hc, self.ac = home_color, away_color
        self.score = score
        self.competition = competition
        self.date = date
        # The package's facts record (facts.json). Every number below that has an
        # id in it is read from there; None (an older package) keeps the old
        # computation from the events.
        self.facts = facts

    # ── the facts record ────────────────────────────────────────────────
    def fact(self, side: str, metric: str):
        """facts.json's value of ``metric`` for ``side`` ("home"/"away"), or None."""
        return _recorded(self, side, metric)

    def side_of(self, tid) -> str:
        return "home" if tid == self.hid else "away"

    def vaep_table(self, players) -> pd.DataFrame:
        """Players by VAEP, highest first: facts.json's, else computed from the events."""
        recorded = (self.facts or {}).get("players") or {}
        rows = [
            {
                "player": name,
                "team_id": p.get("team_id"),
                "vaep": float(p["vaep"]),
                "minutes": p.get("minutes"),
            }
            for name, p in recorded.items()
            if p.get("vaep") is not None
        ]
        if rows:
            table = pd.DataFrame(rows).sort_values("vaep", ascending=False, kind="stable")
            return table.reset_index(drop=True)
        from football_analysis.metrics.vaep import load_model, player_vaep

        return player_vaep(self.e, players) if load_model() is not None else pd.DataFrame()

    # ── chrome ─────────────────────────────────────────────────────────
    def page(self, number: int, kicker: str, headline: str):
        fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG_DARK)
        fig.text(MARGIN, 0.955, f"{kicker.upper()}", color=TEXT_DIM, fontsize=15, fontweight="bold")
        fig.text(
            1 - MARGIN,
            0.955,
            f"{number} / {SLIDES}",
            color=TEXT_DIM,
            fontsize=15,
            fontweight="bold",
            ha="right",
        )
        if chr(10) not in headline:
            headline = _wrap(headline, 38)
        fig.text(MARGIN, 0.905, headline, color=TEXT_MAIN, va="top", **display(40))
        # Score strip at the foot of every slide, so a single slide shared
        # alone still says which match it is.
        fig.add_artist(plt.Line2D([MARGIN, 1 - MARGIN], [0.075, 0.075], color=GRID_COL, lw=1.2))
        fig.text(
            MARGIN,
            0.04,
            f"{self.hname}  {self.score}  {self.aname}",
            color=TEXT_MAIN,
            fontsize=17,
            fontweight="bold",
            va="center",
        )
        fig.text(
            1 - MARGIN,
            0.04,
            f"{self.competition} · {self.date}",
            color=TEXT_DIM,
            fontsize=14,
            ha="right",
            va="center",
        )
        fig.add_artist(plt.Rectangle((0, 0), 0.5, 0.008, color=self.hc, transform=fig.transFigure))
        fig.add_artist(
            plt.Rectangle((0.5, 0), 0.5, 0.008, color=self.ac, transform=fig.transFigure)
        )
        return fig

    def save(self, fig, name: str) -> Path:
        path = self.out / name
        printed.attach(name)
        fig.savefig(path, dpi=DPI, facecolor=BG_DARK)
        plt.close(fig)
        return path

    def stat(self, fig, x, y, label, home, away, fmt="{:.2f}"):
        fig.text(x, y, label.upper(), color=TEXT_DIM, fontsize=14, fontweight="bold")
        fig.text(x, y - 0.045, fmt.format(home), color=self.hc, **display(44))
        fig.text(x + 0.13, y - 0.045, fmt.format(away), color=self.ac, **display(44))

    # ── data ───────────────────────────────────────────────────────────
    def shots(self):
        s = self.e[_truthy(self.e.get("is_shot", pd.Series(False, index=self.e.index)))]
        if "is_penalty_shootout" in s.columns:
            s = s[~_truthy(s["is_penalty_shootout"])]
        return s

    # ── slides ─────────────────────────────────────────────────────────
    def _name_goals(self, fig, ax, goals, lines) -> None:
        """Write each scorer beside their dot, clear of the other dots, names and the lines.

        Goals a few minutes apart used to print one name across another's dot.
        """
        spot = ax.get_position()
        # A clear layer over the chart, measured in tenths of an inch.
        wide, tall = spot.width * W * 10, spot.height * H * 10
        low, high = ax.get_ylim()
        (first, last) = ax.get_xlim()
        ax.set_ylim(low, high)
        layer = fig.add_axes(spot, facecolor="none", zorder=ax.get_zorder() + 1)
        layer.set(xlim=(0, wide), ylim=(0, tall))
        layer.axis("off")

        def place(x, y):
            return (np.asarray(x) - first) / (last - first) * wide, (np.asarray(y) - low) / (
                high - low
            ) * tall

        ink = []
        for minutes, xg in lines:
            fine = np.linspace(first, last, 400)
            at = np.clip(np.searchsorted(minutes, fine, side="right") - 1, 0, len(xg) - 1)
            ink.append(np.column_stack(place(fine, xg[at])))
            for minute, before, after in zip(minutes[1:], xg[:-1], xg[1:]):
                # A point every half unit, so no name fits between two of them.
                steps = 2 + int(abs(after - before) / (high - low) * tall * 2)
                climb = np.linspace(before, after, steps)
                ink.append(np.column_stack(place(np.full(steps, minute), climb)))
        ink = np.vstack(ink)
        weights = np.full(len(ink), 0.8)
        font = dict(fontsize=13, fontweight="bold")
        discs = [(*(float(v) for v in place(x, y)), 1.3) for x, y, _ in goals]
        taken: list = []
        for disc, (_, _, name) in zip(discs, goals):
            size = (text_width(fig, name, **font) * W * 10 + 0.3, 13 * 1.15 / 7.2)
            edge = (0.3, 0.3, wide + 0.4, tall)
            found = place_label(disc, size, discs, taken, edge, ink, weights, apart=0.2)
            # In a crowd, further off with a line back to its dot rather than unnamed.
            found = found or place_label(disc, size, discs, taken, edge, ink, weights, reach=wide)
            if found is None:
                continue
            box, _, gap = found
            taken.append(box)
            if gap > 1.5:
                leader(layer, disc, box, TEXT_DIM)
            layer.text(
                (box[0] + box[2]) / 2,
                (box[1] + box[3]) / 2,
                name,
                color=TEXT_MAIN,
                ha="center",
                va="center",
                path_effects=halo(3),
                zorder=9,
                **font,
            )

    def cover(self, headline: str, extras: dict) -> Path:
        fig = self.page(1, "Match study", headline)
        for x, tid, name, colour, ha in (
            (MARGIN + 0.07, self.hid, self.hname, self.hc, "left"),
            (1 - MARGIN - 0.07, self.aid, self.aname, self.ac, "right"),
        ):
            crests.place_crest(
                fig,
                x,
                0.70,
                int(tid),
                monogram=name[:3].upper(),
                colour=colour,
                width=0.12,
                background=BG_DARK,
                zorder=10,
            )
        fig.text(0.5, 0.70, self.score, color=TEXT_MAIN, ha="center", va="center", **display(96))
        fig.text(
            MARGIN + 0.07,
            0.625,
            self.hname,
            color=TEXT_MAIN,
            ha="center",
            fontsize=18,
            fontweight="bold",
        )
        fig.text(
            1 - MARGIN - 0.07,
            0.625,
            self.aname,
            color=TEXT_MAIN,
            ha="center",
            fontsize=18,
            fontweight="bold",
        )
        # The xG race, large.
        ax = fig.add_axes([MARGIN + 0.02, 0.27, 1 - 2 * MARGIN - 0.04, 0.30])
        ax.set_facecolor((0, 0, 0, 0))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID_COL)
        ax.tick_params(colors=TEXT_DIM, labelsize=13)
        shots = self.shots()
        end = max(90, int(pd.to_numeric(self.e["minute"], errors="coerce").max()))
        goals_drawn, lines = [], []
        for tid, colour in ((self.hid, self.hc), (self.aid, self.ac)):
            own = shots[shots["team_id"] == tid].sort_values("minute")
            minutes = np.concatenate([[0], pd.to_numeric(own["minute"]).to_numpy(), [end]])
            cum = np.concatenate(
                [[0], pd.to_numeric(own["xG"], errors="coerce").fillna(0).cumsum().to_numpy()]
            )
            cum = np.append(cum, cum[-1])
            ax.step(minutes, cum, where="post", color=colour, lw=4)
            lines.append((minutes.astype(float), cum.astype(float)))
            goals = own[_truthy(own.get("is_goal", pd.Series(False, index=own.index)))]
            for _, g in goals.iterrows():
                y = float(pd.to_numeric(own.loc[: g.name, "xG"], errors="coerce").fillna(0).sum())
                ax.scatter(
                    [g["minute"]], [y], s=260, color=colour, edgecolor="white", lw=2, zorder=5
                )
                name = f"{surname(str(g['player']))} {int(g['minute'])}'"
                goals_drawn.append((float(g["minute"]), y, name))
        ax.set_xlim(0, end)
        self._name_goals(fig, ax, goals_drawn, lines)
        ax.set_xlabel("Minute", color=TEXT_DIM, fontsize=13)
        ax.set_ylabel("Cumulative xG", color=TEXT_DIM, fontsize=13)
        ax.grid(axis="y", color=GRID_COL, lw=0.8)
        xg = _team_xg(self)
        xp = extras.get("expected_points", {})
        ctl = extras.get("game_control", {})
        self.stat(fig, MARGIN, 0.19, "Expected goals", xg.get(self.hname, 0), xg.get(self.aname, 0))
        self.stat(
            fig,
            MARGIN + 0.31,
            0.19,
            "Expected points",
            xp.get("home_xpts", 0),
            xp.get("away_xpts", 0),
            "{:.1f}",
        )
        self.stat(
            fig,
            MARGIN + 0.62,
            0.19,
            "Time as likelier winner",
            ctl.get("home", 0),
            ctl.get("away", 0),
            "{:.0f}%",
        )
        return self.save(fig, "story_01_cover.png")

    # -- shared drawing helpers ------------------------------------------
    def clean(self, ax):
        ax.set_facecolor((0, 0, 0, 0))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID_COL)
        ax.tick_params(colors=TEXT_DIM, labelsize=12)

    def section(self, fig, x, y, text):
        fig.text(x, y, text.upper(), color=TEXT_DIM, fontsize=13, fontweight="bold")

    def mirror_bars(self, fig, rect, rows, fmt="{:g}"):
        """Comparison rows: label in the middle, home bar growing left, away bar growing right."""
        x0, y0, w, h = rect
        step = h / max(len(rows), 1)
        for i, (label, hv, av) in enumerate(rows):
            y = y0 + h - (i + 0.5) * step
            top = max(hv, av, 1e-9)
            half = w / 2 - 0.12
            fig.text(
                x0 + w / 2,
                y + step * 0.36,  # clear of the figures when both bars are short
                label.upper(),
                ha="center",
                va="center",
                color=TEXT_DIM,
                fontsize=11,
                fontweight="bold",
            )
            for value, colour, sign in ((hv, self.hc, -1), (av, self.ac, 1)):
                length = half * value / top
                start = x0 + w / 2 + sign * 0.012
                left = start - length if sign < 0 else start
                fig.add_artist(
                    plt.Rectangle(
                        (left, y - step * 0.20),
                        length,
                        step * 0.28,
                        transform=fig.transFigure,
                        color=colour,
                        alpha=0.9,
                    )
                )
                fig.text(
                    start + sign * (length + 0.012),
                    y - step * 0.06,
                    fmt.format(value),
                    color=colour,
                    ha="right" if sign < 0 else "left",
                    va="center",
                    **display(22),
                )

    def half_pitch(self, fig, rect, x_from=60):
        ax = fig.add_axes(rect)
        themed_pitch(ax)
        ax.set_xlim(x_from, 102)
        ax.set_ylim(-2, 102)
        ax.set_aspect(68 / 105)
        return ax

    # -- slide 2: the attack ---------------------------------------------
    def attack(self, extras: dict) -> Path:
        from football_analysis.metrics.match_metrics import (
            box_entry_mask,
            build_possessions,
            possession_ids_for,
            team_advanced_metrics,
        )

        mask = box_entry_mask(self.e)
        annotated, possessions = build_possessions(self.e)
        shot_ids = set(possessions.loc[possessions["shots"].fillna(0) > 0, "possession_id"])
        counts, lanes = {}, {}
        for tid in (self.hid, self.aid):
            own = self.e[mask & (self.e["team_id"] == tid)]
            recorded = self.fact(self.side_of(tid), "box_entries")
            counts[tid] = int(recorded) if recorded is not None else len(own)
            y = pd.to_numeric(own["y"], errors="coerce")
            lanes[tid] = pd.Series(
                np.where(y < 33.3, "right", np.where(y > 66.7, "left", "centre"))
            ).value_counts()
        leader = self.hid if counts[self.hid] >= counts[self.aid] else self.aid
        lname = self.hname if leader == self.hid else self.aname
        top_lane = lanes[leader].idxmax() if len(lanes[leader]) else "centre"
        share = lanes[leader].max() / max(int(lanes[leader].sum()), 1)
        fig = self.page(
            2,
            "How they attacked",
            f"{lname} got into the box {counts[leader]} times, {share:.0%} of them down the {top_lane}",
        )
        # Row 1: box entries on the attacking third; the ones that led to a shot lit up.
        for i, (tid, name, colour) in enumerate(
            ((self.hid, self.hname, self.hc), (self.aid, self.aname, self.ac))
        ):
            x0 = MARGIN + i * 0.46
            ax = self.half_pitch(fig, [x0, 0.54, 0.42, 0.25])
            own = self.e[mask & (self.e["team_id"] == tid)]
            led = (
                possession_ids_for(annotated, self.e, own.index).isin(shot_ids)
                if len(own)
                else pd.Series(dtype=bool)
            )
            for (_, r), hit in zip(own.iterrows(), led):
                ax.annotate(
                    "",
                    xy=(r["end_x"], r["end_y"]),
                    xytext=(r["x"], r["y"]),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=EVENT_HIGHLIGHT if hit else colour,
                        lw=2.4 if hit else 1.6,
                        alpha=0.95 if hit else 0.65,
                    ),
                )
            to_shot = self.fact(self.side_of(tid), "box_entries_to_shot")
            to_shot = int(to_shot) if to_shot is not None else int(led.sum())
            fig.text(
                x0,
                0.80,
                f"{name.upper()}  ·  {counts[tid]} ENTRIES  ·  {to_shot} → SHOT",
                color=colour,
                fontsize=12,
                fontweight="bold",
            )
        fig.text(
            MARGIN,
            0.515,
            f"Box entries · {HIGHLIGHT_LABEL.split()[0].lower()} arrows: a shot followed in the same possession",
            color=TEXT_DIM,
            fontsize=11,
        )
        # Row 2 left: the attacking funnel.
        self.section(fig, MARGIN, 0.47, "From possession to shot")
        # The same funnel, stage for stage, as the possession-funnel board and
        # the article's funnel paragraph. This slide used its own rules (18
        # "reached the final third" beside 36 on the board) and so contradicted
        # the package it summarises.
        stage_ids = ("funnel_possessions", "funnel_final_third", "funnel_box", "funnel_shot")
        stages = {side: [self.fact(side, m) for m in stage_ids] for side in ("home", "away")}
        if any(v is None for values in stages.values() for v in values):
            from football_analysis.metrics.match_insights import (
                possession_observations,
                stage_counts,
            )

            _actions, observed = possession_observations(self.e)
            stages = {
                "home": stage_counts(observed, self.hid),
                "away": stage_counts(observed, self.aid),
            }
        home_stages, away_stages = stages["home"], stages["away"]
        labels = (
            "Possessions",
            "Reached final third",
            "Touched the ball in the box",
            "Shot from there",
        )
        rows = [(label, int(home_stages[i]), int(away_stages[i])) for i, label in enumerate(labels)]
        self.mirror_bars(fig, (MARGIN, 0.265, 0.43, 0.195), rows)
        # Row 2 right: where the chances came from.
        self.section(fig, 0.53, 0.47, "Where the xG came from")
        ax = fig.add_axes([0.62, 0.30, 0.32, 0.15])
        self.clean(ax)
        shades = {
            "Open play": 1.0,
            "Counter": 0.78,
            "Corner": 0.58,
            "Free kick": 0.45,
            "Throw-in": 0.34,
            "Penalty": 0.25,
        }
        team_xg = _team_xg(self)
        # Fix the x range before drawing, so a label can be measured against
        # the segment it names (the axis used to autoscale after the loop).
        reach = max(
            max(
                sum(extras[k]["xg_by_situation"][name]["xG"] for name in shades),
                team_xg.get(self.hname if k == "home" else self.aname, 0.0),
            )
            for k in ("home", "away")
        )
        ax.set_xlim(0, max(reach, 0.1) * 1.22)
        for j, (key, colour) in enumerate((("home", self.hc), ("away", self.ac))):
            left = 0.0
            sit = extras[key]["xg_by_situation"]
            for label, alpha in shades.items():
                v = sit[label]["xG"]
                if v <= 0:
                    continue
                ax.barh(
                    1 - j,
                    v,
                    left=left,
                    color=colour,
                    alpha=alpha,
                    height=0.6,
                    edgecolor=BG_DARK,
                    lw=1.5,
                )
                # A segment is named only when its name fits inside it:
                # three neighbouring 0.4-xG segments each cleared the old
                # bar and printed "CountCornerPenalty" over one another.
                name = ax.text(
                    left + v / 2,
                    1 - j,
                    label.split()[0],
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    # The ink for the shade drawn: "Penalty" was black on a dark tint.
                    color=text_on_fill(_over_page(colour, alpha)),
                    fontweight="bold",
                )
                try:
                    fig.canvas.draw()
                    renderer = fig.canvas.get_renderer()
                    text_w = name.get_window_extent(renderer).width
                    seg = (
                        ax.transData.transform((left + v, 0))[0]
                        - ax.transData.transform((left, 0))[0]
                    )
                    if text_w + 6 > seg:
                        name.remove()
                except Exception:
                    if v < 0.4:
                        name.remove()
                left += v
            # The total is the side's xG as every other page states it: the
            # situation parts summed to 1.39 beside a 1.38 on the cover.
            total = team_xg.get(self.hname if key == "home" else self.aname, left)
            ax.text(left + 0.04, 1 - j, f"{total:.2f}", va="center", color=colour, **display(20))
        ax.set_yticks([1, 0])
        ax.set_yticklabels([self.hname, self.aname], color=TEXT_MAIN, fontsize=12)
        ax.set_xlabel("expected goals by situation", color=TEXT_DIM, fontsize=10.5)
        # Row 3: the numbers behind it.
        tm = team_advanced_metrics(self.e, {"home_id": self.hid, "away_id": self.aid})
        progressive = {}
        for side in ("home", "away"):
            recorded = self.fact(side, "progressive_passes")
            progressive[side] = recorded if recorded is not None else tm[side]["progressive_passes"]
        self.section(fig, MARGIN, 0.225, "The numbers behind it")
        self.mirror_bars(
            fig,
            (MARGIN, 0.09, 1 - 2 * MARGIN, 0.13),
            [
                (
                    "Progressive passes",
                    progressive["home"],
                    progressive["away"],
                ),
                (
                    "Deep completions",
                    tm["home"]["deep_completions"],
                    tm["away"]["deep_completions"],
                ),
            ],
        )
        return self.save(fig, "story_02_attack.png")

    # -- slide 3: the press ----------------------------------------------
    def press(self, extras: dict) -> Path:
        from football_analysis.metrics.match_metrics import (
            build_possessions,
            high_regain_events,
            team_advanced_metrics,
        )

        def overall(rows):
            p, a = sum(r["passes"] for r in rows), sum(r["actions"] for r in rows)
            return p / a if a else float("nan")

        h, a = extras["home"]["ppda_timeline"], extras["away"]["ppda_timeline"]
        # The headline PPDA is the record's match figure; the timeline's bins
        # (which have no id) only draw the line chart.
        hp, ap = self.fact("home", "ppda"), self.fact("away", "ppda")
        if hp is None or ap is None:
            hp, ap = overall(h), overall(a)
        fig = self.page(3, "Without the ball", _press_headline(self.hname, self.aname, hp, ap))
        # Row 1: pressing through the match.
        self.section(fig, MARGIN, 0.80, "Pressing through the match  ·  higher = more pressing")
        ax = fig.add_axes([MARGIN + 0.05, 0.605, 1 - 2 * MARGIN - 0.07, 0.175])
        self.clean(ax)
        xs = np.arange(len(h))
        for rows, colour in ((h, self.hc), (a, self.ac)):
            vals = [min(r["ppda"], 30) if r["ppda"] is not None else np.nan for r in rows]
            ax.plot(xs, vals, color=colour, lw=4, marker="o", ms=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{r['start']}–{r['end']}'" for r in h])
        ax.set_ylim(32, 0)
        ax.set_ylabel("PPDA", color=TEXT_DIM, fontsize=11)
        ax.grid(axis="y", color=GRID_COL, lw=0.8)
        # Row 2: where each side won the ball high, by what followed.
        annotated, possessions = build_possessions(self.e)
        by_id = possessions.set_index("possession_id")
        for i, (tid, name, colour) in enumerate(
            ((self.hid, self.hname, self.hc), (self.aid, self.aname, self.ac))
        ):
            x0 = MARGIN + i * 0.46
            pitch = self.half_pitch(fig, [x0, 0.30, 0.42, 0.235], x_from=55)
            regains = high_regain_events(self.e, tid).dropna(subset=["x", "y"])
            if len(regains):
                pid = annotated.loc[regains.index, "possession_id"]
                shots = pid.map(by_id["shots"]).fillna(0).to_numpy()
                box = pid.map(by_id["box_entries"]).fillna(0).to_numpy()
            else:
                shots = box = np.array([])
            xs_, ys_ = (
                pd.to_numeric(regains["x"]).to_numpy(),
                pd.to_numeric(regains["y"]).to_numpy(),
            )
            groups = (
                (shots > 0, "*", 520, "white", colour, 1.0),
                ((shots == 0) & (box > 0), "s", 170, colour, "white", 0.95),
                ((shots == 0) & (box == 0), "o", 120, colour, "white", 0.55),
            )
            for sel, marker, size, face, edge, alpha in groups:
                if len(sel) and sel.any():
                    pitch.scatter(
                        xs_[sel],
                        ys_[sel],
                        s=size,
                        marker=marker,
                        color=face,
                        edgecolor=edge,
                        lw=1.4,
                        alpha=alpha,
                        zorder=4,
                    )
            n_regains = self.fact(self.side_of(tid), "high_regains")
            n_regains = int(n_regains) if n_regains is not None else len(regains)
            n_shot = self.fact(self.side_of(tid), "high_regains_to_shot")
            n_shot = int(n_shot) if n_shot is not None else int((shots > 0).sum())
            fig.text(
                x0,
                0.548,
                f"{name.upper()}  ·  {n_regains} HIGH REGAINS  ·  {n_shot} → SHOT",
                color=colour,
                fontsize=12,
                fontweight="bold",
            )
        fig.text(
            MARGIN,
            0.278,
            "Star: a shot followed  ·  square: reached the box  ·  dot: nothing came of it",
            color=TEXT_DIM,
            fontsize=11,
        )
        # Row 3: winning it back, and paying for losing it.
        tm = team_advanced_metrics(self.e, {"home_id": self.hid, "away_id": self.aid})
        self.section(fig, MARGIN, 0.24, "Winning it back, and paying for losing it")
        self.mirror_bars(
            fig,
            (MARGIN, 0.085, 1 - 2 * MARGIN, 0.15),
            [
                (
                    "Counter-press regains",
                    tm["home"]["counterpress_regains"],
                    tm["away"]["counterpress_regains"],
                ),
                (
                    "Dangerous counters conceded",
                    tm["home"]["rest_defence_dangerous_counters"],
                    tm["away"]["rest_defence_dangerous_counters"],
                ),
                (
                    "Tactical fouls",
                    extras["home"]["tactical_fouls"],
                    extras["away"]["tactical_fouls"],
                ),
            ],
        )
        return self.save(fig, "story_03_press.png")

    def players(self, players: pd.DataFrame | None, table: pd.DataFrame | None = None) -> Path:
        if table is None:
            table = self.vaep_table(players)
        top = table.iloc[0] if len(table) else None
        headline = (
            f"{surname(str(top['player']))} added the most value: {top['vaep']:+.2f} goals on VAEP"
            if top is not None
            else "The players who shaped it"
        )
        fig = self.page(4, "The players", headline)
        from football_analysis.metrics.vaep import action_values
        from football_analysis.visuals.vaep_visuals import draw_split_bars, draw_value_map

        values = action_values(self.e)
        spots = []
        # Two value maps stacked: each side's players where they did their
        # work, discs sized by the value they added.
        ax = fig.add_axes([MARGIN - 0.02, 0.33, 1 - 2 * MARGIN + 0.04, 0.42])
        placed: list = []
        for i, (tid, name, colour) in enumerate(
            ((self.hid, self.hname, self.hc), (self.aid, self.aname, self.ac))
        ):
            spots.append(
                (
                    draw_value_map(
                        ax,
                        values,
                        tid,
                        colour,
                        label_top=0,
                        size_scale=2400,
                        fontsize=12,
                        flip=bool(i),
                        draw_pitch=(i == 0),
                        placed=placed,
                    ),
                    colour,
                )
            )
            team_total = values[values["team_id"] == tid]["vaep"].sum() if len(values) else 0.0
            label = (
                f"{name.upper()}  {team_total:+.2f}  →"
                if i == 0
                else f"←  {name.upper()}  {team_total:+.2f}"
            )
            fig.text(
                MARGIN if i == 0 else 1 - MARGIN,
                0.775,
                label,
                color=colour,
                fontsize=19,
                fontweight="bold",
                ha="left" if i == 0 else "right",
            )
        # Place both teams' labels together using the project's scatter labeler
        # so labels avoid each other, keep leader lines thin, and clear discs.
        top_frames = [s.head(5).dropna(subset=["x", "y"]) for s, _ in spots if not s.empty]
        top_frames = [frame for frame in top_frames if not frame.empty]
        if top_frames:
            from football_analysis.visuals.scatter_labels import (
                _segments_cross,
                label_players,
                short_names,
            )

            labelled = pd.concat(top_frames, ignore_index=True)
            short = short_names(labelled["player"])
            labelled = labelled.assign(
                player=[f"{name} {v:+.2f}" for name, v in zip(short, labelled["vaep"])]
            )
            # The pitch keeps its shape only once this has run, and the places
            # below are measured in pixels.
            ax.apply_aspect()
            labels = label_players(
                ax,
                labelled,
                "x",
                "y",
                color=TEXT_MAIN,
                background=BG_DARK,
                fontsize=12,
                short=False,
            )
            _clear_discs(ax, labels, _segments_cross)
        bars = fig.add_axes([MARGIN + 0.12, 0.155, 0.62, 0.12])
        draw_split_bars(bars, spots, n=5, fontsize=12)
        fig.text(
            MARGIN,
            0.128,
            _wrap(
                "Disc: a player at the average spot of their actions, sized by the value "
                "they added (VAEP: how much each action raised the chance of scoring and "
                "lowered the chance of conceding). Bars: attack solid, defence faded.",
                96,
            ),
            color=TEXT_DIM,
            fontsize=11,
            va="top",
        )
        return self.save(fig, "story_04_players.png")

    def takeaways(self, lines: list[str], extras: dict, table: pd.DataFrame) -> Path:
        fig = self.page(5, "Takeaways", "What the match told us")
        xp, ctl = extras.get("expected_points", {}), extras.get("game_control", {})
        grey = "#7A7488"
        minis = [
            (
                "Chances replayed",
                [
                    (f"{self.hname} win", xp.get("home_win", 0), self.hc),
                    ("Draw", xp.get("draw", 0), grey),
                    (f"{self.aname} win", xp.get("away_win", 0), self.ac),
                ],
            ),
            (
                "Likelier winner, share of the match",
                [
                    (self.hname, ctl.get("home", 0) / 100, self.hc),
                    ("Level", ctl.get("level", 0) / 100, grey),
                    (self.aname, ctl.get("away", 0) / 100, self.ac),
                ],
            ),
        ]
        sp = (_set_pieces(self, extras, "home"), _set_pieces(self, extras, "away"))
        total_sp = max(sp[0]["set_piece_xg"] + sp[1]["set_piece_xg"], 0.01)
        set_piece_mini = (
            "Set-piece xG",
            [
                (self.hname, sp[0]["set_piece_xg"] / total_sp, self.hc),
                (self.aname, sp[1]["set_piece_xg"] / total_sp, self.ac),
            ],
        )

        def chart_for(line: str):
            """The chart that illustrates this point. Charts used to be dealt out
            by position, so the VAEP leaders could sit under the line about who
            was the likelier winner and the control bar under the VAEP line."""
            flat = " ".join(line.split())
            if "dead balls" in flat:
                return set_piece_mini
            if "VAEP" in flat:
                return "vaep"
            if "likelier winner" in flat:
                return minis[1]
            return minis[0]

        for i, line in enumerate(lines[:3]):
            y = 0.80 - i * 0.205
            fig.add_artist(
                FancyBboxPatch(
                    (MARGIN, y - 0.18),
                    1 - 2 * MARGIN,
                    0.19,
                    boxstyle="round,pad=0,rounding_size=0.015",
                    transform=fig.transFigure,
                    facecolor=(1, 1, 1, 0.045),
                    edgecolor=(1, 1, 1, 0.12),
                    lw=1,
                )
            )
            fig.text(
                MARGIN + 0.025,
                y - 0.012,
                f"{i + 1}",
                color=self.hc if i % 2 == 0 else self.ac,
                va="top",
                **display(58),
            )
            fig.text(MARGIN + 0.10, y - 0.016, line, color=TEXT_MAIN, va="top", fontsize=16.5)
            mx, mw, my = MARGIN + 0.10, 1 - 2 * MARGIN - 0.13, y - 0.148
            chart = chart_for(line)
            if chart != "vaep":
                title, parts = chart
                fig.text(
                    mx, my + 0.036, title.upper(), color=TEXT_DIM, fontsize=10, fontweight="bold"
                )
                left = mx
                for label, share, colour in parts:
                    width = mw * max(share, 0)
                    fig.add_artist(
                        plt.Rectangle(
                            (left, my),
                            width,
                            0.026,
                            transform=fig.transFigure,
                            color=colour,
                            alpha=0.95,
                        )
                    )
                    if share >= 0.14:
                        text = fig.text(
                            left + width / 2,
                            my + 0.013,
                            f"{label} {share:.0%}",
                            ha="center",
                            va="center",
                            fontsize=10,
                            fontweight="bold",
                            color="#111111" if _light(colour) else "white",
                        )
                        # A long name ran over the next part and off the end of the bar.
                        name = label.removesuffix(" win")
                        for shorter, size in ((name, 10), (name, 8), ("", 10)):
                            if text.get_window_extent().width <= 0.94 * width * fig.bbox.width:
                                break
                            text.set_text(f"{shorter} {share:.0%}".strip())
                            text.set_fontsize(size)
                    left += width
            elif len(table):
                top = table.head(3)
                fig.text(
                    mx,
                    my + 0.068,
                    "MOST VALUE ADDED (VAEP)",
                    color=TEXT_DIM,
                    fontsize=10,
                    fontweight="bold",
                )
                peak = max(float(top["vaep"].max()), 0.1)
                slot = mw / 3
                for j, r in enumerate(top.itertuples()):
                    colour = self.hc if r.team_id == self.hid else self.ac
                    bx = mx + j * slot
                    width = (slot - 0.15) * max(r.vaep, 0) / peak
                    # Name above its own bar, so long surnames never run into the bar.
                    fig.text(
                        bx,
                        my + 0.04,
                        surname(str(r.player)),
                        color=TEXT_MAIN,
                        va="center",
                        fontsize=11,
                        fontweight="bold",
                    )
                    fig.add_artist(
                        plt.Rectangle(
                            (bx, my),
                            width,
                            0.026,
                            transform=fig.transFigure,
                            color=colour,
                            alpha=0.95,
                        )
                    )
                    fig.text(
                        bx + width + 0.008,
                        my + 0.013,
                        f"{r.vaep:+.2f}",
                        color=_readable_on_dark(colour),
                        va="center",
                        fontsize=11,
                        fontweight="bold",
                    )
        for x, tid, name, colour in (
            (0.36, self.hid, self.hname, self.hc),
            (0.64, self.aid, self.aname, self.ac),
        ):
            crests.place_crest(
                fig,
                x,
                0.13,
                int(tid),
                monogram=name[:3].upper(),
                colour=colour,
                width=0.085,
                background=BG_DARK,
                zorder=10,
            )
        fig.text(0.5, 0.13, self.score, color=TEXT_MAIN, ha="center", va="center", **display(46))
        return self.save(fig, "story_05_takeaways.png")


def _clear_discs(ax, labels, segments_cross, pad: float = 4.0) -> None:
    """Move any label whose box hits a scatter disc clear of discs and labels."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer).padded(-5)
    discs = []
    for coll in ax.collections:
        if not hasattr(coll, "get_sizes"):
            continue
        sizes = coll.get_sizes()
        if not len(sizes):
            continue
        for idx, (dx, dy) in enumerate(coll.get_offsets()):
            if not (np.isfinite(dx) and np.isfinite(dy)):
                continue
            area = float(sizes[idx if idx < len(sizes) else 0])
            if area < 50:  # ignore centre/penalty spots from themed_pitch
                continue
            cx, cy = ax.transData.transform((dx, dy))
            discs.append((float(cx), float(cy), 0.5 * float(np.sqrt(area)) * fig.dpi / 72.0))
    if not discs or not labels:
        return

    def disc_hits(box):
        hits = 0
        for dx, dy, r in discs:
            nx = min(max(dx, box.x0), box.x1)
            ny = min(max(dy, box.y0), box.y1)
            if (dx - nx) ** 2 + (dy - ny) ** 2 < (r + pad) ** 2:
                hits += 1
        return hits

    anchors = [tuple(float(v) for v in ax.transData.transform(ann.xy)) for ann in labels]
    # The words alone: an annotation's own extent takes in its leader line, which
    # always touches the disc it leads to.
    for ann in labels:
        ann.update_positions(renderer)
    boxes = [Text.get_window_extent(ann, renderer) for ann in labels]
    centers = [((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0) for b in boxes]
    own_radii = [
        min(discs, key=lambda d: (d[0] - px) ** 2 + (d[1] - py) ** 2)[2] for px, py in anchors
    ]

    keep = [i for i in range(len(labels)) if disc_hits(boxes[i]) == 0]
    move = [i for i in range(len(labels)) if disc_hits(boxes[i]) > 0]
    occupied = [boxes[i] for i in keep]
    leaders = [(anchors[i], centers[i]) for i in keep]

    to_axes = ax.transAxes.inverted().transform
    for i in move:
        ann = labels[i]
        px, py = anchors[i]
        w, h = float(boxes[i].width), float(boxes[i].height)
        own_r = own_radii[i]
        best = None
        for extra in (0, 22, 48, 80, 120, 170, 230):
            rx = own_r + pad + w / 2.0 + 4.0 + extra
            ry = own_r + pad + h / 2.0 + 4.0 + extra
            for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                cx = px + rx * float(np.cos(angle))
                cy = py + ry * float(np.sin(angle))
                if bounds.width >= w:
                    cx = float(np.clip(cx, bounds.x0 + w / 2.0, bounds.x1 - w / 2.0))
                else:
                    cx = float((bounds.x0 + bounds.x1) / 2.0)
                if bounds.height >= h:
                    cy = float(np.clip(cy, bounds.y0 + h / 2.0, bounds.y1 - h / 2.0))
                else:
                    cy = float((bounds.y0 + bounds.y1) / 2.0)
                box = Bbox.from_bounds(cx - w / 2.0, cy - h / 2.0, w, h)
                overlaps = sum(box.overlaps(other) for other in occupied)
                hits = disc_hits(box)
                crossings = sum(segments_cross((px, py), (cx, cy), a, b) for a, b in leaders)
                cost = (overlaps, hits, crossings, (cx - px) ** 2 + (cy - py) ** 2)
                if best is None or cost < best[0]:
                    best = (cost, cx, cy, box)
        _, cx, cy, box = best
        ann.xyann = tuple(float(v) for v in to_axes((cx, cy)))
        occupied.append(box)
        leaders.append(((px, py), (cx, cy)))


def _recorded(story, side: str, metric: str):
    """facts.json's value of ``metric`` for ``side``, or None (no record, no id)."""
    facts = getattr(story, "facts", None)
    if not facts:
        return None
    value = ((facts.get("sides") or {}).get(side) or {}).get(metric)
    if value is not None:
        # Held for the slide being drawn; Story.save names it (printed_metrics.json).
        printed.pend(metric, side, value)
    return value


def _team_xg(story) -> dict[str, float]:
    """Each side's xG by team name: facts.json's, else xg.csv's."""
    out: dict[str, float] = {}
    if "team" in story.xg:
        out = {str(r["team"]): float(r["xG"]) for _, r in story.xg.iterrows()}
    for side, name in (("home", story.hname), ("away", story.aname)):
        value = _recorded(story, side, "xg")
        if value is not None:
            out[name] = float(value)
    return out


def _set_pieces(story, extras: dict, side: str) -> dict:
    """The side's dead-ball figures: facts.json's where it has them."""
    sp = dict(extras[side]["set_pieces"])
    for mine, metric in (
        ("set_piece_xg", "dead_ball_xg"),
        ("set_piece_goals", "dead_ball_goals"),
        ("set_piece_shots", "dead_ball_shots"),
        ("corners", "corners_taken"),
    ):
        value = _recorded(story, side, metric)
        if value is not None:
            sp[mine] = value
    return sp


def _readable_on_dark(colour) -> str:
    from football_analysis.visuals.cover_art import _readable

    return _readable(colour)


def _over_page(colour, alpha: float) -> str:
    """The colour that shows when ``colour`` is drawn see-through on the page."""
    from matplotlib.colors import to_hex, to_rgb

    page = to_rgb(BG_DARK)
    return to_hex([alpha * c + (1 - alpha) * p for c, p in zip(to_rgb(colour), page)])


def _light(colour) -> bool:
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(colour)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55


def _wrap(text: str, width: int) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(text, width))


def _press_headline(hname: str, aname: str, hp: float, ap: float) -> str:
    """Name the harder presser only when the PPDA gap is more than 10%."""
    lo, hi = min(hp, ap), max(hp, ap)
    if hi > 0 and (hi - lo) / hi < 0.10:
        return f"Both sides pressed at a similar intensity: PPDA {lo:.1f} against {hi:.1f}"
    harder = hname if hp <= ap else aname
    return f"{harder} pressed harder: PPDA {lo:.1f} against {hi:.1f}"


def _takeaway_lines(story: Story, extras: dict, table: pd.DataFrame) -> list[str]:
    xp = extras.get("expected_points", {})
    lines = []
    hg, ag = (int(v) for v in str(story.score).replace("—", "-").replace("–", "-").split("-")[:2])
    xg = _team_xg(story)
    if story.hname in xg and story.aname in xg:
        # The article uses team xG for "who had the better chances"; use the same measure.
        hm, am, unit = xg[story.hname], xg[story.aname], "xG"
    else:
        hm, am, unit = xp.get("home_xpts", 0.0), xp.get("away_xpts", 0.0), "expected points"
    level = abs(hm - am) < 0.15
    favoured = story.hname if hm >= am else story.aname
    hi, lo = max(hm, am), min(hm, am)
    winner = story.hname if hg > ag else story.aname if ag > hg else None
    if level and winner:
        lines.append(f"{winner} won it from level chances: {hi:.2f} {unit} to {lo:.2f}.")
    elif level:
        lines.append(f"A draw, and the chances were level: {hi:.2f} {unit} to {lo:.2f}.")
    elif winner and winner == favoured:
        lines.append(f"{winner} deserved it: the chances were worth {hi:.2f} {unit} to {lo:.2f}.")
    elif winner:
        lines.append(
            f"{winner} won it against the run of the chances: {favoured} had the better of them, "
            f"{hi:.2f} {unit} to {lo:.2f}."
        )
    else:
        lines.append(
            f"A draw, with {favoured} creating the better chances ({hi:.2f} {unit} to {lo:.2f})."
        )
    for key, name in (("home", story.hname), ("away", story.aname)):
        sp = _set_pieces(story, extras, key)
        if sp["set_piece_goals"]:
            lines.append(
                f"{name} scored {sp['set_piece_goals']} from dead balls; set pieces were worth "
                f"{sp['set_piece_xg']:.2f} xG to them."
            )
            break
    if len(table):
        r = table.iloc[0]
        lines.append(
            f"{surname(str(r['player']))} was the most valuable player on the pitch "
            f"({r['vaep']:+.2f} goals added on VAEP)."
        )
    ctl = extras.get("game_control", {})
    if len(lines) < 3 and ctl:
        side = story.hname if ctl.get("home", 0) >= ctl.get("away", 0) else story.aname
        lines.append(
            f"{side} were the likelier winner for {max(ctl['home'], ctl['away']):.0f}% of the match."
        )
    return [_wrap(t, 58) for t in lines]


def build_story_posters(
    events,
    xg,
    players,
    info,
    out_dir,
    *,
    home_color,
    away_color,
    score,
    competition,
    date,
    headline,
) -> list[Path]:
    from football_analysis.metrics.facts import load_facts
    from football_analysis.metrics.match_extras import match_extras

    printed.discard_pending()
    extras = match_extras(events, info)
    # generate_match_package writes facts.json before the posters are built; an
    # older package has none and the slides compute their numbers as before.
    story = Story(
        events,
        xg,
        info,
        out_dir,
        home_color,
        away_color,
        score,
        competition,
        date,
        facts=load_facts(out_dir),
    )
    table = story.vaep_table(players)
    paths = [
        story.cover(_wrap(headline, 34), extras),
        story.attack(extras),
        story.press(extras),
        story.players(players, table),
        story.takeaways(_takeaway_lines(story, extras, table), extras, table),
    ]
    printed.flush(out_dir)
    return paths
