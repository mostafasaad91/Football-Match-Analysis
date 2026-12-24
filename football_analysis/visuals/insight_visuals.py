"""Editorial charts with explicit observations, denominators and small-sample rules."""

from pathlib import Path
import json
import re
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from football_analysis.metrics.match_insights import build_insights, stage_counts, flags, numeric
from football_analysis.metrics.frame_values import short_name as _short_name
from football_analysis.visuals.visualization_components import (
    C_HOME,
    C_AWAY,
    IS_LIGHT_THEME,
    BG_DARK,
    TEXT_MAIN,
    TEXT_DIM,
)
from football_analysis.visuals.modern_chart_components import stage_flow

BRAND = "#137F82" if IS_LIGHT_THEME else "#61D7CC"
BG = BG_DARK
FG = TEXT_MAIN
MUTED = TEXT_DIM


def regain_count_text(n):
    """ "78 possessions won back": the statistics page's "Possession regains" count."""
    from football_analysis.metrics.match_metrics import LABEL_POSSESSIONS_WON_BACK

    return f"{int(n)} {LABEL_POSSESSIONS_WON_BACK}"


def counted(n, singular, plural=None):
    """ "1 entry", "2 entries": the noun agrees with the number printed beside it."""
    n = int(n)
    return f"{n} {singular if n == 1 else plural or singular + 's'}"


def share_limits(axes, axis="x"):
    """Give every panel of a two-team chart the same limits on one axis.

    Each panel used to size its own axis to its own team, so a side with a
    third of the values drew bars as long as the other's: the eye compared
    lengths and read the wrong answer. Only the value axis is shared; a
    category axis keeps its own order.
    """
    axes = list(axes)
    read = (lambda a: a.get_xlim()) if axis == "x" else (lambda a: a.get_ylim())
    lows, highs = zip(*(sorted(read(a)) for a in axes))
    low, high = min(lows), max(highs)
    for a in axes:
        (a.set_xlim if axis == "x" else a.set_ylim)(low, high)


def bench_contributions(a, names):
    """One row per substitute: when he came on, for whom, and what he produced.

    Juventus beat Napoli with a goal and two assists from players who started
    on the bench, and the substitution board showed one window at 82' with a
    negative xG axis -- half-time changes have no "before" inside the period,
    so every one of them was skipped.
    """
    cols = [
        "team_id",
        "player",
        "replaced",
        "minute",
        "minutes",
        "shots",
        "xG",
        "goals",
        "assists",
        "xA",
        "key_passes",
    ]
    if a is None or a.empty or "type" not in a:
        return pd.DataFrame(columns=cols)
    on = a[a.type.eq("SubstitutionOn")].sort_values("_clock_seconds")
    off = a[a.type.eq("SubstitutionOff")].sort_values("_clock_seconds")
    end = max(90.0, float(numeric(a, "minute").max() or 90))
    shots = a[flags(a, "is_shot") & ~flags(a, "is_own_goal")]
    goals = shots[flags(shots, "is_goal")]
    assist = shots.get("assist_player", pd.Series("", index=shots.index)).astype(str)
    rows = []
    used_off = set()
    for idx, sub in on.iterrows():
        tid, name = sub.team_id, str(sub.player)
        same = off[off.team_id.eq(tid) & (off._clock_seconds - sub._clock_seconds).abs().le(5)]
        same = same[~same.index.isin(used_off)]
        replaced = ""
        if len(same):
            used_off.add(same.index[0])
            replaced = str(same.iloc[0].player)
        later_off = off[
            off.team_id.eq(tid)
            & off.player.astype(str).eq(name)
            & off._clock_seconds.gt(sub._clock_seconds)
        ]
        left = float(later_off.minute.iloc[0]) if len(later_off) else end
        mine = shots[shots.team_id.eq(tid) & shots.player.astype(str).eq(name)]
        fed = shots[shots.team_id.eq(tid) & assist.eq(name)]
        rows.append(
            dict(
                team_id=tid,
                player=name,
                replaced=replaced,
                minute=float(sub.minute),
                minutes=max(left - float(sub.minute), 0.0),
                shots=len(mine),
                xG=float(numeric(mine, "xG").sum()),
                goals=int(flags(mine, "is_goal").sum()),
                assists=int(goals.team_id.eq(tid).mul(assist.reindex(goals.index).eq(name)).sum()),
                xA=float(numeric(fed, "xG").sum()),
                key_passes=int(
                    flags(a[a.team_id.eq(tid) & a.player.astype(str).eq(name)], "is_key_pass").sum()
                ),
                surname=_short_name(name),
                out_surname=_short_name(replaced),
            )
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def _funnel_board(charts, p):
    """Possession to shot on target, with the rate at each step."""
    from football_analysis.visuals.visual_redesign_full import possession_funnel

    counts = {tid: stage_counts(p, tid) for tid in charts.names}
    readings = [
        f"{name}: possessions at successive stages: " + ", ".join(map(str, counts[tid])) + "."
        for tid, name in charts.names.items()
    ]
    charts.keep(
        possession_funnel(counts),
        "Which possessions reached the box and a shot",
        "This identifies where attacks stop: the largest drop between two stages is the access "
        "problem to review, rather than possession volume alone. " + " ".join(readings),
        "Same possession at every stage; the percentages give the share that survived each step.",
        len(p),
    )


_SMALL_WORDS = {"a", "an", "and", "the", "to", "of", "in", "on", "by", "per", "v", "vs", "at"}


def _headline(title):
    """Title case, as on every other page of the package.

    These titles were sentence case ("Shot volume and average quality") under
    the same strip that sets every other page in title case, which was half of
    what made the last eleven pages look like a different publication.
    """
    words = title.split(" ")
    out = []
    for i, word in enumerate(words):
        if i and word.lower() in _SMALL_WORDS:
            out.append(word.lower())
        else:
            out.append(
                "-".join(
                    part[:1].upper() + part[1:] if part[:1].islower() else part
                    for part in word.split("-")
                )
            )
    return " ".join(out)


class Charts:
    def __init__(self, out, info):
        self.out = Path(out)
        self.info = info
        self.paths = []
        self.contracts = {}
        self.skipped = []
        self.names = {info["home_id"]: info["home_name"], info["away_id"]: info["away_name"]}
        from football_analysis.visuals.visual_redesign_full import (
            _resolve_fixture_colors,
            lift_to_floor,
        )

        home, away = _resolve_fixture_colors(info)
        self.colors = {info["home_id"]: lift_to_floor(home), info["away_id"]: lift_to_floor(away)}

    def figure(self, title, subtitle, columns=1, height=7):
        """One figure, wearing the same head as every other page in the package.

        These charts carried their own header — a teal "MOSTAFA SAAD / MATCH
        STUDY" line, no crests, no scoreline, its own type scale — so a reader
        turning from page 41 to page 42 of one PDF crossed into what looked
        like a different publication. The pages either side of that boundary
        describe the same match.

        The shared strip is the one already on the other forty: badge, section
        label, title, subtitle, both crests and the score. It occupies the top
        of the figure, so the axes start lower than they used to.
        """
        fig, axes = plt.subplots(1, columns, figsize=(14, height), squeeze=False)
        fig.patch.set_facecolor(BG)
        # The shared strip ends at 0.865, so anything below 0.79 leaves a
        # visible band of empty page between the head and the first axis.
        fig.subplots_adjust(left=0.09, right=0.955, bottom=0.17, top=0.79, wspace=0.30)
        from football_analysis.visuals.visual_redesign_preview import amoled_header

        amoled_header(fig, _headline(title), subtitle)
        for ax in axes.flat:
            ax.set_facecolor(BG)
            ax.tick_params(colors=MUTED, labelsize=10)
            ax.xaxis.label.set_color(FG)
            ax.yaxis.label.set_color(FG)
            for spine in ax.spines.values():
                spine.set_color(MUTED)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.12, color=MUTED)
            ax.set_axisbelow(True)
        return fig, axes[0]

    def save(self, fig, filename, title, reading, method, n):
        # The method note alone, and the package's own signature beside it: the
        # "PSG v Barcelona |" prefix repeated the header's scoreline and these
        # were the only pages without the signature every other page carries.
        fig.text(0.055, 0.055, textwrap.fill(method, 125), color=MUTED, size=9, va="bottom")
        fig.text(
            0.945,
            0.055,
            "FULL VISUAL REDESIGN · REAL MATCH DATA",
            color=MUTED,
            size=8,
            ha="right",
            va="bottom",
        )
        path = self.out / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor=BG)
        plt.close(fig)
        return self.keep(path, title, reading, method, n)

    def keep(self, path, title, reading, method, n):
        """Enter a drawn page in the package's record of its charts."""
        self.paths.append(path)
        self.contracts[path.name] = {
            "title": title,
            "reading": reading,
            "method": method,
            "n": int(n),
        }
        return path

    def scatter(self, frame, x, y, filename, title, xlabel, ylabel, *, player=False, size=None):
        required = [x, y, "team_id"]
        data = (
            frame.dropna(subset=required).copy()
            if all(k in frame for k in required)
            else pd.DataFrame()
        )
        if player and not data.empty:
            data = data[
                (data.minutes >= 30) & ~data.role.astype(str).str.upper().isin(["GK", "GOALKEEPER"])
            ]
        if len(data) < (8 if player else 5):
            if player and len(data):
                fig, axes = self.figure(
                    title,
                    f"Small sample: {len(data)} eligible players; raw observations replace scatter quadrants",
                )
                ax = axes[0]
                ax.axis("off")
                ordered = data.sort_values(y, ascending=False)
                for i, row in enumerate(ordered.itertuples()):
                    ax.text(
                        0,
                        1 - i / max(len(data), 8),
                        f"{row.player}  |  {getattr(row, x):.2f} {xlabel}  |  {getattr(row, y):.2f} {ylabel}",
                        transform=ax.transAxes,
                        color=self.colors[row.team_id],
                        size=11,
                    )
                return self.save(
                    fig,
                    filename,
                    title,
                    f"Only {len(data)} players meet the minimum minutes and metric availability. Read individual values; no quadrant ranking is drawn.",
                    "Minimum 30 minutes; undefined ratios omitted",
                    len(data),
                )
            self.skipped.append(
                {
                    "chart": filename,
                    "reason": f"Only {len(data)} valid observation{'' if len(data) == 1 else 's'}",
                }
            )
            return
        # Counts make exact ties common -- one shot at 0.05 xG, two progressions
        # and no xA -- and a tied marker sat whole under the other: Rodri under
        # Marquinhos, Bernal under Pacho, Yamal under Doué. Tied points are
        # spread sideways by a sliver of the axis so every player shows.
        if len(data) > 1:
            key = data[x].round(6).astype(str) + "|" + data[y].round(6).astype(str)
            rank = data.groupby(key).cumcount()
            size_of = data.groupby(key)[x].transform("size")
            span = float(data[x].max() - data[x].min()) or 1.0
            data[x] = data[x] + (rank - (size_of - 1) / 2) * span * 0.018
        # "1 observations" reached a shipped article; a single eligible point
        # is rare but legal, so the noun agrees with the count.
        observed = len(data)
        fig, axes = self.figure(
            title,
            f"{observed} observation{'' if observed == 1 else 's'}  |  "
            + (
                "Players with at least 30 minutes; match totals"
                if player
                else "One point per possession; both teams share the same axes"
            ),
            height=8,
        )
        fig.subplots_adjust(bottom=0.23)
        ax = axes[0]
        for marker, (tid, group) in zip(["o", "s"], data.groupby("team_id")):
            sizes = 35 + 90 * group[size] / max(data[size].max(), 1) if size else 52
            ax.scatter(
                group[x],
                group[y],
                s=sizes,
                c=self.colors[tid],
                label=self.names[tid],
                marker=marker,
                alpha=0.80,
                edgecolors=FG,
                linewidths=0.5,
            )
        ax.set_xlabel(xlabel, labelpad=8)
        ax.set_ylabel(ylabel, labelpad=8)
        ax.set_xlim(left=min(0, data[x].min() * 0.95))
        ax.set_ylim(bottom=min(0, data[y].min() * 0.95))
        if player:
            ax.margins(x=0.15, y=0.25)
            ax.set_xlim(left=-max(data[x].max(), 1) * 0.04)
            ax.set_ylim(bottom=-max(data[y].max(), 0.01) * 0.08)
            ax.axvline(data[x].median(), color=MUTED, ls=":", lw=1)
            ax.axhline(data[y].median(), color=MUTED, ls=":", lw=1)
            from football_analysis.visuals.scatter_labels import label_players

            # label_players is a measured solver (avoids points and leader
            # crossings); a vertical-only nudger after it moved its labels into
            # new overlaps and off the axes, so its placement is final.
            label_players(ax, data, x, y, color=FG, background=BG, fontsize=9.5, short=True)
        ax.legend(
            facecolor=BG,
            labelcolor=FG,
            edgecolor="none",
            fontsize=9,
            # Just above the plot, under the header strip rather than inside it.
            loc="lower right",
            bbox_to_anchor=(1, 1.01),
            ncol=2,
        )
        method = (
            (
                "Dotted lines: eligible-player medians. Bubble area: " + size
                if size
                else "Dotted lines: eligible-player medians."
            )
            if player
            else "No fitted trend or causal interpretation."
        )
        if y == "xA":
            method += " xA = xG of the shots the player set up."
        if y == "positive_xT":
            method += " Positive xT = added local zone threat from successful passes/carries; not goals or net value."
        if y == "xG_per_shot":
            method += " xG per shot = total shot xG / attempts; higher means better average pre-shot chance quality."
        if y == "seconds_to_third":
            method += " Time runs from regain to first final-third presence; regains without arrival remain in the source table."
        med = data.groupby("team_id")[[x, y]].median()
        # This paragraph is what the article and the PDF print under the figure.
        # It was written in Arabic inside an otherwise English document, and
        # what it said was two medians: "Tottenham يميل إلى progressive passes
        # 1.00 وinferred xa 0.00". A scatter's argument is which quadrant the
        # points fall in and whether the two axes agree, so that is what it
        # argues now.
        parts = []
        if len(med) >= 2:
            lead_x = self.names[med[x].idxmax()]
            lead_y = self.names[med[y].idxmax()]
            if lead_x == lead_y:
                parts.append(
                    f"{lead_x} led on both axes: its typical player did more of the "
                    f"{xlabel.lower()} and got more out of it. Volume and value agreeing "
                    f"is the simple case, and it puts the difference between the sides in "
                    f"the players rather than in the route they were given."
                )
            else:
                parts.append(
                    f"{lead_x} led {xlabel.lower()} and {lead_y} led {ylabel.lower()}, so the "
                    f"side doing more of it was not the side getting more from it. Doing a "
                    f"thing often and doing it profitably are separate claims, and only the "
                    f"second one is on the vertical axis."
                )
        if player and len(data):
            both = data[(data[x] > data[x].median()) & (data[y] > data[y].median())]
            if len(both):
                picked = both.sort_values([y, x], ascending=False).head(3)
                names = ", ".join(str(row.player) for row in picked.itertuples())
                parts.append(
                    f"Above both medians: {names}. Those are the players the two measures "
                    f"agree on. Anyone high on one axis alone was doing half of what the "
                    f"chart asks about, which is the half worth checking on video."
                )
            else:
                parts.append(
                    "Nobody cleared both medians, so no player on either side combined the "
                    "volume with the value. The chart is describing a match in which the "
                    "work and the return sat with different people."
                )
        parts.append(
            "Minutes and role move a player across this chart on their own, so read a "
            "position through both."
            if player
            else "Follow the sequence behind a point before reading a tactical cause into it."
        )
        reading = " ".join(parts)
        return self.save(fig, filename, title, reading, method, len(data))


def role_group(role):
    role = str(role).upper()
    if role in ["SUB", "SUBSTITUTE", "UNKNOWN", "NAN", "NONE"]:
        return "Unknown"
    if role in ["GK", "GOALKEEPER"]:
        return "Goalkeeper"
    if role.startswith("D") and not role.startswith("DM"):
        return "Defender"
    # AML / AMR are the wide forwards of a 4-3-3 written in a 4-2-3-1 grid:
    # Yamal and Gordon at Paris were filed as midfielders and ranked against
    # Pedri and Bernal, while Doué on the same wing as FWR was a forward.
    if role.startswith("F") or role in ["ST", "SS", "STRIKER", "AML", "AMR"]:
        return "Forward"
    if role.startswith(("M", "AM", "DM")):
        return "Midfielder"
    return "Unknown"


def _history_rows(directory, match, events=None):
    """One row per side of a stored fixture for the history boards."""
    from football_analysis.reports.match_report import compute_ppda_both

    directory = Path(directory)
    tm = pd.read_csv(directory / "team_advanced_metrics.csv")
    xg = pd.read_csv(directory / "xg.csv")
    if events is None:
        events = pd.read_csv(directory / "events.csv")
    ppda = compute_ppda_both(match, events)
    rows = []
    for side in ["home", "away"]:
        name = match[side + "_name"]
        t = tm[tm.side.eq(side)]
        shot = xg[xg.team.eq(name)]
        if t.empty or shot.empty:
            continue
        rows.append(
            dict(
                team_id=match[side + "_id"],
                team=name,
                date=match.get("date", ""),
                field_tilt=float(t.iloc[0].field_tilt),
                xG=float(shot.iloc[0].xG),
                ppda=ppda[side].get("ppda"),
                risk=float(t.iloc[0].rest_defence_vulnerability),
            )
        )
    return rows


SEASON_TERRITORY = dict(
    kind="This match in the season",
    title="Territory and chances this season",
    told="xG",
    above="made better chances",
    below="made poorer chances",
    note="Every side in the saved matches of this competition. Further right = more of the play near the other goal. Higher = better chances.",
    foot="Share of the play (field tilt): a side's part of all the passes both completed that ended in the final third. Chances: "
    "the xG of a side's shots added up.",
    x_name="Share of the play near the other goal",
    y_name="Chances (xG)",
    x_fmt="{:.0f}%",
    y_fmt="{:.1f}",
    turn_x=False,
    turn_y=False,
)
SEASON_PRESSING = dict(
    kind="This match in the season",
    title="Pressing and losing the ball this season",
    told="ppda",
    above="pressed less",
    below="pressed harder",
    note="Every side in the saved matches of this competition. Further right = a harder press. Higher = fewer of the attacks lost after reaching the final third came back as danger.",
    foot="Press (PPDA): opponent passes for each tackle, interception, challenge, recovery or foul up the "
    "pitch; fewer is a harder press, so the scale runs backwards.",
    x_name="Opponent passes for each defensive action",
    y_name="Lost attacks that came back as danger",
    x_fmt="{:.0f}",
    y_fmt="{:.0f}%",
    turn_x=True,
    turn_y=True,
)


from football_analysis.visuals.advanced_profiles import compact_profiles


def build_insight_visuals(events, players, info, out):
    # Remove the old post-49 names from copied staging packages. Otherwise a
    # rebuild would contain both the contiguous series and stale 54–65 files.
    for old_number in range(54, 66):
        for legacy in Path(out).glob(f"{old_number}_*.png"):
            legacy.unlink(missing_ok=True)
    from football_analysis.visuals import visual_redesign_full as full

    data = build_insights(events, players, info)
    charts = Charts(out, info)
    p = data["possessions"]
    people = data["players"]
    page = full.progression_and_creation(people)
    if page is None:
        charts.skipped.append(
            {"chart": "50_player_progression_creation.png", "reason": "No eligible player"}
        )
    else:
        charts.keep(
            page,
            "Progression and chance creation",
            "Players with at least 30 minutes, goalkeepers left out; match totals.",
            "Progressive passes plus explicit carries against xA.",
            (
                people.minutes.ge(30)
                & ~people.role.astype(str).str.upper().isin(["GK", "GOALKEEPER"])
            ).sum(),
        )
    _funnel_board(charts, p)
    routes = data["routes"]
    readings = []
    for tid, name in charts.names.items():
        g = routes[routes.team_id.eq(tid)]
        readings.append(
            f"{name}: {counted(len(g), 'entry', 'entries')}, {int(g.shot_followed.sum())} followed by a shot in that possession."
        )
    charts.keep(
        full.entry_routes_board(routes),
        "Entry route and subsequent shot",
        "This compares the quality of access, not only the number of entries. More entries without more following shots means access did not become sustained threat. "
        + " ".join(readings),
        "The lane identifies entry origin; a following shot is descriptive, not proof of cause.",
        len(routes),
    )
    # 57_game_state_rates was folded into the Game-State Output card, which
    # already listed the totals for the same three states. Two pages showing
    # the same split with different denominators made a reader hold both open
    # to answer one question; the rate now sits under the totals it qualifies.
    # Two charts were cut here rather than redrawn.
    #
    # 58_reception_map gave each side a scatter of every attacking-half
    # reception over a second panel of twelve arrows. Two hundred undifferentiated
    # dots on a blank rectangle is a texture, not a finding: nothing in it
    # separated a reception that mattered from one that did not, and the arrows
    # underneath repeated what the progression pages already show.
    #
    # 59_sequence_story drew the three largest chances as three pitches stacked
    # at a fifth of the page each, with the action list set beside them at 9pt.
    # At the size the layout allowed, neither the numbered dots nor the chain
    # text could be read, and the same three possessions are described in prose
    # in the article.
    # Equal, within-period windows, ending before another substitution cluster.
    a = data["actions"]
    subs = a[a.type.isin(["SubstitutionOn", "SubstitutionOff"])]
    windows = []
    for (period, clock), cluster in subs.groupby(["_period_order", "_clock_seconds"]):
        period_actions = a[a._period_order.eq(period)]
        clocks = sorted(subs[subs._period_order.eq(period)]._clock_seconds.unique())
        prev = max([t for t in clocks if t < clock] + [float(period_actions._clock_seconds.min())])
        nxt = min([t for t in clocks if t > clock] + [float(period_actions._clock_seconds.max())])
        duration = min(600, clock - prev, nxt - clock)
        if duration < 180:
            continue
        before = period_actions[
            period_actions._clock_seconds.between(clock - duration, clock, inclusive="left")
        ]
        after = period_actions[
            period_actions._clock_seconds.between(clock, clock + duration, inclusive="left")
        ]
        confounds = period_actions[
            period_actions._clock_seconds.between(clock - duration, clock + duration)
            & (flags(period_actions, "is_goal") | period_actions.type.eq("Card"))
        ]
        for tid in charts.names:
            for label, frame in [("Before", before), ("After", after)]:
                own = frame[frame.team_id.eq(tid)]
                windows.append(
                    dict(
                        team_id=tid,
                        minute=clock / 60,
                        window_minutes=duration / 60,
                        phase=label,
                        xG=numeric(own[flags(own, "is_shot")], "xG").sum(),
                        goals_or_cards=len(confounds),
                    )
                )
    window_frame = pd.DataFrame(windows)
    data["substitution_windows"] = window_frame
    bench = bench_contributions(a, charts.names)
    data["bench_contributions"] = bench
    # Historical comparisons require comparable, versioned snapshots; old files
    # with unknown models must not silently form a benchmark.
    from football_analysis.metrics.metric_registry import METRIC_VERSION

    history = []
    history_root = Path(out).resolve()
    root = next((p for p in history_root.parents if p.name == "output"), None)
    if root and info.get("competition") and info.get("xg_model_version"):
        for manifest_path in root.rglob("package_manifest.json"):
            if any(part.startswith(".") for part in manifest_path.relative_to(root).parts):
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    manifest.get("metric_version") != METRIC_VERSION
                    or manifest.get("fixture", {}).get("competition") != info["competition"]
                    or manifest.get("fixture", {}).get("xg_model_version")
                    != info["xg_model_version"]
                ):
                    continue
                history.extend(_history_rows(manifest_path.parent, manifest["fixture"]))
            except (ValueError, KeyError, OSError):
                continue
    hist = pd.DataFrame(history)
    if len(hist):
        hist = hist.drop_duplicates(["team", "date"])
    # This fixture, from the frames this render has just written. The history
    # walk can only find packages already published, and this one is either
    # absent or a version behind, so the coloured dots were the two sides'
    # other matches: PSG 4-2 Barcelona sat at no point on its own board.
    today = pd.DataFrame()
    try:
        today = pd.DataFrame(_history_rows(Path(out), info, events))
    except (ValueError, KeyError, OSError):
        pass
    if len(hist) and len(today):
        hist = hist[~(hist.date.eq(info.get("date", "")) & hist.team.isin(today.team))]
    data["history_comparisons"] = hist
    # Ten matches means at least twenty team observations, not ten points.
    if len(hist) >= 20:
        charts.keep(
            full.season_board(
                hist,
                today,
                "field_tilt",
                "xG",
                SEASON_TERRITORY,
                "66_history_territory_chances.png",
            ),
            "Territory and chance output across saved matches",
            f"{len(hist)} unique team-date observations use the same competition and metric version. Differences in opponents, score states and xG source still require checking before causal or forecasting conclusions.",
            "History is descriptive; input-model provenance is listed in each manifest.",
            len(hist),
        )
        valid = hist.dropna(subset=["ppda", "risk"])
        if len(valid) >= 20:
            charts.keep(
                full.season_board(
                    valid,
                    today.dropna(subset=["ppda", "risk"]) if len(today) else today,
                    "ppda",
                    "risk",
                    SEASON_PRESSING,
                    "67_history_pressing_risk.png",
                ),
                "Pressing frequency and turnover risk",
                f"{len(valid)} comparable team-match observations. A relationship here cannot isolate the effect of pressing height or off-ball cover.",
                "Each axis keeps its own denominator; not a causal model.",
                len(valid),
            )
        else:
            charts.skipped.append(
                {
                    "chart": "67_history_pressing_risk.png",
                    "reason": "Fewer than 20 valid PPDA/risk observations.",
                }
            )
    else:
        for name in ["66_history_territory_chances.png", "67_history_pressing_risk.png"]:
            charts.skipped.append(
                {
                    "chart": name,
                    "reason": f"Need 20 comparable team-match observations, named competition and matching explicit xg_model_version; found {len(hist)}.",
                }
            )
    compact_profiles(charts, people, events)
    target = Path(out) / "analysis_tables"
    target.mkdir(exist_ok=True)
    for key, frame in data.items():
        if key != "actions":
            frame.to_csv(target / (key + ".csv"), index=False, encoding="utf-8-sig")
    (target / "chart_contracts.json").write_text(
        json.dumps(charts.contracts, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (target / "skipped_charts.json").write_text(
        json.dumps(charts.skipped, indent=2), encoding="utf-8"
    )
    events.attrs["chart_contracts"] = charts.contracts
    # Include every meaningful appearance in the publication. Brief cameos
    # still get a standalone file, while the main PDF/catalog keeps players
    # with at least 30 minutes so every full-match player is represented.
    eligible = set(
        re.sub(r"[^\w.-]+", "_", name) + ".png"
        for name in people.loc[people.minutes >= 30, "player"]
    )
    return [p for p in charts.paths if "player_profiles" not in p.parts or p.name in eligible], data
