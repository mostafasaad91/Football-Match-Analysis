"""The match article: one publishable read, built from the fixture's own numbers.

The report is a reference — every visual, every metric, a paragraph under each.
An article is not that. It has to pick an argument, order the evidence behind
it, and stop. So this does not walk the visuals and describe them; it derives a
small set of *findings* from the frames, ranks them by how far apart the two
sides actually were, and gives the strongest five or six a section each with
the visuals that evidence them.

Two rules hold everywhere in here, and both come from defects the report
shipped:

- a sentence names whichever side the numbers name, never a fixed one. Four
  readings in the PDF said "the away side" and meant "the leader", so they
  contradicted the figures printed beside them whenever the home team led.
- a number is followed by what it cost or bought, not by a restatement. "70.8%
  field tilt" is a measurement; "seventy per cent of the match in the other
  half, for 1.08 xG" is a finding.

``build_article`` returns structured data. ``render_docx`` writes it. Keeping
those apart is what lets the same argument reach a Word file for publishing and
the report's own pages without the two drifting.
"""

from __future__ import annotations

import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from football_analysis.prose.prose_hygiene import clean as _clean

import pandas as pd

from football_analysis.metrics.frame_values import (
    number as _number,
    ratio as _ratio,
    text as _text,
    whole as _whole,
)

# The argued sections have no ceiling: every finding the match supports is
# worth printing, and the appendix behind them carries a reading under every
# remaining board. The floor stays, because a piece shorter than this is a
# summary rather than a read.
#
# It was 1200, and it was calibrated when every section carried a standing
# instruction -- "Trace the strongest chances back to the entry route and the
# final pass" -- written once per section and identical in every match. Six
# sections of that is about sixty words of the old margin, and removing them
# put eight of thirty fixtures between 1161 and 1192: the whole shortfall is
# the boilerplate, not the argument. Measuring the old floor against unpadded
# prose is measuring a different thing, so the floor moves by what the padding
# was worth and no further.
#
# 1150 was then set just under the lowest of the thirty fixtures on disk, which
# made it the minimum of a sample rather than a standard. Forty LaLiga matches
# extended the tail to 1083 without changing the middle: LaLiga's median is
# 1206 against the Premier League's 1227. Every article in all seventy-three
# builds the same thirty-four paragraphs, so a short one is not missing a
# finding -- it is the same argument over smaller numbers, with fewer clauses
# needed to qualify them. Padding those paragraphs to reach a number is the
# boilerplate this floor already threw out once.
#
# So the floor is a backstop against a collapse -- a piece that lost sections
# or found nothing to argue -- and it is set with room under the spread the
# corpus actually has. Re-fitting it to the lowest fixture on disk is what put
# it here; do not do that again.
#
# The phase-of-play article (tactical_article) writes a sentence only when the
# match gives it something to say, so a quiet fixture is meant to read short.
# Over this week's 48 matches it ran 876 to about 1200 words, median 986, and
# a lower-league cup tie with thin event data came in at 784. One team section
# is 110-150 words; 600 still catches an article that lost two of them.
TARGET_WORDS = (600, None)

# Player radars carried per side, matching the report's own appendix.
RADARS_PER_TEAM = 5

# A side has to have built a real part of its threat in transition before the
# headline calls the match a transition match. Below this it is one number
# among several, not the thing that separated the two teams.
TRANSITION_SHARE = 0.35

# Percentage points between the two sides' box-entry rates before the headline
# says the last twenty metres separated them. Real gaps on this scale run past
# forty, so the old eight-point bar was met in almost every match.
BOX_SURVIVAL_POINTS = 15.0

# Thresholds for the tactical findings, set from the spread across every
# rendered fixture rather than picked. Each was chosen to fire on roughly the
# top third: a condition met in every match is not a finding, and one met in
# none is a branch nobody reads.
#
#   directness gap   0.4 → 39.5 across nineteen fixtures
#   cross gap          1 → 24
#   rest-defence gap 0.0 → 14.6
#   attacking-touch    0 → 19
DIRECTNESS_POINTS = 22.0
CROSS_VOLUME = 12.0
REST_DEFENCE_POINTS = 9.0
ATTACKING_TOUCH_POINTS = 9.0

# The same readings, as sections rather than as headlines, and the bar is
# lower. A headline has to be the single strongest thing about a match; a
# section only has to be worth three paragraphs, and a piece that says nothing
# about how a side moved the ball because the gap was seventeen points rather
# than twenty-two has left the reader worse informed to protect a title.
#
# Set at roughly the median gap across the rendered fixtures, so each reading
# appears in about half of them. Arsenal 3-0 Coventry — a match with no sharp
# pattern anywhere — took none of the five at the headline thresholds and
# published the same body it always had.
SECTION_DIRECTNESS = 14.0
SECTION_CROSS_VOLUME = 6.0
SECTION_REST_DEFENCE = 4.0
SECTION_ATTACKING_TOUCH = 5.0


# --------------------------------------------------------------------------
# reading the frames
# --------------------------------------------------------------------------


def _num(row, key, default=0.0) -> float:
    try:
        value = float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return float(default) if pd.isna(value) else value


def _side(team_metrics: pd.DataFrame, side: str) -> pd.Series:
    rows = team_metrics[team_metrics["side"].astype(str).eq(side)]
    return rows.iloc[0] if not rows.empty else pd.Series(dtype=float)


def _xg_row(xg: pd.DataFrame, team: str) -> pd.Series:
    rows = xg[xg["team"].astype(str).str.lower().eq(str(team).lower())]
    return rows.iloc[0] if not rows.empty else pd.Series(dtype=float)


def _slug(name: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") or "team"


def _plural(count: float, one: str, many: str | None = None) -> str:
    return one if int(round(count)) == 1 else (many or one + "s")


def _spell(value: float) -> str:
    """Small integers read better as words in running prose."""
    words = {
        0: "no",
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
        6: "six",
        7: "seven",
        8: "eight",
        9: "nine",
        10: "ten",
        11: "eleven",
        12: "twelve",
    }
    number = int(round(value))
    return words.get(number, str(number))


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------


@dataclass
class Section:
    heading: str
    paragraphs: list[str]
    visuals: list[Path] = field(default_factory=list)
    pull_quote: str | None = None
    # True for the sections whose job is to show rather than to argue: the
    # player profiles and the closing gallery. The argument's own sections stay
    # tight, and identifying them by position broke the moment the profiles
    # stopped being last.
    gallery: bool = False
    # Whether each figure carries its board reading under it. The argued
    # sections write about their figures in the paragraphs themselves, so a
    # second reading under each one broke the flow; the gallery keeps them.
    notes: bool = True

    def words(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs)


@dataclass
class Article:
    title: str
    standfirst: str
    strap: str
    sections: list[Section]
    cover: Path | None = None
    home: str = ""
    away: str = ""
    # The report's own context, so each visual in the appendix can carry the
    # analytical note the PDF writes under it rather than a bare caption.
    context: dict | None = None

    def words(self) -> int:
        return sum(section.words() for section in self.sections)

    def narrative_words(self) -> int:
        """The argued part, without the appendix that shows the rest."""
        return sum(s.words() for s in self.sections if not s.gallery)


@dataclass
class Finding:
    """One thing the match did, with the size of it and the evidence for it."""

    key: str
    weight: float  # relative gap, for ranking
    section: Section


# --------------------------------------------------------------------------
# the findings
# --------------------------------------------------------------------------


class _Match:
    """Everything the prose needs, read once from the frames."""

    def __init__(self, events, xg, team_metrics, player_metrics, info, out_dir):
        self.out = Path(out_dir)
        self.home = str(info["home_name"])
        self.away = str(info["away_name"])
        self.home_slug, self.away_slug = _slug(self.home), _slug(self.away)
        self.hm, self.am = _side(team_metrics, "home"), _side(team_metrics, "away")
        self.hx, self.ax = _xg_row(xg, self.home), _xg_row(xg, self.away)
        self.players = player_metrics
        self.competition = _text(info.get("competition"))
        # A headline the editor chose for this fixture, kept in its
        # match_info.json; it outranks the generated one.
        self.headline = _text(info.get("headline"))
        self.standfirst = _text(info.get("standfirst"))

        self.home_goals = int(_num(self.hx, "goals"))
        self.away_goals = int(_num(self.ax, "goals"))
        self.home_xg, self.away_xg = _num(self.hx, "xG"), _num(self.ax, "xG")
        # Goals in the score that nobody finished: they have no xG to stand against.
        self.own_goals = 0
        if events is not None and {"is_goal", "is_own_goal"} <= set(events.columns):
            true = events[["is_goal", "is_own_goal"]].astype(str).apply(lambda c: c.str.lower())
            self.own_goals = int(true.eq("true").all(axis=1).sum())
        self.score = f"{self.home_goals}–{self.away_goals}"
        # "Leeds beat Nottingham Forest 0–1" shipped in four of fifteen
        # standfirsts: the sentence names the winner first and self.score is
        # fixed in home-away order, so an away win printed the winner's total
        # second and read as though they had scored none. Any sentence that
        # names the winner first uses this instead.
        self.winner_score = (
            f"{max(self.home_goals, self.away_goals)}–{min(self.home_goals, self.away_goals)}"
        )

        self._home_id = info.get("home_id", self.hm.get("team_id"))
        self.first_goal = self._first_goal(events)
        self.goal_origins = self._goal_origins(events)

        # Whether each side's xG describes a performance or a deficit. Read
        # once, here, so the headline and the opening finding cannot disagree
        # about the same match.
        try:
            from football_analysis.metrics.match_verdict import read_match

            self.verdict = read_match(team_metrics, xg, info)
        except Exception:
            self.verdict = None

        if self.home_goals > self.away_goals:
            self.winner, self.loser = self.home, self.away
        elif self.away_goals > self.home_goals:
            self.winner, self.loser = self.away, self.home
        else:
            self.winner = self.loser = None

    @staticmethod
    def _first_goal(events):
        """(when, scorer) for the opening goal, or None.

        ``when`` is a phrase rather than a number because "minute 0" is not how
        anyone describes a goal scored inside the first minute — and a goal that
        early is exactly the one worth describing precisely, since it is the
        whole reason the two sides never played a level match.
        """
        from football_analysis.metrics.match_metrics import play_order

        try:
            goals = events[events["is_goal"].astype(str).str.lower().eq("true")]
            goals = play_order(goals)
            if goals.empty:
                return None
            row = goals.iloc[0]
            minute = int(float(row["minute"]))
            try:
                second = int(float(row.get("second")))
            except (TypeError, ValueError):
                second = 0
            if minute == 0:
                when = f"after {second} seconds" if second else "from the kick-off"
            else:
                when = f"in minute {minute + 1}"
            # `nan or ""` returns nan — a float NaN is truthy — so an
            # unattributed goal produced "through nan".
            return when, _text(row.get("player")), minute
        except Exception:
            return None

    def _goal_origins(self, events) -> dict:
        """How many of each side's goals started from a dead ball.

        Hull beat Manchester United with a corner and a free kick — every goal
        in the match came from a restart — and no sentence anywhere in the
        package could say so, because the headline read the expected-goals
        totals and the goals log was never asked. match_report has classified
        goals as Open Play, Set Piece or Penalty all along.
        """
        origins = {self.home: {"set": 0, "total": 0}, self.away: {"set": 0, "total": 0}}
        try:
            from football_analysis.reports.match_report import classify_goal_type

            goals = events[events["is_goal"] == True]  # noqa: E712
            for _, row in goals.iterrows():
                if str(row.get("is_own_goal", "")).lower() == "true":
                    continue
                scorer_side = row.get("scoring_team", row.get("team_id"))
                team = self.home if scorer_side == self._home_id else self.away
                origins[team]["total"] += 1
                if classify_goal_type(row, events)[0] in ("Set Piece", "Penalty"):
                    origins[team]["set"] += 1
        except Exception:
            pass
        return origins

    # -- helpers ---------------------------------------------------------
    def lead(self, home_value, away_value, tolerance: float = 0.0):
        """(leader, trailer, level) for a pair, named by the numbers."""
        if abs(home_value - away_value) <= tolerance:
            return self.home, self.away, True
        if home_value >= away_value:
            return self.home, self.away, False
        return self.away, self.home, False

    def gap(self, home_value, away_value) -> float:
        peak = max(abs(home_value), abs(away_value))
        return abs(home_value - away_value) / peak if peak else 0.0

    def of(self, team: str, home_value, away_value):
        return home_value if team == self.home else away_value

    def visual(self, *names: str) -> list[Path]:
        found = []
        for name in names:
            path = self.out / name
            if path.exists():
                found.append(path)
        return found

    def team_visual(self, pattern: str, team: str) -> list[Path]:
        slug = self.home_slug if team == self.home else self.away_slug
        return self.visual(pattern.format(slug=slug))

    def radar(self, team: str, player: str) -> Path | None:
        """The exported radar for one player, if it was written."""
        folder = self.out / "player_radars" / str(team).replace(" ", "_")
        candidate = folder / (str(player).replace(" ", "_") + ".png")
        if candidate.exists():
            return candidate
        # Fall back to a case-insensitive match: the exporter and the ranking
        # agree on the name, but not always on its punctuation.
        if folder.exists():
            wanted = str(player).replace(" ", "_").lower()
            for found in folder.glob("*.png"):
                if found.stem.lower() == wanted:
                    return found
        return None

    def top_player(self, team: str | None = None):
        if self.players is None or self.players.empty:
            return None
        frame = self.players.copy()
        frame["sequence_xT"] = pd.to_numeric(frame["sequence_xT"], errors="coerce").fillna(0)
        if team is not None and "team" in frame.columns:
            frame = frame[frame["team"].astype(str).eq(team)]
        if frame.empty:
            return None
        return frame.sort_values("sequence_xT", ascending=False).iloc[0]


def _finding_result(m: _Match) -> Finding | None:
    """The result against the process behind it. Always the opening argument."""
    leader, trailer, level = m.lead(m.home_xg, m.away_xg, tolerance=0.15)
    combined = m.home_xg + m.away_xg
    goals = m.home_goals + m.away_goals

    if (
        m.winner
        and not level
        and leader != m.winner
        and m.verdict is not None
        and m.verdict.loser_was_only_chasing
    ):
        # The xG total says the loser created more. The game-state split says
        # almost all of it arrived after they went behind, against an opponent
        # that had stopped attacking — which is a deficit, not a performance.
        # The article used to print "the match X played better in" and then, two
        # paragraphs later, the number that contradicts it.
        beaten = m.verdict.of(m.loser)
        heading = f"{m.loser}'s numbers are a chase, not a performance"
        first = (
            f"{m.loser} finished on {beaten.xg:.2f} expected goals against "
            f"{m.of(m.winner, m.home_xg, m.away_xg):.2f} and lost, which reads like a "
            f"side hard done by until the clock is put back on it. "
            f"{beaten.chasing_xg:.2f} of that total — "
            f"{100 * beaten.chasing_share:.0f}% — arrived while they were behind. "
            f"Before they fell behind they managed {beaten.not_chasing_xg:.2f}. "
            f"A trailing side plays a different opponent: one that has dropped its "
            f"line, stopped committing bodies and is content to concede the ball in "
            f"front of it. Chances taken from that are not evidence of the better "
            f"performance, they are evidence of the deficit that produced them."
        )
        weight = m.gap(m.home_xg, m.away_xg) + 0.6
    elif m.winner and not level and leader != m.winner:
        heading = f"{m.winner} won the match {m.loser} played better in"
        first = (
            f"{m.winner} took the points and {m.loser} took the chances. "
            f"{m.loser} finished on {m.of(m.loser, m.home_xg, m.away_xg):.2f} expected goals "
            f"against {m.of(m.winner, m.home_xg, m.away_xg):.2f}, and lost anyway. That is not a "
            f"complaint about luck; it is the starting point of the analysis, "
            f"because everything either side did before the final touch is "
            f"described by the first number and everything that happened to the "
            f"scoreboard by the second."
        )
        weight = m.gap(m.home_xg, m.away_xg) + 0.5
    elif m.winner:
        heading = f"{m.winner} deserved it, and the margin says how"
        first = (
            f"{m.winner} won on the scoreboard and won the underlying match with it: "
            f"{m.of(m.winner, m.home_xg, m.away_xg):.2f} expected goals against "
            f"{m.of(m.loser, m.home_xg, m.away_xg):.2f}. When the result and the process "
            f"agree, the interesting question moves from whether the scoreline was "
            f"fair to how the advantage was built, and that is what the rest of this "
            f"is about."
        )
        weight = m.gap(m.home_xg, m.away_xg) + 0.4
    else:
        heading = "A draw that was not an even match"
        first = (
            f"The scoreline finished level at {m.score}. The expected goals did not: "
            f"{m.home} {m.home_xg:.2f}, {m.away} {m.away_xg:.2f}. A draw is the least "
            f"informative result football produces, and the only way to read one is to "
            f"go past it."
        )
        weight = m.gap(m.home_xg, m.away_xg) + 0.3

    # Whether the finishing ran anywhere needs the same tolerance the paragraph
    # below already uses. Without one, three goals from 2.96 xG was reported as
    # finishing that "ran ahead of the chances" — and then, four lines later, as
    # conversion that "tracked the chances closely". Both about a gap of 0.04.
    #
    # The caveat is tied to the same threshold. Warning a reader about a small
    # sample when nothing deviated reads as a hedge against the players, and a
    # side that converted exactly what it created has not been flattered by
    # anything.
    overperformance = goals - combined
    FINISHING_TOLERANCE = 0.8

    if overperformance > FINISHING_TOLERANCE:
        ran = (
            "so finishing ran ahead of the chances on the night. Read that as a "
            "warning about the sample, not a verdict on the players: conversion "
            "is the noisiest thing in the match and the least likely part of it "
            "to repeat."
        )
    elif overperformance < -FINISHING_TOLERANCE:
        ran = (
            "so finishing fell short of the chances on the night. Read that as a "
            "warning about the sample, not a verdict on the players: conversion "
            "is the noisiest thing in the match and the least likely part of it "
            "to repeat."
        )
    else:
        ran = (
            "so the scoreline and the chances tell the same story. Nothing here "
            "was taken or spurned against the run of the underlying numbers, "
            "which makes the rest of the match the part worth reading."
        )

    second = (
        f"{_spell(goals).capitalize()} {_plural(goals, 'goal')} came from {combined:.2f} "
        f"combined expected goals, {ran}"
    )
    # Which caveat is worth making depends on how far the finishing ran from the
    # chances, so the paragraph is chosen by that distance rather than fixed.
    if overperformance > FINISHING_TOLERANCE:
        third = (
            f"A gap that size between {goals} scored and {combined:.2f} created is not a "
            f"skill the players demonstrated; it is the shortest sample in football "
            f"behaving like one. Over a season the two numbers converge, which is why "
            f"the chances are the part worth arguing from and the conversion is the part "
            f"worth noting and setting aside."
        )
    elif overperformance < -FINISHING_TOLERANCE:
        # This restated the paragraph above it — same two figures, same "do not
        # over-read it" caveat, one sentence later — and the claim it added was
        # false. "Both sides finished below what the chances were worth" was
        # read off the combined total: Hull scored two from 1.64 and finished
        # comfortably above it, while Man Utd's nought from 1.94 was the whole
        # shortfall. A gap owned by one side is a different match from a gap
        # shared, so the paragraph splits it instead of repeating it.
        home_swing = m.home_goals - m.home_xg
        away_swing = m.away_goals - m.away_xg
        fell_short = [
            (name, swing)
            for name, swing in ((m.home, home_swing), (m.away, away_swing))
            if swing < -0.3
        ]
        if len(fell_short) == 2 and not m.home_goals and not m.away_goals:
            # A goalless draw makes each side's shortfall its whole expected
            # total, so naming the two figures here reprints the pair the
            # paragraph above already gave — "Nottingham Forest 1.10, Tottenham
            # 1.30" and then "Nottingham Forest by 1.10, Tottenham by 1.30",
            # with the second reading as though it were a different quantity.
            # The point survives without them.
            who = (
                "Neither side scored, so each fell short by the whole of what "
                "it built and the gap belongs to both of them"
            )
        elif len(fell_short) == 2:
            who = (
                f"Both sides finished under what they built — {m.home} by "
                f"{abs(home_swing):.2f}, {m.away} by {abs(away_swing):.2f}"
            )
        elif fell_short:
            name, swing = fell_short[0]
            other = m.away if name == m.home else m.home
            other_swing = away_swing if name == m.home else home_swing
            who = (
                f"The shortfall belongs to one side. {name} finished "
                f"{abs(swing):.2f} under what they created; {other} came out "
                + (
                    f"{other_swing:.2f} ahead of theirs"
                    if other_swing >= 0
                    else f"{abs(other_swing):.2f} under theirs"
                )
            )
        else:
            who = (
                "Neither side missed by much on its own; the combined figure "
                "is the sum of two ordinary afternoons rather than one bad one"
            )
        third = (
            f"{who}. That distinction is the one worth carrying: a shortfall "
            f"shared between two teams is the sample behaving like a sample, and "
            f"a shortfall owned by one is a question about that side's finishing "
            f"or about the positions it was shooting from — and the two have "
            f"different answers."
        )
    else:
        third = (
            f"Conversion tracked the chances closely here — {goals} from "
            f"{combined:.2f} — which is the least common thing a match does and the "
            f"most convenient for reading one. When finishing neither flatters nor "
            f"hides a performance, the underlying numbers can be taken more or less at "
            f"face value, and the argument moves straight to how the chances were built."
        )
    return Finding(
        "result",
        weight,
        Section(
            heading,
            [first, second, third],
            m.visual("01_xg_flow.png", "46_goal_origins.png"),
            pull_quote=f"{m.home} {m.home_xg:.2f} xG  ·  {m.away} {m.away_xg:.2f} xG",
        ),
    )


def _finding_territory(m: _Match) -> Finding | None:
    """Who held the ball and the ground, and what it bought."""
    home_tilt, away_tilt = _num(m.hm, "field_tilt"), _num(m.am, "field_tilt")
    if not (home_tilt or away_tilt):
        return None
    tilt_leader, tilt_trailer, level = m.lead(home_tilt, away_tilt, tolerance=3.0)
    if level:
        return None
    tilt_value = m.of(tilt_leader, home_tilt, away_tilt)
    leader_xg = m.of(tilt_leader, m.home_xg, m.away_xg)
    trailer_xg = m.of(tilt_trailer, m.home_xg, m.away_xg)
    thirds = m.of(tilt_leader, _num(m.hm, "final_third_entries"), _num(m.am, "final_third_entries"))
    boxes = m.of(tilt_leader, _num(m.hm, "box_entries"), _num(m.am, "box_entries"))
    other_boxes = m.of(tilt_trailer, _num(m.hm, "box_entries"), _num(m.am, "box_entries"))

    # "The ground was held, and it paid" fired on the raw expected-goals
    # comparison alone, so an article whose opening had just shown that the
    # territory produced nothing until the game was lost went on to say the
    # territory paid. Two sections, two sources, opposite readings.
    chased = m.verdict is not None and m.verdict.loser_was_only_chasing and tilt_leader == m.loser
    if leader_xg < trailer_xg:
        heading = "Territory is not the same thing as threat"
        opening = (
            f"{tilt_leader} spent {tilt_value:.1f}% of the completed passing in the "
            f"final third and got {leader_xg:.2f} expected goals for it. "
            f"{tilt_trailer}, with the smaller share, got {trailer_xg:.2f}."
        )
    elif chased:
        beaten = m.verdict.of(tilt_leader)
        heading = "The ground was held, and the deficit spent it"
        opening = (
            f"{tilt_leader} took {tilt_value:.1f}% of the field tilt and "
            f"{leader_xg:.2f} expected goals against {trailer_xg:.2f}, which looks "
            f"like territory converted until the split is applied: "
            f"only {beaten.not_chasing_xg:.2f} of it was made before they fell "
            f"behind. The ground was held for most of the afternoon and used for "
            f"a fraction of it."
        )
    else:
        heading = "The ground was held, and it paid"
        opening = (
            f"{tilt_leader} took {tilt_value:.1f}% of the field tilt and turned it into "
            f"{leader_xg:.2f} expected goals against {trailer_xg:.2f}."
        )

    # A side with no final-third entries divides by zero here. It cannot happen
    # in a normal match and does happen in a partial parse, and the article
    # should still be written.
    survived = (
        f": {_ratio(100 * boxes, thirds):.0f}% of the entries survived the last twenty metres"
        if thirds
        else ""
    )
    # Espanyol entered Real Madrid's box once, and the sentence read "arrived
    # in the box 1 times". Counts on a single match are small often enough that
    # the plural has to be derived rather than assumed.
    second = (
        f"The entry counts make it concrete. {tilt_leader} reached the final third "
        f"{int(thirds)} {_plural(int(thirds), 'time')} and the penalty area "
        f"{int(boxes)}{survived}. {tilt_trailer} arrived in the box "
        f"{int(other_boxes)} {_plural(int(other_boxes), 'time')}. Reaching the final "
        f"third is a function of having the ball; reaching the box is a function of "
        f"having somewhere to put it."
    )
    deep = m.of(tilt_leader, _num(m.hm, "deep_completions"), _num(m.am, "deep_completions"))
    prog = m.of(tilt_leader, _num(m.hm, "progressive_passes"), _num(m.am, "progressive_passes"))
    if leader_xg < trailer_xg:
        third = (
            f"{tilt_leader} played {int(prog)} progressive passes and completed "
            f"{int(deep)} into the deep attacking zone. The distinction those two "
            f"numbers draw is between moving the ball forward and moving it somewhere. "
            f"Progression that stops at the edge of the area pins an opponent back and "
            f"looks like control, and a settled block is perfectly content to concede "
            f"it — the defence is already where it wants to be. What actually breaks "
            f"one is a reception between the lines with a runner committed beyond the "
            f"last defender, and no amount of circulation in front of the block "
            f"substitutes for it."
        )
    else:
        third = (
            f"{int(prog)} progressive passes and {int(deep)} deep completions is "
            f"territory that arrived somewhere, which is the harder version to defend. "
            f"A side pinned into its own third can live with an opponent that "
            f"circulates in front of it; what it cannot live with is one that keeps "
            f"finding a body past the last line. The difference between the two rarely "
            f"shows in a possession figure and always shows in the box-entry count."
        )
    return Finding(
        "territory",
        m.gap(home_tilt, away_tilt) + 0.15,
        Section(
            heading,
            [opening, second, third],
            m.visual("44_pitch_control.png", "24_dominating_zones.png"),
            pull_quote=f"{tilt_leader}: {int(thirds)} final-third entries → {int(boxes)} box entries",
        ),
    )


def _finding_quality(m: _Match) -> Finding | None:
    """Shot volume against shot quality."""
    home_shots, away_shots = _num(m.hx, "shots"), _num(m.ax, "shots")
    home_per, away_per = _num(m.hx, "xG_per_shot"), _num(m.ax, "xG_per_shot")
    if not (home_shots or away_shots) or not (home_per or away_per):
        return None
    volume_leader, _v_trailer, volume_level = m.lead(home_shots, away_shots, tolerance=2)
    quality_leader, quality_trailer, quality_level = m.lead(home_per, away_per, tolerance=0.01)
    best, worst = (
        m.of(quality_leader, home_per, away_per),
        m.of(quality_trailer, home_per, away_per),
    )
    ratio = best / worst if worst else 0.0

    # A sentence that names a side must print that side's number first. Fixed
    # home-then-away order read as "Man City shot more often, 9 to 12" whenever
    # the away team led the count.
    volume = (
        f"the two sides took {int(home_shots)} and {int(away_shots)} shots"
        if volume_level
        else f"{volume_leader} shot more often, "
        f"{int(m.of(volume_leader, home_shots, away_shots))} to "
        f"{int(m.of(_v_trailer, home_shots, away_shots))}"
    )
    if quality_level:
        opening = (
            f"Neither the volume nor the value of the shooting separated them: "
            f"{volume}, at {best:.3f} and {worst:.3f} expected goals an attempt. Two "
            f"sides arriving at the same quality of chance by different routes is a "
            f"more interesting problem than one out-shooting the other, because it "
            f"means the difference in the match was made somewhere other than here."
        )
    else:
        # "On volume there was little in it" was printed even when one side had
        # out-shot the other by a third, contradicting the clause after the
        # dash. Naming the leader fixed that and introduced two more: "One side
        # shot more — Man Utd shot more often, 21 to 8" says it twice, and "On
        # what those shots were worth there was a great deal" lost the noun the
        # phrase needs once its opposite number was gone.
        lead_in = f"On volume there was little in it — {volume}" if volume_level else volume
        opening = (
            f"{lead_in}. What the attempts were worth is where the two separate: "
            f"{quality_leader} averaged {best:.3f} expected goals a shot, "
            f"{quality_trailer} {worst:.3f}."
            + (
                f" {quality_leader}'s average attempt carried {ratio:.1f} times the "
                f"value of {quality_trailer}'s."
                if ratio >= 1.5
                else ""
            )
        )
    home_ot, away_ot = _num(m.hx, "on_target"), _num(m.ax, "on_target")
    home_xgot, away_xgot = _num(m.hx, "xGoT"), _num(m.ax, "xGoT")
    second = (
        f"Shot count is the easiest attacking number to accumulate and the least "
        f"informative one to own. What survived to the goalkeeper is the better "
        f"question: {int(home_ot)} on target for {m.home} carrying {home_xgot:.2f} "
        f"post-shot xG, {int(away_ot)} for {m.away} carrying {away_xgot:.2f}. "
        f"Everything else was blocked, dragged wide, or taken from a position that "
        f"never justified the attempt."
    )
    # The heading counts the actual shots. Written as a fixed line it would have
    # said "nine good shots beat twelve bad ones" for every fixture.
    leader_shots = int(m.of(quality_leader, home_shots, away_shots))
    trailer_shots = int(m.of(quality_trailer, home_shots, away_shots))
    if quality_level:
        heading = "The shooting was the one thing they shared"
    elif leader_shots < trailer_shots:
        heading = (
            f"{_spell(leader_shots).capitalize()} good shots beat "
            f"{_spell(trailer_shots)} lesser ones"
        )
    else:
        heading = "Volume and quality pulled the same way"
    visuals = (
        m.team_visual("02_shot_map_{slug}.png", m.home)
        + m.team_visual("03_shot_map_{slug}.png", m.away)
        + m.visual("11_goalkeeper_saves.png")
    )
    home_big, away_big = _num(m.hx, "big_chances"), _num(m.ax, "big_chances")
    big_leader = m.of(quality_leader, home_big, away_big)
    big_trailer = m.of(quality_trailer, home_big, away_big)
    if big_leader > big_trailer:
        third = (
            f"Big chances split {int(big_leader)} to {int(big_trailer)} the same way, "
            f"which is the identical finding at a coarser resolution. A shot's value is "
            f"settled before it is struck: by the distance, the angle, the bodies "
            f"between ball and goal, and whether the goalkeeper had time to set. None "
            f"of that is the striker's doing. It is the pass before, and the movement "
            f"before that. A side taking low-value attempts is usually not shooting "
            f"badly — it is arriving badly, and the correction sits upstream of the shot."
        )
    else:
        third = (
            f"Big chances went the other way, {int(big_trailer)} to {int(big_leader)}, "
            f"which complicates the reading rather than settling it. Chance quality "
            f"averaged across every attempt and chance quality at the top end are "
            f"different questions: one side can hold the better mean while the other "
            f"gets the better single opportunities. The first describes how a team "
            f"arrives; the second describes what it did with the two or three moments "
            f"that were always going to decide the match."
        )
    weight = m.gap(home_per, away_per) if not quality_level else 0.12
    return Finding(
        "quality",
        weight,
        Section(
            heading,
            [opening, second, third],
            visuals,
            pull_quote=f"{quality_leader} {best:.3f} xG per shot  ·  {quality_trailer} {worst:.3f}",
        ),
    )


def _finding_game_state(m: _Match) -> Finding | None:
    """What the scoreline did to both sides."""
    states = ("leading", "drawing", "trailing")
    rows = {}
    for label, row in (("home", m.hm), ("away", m.am)):
        rows[label] = {
            s: (
                _num(row, f"game_state_{s}_xG"),
                _num(row, f"game_state_{s}_shots"),
                _num(row, f"game_state_{s}_box_entries"),
            )
            for s in states
        }
    spread = max(abs(rows["home"][s][0] - rows["away"][s][0]) for s in states)
    if spread < 0.4:
        return None

    lines = []
    for team, key in ((m.home, "home"), (m.away, "away")):
        best_state = max(states, key=lambda s: rows[key][s][0])
        xg, shots, boxes = rows[key][best_state]
        if xg <= 0.05:
            continue
        lines.append(
            f"{team} produced {xg:.2f} of their expected goals while {best_state} "
            f"— {int(shots)} {_plural(shots, 'shot')} and {int(boxes)} box "
            f"{_plural(boxes, 'entry', 'entries')}"
        )
    if not lines:
        return None

    opening = (
        "Neither side played the same match for ninety minutes, and the scoreline is "
        "the reason. " + "; ".join(lines) + "."
    )
    second = (
        "This is the single most under-read board in a match report. A side that stops "
        "attacking once ahead and a side that only attacks once behind produce the same "
        "ninety-minute totals as two teams who played each other evenly, and the totals "
        "are what most reports quote. Split by state and the shape of the night appears: "
        "who chose the game, and who was made to play it."
    )
    if m.first_goal:
        when, scorer, _minute = m.first_goal
        moment = (
            f"The first goal arrived {when}"
            + (f", through {scorer}" if scorer else "")
            + ", and from that point the two teams were solving different problems. "
        )
    else:
        moment = "Until the first goal both sides were solving the same problem. "
    early = bool(m.first_goal and m.first_goal[2] <= 25)
    if early:
        third = (
            moment + "An opening goal that early does not decide a match, but it does decide "
            "what the next hour is going to look like. One side could drop its line and "
            "treat possession as time removed from the clock; the other had to push "
            "bodies past the ball and live with the space that leaves. Full-match "
            "averages then describe two different games added together, and any "
            "conclusion drawn from them without splitting by state is describing "
            "something that never happened."
        )
    else:
        third = (
            moment + "Because the score stayed level for so long, most of what both sides did "
            "was done under the same conditions — which makes the period after it "
            "changed the more interesting one to isolate. The totals are less "
            "misleading here than in a match settled early, but they still average "
            "across a break in the middle, and the split is where the reaction to it "
            "shows."
        )
    return Finding(
        "game_state",
        0.35 + spread / 4,
        Section(
            (
                f"The scoreline changed both teams {m.first_goal[0]}"
                if m.first_goal
                else "The scoreline changed both teams"
            ),
            [opening, second, third],
            m.visual("33_game_state_splits.png", "35_match_momentum.png"),
        ),
    )


def _finding_transition(m: _Match) -> Finding | None:
    """The match between the phases."""
    home_t, away_t = _num(m.hm, "transitions"), _num(m.am, "transitions")
    home_txg, away_txg = _num(m.hm, "transition_xG"), _num(m.am, "transition_xG")
    if not (home_t or away_t) or max(home_txg, away_txg) < 0.2:
        return None
    leader, trailer, level = m.lead(home_txg, away_txg, tolerance=0.15)
    leader_xg, trailer_xg = (m.of(leader, home_txg, away_txg), m.of(trailer, home_txg, away_txg))
    leader_count = m.of(leader, home_t, away_t)
    trailer_count = m.of(trailer, home_t, away_t)
    leader_rate = m.of(leader, _num(m.hm, "regain_to_shot_rate"), _num(m.am, "regain_to_shot_rate"))
    trailer_rate = m.of(
        trailer, _num(m.hm, "regain_to_shot_rate"), _num(m.am, "regain_to_shot_rate")
    )

    if level:
        opening = (
            f"Broken play was shared and so was what came of it: {int(leader_count)} "
            f"transitions for {leader} and {int(trailer_count)} for {trailer}, worth "
            f"{leader_xg:.2f} and {trailer_xg:.2f} expected goals. When both sides "
            f"convert the open field at the same rate, the phase stops being the "
            f"explanation for anything and the difference has to be found elsewhere."
        )
    else:
        opening = (
            f"Broken play was close to shared — {int(leader_count)} transitions for "
            f"{leader}, {int(trailer_count)} for {trailer} — and the value taken from it "
            f"was not: {leader_xg:.2f} expected goals against {trailer_xg:.2f}."
        )
    # "The same asymmetry" was asserted whatever the two rates said. Arsenal
    # turned 4.4% of regains into a shot and Man City 4.5%, and the sentence
    # still claimed the transition gap ran through them.
    tail = (
        "The four seconds after winning the ball are when an opponent is at its most "
        "stretched, and a side that spends them securing possession has made a "
        "defensible choice and a costly one."
    )
    if abs(leader_rate - trailer_rate) <= 0.5:
        second = (
            f"It does not run through the regains, though: {leader} turned "
            f"{leader_rate:.1f}% of possession regains into a shot and {trailer} "
            f"{trailer_rate:.1f}%, which is the same rate. The advantage was in what the "
            f"transitions were worth, not in how often either side got a shot away from "
            f"one — so it was built by the positions the ball was won in and the runs "
            f"available from them, not by speed off the turnover."
        )
    elif leader_rate > trailer_rate:
        second = (
            f"The same asymmetry runs through the regains. {leader} turned "
            f"{leader_rate:.1f}% of possession regains into a shot; {trailer} managed "
            f"{trailer_rate:.1f}%. " + tail
        )
    else:
        second = (
            f"The regains cut the other way: {trailer} turned {trailer_rate:.1f}% of "
            f"possession regains into a shot against {leader}'s {leader_rate:.1f}%. "
            f"Getting a shot away more often from broken play while taking less value "
            f"out of it means the attempts themselves were worth less — the phase was "
            f"reached, the position at the end of it was not. " + tail
        )
    leader_vuln = m.of(
        leader, _num(m.hm, "rest_defence_vulnerability"), _num(m.am, "rest_defence_vulnerability")
    )
    trailer_vuln = m.of(
        trailer, _num(m.hm, "rest_defence_vulnerability"), _num(m.am, "rest_defence_vulnerability")
    )
    if leader_vuln > trailer_vuln:
        third = (
            f"The other half of transition is what happens when you lose the ball, and "
            f"here it cuts against the same side: {leader} were exposed on "
            f"{leader_vuln:.1f}% of their advanced losses against {trailer_vuln:.1f}%. "
            f"Taking more from broken play while giving more back is the profile of a "
            f"team that has chosen risk on both sides of the ball, which is a strategy "
            f"rather than an oversight — and one that needs the attacking half to keep "
            f"paying."
        )
    else:
        third = (
            f"{leader} also gave less back: exposed on {leader_vuln:.1f}% of their "
            f"advanced losses against {trailer}'s {trailer_vuln:.1f}%. Winning the "
            f"transition game at both ends usually says less about counter-attacking "
            f"and more about rest defence — where players stand relative to each other "
            f"at the moment possession turns, not how many of them are behind the ball. "
            f"A team can keep seven back and still concede the break if the distances "
            f"were wrong before it lost the ball."
        )
    return Finding(
        "transition",
        m.gap(home_txg, away_txg) or 0.10,
        Section(
            (
                f"The open field, worth {leader_xg:.2f} and {trailer_xg:.2f}"
                if level
                else f"{leader} took {leader_xg:.2f} expected goals out of the broken play, "
                f"{trailer} {trailer_xg:.2f}"
            ),
            [opening, second, third],
            m.visual("32_transition_outcomes.png", "49_press_triggers.png"),
            pull_quote=f"Transition xG: {leader} {leader_xg:.2f}  ·  {trailer} {trailer_xg:.2f}",
        ),
    )


def _finding_press(m: _Match) -> Finding | None:
    """Pressing, and whether it was worth anything."""
    # PPDA is not in every export. Defaulting it to zero printed "PPDA read
    # 0.00 for Arsenal and 0.00 for Man City" — a figure that cannot occur,
    # since a side allowing no passes per defensive action has not played.
    home_ppda, away_ppda = _num(m.hm, "ppda", 0.0), _num(m.am, "ppda", 0.0)
    ppda = (
        f" PPDA read {home_ppda:.2f} for {m.home} and {away_ppda:.2f} for "
        f"{m.away}, but that number only describes how hard a side pressed, "
        f"never what it collected."
        if home_ppda > 0 and away_ppda > 0
        else ""
    )
    home_hr, away_hr = _num(m.hm, "high_regains"), _num(m.am, "high_regains")
    if not (home_hr or away_hr):
        return None
    presser, other, level = m.lead(home_hr, away_hr, tolerance=3)
    presser_hr, other_hr = m.of(presser, home_hr, away_hr), m.of(other, home_hr, away_hr)
    presser_cp = m.of(
        presser, _num(m.hm, "counterpress_success_rate"), _num(m.am, "counterpress_success_rate")
    )
    other_cp = m.of(
        other, _num(m.hm, "counterpress_success_rate"), _num(m.am, "counterpress_success_rate")
    )
    if level:
        opening = (
            f"Both sides pressed, and both got roughly the same for it: "
            f"{int(presser_hr)} high regains against {int(other_hr)}, with "
            f"counterpressing succeeding {presser_cp:.1f}% and {other_cp:.1f}% of the "
            f"time. Two teams squeezing each other equally hard tends to produce a "
            f"match decided in the moments the press does not reach."
        )
    else:
        opening = (
            f"{presser} won the ball back in the opponent's territory {int(presser_hr)} "
            f"times to {int(other_hr)}, and recovered it within seconds of losing it "
            f"{presser_cp:.1f}% of the time against {other_cp:.1f}%."
        )
    second = (
        "Pressing metrics describe the press, not the point of it. The question that "
        "matters is what the regains became, and a side can lead every pressing board "
        "on the page while converting almost none of the disorder it created."
    )
    presser_rate = m.of(
        presser, _num(m.hm, "regain_to_shot_rate"), _num(m.am, "regain_to_shot_rate")
    )
    other_rate = m.of(other, _num(m.hm, "regain_to_shot_rate"), _num(m.am, "regain_to_shot_rate"))
    # A tenth of a percentage point is a tie, and calling it "paid for" made
    # the paragraph contradict the one above it, which had just said a side can
    # lead every pressing board while converting none of the disorder.
    if abs(presser_rate - other_rate) <= 0.5:
        third = (
            f"It bought nothing either way: {presser_rate:.1f}% of {presser}'s regains "
            f"became a shot and {other_rate:.1f}% of {other}'s, which is the same rate "
            f"from a different number of regains." + ppda + " Pressing harder and "
            "converting at the opponent's rate means the extra regains arrived in "
            "positions no more dangerous than the ordinary ones — the press was won "
            "where it did not matter."
        )
    elif presser_rate > other_rate:
        third = (
            f"And it was paid for: {presser_rate:.1f}% of regains became a shot against "
            f"{other_rate:.1f}%." + ppda + " Winning the ball high and turning "
            "it into an attempt in the seconds that follow is the whole return on the "
            "cost, and it is the half of the press most often left unmeasured."
        )
    else:
        # The transition section carries the same two rates a few paragraphs
        # earlier, and both sections used to close on the four-seconds
        # sentence — the same finding, in near-identical prose, twice in one
        # article. Every finding runs, so the repetition was guaranteed rather
        # than occasional. This paragraph keeps the numbers, because the press
        # is where they cost something, and takes a different reading of them.
        third = (
            f"It was not paid for. {presser} turned {presser_rate:.1f}% of regains into "
            f"a shot; {other} managed {other_rate:.1f}% from fewer of them."
            + ppda
            + f" That is the press paying for itself in territory and not in threat. "
            f"Winning the ball {int(presser_hr)} {_plural(int(presser_hr), 'time')} "
            f"in the opponent's half is a "
            f"physical cost carried for ninety minutes, and the return on it is "
            f"settled in the pass immediately after the regain — which is a "
            f"rehearsable pattern, not a matter of intent."
        )
    # A heading is read before the paragraphs and often instead of them, so it
    # carries the finding rather than the topic: "The press, and what it was
    # worth" was the same three words above every press section in the archive.
    return Finding(
        "press",
        (m.gap(home_hr, away_hr) * 0.8) or 0.10,
        Section(
            (
                f"Two presses, {int(presser_hr)} high regains against {int(other_hr)}"
                if level
                else f"{presser} won it back {int(presser_hr)} times in {other}'s half, "
                f"and {presser_rate:.0f}% of regains became a shot"
            ),
            [opening, second, third],
            m.visual("31_ppda_pressing.png") + m.team_visual("27_high_regains_{slug}.png", presser),
        ),
    )


def _finding_player(m: _Match) -> Finding | None:
    """The individual the match ran through."""
    best = m.top_player()
    if best is None:
        return None
    name = _text(best.get("player"))
    if not name:
        return None
    team = _text(best.get("team"))
    xt = _number(best.get("sequence_xT"))
    chain = _number(best.get("xGChain"))
    sequences = _whole(best.get("sequences"))
    if xt <= 0:
        return None

    rival_team = m.away if team == m.home else m.home
    rival = m.top_player(rival_team)
    comparison = ""
    if rival is not None:
        rival_name = _text(rival.get("player"))
        rival_xt = _number(rival.get("sequence_xT"))
        if rival_name and rival_xt > 0:
            comparison = (
                f" {rival_name} led {rival_team} on {rival_xt:.2f}, which is the "
                f"comparison worth making: not who touched the ball most, but whose "
                f"involvement kept arriving in dangerous possessions."
            )

    opening = (
        f"{name} was involved in more of the valuable attacking play than anyone on the "
        f"pitch: {xt:.2f} sequence expected threat from "
        f"{sequences} {_plural(sequences, 'possession')}, and "
        f"{chain:.2f} xGChain.{comparison}"
    )
    second = (
        "Sequence threat credits every player in a possession that added danger, not "
        "only the one who finished it. It is the closest single number to the question "
        "a coach actually asks after a match — who moved this team forward — "
        "and it is deliberately blind to whether the last touch went in."
    )
    buildup = _number(best.get("xGBuildup"))
    buildup_share = buildup / chain if chain else 0.0
    if buildup_share >= 0.5:
        third = (
            f"Most of it — {buildup:.2f} xGBuildup of {chain:.2f} xGChain — survives "
            f"even after the shot and the pass before it are stripped out. That is the "
            f"profile of a player who builds the danger rather than finishes it: the "
            f"reception that turned a phase forward, the pass that moved a defender, "
            f"the run that dragged a marker out of the space somebody else used. Goals "
            f"and assists measure the two touches nearest the finish and miss all of it."
        )
    else:
        third = (
            f"Only {buildup:.2f} of the {chain:.2f} xGChain survives once the shot and "
            f"the pass before it are removed, which places the contribution close to "
            f"the finish rather than in the construction. That is not a lesser role, "
            f"but it is a different one, and it makes the player more dependent on the "
            f"phase behind him: take away the supply and this profile has less to do."
        )
    return Finding(
        "player",
        0.30,
        Section(
            f"{name} carried it",
            [opening, second, third],
            m.visual("34_player_sequence_leaders.png", "43_action_value.png"),
        ),
    )


def _finding_profiles(m: _Match, events) -> Finding | None:
    """The three players each side leaned on, as radars.

    The report's appendix carries one for every participant. An article wants
    the few the match actually turned on, which is a different selection and
    the reason this asks the ranking rather than listing the folder.
    """
    try:
        from football_analysis.visuals.player_radar import top_players_per_team

        ranking = top_players_per_team(
            events,
            {
                "home_id": m.hm.get("team_id"),
                "away_id": m.am.get("team_id"),
                "home_name": m.home,
                "away_name": m.away,
            },
            n=RADARS_PER_TEAM,
        )
    except Exception:
        return None

    visuals, named = [], {}
    for side, team in (("home", m.home), ("away", m.away)):
        picked = []
        for player in ranking.get(side, [])[:RADARS_PER_TEAM]:
            radar = m.radar(team, player)
            if radar is not None:
                visuals.append(radar)
                picked.append(str(player))
        if picked:
            named[team] = picked
    if not visuals:
        return None

    lines = [f"{team}: {', '.join(players)}" for team, players in named.items()]
    opening = (
        f"{_spell(len(visuals)).capitalize()} profiles, the "
        f"{_spell(RADARS_PER_TEAM)} each side leaned on most. " + ". ".join(lines) + "."
    )
    second = (
        "Each radar is one match, not a rating. The bars are percentiles against every "
        "player on the pitch that afternoon, so a full wedge means the player led this "
        "fixture on that action and nothing more; the chip beside it carries the raw "
        "number, because a percentile with no count behind it can dress two touches up "
        "as dominance."
    )
    third = (
        "Read them for shape rather than area. A defender with an empty attacking half "
        "and a full defensive one has done the job asked of him, and the interesting "
        "players are the ones whose profile does not match the position they were "
        "listed in — the full-back with a creator's passing segments, the forward whose "
        "value sits in build-up rather than finishing."
    )
    return Finding(
        "profiles",
        0.22,
        Section("The players it turned on", [opening, second, third], visuals, gallery=True),
    )


# --------------------------------------------------------------------------
# the tactical findings
# --------------------------------------------------------------------------
#
# These began as headline candidates and nothing else, which was half a fix.
# A candidate that lost the headline vanished from the piece entirely, and the
# one that won contributed a title and a standfirst while the body underneath
# it — territory, regains, pressing, shooting — was word for word the same
# article it had always been. The reader got a new sentence on top of an
# unchanged argument.
#
# Each reading is now a section: the figures, and what they mean. The headline
# still comes from the same conditions, so the piece opens on the finding it
# then spends three paragraphs on.


def _finding_set_pieces(m: _Match) -> Finding | None:
    """Goals from restarts, which no part of the package could see."""
    if not m.winner:
        return None
    origin = m.goal_origins.get(m.winner, {})
    dead, total = origin.get("set", 0), origin.get("total", 0)
    if not total or dead < max(1, total // 2):
        return None

    if total == 1:
        lead_in = f"{m.winner}'s only goal came"
    elif dead == total:
        lead_in = f"All {_spell(total)} of {m.winner}'s goals came"
    else:
        lead_in = f"{_spell(dead).capitalize()} of {m.winner}'s {_spell(total)} goals came"
    first = (
        f"{lead_in} from a dead ball. That is the half of a match a side rehearses on a "
        f"Thursday, and it arrives whether or not the ninety minutes around it "
        f"went their way."
    )
    # "Nothing else on the page produced a goal" is only true when every goal
    # was a restart; Pulisic's open-play header at Milan made it false.
    verdict = (
        "the honest answer is that nothing else on the page produced a goal"
        if dead == total
        else "the honest answer is that open play produced "
        + ("only one of them" if total - dead == 1 else f"only {_spell(total - dead)}")
    )
    second = (
        "A restart removes almost everything an opponent spends the match "
        "building. There is no press to play through, no rest defence to "
        "unbalance, no sequence to interrupt — the ball is stationary, both "
        "boxes are full, and the contest is reduced to delivery against "
        "organisation. A side that wins matches this way is not being lucky; "
        "it is being paid for the part of the week nobody watches."
    )
    third = (
        f"It also changes how the rest of this piece should be read. The "
        f"territory, the regains and the passing below describe a match whose "
        f"goals were settled outside them, so the question they answer is not "
        f"how {m.winner} scored but whether they would have without the "
        f"restarts — and on this evidence, {verdict}."
    )
    return Finding(
        "set_pieces",
        1.1 + dead * 0.25,
        Section(
            f"{m.winner} scored from the dead ball",
            [first, second, third],
            m.visual("04_goals_breakdown.png", "44_set_piece_map.png"),
        ),
    )


def _finding_directness(m: _Match) -> Finding | None:
    """Two different answers to the same pitch."""
    home, away = _num(m.hm, "directness"), _num(m.am, "directness")
    if not max(home, away):
        return None
    longer, shorter, level = m.lead(home, away, tolerance=SECTION_DIRECTNESS)
    if level:
        return None

    long_value = m.of(longer, home, away)
    short_value = m.of(shorter, home, away)
    first = (
        f"{longer} moved the ball forward {long_value:.0f}% of the distance it "
        f"travelled; {shorter} {short_value:.0f}%. That is not a small "
        f"stylistic difference — it is two sides answering the same pitch in "
        f"opposite ways."
    )
    second = (
        "Directness is the share of a pass's length that goes towards the "
        "goal rather than across the pitch. A high figure means the ball is "
        "being sent at the opposition rather than around them: fewer touches "
        "between winning it and testing them, and fewer players involved on "
        "the way. It buys speed and it costs control, and which of those a "
        "side wanted is usually visible in where they were trying to win the "
        "ball back."
    )
    third = (
        f"The thing to check against it is what each route produced. A direct "
        f"side that arrives in the box is playing to a plan; a direct side "
        f"that keeps conceding possession in midfield is being forced. The "
        f"entry counts in this piece separate the two, and they are the "
        f"paragraph {longer}'s afternoon should be judged on."
    )
    return Finding(
        "directness",
        0.9 + abs(home - away) / 55,
        Section(
            f"{longer} went long, {shorter} went through it",
            [first, second, third],
            m.visual("18_pass_length_profile.png", "12_progressive_passes.png"),
        ),
    )


def _finding_crosses(m: _Match) -> Finding | None:
    """Volume from wide that did not become a clear chance."""
    home, away = _num(m.hm, "crosses"), _num(m.am, "crosses")
    crosser, other, level = m.lead(home, away, tolerance=SECTION_CROSS_VOLUME)
    if level:
        return None
    row = m.hx if crosser == m.home else m.ax
    big = _num(row, "big_chances")
    if big > 2:
        return None

    delivered = m.of(crosser, home, away)
    completed = m.of(crosser, _num(m.hm, "completed_crosses"), _num(m.am, "completed_crosses"))
    first = (
        f"{crosser} sent {delivered:.0f} crosses in and completed "
        f"{completed:.0f} of them, and the whole afternoon of width produced "
        f"{_spell(int(big))} big {_plural(int(big), 'chance')}. "
        f"{other} crossed {m.of(other, home, away):.0f} times."
    )
    second = (
        "A cross is the cheapest way into a penalty area and the least "
        "reliable. It concedes the first contact to whoever is tallest and "
        "best positioned, which in a defending box is almost always a "
        "defender, and it ends the possession either way. Volume from wide is "
        "usually a symptom rather than a plan: the route through the middle "
        "has closed, the ball keeps arriving at the touchline, and the man "
        "with it has nothing else to do with it."
    )
    third = (
        f"The corrective is upstream of the delivery, not in it. More accurate "
        f"crossing from the same positions changes very little; occupying the "
        f"box before the ball is struck, or finding the pass inside that makes "
        f"the cross unnecessary, changes the value of every one that follows. "
        f"{crosser}'s box entries in this piece are the number that says which "
        f"of those was missing."
    )
    return Finding(
        "crosses",
        0.85 + delivered / 80,
        Section(
            f"{crosser} worked the width and it stayed there",
            [first, second, third],
            m.visual("21_crosses.png", "25_box_entries.png"),
        ),
    )


def _finding_rest_defence(m: _Match) -> Finding | None:
    """What it cost to commit bodies."""
    home = _num(m.hm, "rest_defence_vulnerability")
    away = _num(m.am, "rest_defence_vulnerability")
    exposed, solid, level = m.lead(home, away, tolerance=SECTION_REST_DEFENCE)
    if level or not max(home, away):
        return None

    high = m.of(exposed, home, away)
    low = m.of(solid, home, away)
    first = (
        f"{high:.1f}% of {exposed}'s losses in the opponent's half turned into "
        f"a dangerous counter, against {low:.1f}% for {solid}. That gap is the "
        f"bill for committing bodies, and it comes due whether or not the "
        f"press that sent them forward worked."
    )
    second = (
        "Rest defence is the shape a side keeps while it is attacking — who "
        "stays, how square they are, and how far they are from the ball when "
        "it is lost. It is the least watched part of an attack and the one "
        "that decides what a turnover costs. A side can be excellent at "
        "winning the ball high and still lose a match on the fifteen seconds "
        "after it loses the ball high."
    )
    third = (
        f"Read it against what {exposed} took from the same risk. Committing "
        f"more players is a trade, not a mistake: it buys sustained pressure "
        f"and sells the space behind. The transition numbers in this piece are "
        f"the other half of that trade, and they say whether {exposed} were "
        f"paid for it."
    )
    return Finding(
        "rest_defence",
        0.95 + abs(home - away) / 35,
        Section(
            f"{exposed} left the space behind them",
            [first, second, third],
            m.visual("32_rest_defence.png", "45_sequence_types.png"),
        ),
    )


def _finding_camp(m: _Match) -> Finding | None:
    """One side living in the other's half."""
    home, away = _num(m.hm, "touch_att_pct"), _num(m.am, "touch_att_pct")
    camped, pinned, level = m.lead(home, away, tolerance=SECTION_ATTACKING_TOUCH)
    if level or not max(home, away):
        return None

    high, low = m.of(camped, home, away), m.of(pinned, home, away)
    camp_xg = m.of(camped, m.home_xg, m.away_xg)
    first = (
        f"{high:.0f}% of {camped}'s touches came in the attacking third, "
        f"against {low:.0f}% for {pinned}. Territory that one-sided decides "
        f"what the match looked like from the stand; it does not decide what "
        f"it produced, and {camped} finished on {camp_xg:.2f} expected goals."
    )
    second = (
        f"A side pinned this deep is not necessarily under pressure. Dropping "
        f"the block concedes the ball in front of it and defends the space "
        f"that matters, which is why possession in the final third and threat "
        f"from it come apart so often. The question is what {camped} did with "
        f"the ground they were given: whether the extra touches arrived in the "
        f"box or died on the edge of it."
    )
    third = (
        f"For {pinned}, the same figure reads as a plan rather than a "
        f"surrender if the counters were worth something. A team that spends "
        f"the match in its own half and takes what it gets from four "
        f"transitions has played a different game from one that spends it "
        f"there and never leaves — and the transition numbers below are where "
        f"those two separate."
    )
    return Finding(
        "camp",
        0.9 + abs(home - away) / 40,
        Section(
            f"{camped} spent the match in {pinned}'s half",
            [first, second, third],
            m.visual("19_field_tilt.png", "26_zone_control.png"),
        ),
    )


BUILDERS = (
    _finding_territory,
    _finding_quality,
    _finding_game_state,
    _finding_transition,
    _finding_press,
    _finding_set_pieces,
    _finding_directness,
    _finding_crosses,
    _finding_rest_defence,
    _finding_camp,
    _finding_player,
)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def _title(m: _Match) -> tuple[str, str]:
    """The headline: the match as a whole where the data allows it.

    The single strongest finding used to be the headline, so a match two sides
    shared was published as one side's story -- Bayern 2-2 Arsenal went out as
    "Arsenal Left The Space Behind Them. Bayern Ran Into It.", which is the
    counter-attacks and nothing of Arsenal's control. When the two strongest
    findings belong to different sides, the headline names both and says what
    the result made of them; a match one side owned keeps a one-sided headline.
    """
    themes: list = []
    candidates = _title_candidates(m, themes)
    _strength, headline, standfirst = max(candidates, key=lambda row: row[0])
    combined = _combined_title(m, themes)
    if combined:
        headline, standfirst = combined
    if m.headline:
        headline = m.headline
    if m.standfirst:
        standfirst = m.standfirst
    # A finding that opens on a lower-case word ("every goal came from a
    # restart") follows the result clause; each sentence starts upper-case.
    standfirst = re.sub(r"(^|[.!?] )([a-z])", lambda g: g.group(1) + g.group(2).upper(), standfirst)
    return headline, standfirst


def _combined_title(m: _Match, themes: list) -> tuple[str, str] | None:
    """Both sides' strongest findings in one headline, or None.

    The phrasing rotates by fixture so a round of articles does not open on
    one sentence with the names swapped, and it is fixed per fixture: the same
    match always gets the same headline.
    """
    ranked = sorted(themes, key=lambda row: -row[0])
    if not ranked:
        return None
    first = ranked[0]
    second = next((row for row in ranked[1:] if row[1] != first[1] and row[2] != first[2]), None)
    if second is None:
        return None
    _s1, a_side, a_word, a_have, a_stand = first
    _s2, b_side, b_word, b_have, b_stand = second
    score = str(m.winner_score if m.winner else m.score)
    pick = zlib.crc32(f"{m.home}|{m.away}|{m.score}".encode("utf-8"))

    if m.winner:
        if a_side == m.winner:
            w_side, w_word, w_have, l_side, l_word, l_have = (
                a_side,
                a_word,
                a_have,
                b_side,
                b_word,
                b_have,
            )
        else:
            w_side, w_word, w_have, l_side, l_word, l_have = (
                b_side,
                b_word,
                b_have,
                a_side,
                a_word,
                a_have,
            )
        options = [
            f"{l_word} for {l_side}, {w_word} for {w_side}: How {w_side} Won {score}",
            f"{w_side}'s {w_word} Beat {l_side}'s {l_word}",
            f"{l_side} Had {_cap(l_have)}, {w_side} Had {_cap(w_have)} and the Win",
            f"{w_word} Over {l_word}: How {w_side} Beat {l_side} {score}",
        ]
    else:
        options = [
            f"{a_word} Against {b_word}: How {m.home} and {m.away} Cancelled Each Other Out",
            f"{a_word} to {a_side}, {b_word} to {b_side}: Inside a {score} Neither Side Settled",
            f"{a_side} Had {_cap(a_have)}, {b_side} Had {_cap(b_have)}, and Neither Could Win It",
            f"{a_side}'s {a_word}, {b_side}'s {b_word}, and a {score} That Split the Difference",
        ]
        if {a_word, b_word} == {"Control", "Counter-Attacks"}:
            controller = a_side if a_word == "Control" else b_side
            breaker = b_side if controller == a_side else a_side
            options.append(f"{controller} Ran the Match, {breaker} Ran at {controller}")
    headline = options[pick % len(options)]
    # Both findings in the standfirst: the first in full, the second without
    # the result clause the two share.
    tail = b_stand.split(". ", 1)[1] if ". " in b_stand else b_stand
    return headline, f"{a_stand} {tail}"


def _cap(phrase: str) -> str:
    """Title-case a short phrase the way the headlines are set."""
    small = {"the", "a", "an", "of", "into", "to", "and", "for", "at", "in"}
    words = phrase.split()
    # The phrase always sits mid-headline, so a small word stays lower-case
    # even when it opens the phrase ("Had the Ball", not "Had The Ball").
    return " ".join(w if w in small else w[:1].upper() + w[1:] for w in words)


def _title_candidates(m: _Match, themes: list | None = None) -> list[tuple[float, str, str]]:
    """Every headline this match supports, with the weight that ranks it.

    There used to be three titles in the whole file — one per result shape — so
    every ordinary win was published as "How X Took Y Apart" and the headline
    said nothing a reader could not see in the scoreline.

    Each candidate owns a condition and a strength. The strongest condition
    writes the headline, which means two matches share a title only when the
    same thing decided them by the same margin. It is varied because matches
    differ, not because anything is random: the same fixture always produces
    the same headline.

    Split out from the choosing so the weighting can be measured across a set
    of fixtures rather than inspected one headline at a time. Ranking bugs here
    do not raise — they publish, which is how "X Won The Match In The Broken
    Moments" reached six of fifteen articles, three of them naming a side that
    had not won.
    """
    candidates: list[tuple[float, str, str]] = []

    def offer(strength: float, headline: str, standfirst: str, theme=None) -> None:
        if strength > 0:
            candidates.append((strength, headline, standfirst))
            # (side, word, what they had): the same finding as one side's
            # share of the match, for the combined headline in _title.
            if themes is not None and theme and theme[0] in (m.home, m.away):
                themes.append((strength, theme[0], theme[1], theme[2], standfirst))

    result = (
        f"{m.winner} beat {m.loser} {m.winner_score}"
        if m.winner
        else f"{m.home} and {m.away} finished {m.score}"
    )

    # -- the result against the process ----------------------------------
    xg_leader, _xg_trailer, xg_level = m.lead(m.home_xg, m.away_xg, tolerance=0.15)
    if m.verdict is not None and m.verdict.loser_was_only_chasing:
        beaten = m.verdict.of(m.loser)
        # Southampton created every one of their 1.40, and the sentence read
        # "1.40 of Southampton's 1.40 expected goals" — arithmetically right
        # and not how the finding would be said out loud.
        split = (
            f"All {beaten.xg:.2f} of {m.loser}'s expected goals arrived while they were behind"
            if beaten.not_chasing_xg < 0.005
            else f"{beaten.chasing_xg:.2f} of {m.loser}'s {beaten.xg:.2f} "
            f"expected goals arrived while they were behind; before that, "
            f"{beaten.not_chasing_xg:.2f}"
        )
        offer(3.4, f"{m.loser}'s xG Is A Chase, Not A Performance", f"{result}. {split}.")
    elif m.winner and not xg_level and xg_leader != m.winner:
        # Naming only the beaten side made this headline the same sentence
        # in every match it fired on: Villarreal led the expected goals and
        # lost twice in four rounds, and both articles opened on "Villarreal
        # Won Everything But The Match". The opponent is what separates them,
        # and a reader wants it anyway.
        offer(
            3.0,
            f"{m.winner} Won The Match. {m.loser} Won Everything Else.",
            f"{result}. The expected goals finished "
            f"{m.of(m.loser, m.home_xg, m.away_xg):.2f} to "
            f"{m.of(m.winner, m.home_xg, m.away_xg):.2f} the other way.",
            theme=(m.loser, "Chances", "the chances"),
        )

    # -- territory that never became threat -------------------------------
    home_tilt, away_tilt = _num(m.hm, "field_tilt"), _num(m.am, "field_tilt")
    tilt_leader, tilt_trailer, tilt_level = m.lead(home_tilt, away_tilt, tolerance=6.0)
    tilt_xg = m.of(tilt_leader, m.home_xg, m.away_xg)
    other_xg = m.of(tilt_trailer, m.home_xg, m.away_xg)
    if not tilt_level and other_xg > tilt_xg:
        offer(
            1.2 + m.gap(home_tilt, away_tilt),
            f"{tilt_leader} Had The Ball. {tilt_trailer} Had The Chances.",
            f"{result}. {tilt_leader} held "
            f"{m.of(tilt_leader, home_tilt, away_tilt):.1f}% of the final-third "
            f"passing and {tilt_xg:.2f} expected goals for it.",
            theme=(tilt_leader, "Control", "the ball"),
        )

    # -- the last twenty metres ------------------------------------------
    def survival(side_row):
        thirds = _num(side_row, "final_third_entries")
        return _ratio(100 * _num(side_row, "box_entries"), thirds) if thirds else 0.0

    # "The Last Twenty Metres Decided It" named neither side, so the five
    # matches it won were published under one identical headline — and it won
    # them because an 8-point tolerance is met in thirteen fixtures out of
    # fifteen, on a scale whose real gaps run to forty. Naming the two sides
    # makes the same finding read as five different headlines, and the wider
    # tolerance keeps it for the matches where the gap actually separated them.
    #
    # Ranked on the points between the two rates rather than m.gap of them:
    # 4.5% against 32% and 14% against 52% are both a ratio near 0.75, and only
    # one of them is a difference worth a headline.
    home_survival, away_survival = survival(m.hm), survival(m.am)
    if min(home_survival, away_survival) > 0:
        better, worse, survival_level = m.lead(
            home_survival, away_survival, tolerance=BOX_SURVIVAL_POINTS
        )
        if not survival_level:
            points = abs(home_survival - away_survival)
            offer(
                0.9 + points / 40,
                f"{better} Reached The Box. {worse} Reached The Edge Of It.",
                f"{result}. {better} turned "
                f"{m.of(better, home_survival, away_survival):.0f}% of its "
                f"final-third entries into the box; {worse} "
                f"{m.of(worse, home_survival, away_survival):.0f}%.",
                theme=(better, "Penetration", "the way into the box"),
            )

    # -- what a shot was worth -------------------------------------------
    home_per, away_per = _num(m.hx, "xG_per_shot"), _num(m.ax, "xG_per_shot")
    home_shots, away_shots = _num(m.hx, "shots"), _num(m.ax, "shots")
    quality, blunt, quality_level = m.lead(home_per, away_per, tolerance=0.02)
    # Not for a side that was beaten heavily. "Monza Shot Less And Meant It
    # More" is true of the per-shot numbers and indefensible as the headline
    # of a 4-1 defeat: a reader meets the claim before the scoreline.
    beaten_badly = quality == m.loser and abs(m.home_goals - m.away_goals) >= 3
    if (
        not quality_level
        and not beaten_badly
        and m.of(quality, home_shots, away_shots) < m.of(blunt, home_shots, away_shots)
    ):
        offer(
            1.1 + m.gap(home_per, away_per),
            f"{quality} Shot Less And Meant It More",
            f"{result}. {quality} averaged "
            f"{m.of(quality, home_per, away_per):.3f} expected goals an attempt "
            f"against {m.of(blunt, home_per, away_per):.3f}, from fewer shots.",
            theme=(quality, "Danger", "the better chances"),
        )

    # -- broken play ------------------------------------------------------
    #
    # Two things were wrong here and each produced a headline that was false.
    #
    # The claim named whoever led on transition xG and said they "won the
    # match", which is not a fact this candidate has: Monza led the turnovers
    # and lost 4-1, Liverpool led them and drew. A headline may only assert a
    # result the result supports — and "won the match in the broken moments"
    # asserts more than that. Juventus led the transition xG and won 1-0 with
    # transition_goals of zero: Bremer's header settled it, so the match was
    # not won there whatever the threat map says. The strong wording is held
    # for a side that actually scored from a turnover.
    #
    # The strength was m.gap of the two figures — a ratio between two small
    # numbers, which is near 1 in almost every match. 0.12 against 0.85 scores
    # 0.86, so this candidate sat at ~1.86 every time and took the headline in
    # six of fifteen fixtures, over findings that actually decided them. What
    # makes transition the story is how much of a side's own threat arrived
    # that way, so that is what ranks it now.
    home_txg, away_txg = _num(m.hm, "transition_xG"), _num(m.am, "transition_xG")
    if max(home_txg, away_txg) >= 0.5:
        breaker, held, transition_level = m.lead(home_txg, away_txg, tolerance=0.25)
        breaker_txg = m.of(breaker, home_txg, away_txg)
        share = _ratio(breaker_txg, m.of(breaker, m.home_xg, m.away_xg))
        reading = (
            f"{result}. Transitions were worth {breaker_txg:.2f} expected "
            f"goals to {breaker} and "
            f"{m.of(held, home_txg, away_txg):.2f} to {held} — "
            f"{share:.0%} of everything {breaker} built."
        )
        scored_there = _num(m.of(breaker, m.hm, m.am), "transition_goals") >= 1
        if not transition_level and share >= TRANSITION_SHARE:
            if breaker == m.winner and scored_there:
                offer(
                    0.9 + share,
                    f"{breaker} Won The Match In The Broken Moments",
                    reading,
                    theme=(breaker, "Counter-Attacks", "the counters"),
                )
            elif breaker == m.winner:
                # Led the turnovers and won, but the goals came from somewhere
                # else: a claim about where the threat was, not about the win.
                offer(
                    0.8 + share,
                    f"{breaker}'s Threat Lived In The Turnovers",
                    reading,
                    theme=(breaker, "Counter-Attacks", "the counters"),
                )
            else:
                # Still worth the headline — a side whose threat was almost all
                # turnovers played a particular way — but it did not win, so
                # the sentence must not say it did.
                offer(
                    0.7 + share,
                    f"{breaker} Broke Well And Still Did Not Win",
                    reading,
                    theme=(breaker, "Counter-Attacks", "the counters"),
                )

    # -- chances a side had to keep making ---------------------------------
    #
    # Nothing here read big chances, and for a match like Frosinone 0-1
    # Juventus that is the whole story: four clear openings, one taken, a 1.97
    # to 0.50 expected-goals win that finished a goal apart. The combined-xG
    # candidate misses it because it sums both sides and the totals came to
    # 2.47 against one goal, four hundredths under its bar.
    for side, other in ((m.home, m.away), (m.away, m.home)):
        row = m.hx if side == m.home else m.ax
        big, goals = _num(row, "big_chances"), _num(row, "goals")
        wasted = big - goals
        if big >= 3 and wasted >= 2:
            # Spelled out and stated as a count, because "Needed Every One Of
            # Those Chances" reads as though the side took them — which is the
            # opposite of what this candidate fires on.
            # "Took No Of Three" was published, because _spell writes the
            # determiner and zero reads "no" there. "None" is the word that
            # fits the slot and it cannot be used: a bare capitalised None in
            # a sentence is exactly the shape of a Python object reaching the
            # page, and the machine-string guard rejects it on sight -- rightly,
            # since it cannot tell the two apart. Zero takes its own sentence.
            headline = (
                f"{side} Took Nothing From {_spell(int(big)).capitalize()} Big Chances"
                if int(round(goals)) == 0
                else f"{side} Took {_spell(int(goals)).capitalize()} Of "
                f"{_spell(int(big)).capitalize()} Big Chances"
            )
            offer(
                1.2 + wasted / 8,
                headline,
                f"{result}. {side} worked {big:.0f} big chances and took "
                f"{goals:.0f}, which is the difference between the margin "
                f"they had and the one the match was played at.",
            )

    # -- how the goals were actually scored ---------------------------------
    #
    # Fifteen fixtures produced fifteen different headlines and only five
    # different sentences: the same template with the names and figures swapped
    # in. All five read the same handful of totals — expected goals, shots, box
    # entries — so a match decided by two corners and a match decided by an
    # hour of pressure came out phrased identically.
    #
    # These read what the match did rather than what it added up to. Each
    # picks out a different set of fixtures, which is the test of whether a
    # candidate is saying anything: a condition that fires everywhere is not a
    # finding.
    if m.winner:
        origin = m.goal_origins.get(m.winner, {})
        dead, total = origin.get("set", 0), origin.get("total", 0)
        if total and dead >= max(2, total - total // 2):
            how = "every goal" if dead == total else f"{_spell(dead)} of {_spell(total)}"
            offer(
                3.2,
                f"{m.winner} Won It From Dead Balls",
                f"{result}. {how} came from a restart, which is the part of "
                f"a match a side can rehearse and the part an opponent can "
                f"defend without ever touching the ball in open play.",
                theme=(m.winner, "Set Pieces", "the set pieces"),
            )
        elif total == 1 and dead == 1:
            # Named, because two 1-0s decided by a restart would otherwise
            # share a headline — which is the complaint this whole section is
            # for.
            offer(
                2.6,
                f"{m.winner} Needed A Dead Ball To Break It",
                f"{result}. Ninety minutes of open play separated nobody; a restart did.",
            )

    # -- long against patient ----------------------------------------------
    home_direct = _num(m.hm, "directness")
    away_direct = _num(m.am, "directness")
    if max(home_direct, away_direct) > 0:
        longer, shorter, direct_level = m.lead(
            home_direct, away_direct, tolerance=DIRECTNESS_POINTS
        )
        if not direct_level:
            offer(
                1.35 + abs(home_direct - away_direct) / 60,
                f"{longer} Went Long. {shorter} Went Through It.",
                f"{result}. {longer} moved the ball forward "
                f"{m.of(longer, home_direct, away_direct):.0f}% of the "
                f"distance it travelled, against "
                f"{m.of(shorter, home_direct, away_direct):.0f}% — two "
                f"different answers to the same pitch.",
                theme=(longer, "Directness", "the long ball"),
            )

    # -- crosses that bought nothing ---------------------------------------
    home_cross = _num(m.hm, "crosses")
    away_cross = _num(m.am, "crosses")
    crosser, _other, cross_level = m.lead(home_cross, away_cross, tolerance=CROSS_VOLUME)
    crosser_big = _num(m.hx if crosser == m.home else m.ax, "big_chances")
    if not cross_level and crosser_big <= 2:
        offer(
            1.4 + m.of(crosser, home_cross, away_cross) / 90,
            f"{crosser} Crossed And Crossed",
            f"{result}. {m.of(crosser, home_cross, away_cross):.0f} crosses "
            f"produced {_spell(int(crosser_big))} big "
            f"{_plural(int(crosser_big), 'chance')}, which is a route into "
            f"the box rather than a way through it.",
            theme=(crosser, "Width", "the width"),
        )

    # -- the space behind the press ----------------------------------------
    home_rest = _num(m.hm, "rest_defence_vulnerability")
    away_rest = _num(m.am, "rest_defence_vulnerability")
    exposed, solid, rest_level = m.lead(home_rest, away_rest, tolerance=REST_DEFENCE_POINTS)
    if not rest_level:
        offer(
            1.45 + abs(home_rest - away_rest) / 40,
            f"{exposed} Left The Space Behind Them. {solid} Ran Into It.",
            f"{result}. {m.of(exposed, home_rest, away_rest):.1f}% of "
            f"{exposed}'s losses in the opponent's half turned into a "
            f"dangerous counter, against {m.of(solid, home_rest, away_rest):.1f}% "
            f"for {solid}. That is the bill for committing bodies, and it "
            f"comes due whether or not the press works.",
            theme=(solid, "Counter-Attacks", "the counters"),
        )

    # -- one side living in the other's half --------------------------------
    home_att = _num(m.hm, "touch_att_pct")
    away_att = _num(m.am, "touch_att_pct")
    camped, pinned, camp_level = m.lead(home_att, away_att, tolerance=ATTACKING_TOUCH_POINTS)
    if not camp_level:
        offer(
            1.5 + abs(home_att - away_att) / 45,
            f"{camped} Spent The Match In {pinned}'s Half",
            f"{result}. {m.of(camped, home_att, away_att):.0f}% of "
            f"{camped}'s touches came in the attacking third, against "
            f"{m.of(pinned, home_att, away_att):.0f}%. Territory that "
            f"one-sided decides what the match looked like; whether it "
            f"decided the result is the rest of this piece.",
            theme=(camped, "Territory", "the territory"),
        )

    # -- the press, and what it was turned into -----------------------------
    #
    # No candidate read a press at all, so a side that won the ball high and
    # shot from it could be published under a headline belonging to the side it
    # pressed: Brighton beat Arsenal 3-0 with 23 high regains to 18 and one
    # recovery in seven becoming a shot against one in twenty-seven, and the
    # article opened on "Arsenal Had The Ball. Brighton Had The Chances." —
    # true, and silent about how the chances were won.
    #
    # The headline names the mechanism and what it produced, and it can only
    # claim what the frames carry: goals when the goals came from transitions,
    # shots otherwise.
    home_regains, away_regains = _num(m.hm, "high_regains"), _num(m.am, "high_regains")
    home_regain_rate = _num(m.hm, "regain_to_shot_rate")
    away_regain_rate = _num(m.am, "regain_to_shot_rate")
    presser, pressed, press_level = m.lead(home_regains, away_regains, tolerance=3.0)
    rate_leader, _rate_trailer, rate_level = m.lead(
        home_regain_rate, away_regain_rate, tolerance=2.0
    )
    if not press_level and not rate_level and rate_leader == presser:
        regains = m.of(presser, home_regains, away_regains)
        rate = m.of(presser, home_regain_rate, away_regain_rate)
        other_rate = m.of(pressed, home_regain_rate, away_regain_rate)
        press_shots = _num(m.of(presser, m.hm, m.am), "transition_shots")
        press_goals = int(_num(m.of(presser, m.hm, m.am), "transition_goals"))
        press_xg = _num(m.of(presser, m.hm, m.am), "transition_xG")
        reading = (
            f"{result}. {presser} won the ball back {regains:.0f} times in "
            f"{pressed}'s half and turned {rate:.1f}% of every recovery into a shot, "
            f"against {other_rate:.1f}%, and the transitions carried "
            f"{press_xg:.2f} expected goals."
        )
        # One transition goal in a four-goal win is not what decided it, and
        # "Turned Their Build-Up Into One Goal" reads as a small claim about a
        # big afternoon. Two is where the press is the story.
        if press_goals >= 2 and presser == m.winner:
            offer(
                2.9 + press_goals * 0.2,
                f"How {presser}'s Press Turned {pressed}'s Build-Up Into "
                f"{_spell(press_goals).title()} "
                f"{_plural(press_goals, 'Goal').title()}",
                reading,
                theme=(presser, "Pressing", "the press"),
            )
        elif press_shots >= 6:
            offer(
                2.6 + press_shots / 40,
                f"How {presser}'s Press Turned {pressed}'s Build-Up Into "
                f"{_spell(int(press_shots)).title()} Shots",
                reading,
                theme=(presser, "Pressing", "the press"),
            )
        else:
            offer(
                1.7,
                f"{presser} Pressed High And {pressed} Kept Playing Into It",
                reading,
                theme=(presser, "Pressing", "the press"),
            )

    # -- everything built, and what reached the goalkeeper ------------------
    #
    # A side can enter the box all afternoon and never trouble the keeper, and
    # that gap is the whole match when it happens. Arsenal made seventeen box
    # entries at Brighton and put two attempts on target.
    for side, keeper_side in ((m.home, m.away), (m.away, m.home)):
        entries = m.of(side, _num(m.hm, "box_entries"), _num(m.am, "box_entries"))
        on_target = m.of(side, _num(m.hx, "on_target"), _num(m.ax, "on_target"))
        blocked = m.of(side, _num(m.hx, "blocked"), _num(m.ax, "blocked"))
        attempts = m.of(side, _num(m.hx, "shots"), _num(m.ax, "shots"))
        if entries >= 12 and attempts >= 6 and on_target <= 3 and blocked >= 3:
            offer(
                2.3 + entries / 40,
                f"{side} Reached The Box {entries:.0f} Times And The Goalkeeper "
                f"{_spell(int(on_target)).title()}",
                f"{result}. {side} entered the area {entries:.0f} times and took "
                f"{attempts:.0f} attempts, of which {blocked:.0f} were blocked and "
                f"{on_target:.0f} reached {keeper_side}'s goalkeeper.",
            )

    # -- an early goal that removed the level phase ------------------------
    if m.first_goal and m.first_goal[2] <= 2 and m.winner:
        when, scorer, _minute = m.first_goal
        # Named for both sides rather than for the winner: the early goal is
        # often the losing side's, and the frames do not say whose it was.
        offer(
            1.3,
            f"{m.home} And {m.away} Never Played A Level Minute",
            f"{result}. The opening goal arrived {when}"
            + (f", through {scorer}" if scorer else "")
            + ", so neither side ever played a level minute.",
        )

    # -- finishing well away from the chances ------------------------------
    scored, expected = m.home_goals + m.away_goals - m.own_goals, m.home_xg + m.away_xg
    apart = ", own goals apart" if m.own_goals else ""
    if scored >= expected + 1.5:
        offer(
            0.8 + (scored - expected) / 6,
            "The Finishing Outran The Football",
            f"{result}. {scored} goals came from {expected:.2f} combined "
            f"expected goals{apart}, so conversion, not creation, set the margin.",
        )
    elif expected >= scored + 1.5:
        offer(
            0.8 + (expected - scored) / 6,
            "The Chances Were There. The Finishing Was Not.",
            f"{result}. {expected:.2f} combined expected goals produced "
            f"{scored}{apart}, so the scoreline understates what was built.",
        )

    # -- a one-sided scoreline --------------------------------------------
    #
    # Weighted by the margin rather than fixed at 0.85. A seven-goal win is not
    # the same event as a three-goal one, and at a flat weight Casa Pia 0-7
    # Benfica was published under "The Finishing Outran The Football" — a
    # headline that names neither side, for the most one-sided result in the
    # set.
    margin = abs(m.home_goals - m.away_goals)
    if m.winner and margin >= 3:
        offer(
            0.85 + (margin - 3) * 0.25,
            f"{m.winner} Made It Look Simple",
            f"{result}, and the margin was not an accident. This is where it came from.",
        )

    # -- the fallbacks, which only win when nothing above applies ----------
    if m.winner:
        offer(
            0.5,
            f"How {m.winner} Took {m.loser} Apart",
            f"{result}, and the underlying numbers agree with the scoreline. "
            f"This is how the margin was built.",
        )
    else:
        offer(
            0.6,
            "The Draw That Was Not Even",
            f"{result}. Almost nothing else about the match was level.",
        )
    offer(
        0.1,
        f"{m.home} vs {m.away}, Read From The Data",
        f"{result}. What the match record says about how it happened.",
    )
    return candidates


def _cover_image(out_dir: Path) -> Path | None:
    """The report's own cover page, rendered for the article to open on.

    The cover is the comparison card — the competition, both crests, the score
    and the eight rows — and the article should open on the same page the
    report does. Rendering page one of the finished PDF makes them identical by
    construction rather than by two layouts agreeing.

    There is deliberately no second source. The old fallback reached for
    cover_art.png, and once the cover became the card that file stopped being
    the report's cover: a stale copy left in an output folder would have opened
    the article on a picture that appears nowhere in the document it fronts.
    No image is the honest answer when page one cannot be rendered.
    """
    # The cover card on its own page (build_cover_page) when the package wrote
    # one; the report PDF's first page for packages built before that.
    cover_only = out_dir / ".cover_page.pdf"
    pdf = cover_only if cover_only.exists() else out_dir / "full_visual_redesign_real_data.pdf"
    target = out_dir / "article_cover.png"
    if pdf.exists():
        try:
            import fitz

            document = fitz.open(pdf)
            try:
                page = document[0]
                # 200dpi: sharp in Word and on a phone, without a 20MB page.
                page.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72)).save(target)
            finally:
                document.close()
            if target.exists():
                return target
        except Exception:
            pass
    return None


def _closing(m: _Match, used: list[str]) -> Section:
    """The last word, which has to be the same word the opening used.

    This read the raw expected-goals lead and nothing else, so an article
    headlined "Man Utd's xG Is A Chase, Not A Performance" closed by handing
    Man Utd the performance: the opening argued from the game-state split and
    the closing argued from the total, and the two disagreed inside one piece.
    The verdict is the single source both ends now read.
    """
    leader, _trailer, level = m.lead(m.home_xg, m.away_xg, tolerance=0.15)
    chased = m.verdict is not None and m.verdict.loser_was_only_chasing
    if m.winner and chased:
        beaten = m.verdict.of(m.loser)
        first = (
            f"{m.loser}'s expected-goals total is the number this match will be "
            f"quoted by, and it is the one to distrust. {beaten.chasing_xg:.2f} of "
            f"{beaten.xg:.2f} arrived once the game had already gone against them, "
            f"against a side that had stopped defending the same way. Before that "
            f"they made {beaten.not_chasing_xg:.2f}. {m.winner} won the part of the "
            f"night that was played on equal terms, and that is the part that "
            f"carries into the next one."
        )
    elif m.winner and not level and leader != m.winner:
        first = (
            f"None of this makes {m.winner}'s win undeserved in any sense that matters "
            f"to a league table. Results are the currency and they took the points. But "
            f"the performance underneath a result is the part that carries into the next "
            f"match, and on the evidence here it belongs to {m.loser}."
        )
    elif m.winner:
        first = (
            f"{m.winner} won this the way the numbers say they should have. The margin "
            f"was built in the phases above rather than at the end of them, which is the "
            f"version of a win most likely to repeat."
        )
    else:
        first = (
            "A draw hides more than any other result. On this evidence the two sides "
            "were not the same team for ninety minutes, whatever the scoreline says."
        )
    # A chase makes the full-time gap the wrong one to measure. The comparison
    # is the level phase only: the winner's not_chasing_xg includes whatever
    # they built once ahead, so quoting it as "level" both overstates them and
    # disagrees with the game-state section, which prints the drawing figure.
    if chased:
        winner_level = m.verdict.of(m.winner).level_only_xg
        loser_level = m.verdict.of(m.loser).level_only_xg
        second = (
            f"One match is never a verdict, and the totals here will read as a "
            f"closer one than it was. The split is the durable part: with the "
            f"score level, {m.winner} created {winner_level:.2f} and {m.loser} "
            f"{loser_level:.2f}. What is worth carrying forward is whether "
            f"{m.loser} can build that volume against a side that is still "
            f"defending its own half, because that is the version of the question "
            f"the next opponent will ask."
        )
        return Section(
            "What to take from it",
            [first, second],
            m.visual("14_post_match_advanced_dashboard.png"),
        )

    gap = m.gap(m.home_xg, m.away_xg)
    if gap >= 0.35:
        second = (
            "One match is never a verdict, but a gap this wide is harder to explain away "
            "than a narrow one. Conversion swings hardest over a handful of shots; the "
            "distance between what the two sides created does not swing nearly as far. "
            "What is worth carrying forward is the mechanism — where the chances came "
            "from, which phase produced them, and whether it survives a different "
            "opponent."
        )
    else:
        second = (
            "One match is never a verdict, and this one was closer underneath than the "
            "scoreline suggests. Over ninety minutes conversion moves further than "
            "anything else on the page, so a margin built this narrowly should be held "
            "loosely. The mechanism is the part worth watching again: which phase "
            "produced the chances, and whether either side can reproduce it."
        )
    return Section(
        "What to take from it", [first, second], m.visual("14_post_match_advanced_dashboard.png")
    )


_GALLERY_ORDER = (
    "04_goals_breakdown",
    "40_win_probability",
    "45_sequence_types",
    "05a_pass_network",
    "05b_pass_network",
    "06a_pass_network",
    "06b_pass_network",
    "22a_average_positions",
    "22b_average_positions",
    "23a_average_positions",
    "23b_average_positions",
    "07_xt_map",
    "08_xt_map",
    "09_pass_map",
    "10_pass_map",
    "29_pass_targets",
    "30_pass_targets",
    "12_zone14",
    "13_zone14",
    "47_unlocking",
    "48_unlocking",
    "16_progressive",
    "17_progressive",
    "41_playing_through",
    "42_playing_through",
    "18_crosses",
    "19_crosses",
    "25_box_entries",
    "26_box_entries",
    "36_set_pieces",
    "15_xt_per_minute",
    "20_defensive_activity",
    "21_defensive_activity",
    "39_defensive_shape",
    "27_high_regains",
    "28_high_regains",
    "37_ball_losses",
    "38_ball_losses",
)


def _gallery(m: _Match, used: set[str]) -> Section | None:
    """Everything the argument did not need, in a reading order.

    The article picks its evidence, but the package produced fifty-three
    visuals and a reader who wants the rest should not have to open the PDF to
    find them. They go at the end, after the argument has been made.
    """
    remaining = []
    for prefix in _GALLERY_ORDER:
        for path in sorted(m.out.glob(f"{prefix}*.png")):
            if path.name not in used:
                remaining.append(path)
                used.add(path.name)
    # Then everything the order does not name. Without this a visual reached the
    # article only if it was either chosen as evidence or listed above, and
    # 31_ppda_pressing.png was neither whenever the press finding was trimmed.
    for path in sorted(m.out.glob("[0-9]*.png")):
        if path.name not in used:
            remaining.append(path)
            used.add(path.name)
    if not remaining:
        return None
    opening = (
        "The argument above used the boards that carried it. These are the rest, in "
        "the order a full read would take them — how each side built possession, "
        "where it tried to progress, what it did in the final third and what it did "
        "without the ball — each with the reading that belongs to it."
    )
    return Section("The rest of the evidence", [opening], remaining, gallery=True)


# --------------------------------------------------------------------------
# Word output
# --------------------------------------------------------------------------


def _written(paragraph, text, *, bold=False, italic=False, size=None, colour=None):
    """Add one run, cleaned.

    Every sentence in the article is placed by this, which makes it the one
    place a fault common to a dozen writers can be stopped. See prose_hygiene.
    """
    run = paragraph.add_run(_clean(text))
    run.bold = bold
    run.italic = italic
    if size is not None:
        run.font.size = size
    if colour is not None:
        run.font.color.rgb = colour
    return run


def render_docx(article: Article, path: Path | str, home: str = "", away: str = "") -> Path:
    """Write the article as a .docx built for pasting straight into Substack.

    Real Heading 1/2 styles, because that is what an editor's paste reads;
    images at a fixed measure with a caption under each; no tables, which
    Substack breaks.
    """
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    path = Path(path)
    document = Document()

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(10)
    normal.paragraph_format.line_spacing = 1.25
    for name in ("Title", "Heading 1", "Heading 2"):
        document.styles[name].font.name = "Calibri"
        document.styles[name].font.color.rgb = RGBColor(0x17, 0x2C, 0x36)
        document.styles[name].paragraph_format.keep_with_next = True
    document.styles["Title"].font.size = Pt(25)
    document.styles["Heading 2"].font.size = Pt(16)
    section = document.sections[0]
    section.left_margin = section.right_margin = Inches(0.9)
    section.header.paragraphs[0].add_run("MOSTAFA SAAD  /  MATCH STUDY").font.color.rgb = RGBColor(
        0x13, 0x7F, 0x82
    )
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    page_field = OxmlElement("w:fldSimple")
    page_field.set(qn("w:instr"), "PAGE")
    section.footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    section.footer.paragraphs[0]._p.append(page_field)

    if article.cover is not None and Path(article.cover).exists():
        cover = document.add_paragraph()
        cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cover.add_run().add_picture(str(article.cover), width=Inches(6.4))

    strap = document.add_paragraph()
    run = strap.add_run(_clean(article.strap))
    run.font.size = Pt(9)
    run.bold = True
    run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    document.add_paragraph(article.title, style="Title")

    stand = document.add_paragraph()
    stand_run = stand.add_run(_clean(article.standfirst))
    stand_run.italic = True
    stand_run.font.size = Pt(13.5)
    stand_run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    _leadin_re = re.compile(
        r"^(How to read[^:]*:|Tactical context[^:]*:|Phase transition —[^:]*:|"
        r"Next visual —[^:]*:|Next section —[^:]*:|Position:)\s*(.*)$",
        re.S,
    )

    def _add_left_accent(paragraph, hex_col: str, fill_hex: str | None = None) -> None:
        pPr = paragraph._p.get_or_add_pPr()
        pBdr = OxmlElement("w:pBdr")
        left = OxmlElement("w:left")
        left.set(qn("w:val"), "single")
        left.set(qn("w:sz"), "18")
        left.set(qn("w:space"), "8")
        left.set(qn("w:color"), hex_col)
        pBdr.append(left)
        pPr.append(pBdr)
        if fill_hex:
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), fill_hex)
            pPr.append(shd)

    for section in article.sections:
        document.add_heading(section.heading, level=2)
        for paragraph in section.paragraphs:
            from football_analysis.prose.prose_hygiene import clean

            cleaned = clean(paragraph)
            m = _leadin_re.match(cleaned)
            if m:
                lead, body_txt = m.group(1), m.group(2)
                p_obj = document.add_paragraph()
                if lead.startswith("How to read"):
                    col, fill = RGBColor(0x1D, 0x4E, 0xD8), "EFF6FF"
                    _add_left_accent(p_obj, "1D4ED8", fill)
                elif lead.startswith("Tactical context"):
                    col, fill = RGBColor(0xC8, 0x10, 0x2E), "FFF5F5"
                    _add_left_accent(p_obj, "C8102E", fill)
                elif lead.startswith("Phase transition"):
                    col, fill = RGBColor(0xB4, 0x53, 0x09), "FFFBEB"
                    _add_left_accent(p_obj, "D97706", fill)
                elif lead.startswith("Position"):
                    col, fill = RGBColor(0xC8, 0x10, 0x2E), "FEF2F2"
                    _add_left_accent(p_obj, "C8102E", fill)
                else:
                    col = RGBColor(0xC8, 0x10, 0x2E)
                _written(p_obj, lead + " ", bold=True, colour=col)
                _written(
                    p_obj,
                    body_txt,
                    bold=lead.startswith("Position"),
                    colour=RGBColor(0x1F, 0x29, 0x37),
                )
            else:
                document.add_paragraph(cleaned)
        if section.pull_quote:
            quote = document.add_paragraph()
            quote.paragraph_format.left_indent = Inches(0.35)
            quote_run = quote.add_run(_clean(section.pull_quote))
            quote_run.bold = True
            quote_run.font.size = Pt(13)
        for visual in section.visuals:
            holder = document.add_paragraph()
            holder.alignment = WD_ALIGN_PARAGRAPH.CENTER
            holder.paragraph_format.keep_with_next = True
            holder.add_run().add_picture(str(visual), width=Inches(6.2))
            # A figure's title is a heading, not a footnote. At 9pt grey
            # italic under a full-width picture it read as an afterthought and
            # nothing in the flow told a reader where one figure ended and the
            # next began.
            caption = document.add_paragraph()
            caption.paragraph_format.space_before = Pt(10)
            caption.paragraph_format.keep_with_next = True
            from football_analysis.prose.match_editorial import commentary_title

            caption_run = caption.add_run(_clean(commentary_title(visual, article.context or {})))
            caption_run.bold = True
            caption_run.font.size = Pt(11.5)
            caption_run.font.color.rgb = RGBColor(0x17, 0x2C, 0x36)
            # In the appendix a caption alone is a label. Each board gets the
            # reading the report writes under it, from the same source, so the
            # two documents cannot say different things about the same picture.
            note = _analysis(visual, article.context) if section.notes else None
            if note:
                body = document.add_paragraph()
                body_run = body.add_run(_clean(note))
                body_run.font.size = Pt(10.5)
                body_run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    footer = document.add_paragraph()
    footer_run = footer.add_run(
        _clean(
            "All figures derived from match event data. Visuals generated with "
            "an open-source pipeline."
        )
    )
    footer_run.italic = True
    footer_run.font.size = Pt(9)
    footer_run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))
    return path


# --------------------------------------------------------------------------
# PDF output
# --------------------------------------------------------------------------


def _pdf_fonts() -> tuple[str, str, str, str]:
    """Calibri where Windows has it, as the Word copy uses; DejaVu otherwise.

    Both carry the accents player names need (Ødegaard, Zaïre-Emery,
    Kvaratskhelia's transliterations), which the PDF base-14 fonts do not.
    """
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    names = ("ArticleSans", "ArticleSans-Bold", "ArticleSans-Italic", "ArticleSans-BoldItalic")
    if names[0] in pdfmetrics.getRegisteredFontNames():
        return names
    windows = Path("C:/Windows/Fonts")
    calibri = [windows / f for f in ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf")]
    if all(p.exists() for p in calibri):
        files = calibri
    else:
        from matplotlib import get_data_path

        root = Path(get_data_path()) / "fonts" / "ttf"
        files = [
            root / f
            for f in (
                "DejaVuSans.ttf",
                "DejaVuSans-Bold.ttf",
                "DejaVuSans-Oblique.ttf",
                "DejaVuSans-BoldOblique.ttf",
            )
        ]
    for name, file in zip(names, files):
        pdfmetrics.registerFont(TTFont(name, str(file)))
    pdfmetrics.registerFontFamily(
        names[0], normal=names[0], bold=names[1], italic=names[2], boldItalic=names[3]
    )
    return names


def _render_pdf_html(article: Article, path: Path, dark: bool) -> Path:
    """Render the article via Chromium HTML->PDF for magazine-grade visual layout."""
    import html as _html
    import shutil
    import tempfile

    import fitz
    from PIL import Image as PILImage
    from playwright.sync_api import sync_playwright

    from football_analysis.prose.match_editorial import commentary_title
    from football_analysis.prose.prose_hygiene import clean

    _leadin_re = re.compile(
        r"^(How to read[^:]*:|Tactical context[^:]*:|Phase transition —[^:]*:|"
        r"Next visual —[^:]*:|Next section —[^:]*:|Position:)\s*(.*)$",
        re.S,
    )
    _strip_prefix_re = re.compile(
        r"^(?:How to read|Tactical context|Phase transition)\s*[—:-]*\s*", re.I
    )

    def _safe_hex(val: object, fallback: str) -> str:
        s = str(val or "").strip()
        return s if re.fullmatch(r"#[0-9a-fA-F]{6}", s) else fallback

    def _para_html(text: str) -> str:
        cleaned = clean(text)
        m = _leadin_re.match(cleaned)
        if not m:
            return f"<p>{_html.escape(cleaned)}</p>"
        lead, body = m.group(1), m.group(2)
        if lead.startswith("Position"):
            return (
                '<blockquote class="pos-box">'
                '<span class="pos-tag">POSITION</span>'
                f"<span>{_html.escape(body)}</span></blockquote>"
            )
        if lead.startswith("Next "):
            return (
                f'<div class="handoff"><span class="tag-handoff">{_html.escape(lead)}</span> '
                f"{_html.escape(body)}</div>"
            )
        short = _strip_prefix_re.sub("", lead.rstrip(":")).strip()
        if lead.startswith("How to read"):
            cls, lbl = "box box-blue", "HOW TO READ"
        elif lead.startswith("Tactical context"):
            cls, lbl = "box box-red", "TACTICAL CONTEXT"
        else:
            cls, lbl = "box box-gold", "PHASE TRANSITION"
        kicker = f"{lbl} · {short}" if short else lbl
        return (
            f'<div class="{cls}">'
            f'<div class="box-kicker">{_html.escape(kicker)}</div>'
            f'<div class="box-body">{_html.escape(body)}</div>'
            "</div>"
        )

    ctx = article.context or {}
    home_col = _safe_hex(ctx.get("home_color"), "#3B82F6" if dark else "#1D4ED8")
    away_col = _safe_hex(ctx.get("away_color"), "#EF3B2D" if dark else "#C8102E")
    bg_rgb = (6, 7, 17) if dark else (255, 255, 255)

    with tempfile.TemporaryDirectory() as scratch:
        scratch_dir = Path(scratch)
        img_counter = [0]

        def _img_uri(file: Path, max_px: int = 1500, quality: int = 90) -> str:
            img_counter[0] += 1
            out_jpg = scratch_dir / f"v_{img_counter[0]:03d}.jpg"
            with PILImage.open(file) as im:
                w, h = im.size
                if max(w, h) > max_px:
                    sc = max_px / float(max(w, h))
                    im = im.resize(
                        (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                        PILImage.Resampling.LANCZOS,
                    )
                if im.mode in ("RGBA", "LA", "P"):
                    rgba = im.convert("RGBA")
                    canvas_im = PILImage.new("RGB", rgba.size, bg_rgb)
                    canvas_im.paste(rgba, mask=rgba.split()[3])
                    canvas_im.save(out_jpg, "JPEG", quality=quality, optimize=True)
                else:
                    im.convert("RGB").save(out_jpg, "JPEG", quality=quality, optimize=True)
            return out_jpg.as_uri()

        cover_html = ""
        has_cover = article.cover is not None and Path(article.cover).exists()
        if has_cover:
            c_uri = _img_uri(Path(article.cover), max_px=1850, quality=93)
            cover_html = f'<div class="cover-page"><img src="{c_uri}" alt="Cover"></div>'

        kpi_html = ""
        if ctx.get("home_xG") is not None and ctx.get("away_xG") is not None:
            hg, ag = int(ctx.get("home_goals", 0)), int(ctx.get("away_goals", 0))
            hxg, axg = float(ctx.get("home_xG", 0.0)), float(ctx.get("away_xG", 0.0))
            hp = float(ctx.get("home_possession_share", 50.0))
            ap = float(ctx.get("away_possession_share", 50.0))
            hft = float(ctx.get("home_field_tilt", 50.0))
            aft = float(ctx.get("away_field_tilt", 50.0))
            hbe = int(round(float(ctx.get("home_box_entries", 0))))
            abe = int(round(float(ctx.get("away_box_entries", 0))))
            kpi_html = (
                '<div class="team-legend">'
                f'<span><i class="dot" style="background:{home_col}"></i>{_html.escape(article.home)}</span>'
                '<span class="vs-sep">vs</span>'
                f'<span>{_html.escape(article.away)}<i class="dot" style="background:{away_col}"></i></span>'
                "</div>"
                '<div class="kpi-grid">'
                f'<div class="kpi k-gold"><b>{hg} — {ag}</b><span>SCORE</span></div>'
                f'<div class="kpi k-red"><b>{hxg:.2f} — {axg:.2f}</b><span>EXPECTED GOALS</span></div>'
                f'<div class="kpi k-blue"><b>{hp:.0f}% — {ap:.0f}%</b><span>POSSESSION</span></div>'
                f'<div class="kpi k-gold"><b>{hft:.0f}% — {aft:.0f}%</b><span>FIELD TILT</span></div>'
                f'<div class="kpi k-red"><b>{hbe} — {abe}</b><span>BOX ACCESS</span></div>'
                "</div>"
            )

        toc_rows = "".join(
            f'<div class="toc-row"><span class="toc-idx">{idx:02d}</span>'
            f'<span class="toc-title">{_html.escape(clean(sec.heading))}</span></div>'
            for idx, sec in enumerate(article.sections, start=1)
        )

        body_blocks = [
            '<div class="hero-strip">'
            f'<div class="hero-kicker">{_html.escape(clean(article.strap)).upper()}</div>'
            f'<div class="hero-title">{_html.escape(clean(article.title))}</div>'
            f'<div class="hero-stand">{_html.escape(clean(article.standfirst))}</div>'
            f"{kpi_html}"
            "</div>",
            f'<div class="toc-box"><div class="toc-hdr">MATCH STUDY ROADMAP</div><div class="toc-grid">{toc_rows}</div></div>',
        ]

        fig_no = 0
        for sec_idx, section in enumerate(article.sections, start=1):
            cls = "chapter gallery-chapter" if section.gallery else "chapter"
            body_blocks.append(f'<section class="{cls}">')
            body_blocks.append(
                f'<h2><span class="sec-num">{sec_idx:02d}</span> '
                f"{_html.escape(clean(section.heading))}</h2>"
            )
            for paragraph in section.paragraphs:
                body_blocks.append(_para_html(paragraph))
            if section.pull_quote:
                body_blocks.append(
                    f'<div class="pull-quote">{_html.escape(clean(section.pull_quote))}</div>'
                )
            for visual in section.visuals:
                vpath = Path(visual)
                if not vpath.exists():
                    continue
                fig_no += 1
                v_uri = _img_uri(vpath, max_px=1500, quality=90)
                cap = clean(commentary_title(vpath, ctx))
                note = _analysis(vpath, ctx) if section.notes else ""
                note_html = (
                    f'<div class="takeaway"><strong>Reading:</strong> {_html.escape(clean(note))}</div>'
                    if note
                    else ""
                )
                body_blocks.append(
                    '<figure class="fig-card">'
                    f'<img src="{v_uri}" alt="{_html.escape(cap)}">'
                    f'<figcaption><span class="fig-num">Figure {fig_no} ·</span> {_html.escape(cap)}</figcaption>'
                    f"{note_html}"
                    "</figure>"
                )
            body_blocks.append("</section>")

        body_blocks.append(
            '<div class="end-note">All figures derived from match event data. '
            "Visuals generated with an open-source tactical analysis pipeline.</div>"
        )

        if dark:
            css_vars = f"""
            --bg: #060711; --ink: #FFFFFF; --text: #DCE2F2; --muted: #8E98B5;
            --hdr-bdr: #1C223A; --card: #0B0D1B; --card-bdr: #232944;
            --hero-bg: linear-gradient(135deg, #170B14 0%, #0D1226 60%, #090D1C 100%);
            --kpi-bg: rgba(7, 9, 19, 0.88); --toc-bg: #0B0E1D; --toc-row: #0F1428;
            --blue-bg: #0B142B; --blue-bdr: #2B7CE9; --blue-k: #63A8FF;
            --red-bg: #170B15; --red-bdr: #EF3B2D; --red-k: #FF7166;
            --gold-bg: #161209; --gold-bdr: #F5B731; --gold-k: #F5B731;
            --ho-bg: #0D1122; --ho-bdr: #2E385C; --ho-tag: #F5B731;
            --tk-bg: #10162B; --tk-txt: #E8EEFA; --pos-bg: linear-gradient(90deg, #1D0B14 0%, #101428 100%);
            --pos-bdr: #471F31; --accent: #EF3B2D; --gold: #F5B731; --sec-ink: #060711;
            --pq-bg: #0E1326; --pq-bdr: #2D385C; --home: {home_col}; --away: {away_col};
            """
        else:
            css_vars = f"""
            --bg: #FFFFFF; --ink: #0F172A; --text: #1E293B; --muted: #64748B;
            --hdr-bdr: #E2E8F0; --card: #F8FAFC; --card-bdr: #CBD5E1;
            --hero-bg: linear-gradient(135deg, #FFF5F5 0%, #F8FAFC 60%, #EFF6FF 100%);
            --kpi-bg: #FFFFFF; --toc-bg: #F8FAFC; --toc-row: #FFFFFF;
            --blue-bg: #EFF6FF; --blue-bdr: #1D4ED8; --blue-k: #1D4ED8;
            --red-bg: #FFF1F2; --red-bdr: #C8102E; --red-k: #C8102E;
            --gold-bg: #FFFBEB; --gold-bdr: #D97706; --gold-k: #B45309;
            --ho-bg: #F8FAFC; --ho-bdr: #CBD5E1; --ho-tag: #C8102E;
            --tk-bg: #F1F5F9; --tk-txt: #1E293B; --pos-bg: linear-gradient(90deg, #FFF1F2 0%, #F8FAFC 100%);
            --pos-bdr: #FECDD3; --accent: #C8102E; --gold: #B45309; --sec-ink: #FFFFFF;
            --pq-bg: #F8FAFC; --pq-bdr: #CBD5E1; --home: {home_col}; --away: {away_col};
            """

        match_label = f"{article.home} vs {article.away}".upper()
        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html.escape(clean(article.title))}</title>
<style>
  :root {{ {css_vars} }}
  @page {{ size: A4 portrait; margin: 0; }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 9.8pt; line-height: 1.50;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .cover-page {{
    width: 210mm; height: 297mm; margin: 0; padding: 0; overflow: hidden;
    page-break-after: always; break-after: page; background: var(--bg);
  }}
  .cover-page img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}

  table.layout {{ width: 100%; border-collapse: collapse; background: var(--bg); table-layout: fixed; }}
  thead.rep-hdr {{ display: table-header-group; }}
  tfoot.rep-ftr {{ display: table-footer-group; }}
  .hdr-spacer {{ height: 12mm; padding: 3.5mm 12mm 2mm; vertical-align: bottom; background: var(--bg); }}
  .hdr-bar {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 7.4pt; letter-spacing: 0.08em; color: var(--muted);
    border-bottom: 1.5px solid var(--hdr-bdr); padding-bottom: 3px;
  }}
  .hdr-bar b {{ color: var(--gold); }}
  .ftr-spacer {{ height: 11.5mm; padding: 2mm 12mm 3.5mm; vertical-align: top; background: var(--bg); }}
  .ftr-bar {{
    font-size: 7.3pt; color: var(--muted); border-top: 1px solid var(--hdr-bdr); padding-top: 2.5px;
  }}
  td.main-cell {{ padding: 2.5mm 12mm 2mm; background: var(--bg); vertical-align: top; }}

  .hero-strip {{
    background: var(--hero-bg); border: 1px solid var(--card-bdr);
    border-top: 3.5px solid var(--accent); border-radius: 10px;
    padding: 13px 16px; margin-bottom: 11px; break-inside: avoid;
  }}
  .hero-kicker {{ font-size: 7.8pt; font-weight: 800; letter-spacing: 0.14em; color: var(--gold); margin-bottom: 5px; }}
  .hero-title {{ font-size: 16pt; font-weight: 850; color: var(--ink); line-height: 1.24; margin-bottom: 7px; }}
  .hero-stand {{ font-size: 9.6pt; font-style: italic; color: var(--text); line-height: 1.44; margin-bottom: 10px; }}
  .team-legend {{
    display: flex; justify-content: center; align-items: center; gap: 10px;
    font-size: 8.2pt; font-weight: 800; letter-spacing: 0.06em; color: var(--ink);
    text-transform: uppercase; margin-bottom: 7px;
  }}
  .team-legend .dot {{
    display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin: 0 5px; vertical-align: middle;
  }}
  .team-legend .vs-sep {{ color: var(--muted); font-weight: 600; font-size: 7.5pt; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 7px; }}
  .kpi {{
    background: var(--kpi-bg); border: 1px solid var(--card-bdr);
    border-top: 2.5px solid var(--accent); border-radius: 7px;
    padding: 7px 6px; text-align: center;
  }}
  .kpi.k-gold {{ border-top-color: var(--gold); }}
  .kpi.k-blue {{ border-top-color: var(--blue-bdr); }}
  .kpi b {{ display: block; font-size: 11pt; color: var(--ink); font-weight: 900; }}
  .kpi span {{ display: block; font-size: 6.7pt; letter-spacing: 0.06em; color: var(--muted); margin-top: 2px; font-weight: 700; }}

  .toc-box {{
    background: var(--toc-bg); border: 1px solid var(--card-bdr); border-radius: 8px;
    padding: 9px 11px; margin-bottom: 12px; break-inside: avoid;
  }}
  .toc-hdr {{ font-size: 7.4pt; font-weight: 850; letter-spacing: 0.14em; color: var(--gold); margin-bottom: 6px; }}
  .toc-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px 10px; }}
  .toc-row {{
    background: var(--toc-row); border: 1px solid var(--card-bdr); border-radius: 5px;
    padding: 4.5px 8px; display: flex; align-items: center; gap: 7px; font-size: 8.3pt;
  }}
  .toc-idx {{
    font-size: 7.2pt; font-weight: 900; color: var(--sec-ink); background: var(--gold);
    padding: 1px 5px; border-radius: 3px; min-width: 21px; text-align: center;
  }}
  .toc-title {{ color: var(--ink); font-weight: 650; }}

  .chapter {{ margin-bottom: 10px; }}
  .gallery-chapter {{ page-break-before: always; break-before: page; }}
  h2 {{
    font-size: 13.8pt; font-weight: 850; color: var(--ink);
    margin: 15px 0 8px; padding: 4px 0 6px;
    border-bottom: 2px solid var(--accent);
    display: flex; align-items: center; gap: 8px;
    break-after: avoid; page-break-after: avoid;
  }}
  .sec-num {{
    display: inline-block; font-size: 8pt; font-weight: 900; letter-spacing: 0.08em;
    color: var(--sec-ink); background: var(--gold); padding: 2px 7px; border-radius: 4px;
  }}
  p {{ margin: 0 0 7px; color: var(--text); }}

  .box {{
    border-radius: 7px; padding: 8px 11px; margin: 7px 0 8px;
    border: 1px solid var(--card-bdr); border-left-width: 4px;
    break-inside: avoid; page-break-inside: avoid;
  }}
  .box-blue {{ background: var(--blue-bg); border-left-color: var(--blue-bdr); }}
  .box-red {{ background: var(--red-bg); border-left-color: var(--red-bdr); }}
  .box-gold {{ background: var(--gold-bg); border-left-color: var(--gold-bdr); }}
  .box-kicker {{
    font-size: 7.5pt; font-weight: 850; letter-spacing: 0.08em;
    margin-bottom: 2.5px; text-transform: uppercase;
  }}
  .box-blue .box-kicker {{ color: var(--blue-k); }}
  .box-red .box-kicker {{ color: var(--red-k); }}
  .box-gold .box-kicker {{ color: var(--gold-k); }}
  .box-body {{ font-size: 9.1pt; color: var(--text); line-height: 1.44; }}

  .handoff {{
    background: var(--ho-bg); border: 1px dashed var(--ho-bdr); border-radius: 6px;
    padding: 6.5px 10px; margin: 7px 0 9px; font-size: 8.9pt; color: var(--text);
    break-inside: avoid;
  }}
  .tag-handoff {{ color: var(--ho-tag); font-weight: 800; }}

  .pull-quote {{
    background: var(--pq-bg); border-top: 2px solid var(--gold); border-bottom: 2px solid var(--accent);
    border-radius: 6px; padding: 8px 14px; margin: 9px 0; text-align: center;
    font-size: 10.6pt; font-weight: 800; color: var(--ink); letter-spacing: 0.01em;
    break-inside: avoid;
  }}

  .pos-box {{
    background: var(--pos-bg); border: 1px solid var(--pos-bdr);
    border-left: 4px solid var(--accent); border-radius: 7px;
    padding: 9px 12px; margin: 8px 0 11px; font-size: 9.5pt; font-weight: 700;
    color: var(--ink); break-inside: avoid; page-break-inside: avoid;
  }}
  .pos-tag {{
    display: inline-block; font-size: 7.2pt; font-weight: 900; letter-spacing: 0.1em;
    color: #FFFFFF; background: var(--accent); padding: 2px 6.5px;
    border-radius: 4px; margin-right: 7px; vertical-align: middle;
  }}

  .fig-card {{
    background: var(--card); border: 1px solid var(--card-bdr); border-radius: 8px;
    padding: 7px; margin: 7px 0 10px; break-inside: avoid; page-break-inside: avoid;
  }}
  .fig-card img {{
    width: 100%; height: auto; max-height: 112mm; object-fit: contain;
    display: block; margin: 0 auto; border-radius: 5px;
  }}
  .fig-card figcaption {{ font-size: 8.3pt; color: var(--muted); margin: 5.5px 4px 2px; font-weight: 600; }}
  .fig-num {{ color: var(--gold); font-weight: 850; }}
  .takeaway {{
    background: var(--tk-bg); border-left: 3px solid var(--blue-bdr); border-radius: 5px;
    padding: 5.5px 9px; margin-top: 5px; font-size: 8.6pt; color: var(--tk-txt); line-height: 1.42;
  }}
  .takeaway strong {{ color: var(--blue-k); }}

  .end-note {{
    margin-top: 12px; padding-top: 8px; border-top: 1px solid var(--hdr-bdr);
    font-size: 8pt; font-style: italic; color: var(--muted); text-align: center;
  }}
</style>
</head>
<body>
{cover_html}
<table class="layout">
  <thead class="rep-hdr">
    <tr><td class="hdr-spacer"><div class="hdr-bar">
      <span>MOSTAFA SAAD · MATCH STUDY</span>
      <b>{_html.escape(match_label)}</b>
    </div></td></tr>
  </thead>
  <tfoot class="rep-ftr">
    <tr><td class="ftr-spacer"><div class="ftr-bar">{_html.escape(clean(article.strap))}</div></td></tr>
  </tfoot>
  <tbody>
    <tr><td class="main-cell">{"".join(body_blocks)}</td></tr>
  </tbody>
</table>
</body>
</html>"""

        tmp_html = scratch_dir / "match_study.html"
        tmp_html.write_text(html_doc, encoding="utf-8")
        raw_pdf = scratch_dir / "raw.pdf"

        with sync_playwright() as p:
            exe = next(
                (
                    c
                    for c in (
                        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    )
                    if Path(c).exists()
                ),
                None,
            )
            browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
            try:
                pg = browser.new_page()
                pg.goto(tmp_html.as_uri(), wait_until="load")
                pg.pdf(
                    path=str(raw_pdf),
                    format="A4",
                    print_background=True,
                    display_header_footer=False,
                    margin={"top": "0mm", "bottom": "0mm", "left": "0mm", "right": "0mm"},
                )
            finally:
                browser.close()

        doc = fitz.open(str(raw_pdf))
        total = len(doc)
        start_idx = 1 if has_cover else 0
        num_col = (0.96, 0.72, 0.19) if dark else (0.39, 0.45, 0.55)
        for idx in range(start_idx, total):
            pg_obj = doc[idx]
            rect = pg_obj.rect
            box = fitz.Rect(rect.width - 150, rect.height - 28, rect.width - 34, rect.height - 11)
            pg_obj.insert_textbox(
                box,
                f"Page {idx + 1} / {total}",
                fontsize=7.3,
                fontname="helv",
                color=num_col,
                align=fitz.TEXT_ALIGN_RIGHT,
            )
        staged = scratch_dir / "stamped.pdf"
        doc.save(str(staged), garbage=4, deflate=True)
        doc.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged, path)
    return path


def render_pdf(article: Article, path: Path | str) -> Path:
    """Write the article as the package's PDF: magazine-grade Chromium HTML->PDF with ReportLab fallback."""
    import os
    import shutil
    import tempfile
    from xml.sax.saxutils import escape

    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image,
        KeepTogether,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    from football_analysis.prose.match_editorial import commentary_title
    from football_analysis.prose.prose_hygiene import clean

    path = Path(path)
    theme = os.environ.get("MATCH_ANALYSIS_THEME", "dark").strip().lower()
    dark = theme != "light"
    if os.environ.get("MATCH_ANALYSIS_PDF_ENGINE", "html").strip().lower() != "reportlab":
        try:
            return _render_pdf_html(article, path, dark)
        except Exception:
            pass

    regular, bold, italic, _bold_italic = _pdf_fonts()
    # ReportLab fallback keeps AMOLED navy/black or editorial white when Chromium is unavailable.
    if dark:
        page_hex = "#050711" if theme not in {"black", "amoled", "glow"} else "#000000"
        page = HexColor(page_hex)
        ink = HexColor("#FFFFFF")
        body_ink = HexColor("#D8DFEE")
        text_ink = HexColor("#EAEFF8")
        grey = HexColor("#94A3B8")
        teal = HexColor("#2BB5A3")
        crimson = HexColor("#EF3B2D")
        cobalt = HexColor("#4A9EFF")
        gold = HexColor("#F5B731")
        h2_bg, h2_bdr = HexColor("#0E1326"), crimson
        blue_bg, blue_bdr = HexColor("#0C1630"), cobalt
        red_bg, red_bdr = HexColor("#190C16"), crimson
        gold_bg, gold_bdr = HexColor("#181308"), gold
        next_bg, next_bdr = HexColor("#0E1222"), HexColor("#2B3454")
        note_bg, note_bdr = HexColor("#0B0F1E"), HexColor("#232B45")
        kpi_bg, kpi_bdr = HexColor("#0D1122"), HexColor("#263050")
    else:
        page = HexColor("#FFFFFF")
        ink = HexColor("#111827")
        body_ink = HexColor("#334155")
        text_ink = HexColor("#1F2937")
        grey = HexColor("#64748B")
        teal = HexColor("#0F766E")
        crimson = HexColor("#C8102E")
        cobalt = HexColor("#1D4ED8")
        gold = HexColor("#B45309")
        h2_bg, h2_bdr = HexColor("#F1F5F9"), crimson
        blue_bg, blue_bdr = HexColor("#EFF6FF"), cobalt
        red_bg, red_bdr = HexColor("#FFF1F2"), crimson
        gold_bg, gold_bdr = HexColor("#FFFBEB"), HexColor("#D97706")
        next_bg, next_bdr = HexColor("#F8FAFC"), HexColor("#CBD5E1")
        note_bg, note_bdr = HexColor("#F8FAFC"), HexColor("#E2E8F0")
        kpi_bg, kpi_bdr = HexColor("#F8FAFC"), HexColor("#CBD5E1")

    style = {
        "strap": ParagraphStyle(
            "strap", fontName=bold, fontSize=8.5, leading=11, textColor=gold, spaceAfter=4
        ),
        "title": ParagraphStyle(
            "title", fontName=bold, fontSize=22, leading=27, textColor=ink, spaceAfter=8
        ),
        "stand": ParagraphStyle(
            "stand", fontName=italic, fontSize=12.5, leading=17, textColor=body_ink, spaceAfter=12
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName=bold,
            fontSize=14.5,
            leading=19,
            textColor=ink,
            backColor=h2_bg,
            borderColor=h2_bdr,
            borderWidth=1.0,
            borderPadding=(6, 10, 6, 10),
            borderRadius=4,
            spaceBefore=14,
            spaceAfter=9,
            keepWithNext=1,
        ),
        "body": ParagraphStyle(
            "body", fontName=regular, fontSize=10.5, leading=14.2, spaceAfter=8, textColor=text_ink
        ),
        "card_blue": ParagraphStyle(
            "card_blue",
            fontName=regular,
            fontSize=10.0,
            leading=13.8,
            textColor=text_ink,
            backColor=blue_bg,
            borderColor=blue_bdr,
            borderWidth=0.9,
            borderPadding=(7, 10, 7, 10),
            borderRadius=4,
            spaceAfter=9,
        ),
        "card_red": ParagraphStyle(
            "card_red",
            fontName=regular,
            fontSize=10.0,
            leading=13.8,
            textColor=text_ink,
            backColor=red_bg,
            borderColor=red_bdr,
            borderWidth=0.9,
            borderPadding=(7, 10, 7, 10),
            borderRadius=4,
            spaceAfter=9,
        ),
        "card_gold": ParagraphStyle(
            "card_gold",
            fontName=regular,
            fontSize=10.0,
            leading=13.8,
            textColor=text_ink,
            backColor=gold_bg,
            borderColor=gold_bdr,
            borderWidth=0.9,
            borderPadding=(7, 10, 7, 10),
            borderRadius=4,
            spaceAfter=9,
        ),
        "card_next": ParagraphStyle(
            "card_next",
            fontName=regular,
            fontSize=9.8,
            leading=13.5,
            textColor=body_ink,
            backColor=next_bg,
            borderColor=next_bdr,
            borderWidth=0.75,
            borderPadding=(6, 9, 6, 9),
            borderRadius=4,
            spaceBefore=2,
            spaceAfter=10,
        ),
        "card_pos": ParagraphStyle(
            "card_pos",
            fontName=bold,
            fontSize=10.3,
            leading=14.2,
            textColor=ink,
            backColor=red_bg,
            borderColor=red_bdr,
            borderWidth=1.1,
            borderPadding=(8, 10, 8, 10),
            borderRadius=4,
            spaceBefore=4,
            spaceAfter=10,
        ),
        "quote": ParagraphStyle(
            "quote",
            fontName=bold,
            fontSize=12,
            leading=16,
            leftIndent=0.30 * inch,
            spaceAfter=10,
            textColor=ink,
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName=bold,
            fontSize=10.8,
            leading=14,
            textColor=gold if dark else ink,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "note": ParagraphStyle(
            "note",
            fontName=regular,
            fontSize=9.8,
            leading=13.4,
            textColor=body_ink,
            backColor=note_bg,
            borderColor=note_bdr,
            borderWidth=0.6,
            borderPadding=(6, 9, 6, 9),
            borderRadius=4,
            spaceAfter=11,
        ),
        "footer": ParagraphStyle(
            "footer", fontName=italic, fontSize=8.5, leading=11.5, textColor=grey, spaceBefore=8
        ),
    }

    _leadin_re = re.compile(
        r"^(How to read[^:]*:|Tactical context[^:]*:|Phase transition —[^:]*:|"
        r"Next visual —[^:]*:|Next section —[^:]*:|Position:)\s*(.*)$",
        re.S,
    )

    def para(text: str, key: str) -> Paragraph:
        return Paragraph(escape(clean(text)), style[key])

    def styled_body_para(text: str) -> Paragraph:
        cleaned = clean(text)
        m = _leadin_re.match(cleaned)
        if not m:
            return Paragraph(escape(cleaned), style["body"])
        lead, rest = m.group(1), m.group(2)
        if lead.startswith("How to read"):
            col_hex, st_key = "#4A9EFF" if dark else "#1D4ED8", "card_blue"
        elif lead.startswith("Tactical context"):
            col_hex, st_key = "#FF6B5E" if dark else "#C8102E", "card_red"
        elif lead.startswith("Phase transition"):
            col_hex, st_key = "#F5B731" if dark else "#B45309", "card_gold"
        elif lead.startswith("Position"):
            col_hex, st_key = "#EF3B2D" if dark else "#C8102E", "card_pos"
        else:
            col_hex, st_key = "#F5B731" if dark else "#C8102E", "card_next"
        return Paragraph(
            f'<font color="{col_hex}"><b>{escape(lead)}</b></font> {escape(rest)}',
            style[st_key],
        )

    margin = 0.72 * inch
    frame_w = letter[0] - 2 * margin
    frame_h = letter[1] - 1.75 * inch

    with tempfile.TemporaryDirectory() as scratch:
        scratch_dir = Path(scratch)
        opt_counter = [0]

        def _prepare_image(file: Path, max_px: int = 1600) -> tuple[Path, int, int]:
            from PIL import Image as PILImage

            bg_rgb = (5, 7, 17) if dark else (255, 255, 255)
            with PILImage.open(file) as im:
                w, h = im.size
                if max(w, h) > max_px:
                    scale = max_px / float(max(w, h))
                    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                    im = im.resize((nw, nh), PILImage.Resampling.LANCZOS)
                    w, h = nw, nh
                opt_counter[0] += 1
                jpg_path = scratch_dir / f"img_{opt_counter[0]:03d}.jpg"
                try:
                    if im.mode in ("RGBA", "LA", "P"):
                        rgba = im.convert("RGBA")
                        canvas_im = PILImage.new("RGB", rgba.size, bg_rgb)
                        canvas_im.paste(rgba, mask=rgba.split()[3])
                        canvas_im.save(jpg_path, "JPEG", quality=90, optimize=True)
                    else:
                        im.convert("RGB").save(jpg_path, "JPEG", quality=90, optimize=True)
                    return jpg_path, w, h
                except Exception:
                    return file, w, h

        def picture(file: Path, width_in: float, full_page: bool = False) -> Image:
            src, w, h = _prepare_image(file, max_px=1900 if full_page else 1550)
            if full_page:
                max_w = frame_w
                max_h = letter[1] - 1.96 * inch
                width = max_w
                height = width * h / w
                if height > max_h:
                    height = max_h
                    width = height * w / h
            else:
                width = min(width_in * inch, frame_w)
                height = width * h / w
                if height > frame_h * 0.78:
                    height = frame_h * 0.78
                    width = height * w / h
            return Image(str(src), width=width, height=height)

        has_cover = article.cover is not None and Path(article.cover).exists()
        story = []
        if has_cover:
            story.append(picture(Path(article.cover), frame_w / inch, full_page=True))
            story.append(PageBreak())
        story += [
            para(article.strap, "strap"),
            para(article.title, "title"),
            para(article.standfirst, "stand"),
        ]

        ctx = article.context or {}
        if ctx.get("home_xG") is not None and ctx.get("away_xG") is not None:

            def _kpi_cell(k_lbl: str, val_str: str, accent_hex: str) -> Paragraph:
                return Paragraph(
                    f'<font color="{accent_hex}" size="7.5"><b>{escape(k_lbl)}</b></font><br/>'
                    f'<font color="{"#FFFFFF" if dark else "#111827"}" size="11.5"><b>{escape(val_str)}</b></font>',
                    ParagraphStyle("kcell", alignment=1, leading=14),
                )

            hg, ag = int(ctx.get("home_goals", 0)), int(ctx.get("away_goals", 0))
            hxg, axg = float(ctx.get("home_xG", 0.0)), float(ctx.get("away_xG", 0.0))
            hp = float(ctx.get("home_possession_share", 50.0))
            ap = float(ctx.get("away_possession_share", 50.0))
            hft = float(ctx.get("home_field_tilt", 50.0))
            aft = float(ctx.get("away_field_tilt", 50.0))
            hbe = int(round(float(ctx.get("home_box_entries", 0))))
            abe = int(round(float(ctx.get("away_box_entries", 0))))
            c_gold = "#F5B731" if dark else "#B45309"
            c_red = "#EF3B2D" if dark else "#C8102E"
            c_blue = "#4A9EFF" if dark else "#1D4ED8"
            kpi_tbl = Table(
                [
                    [
                        _kpi_cell("SCORE", f"{hg} — {ag}", c_gold),
                        _kpi_cell("EXPECTED GOALS", f"{hxg:.2f} — {axg:.2f}", c_red),
                        _kpi_cell("POSSESSION", f"{hp:.0f}% — {ap:.0f}%", c_blue),
                        _kpi_cell("FIELD TILT", f"{hft:.0f}% — {aft:.0f}%", c_gold),
                        _kpi_cell("BOX ACCESS", f"{hbe} — {abe}", c_red),
                    ]
                ],
                colWidths=[frame_w / 5.0] * 5,
            )
            kpi_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), kpi_bg),
                        ("BOX", (0, 0), (-1, -1), 0.9, kpi_bdr),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, kpi_bdr),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ]
                )
            )
            story.extend([kpi_tbl, Spacer(1, 10)])

        sec_num = 0
        for section in article.sections:
            sec_num += 1
            badge_hex = "#F5B731" if dark else "#C8102E"
            story.append(
                Paragraph(
                    f'<font color="{badge_hex}"><b>{sec_num:02d} · </b></font>{escape(clean(section.heading))}',
                    style["h2"],
                )
            )
            for paragraph in section.paragraphs:
                story.append(styled_body_para(paragraph))
            if section.pull_quote:
                story.append(para(section.pull_quote, "quote"))
            for visual in section.visuals:
                # Keep the chart and its reading cleanly paired on the same editorial page.
                title = escape(clean(commentary_title(visual, article.context or {})))
                block = [picture(Path(visual), 6.7), Paragraph(title, style["caption"])]
                note = _analysis(visual, article.context) if section.notes else None
                if note:
                    block.append(para(note, "note"))
                story.append(KeepTogether(block[:2]))
                story.extend(block[2:])

        story.append(
            para(
                "All figures derived from match event data. Visuals generated with an "
                "open-source pipeline.",
                "footer",
            )
        )

        def _draw_chrome(canvas, doc):
            canvas.saveState()
            canvas.setFillColor(page)
            canvas.rect(0, 0, letter[0], letter[1], stroke=0, fill=1)
            canvas.setStrokeColor(crimson)
            canvas.setLineWidth(1.2)
            canvas.line(
                margin, letter[1] - 0.65 * inch, letter[0] - margin, letter[1] - 0.65 * inch
            )
            canvas.setFont(bold, 8.5)
            canvas.setFillColor(teal)
            canvas.drawString(margin, letter[1] - 0.54 * inch, "MOSTAFA SAAD  ·  MATCH STUDY")
            canvas.setFillColor(gold)
            canvas.drawRightString(letter[0] - margin, letter[1] - 0.54 * inch, f"PAGE {doc.page}")
            canvas.setFont(regular, 8)
            canvas.setFillColor(grey)
            canvas.drawString(margin, 0.48 * inch, clean(article.strap))
            canvas.restoreState()

        def _first_chrome(canvas, doc):
            if has_cover:
                canvas.saveState()
                canvas.setFillColor(page)
                canvas.rect(0, 0, letter[0], letter[1], stroke=0, fill=1)
                canvas.restoreState()
            else:
                _draw_chrome(canvas, doc)

        staged = scratch_dir / "article_body.pdf"
        SimpleDocTemplate(
            str(staged),
            pagesize=letter,
            leftMargin=margin,
            rightMargin=margin,
            topMargin=0.82 * inch,
            bottomMargin=0.82 * inch,
            title=clean(article.title),
            author="Mostafa Saad",
        ).build(story, onFirstPage=_first_chrome, onLaterPages=_draw_chrome)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged, path)
    return path


# What each board actually shows. Every visual the package produces has an
# entry: the fallback turned a filename into title case, so thirty-six of the
# fifty-three carried "Xt Map Arsenal" where a caption belonged.
#
# Keys are matched against the filename stem, longest first, and {team} is
# filled from the side named in it.
_CAPTIONS = {
    "xg_flow": "Cumulative expected goals. Each step is a chance; the flat stretches are possession that never became one.",
    "goals_breakdown": "Every goal with the pass that made it and the minute it arrived.",
    "goal_origins": "Each goal traced back to the moment its possession began.",
    "win_probability": "How the likely result moved as chances arrived.",
    "xt_per_minute": "Threat added minute by minute, both sides on one axis.",
    "match_momentum": "Expected-goal difference in five-minute windows.",
    "sequence_types": "How each side's danger was built: sustained possession, transition, or a restart.",
    "game_state_splits": "Output by scoreline state — leading, level, and chasing.",
    "pitch_control": "Distance-decayed influence: who held which space.",
    "dominating_zones": "How many more touches the side ahead had in each zone.",
    "post_match_advanced_dashboard": "The match in thirty-two indicators.",
    "shot_map": "{team}'s shots, sized by chance quality.",
    "goalkeeper_saves": "What each goalkeeper had to deal with, on the goal frame.",
    "set_pieces": "What the restarts produced for each side.",
    "pass_network_{half}": "{team}'s passing network, {half_word}. Node size is touches; line weight is passes between the pair.",
    "average_positions_{half}": "{team}'s average positions, {half_word}.",
    "pass_network": "{team}'s passing network. Node size is touches; line weight is passes between the pair.",
    "average_positions": "{team}'s average positions.",
    "pass_map": "Every pass {team} attempted, completed and not.",
    "pass_targets": "Where {team} aimed its passes — the density of intended receivers.",
    "xt_map": "Where {team}'s possession added threat.",
    "progressive": "{team}'s passes that moved play meaningfully forward.",
    "playing_through": "{team}'s passes that broke a defensive line.",
    "zone14": "{team} in zone 14 and the five vertical lanes.",
    "unlocking": "{team}'s receptions in the pocket ahead of the defensive line.",
    "box_entries": "How {team} entered the penalty area.",
    "crosses": "{team}'s delivery from wide, completed and not.",
    "defensive_activity": "Where {team} did its defensive work.",
    "defensive_shape": "The shape each side held out of possession.",
    "high_regains": "{team}'s regains in the opponent's territory.",
    "ppda_pressing": "Opponent passes allowed per defensive action. Lower presses harder.",
    "press_triggers": "What the opponent was doing when the ball was won high.",
    "ball_losses": "Where {team} gave the ball away, and which losses were punished.",
    "transition_outcomes": "What broken play produced for each side.",
    "player_sequence_leaders": "Involvement in valuable attacking sequences.",
    "action_value": "Every action priced in goals.",
    "creation_corridors": "Completed passes into Zone 14, left and right half-spaces, cutbacks and through-balls.",
    "shot_zones_map": "Non-penalty shots split across the 6-yard box, 18-yard box and outside, tagged by finish type.",
    "high_turnovers_errors": "Attacking-third turnovers forced linked to shots alongside opposition defensive errors.",
    "pressing_timeline": "Rolling fifteen-minute pressing intensity (PPDA) across the ninety minutes.",
    "control_and_points": "Simulated match outcome odds, expected points and field control shares.",
}

_HALF_WORDS = {"1h": "first half", "2h": "second half"}


def _analysis(path, context) -> str:
    """The report's own reading of one visual, or "" if it has none."""
    if not context:
        return ""
    try:
        from football_analysis.reports.tactical_pdf_report import visual_explanation

        return (visual_explanation(Path(path), context) or "").strip()
    except Exception:
        return ""


def _caption(path, home: str = "", away: str = "") -> str:
    """The caption for one visual, with its team and half filled in.

    ``home`` and ``away`` are needed because the filename carries a slug —
    "man_city" — and a caption should say "Man City".
    """
    stem = Path(path).stem
    lowered = stem.lower()

    if "player_radars" in str(path):
        return f"{Path(path).stem.replace('_', ' ')} — one match, percentiles against every player on the pitch."

    half = next((h for h in ("1h", "2h") if lowered.endswith(h)), "")

    # Match the slug as the trailing token, longest first. A substring search
    # gave "milan" the boards belonging to "inter_milan", and a side called
    # Cross every board whose name contains "crosses".
    body = lowered[: -(len(half) + 1)] if half else lowered
    team = ""
    for name in sorted((home, away), key=lambda n: len(_slug(n or "")), reverse=True):
        slug = _slug(name or "")
        if name and slug and (body == slug or body.endswith("_" + slug)):
            team = name
            break

    # Longest key first, so "pass_network_{half}" wins over "pass_network".
    # The half is tested separately from the prefix: the filename puts the team
    # slug between them ("05b_pass_network_arsenal_2h"), so a single contiguous
    # probe never matched and every half-specific caption fell through.
    for key in sorted(_CAPTIONS, key=len, reverse=True):
        if "{half}" in key:
            if not half:
                continue
            probe = key.replace("_{half}", "")
        else:
            probe = key
        if probe in lowered:
            text = _CAPTIONS[key]
            return (
                text.replace("{team}", team or "The side")
                .replace("{half_word}", _HALF_WORDS.get(half, ""))
                .replace("{half}", half)
            )
    return stem.split("_", 1)[-1].replace("_", " ").title()


def build_match_article(
    events,
    xg,
    team_metrics,
    player_metrics,
    match_info,
    out_dir,
    players=None,
    *,
    strict: bool = True,
) -> Path | None:
    """Build the article and write it beside the package. None on failure.

    Refuses to write when the fixture does not hold together. Everything else
    in the pipeline reads the frames and writes about them with total
    confidence; an article is the artefact most likely to be published without
    a second look, so it is the one that should decline rather than describe a
    match that never happened.
    """
    try:
        if strict and players is not None:
            from football_analysis.pipeline.match_sanity import describe, inspect

            problems = inspect(events, players, xg, match_info)
            if problems:
                print("  ! article not written — the fixture does not hold together:")
                print(describe(problems))
                return None

        article = build_article(events, xg, team_metrics, player_metrics, match_info, out_dir)
        target = Path(out_dir) / "match_article.docx"
        from football_analysis.prose.publication_v2 import write_markdown

        write_markdown(article, Path(out_dir))
        docx = render_docx(article, target, article.home, article.away)
        # What the article printed, beside facts.json (printed_metrics.json). A
        # rebuild of the writing alone merges into the boards' entries.
        from football_analysis.metrics import printed

        printed.flush(out_dir)
        # The package PDF is the same article, so the two cannot differ.
        #
        # build_pdf has already written the old board-by-board report at this
        # path, and a failure here left it in place: the article and the Word
        # copy were new and the PDF beside them was the previous design. The
        # failure was memory -- every board embedded at full size on a machine
        # with two gigabytes free -- so it gets a second try after a collect.
        import gc

        for attempt in (1, 2):
            try:
                render_pdf(article, Path(out_dir) / "full_visual_redesign_real_data.pdf")
                break
            except Exception as error:
                gc.collect()
                if attempt == 2:
                    print(
                        f"  ! article PDF not written, the old report PDF is still in place — "
                        f"{type(error).__name__}: {error}"
                    )
        return docx
    except Exception as error:
        # The article is optional — a failure here must not take the package
        # down with it — but a silent None is indistinguishable from a refusal,
        # and debugging one costs an hour. Say what broke.
        print(f"  ! article not written — {type(error).__name__}: {error}")
        return None


from football_analysis.prose.publication_v2 import build_article, cover_headline
