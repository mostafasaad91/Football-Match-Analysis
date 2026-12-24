"""The written report, one chart at a time, argued from :mod:`match_facts`.

Every paragraph here is a function of the numbers rather than of the fixture it
was first written for. A writer receives the facts and the side the chart
belongs to, and returns the paragraphs that go under it; the chapter machinery
appends a hand-off sentence naming the figure that follows, so a reader is
carried from one exhibit to the next instead of being handed a gallery.

Charts the pipeline may or may not export are handled by name, and anything
unrecognised falls back to the reading stored in the package manifest. A new
chart in a later release therefore appears in the document with its own words
rather than being silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from football_analysis.metrics.match_facts import MatchFacts, Side, next_best, top_players


# ----------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------
def n0(value: float) -> str:
    return f"{value:,.0f}"


def n1(value: float) -> str:
    return f"{value:,.1f}"


def n2(value: float) -> str:
    return f"{value:,.2f}"


def pct(value: float, places: int = 1) -> str:
    return f"{value:.{places}f}%"


def count(value: float, one: str, many: str | None = None) -> str:
    """'1 box entry', '3 box entries' -- the number and a noun that agrees with it."""
    n = int(round(value))
    return f"{n:,} {one if n == 1 else (many or one + 's')}"


def ratio(part: float, whole: float, places: int = 1) -> str:
    return f"{(100.0 * part / whole):.{places}f}%" if whole else "n/a"


def times(bigger: float, smaller: float) -> str:
    """ "three times" reads better than "3.0x" in a sentence."""
    if not smaller:
        return "with no comparison possible"
    factor = bigger / smaller
    words = {
        2: "twice",
        3: "three times",
        4: "four times",
        5: "five times",
        6: "six times",
        7: "seven times",
        8: "eight times",
    }
    nearest = round(factor)
    if nearest in words and abs(factor - nearest) < 0.35:
        return words[nearest]
    return f"{factor:.1f} times"


def _spelled(count: int) -> str:
    """Small numbers read better as words, and "the three finishes" was written
    into the sentence whatever the score."""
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
    }
    return words.get(count, str(count))


def possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def listed(items: list[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def minute(value: int) -> str:
    return f"{value}'"


# ----------------------------------------------------------------------
# Chart identity
# ----------------------------------------------------------------------
@dataclass
class Visual:
    """One exported PNG, resolved to what it is a picture of."""

    path: Path
    number: str
    slug: str  # "shot_map", "pass_network", ...
    side: Side | None
    half: str | None  # "first" / "second"
    title: str

    @property
    def is_team_specific(self) -> bool:
        return self.side is not None


_HALVES = {"1h": "first", "2h": "second"}

TITLES = {
    "xg_flow": "Expected-goals flow",
    "shot_map": "Shot map",
    "pass_network": "Passing network",
    "xt_map": "Expected-threat map",
    "pass_map": "Pass map",
    "goalkeeper_saves": "Goalkeeper saves",
    "zone14": "Zone 14",
    "xt_per_minute": "Expected threat per minute",
    "progressive": "Progressive passes",
    "defensive_activity": "Defensive activity",
    "dominating_zones": "Zones of control",
    "box_entries": "Box entries",
    "high_regains": "High regains",
    "pass_targets": "Pass targets",
    "ppda_pressing": "Pressing intensity (PPDA)",
    "transition_outcomes": "Transition outcomes",
    "game_state_splits": "Game-state splits",
    "player_sequence_leaders": "Sequence leaders",
    "match_momentum": "Match momentum",
    "set_pieces": "Set pieces",
    "defensive_shape": "Defensive shape",
    "playing_through": "Playing through the lines",
    "action_value": "Action value",
    "pass_sonar": "Pass sonar",
    "finishing_quality": "Finishing quality",
    "pitch_control": "Pitch control",
    "sequence_types": "Sequence types",
    "goal_origins": "Goal origins",
    "press_triggers": "Press triggers",
    "player_progression_creation": "Progression and chance creation",
    "player_involvement_value": "Involvement and added threat",
    "player_shot_quality": "Shot volume and quality",
    "possession_speed_value": "Possession value by duration",
    "regain_speed": "Time to progress after a regain",
    "possession_funnel": "Possession funnel",
    "entry_routes": "Entry routes",
    "loss_consequences": "Loss locations and consequences",
    "substitution_windows": "Substitutions and bench impact",
    "history_territory_chances": "Territory and chances in context",
    "history_pressing_risk": "Pressing and risk in context",
}


def resolve(path: Path, facts: MatchFacts) -> Visual:
    """Read a chart's filename into the thing it is a picture of."""
    stem = path.stem
    number, _, remainder = stem.partition("_")
    if not re.fullmatch(r"\d+[a-z]?", number, flags=re.IGNORECASE):
        number, remainder = "", stem

    half = None
    for code, label in _HALVES.items():
        if remainder.endswith("_" + code):
            half = label
            remainder = remainder[: -(len(code) + 1)]

    side = None
    for candidate in facts.sides:
        if candidate.slug and remainder.endswith("_" + candidate.slug):
            side = candidate
            remainder = remainder[: -(len(candidate.slug) + 1)]
            break

    slug = remainder
    title = TITLES.get(slug, slug.replace("_", " ").capitalize())
    if side is not None:
        title = f"{title} — {side.name}"
    if half:
        title = f"{title}, {half} half"
    return Visual(path=path, number=number, slug=slug, side=side, half=half, title=title)


# ----------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------
WRITERS: dict[str, callable] = {}
HANDOFFS: dict[str, str] = {}


def writes(slug: str, handoff: str = ""):
    def register(function):
        WRITERS[slug] = function
        if handoff:
            HANDOFFS[slug] = handoff
        return function

    return register


def _sides_by(facts: MatchFacts, attribute: str) -> tuple[Side, Side]:
    """The two sides ordered by one attribute, larger first."""
    first, second = facts.sides
    return (
        (first, second)
        if getattr(first, attribute) >= getattr(second, attribute)
        else (second, first)
    )


def _chance_kind(xg) -> str:
    """How good the chance was, by the model's value of it."""
    value = float(xg or 0.0)
    if value < 0.10:
        return "a low-value chance, taken"
    if value < 0.30:
        return "a half-chance, taken"
    return "a clear chance, taken"


def _credit(goal) -> str:
    """The side a goal counts for, saying so when the scorer played for the other."""
    return f"own goal for {goal['team']}" if goal.get("own_goal") else goal["team"]


def _what_the_opener_framed(at) -> str:
    """What the first goal's timing means for every total after it.

    The sentence it replaces called a 79th-minute goal early and said the rest was
    played "at a scoreline neither side had earned", which is true of no goal.
    """
    when = float(at or 0.0)
    if when >= 75:
        return (
            "It came late, so most of the match was played level, and the level-score "
            "figures are the fairer comparison of the two sides."
        )
    if when <= 30:
        return (
            "It came early, so most of the match was played with one side protecting a "
            "lead, and that colours every total after it."
        )
    return (
        "From then on one side was ahead, which the score-state splits further on "
        "separate out from the level periods."
    )


@writes(
    "xg_flow", "Where those chances were taken from is the next question, and {next} answers it."
)
def _xg_flow(v: Visual, f: MatchFacts) -> list[str]:
    lead, trail = _sides_by(f, "xg")
    opener = f.goals[0] if f.goals else None
    out = [
        f"Start here and the rest of the report follows. {lead.name} finished on "
        f"{n2(lead.xg)} expected goals from {lead.shots} shots, {trail.name} on "
        f"{n2(trail.xg)} from {trail.shots}. " + _where_the_xg_gap_came_from(lead, trail)
    ]
    if opener and opener.get("own_goal"):
        out.append(
            f"The curve does not show how the match was framed. {opener['team']} went ahead on "
            f"{minute(opener['minute'])} through an own goal by {opener['player']}, which is no "
            f"chance of theirs. " + _what_the_opener_framed(opener["minute"])
        )
    elif opener:
        scorer_side = f.side(opener["side"])
        out.append(
            f"The curve also shows how the match was framed. {opener['player']} scored for "
            f"{scorer_side.name} on {minute(opener['minute'])} from a chance worth "
            f"{n2(opener['xG'])} expected goals"
            + (
                " — a set piece, so from a position the run of play was not producing"
                if opener["set_piece"]
                else f" — {_chance_kind(opener['xG'])}"
            )
            + ". "
            + _what_the_opener_framed(opener["minute"])
        )
    if f.goals:
        line = listed([f"{g['player']} {minute(g['minute'])} ({_credit(g)})" for g in f.goals])
        # "Final score Nottingham Forest 0:1 Leeds" puts a digit against a club
        # name that ends in s, which reads as a count of one and its plural.
        # Naming each side beside its own number avoids the collision and reads
        # as a sentence rather than as a fixture listing.
        home_goals, _, away_goals = str(f.score).partition(":")
        out.append(
            f"Goals in order: {line}. It finished {f.home.name} "
            f"{home_goals.strip()}, {f.away.name} {away_goals.strip()}."
        )
    out.extend(_sendings_off(f))
    return out


def _where_the_xg_gap_came_from(lead, trail) -> str:
    """Say whether the xG gap was volume, quality or both -- from the numbers.

    The sentence used to call every gap "not a gap in volume", including Inter's
    19 shots to Milan's 7 at 0.11 a shot against 0.10.
    """
    more_shots = lead.shots >= 1.4 * max(trail.shots, 1)
    better_shots = lead.xg_per_shot >= 1.25 * max(trail.xg_per_shot, 0.001)
    if more_shots and better_shots:
        return (
            f"{lead.name} won on both counts: more attempts, and better ones "
            f"({n2(lead.xg_per_shot)} expected goals a shot against {n2(trail.xg_per_shot)})."
        )
    if more_shots:
        return (
            f"The gap is volume: at {n2(lead.xg_per_shot)} expected goals a shot against "
            f"{n2(trail.xg_per_shot)}, the looks were of similar quality, and "
            f"{lead.name} simply had more of them."
        )
    if better_shots:
        return (
            f"That gap is not a gap in volume: it is {n2(lead.xg_per_shot)} expected goals "
            f"per shot against {n2(trail.xg_per_shot)}, a difference in the quality of the "
            f"look rather than the number of them."
        )
    return (
        f"Neither volume nor quality separates them much "
        f"({n2(lead.xg_per_shot)} a shot against {n2(trail.xg_per_shot)}); the gap is "
        f"the sum of small margins."
    )


def _sendings_off(f: MatchFacts) -> list[str]:
    """Name every dismissal and how long the side played a man down.

    A second yellow is a red; until the facts read it that way, Martínez's
    dismissal at Chelsea went unmentioned in an article about the game it decided.
    """
    reds = [c for c in f.cards if c.get("colour") == "Red"]
    if not reds:
        return []
    full_time = max([90] + [int(s.get("minute") or 0) for s in f.shots])
    parts = []
    for card in reds:
        how = "a second yellow" if card.get("second_yellow") else "a straight red"
        left = max(full_time - int(card["minute"]), 0)
        parts.append(
            f"{card['player']} ({card['team']}) was sent off on {minute(card['minute'])} "
            f"for {how}, leaving {card['team']} with ten for roughly the last {left} minutes"
        )
    out = [
        listed(parts) + ". Every total after that moment describes a match played "
        "eleven against ten, and the score-state splits should be read with it."
    ]
    # What the extra man was worth: xG a side produced per 30 minutes after the
    # first dismissal, against the same rate before it.
    first = min(int(c["minute"]) for c in reds)
    after_minutes, before_minutes = max(full_time - first, 1), max(first, 1)
    rates = []
    for side in f.sides:
        own = [s for s in f.shots if s["side"] == side.key]
        before = sum((s["xG"] or 0) for s in own if int(s["minute"]) < first) * 30 / before_minutes
        after = sum((s["xG"] or 0) for s in own if int(s["minute"]) >= first) * 30 / after_minutes
        rates.append(f"{side.name} {n2(before)} before, {n2(after)} after")
    if after_minutes >= 10:
        out.append(
            "Expected goals per 30 minutes either side of the dismissal: " + "; ".join(rates) + "."
        )
    return out


@writes(
    "shot_map", "The other side's attempts are the necessary comparison, and {next} carries them."
)
def _shot_map(v: Visual, f: MatchFacts) -> list[str]:
    s = v.side
    other = f.other(s)
    shots = [x for x in f.shots if x["side"] == s.key]
    big = [x for x in shots if x["big_chance"]]
    scored_big = [x for x in big if x in f.goals]
    # The verdict used to be fixed text: any number of off-target shots "says the
    # side was shooting from positions it had worked into", and every side "won
    # in spite of its best moments" -- including sides that lost.
    off_share = s.off_target / s.shots if s.shots else 0.0
    if off_share <= 0.3:
        verdict = (
            "Few missed the frame altogether, which says the side was shooting from "
            "positions it had worked into rather than from hope."
        )
    elif off_share >= 0.5:
        verdict = (
            "Half or more missed the frame altogether, the profile of a side shooting "
            "from where it could rather than where it wanted to."
        )
    else:
        verdict = "The split between on target, blocked and off is unremarkable."
    out = [
        f"{s.name} took {s.shots} shots: {s.on_target} on target, {s.blocked} blocked and "
        f"{s.off_target} off. {verdict}"
    ]
    if big:
        detail = listed([f"{x['player']} {minute(x['minute'])} ({n2(x['xG'])})" for x in big])
        taken = len(scored_big)
        out.append(
            f"{len(big)} clear chance{'' if len(big) == 1 else 's'}: {detail}. "
            f"{'None' if not taken else taken} of them {'was' if taken == 1 else 'were'} taken."
        )
        missed = len(big) - taken
        if missed >= 2:
            out.append(
                f"{missed} clear openings went begging; the scoreline would read "
                f"differently with even one of them."
            )
    else:
        out.append(
            f"No chance on the map was flagged as clear-cut. {n2(s.xg_per_shot)} expected goals "
            f"per attempt is the average of a side shooting from the edge of the box or from "
            f"angles, which is what happens when the last pass never arrives."
        )
    out.append(
        f"For scale, {other.name} managed {other.shots} shots worth {n2(other.xg)} across the "
        f"same ninety minutes."
    )
    return out


@writes(
    "pass_network",
    "Whether the shape held after the interval is the next thing to check, in {next}.",
)
def _pass_network(v: Visual, f: MatchFacts) -> list[str]:
    s, half = v.side, v.half or "first"
    data = s.half.get(half, {})
    other_half = "second" if half == "first" else "first"
    previous = s.half.get(other_half, {})
    out = [
        f"{s.name} played {n0(data.get('passes', 0))} passes in the {half} half, "
        f"{n0(data.get('completed', 0))} of them completed, and the network is drawn from where "
        f"those passes started and ended. Read the centre of gravity first: how high it sits and "
        f"which flank it leans towards is the shape {s.manager or 'the side'} actually used, as "
        f"opposed to the one on the team sheet ({s.formation})."
    ]
    produced = (
        f"{n0(data.get('shots', 0))} shots worth {n2(data.get('xG', 0.0))} expected goals "
        f"and {n0(data.get('box_entries', 0))} entries into the box"
    )
    if half == "first":
        out.append(f"That structure produced {produced}.")
    else:
        change = data.get("xG", 0.0) - previous.get("xG", 0.0)
        direction = "more" if change > 0.05 else ("less" if change < -0.05 else "much the same")
        out.append(
            f"That structure produced {produced} — {direction} than the "
            f"{n2(previous.get('xG', 0.0))} the same side generated before the interval. "
            f"Volume of passing is not the explanation: it went from "
            f"{n0(previous.get('passes', 0))} to {n0(data.get('passes', 0))}."
        )
    return out


@writes("xt_map", "The passing itself is the mechanism behind that map, and {next} shows it.")
def _xt_map(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    lanes = s.lane_left + s.lane_centre + s.lane_right
    dominant = max(
        (("left", s.lane_left), ("centre", s.lane_centre), ("right", s.lane_right)),
        key=lambda pair: pair[1],
    )
    out = [
        f"{possessive(s.name)} sequence threat totalled {n2(s.sequence_xt)} against "
        f"{n2(other.sequence_xt)}, or {n2(s.xt_per_possession)} per possession against "
        f"{n2(other.xt_per_possession)}. The total matters less than where it was generated."
    ]
    if lanes:
        out.append(
            f"Of the {lanes} passes that carried {s.name} into the final third, "
            f"{dominant[1]} went down the {dominant[0]} — {ratio(dominant[1], lanes)} of the "
            f"side's entries. Left {s.lane_left}, centre {s.lane_centre}, right {s.lane_right}. "
            f"A concentration like that is a decision about where to attack, not an accident of "
            f"where the ball happened to go."
        )
    out.append(
        f"{s.name} reached the final third in {n1(s.avg_seconds_to_third)} seconds on average "
        f"and touched the ball {s.final_third_touches} times there."
    )
    return out


@writes("pass_map", "How the opposition moved the ball is the necessary contrast, in {next}.")
def _pass_map(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    forward_share = ratio(s.forward_passes, s.passes)
    out = [
        f"{n0(s.passes)} passes at an average of {n1(s.avg_pass_length)} metres, "
        f"{s.forward_passes} of them forward ({forward_share}) and {s.long_passes} of "
        f"30 metres or more. Short and forward is a different proposition from long and forward: "
        f"the first keeps a supporting player inside the next pass, the second does not."
    ]
    out.append(
        f"The consequence shows in the clock. {s.name} needed "
        f"{n1(s.avg_seconds_to_third)} seconds to reach the final third; {other.name} needed "
        f"{n1(other.avg_seconds_to_third)}. Arriving before an opponent has reset is a different "
        f"attack from arriving after."
    )
    return out


@writes("goalkeeper_saves", "The area where those saves were forced is next, in {next}.")
def _goalkeeper_saves(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for keeper_side in f.sides:
        attacker = f.other(keeper_side)
        keeper = keeper_side.gk_name or f"{possessive(keeper_side.name)} goalkeeper"
        # Penalties and own goals are left out: the post-shot model has no fit
        # for a penalty, and an own goal was never a shot at him.
        prevented = keeper_side.gk_prevented
        verdict = (
            "above what the strikes were worth"
            if prevented > 0.35
            else "below what the strikes were worth"
            if prevented < -0.35
            else "at roughly what the strikes were worth"
        )
        signed = f"{prevented:+.2f}".replace("-", "−")
        # His figures stop when he goes off, so they are neither the attack's
        # total nor the side's whole goalkeeping.
        while_on = "" if keeper_side.gk_whole_match else f"while {keeper} was on the pitch, "
        work = "the goalkeeping" if keeper_side.gk_whole_match else "his goalkeeping"
        out.append(
            f"{keeper} made {keeper_side.gk_saves} saves. Penalties aside, {while_on}{attacker.name} put "
            f"{n2(keeper_side.gk_psxg_faced)} of post-shot value on target and scored "
            f"{keeper_side.gk_conceded}, which puts {work} {verdict} "
            f"({signed} goals prevented)."
        )
        handled = keeper_side.gk_caught + keeper_side.gk_parried_safe
        if keeper_side.gk_parried_danger >= 2 or (handled and keeper_side.gk_parried_danger):
            went_back = keeper_side.gk_parried_danger
            out.append(
                f"Where the saves sent the ball: {handled} held or pushed somewhere safe, "
                f"{went_back} straight back to an attacker."
            )
    blocker = max(f.sides, key=lambda s: s.outfield_blocks)
    if blocker.outfield_blocks:
        out.append(
            f"Saves are a volume statistic before they are a quality one. The other half of the "
            f"resistance was in front of the goalkeeper: {blocker.name} outfield players blocked "
            f"{count(blocker.outfield_blocks, 'attempt')}, and "
            f"{count(f.other(blocker).blocked, 'shot')} by {f.other(blocker).name} "
            f"{'was' if f.other(blocker).blocked == 1 else 'were'} blocked in total."
        )
    return out


@writes(
    "zone14", "The same box for the other side tells the more revealing half of the story: {next}."
)
def _zone14(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    out = [
        f"{s.name} had {s.zone14_touches} touches and {s.zone14_passes} passes in the strip "
        f"directly in front of the box. On its own that is a measure of arrival, not of damage."
    ]
    out.append(
        f"What it turned into: {s.box_entries} box entries, {pct(s.box_entry_to_shot_rate)} of "
        f"which ended in a shot. {other.name} had {other.zone14_touches} touches in the same "
        f"strip and converted them into {other.box_entries} entries at "
        f"{pct(other.box_entry_to_shot_rate)}. Occupying the zone and breaking out of it are "
        f"different skills, and the pair of numbers separates them."
    )
    return out


@writes("xt_per_minute", "The individual carriers of that threat come next, beginning with {next}.")
def _xt_per_minute(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        first, second = s.half.get("first", {}), s.half.get("second", {})
        out.append(
            f"{s.name}: {n2(first.get('xT', 0.0))} of threat before the interval and "
            f"{n2(second.get('xT', 0.0))} after, from {n0(first.get('shots', 0))} and "
            f"{n0(second.get('shots', 0))} shots worth {n2(first.get('xG', 0.0))} and "
            f"{n2(second.get('xG', 0.0))} expected goals."
        )
    states = []
    for s in f.sides:
        for label in ("leading", "drawing", "trailing"):
            bucket = s.states.get(label) or {}
            if bucket.get("minutes"):
                states.append(
                    f"{s.name} {label} for {n0(bucket['minutes'])} minutes produced "
                    f"{n2(bucket.get('spell_xG', 0.0))} expected goals"
                )
    if states:
        out.append("Read against the scoreline: " + "; ".join(states) + ".")
    return out


@writes(
    "progressive",
    "Whoever had to stop that progression is the other half of the exchange, in {next}.",
)
def _progressive(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    ranked = sorted(s.players, key=lambda p: p["progressive_passes"], reverse=True)[:3]
    lead = ranked[0] if ranked else None
    out = [
        f"{s.name} played {s.progressive_passes} progressive passes against "
        f"{other.progressive_passes}, and completed {s.deep_completions} of them deep enough to "
        f"count as a deep completion — {other.name} managed {other.deep_completions}."
    ]
    if lead:
        rest = listed([f"{p['name']} {p['progressive_passes']}" for p in ranked[1:]])
        gap = lead["progressive_passes"] - (
            ranked[1]["progressive_passes"] if len(ranked) > 1 else 0
        )
        out.append(
            f"{lead['name']} played {lead['progressive_passes']} of them"
            + (f", {gap} more than anyone else in the side ({rest})." if gap > 0 else f" ({rest}).")
        )
    carriers = [p for p in ranked if p["role"] in ("DC", "DR", "DL", "GK")]
    if len(carriers) >= 2:
        out.append(
            f"Note where it came from: {listed([p['name'] for p in carriers])} are defenders. "
            f"Progression that starts and finishes behind the midfield tends to arrive as a "
            f"cross rather than as a break, because nobody ahead of the ball has moved."
        )
    return out


@writes("defensive_activity", "What that defending cost, and where, is the point of {next}.")
def _defensive_activity(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    stoppers = sorted(
        s.players,
        key=lambda p: p["clearances"] + p["tackles_won"] + p["interceptions"],
        reverse=True,
    )[:2]
    out = [
        f"{s.name} made {s.def_actions} defensive actions: {s.def_actions_high} in the attacking third, "
        f"{s.def_actions_mid} in the middle and {s.def_actions_low} in its own, and won the ball "
        f"on average {s.ball_won_height_m:.0f} m from its own goal. That distribution "
        f"describes a "
        + (
            "high press"
            if s.def_action_avg_x >= 45
            else "mid block"
            if s.def_action_avg_x >= 35
            else "low-to-mid block"
        )
        + ", not a side chasing the ball everywhere."
    ]
    if stoppers:
        detail = listed(
            [
                f"{p['name']} ({p['clearances']} clearances, {p['tackles_won']} tackles won, "
                f"{p['interceptions']} interceptions)"
                for p in stoppers
            ]
        )
        out.append(f"The load was carried by {detail}.")
    out.append(
        f"Defending well is only half of it. {s.name} lost the ball {s.losses} times in open "
        f"play; {s.losses_to_third} of those losses had the opponent in the final third within "
        f"twelve seconds, {s.losses_to_box} in the box, and {s.losses_to_shot} produced a shot "
        f"worth {n2(s.loss_xg_conceded)} in total. {other.name} lost it {other.losses} times for "
        f"{n2(other.loss_xg_conceded)}."
    )
    return out


@writes(
    "dominating_zones",
    "The next chapter takes that territory apart entry by entry, starting with {next}.",
)
def _dominating_zones(v: Visual, f: MatchFacts) -> list[str]:
    tilt_lead, tilt_trail = _sides_by(f, "field_tilt")
    poss_lead, _ = _sides_by(f, "possession_share")
    out = [
        f"Field tilt — each side's share of the completed passes into the final third — was "
        f"{pct(tilt_lead.field_tilt, 0)} to "
        f"{tilt_lead.name} against {pct(tilt_trail.field_tilt, 0)}. Possession was "
        f"{pct(f.home.possession_share)} to {f.home.name} and "
        f"{pct(f.away.possession_share)} to {f.away.name}."
    ]
    if abs(f.home.possession_share - f.away.possession_share) < 8:
        out.append(
            f"Those two lines disagree, and the disagreement is the match. The ball was shared "
            f"almost evenly; the ground was not. {poss_lead.name} did not win by keeping the ball "
            f"more, and {tilt_trail.name} did not lose by having less of it."
        )
    out.append(
        f"Touch distribution: {f.home.name} {pct(f.home.touch_def_pct, 0)} defensive third / "
        f"{pct(f.home.touch_mid_pct, 0)} middle / {pct(f.home.touch_att_pct, 0)} attacking; "
        f"{f.away.name} {pct(f.away.touch_def_pct, 0)} / {pct(f.away.touch_mid_pct, 0)} / "
        f"{pct(f.away.touch_att_pct, 0)}. Deep completions ran "
        f"{f.home.deep_completions} to {f.away.deep_completions}."
    )
    return out


@writes(
    "box_entries",
    "Entries have to start from a regain, and {next} shows where those regains happened.",
)
def _box_entries(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    first = s.half.get("first", {}).get("box_entries", 0)
    second = s.half.get("second", {}).get("box_entries", 0)
    creators = sorted(s.players, key=lambda p: p["box_entries"], reverse=True)[:3]
    out = [
        f"{s.name} entered the box {s.box_entries} times and {pct(s.box_entry_to_shot_rate)} of "
        f"those entries produced a shot. Split by half: {n0(first)} before the interval and "
        f"{n0(second)} after."
    ]
    if creators and creators[0]["box_entries"]:
        out.append(
            "Carried by "
            + listed([f"{p['name']} {p['box_entries']}" for p in creators if p["box_entries"]])
            + "."
        )
    out.append(
        f"The comparison is stark: {other.name} entered {other.box_entries} times at "
        f"{pct(other.box_entry_to_shot_rate)}. That is "
        f"{times(max(s.box_entries, other.box_entries), max(min(s.box_entries, other.box_entries), 1))} "
        f"the access, before the conversion rate is applied on top of it."
    )
    return out


@writes("high_regains", "What the side then did with the ball is the question {next} takes up.")
def _high_regains(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    out = [
        f"{s.name} won the ball back {s.regains} times in all, {s.high_regains} of them high up "
        f"the pitch, and {s.counterpress_regains} of {s.counterpress_attempts} counterpressing "
        f"attempts came off ({pct(s.counterpress_success_rate)}). Those regains were worth "
        f"{n2(s.regain_xg)} expected goals and {n2(s.regain_xt)} of threat."
    ]
    same = abs(s.counterpress_success_rate - other.counterpress_success_rate) < 1.5
    out.append(
        f"{other.name} pressed at {pct(other.counterpress_success_rate)} for {n2(other.regain_xg)}. "
        + (
            "Identical success rates with different returns means the difference is not how well "
            "either side pressed but where: a regain with players ahead of the ball is a chance, "
            "and the same regain against a set block is a restart."
            if same
            else "The gap in return is larger than the gap in success rate, which points at the "
            "position of the regain rather than the act of winning it."
        )
    )
    return out


@writes("pass_targets", "Where the ball actually went from there is the subject of {next}.")
def _pass_targets(v: Visual, f: MatchFacts) -> list[str]:
    s = v.side
    # Ranked by passes received, not touches: by touches the goalkeeper came
    # out as the side's most-found player in every possession-light match.
    receivers = [
        p
        for p in sorted(s.players, key=lambda p: p.get("receptions", 0), reverse=True)
        if p.get("receptions", 0) > 0
    ][:3]
    # A side with no player above the touch floor left "Most-used targets:."
    # on the page -- a label, a colon and nothing between it and the full stop.
    named = listed([f"{p['name']} ({p['receptions']} passes received)" for p in receivers])
    lead = f"Most-used targets: {named}. " if named else ""
    out = [
        lead + f"{s.name} attempted {s.crosses} crosses and completed {s.completed_crosses} "
        f"({ratio(s.completed_crosses, s.crosses)})."
    ]
    if not receivers:
        return out
    top = receivers[0]
    role = _ROLE_WORDS.get(top["role"], "")
    if top["role"] in ("GK", "DC", "DR", "DL", "DMC"):
        out.append(
            f"The ball found {top['name']}{f', a {role},' if role else ''} more than anyone: "
            f"the circulation ran behind the opponent's first line rather than through it."
        )
    elif top["role"] in ("FW", "AMC", "AML", "AMR", "FWL", "FWR"):
        out.append(
            f"{top['name']}{f', a {role},' if role else ''} was the player the side looked for "
            f"most, so the passing reached the front line rather than circulating behind it."
        )
    return out


_ROLE_WORDS = {
    "GK": "goalkeeper",
    "DC": "centre-back",
    "DR": "right-back",
    "DL": "left-back",
    "DMC": "holding midfielder",
    "MC": "central midfielder",
    "AMC": "attacking midfielder",
    "AML": "left winger",
    "AMR": "right winger",
    "FW": "centre-forward",
    "FWL": "left forward",
    "FWR": "right forward",
}


@writes("ppda_pressing", "What happened in the seconds after a turnover is the point of {next}.")
def _ppda(v: Visual, f: MatchFacts) -> list[str]:
    presser = min(f.sides, key=lambda s: s.ppda if s.ppda else 999)
    other = f.other(presser)
    return [
        f"PPDA — opposition passes allowed per defensive action — ran {n2(f.home.ppda)} for "
        f"{f.home.name} and {n2(f.away.ppda)} for {f.away.name}. Lower is more aggressive, so "
        f"{presser.name} was the side squeezing.",
        f"The consequence is in the clock rather than in the tackle count. {presser.name} needed "
        f"{n1(presser.avg_seconds_to_third)} seconds to reach the final third; {other.name} "
        f"needed {n1(other.avg_seconds_to_third)}. Forcing an extra touch out of a side building "
        f"from the back buys the time a defence needs to be back in position.",
        f"Build-up success under that pressure: {presser.name} {presser.build_up_successes} of "
        f"{presser.build_up_attempts} ({pct(presser.build_up_success_rate)}), {other.name} "
        f"{other.build_up_successes} of {other.build_up_attempts} "
        f"({pct(other.build_up_success_rate)}).",
    ]


@writes(
    "transition_outcomes",
    "The scoreline changed what both sides were trying to do, which {next} separates.",
)
def _transitions(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {count(s.transitions, 'transition')} producing "
            f"{count(s.transition_shots, 'shot')}, "
            f"{count(s.transition_box_entries, 'box entry', 'box entries')} and "
            f"{n2(s.transition_xg)} expected goals, at "
            f"an average of {n1(s.avg_transition_duration)} seconds."
        )
    exposed = max(f.sides, key=lambda s: s.rest_defence_vulnerability)
    safer = f.other(exposed)
    out.append(
        f"The other side of a transition is the one you concede. {safer.name} was exposed "
        f"{safer.rest_defence_exposures} times and only {safer.rest_defence_dangerous} of those "
        f"turned into a dangerous counter ({pct(safer.rest_defence_vulnerability)}); "
        f"{exposed.name} was exposed {exposed.rest_defence_exposures} times for "
        f"{exposed.rest_defence_dangerous} ({pct(exposed.rest_defence_vulnerability)}). Being "
        f"exposed more often and hurt less is what an organised rest defence looks like."
    )
    return out


@writes("game_state_splits", "The individuals behind those numbers are ranked in {next}.")
def _game_state(v: Visual, f: MatchFacts) -> list[str]:
    lines = []
    for s in f.sides:
        for label in ("trailing", "drawing", "leading"):
            bucket = s.states.get(label) or {}
            if not bucket.get("minutes"):
                continue
            lines.append(
                f"{s.name} {label} ({n0(bucket['minutes'])} min): "
                f"{n0(bucket.get('spell_shots', 0))} shots, "
                f"{n2(bucket.get('spell_xG', 0.0))} xG, "
                f"{n0(bucket.get('spell_box_entries', 0))} box entries"
            )
    if not lines:
        # No spell long enough to split. The lead-in shipped on its own as
        # "Output held against the scoreline at the time:" -- a colon with
        # nothing after it.
        return [
            "No score state lasted long enough to hold output against it, so "
            "this board has nothing to separate: the match was played at one "
            "scoreline for effectively all of it."
        ]
    out = ["Output held against the scoreline at the time:"] + [f"• {line}" for line in lines]
    best = None
    for s in f.sides:
        bucket = s.states.get("trailing") or {}
        if bucket.get("minutes"):
            rate = bucket.get("spell_xG", 0.0) / max(bucket["minutes"], 1) * 90
            if best is None or rate > best[1]:
                best = (s, rate, bucket)
    if best:
        s, rate, bucket = best
        out.append(
            f"The sharpest reading in the report: {s.name} behind produced "
            f"{n2(bucket.get('spell_xG', 0.0))} expected goals in {n0(bucket['minutes'])} minutes, "
            f"a rate of {n2(rate)} per ninety. Having a plan for the moment you have to score is "
            f"not the same as reacting to going behind."
        )
    return out


@writes("player_sequence_leaders", "When each of them was doing it is what {next} plots.")
def _sequence_leaders(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        ranked = sorted(s.players, key=lambda p: p["xGChain"], reverse=True)[:5]
        out.append(
            f"{s.name}: " + listed([f"{p['name']} {n2(p['xGChain'])}" for p in ranked]) + "."
        )
    high, low = _sides_by(f, "xg")
    best_low = max(low.players, key=lambda p: p["xGChain"], default=None)
    ranked_high = sorted(high.players, key=lambda p: p["xGChain"], reverse=True)
    if best_low and len(ranked_high) >= 5:
        beaten = [p for p in ranked_high if p["xGChain"] > best_low["xGChain"]]
        if len(beaten) >= 3:
            out.append(
                f"{possessive(low.name)} leading figure ({best_low['name']}, "
                f"{n2(best_low['xGChain'])}) sits below {len(beaten)} "
                f"{high.name} players. That is not a comment on him; it is a description of how "
                f"far the two attacking units were apart on the day."
            )
    return out


@writes("match_momentum", "The one route that was open to the trailing side is examined in {next}.")
def _momentum(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    if f.goals:
        for goal in f.goals:
            if goal.get("own_goal"):
                out.append(f"{minute(goal['minute'])} — {goal['player']} ({_credit(goal)}).")
                continue
            out.append(
                f"{minute(goal['minute'])} — {goal['player']} ({goal['team']}), "
                f"{n2(goal['xG'])} xG"
                + (", set piece" if goal["set_piece"] else "")
                + (", clear chance" if goal["big_chance"] else "")
                + "."
            )
    post = [x for x in f.shots if x["type"] == "ShotOnPost"]
    if post:
        hit = post[0]
        out.append(
            f"The nearest miss belonged to {hit['team']}: {hit['player']} hit the frame on "
            f"{minute(hit['minute'])} from a chance worth {n2(hit['xG'])}."
        )
    if f.errors:
        out.append(
            "Recorded errors: "
            + listed([f"{e['player']} ({e['team']}) {minute(e['minute'])}" for e in f.errors])
            + "."
        )
    return out or ["The momentum trace follows the shot timeline above."]


@writes("set_pieces", "How each side was set up without the ball is the subject of {next}.")
def _set_pieces(v: Visual, f: MatchFacts) -> list[str]:
    out = [
        f"Corners were {f.home.corners} to {f.home.name} and {f.away.corners} to {f.away.name}. "
        f"Shots from a dead ball: {f.home.name} {f.home.set_piece_shots} worth "
        f"{n2(f.home.set_piece_xg)}, {f.away.name} {f.away.set_piece_shots} worth "
        f"{n2(f.away.set_piece_xg)}."
    ]
    set_piece_goals = [g for g in f.goals if g.get("set_piece")]
    if set_piece_goals:
        goal = set_piece_goals[0]
        loser = f.other(f.side(goal["side"]))
        out.append(
            f"{goal['player']} scored from one on {minute(goal['minute'])} from a chance worth "
            f"{n2(goal['xG'])}. That is the value of a dead ball in a match nobody could open: "
            f"it manufactures an outcome from a position the run of play would never have created."
        )
        if loser.set_piece_xg > goal["xG"]:
            out.append(
                f"{loser.name} generated {n2(loser.set_piece_xg)} of set-piece value across "
                f"{loser.set_piece_shots} attempts and scored none of them — more dead-ball value "
                f"than the side that scored from one, and nothing to show for it."
            )
    return out


@writes("defensive_shape", "How each side tried to get through that shape is the point of {next}.")
def _defensive_shape(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"Average distance from their own goal at which the ball was won: {f.home.name} "
        f"{f.home.ball_won_height_m:.0f} m, {f.away.name} {f.away.ball_won_height_m:.0f} m. "
        f"Defensive actions by third — "
        f"{f.home.name} {f.home.def_actions_high} attacking / {f.home.def_actions_mid} middle / "
        f"{f.home.def_actions_low} defensive; {f.away.name} {f.away.def_actions_high} / "
        f"{f.away.def_actions_mid} / {f.away.def_actions_low}.",
        f"Aerial duels finished {f.home.aerials_won} to {f.away.aerials_won}, and fouls "
        f"{f.home.fouls} to {f.away.fouls} with {f.home.cards} and {f.away.cards} cards. "
        f"A block that has to foul is a block that is being moved; one that clears is a block "
        f"that is holding.",
    ]


@writes("playing_through", "The value of each of those actions is measured in {next}.")
def _playing_through(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    total = s.lane_left + s.lane_centre + s.lane_right
    ranked = sorted(
        (("left", s.lane_left), ("centre", s.lane_centre), ("right", s.lane_right)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    out = [
        f"{s.name} entered the final third {total} times through the lanes: "
        f"{s.lane_left} left, {s.lane_centre} centre, {s.lane_right} right. The heaviest lane was "
        f"the {ranked[0][0]}, carrying {ratio(ranked[0][1], total)} of the side's entries."
    ]
    concentration = ratio(ranked[0][1], total)
    if total and ranked[0][1] / total >= 0.45:
        out.append(
            "Loading one side that heavily is a choice to create an overload rather than to "
            "attack everywhere at once. It also pulls the opposing block across, which is what "
            "makes the opposite flank worth using later."
        )
    elif total:
        out.append(
            f"An even spread ({concentration} in the busiest lane) means no overload was built "
            f"anywhere. Against a back five that is the harder way to play: the extra defender "
            f"cancels a one-against-one, so an attack has to manufacture a two-against-one to "
            f"get behind."
        )
    out.append(
        f"For context, {other.name} spread its {other.lane_left + other.lane_centre + other.lane_right} "
        f"entries {other.lane_left} / {other.lane_centre} / {other.lane_right}, and turned them "
        f"into {other.box_entries} box entries against {possessive(s.name)} {s.box_entries}."
    )
    return out


@writes("action_value", "The shape of the passing behind that value is drawn in {next}.")
def _action_value(v: Visual, f: MatchFacts) -> list[str]:
    everyone = [(p, s) for s in f.sides for p in s.players]
    ranked = sorted(everyone, key=lambda pair: pair[0]["positive_xT"], reverse=True)[:6]
    out = [
        "Highest positive expected threat on the pitch: "
        + listed([f"{p['name']} {n2(p['positive_xT'])} ({s.name})" for p, s in ranked])
        + "."
    ]
    leading_side = ranked[0][1] if ranked else None
    if leading_side:
        own = [pair for pair in ranked if pair[1] is leading_side]
        if len(own) >= 3:
            out.append(
                f"{len(own)} of the top {len(ranked)} belong to {leading_side.name}. When the "
                f"value of individual actions clusters in one team this heavily, the difference "
                f"between the sides sits in what players did with the ball rather than in how "
                f"often they had it."
            )
    return out


@writes("pass_sonar", "Whether those passes became good shots is measured in {next}.")
def _pass_sonar(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"{f.home.name}: {n0(f.home.passes)} passes averaging {n1(f.home.avg_pass_length)} metres, "
        f"{ratio(f.home.forward_passes, f.home.passes)} forward, {f.home.long_passes} of 30 metres "
        f"or more. {f.away.name}: {n0(f.away.passes)} at {n1(f.away.avg_pass_length)} metres, "
        f"{ratio(f.away.forward_passes, f.away.passes)} forward, {f.away.long_passes} long.",
        f"Similar forward shares with different lengths is the distinction worth holding on to. "
        f"A shorter forward pass leaves a supporting player within range of the next one; a "
        f"longer one skips a line and asks the receiver to hold the ball alone. Directness ran "
        f"{n1(f.home.directness)} against {n1(f.away.directness)}.",
    ]


@writes("finishing_quality", "Where on the pitch that value was won is the subject of {next}.")
def _finishing_quality(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        # xGoT is post-shot xG, zero off target, so it is the chances' worth
        # once struck and can sit above xG. Reading the difference as value
        # that "never reached the frame" printed negative shares for any side
        # that placed its shots well.
        gap = s.xgot - s.xg
        scored = s.goals - s.own_goals_for
        gifts = s.own_goals_for
        extra = f", with {'an own goal' if gifts == 1 else f'{gifts} own goals'} on top"
        if abs(gap) < 0.15:
            struck = "about what the chances were worth"
        elif gap > 0:
            struck = f"{n2(gap)} more than the chances were worth"
        else:
            struck = f"{n2(-gap)} less than the chances were worth"
        out.append(
            f"{s.name}: {n2(s.xg)} expected goals were worth {n2(s.xgot)} once struck, "
            f"{struck}, and became {scored} goal{'' if scored == 1 else 's'}"
            f"{extra if gifts else ''}."
        )
    over = [s for s in f.sides if s.goals - s.own_goals_for > s.xgot + 0.3]
    if over:
        out.append(
            listed([s.name for s in over])
            + " finished above the post-shot model, which is the part of a result that does not "
            "repeat. It is worth saying plainly rather than folding into a verdict about "
            "quality."
        )
    return out


@writes("pitch_control", "What kind of possession produced that control is separated in {next}.")
def _pitch_control(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"Touches: {f.home.name} {n0(f.home.touches)}, {f.away.name} {n0(f.away.touches)}. "
        f"Possessions: {f.home.possessions} and {f.away.possessions}, lasting "
        f"{n1(f.home.avg_possession_seconds)} and {n1(f.away.avg_possession_seconds)} seconds and "
        f"carrying {n2(f.home.avg_possession_passes)} and {n2(f.away.avg_possession_passes)} "
        f"passes each.",
        f"Average furthest point reached per possession was {n1(f.home.avg_max_x)} for "
        f"{f.home.name} and {n1(f.away.avg_max_x)} for {f.away.name}. Two sides can share the "
        f"ball evenly and still finish their possessions twenty metres apart, and that is the "
        f"number a coach can act on.",
    ]


@writes("sequence_types", "Which of those sequences produced the goals is what {next} traces.")
def _sequence_types(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {s.possessions} possessions — {s.long_sequences} of six passes or more, "
            # "Fast break" is the provider's own flag, much stricter than the
            # transitions counted elsewhere; unnamed, "0 fast breaks" beside
            # "43 transitions" read as a contradiction.
            f"{s.short_sequences} of two or fewer, and {s.fastbreaks} the data provider "
            f"flagged as fast breaks."
        )
    breaker = max(f.sides, key=lambda s: s.fastbreaks)
    other = f.other(breaker)
    if breaker.fastbreaks > other.fastbreaks:
        out.append(
            f"{breaker.name} produced {breaker.fastbreaks} fast breaks to {other.fastbreaks}."
        )
    direct, patient = sorted(f.sides, key=lambda s: s.directness, reverse=True)
    if direct.directness - patient.directness >= 8:
        line = (
            f"{direct.name} travelled in straighter lines (directness {n1(direct.directness)} "
            f"against {n1(patient.directness)})"
        )
        # Only call directness a symptom when it came with fewer chances.
        if direct.xg < patient.xg:
            line += ", and being the more direct side while creating less is usually a symptom rather than a plan"
        out.append(line + ".")
    return out


@writes("goal_origins", "What set those moves off is the last mechanism to check, in {next}.")
def _goal_origins(v: Visual, f: MatchFacts) -> list[str]:
    if not f.goals:
        return ["No goals were scored, so the chart carries the shot origins instead."]
    out = []
    for goal in f.goals:
        if goal.get("own_goal"):
            out.append(f"{minute(goal['minute'])} {goal['player']} ({_credit(goal)}).")
            continue
        descriptor = []
        if goal["set_piece"]:
            descriptor.append("from a set piece")
        if goal["header"]:
            descriptor.append("with the head")
        if goal["penalty"]:
            descriptor.append("from the spot")
        if goal["big_chance"]:
            descriptor.append("from a clear chance")
        # The feed does not always record which part of the body the ball was
        # struck with, and "foot" as the fallback was a guess printed as a fact.
        body = goal["body"].lower()
        if body and body not in {"head"} and not goal["header"]:
            descriptor.append(f"struck with the {body.replace('foot', ' foot').strip()}")
        tail = (", " + listed(descriptor)) if descriptor else ""
        out.append(
            f"{minute(goal['minute'])} {goal['player']} ({goal['team']}) — {n2(goal['xG'])} "
            f"expected goals{tail}."
        )
    values = [g["xG"] for g in f.goals if not g.get("own_goal")]
    if not values:
        return out
    out.append(
        f"{_spelled(len(values)).capitalize()} {'finish' if len(values) == 1 else 'finishes'} "
        f"worth {listed([n2(x) for x in values])}. Goals are rarely "
        f"scored from a side's best chances; they are scored from the chances that arrive at the "
        f"right moment, which is why the chance count and the scoreline disagree so often."
    )
    return out


@writes(
    "press_triggers", "From the team the report now turns to the individuals, starting with {next}."
)
def _press_triggers(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {s.high_regains} high regains, {s.counterpress_regains} counterpress "
            f"regains from {s.counterpress_attempts} attempts "
            f"({pct(s.counterpress_success_rate)}), returning {n2(s.regain_xg)} expected goals."
        )
    if f.errors:
        out.append(
            "Errors under pressure: "
            + listed([f"{e['player']} ({e['team']}) {minute(e['minute'])}" for e in f.errors])
            + "."
        )
    return out


def _scatter(v: Visual, f: MatchFacts, fallback: str) -> list[str]:
    """The three player scatters ship their own reading in the manifest."""
    stored = f.chart_readings.get(v.path.name) or {}
    reading = str(stored.get("reading") or "").strip()
    method = str(stored.get("method") or "").strip()
    out = [reading] if reading else [fallback]
    if method:
        out.append(f"Method: {method}")
    return out


@writes(
    "player_progression_creation",
    "The same players measured on involvement rather than progression appear in {next}.",
)
def _progression_creation(v: Visual, f: MatchFacts) -> list[str]:
    return _scatter(v, f, "Progressive actions on one axis, the value they created on the other.")


@writes(
    "player_involvement_value",
    "Volume and quality of shooting is the third of these comparisons, in {next}.",
)
def _involvement_value(v: Visual, f: MatchFacts) -> list[str]:
    return _scatter(v, f, "Touches on one axis, added threat on the other.")


@writes(
    "player_shot_quality",
    "From the players the report returns to the possessions themselves, in {next}.",
)
def _shot_quality(v: Visual, f: MatchFacts) -> list[str]:
    return _scatter(v, f, "Shot volume on one axis, average chance quality on the other.")


@writes(
    "possession_speed_value",
    "How quickly each side moved after winning the ball is measured in {next}.",
)
def _possession_speed(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"Short possessions of two passes or fewer numbered {f.home.short_sequences} for "
        f"{f.home.name} and {f.away.short_sequences} for {f.away.name}; sequences of six or more "
        f"ran {f.home.long_sequences} and {f.away.long_sequences}.",
        f"The practical reading is not that longer sequences are better. It is that a sequence is "
        f"worth what it finishes near: {f.home.name} ended its possessions at an average of "
        f"{n1(f.home.avg_max_x)} up the pitch and {f.away.name} at {n1(f.away.avg_max_x)}.",
    ]


@writes(
    "regain_speed",
    "Where those moves stopped is the question the final chapter answers, beginning with {next}.",
)
def _regain_speed(v: Visual, f: MatchFacts) -> list[str]:
    fast = min(f.sides, key=lambda s: s.avg_seconds_to_third if s.avg_seconds_to_third else 999)
    slow = f.other(fast)
    return [
        f"Average time to reach the final third: {n1(fast.avg_seconds_to_third)} seconds for "
        f"{fast.name} against {n1(slow.avg_seconds_to_third)} for {slow.name}. "
        f"{fast.reached_third} of {fast.possessions} possessions got there "
        f"({ratio(fast.reached_third, fast.possessions)}), against {slow.reached_third} of "
        f"{slow.possessions} ({ratio(slow.reached_third, slow.possessions)}).",
        f"The clock matters more than the count. Arriving in {n1(fast.avg_seconds_to_third)} "
        f"seconds means arriving while the opposition is still recovering shape; arriving in "
        f"{n1(slow.avg_seconds_to_third)} means arriving to a block that is already set. That "
        f"single difference is most of the gap between {fast.box_entries} box entries and "
        f"{slow.box_entries}.",
    ]


@writes("possession_funnel", "Which route those entries came down is the subject of {next}.")
def _funnel(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        if s.funnel:
            out.append(
                f"{s.name}: "
                + " → ".join(n0(x) for x in s.funnel)
                + " (possessions; reached the final third; touched the ball in the box; "
                "shot from there; on target)."
            )
    # The funnel's box stage counts possessions with any touch in the box,
    # dribbles and loose balls included, so it is larger than the box-entry
    # count (completed passes into the box). Say so, or 23 here beside 6 on the
    # box-entry board reads as a contradiction.
    if any(len(s.funnel) >= 3 and s.funnel[2] != s.box_entries for s in f.sides):
        out.append(
            "The box stage counts possessions with any touch in the penalty area, so it runs higher "
            "than the box-entry figures, which count only completed passes into the box."
        )
    drops = []
    for s in f.sides:
        if len(s.funnel) >= 5 and s.funnel[1]:
            stages = [1.0 - s.funnel[i + 1] / s.funnel[i] if s.funnel[i] else 0.0 for i in range(4)]
            drops.append((s, stages))
    # Only claim a shared bottleneck when final third -> box really is the
    # largest fall for both sides; it used to be asserted for every match.
    if drops and all(max(range(4), key=lambda i: st[i]) == 1 for _, st in drops):
        out.append(
            "The largest fall for both sides is the same one — final third to box ("
            + listed([f"{s.name} {pct(100 * st[1], 0)}" for s, st in drops])
            + "). A shared bottleneck means the difference between them is not where attacks "
            "stop but how many arrived at the bottleneck in the first place."
        )
    return out


@writes("entry_routes", "What each side paid for losing the ball is measured in {next}.")
def _entry_routes(v: Visual, f: MatchFacts) -> list[str]:
    # route_entries is nought for both sides whenever the classifier finds no
    # route it recognises, and the paragraph then read "Arsenal: 0 recorded
    # entries, 0 followed by a shot in the same possession (n/a)" twice --
    # a board describing itself as having no content. Say that once, plainly.
    if not any(s.route_entries for s in f.sides):
        return [
            "No entry could be assigned a route on this fixture, so the board has "
            "nothing to separate. The entries themselves are counted on the box-entry "
            "figures; what is missing here is the classification of how each one "
            "arrived, not the arrivals."
        ]
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {s.route_entries} recorded entries, {s.route_entries_with_shot} followed "
            f"by a shot in the same possession ({ratio(s.route_entries_with_shot, s.route_entries)})."
        )
    low, high = sorted(f.sides, key=lambda s: s.route_entries)
    # Only a real gap in entries is a "problem", and the crossing clause has to
    # follow the crossing: Milan found a teammate with 6 of 11 and were still
    # told their entries "could not be converted".
    if high.route_entries < 1.5 * max(low.route_entries, 1):
        return out
    sentence = (
        f"{possessive(low.name)} gap is in the first number rather than the second: "
        f"the side was not entering and failing, it was not entering."
    )
    if low.crosses >= 5:
        rate = low.completed_crosses / low.crosses
        if rate < 0.3:
            sentence += (
                f" When it did go wide, the delivery rarely arrived — {low.completed_crosses} "
                f"of {low.crosses} crosses found a teammate."
            )
        elif rate >= 0.45:
            sentence += (
                f" The delivery itself was not the issue — {low.completed_crosses} of "
                f"{low.crosses} crosses found a teammate."
            )
    out.append(sentence)
    return out


@writes(
    "loss_consequences", "The last thing to check is whether the changes moved any of it: {next}."
)
def _loss_consequences(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {s.losses} open-play losses, {s.losses_to_third} followed by the "
            f"opponent in the final third, {s.losses_to_box} in the box and {s.losses_to_shot} by "
            f"a shot within twelve seconds, worth {n2(s.loss_xg_conceded)} in total."
        )
    cheap = min(f.sides, key=lambda s: s.loss_xg_conceded)
    dear = f.other(cheap)
    if cheap.losses >= dear.losses:
        out.append(
            f"{cheap.name} gave the ball away more often than {dear.name} and paid roughly "
            f"{times(dear.loss_xg_conceded, max(cheap.loss_xg_conceded, 0.01))} less for it. The "
            f"instruction that follows is not to lose the ball less: it is to lose it where the "
            f"team is organised to cover."
        )
    return out


@writes("substitution_windows", "That closes the chart set; the players who decided it come next.")
def _substitution_windows(v: Visual, f: MatchFacts) -> list[str]:
    # The board used to compare equal windows either side of each change, and
    # skipped every half-time change for want of a "before" in the period --
    # Juventus's whole winning bench went undescribed. It now reads what each
    # substitute produced after coming on.
    bench = f.bench
    out = []
    if bench is not None and len(bench):
        for team in f.sides:
            mine = bench[bench["team_id"].astype(float).astype(int) == team.team_id]
            if mine.empty:
                continue
            goals, assists = int(mine["goals"].sum()), int(mine["assists"].sum())
            made = listed(
                [
                    f"{r['player']} for {r['replaced']} on {minute(int(float(r['minute'])))}"
                    if str(r.get("replaced") or "") not in ("", "nan")
                    else f"{r['player']} on {minute(int(float(r['minute'])))}"
                    for _, r in mine.iterrows()
                ]
            )
            line = f"{team.name} made {len(mine)} change{'' if len(mine) == 1 else 's'}: {made}."
            decisive = mine[(mine["goals"] > 0) | (mine["assists"] > 0)]
            if len(decisive):
                line += (
                    " "
                    + listed(
                        [
                            f"{r['player']} came on and "
                            + listed(
                                ([f"scored {int(r['goals'])}"] if r["goals"] else [])
                                + ([f"set up {int(r['assists'])}"] if r["assists"] else [])
                            )
                            for _, r in decisive.iterrows()
                        ]
                    )
                    + (
                        f", so the bench accounted for {goals + assists} of the side's goal involvements."
                        if goals + assists > 1
                        else "."
                    )
                )
            else:
                line += (
                    f" Together the substitutes produced {float(mine['xG'].sum()):.2f} expected goals "
                    f"and set up {float(mine['xA'].sum()):.2f} more, without a goal or an assist."
                )
            out.append(line)
    else:
        changes = [s for s in f.substitutions if s["direction"] == "on"]
        if changes:
            out.append(
                "Changes made: "
                + listed([f"{c['player']} {minute(c['minute'])} ({c['team']})" for c in changes])
                + "."
            )
        else:
            out.append("Neither side made a substitution.")
    out.append(
        "What a substitute produces is not a measured substitution effect. Score state moves at "
        "the same time, and in a match settled early the changes are usually made to hold a "
        "result rather than to alter one."
    )
    return out


# A count of one, printed as a plural
# ----------------------------------------------------------------------
#
# Thirty f-strings in this module write a number and a noun -- "{s.shots}
# shots", "{p['interceptions']} interceptions" -- and a match where the number
# came out as one printed "1 shots". Inflecting at each site means thirty
# chances to miss one and thirty more every time a writer is added.
#
# The paragraph is normalised once instead, after it is assembled. The nouns
# this module uses are all regular, and the three shapes below cover them:
# "entries" and "recoveries" lose "ies" for "y", "crosses" and "losses" lose
# "es", everything else loses its "s". A qualifier after the noun -- "1 tackles
# won" -- is left alone because only the noun is wrong.
# The rule lives in prose_hygiene, which applies it to every document rather
# than to this module's paragraphs alone. It was copied here first and the two
# copies then drifted: the list of words that end in "s" without being plurals
# grew there and not here, so this copy still wrote "1 bonu", "1 focu" and
# "1 statu". Importing it means the exception list has one home.
from football_analysis.prose.prose_hygiene import one_reads_singular  # noqa: E402,F401


# A label whose list came back empty
# ----------------------------------------------------------------------
#
# Five writers build a sentence as `"Label: " + listed(items) + "."`, and
# listed([]) is the empty string, so a fixture with nothing to list shipped
# "Arsenal:. Coventry:." and "Most-used targets:." and "Highest positive
# expected threat on the pitch:." -- a label, a colon and a full stop with the
# sentence missing from between them.
#
# Fixing each writer means five places to get right and a sixth every time one
# is added. A paragraph that is nothing but its own label carries no
# information whoever wrote it, so it is dropped here instead.
_LABEL_ONLY = re.compile(r"^[^:]{1,80}:\s*[.;,]?\s*$")


def _carries_nothing(text: str) -> bool:
    return bool(_LABEL_ONLY.match(text.strip()))


def _team_extra_row(f: MatchFacts, key: str) -> dict[str, float]:
    """Read optional enriched metrics row for one side from team_advanced_metrics.csv."""
    import pandas as _pd

    path = Path(f.directory) / "team_advanced_metrics.csv"
    if not path.exists():
        return {}
    try:
        df = _pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return {}
    if "side" in df.columns:
        sub = df[df["side"].astype(str).str.lower() == key]
    else:
        side = f.home if key == "home" else f.away
        sub = df[df["team"].astype(str) == side.name]
    if sub.empty:
        return {}
    row = sub.iloc[0]
    out: dict[str, float] = {}
    for col, val in row.items():
        try:
            num = float(val)
            if num == num:
                out[str(col)] = num
        except (TypeError, ValueError):
            continue
    return out


@writes(
    "creation_corridors",
    "From creation pockets outside the box to the exact shooting locations inside it: {next}.",
)
def _creation_corridors(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for side, key in ((f.home, "home"), (f.away, "away")):
        r = _team_extra_row(f, key)
        if not r or "half_space_passes" not in r:
            continue
        out.append(
            f"{side.name} completed {n0(r.get('half_space_passes', 0))} passes into the half-spaces "
            f"({n0(r.get('left_half_space_passes', 0))} left, {n0(r.get('right_half_space_passes', 0))} right) "
            f"alongside {n0(r.get('zone14_passes', 0))} completed passes into central Zone Fourteen."
        )
    if not out:
        for s in f.sides:
            out.append(f"{s.name}: {count(s.zone14_passes, 'pass')} into central Zone Fourteen.")
    out.append(
        "Read both half-pitch corridor maps by comparing left half-space, Zone Fourteen and right "
        "half-space volume alongside diamond markers for cutbacks and through-balls attacking up the page."
    )
    return out


@writes(
    "shot_zones_map",
    "Those shot locations explain what each attack produced; {next} examines high turnovers forced.",
)
def _shot_zones_map(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for side, key in ((f.home, "home"), (f.away, "away")):
        r = _team_extra_row(f, key)
        if not r or "npxG" not in r:
            continue
        out.append(
            f"{side.name} posted {n2(r.get('npxG', 0.0))} non-penalty xG: "
            f"{count(r.get('small_box_shots', 0), 'effort')} in the six-yard box ({n2(r.get('small_box_xg', 0.0))}), "
            f"{count(r.get('box_shots', 0), 'shot')} in the penalty area overall ({n2(r.get('box_xg', 0.0))}) "
            f"and {count(r.get('out_of_box_shots', 0), 'attempt')} from distance ({n2(r.get('out_of_box_xg', 0.0))}), "
            f"including {count(r.get('headed_shots', 0), 'header')} and "
            f"{count(r.get('first_touch_shots', 0), 'first-touch effort')}."
        )
    if not out:
        for s in f.sides:
            out.append(f"{s.name} took {count(s.shots, 'shot')} worth {n2(s.xg)} expected goals.")
    out.append(
        "Shading separates the six-yard area, remaining eighteen-yard box and outside box; marker shapes "
        "distinguish headers from first-touch shots and gold rings highlight goals."
    )
    return out


@writes(
    "high_turnovers_errors",
    "The high-press turnovers and error balance lead directly into {next}.",
)
def _high_turnovers_errors(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for side, key in ((f.home, "home"), (f.away, "away")):
        r = _team_extra_row(f, key)
        if not r or "high_turnovers" not in r:
            continue
        out.append(
            f"{side.name} forced {count(r.get('high_turnovers', 0), 'high turnover')} in the attacking third, "
            f"{n0(r.get('high_turnovers_to_shot', 0))} leading to a shot worth {n2(r.get('high_turnover_xG', 0.0))} xG, "
            f"while recording {count(r.get('errors', 0), 'defensive error')} ({n0(r.get('errors_to_shot', 0))} ending in a shot)."
        )
    if not out:
        for s in f.sides:
            out.append(
                f"{s.name}: {count(s.high_regains, 'high regain')}, {n0(s.high_regain_shots)} ending in a shot."
            )
    out.append(
        "Dashed links trace attacking-third recoveries directly to resulting shots and goals alongside "
        "opponent mistakes forced near goal."
    )
    return out


@writes(
    "pressing_timeline",
    "Which spells of pressure produced high turnovers and defensive errors follows in {next}.",
)
def _pressing_timeline(v: Visual, f: MatchFacts) -> list[str]:
    out = [
        f"{s.name} finished with a match PPDA of {n1(s.ppda)} and {count(s.high_regains, 'high regain')}."
        for s in f.sides
    ]
    out.append(
        "Read the fifteen-minute PPDA curves against the scoreboard: lower bars indicate tighter pressing "
        "pressure on opponent build-up during that match spell."
    )
    return out


@writes(
    "control_and_points",
    "Dead-ball contributions to that chance balance appear next in {next}.",
)
def _control_and_points(v: Visual, f: MatchFacts) -> list[str]:
    out = [
        f"{f.home.name} ({n2(f.home.xg)} xG from {count(f.home.shots, 'shot')}) against "
        f"{f.away.name} ({n2(f.away.xg)} xG from {count(f.away.shots, 'shot')}) — shot-by-shot simulation "
        "estimates expected points and match control share across minutes.",
        "Compare the expected-points margin beside actual league points to separate underlying chance quality "
        "from single-match finishing variance.",
    ]
    return out


DEFAULT_HANDOFF = "That leads into {next}."


def paragraphs_for(visual: Visual, facts: MatchFacts, next_visual: Visual | None) -> list[str]:
    """The prose under one chart, ending on the sentence that opens the next."""
    writer = WRITERS.get(visual.slug)
    if writer is not None:
        body = writer(visual, facts)
    else:
        stored = facts.chart_readings.get(visual.path.name) or {}
        reading = str(stored.get("reading") or "").strip()
        method = str(stored.get("method") or "").strip()
        body = (
            [reading]
            if reading
            else [
                f"{visual.title} is exported with the package; the figure carries its own title, "
                f"subtitle and footer, which state the denominator and the limitation."
            ]
        )
        if method:
            body.append(f"Method: {method}")
    body = [one_reads_singular(text) for text in body if text and not _carries_nothing(str(text))]
    if next_visual is not None:
        template = HANDOFFS.get(visual.slug, DEFAULT_HANDOFF)
        # Named, not numbered: the article reorders the boards, so "figure 05"
        # pointed at a number the reader never saw in sequence.
        label = f"the {next_visual.title.lower()}"
        body.append(template.format(next=label))
    return body
