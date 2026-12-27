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
        title = f"{title}: {side.name}"
    if half:
        title = f"{title}, {half} half"
    return Visual(path=path, number=number, slug=slug, side=side, half=half, title=title)


# ----------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------
WRITERS: dict[str, callable] = {}


def writes(slug: str):
    def register(function):
        WRITERS[slug] = function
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
        return "It came early, so the totals cover only a short spell played at 0-0."
    return (
        "That put one side ahead; the score-state splits further on separate those "
        "minutes from the level ones."
    )


@writes("xg_flow")
def _xg_flow(v: Visual, f: MatchFacts) -> list[str]:
    lead, trail = _sides_by(f, "xg")
    opener = f.goals[0] if f.goals else None
    out = [
        f"{lead.name} finished on "
        f"{n2(lead.xg)} expected goals from {lead.shots} shots, {trail.name} on "
        f"{n2(trail.xg)} from {trail.shots}. " + _where_the_xg_gap_came_from(lead, trail)
    ]
    if opener and opener.get("own_goal"):
        out.append(
            f"{opener['team']} went ahead on "
            f"{minute(opener['minute'])} through an own goal by {opener['player']}, which adds "
            f"nothing to their curve. " + _what_the_opener_framed(opener["minute"])
        )
    elif opener:
        scorer_side = f.side(opener["side"])
        out.append(
            f"{opener['player']} scored first, for "
            f"{scorer_side.name} on {minute(opener['minute'])}, from a chance worth "
            f"{n2(opener['xG'])} expected goals"
            + (" at a set piece" if opener["set_piece"] else f" ({_chance_kind(opener['xG'])})")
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
            f"{lead.name} had more shots and better ones "
            f"({n2(lead.xg_per_shot)} expected goals a shot against {n2(trail.xg_per_shot)})."
        )
    if more_shots:
        return (
            f"The gap is volume: the average shot was worth about the same, "
            f"{n2(lead.xg_per_shot)} expected goals against {n2(trail.xg_per_shot)}, and "
            f"{lead.name} had more of them."
        )
    if better_shots:
        return (
            f"The gap is quality: {n2(lead.xg_per_shot)} expected goals "
            f"per shot against {n2(trail.xg_per_shot)}."
        )
    return (
        f"Neither volume nor quality separates them much "
        f"({n2(lead.xg_per_shot)} a shot against {n2(trail.xg_per_shot)})."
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


@writes("shot_map")
def _shot_map(v: Visual, f: MatchFacts) -> list[str]:
    s = v.side
    other = f.other(s)
    shots = [x for x in f.shots if x["side"] == s.key]
    big = [x for x in shots if x["big_chance"]]
    scored_big = [x for x in big if x in f.goals]
    out = [
        f"{s.name} took {s.shots} shots: {s.on_target} on target, {s.blocked} blocked and "
        f"{s.off_target} off."
    ]
    if big:
        detail = listed([f"{x['player']} {minute(x['minute'])} ({n2(x['xG'])})" for x in big])
        taken = len(scored_big)
        if len(big) == 1:
            outcome = "It was taken." if taken else "It was not taken."
        else:
            outcome = (
                f"{'None' if not taken else taken} of them {'was' if taken == 1 else 'were'} taken."
            )
        out.append(f"{count(len(big), 'clear chance')}: {detail}. {outcome}")
    else:
        out.append(
            f"No chance on the map was flagged as clear-cut, and the average shot was worth "
            f"{n2(s.xg_per_shot)} expected goals."
        )
    out.append(f"{other.name} had {other.shots} shots worth {n2(other.xg)}.")
    return out


@writes("pass_network")
def _pass_network(v: Visual, f: MatchFacts) -> list[str]:
    s, half = v.side, v.half or "first"
    data = s.half.get(half, {})
    other_half = "second" if half == "first" else "first"
    previous = s.half.get(other_half, {})
    out = [
        f"{s.name} played {n0(data.get('passes', 0))} passes in the {half} half and completed "
        f"{n0(data.get('completed', 0))}. Each player sits at the average position of his touches"
        + (f"; the team sheet said {s.formation}." if s.formation else ".")
    ]
    produced = (
        f"{n0(data.get('shots', 0))} shots worth {n2(data.get('xG', 0.0))} expected goals "
        f"and {n0(data.get('box_entries', 0))} entries into the box"
    )
    if half == "first":
        out.append(f"The half produced {produced}.")
    else:
        out.append(
            f"The half produced {produced}, after "
            f"{n2(previous.get('xG', 0.0))} expected goals from "
            f"{n0(previous.get('passes', 0))} passes before the interval."
        )
    return out


@writes("xt_map")
def _xt_map(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    lanes = s.lane_left + s.lane_centre + s.lane_right
    dominant = max(
        (("left", s.lane_left), ("centre", s.lane_centre), ("right", s.lane_right)),
        key=lambda pair: pair[1],
    )
    out = [
        f"{possessive(s.name)} sequence threat totalled {n2(s.sequence_xt)} against "
        f"{n2(other.sequence_xt)} for {other.name}."
    ]
    if lanes:
        out.append(
            f"Of the {lanes} passes that carried {s.name} into the final third, "
            f"{dominant[1]} went down the {dominant[0]} ({ratio(dominant[1], lanes)}). The full "
            f"split was left {s.lane_left}, centre {s.lane_centre}, right {s.lane_right}."
        )
    out.append(
        f"{s.name} reached the final third in {n1(s.avg_seconds_to_third)} seconds on average "
        f"and touched the ball {s.final_third_touches} times there."
    )
    return out


@writes("pass_map")
def _pass_map(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    forward_share = ratio(s.forward_passes, s.passes)
    return [
        f"{s.name} played {n0(s.passes)} passes at an average of {n1(s.avg_pass_length)} metres, "
        f"{s.forward_passes} of them forward ({forward_share}) and {s.long_passes} of "
        f"30 metres or more.",
        f"They needed {n1(s.avg_seconds_to_third)} seconds on average to reach the final third; "
        f"{other.name} needed {n1(other.avg_seconds_to_third)}.",
    ]


@writes("goalkeeper_saves")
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
                f"{handled} of the saves were held or pushed somewhere safe, and "
                f"{went_back} went straight back to an attacker."
            )
    blocker = max(f.sides, key=lambda s: s.outfield_blocks)
    if blocker.outfield_blocks:
        out.append(
            f"{possessive(blocker.name)} outfield players blocked "
            f"{count(blocker.outfield_blocks, 'attempt')} in front of the goalkeeper, and "
            f"{count(f.other(blocker).blocked, 'shot')} by {f.other(blocker).name} "
            f"{'was' if f.other(blocker).blocked == 1 else 'were'} blocked in total."
        )
    return out


@writes("zone14")
def _zone14(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    return [
        f"{s.name} had {s.zone14_touches} touches and {s.zone14_passes} passes in the strip "
        f"directly in front of the box. They entered the box {s.box_entries} times, and "
        f"{s.box_entries_to_shot} of those entries led to a shot.",
        f"{other.name} had {other.zone14_touches} touches in the same "
        f"strip and {other.box_entries} box entries, {other.box_entries_to_shot} of them "
        f"leading to a shot.",
    ]


@writes("xt_per_minute")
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
        out.append("By scoreline: " + "; ".join(states) + ".")
    return out


@writes("progressive")
def _progressive(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    ranked = sorted(s.players, key=lambda p: p["progressive_passes"], reverse=True)[:3]
    lead = ranked[0] if ranked else None
    out = [
        f"{s.name} played {s.progressive_passes} progressive passes against "
        f"{other.progressive_passes}, and completed {s.deep_completions} of them deep enough to "
        f"count as a deep completion. {other.name} managed {other.deep_completions}."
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
        out.append(f"{listed([p['name'] for p in carriers])} played theirs from the back line.")
    return out


@writes("defensive_activity")
def _defensive_activity(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    stoppers = sorted(
        s.players,
        key=lambda p: p["clearances"] + p["tackles_won"] + p["interceptions"],
        reverse=True,
    )[:2]
    out = [
        f"{s.name} made {s.def_actions} defensive actions: {s.def_actions_high} in the attacking third, "
        f"{s.def_actions_mid} in the middle and {s.def_actions_low} in its own. It won the ball "
        f"on average {s.ball_won_height_m:.0f} m from its own goal."
    ]
    if stoppers:
        detail = listed(
            [
                f"{p['name']} ({p['clearances']} clearances, {p['tackles_won']} tackles won, "
                f"{p['interceptions']} interceptions)"
                for p in stoppers
            ]
        )
        out.append(f"The busiest defenders were {detail}.")
    out.append(
        f"{s.name} lost the ball {s.losses} times in open "
        f"play; {s.losses_to_third} of those losses had the opponent in the final third within "
        f"twelve seconds, {s.losses_to_box} in the box, and {s.losses_to_shot} produced a shot, "
        f"worth {n2(s.loss_xg_conceded)} in total. {other.name} lost it {other.losses} times for "
        f"{n2(other.loss_xg_conceded)}."
    )
    return out


@writes("dominating_zones")
def _dominating_zones(v: Visual, f: MatchFacts) -> list[str]:
    tilt_lead, tilt_trail = _sides_by(f, "field_tilt")
    return [
        f"Field tilt, each side's share of the completed passes into the final third, was "
        f"{pct(tilt_lead.field_tilt, 0)} to "
        f"{tilt_lead.name} against {pct(tilt_trail.field_tilt, 0)}. Possession was "
        f"{pct(f.home.possession_share)} to {f.home.name} and "
        f"{pct(f.away.possession_share)} to {f.away.name}.",
        f"{f.home.name} had {pct(f.home.touch_def_pct, 0)} of its touches in the defensive third, "
        f"{pct(f.home.touch_mid_pct, 0)} in the middle and {pct(f.home.touch_att_pct, 0)} in the "
        f"attacking third; "
        f"{f.away.name} {pct(f.away.touch_def_pct, 0)}, {pct(f.away.touch_mid_pct, 0)} and "
        f"{pct(f.away.touch_att_pct, 0)}. Deep completions finished "
        f"{f.home.deep_completions} to {f.away.deep_completions}.",
    ]


@writes("box_entries")
def _box_entries(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    first = s.half.get("first", {}).get("box_entries", 0)
    second = s.half.get("second", {}).get("box_entries", 0)
    creators = sorted(s.players, key=lambda p: p["box_entries"], reverse=True)[:3]
    out = [
        f"{s.name} entered the box {s.box_entries} times, {n0(first)} before the interval and "
        f"{n0(second)} after, and {s.box_entries_to_shot} of "
        f"those entries led to a shot."
    ]
    if creators and creators[0]["box_entries"]:
        out.append(
            "Most entries: "
            + listed([f"{p['name']} {p['box_entries']}" for p in creators if p["box_entries"]])
            + "."
        )
    out.append(
        f"{other.name} entered {other.box_entries} times, with "
        f"{other.box_entries_to_shot} leading to a shot."
    )
    return out


@writes("high_regains")
def _high_regains(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    return [
        f"{s.name} won the ball back {s.regains} times in all, {s.high_regains} of them high up "
        f"the pitch, and {s.counterpress_regains} of {s.counterpress_attempts} counterpressing "
        f"attempts came off ({pct(s.counterpress_success_rate)}). Those regains were worth "
        f"{n2(s.regain_xg)} expected goals and {n2(s.regain_xt)} of threat.",
        f"{possessive(other.name)} counterpress came off {pct(other.counterpress_success_rate)} of "
        f"the time, and its regains were worth {n2(other.regain_xg)} expected goals.",
    ]


@writes("pass_targets")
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
    return [
        lead + f"{s.name} attempted {s.crosses} crosses and completed {s.completed_crosses} "
        f"({ratio(s.completed_crosses, s.crosses)})."
    ]


@writes("ppda_pressing")
def _ppda(v: Visual, f: MatchFacts) -> list[str]:
    presser = min(f.sides, key=lambda s: s.ppda if s.ppda else 999)
    other = f.other(presser)
    return [
        f"PPDA, the opposition passes allowed per defensive action, was {n2(f.home.ppda)} for "
        f"{f.home.name} and {n2(f.away.ppda)} for {f.away.name}. Lower is more aggressive, so "
        f"{presser.name} pressed harder.",
        f"{presser.name} needed "
        f"{n1(presser.avg_seconds_to_third)} seconds to reach the final third; {other.name} "
        f"needed {n1(other.avg_seconds_to_third)}.",
        f"Build-up attempts that succeeded: {presser.name} {presser.build_up_successes} of "
        f"{presser.build_up_attempts} ({pct(presser.build_up_success_rate)}), {other.name} "
        f"{other.build_up_successes} of {other.build_up_attempts} "
        f"({pct(other.build_up_success_rate)}).",
    ]


@writes("transition_outcomes")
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
        f"Going the other way, {safer.name} lost the ball after reaching the final third "
        f"{safer.rest_defence_exposures} times, and {safer.rest_defence_dangerous} of those "
        f"turned into a dangerous counter ({pct(safer.rest_defence_vulnerability)}); "
        f"for {exposed.name} it was {exposed.rest_defence_dangerous} from "
        f"{exposed.rest_defence_exposures} ({pct(exposed.rest_defence_vulnerability)})."
    )
    return out


@writes("game_state_splits")
def _game_state(v: Visual, f: MatchFacts) -> list[str]:
    lines = []
    for s in f.sides:
        for label in ("trailing", "drawing", "leading"):
            bucket = s.states.get(label) or {}
            if not bucket.get("minutes"):
                continue
            lines.append(
                f"{s.name} {label} ({n0(bucket['minutes'])} min): "
                f"{count(bucket.get('spell_shots', 0), 'shot')}, "
                f"{n2(bucket.get('spell_xG', 0.0))} xG, "
                f"{count(bucket.get('spell_box_entries', 0), 'box entry', 'box entries')}"
            )
    if not lines:
        # No spell long enough to split. The lead-in shipped on its own as
        # "Output held against the scoreline at the time:" -- a colon with
        # nothing after it.
        return [
            "No score state lasted long enough to compare: the match was played at one "
            "scoreline for effectively all of it."
        ]
    out = ["Output by the scoreline at the time:"] + [f"• {line}" for line in lines]
    best = None
    for s in f.sides:
        bucket = s.states.get("trailing") or {}
        if bucket.get("minutes"):
            rate = bucket.get("spell_xG", 0.0) / max(bucket["minutes"], 1) * 90
            if best is None or rate > best[1]:
                best = (s, rate, bucket)
    # A rate per ninety from a few minutes behind is one shot multiplied by
    # thirty, so it is only printed for a spell long enough to have a rate.
    if best and best[2]["minutes"] >= 15:
        s, rate, bucket = best
        out.append(
            f"When behind, {s.name} created {n2(bucket.get('spell_xG', 0.0))} expected goals in "
            f"{n0(bucket['minutes'])} minutes, a rate of {n2(rate)} per ninety."
        )
    return out


@writes("player_sequence_leaders")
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
                f"{high.name} players."
            )
    return out


@writes("match_momentum")
def _momentum(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    if f.goals:
        for goal in f.goals:
            if goal.get("own_goal"):
                out.append(f"{minute(goal['minute'])}: {goal['player']} ({_credit(goal)}).")
                continue
            out.append(
                f"{minute(goal['minute'])}: {goal['player']} ({goal['team']}), "
                f"{n2(goal['xG'])} xG"
                + (", set piece" if goal["set_piece"] else "")
                + (", clear chance" if goal["big_chance"] else "")
                + "."
            )
    post = [x for x in f.shots if x["type"] == "ShotOnPost"]
    if post:
        hit = post[0]
        out.append(
            f"{hit['player']} hit the frame for {hit['team']} on "
            f"{minute(hit['minute'])}, from a chance worth {n2(hit['xG'])}."
        )
    if f.errors:
        out.append(
            "Recorded errors: "
            + listed([f"{e['player']} ({e['team']}) {minute(e['minute'])}" for e in f.errors])
            + "."
        )
    return out or ["No goal, woodwork or recorded error marks the trace."]


@writes("set_pieces")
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
            f"{goal['player']} scored from one on {minute(goal['minute'])}, from a chance worth "
            f"{n2(goal['xG'])}."
        )
        if loser.set_piece_xg > goal["xG"] and not any(
            g["side"] == loser.key for g in set_piece_goals
        ):
            out.append(
                f"{loser.name} had {n2(loser.set_piece_xg)} of set-piece value from "
                f"{loser.set_piece_shots} shots and scored none of them."
            )
    return out


@writes("defensive_shape")
def _defensive_shape(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"Average distance from their own goal at which the ball was won: {f.home.name} "
        f"{f.home.ball_won_height_m:.0f} m, {f.away.name} {f.away.ball_won_height_m:.0f} m. "
        f"{f.home.name} made {f.home.def_actions_high} defensive actions in the attacking third, "
        f"{f.home.def_actions_mid} in the middle and "
        f"{f.home.def_actions_low} in their own; {f.away.name} made {f.away.def_actions_high}, "
        f"{f.away.def_actions_mid} and {f.away.def_actions_low}.",
        f"Aerial duels finished {f.home.aerials_won} to {f.away.aerials_won} and fouls "
        f"{f.home.fouls} to {f.away.fouls}. {f.home.name} had {count(f.home.cards, 'card')} and "
        f"{f.away.name} {count(f.away.cards, 'card')}.",
    ]


@writes("playing_through")
def _playing_through(v: Visual, f: MatchFacts) -> list[str]:
    s, other = v.side, f.other(v.side)
    total = s.lane_left + s.lane_centre + s.lane_right
    ranked = sorted(
        (("left", s.lane_left), ("centre", s.lane_centre), ("right", s.lane_right)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return [
        f"{s.name} entered the final third {total} times through the lanes: "
        f"{s.lane_left} left, {s.lane_centre} centre, {s.lane_right} right. The heaviest lane was "
        f"the {ranked[0][0]}, carrying {ratio(ranked[0][1], total)} of the side's entries.",
        f"{other.name} had {other.lane_left + other.lane_centre + other.lane_right} "
        f"entries, {other.lane_left} left, {other.lane_centre} centre and {other.lane_right} "
        f"right. In the box it was {other.box_entries} entries against "
        f"{possessive(s.name)} {s.box_entries}.",
    ]


@writes("action_value")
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
        if len(own) >= 4:
            out.append(f"{len(own)} of the top {len(ranked)} played for {leading_side.name}.")
    return out


@writes("pass_sonar")
def _pass_sonar(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"{f.home.name}: {n0(f.home.passes)} passes averaging {n1(f.home.avg_pass_length)} metres, "
        f"{ratio(f.home.forward_passes, f.home.passes)} forward, {f.home.long_passes} of 30 metres "
        f"or more. {f.away.name}: {n0(f.away.passes)} at {n1(f.away.avg_pass_length)} metres, "
        f"{ratio(f.away.forward_passes, f.away.passes)} forward, {f.away.long_passes} long.",
        f"Directness was {n1(f.home.directness)} against {n1(f.away.directness)}.",
    ]


@writes("finishing_quality")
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
            + " scored more than the post-shot model expected from the strikes."
        )
    return out


@writes("pitch_control")
def _pitch_control(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"Touches: {f.home.name} {n0(f.home.touches)}, {f.away.name} {n0(f.away.touches)}. "
        f"Possessions: {f.home.possessions} and {f.away.possessions}, lasting "
        f"{n1(f.home.avg_possession_seconds)} and {n1(f.away.avg_possession_seconds)} seconds and "
        f"carrying {n2(f.home.avg_possession_passes)} and {n2(f.away.avg_possession_passes)} "
        f"passes each.",
        f"The average furthest point a possession reached, on a pitch 100 long, was "
        f"{n1(f.home.avg_max_x)} for {f.home.name} and {n1(f.away.avg_max_x)} for {f.away.name}.",
    ]


@writes("sequence_types")
def _sequence_types(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {s.possessions} possessions, {s.long_sequences} of six passes or more, "
            # "Fast break" is the provider's own flag, much stricter than the
            # transitions counted elsewhere; unnamed, "0 fast breaks" beside
            # "43 transitions" read as a contradiction.
            f"{s.short_sequences} of two or fewer, and {s.fastbreaks} the data provider "
            f"flagged as fast breaks."
        )
    direct, patient = sorted(f.sides, key=lambda s: s.directness, reverse=True)
    if direct.directness - patient.directness >= 8:
        out.append(
            f"{direct.name} played the more direct passes (directness {n1(direct.directness)} "
            f"against {n1(patient.directness)})."
        )
    return out


@writes("goal_origins")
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
            f"{minute(goal['minute'])} {goal['player']} ({goal['team']}), {n2(goal['xG'])} "
            f"expected goals{tail}."
        )
    return out


@writes("press_triggers")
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
            "Recorded errors: "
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
        out.append(method)
    return out


@writes("player_progression_creation")
def _progression_creation(v: Visual, f: MatchFacts) -> list[str]:
    return _scatter(v, f, "Progressive actions on one axis, the value they created on the other.")


@writes("player_involvement_value")
def _involvement_value(v: Visual, f: MatchFacts) -> list[str]:
    return _scatter(v, f, "Touches on one axis, added threat on the other.")


@writes("player_shot_quality")
def _shot_quality(v: Visual, f: MatchFacts) -> list[str]:
    return _scatter(v, f, "Shot volume on one axis, average chance quality on the other.")


@writes("possession_speed_value")
def _possession_speed(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"Short possessions of two passes or fewer numbered {f.home.short_sequences} for "
        f"{f.home.name} and {f.away.short_sequences} for {f.away.name}; sequences of six or more "
        f"numbered {f.home.long_sequences} and {f.away.long_sequences}.",
        f"On a pitch 100 long, {f.home.name} got their possessions to {n1(f.home.avg_max_x)} on "
        f"average and {f.away.name} to {n1(f.away.avg_max_x)}.",
    ]


@writes("regain_speed")
def _regain_speed(v: Visual, f: MatchFacts) -> list[str]:
    fast = min(f.sides, key=lambda s: s.avg_seconds_to_third if s.avg_seconds_to_third else 999)
    slow = f.other(fast)
    return [
        f"Average time to reach the final third: {n1(fast.avg_seconds_to_third)} seconds for "
        f"{fast.name} against {n1(slow.avg_seconds_to_third)} for {slow.name}. "
        f"{fast.reached_third} of {fast.possessions} possessions got there "
        f"({ratio(fast.reached_third, fast.possessions)}), against {slow.reached_third} of "
        f"{slow.possessions} ({ratio(slow.reached_third, slow.possessions)})."
    ]


@writes("possession_funnel")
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
            "The largest fall for both sides came between the final third and the box ("
            + listed([f"{s.name} {pct(100 * st[1], 0)}" for s, st in drops])
            + ")."
        )
    return out


@writes("entry_routes")
def _entry_routes(v: Visual, f: MatchFacts) -> list[str]:
    # route_entries is nought for both sides whenever the classifier finds no
    # route it recognises, and the paragraph then read "Arsenal: 0 recorded
    # entries, 0 followed by a shot in the same possession (n/a)" twice --
    # a board describing itself as having no content. Say that once, plainly.
    if not any(s.route_entries for s in f.sides):
        return [
            "No entry in this match could be assigned a route. The box-entry figures count the "
            "entries themselves."
        ]
    out = []
    for s in f.sides:
        out.append(
            f"{s.name}: {s.route_entries} recorded entries, {s.route_entries_with_shot} followed "
            f"by a shot in the same possession ({ratio(s.route_entries_with_shot, s.route_entries)})."
        )
    low, high = sorted(f.sides, key=lambda s: s.route_entries)
    if high.route_entries >= 1.5 * max(low.route_entries, 1) and low.crosses >= 5:
        out.append(
            f"{low.name} found a teammate with {low.completed_crosses} of {low.crosses} crosses."
        )
    return out


@writes("loss_consequences")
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
    if cheap.losses > dear.losses and dear.loss_xg_conceded > cheap.loss_xg_conceded:
        out.append(
            f"{cheap.name} gave the ball away more often than {dear.name} and conceded less from it."
        )
    return out


@writes("substitution_windows")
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
                    + "."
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
        "The figures count what each substitute did after coming on. They do not show what the "
        "change caused."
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


@writes("creation_corridors")
def _creation_corridors(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for side, key in ((f.home, "home"), (f.away, "away")):
        r = _team_extra_row(f, key)
        if not r or "half_space_passes" not in r:
            continue
        out.append(
            f"{side.name} completed {n0(r.get('half_space_passes', 0))} passes into the half-spaces "
            f"({n0(r.get('left_half_space_passes', 0))} left, {n0(r.get('right_half_space_passes', 0))} right) "
            f"and {n0(r.get('zone14_passes', 0))} into central Zone Fourteen."
        )
    if not out:
        for s in f.sides:
            out.append(f"{s.name}: {count(s.zone14_passes, 'pass')} into central Zone Fourteen.")
    out.append("Cutbacks and through balls have colours of their own on both pitches.")
    return out


@writes("shot_zones_map")
def _shot_zones_map(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for side, key in ((f.home, "home"), (f.away, "away")):
        r = _team_extra_row(f, key)
        if not r or "npxG" not in r:
            continue
        open_play = float(r.get("npxG", 0.0))
        spot = f", {n2(open_play)} without penalties" if side.xg - open_play >= 0.05 else ""
        out.append(
            f"{side.name} had {n2(side.xg)} xG{spot}: "
            f"{count(r.get('small_box_shots', 0), 'shot')} in the six-yard box ({n2(r.get('small_box_xg', 0.0))}), "
            f"{count(r.get('box_shots', 0), 'shot')} in the penalty area overall ({n2(r.get('box_xg', 0.0))}) "
            f"and {count(r.get('out_of_box_shots', 0), 'shot')} from outside it ({n2(r.get('out_of_box_xg', 0.0))}). "
            f"The shots include {count(r.get('headed_shots', 0), 'header')} and "
            f"{count(r.get('first_touch_shots', 0), 'first-time shot')}."
        )
    if not out:
        for s in f.sides:
            out.append(f"{s.name} took {count(s.shots, 'shot')} worth {n2(s.xg)} expected goals.")
    return out


@writes("high_turnovers_errors")
def _high_turnovers_errors(v: Visual, f: MatchFacts) -> list[str]:
    out = []
    for side, key in ((f.home, "home"), (f.away, "away")):
        r = _team_extra_row(f, key)
        if not r or "high_turnovers" not in r:
            continue
        out.append(
            f"{side.name} forced {count(r.get('high_turnovers', 0), 'high turnover')} in the attacking third, "
            f"{n0(r.get('high_turnovers_to_shot', 0))} leading to a shot worth {n2(r.get('high_turnover_xG', 0.0))} xG, "
            f"and made {count(r.get('errors', 0), 'defensive error')} ({n0(r.get('errors_to_shot', 0))} ending in a shot)."
        )
    if not out:
        for s in f.sides:
            out.append(
                f"{s.name}: {count(s.high_regains, 'high regain')}, {n0(s.high_regain_shots)} ending in a shot."
            )
    return out


@writes("pressing_timeline")
def _pressing_timeline(v: Visual, f: MatchFacts) -> list[str]:
    out = [
        f"{s.name} finished with a match PPDA of {n1(s.ppda)} and {count(s.high_regains, 'high regain')}."
        for s in f.sides
    ]
    out.append("Lower bars mean fewer passes allowed per defensive action, so a harder press.")
    return out


@writes("control_and_points")
def _control_and_points(v: Visual, f: MatchFacts) -> list[str]:
    return [
        f"{f.home.name} had {n2(f.home.xg)} xG from {count(f.home.shots, 'shot')} and "
        f"{f.away.name} {n2(f.away.xg)} from {count(f.away.shots, 'shot')}. The expected "
        "points come from giving each shot that chance of going in.",
    ]


@writes("history_territory_chances")
def _history_territory(v: Visual, f: MatchFacts) -> list[str]:
    return [
        "Each mark is one side in one saved match of this competition. Further right is a larger "
        "share of the final-third passing; higher is more expected goals.",
        f"In this match {f.home.name} had {pct(f.home.field_tilt, 0)} and {n2(f.home.xg)}, "
        f"{f.away.name} {pct(f.away.field_tilt, 0)} and {n2(f.away.xg)}.",
    ]


@writes("history_pressing_risk")
def _history_pressing(v: Visual, f: MatchFacts) -> list[str]:
    return [
        "Each mark is one side in one saved match of this competition. Further right is a harder "
        "press; higher means fewer of the attacks lost in the final third came back as danger.",
        f"In this match {f.home.name} allowed {n1(f.home.ppda)} passes per defensive action and "
        f"{f.away.name} {n1(f.away.ppda)}.",
    ]


def paragraphs_for(visual: Visual, facts: MatchFacts) -> list[str]:
    """The prose under one chart.

    It used to end on a sentence naming the chart after it. The article reorders
    the boards, so the chart named was often not the one that followed, and the
    sentence said nothing about either.
    """
    writer = WRITERS.get(visual.slug)
    if writer is not None:
        body = writer(visual, facts)
    else:
        stored = facts.chart_readings.get(visual.path.name) or {}
        reading = str(stored.get("reading") or "").strip()
        method = str(stored.get("method") or "").strip()
        if reading:
            body = [reading, method]
        else:
            from football_analysis.visuals.visual_guide import guide

            body = [guide(visual.path)]
    return [one_reads_singular(text) for text in body if text and not _carries_nothing(str(text))]
