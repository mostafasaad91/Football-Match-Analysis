"""The match article as a tactical argument, one team phase at a time.

The previous article was assembled around the figures: a section per board,
headed by the board's own statistic ("Liverpool created 1.41 expected goals to
0.90, Liverpool led the box entries 23 to 8"), a paragraph that read the board,
and a hand-off to the next one. It described charts. A reader wanted the match:
how each side tried to play with the ball, how it defended without it, where
the game turned and why the result went the way it did.

This module writes that article from the same facts. The sections follow the
phases of play for each side, the figures sit inside them as evidence, and the
sentences are chosen by what the numbers say rather than printed beside them.
Numbers are used where they settle a point and left out where they only repeat
one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from football_analysis.metrics.frame_values import surname
from football_analysis.prose.claim_gate import claim_gate

# Gaps too small to call. Under eight points of final-third passing neither side
# had the territory, and under a fifth of a goal neither had the better chances.
EVEN_TILT = 8.0
EVEN_XG = 0.2

_CORRIDORS = (
    "half_space_passes",
    "left_half_space_passes",
    "right_half_space_passes",
    "zone14_passes",
)

# Opponent events that do not touch the ball, so they do not break a move.
_NO_TOUCH = {
    "Card",
    "Challenge",
    "CornerAwarded",
    "Error",
    "FormationChange",
    "FormationSet",
    "Foul",
    "OffsideProvoked",
    "SubstitutionOff",
    "SubstitutionOn",
}

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


def _n(value, digits=0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "0"
    return f"{value:.{digits}f}"


def _pct(value):
    return f"{float(value or 0):.0f}%"


def _share(part, whole):
    return 100.0 * float(part or 0) / float(whole) if whole else 0.0


def _words(n):
    small = [
        "no",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
    ]
    n = int(n)
    return small[n] if 0 <= n < len(small) else str(n)


def _plural(n, word, plural=None):
    return word if int(n) == 1 else (plural or word + "s")


def _times(n):
    return {1: "once", 2: "twice"}.get(int(n)) or f"{int(n)} times"


def _listed(items):
    items = [i for i in items if i]
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _minute(m):
    return f"{int(m)}'"


def _flag(frame, column):
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return frame[column].astype(str).str.strip().str.lower().isin(("true", "1"))


# ----------------------------------------------------------------------------
# What the article needs that the facts do not already hold
# ----------------------------------------------------------------------------


class _Extras:
    """Per-match readings taken straight from the event stream."""

    def __init__(self, facts, events: pd.DataFrame):
        self.events = events
        self.thirds = {}
        for side in facts.sides:
            own = events[(events["team_id"] == side.team_id) & _flag(events, "is_pass")]
            own = own.dropna(subset=["x", "end_x"])
            done = own["outcome"].astype(str).str.lower().eq("successful")
            rows = {}
            for name, lo, hi in (
                ("own", 0, 33.34),
                ("middle", 33.34, 66.67),
                ("final", 66.67, 101),
            ):
                part = own[(own["x"] >= lo) & (own["x"] < hi)]
                ok = done[part.index]
                rows[name] = {
                    "passes": len(part),
                    "completion": _share(ok.sum(), len(part)),
                    "forward": _share((part["end_x"] > part["x"] + 5).sum(), len(part)),
                    "onward": int((part.loc[ok, "end_x"] >= min(hi, 100)).sum())
                    if name != "final"
                    else 0,
                    "long": int(
                        (pd.to_numeric(part.get("pass_length"), errors="coerce") >= 30).sum()
                    ),
                }
            self.thirds[side.key] = rows
        self.goals = self._goals(facts)
        self.missed_penalties = self._missed_penalties(facts)
        self.woodwork = self._woodwork(facts)

    def _goals(self, facts):
        from football_analysis.metrics.match_metrics import goal_origin_chains, play_order
        from football_analysis.reports.match_report import classify_goal_type

        try:
            chains = goal_origin_chains(self.events, facts.home.team_id, facts.away.team_id)
        except Exception:
            chains = pd.DataFrame()
        events = self.events
        goal_rows = play_order(events[_flag(events, "is_goal")])
        errors = events[events["type"].astype(str).eq("Error")]
        q = errors.get("qualifier_names", pd.Series("", index=errors.index)).astype(str)
        out = []
        for _, row in goal_rows.iterrows():
            own_goal = str(row.get("is_own_goal")).lower() == "true"
            credited = row.get("scoring_team", row.get("team_id"))
            side = facts.home if int(float(credited)) == facts.home.team_id else facts.away
            category, subtype = classify_goal_type(row, events)
            near = errors[
                (abs(errors["minute"] - row["minute"]) <= 1)
                & q.str.contains("LeadingToGoal")
                & (errors["team_id"] != side.team_id)
            ]
            chain = None
            if not chains.empty:
                hit = chains[
                    (chains["minute"] == row["minute"]) & (chains["scorer"] == row["player"])
                ]
                chain = hit.iloc[0].to_dict() if len(hit) else None
            assist = str(row.get("assist_player") or "")
            out.append(
                {
                    "minute": int(row["minute"]),
                    "scorer": str(row.get("player")),
                    "side": side,
                    "own_goal": own_goal,
                    "category": category,
                    "subtype": subtype,
                    "xg": float(pd.to_numeric(row.get("xG"), errors="coerce") or 0),
                    "assist": "" if assist.lower() in ("", "nan", "none") else assist,
                    "header": str(row.get("is_header")).lower() == "true",
                    "penalty": str(row.get("is_penalty")).lower() == "true",
                    "errors": [str(p) for p in near["player"].astype(str).unique()],
                    "chain": chain,
                    "unbroken": self._unbroken(row, chain),
                }
            )
        return out

    def _unbroken(self, goal, chain) -> bool:
        """Whether the scoring side kept the ball from the start of the chain to the goal.

        A possession survives a loose touch by the opponent, so its pass count
        can span a ball given away and won back. Haaland's goal at Newcastle was
        printed as a 17-pass move; Donnarumma's long ball had gone astray and
        come back off Hall five passes before it.
        """
        if not chain:
            return False
        e = self.events
        clock = pd.to_numeric(e["minute"], errors="coerce") * 60 + pd.to_numeric(
            e.get("second", pd.Series(0, index=e.index)), errors="coerce"
        ).fillna(0)
        end = clock[goal.name]
        near = (clock >= end - float(chain.get("duration") or 0)) & (clock <= end)
        if "period_code" in e:
            near &= e["period_code"].eq(goal.get("period_code"))
        window = e[near]
        own = window["team_id"].eq(goal["team_id"])
        lost = own & _flag(window, "is_pass") & window["outcome"].astype(str).ne("Successful")
        # A save, block or clearance is a touch; so is anything else they did on the ball.
        touched = ~own & ~window["type"].astype(str).isin(_NO_TOUCH)
        return not (lost | touched).any()

    def _missed_penalties(self, facts):
        e = self.events
        pens = e[_flag(e, "is_penalty") & _flag(e, "is_shot") & ~_flag(e, "is_goal")]
        return [
            {
                "minute": int(r["minute"]),
                "player": str(r["player"]),
                "side": facts.home if r["team_id"] == facts.home.team_id else facts.away,
                "post": str(r["type"]) == "ShotOnPost",
            }
            for _, r in pens.iterrows()
        ]

    def _woodwork(self, facts):
        e = self.events
        hit = e[e["type"].astype(str).eq("ShotOnPost") & ~_flag(e, "is_penalty")]
        return [
            {
                "minute": int(r["minute"]),
                "player": str(r["player"]),
                "side": facts.home if r["team_id"] == facts.home.team_id else facts.away,
            }
            for _, r in hit.iterrows()
        ]


# ----------------------------------------------------------------------------
# Headline and standfirst
# ----------------------------------------------------------------------------


def _half_xg(events: pd.DataFrame, team_id: int) -> tuple[float, float]:
    """Return (1H xG, 2H xG) from shot events for a given team.

    By period, not by minute: 45+3 belongs to the first half.
    """
    from football_analysis.metrics.match_metrics import event_period_order

    if events is None or events.empty or "team_id" not in events:
        return 0.0, 0.0
    sh = events[
        (events["team_id"] == team_id)
        & _flag(events, "is_shot")
        & ~_flag(events, "is_own_goal")
        & ~_flag(events, "is_penalty_shootout")
    ]
    if sh.empty or "xG" not in sh:
        return 0.0, 0.0
    half = event_period_order(sh)
    xgs = pd.to_numeric(sh["xG"], errors="coerce").fillna(0.0)
    return float(xgs[half.eq(1)].sum()), float(xgs[half.isin((2, 3, 4))].sum())


def _cap_headline(prefix: str, hook: str, compact_hook: str, limit: int = 88) -> str:
    """Keep tactical headlines crisp enough to sit cleanly on a two-line cover."""
    full = f"{prefix}: {hook}"
    return full if len(full) <= limit else f"{prefix}: {compact_hook}"


def headline(facts, x: _Extras) -> tuple[str, str]:
    """An editorial, tactical post-style headline for the match, plus its data standfirst."""
    home, away = facts.home, facts.away
    win = facts.winner()
    reds = [c for c in facts.cards if c.get("colour") == "Red"]
    prefix = f"{home.name} {home.goals}–{away.goals} {away.name}"

    h1_home, h2_home = _half_xg(x.events, home.team_id)
    h1_away, h2_away = _half_xg(x.events, away.team_id)
    halves = {
        home.key: (h1_home, h2_home),
        away.key: (h1_away, h2_away),
    }

    def _side_goals(side):
        return [g for g in x.goals if g["side"] is side]

    def _has_set_piece(side) -> bool:
        return any(g["category"] == "Set Piece" for g in _side_goals(side))

    def _only_dead_balls(side) -> bool:
        gs = _side_goals(side)
        return bool(gs) and all(g["category"] in {"Set Piece", "Penalty"} for g in gs)

    def _has_error_goal(side) -> bool:
        return any(g["errors"] for g in _side_goals(side))

    def _second_half_flip(first_side, second_side) -> bool:
        f1, f2 = halves[first_side.key]
        s1, s2 = halves[second_side.key]
        return f1 >= max(0.9, s1 * 2.2) and s2 >= max(0.9, f2 * 2.0)

    def _fading_penetration(side) -> bool:
        s1, s2 = halves[side.key]
        return s1 >= 1.0 and s2 <= s1 * 0.50

    decisive = _decisive_goal(facts, x)
    late_winner = (
        win is not None
        and decisive is not None
        and decisive["side"] is win
        and decisive["minute"] >= 82
        and abs(home.goals - away.goals) == 1
    )

    # Each hook states what its own condition has just measured. They used to name
    # causes nothing had looked at: "Own the Crucial Zones" over a side with 39%
    # of the final-third passing, "Rest-Defence Margins Decide It" as the default.
    if win is None:
        top = max(facts.sides, key=lambda s: s.field_tilt)
        other = facts.other(top)
        if reds:
            sent = surname(reds[0]["player"])
            hook = (f"{sent} Sent Off and the Points Shared", f"{sent} Sent Off in a Draw")
        elif _second_half_flip(top, other):
            if _has_set_piece(other):
                hook = (
                    "One Half Each, and a Goal From Set Pieces",
                    "One Half Each, and Set Pieces",
                )
            elif _has_error_goal(other):
                hook = ("One Half Each, and a Costly Mistake",) * 2
            else:
                hook = ("One Half Each and No Winner",) * 2
        elif top.field_tilt >= 60 and _only_dead_balls(top) and _fading_penetration(top):
            hook = (
                f"{top.name} Have the Territory and Score Only From Dead Balls",
                "Territory, and Goals Only From Dead Balls",
            )
        elif top.field_tilt >= 60 and claim_gate(top.xg, other.xg, margin=0.6):
            if _has_set_piece(other) and not _only_dead_balls(top):
                hook = (
                    f"{top.name} Create More, {other.name} Score From a Dead Ball",
                    "Better Chances Met by a Dead Ball",
                )
            elif _fading_penetration(top):
                hook = (
                    f"{top.name}'s Chances Dry Up After Half-Time",
                    "Chances Dry Up After Half-Time",
                )
            else:
                hook = (
                    f"{top.name} Create More and Only Draw",
                    "The Better Chances Only Earn a Draw",
                )
        elif top.field_tilt >= 60 and other.xg >= top.xg:
            # Dead balls are named only where one was scored: Fulham 1-1 Newcastle
            # was two open-play goals, one of them from an error.
            if _has_set_piece(other):
                hook = (
                    f"{other.name}'s Dead Balls Cancel Out the Territory",
                    "Dead Balls Cancel Out the Territory",
                )
            elif _has_error_goal(other):
                hook = ("A Mistake Cancels Out the Territory",) * 2
            else:
                hook = (
                    f"{top.name}'s Territory Brings No More Chances",
                    "Territory Without the Better Chances",
                )
        elif home.goals + away.goals >= 4:
            hook = (f"{_words(home.goals + away.goals).capitalize()} Goals and No Winner",) * 2
        elif max(home.xg, away.xg) < 1.1:
            hook = ("Few Chances at Either End",) * 2
        else:
            hook = ("Neither Side Finds a Winner",) * 2
    else:
        lose = facts.other(win)
        dominated = lose.field_tilt >= 58 and lose.xg >= win.xg
        one_goal = abs(win.goals - lose.goals) == 1
        if reds:
            red = reds[0]
            sent = surname(red["player"])
            if red.get("side") != lose.key:
                hook = (f"{win.name} Win Despite {sent}'s Red Card", f"A Win Despite {sent}'s Red")
            elif decisive is not None and decisive["minute"] >= int(red["minute"]):
                hook = (
                    f"{win.name} Win It After {sent}'s Red Card",
                    f"Won After {sent}'s Red Card",
                )
            else:
                hook = (f"{win.name} Win and {sent} Is Sent Off", f"{sent} Sent Off in Defeat")
        elif dominated and lose.on_target == 0:
            hook = (
                f"{lose.name} Have the Territory but No Shot on Target",
                f"No Shot on Target for {lose.name}",
            )
        elif dominated and win.gk_prevented >= 0.8:
            keeper = surname(win.gk_name) or "The Goalkeeper"
            hook = (f"{keeper}'s Saves Hold Off {lose.name}", f"{keeper}'s Saves Hold Out")
        elif dominated and _has_set_piece(win) and win.possession_share < 45:
            hook = (
                f"{win.name} Win With Less of the Ball and a Set-Piece Goal",
                "Less of the Ball and a Set-Piece Goal",
            )
        elif dominated:
            hook = (
                f"{lose.name} Have the Territory, {win.name} Have the Goals",
                "Territory Loses to Goals",
            )
        elif win.xg >= lose.xg * 1.8 and win.field_tilt >= 55:
            hook = (
                f"{win.name} Have the Territory and the Chances",
                "On Top in Territory and Chances",
            )
        elif _second_half_flip(lose, win):
            hook = (f"The Second Half Belongs to {win.name}", "Won in the Second Half")
        elif _only_dead_balls(win) and one_goal:
            hook = (f"Dead Balls Win It for {win.name}", "Dead Balls Settle It")
        elif late_winner:
            # The winner itself, not any goal after 82 minutes: a consolation on
            # 89' used to be headlined as the opening that decided the match.
            when = _minute(decisive["minute"])
            scorer = surname(decisive["scorer"])
            hook = (
                (f"{scorer}'s {when} Own Goal Settles It", f"{when} Own Goal Settles It")
                if decisive["own_goal"]
                else (f"{scorer} Wins It on {when}", f"Winner on {when}")
            )
        elif claim_gate(win.xg, lose.xg, margin=0.5):
            hook = (f"{win.name} Make the Better Chances", "The Better Chances Win It")
        elif claim_gate(lose.xg, win.xg, margin=0.5):
            hook = (f"{lose.name} Make the Better Chances and Lose", "The Better Chances Lose")
        elif not one_goal:
            hook = (
                "The Goals Are Further Apart Than the Chances",
                "Clear on Goals, Close on Chances",
            )
        elif decisive is not None and decisive["errors"]:
            hook = ("A Mistake Settles It",) * 2
        elif _territory_even(facts):
            hook = ("One Goal Separates Two Even Sides",) * 2
        else:
            hook = (f"{win.name} Take It by One Goal", "Settled by One Goal")
    title = _cap_headline(prefix, *hook)

    info_title = str(facts.info.get("headline") or "").strip()
    title = info_title or title

    # Standfirst: the result, how it was won, and the shape of the game.
    sentences = []
    if win is None:
        sentences.append(f"{home.name} and {away.name} drew {facts.score.replace(':', '–')}.")
    else:
        sentences.append(
            f"{win.name} beat {facts.other(win).name} {max(home.goals, away.goals)}–"
            f"{min(home.goals, away.goals)}."
        )
    if decisive is not None and len(x.goals) == 1:
        # How it was made is the first line of the next section, word for word.
        scorer, at = surname(decisive["scorer"]), _minute(decisive["minute"])
        sentences.append(
            f"The only goal was an own goal by {scorer} on {at}."
            if decisive["own_goal"]
            else f"{scorer} scored the only goal on {at}."
        )
    elif decisive is not None:
        how = _goal_mechanism(decisive)
        # Not "the winning goal": at 2-0 and then 2-1 a reader gives that to the second.
        label = "The equaliser came on" if win is None else f"{win.name} went ahead for good on"
        sentences.append(f"{label} {_minute(decisive['minute'])}: {how}.")
    top = max(facts.sides, key=lambda s: s.field_tilt)
    under = facts.other(top)
    xg_line = f"{_n(top.xg, 2)} expected goals to {_n(under.xg, 2)}"
    if _territory_even(facts):
        # 51-49 is not a side on top, and "could not turn that territory into
        # goals" was said of the side with 51%.
        sentences.append(
            f"The final-third passing was split {_pct(home.field_tilt)} to {_pct(away.field_tilt)}, "
            f"and the expected goals finished {_n(home.xg, 2)} to {_n(away.xg, 2)}."
        )
    else:
        if win is top and top.xg - under.xg >= EVEN_XG:
            tail = f"and the better chances, {xg_line}."
        elif win is top and under.xg - top.xg >= EVEN_XG:
            # Atletico 1-2 Barcelona: Barcelona had the territory and the win, but
            # Atletico had the better chances. Saying otherwise contradicts the xG
            # two paragraphs later.
            tail = (
                f"but {under.name} created the better chances "
                f"({_n(under.xg, 2)} expected goals to {_n(top.xg, 2)})."
            )
        elif win is top:
            tail = f"and the chances were close, {xg_line}."
        elif win is None:
            tail = "and did not win."
        else:
            tail = "and still lost." if top.goals else "and did not score."
        sentences.append(
            f"{top.name} had {_pct(top.possession_share)} of the ball and {_pct(top.field_tilt)} of the "
            f"final-third passing, {tail}"
        )
    override = str(facts.info.get("standfirst") or "").strip()
    return title, override or " ".join(sentences)


def _decisive_goal(facts, x: _Extras):
    """The goal that settled it: the winner's last go-ahead goal, or a draw's last equaliser."""
    if not x.goals:
        return None
    score = {facts.home.key: 0, facts.away.key: 0}
    win = facts.winner()
    decisive = None
    for goal in x.goals:
        key = goal["side"].key
        before = score[key] - score["away" if key == "home" else "home"]
        score[key] += 1
        if win is not None and goal["side"] is win and before == 0:
            decisive = goal
        if win is None and before == -1:
            decisive = goal
    return decisive or x.goals[-1]


def _margins(goals: list) -> list[int]:
    """For each goal, the scoring side's lead (negative when behind) just before it."""
    score: dict[str, int] = {}
    out = []
    for goal in goals:
        key = goal["side"].key
        mine = score.get(key, 0)
        theirs = sum(v for k, v in score.items() if k != key)
        out.append(mine - theirs)
        score[key] = mine + 1
    return out


def _territory_even(facts) -> bool:
    """Too close to say either side had the territory: 51-49 is not a side on top."""
    return abs(facts.home.field_tilt - facts.away.field_tilt) < EVEN_TILT


def _goal_mechanism(goal, margin: int | None = None) -> str:
    """One clause describing how a goal was made.

    ``margin`` is the scoring side's lead before the goal; the own-goal clause
    used to say "to put {side} ahead" even when it made it 0-2.
    """
    scorer = surname(goal["scorer"])
    side = goal["side"].name
    chain = goal.get("chain") or {}
    route = str(chain.get("sequence_type") or "")
    passed = f" from {surname(goal['assist'])}'s pass" if goal["assist"] else ""
    if goal["own_goal"]:
        if margin is None:
            return f"{scorer} turned the ball into his own net, a goal for {side}"
        effect = (
            "to put {side} ahead"
            if margin == 0
            else "to put {side} further ahead"
            if margin > 0
            else "to bring {side} level"
            if margin == -1
            else "to pull one back for {side}"
        )
        return f"{scorer} turned the ball into his own net " + effect.format(side=side)
    if goal["penalty"]:
        return f"{scorer} scored from the spot"
    if goal["category"] == "Set Piece":
        delivery = goal["subtype"].lower()
        if delivery == "direct free kick":
            return f"{scorer} scored directly from a free kick"
        return f"{scorer} finished from a {delivery}" + (
            f" delivered by {surname(goal['assist'])}" if goal["assist"] else ""
        )
    if goal["errors"]:
        culprits = _listed([surname(p) for p in goal["errors"]])
        won_high = (
            str(chain.get("started_from") or "") == "recovery"
            and float(chain.get("start_x") or 0) >= 60
        )
        if won_high:
            return (
                f"{side} won the ball high after a mistake by {culprits} and {scorer} finished"
                + passed
            )
        return f"a mistake by {culprits} let {side} in, and {scorer} finished" + passed
    if route == "counter":
        return f"{side} broke quickly after winning the ball and {scorer} finished" + passed
    if (
        route in ("build_up", "sustained")
        and float(chain.get("duration") or 0) >= 15
        and goal.get("unbroken")
    ):
        passes = int(chain.get("passes") or 0)
        article = "an" if str(passes)[:1] == "8" or passes in (11, 18) else "a"
        return f"{scorer} finished {article} {passes}-pass {side} move" + passed
    if goal["xg"] < 0.08:
        return f"{scorer} scored from a chance worth only {goal['xg']:.2f} expected goals"
    return f"{scorer} scored for {side}" + passed


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------


def _a(name: str) -> str:
    """'an Arsenal shot', 'a Liverpool shot', 'an RBL shot'."""
    word = name.split(" ")[0]
    spelled_out = len(word) > 1 and word.isupper()
    vowel = word[:1] in "AEFHILMNORSX" if spelled_out else word[:1].lower() in "aeiou"
    return ("an " if vowel else "a ") + name


def _keeper(side) -> str:
    return side.gk_name or f"{side.name}'s goalkeeper"


def _lead_context(facts, x: _Extras, side) -> str:
    """Whether this side spent the match ahead, behind or level."""
    states = side.states or {}
    lead = float((states.get("leading") or {}).get("minutes") or 0)
    trail = float((states.get("trailing") or {}).get("minutes") or 0)
    if lead >= 45:
        return "leading"
    if trail >= 45:
        return "trailing"
    return "level"


def _red_card_effect(facts, red) -> str:
    """What each side produced before and after a sending-off, or "" when too late to tell.

    The verdict follows the numbers printed beside it.
    """
    minute = int(red["minute"])
    end = max([90] + [int(sh.get("minute") or 0) for sh in facts.shots])
    if end - minute < 10:
        return ""

    def rates(side):
        own = [sh for sh in facts.shots if sh["side"] == side.key]
        before = sum(sh["xG"] or 0 for sh in own if int(sh["minute"]) < minute)
        after = sum(sh["xG"] or 0 for sh in own if int(sh["minute"]) >= minute)
        return 30 * before / max(minute, 1), 30 * after / max(end - minute, 1)

    down = next(s_ for s_ in facts.sides if s_.key == red.get("side"))
    full = facts.other(down)
    full_before, full_after = rates(full)
    down_before, down_after = rates(down)
    numbers = (
        f"Before the red card, {full.name} were producing {full_before:.2f} expected goals per half-hour and "
        f"{down.name} {down_before:.2f}; afterwards it was {full_after:.2f} against {down_after:.2f}."
    )
    if round(down_before, 2) > 0 and down_after <= 0.6 * down_before:
        verdict = f"With ten men, {down.name} created less" + (
            f", and {full.name} created more."
            if round(full_after, 2) > round(full_before, 2)
            else "."
        )
    elif full_after >= 1.5 * max(full_before, 0.05):
        verdict = f"{full.name} created more against ten men."
    else:
        verdict = f"{full.name} did not turn the extra man into clearly better chances."
    return f"{numbers} {verdict}"


def _incidents(facts, x: _Extras) -> list[str]:
    """Sendings-off, missed penalties and woodwork, in the order they happened."""
    turning = []
    for c in facts.cards:
        if c.get("colour") != "Red":
            continue
        how = "a second yellow card" if c.get("second_yellow") else "a straight red card"
        turning.append(
            (c["minute"], f"{c['player']} was sent off for {how} on {_minute(c['minute'])}")
        )
    for p in x.missed_penalties:
        turning.append(
            (
                p["minute"],
                f"{p['player']} {'hit the post from' if p['post'] else 'missed'} a penalty on {_minute(p['minute'])}",
            )
        )
    for w in x.woodwork:
        turning.append(
            (w["minute"], f"{surname(w['player'])} hit the woodwork on {_minute(w['minute'])}")
        )
    if not turning:
        return []
    line = _listed([t for _, t in sorted(turning)]) + "."
    return ["Around the goals: " + line if x.goals else line]


def _story(facts, x: _Extras) -> list[str]:
    home, away = facts.home, facts.away
    out = []
    if not x.goals:
        out.append(
            f"There were no goals. "
            f"{home.name} finished with {_n(home.xg, 2)} expected goals from {home.shots} shots, "
            f"{away.name} with {_n(away.xg, 2)} from {away.shots}."
        )
    elif len(x.goals) == 1:
        g = x.goals[0]
        out.append(f"The only goal came on {_minute(g['minute'])}: {_goal_mechanism(g, 0)}.")
    else:
        parts = [
            f"on {_minute(g['minute'])} {_goal_mechanism(g, m)}"
            for g, m in zip(x.goals, _margins(x.goals))
        ]
        out.append("The goals came in this order: " + "; ".join(parts) + ".")
    reds = [c for c in facts.cards if c.get("colour") == "Red"]
    win = facts.winner()
    if win is None:
        out.extend(_incidents(facts, x))
        if reds:
            effect = _red_card_effect(facts, reds[0])
            if effect:
                out.append(effect)
        if len(x.goals) >= 2:
            # One entry each time a side goes ahead, naming the side ahead,
            # not the scorer: a goal that pulls one back is not a lead.
            leads = []
            score = {facts.home.key: 0, facts.away.key: 0}
            ahead = None
            for goal in x.goals:
                score[goal["side"].key] += 1
                h, a = score[facts.home.key], score[facts.away.key]
                now = facts.home if h > a else facts.away if a > h else None
                if now is not None and now is not ahead:
                    leads.append(now.name)
                ahead = now
            if leads:
                out.append(
                    f"{_listed(sorted(set(leads)))} both led, and neither held on."
                    if len(set(leads)) > 1
                    else f"{leads[0]} led {_times(len(leads))} and could not hold on."
                )
        better = max(facts.sides, key=lambda s_: s_.xg)
        other = facts.other(better)
        if claim_gate(better.xg, other.xg, margin=0.6):
            # Without a goal the opening sentence has already given both totals.
            out.append(
                f"On chances {better.name} deserved more: {_n(better.xg, 2)} expected goals to {_n(other.xg, 2)}."
                if x.goals
                else f"On the balance of chances {better.name} deserved more than a draw."
            )
        return out
    lose = facts.other(win)
    first_minute = x.goals[0]["minute"] if x.goals else 90
    # The frame is about whoever scored first, not the eventual winner, and it
    # only holds if that side kept the lead and actually had less of the ball.
    # Atletico scored on 9' and lost 2-1 while Barcelona had 64% of the ball;
    # the old sentence said Atletico had the ball and Barcelona protected a lead.
    opener = x.goals[0]["side"] if x.goals else win
    chaser = facts.other(opener)
    led_for = float(opener.states.get("leading", {}).get("minutes") or 0)
    if (
        first_minute <= 30
        and opener is win
        and led_for >= 60
        and chaser.possession_share > opener.possession_share
    ):
        out.append(
            f"Because it came so early, {opener.name} were ahead for {led_for:.0f} minutes. "
            f"{chaser.name} had {_pct(chaser.possession_share)} of the ball over the match."
        )
    elif opener is not win:
        out.append(f"{opener.name} led first, so {win.name} won the game from behind.")
    elif first_minute >= 70:
        out.append(f"The game was goalless until {_minute(first_minute)}.")
    elif led_for:
        out.append(f"{win.name} scored first and were ahead for {led_for:.0f} minutes in all.")
    out.extend(_incidents(facts, x))
    if reds:
        effect = _red_card_effect(facts, reds[0])
        if effect:
            out.append(effect)

    totals = f"{_n(lose.xg, 2)} expected goals to {_n(win.xg, 2)}"
    if abs(lose.xg - win.xg) < EVEN_XG:
        out.append(
            f"The chances were close to even: {win.name} finished with {_n(win.xg, 2)} expected goals "
            f"and {lose.name} with {_n(lose.xg, 2)}."
        )
    elif lose.xg > win.xg:
        out.append(
            f"{lose.name} created more, {totals}"
            + (
                f", but none of their {lose.shots} shots was on target and {lose.blocked} were blocked."
                if lose.on_target == 0
                else f", and still lost {max(win.goals, lose.goals)}–{min(win.goals, lose.goals)}."
            )
        )
    else:
        out.append(
            f"The result matched the chances: {win.name} created {_n(win.xg, 2)} expected goals to "
            f"{_n(lose.xg, 2)}."
        )
    return out


def _vary(key: str, options: list[str], used: set[str] | None = None) -> str:
    """One of several phrasings, fixed per side and sentence.

    The two team sections are written by the same code, so without this the
    second side's paragraphs read as a copy of the first's with the names
    swapped: "a clear plan to overload one flank" twice on one page. That
    guards against a repeat of the SAME call site across sides, but not two
    different call sites landing on the same wording by coincidence (both
    sides' build-up read as a problem, each via its own _vary). `used`, when
    given, is the set of sentences already placed elsewhere in this article;
    the chosen option is skipped in favour of the next one (by the same
    deterministic order) if it is already in that set. Sentences are compared
    with their figures and names masked: "just 32% of their attempts" under one
    side and "just 33% of their attempts" under the other is the same sentence.
    """
    import re
    import zlib

    idx = zlib.crc32(key.encode("utf-8")) % len(options)
    if used is None:
        return options[idx]
    for offset in range(len(options)):
        candidate = options[(idx + offset) % len(options)]
        shape = re.sub(r"\d+(?:\.\d+)?", "#", candidate)
        shape = re.sub(r"(?:\b[A-Z][\w.'’-]*\s*)+", "@ ", shape)
        if shape not in used:
            used.add(shape)
            return candidate
    return options[idx]


def _with_ball(facts, x: _Extras, side, used: set[str] | None = None) -> list[str]:
    other = facts.other(side)
    t = x.thirds[side.key]
    context = _lead_context(facts, x, side)
    lanes = {"left": side.lane_left, "centre": side.lane_centre, "right": side.lane_right}
    total_lanes = sum(lanes.values())
    k = side.name
    out = []

    # 1. Shape and share of the ball
    shape = f" in a {side.formation}" if side.formation else ""
    if side.possession_share >= 58:
        intent = _vary(
            k + "poss",
            [
                f"{side.name} lined up{shape} and had the ball for long spells, {_pct(side.possession_share)} of it in all.",
                f"Set up{shape}, {side.name} had most of the ball: {_pct(side.possession_share)} of possession.",
                f"{side.name} played{shape} and kept the ball for most of the match, {_pct(side.possession_share)} of possession.",
            ],
            used,
        )
        if context == "trailing":
            behind = float((side.states.get("trailing") or {}).get("minutes") or 0)
            intent += f" They were behind for {behind:.0f} minutes of the match."
    elif side.possession_share <= 42:
        intent = _vary(
            k + "poss",
            [
                f"{side.name} lined up{shape} and spent most of the match without the ball, with {_pct(side.possession_share)} of possession.",
                f"Set up{shape}, {side.name} had only {_pct(side.possession_share)} of possession.",
            ],
            used,
        )
        if context == "leading":
            ahead = float((side.states.get("leading") or {}).get("minutes") or 0)
            intent += f" They were ahead for {ahead:.0f} minutes of the match."
    else:
        intent = _vary(
            k + "poss",
            [
                f"{side.name} lined up{shape} and had {_pct(side.possession_share)} of possession.",
                f"Set up{shape}, {side.name} had {_pct(side.possession_share)} of the ball.",
            ],
            used,
        )
    if side.directness >= 55:
        intent += _vary(
            k + "dir",
            [
                f" They went forward directly: {_pct(side.directness)} of the distance the ball covered in their possessions was gained towards goal.",
                f" Their play was direct, with {_pct(side.directness)} of the ball's movement taking it closer to goal.",
            ],
            used,
        )
    # The median side is at 36%, and 28% marks the least direct fifth.
    elif side.directness <= 28:
        intent += _vary(
            k + "dir",
            [
                f" Their play was not direct: {_pct(side.directness)} of the distance the ball covered in their possessions was gained towards goal.",
                f" Only {_pct(side.directness)} of the ball's movement in their possessions took it closer to goal.",
            ],
            used,
        )
    out.append(intent)

    # 2. Build-up under pressure
    if side.build_up_attempts:
        rate = side.build_up_success_rate
        own = t["own"]
        # Half of all sides in the 934 saved matches are at 33% or lower, so "a
        # problem" at 35% was said of most teams. 25% is the lowest fifth.
        if rate <= 25:
            text = _vary(
                k + "build",
                [
                    f"Playing out from the back was a problem. Only {_pct(rate)} of their attempts got the ball cleanly into midfield.",
                    f"They struggled to play out from the back: just {_pct(rate)} of their attempts reached midfield cleanly.",
                ],
                used,
            )
        elif rate >= 50:
            text = (
                f"They played out from the back well: {_pct(rate)} of their attempts reached midfield "
                f"cleanly against {other.name}'s first line."
            )
        else:
            text = _vary(
                k + "build",
                [
                    f"Of their attempts to play out from the back, {_pct(rate)} reached midfield cleanly.",
                    f"They got out from the back cleanly {_pct(rate)} of the time.",
                ],
                used,
            )
        if own["onward"]:
            text += " " + _vary(
                k + "onward",
                [
                    f"In all, {own['onward']} passes from their own third were completed straight into midfield.",
                    f"They sent {own['onward']} passes forward from their own third and into midfield in total.",
                ],
                used,
            )
        out.append(text)

    # 3. Progression and where they attacked
    mid = t["middle"]
    text = _vary(
        k + "mid",
        [
            f"In midfield they completed {_pct(mid['completion'])} of their passes and reached the final third {_times(side.final_third_entries)}",
            f"They completed {_pct(mid['completion'])} of their passes in the middle third and got into the final third {_times(side.final_third_entries)}",
        ],
        used,
    )
    if total_lanes:
        top_lane = max(lanes, key=lanes.get)
        share = _share(lanes[top_lane], total_lanes)
        if share >= 50 and top_lane != "centre":
            text += _vary(
                k + "lane",
                [
                    f", most of it down the {top_lane}: {_pct(share)} of those entries came on that side.",
                    f". The {top_lane} side was the route: {_pct(share)} of those entries went that way.",
                    f", leaning heavily on the {top_lane}, which took {_pct(share)} of the entries.",
                ],
                used,
            )
        elif share >= 50:
            text += ", most of it straight through the middle."
        elif share >= 45:
            where = "middle" if top_lane == "centre" else top_lane
            text += f", leaning towards the {where}: {_pct(share)} of those entries came that way."
        else:
            text += ", spread fairly evenly across the left, the centre and the right."
    else:
        text += "."
    out.append(text)

    # 4. The final third
    if side.box_entries:
        # The count the box-entries board prints ("12 times · 5 led to a shot"),
        # not a possession rate: "50% of those entries" read as 6 beside a 5.
        led = side.box_entries_to_shot
        text = _vary(
            k + "box",
            [
                f"They got into the box {_times(side.box_entries)}, and {led} of those entries led to a shot.",
                f"They reached the penalty area {_times(side.box_entries)}, and {led} of those visits led to a shot.",
            ],
            used,
        )
    else:
        text = "They never got into the box with the ball."
    if side.crosses >= 15:
        rate = _share(side.completed_crosses, side.crosses)
        # A completion rate is not a weapon on its own: Hull found a
        # teammate with 6 of 15 and finished with 0.35 xG in all. Judge
        # the crossing by what the attack produced.
        if rate < 25:
            text += (
                f" They put in {side.crosses} crosses and only {side.completed_crosses} "
                f"reached a teammate."
            )
        elif rate >= 35 and side.xg >= 1.0:
            text += (
                f" Their crossing worked: {side.completed_crosses} of "
                f"{side.crosses} found a teammate."
            )
        elif rate >= 35:
            text += (
                f" Their crosses found a teammate often enough, {side.completed_crosses} "
                f"of {side.crosses}, but the whole attack added up to "
                f"{side.xg:.2f} expected goals."
            )
    out.append(text)

    # 5. Chance quality and finishing
    if side.shots:
        if side.xg_per_shot < 0.09 and side.blocked >= side.shots * 0.35:
            text = (
                f"The chances were poor: {side.shots} shots at an average of {_n(side.xg_per_shot, 2)} "
                f"expected goals each, {side.blocked} of them blocked."
            )
        elif side.xg_per_shot >= 0.14:
            text = (
                f"When they shot it was from good positions: {side.shots} "
                f"{_plural(side.shots, 'shot')} worth {_n(side.xg, 2)} expected goals, "
                f"{_n(side.xg_per_shot, 2)} each."
            )
        else:
            text = _vary(
                k + "shots",
                [
                    f"They finished with {side.shots} shots worth {_n(side.xg, 2)} expected goals.",
                    f"It added up to {side.shots} shots and {_n(side.xg, 2)} expected goals.",
                ],
                used,
            )
        if side.big_chances == 1:
            text += " Only one was a clear chance."
        elif side.big_chances > 1:
            text += f" {_words(side.big_chances).capitalize()} were clear chances."
        if side.on_target == 0:
            text += f" No shot was on target, so {_keeper(other)} did not have to make a save."
        elif (
            side.goals == side.own_goals_for and other.gk_prevented >= 0.6 and other.gk_whole_match
        ):
            text += (
                f" {_keeper(other)} kept out everything that reached him: {side.on_target} on "
                f"target, no goal."
            )
        elif claim_gate(side.goals - side.own_goals_for, side.xg, margin=0.8):
            text += (
                f" The finishing made the difference: {side.goals - side.own_goals_for} goals "
                f"from chances worth {_n(side.xg, 2)}."
            )
        out.append(text)
    else:
        out.append("They did not manage a single shot.")

    # 6. Half-by-half
    first, second = side.half.get("first") or {}, side.half.get("second") or {}
    if first and second:
        f_xg, s_xg = float(first.get("xG") or 0), float(second.get("xG") or 0)
        if claim_gate(s_xg, f_xg, margin=0.4):
            out.append(
                f"They were more dangerous after the break, {_n(s_xg, 2)} expected goals against "
                f"{_n(f_xg, 2)} in the first half."
            )
        elif claim_gate(f_xg, s_xg, margin=0.4):
            out.append(
                f"Their threat faded after the break: {_n(f_xg, 2)} expected goals in the first half, "
                f"{_n(s_xg, 2)} in the second."
            )
    return out


def _without_ball(facts, x: _Extras, side, used: set[str] | None = None) -> list[str]:
    other = facts.other(side)
    k = side.name
    out = []
    # The height threshold reads the 0-100 mean of the six defensive actions; what
    # is printed is the board's figure, in metres, over the balls actually won.
    # No sentence names a block: "defended deep, winning the ball 47 m from their
    # own goal" came from reading one measure and printing the other.
    height = side.def_action_avg_x
    won = f"won the ball on average {side.ball_won_height_m:.0f} m from their own goal"
    ppda = side.ppda or 0
    if ppda and ppda <= 8 and height >= 38:
        text = _vary(
            k + "press",
            [
                f"{side.name} pressed high: {other.name} managed only {_n(ppda, 1)} build-up passes for every defensive action, and {side.name} {won}.",
                f"{side.name} defended high up the pitch. {other.name} got {_n(ppda, 1)} build-up passes for every defensive action, and {side.name} {won}.",
            ],
            used,
        )
    elif ppda and ppda <= 8:
        text = _vary(
            k + "press",
            [
                f"{side.name} pressed when {other.name} built out, allowing {_n(ppda, 1)} passes per defensive action, and {won}.",
                f"When {other.name} played out, {side.name} pressed: {_n(ppda, 1)} passes per defensive action. They {won}.",
            ],
            used,
        )
    elif ppda >= 13:
        text = (
            f"{side.name} pressed little. {other.name} had {_n(ppda, 1)} build-up passes for every "
            f"defensive action, and {side.name} {won}."
        )
    else:
        text = f"{side.name} allowed {_n(ppda, 1)} passes per defensive action and {won}."
    out.append(text)

    if side.high_regains:
        # The same set and the same count as the high-regains board beside
        # this paragraph: regains in the attacking 40% and the possessions that
        # went on to a shot. It used to quote every transition's shots here.
        text = _vary(
            k + "regain",
            [
                f"They won the ball back high {_times(side.high_regains)}",
                f"They took the ball off {other.name} high up the pitch {_times(side.high_regains)}",
            ],
            used,
        )
        if side.high_regain_shots:
            text += (
                f", and {side.high_regain_shots} of those regains "
                f"led to a shot, worth {_n(side.high_regain_xg, 2)} expected goals."
            )
        else:
            text += ", but none of those regains turned into a shot."
        out.append(text)

    text = _vary(
        k + "boxdef",
        [
            f"Closer to their own goal, {other.name} got into the box {_times(other.box_entries)} and shot {_times(other.shots)}.",
            f"In their own third, they faced {other.box_entries} box entries and {other.shots} shots.",
        ],
        used,
    )
    if other.shots and other.xg_per_shot < 0.09:
        averaged = "Those shots averaged" if other.shots > 1 else "It was worth"
        text += f" {averaged} {_n(other.xg_per_shot, 2)} expected goals" + (
            f", and {other.blocked} were blocked."
            if other.blocked >= 0.3 * other.shots and other.blocked > 1
            else "."
        )
    elif other.big_chances >= 2:
        text += " " + _vary(
            k + "gaveaway",
            [
                f"They gave away {_words(other.big_chances)} clear chances.",
                f"{_words(other.big_chances).capitalize()} of the chances they allowed were clear ones.",
            ],
            used,
        )
    out.append(text)

    if side.losses_to_shot:
        out.append(
            _vary(
                k + "loss",
                [
                    f"Of their {side.losses} open-play losses, {side.losses_to_shot} led to {_a(other.name)} shot within twelve seconds, worth {_n(side.loss_xg_conceded, 2)} expected goals.",
                    f"They lost the ball {_times(side.losses)} in open play, and {other.name} had a shot within twelve seconds of {side.losses_to_shot} of those losses, worth {_n(side.loss_xg_conceded, 2)} expected goals.",
                ],
                used,
            )
        )
    for goal in x.goals:
        if goal["errors"] and goal["side"] is other:
            # "The goal they conceded" read wrong when they conceded two, and
            # "lost the ball" did not fit a keeper's error at a corner: the
            # data records an error that led to the goal, so say that.
            which = (
                "The goal they conceded" if other.goals == 1 else "One of the goals they conceded"
            )
            out.append(
                f"{which} came from their own mistake: {_listed([surname(p) for p in goal['errors']])} "
                f"made the error that led to {other.name}'s goal on {_minute(goal['minute'])}."
            )
            break
    return out


def _scored_while_trailing(facts, goals: list) -> set:
    """Keys of the sides that scored at least once while behind."""
    score = {facts.home.key: 0, facts.away.key: 0}
    found = set()
    for goal in goals:
        key = goal["side"].key
        other = facts.away.key if key == facts.home.key else facts.home.key
        if score[key] < score[other]:
            found.add(key)
        score[key] += 1
    return found


def _bench_goals(rows) -> str:
    """'Osula scored and Willock set up a goal', from what each substitute did."""
    parts = []
    for r in rows.to_dict("records"):
        goals, assists = int(r["goals"] or 0), int(r["assists"] or 0)
        did = _listed(
            [
                ("scored" if goals == 1 else f"scored {_words(goals)}") if goals else "",
                ("set up a goal" if assists == 1 else f"set up {_words(assists)} goals")
                if assists
                else "",
            ]
        )
        parts.append(f"{surname(r['player'])} {did}")
    return _listed(parts)


def _changes(facts, goals: list | None = None, used: set[str] | None = None) -> list[str]:
    out = []
    came_back = _scored_while_trailing(facts, goals or [])
    bench = facts.bench
    if bench is not None and len(bench):
        for side in facts.sides:
            mine = bench[bench["team_id"].astype(float).astype(int) == side.team_id].sort_values(
                "minute"
            )
            if mine.empty:
                continue
            first = mine.iloc[0]
            decisive = mine[(mine["goals"] > 0) | (mine["assists"] > 0)]
            names = _listed([surname(r["player"]) for _, r in mine.head(3).iterrows()])
            text = (
                f"{side.name} made {len(mine)} {_plural(len(mine), 'change')}, the first on "
                f"{_minute(float(first['minute']))}, bringing on {names}"
                + (" among others" if len(mine) > 3 else "")
                + "."
            )
            created = float(mine["xG"].sum() + mine["xA"].sum())
            if len(decisive):
                text += f" Off the bench, {_bench_goals(decisive)}."
            elif round(created, 2) > 0:
                text += " " + _vary(
                    side.key + "subthreat",
                    [
                        f"The substitutes had {_n(created, 2)} expected goals and assists between them, "
                        f"and no goal.",
                        f"The bench added {_n(created, 2)} expected goals and assists without a goal.",
                    ],
                    used,
                )
            else:
                text += f" No {side.name} substitute had a shot or set one up."
            out.append(text)
    for side in facts.sides:
        trailing = side.states.get("trailing", {})
        minutes = float(trailing.get("minutes") or 0)
        if minutes >= 20:
            rate = 30 * float(trailing.get("xG") or 0) / minutes
            # Barcelona trailed for 35 minutes and equalised on 44'; "never
            # enough to force an equaliser" said the opposite of the scoreline.
            ending = (
                ", and they did score while behind."
                if side.key in came_back
                else " and did not score."
            )
            out.append(
                f"Behind for {minutes:.0f} minutes, {side.name} produced {rate:.2f} expected goals every "
                f"half-hour" + ending
            )
    return out


_ROLE_WORDS = {
    "GK": "goalkeeper",
    "DC": "centre-back",
    "DL": "left-back",
    "DR": "right-back",
    "DMC": "holding midfielder",
    "MC": "central midfielder",
    "ML": "left midfielder",
    "MR": "right midfielder",
    "AMC": "attacking midfielder",
    "AML": "left winger",
    "AMR": "right winger",
    "FW": "centre-forward",
    "FWL": "forward",
    "FWR": "forward",
    "DMR": "midfielder",
    "DML": "midfielder",
    "Sub": "substitute",
}


def _player_paragraph(
    side,
    p,
    goals_for: list,
    used: set[str] | None = None,
    whole_match: set[str] | None = None,
) -> str:
    """Two or three sentences on one player: his job, and how he did it."""
    name = p["name"]
    short = surname(name)
    role = _ROLE_WORDS.get(str(p.get("role") or "").upper(), "")
    minutes = float(p.get("minutes") or 0)
    at = f" as {_a(role)}" if role and role != "substitute" else ""
    scored = [g for g in goals_for if g["scorer"] == name]
    assisted = [g for g in goals_for if g["assist"] == name]
    sentences = []
    if scored:
        on = _listed([_minute(g["minute"]) for g in scored])
        sentences.append(f"{name} scored on {on}.")
    elif assisted:
        made: dict[str, list[str]] = {}
        for g in assisted:
            made.setdefault(surname(g["scorer"]), []).append(_minute(g["minute"]))
        what = "the goal" if len(assisted) == 1 else f"{_words(len(assisted))} goals,"
        whose = _listed([f"for {scorer} on {_listed(on)}" for scorer, on in made.items()])
        sentences.append(f"{name} made {what} {whose}.")
    elif whole_match and name in whole_match:
        sentences.append(f"{name} played the full match{at}.")
    else:
        sentences.append(f"{name} played {minutes:.0f} minutes{at}.")
    detail = []
    if p.get("progressive_passes", 0) >= 6:
        detail.append(f"played {p['progressive_passes']} progressive passes")
    if p.get("progressive_carries", 0) >= 3:
        detail.append(f"carried the ball forward {_times(p['progressive_carries'])}")
    if p.get("xA", 0) >= 0.25:
        detail.append(f"set up chances worth {p['xA']:.2f} expected goals")
    if p.get("shots", 0) >= 3 and not scored:
        detail.append(
            f"took {p['shots']} shots worth {p.get('xG', 0):.2f} expected goals without scoring"
        )
    if p.get("takeons_won", 0) >= 3:
        detail.append(f"beat his man {_times(p['takeons_won'])}")
    defending = p.get("recoveries", 0) + p.get("interceptions", 0) + p.get("tackles_won", 0)
    if defending >= 8:
        detail.append(f"won the ball back {_times(defending)}")
    if p.get("clearances", 0) >= 5:
        detail.append(f"made {p['clearances']} clearances")
    if not detail:
        if p.get("key_passes", 0) >= 2:
            detail.append(f"created {p['key_passes']} shooting chances for teammates")
        if p.get("touches", 0) >= 40:
            detail.append(
                f"completed {p.get('pass_pct', 0):.0f}% of his passes from {p['touches']} touches"
            )
        if p.get("box_entries", 0) >= 2:
            detail.append(f"got the ball into the box {_times(p['box_entries'])}")
    if detail:
        line = f"{short} " + _listed(detail[:3]) + "."
        sentences.append(line[0].upper() + line[1:])
    chain = float(p.get("xGChain") or 0)
    own = float(p.get("xG") or 0) + float(p.get("xA") or 0)
    if chain >= 0.6 and chain >= 2 * max(own, 0.05):
        sentences.append(
            _vary(
                name + "chain",
                [
                    f"The possessions he touched were worth {chain:.2f} expected goals; his own "
                    f"shots and passes for shots came to {own:.2f}.",
                    f"He was part of possessions worth {chain:.2f} expected goals, against {own:.2f} "
                    f"from his own shots and passes for shots.",
                ],
                used,
            )
        )
    elif p.get("pass_pct", 0) >= 88 and p.get("passes", 0) >= 50:
        sentences.append(f"He completed {p['pass_pct']:.0f}% of his {p['passes']} passes.")
    return " ".join(sentences)


def _whole_match_players(facts, side) -> set[str] | None:
    """Who started and was still on at the end, or None when no change is recorded.

    "Played the full match" used to be printed from 85 minutes up, and Harvey
    Barnes went off on 85' against Manchester City with 88 to his name.
    """
    if not facts.substitutions:
        return None
    changed = {s["player"] for s in facts.substitutions if s.get("team") == side.name}
    changed |= {c["player"] for c in facts.cards if c.get("colour") == "Red"}
    return {
        p["name"]
        for p in side.players
        if p["name"] not in changed and str(p.get("role") or "").lower() != "sub"
    }


def _players(facts, x: _Extras, used: set[str] | None = None) -> list[str]:
    out = []
    for side in facts.sides:
        goals_for = [g for g in x.goals if g["side"] is side and not g["own_goal"]]
        ranked = sorted(side.players, key=lambda p: p.get("score", 0), reverse=True)
        must = [
            p
            for p in side.players
            if any(g["scorer"] == p["name"] or g["assist"] == p["name"] for g in goals_for)
        ]
        chosen = []
        for p in must + ranked:
            if p not in chosen and str(p.get("role") or "").upper() != "GK":
                chosen.append(p)
            if len(chosen) == 3:
                break
        whole_match = _whole_match_players(facts, side)
        for i, p in enumerate(chosen):
            text = _player_paragraph(side, p, goals_for, used, whole_match)
            out.append(f"For {side.name}, {text}" if i == 0 else text)
    for side in facts.sides:
        if side.gk_prevented >= 0.6 and side.gk_name:
            # gk_conceded leaves out penalties and own goals, so on its own it
            # printed "conceded 0" beside a penalty scored past him.
            against = facts.other(side).goals
            conceded = f"conceded {side.gk_conceded}"
            if against != side.gk_conceded:
                mine = [g for g in x.goals if g["side"] is not side]
                pens = sum(1 for g in mine if g["penalty"] and not g["own_goal"])
                ogs = sum(1 for g in mine if g["own_goal"])
                left_out = _listed(
                    [
                        ("the penalty" if pens == 1 else f"{pens} penalties") if pens else "",
                        ("the own goal" if ogs == 1 else f"{ogs} own goals") if ogs else "",
                    ]
                )
                if not side.gk_whole_match:
                    # The rest went past the keeper who played the other part.
                    conceded = f"conceded {side.gk_conceded} while he was on the pitch"
                    conceded += ", penalties and own goals aside" if left_out else ""
                elif left_out and side.gk_conceded + pens + ogs == against:
                    conceded = f"conceded {against}, {side.gk_conceded} excluding {left_out}"
                else:
                    conceded = f"conceded {against} in all"
            out.append(
                f"{side.gk_name} faced shots worth {side.gk_psxg_faced:.2f} post-shot "
                f"expected goals and {conceded}, about {side.gk_prevented:.1f} goals prevented."
            )
    return out


def _chances_line(side) -> str:
    """What a side made of its chances: clear ones, shots on target and goals."""
    scored = side.goals - side.own_goals_for
    return (
        f"{side.name} had {_words(side.big_chances)} clear "
        f"{_plural(side.big_chances, 'chance')}, put {_none(side.on_target)} of {side.shots} "
        f"{_plural(side.shots, 'shot')} on target and scored {_words(scored) if scored else 'none'}."
    )


def _transition_line(facts) -> str:
    """The transition board beside the verdict, in one sentence."""
    home, away = facts.home, facts.away
    if not (home.transitions or away.transitions):
        return ""
    return (
        f"On transitions, {home.name} had {home.transition_shots} "
        f"{_plural(home.transition_shots, 'shot')} from {home.transitions} breaks and {away.name} "
        f"{away.transition_shots} from {away.transitions}."
    )


def _draw_verdict(facts) -> str:
    """A draw read from the territory and chances, not assumed to be even."""
    top = max(facts.sides, key=lambda s: s.field_tilt)
    other_top = facts.other(top)
    better = max(facts.sides, key=lambda s: s.xg)
    other_better = facts.other(better)
    tilt_decisive = claim_gate(top.field_tilt, other_top.field_tilt, margin=15)
    xg_decisive = claim_gate(better.xg, other_better.xg, margin=0.6)
    xg = f"{_n(better.xg, 2)} expected goals to {_n(other_better.xg, 2)}"
    territory = f"{top.name} held {_pct(top.field_tilt)} of the final-third passing"
    if not tilt_decisive and not xg_decisive:
        return (
            f"Neither side had a clear edge: {territory}, and {better.name} had {xg}."
            if better.xg > other_better.xg
            else f"Neither side had a clear edge: {territory}, and the expected goals were level."
        )
    if tilt_decisive and xg_decisive and top is better:
        return (
            f"{territory} and had the better chances ({xg}), but {other_better.name} took a point."
        )
    if tilt_decisive and xg_decisive:
        return f"{territory}, while {better.name} had the better chances ({xg})."
    if tilt_decisive:
        return f"{territory}, but the chances were close ({xg})."
    return f"Territory was shared, and {better.name} had the better chances ({xg})."


def _verdict(facts, x: _Extras) -> list[str]:
    win = facts.winner()
    if win is None:
        return [_draw_verdict(facts), _chances_line(facts.home), _chances_line(facts.away)]
    lose = facts.other(win)
    # What they scored themselves: a chance is not taken by the other side's own goal.
    lose_scored = lose.goals - lose.own_goals_for
    xg_to = f"{_n(win.xg, 2)} expected goals to {_n(lose.xg, 2)}"
    out = []
    if lose.field_tilt > win.field_tilt and lose.xg >= win.xg and not _territory_even(facts):
        if win.possession_share < 45:
            how = "without the ball" if win.possession_share < 40 else "with less of the ball"
            out.append(
                f"{win.name} won {how}, {_pct(win.possession_share)} of possession, "
                f"{_pct(win.field_tilt)} of the final-third passing and {xg_to}."
            )
        else:
            out.append(
                f"{win.name} won although {lose.name} had more of the final-third passing "
                f"({_pct(lose.field_tilt)}) and chances worth {_n(lose.xg, 2)} expected goals to {_n(win.xg, 2)}."
            )
        if lose.big_chances <= 1:
            out.append(
                f"{lose.name} got into the box {_times(lose.box_entries)}; the clear chances were not "
                f"there. " + _chances_line(lose)
            )
        else:
            out.append(_chances_line(lose))
    elif lose.xg - win.xg >= EVEN_XG:
        # Barcelona won with the territory but Atletico had the better chances:
        # "better chances" in the verdict contradicted the xG in the article.
        out.append(
            f"{lose.name} had the better chances, {_n(lose.xg, 2)} expected goals to {_n(win.xg, 2)}, "
            + (
                "and the final-third passing was close to even. "
                if _territory_even(facts)
                else f"and {win.name} had {_pct(win.field_tilt)} of the final-third passing. "
            )
            + (
                "The margin was an own goal."
                if win.goals - win.own_goals_for <= lose_scored
                else "The margin came from finishing and goalkeeping."
            )
        )
        if lose.big_chances > lose_scored:
            out.append(
                f"{lose.name} lost the game in front of goal"
                f": {_words(lose.big_chances)} clear {_plural(lose.big_chances, 'chance')} and "
                f"{lose_scored} {_plural(lose_scored, 'goal')}."
            )
        else:
            out.append(_chances_line(lose))
    else:
        territory = (
            "The final-third passing was close to even"
            if _territory_even(facts)
            else f"{win.name} had {_pct(win.field_tilt)} of the final-third passing"
        )
        link = "but" if win.field_tilt < lose.field_tilt and not _territory_even(facts) else "and"
        out.append(
            f"{territory}, and so were the chances: {xg_to} in {win.name}'s favour."
            if _territory_even(facts) and 0 < win.xg - lose.xg < EVEN_XG
            else f"{territory}, {link} the chances were close: {_n(win.xg, 2)} expected goals for "
            f"{win.name} and {_n(lose.xg, 2)} for {lose.name}."
            if abs(win.xg - lose.xg) < EVEN_XG
            else f"{territory}, and {win.name} had the better chances, {xg_to}."
            if _territory_even(facts)
            else f"{territory} {link} the better chances, {xg_to}."
        )
        # The losing side's build-up explains the result only where it was
        # worse than the winner's: 32% was blamed for a defeat to a side on 33%.
        if (
            lose.build_up_attempts
            and lose.build_up_success_rate < 40
            and win.build_up_success_rate - lose.build_up_success_rate >= 10
        ):
            out.append(
                f"{lose.name} got out from the back less often: {_pct(lose.build_up_success_rate)} of "
                f"their attempts reached midfield cleanly, against {_pct(win.build_up_success_rate)} for "
                f"{win.name}."
            )
        out.append(_chances_line(win))
        out.append(_chances_line(lose))
    return out


# ----------------------------------------------------------------------------
# Measures added in the November 2026 review
# ----------------------------------------------------------------------------


def _extras(facts, events) -> dict:
    from football_analysis.metrics.match_extras import match_extras

    info = {"home_id": facts.home.team_id, "away_id": facts.away.team_id}
    try:
        return match_extras(events, info)
    except Exception:
        return {}


def _deserved(facts, extras: dict) -> list[str]:
    """Expected points, control, and where the chances came from."""
    if not extras:
        return []
    home, away = facts.home, facts.away
    xp, control = extras["expected_points"], extras["game_control"]
    out = [
        f"Price every shot at its expected-goals value and {home.name} win "
        f"{xp['home_win']:.0%} of the time, {away.name} {xp['away_win']:.0%}, with "
        f"{xp['draw']:.0%} draws: {xp['home_xpts']:.1f} expected points to {xp['away_xpts']:.1f}. "
        f"{home.name} were the likelier winner for {control['home']:.0f}% of the match, "
        f"{away.name} for {control['away']:.0f}%."
    ]
    lines = []
    for side, key in ((home, "home"), (away, "away")):
        sit = extras[key]["xg_by_situation"]
        # The side's own xG total, not a sum of rounded parts: that printed
        # 2.23 here beside 2.22 everywhere else.
        total = side.xg or sum(v["xG"] for v in sit.values()) or 0.0
        dead = sum(sit[s]["xG"] for s in ("Corner", "Free kick"))
        if total >= 0.3 and dead / total >= 0.4:
            lines.append(
                f"{dead:.2f} of {side.name}'s {total:.2f} expected goals came from dead balls"
            )
        counter = sit["Counter"]
        if counter["shots"] >= 2:
            lines.append(
                f"{side.name} had {counter['shots']} shots on the counter worth {counter['xG']:.2f}"
            )
    if lines:
        out.append("; ".join(lines) + ".")
    sp = [(side, extras[key]["set_pieces"]) for side, key in ((home, "home"), (away, "away"))]
    out.append(
        " ".join(
            f"{side.name} took {s['corners']} corners and {_none(s['corners_to_shot'])} of them brought a shot within ten seconds."
            for side, s in sp
        )
    )
    return out


def _pressing_over_time(facts, extras: dict) -> list[str]:
    if not extras:
        return []
    out = []
    for side, key in ((facts.home, "home"), (facts.away, "away")):
        rows = [r for r in extras[key]["ppda_timeline"] if r["ppda"] is not None]
        if len(rows) < 3:
            continue
        first = sum(r["passes"] for r in rows if r["start"] < 45) / max(
            1, sum(r["actions"] for r in rows if r["start"] < 45)
        )
        second = sum(r["passes"] for r in rows if r["start"] >= 45) / max(
            1, sum(r["actions"] for r in rows if r["start"] >= 45)
        )
        hardest = min(rows, key=lambda r: r["ppda"])
        # "Stopped pressing" only when a pressing first half (PPDA under 10)
        # gave way to a passive second (13 or more); 13.5 -> 17.0 is less, not none.
        trend = (
            "pressed harder after the break"
            if second < first * 0.85
            else "stopped pressing after the break"
            if first < 10 and second >= 13
            else "pressed less after the break"
            if second > first * 1.15
            else "pressed at much the same intensity in both halves"
        )
        out.append(
            f"{side.name} {trend} (PPDA {first:.1f} before, {second:.1f} after), "
            f"and were at their most aggressive between {hardest['start']}' and {hardest['end']}' "
            f"({hardest['ppda']:.1f})."
        )
    return out


def _vaep_lines(events, facts) -> list[str]:
    from football_analysis.metrics.vaep import load_model, player_vaep

    if load_model() is None:
        return []
    table = player_vaep(events)
    if table.empty:
        return []
    top = table.head(3)
    names = [f"{_surname_of(r.player)} ({r.vaep:+.2f})" for r in top.itertuples()]
    defender = table.sort_values("defensive", ascending=False).iloc[0]
    out = [f"The highest VAEP totals in the match were {', '.join(names[:-1])} and {names[-1]}."]
    if defender.player not in set(top.player) and defender.defensive >= 0.15:
        out.append(
            f"Without the ball, {_surname_of(defender.player)} did the most to lower the opponent's "
            f"chances ({defender.defensive:+.2f})."
        )
    return out


def _surname_of(name: str) -> str:
    return surname(str(name))


# ----------------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------------


def _visual(out: Path, token: str, slug: str | None = None) -> list[Path]:
    for path in sorted(out.glob("[0-9]*.png")):
        stem = path.stem
        if token in stem and (slug is None or stem.endswith(slug)):
            return [path]
    return []


def _load_package(out: Path):
    from football_analysis.metrics.match_facts import load_match

    facts = load_match(out)
    events = pd.read_csv(out / "events.csv", encoding="utf-8-sig")
    return facts, events, _Extras(facts, events)


def package_headline(out_dir) -> tuple[str, str]:
    """The article's title and standfirst for a package, as the article prints them.

    The single entry point for "what is this match's headline": the article,
    the Word file, the PDF and the story cover all take it from here, so they
    cannot open on different sentences about one match.
    """
    from football_analysis.prose.prose_hygiene import clean

    facts, _events, x = _load_package(Path(out_dir))
    title, standfirst = headline(facts, x)
    return clean(title), clean(standfirst)


def headline_from_frames(
    events: pd.DataFrame,
    xg: pd.DataFrame,
    team_metrics: pd.DataFrame,
    player_metrics: pd.DataFrame,
    info: dict,
) -> tuple[str, str]:
    """Compute the same tactical headline directly from in-memory frames."""
    from football_analysis.metrics.match_facts import facts_from_frames
    from football_analysis.prose.prose_hygiene import clean

    facts = facts_from_frames(events, xg, team_metrics, info)
    x = _Extras(facts, events)
    title, standfirst = headline(facts, x)
    return clean(title), clean(standfirst)


def _enriched_side_metrics(out: Path) -> dict[str, dict[str, float]]:
    """Read optional enriched side columns from team_advanced_metrics.csv."""
    path = out / "team_advanced_metrics.csv"
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return {}
    out_map: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        key = str(row.get("side") or "").strip().lower()
        if key not in {"home", "away"}:
            continue
        vals: dict[str, float] = {}
        for col, val in row.items():
            try:
                num = float(val)
                if num == num:
                    vals[str(col)] = num
            except (TypeError, ValueError):
                continue
        out_map[key] = vals
    return out_map


def _corridor_and_shot_paragraphs(facts, enriched: dict[str, dict[str, float]]) -> list[str]:
    """Narrative reading of Zone Fourteen, half-space passing, and box shot zones."""
    home, away = facts.home, facts.away
    hm, am = enriched.get("home", {}), enriched.get("away", {})
    out: list[str] = []
    if "half_space_passes" in hm and "half_space_passes" in am:

        def corridors(m):
            whole = {k: int(round(m.get(k, 0))) for k in _CORRIDORS}
            return (
                f"{whole['half_space_passes']} passes into the half-spaces "
                f"({whole['left_half_space_passes']} left, {whole['right_half_space_passes']} right) "
                f"and {_none(whole['zone14_passes'])} into Zone Fourteen"
            )

        out.append(f"{home.name} completed {corridors(hm)}. {away.name} completed {corridors(am)}.")
    if "npxG" in hm and "npxG" in am:
        for side, m in ((home, hm), (away, am)):
            # The box shots include any penalty, so the total beside them has to.
            total, open_play = side.xg, float(m["npxG"])
            kinds = [
                _plural_count(int(round(m.get(key, 0))), word)
                for key, word in (
                    ("headed_shots", "header"),
                    ("first_touch_shots", "first-time shot"),
                )
                if round(m.get(key, 0))
            ]
            six_yard, outside = (
                round(m.get(k, 0)) for k in ("small_box_shots", "out_of_box_shots")
            )
            out.append(
                f"{side.name} had {total:.2f} expected goals"
                + (f", {open_play:.2f} without penalties. " if total - open_play >= 0.05 else ". ")
                + f"{_plural_count(int(round(m.get('box_shots', 0))), 'shot').capitalize()} came from "
                f"inside the penalty box ({m.get('box_xg', 0.0):.2f} xG), {_none(six_yard)} of them in "
                f"the six-yard box"
                + (f" ({m.get('small_box_xg', 0.0):.2f})" if six_yard else "")
                + f", and {_none(outside)} from outside"
                + (f" ({m.get('out_of_box_xg', 0.0):.2f})." if outside else ".")
                + (f" The shots include {_listed(kinds)}." if kinds else "")
            )
    return out


def _high_turnover_paragraphs(facts, enriched: dict[str, dict[str, float]]) -> list[str]:
    """Narrative reading of high turnovers forced and defensive errors under pressure."""
    hm, am = enriched.get("home", {}), enriched.get("away", {})
    if "high_turnovers" not in hm or "high_turnovers" not in am:
        return []
    out: list[str] = []
    for side, m in ((facts.home, hm), (facts.away, am)):
        hi = int(round(m.get("high_turnovers", 0)))
        hi_sh = int(round(m.get("high_turnovers_to_shot", 0)))
        hi_xg = float(m.get("high_turnover_xG", 0.0))
        errs = int(round(m.get("errors", 0)))
        err_sh = int(round(m.get("errors_to_shot", 0)))
        err_gl = int(round(m.get("errors_to_goal", 0)))
        worth = f", {hi_xg:.2f} xG" if hi_sh else ""
        # The count leaves out own goals, so a nought is not printed: it sat under
        # "Penders made the error that led to Tottenham's goal".
        to_goal = f", {err_gl} leading to a goal" if err_gl else ""
        out.append(
            f"{side.name} forced {_plural_count(hi, 'high turnover')} in the attacking third "
            f"({_none(hi_sh)} leading to a shot{worth}) and made "
            + (
                f"{_plural_count(errs, 'defensive error')} ({_none(err_sh)} ending in an opponent "
                f"shot{to_goal})."
                if errs
                else "no defensive errors."
            )
        )
    return out


def _none(n) -> str:
    """'none', or the figure: '0 of them brought a shot' is a table cell, not a sentence."""
    return str(int(n)) if int(n) else "none"


def _plural_count(val: int, singular: str, plural: str | None = None) -> str:
    word = singular if val == 1 else (plural or f"{singular}s")
    return f"{val} {word}"


def build_tactical_article(out_dir, match_info, context=None):
    """The article, or None when the package lacks what it needs."""
    from football_analysis.prose.match_article import Article, Section, _cover_image
    from football_analysis.prose.prose_hygiene import clean

    out = Path(out_dir)
    facts, events, x = _load_package(out)
    enriched = _enriched_side_metrics(out)
    title, standfirst = headline(facts, x)
    home, away = facts.home, facts.away

    # Each section opens on what its figures show, in one or two sentences,
    # and goes straight to the match. The "Tactical context", "Phase
    # transition" and "Next visual" paragraphs that used to sit round them were
    # the same words in every article with the club names changed.
    extras = _extras(facts, events)
    sections = [
        Section(
            "How the match was decided",
            [
                "How to read the xG flow and goal origins: each step up is a shot, taller for a "
                "better chance, and a flat line is a spell without one. The pitch shows where the "
                "possession behind each goal began.",
                *_story(facts, x),
            ],
            _visual(out, "xg_flow") + _visual(out, "goal_origins"),
        ),
    ]

    deserved = _deserved(facts, extras)
    if deserved:
        sections.append(
            Section(
                "What the chances were worth",
                [
                    "How to read control, expected points and set pieces: every shot is given its "
                    "expected-goals value as its chance of going in, and the win, draw and points "
                    "figures are worked out from all of them together.",
                    *deserved,
                ],
                _visual(out, "control_and_points") + _visual(out, "set_pieces"),
            )
        )

    corridor_vis = _visual(out, "creation_corridors") + _visual(out, "shot_zones_map")
    corridor_data = _corridor_and_shot_paragraphs(facts, enriched)
    if corridor_vis or corridor_data:
        sections.append(
            Section(
                "Creation corridors and shot anatomy",
                [
                    "How to read the creation corridors and shot zones: Zone Fourteen is the central "
                    "strip just outside the box, with a half-space on either side of it. On the shot "
                    "pitches a bigger mark is a better chance.",
                    *corridor_data,
                ],
                corridor_vis[:3],
            )
        )

    # Shared across both sides so the second side's _vary picks never repeat
    # a sentence the first side already placed (see _vary's docstring).
    used_sentences: set[str] = set()
    for side in facts.sides:
        # The second side's figures are read the same way, so they are explained once.
        first = side is facts.sides[0]
        ball_note = (
            "How to read the pass map and box entries: the first figure draws every "
            "pass, completed or not, by the third it started in. The second draws only the "
            "passes and carries that took the ball into the penalty area."
        )
        defence_note = (
            "How to read the defensive activity and high regains: the first figure "
            "places the tackles, interceptions and recoveries. The second marks each ball won "
            "in the 40% of the pitch nearest the other goal, and which of them led to a shot."
        )
        sections.append(
            Section(
                f"{side.name} with the ball",
                [
                    *([ball_note] if first else []),
                    *_with_ball(facts, x, side, used_sentences),
                ],
                _visual(out, "pass_map", side.slug) + _visual(out, "box_entries", side.slug),
            )
        )
        sections.append(
            Section(
                f"{side.name} without the ball",
                [
                    *([defence_note] if first else []),
                    *_without_ball(facts, x, side, used_sentences),
                ],
                _visual(out, "defensive_activity", side.slug)
                + _visual(out, "high_regains", side.slug),
            )
        )

    pressing = _pressing_over_time(facts, extras) + _high_turnover_paragraphs(facts, enriched)
    if pressing:
        sections.append(
            Section(
                "Pressing through the match",
                [
                    "How to read the pressing timeline and high turnovers: PPDA is the number of passes "
                    "the opponent gets for each defensive action, in fifteen-minute windows, so a lower "
                    "figure is a harder press. The pitches mark balls won in the final third and the "
                    "errors made near goal.",
                    *pressing,
                ],
                _visual(out, "pressing_timeline") + _visual(out, "high_turnovers_errors"),
            )
        )

    changes = _changes(facts, x.goals, used_sentences)
    if changes:
        sections.append(
            Section(
                "Changes, game state and the last half-hour",
                [
                    "How to read match momentum and game state: momentum is the threat (xT) each side's "
                    "passes added over a rolling eight minutes. The game-state figure splits shots, "
                    "chances and box entries by the score at the time.",
                    *changes,
                ],
                _visual(out, "match_momentum") + _visual(out, "game_state"),
            )
        )

    sections.append(
        Section(
            "The players who shaped it",
            [
                "How to read action value (VAEP): every action is priced by how much it raised a "
                "side's chance of scoring and lowered its chance of conceding.",
                *_players(facts, x, used_sentences),
                *_vaep_lines(events, facts),
            ],
            _visual(out, "action_value"),
        )
    )

    sections.append(
        Section(
            "What decided it",
            [
                "How to read zones of control and transitions: the zone map is coloured for the side "
                "that touched the ball more in each part of the pitch. The transition figure follows "
                "each break to its shot, or to where it ended.",
                *_verdict(facts, x),
                _transition_line(facts),
            ],
            (_visual(out, "dominating_zones") + _visual(out, "transition_outcomes"))[:3],
            pull_quote=(
                f"{home.name} {_n(home.xg, 2)} xG ({_pct(home.field_tilt)} field tilt) vs. "
                f"{away.name} {_n(away.xg, 2)} xG ({_pct(away.field_tilt)} field tilt)"
            ),
        )
    )

    for section in sections:
        section.paragraphs = [clean(p) for p in section.paragraphs if p]
        section.notes = bool(section.gallery)

    used = {p.resolve() for s in sections for p in s.visuals}
    appendix = [p for p in sorted(out.glob("[0-9]*.png")) if p.resolve() not in used]
    appendix += sorted((out / "player_profiles").glob("*/*.png"))
    sections.append(
        Section(
            "Complete visual guide",
            ["The rest of the match's figures and the player profiles, each with a short reading."],
            appendix,
            gallery=True,
        )
    )
    strap = " · ".join(
        str(v)
        for v in [match_info.get("competition", ""), match_info.get("date", ""), "MATCH STUDY"]
        if v
    )
    # The cover approved in the November 2026 review: floodlights in both
    # clubs' colours, the gradient score and every shot standing on a
    # broadcast pitch. The report's comparison card is the fallback.
    from football_analysis.visuals.cover_art import build_cover_art

    try:
        xg_frame = pd.read_csv(out / "xg.csv", encoding="utf-8-sig")
    except Exception:
        xg_frame = pd.DataFrame()
    cover = build_cover_art(
        events,
        xg_frame,
        {
            **match_info,
            "home_id": home.team_id,
            "away_id": away.team_id,
            "home_name": home.name,
            "away_name": away.name,
        },
        out,
        home_color=home.colour,
        away_color=away.colour,
        headline=clean(title),
        standfirst=clean(standfirst),
    )
    if cover is None:
        cover = _cover_image(out)
    return Article(
        clean(title), clean(standfirst), strap, sections, cover, home.name, away.name, context
    )
