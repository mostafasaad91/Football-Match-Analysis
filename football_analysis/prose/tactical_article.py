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
                }
            )
        return out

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

    has_late_goal = any(g["minute"] >= 82 for g in x.goals)

    if win is None:
        better = max(facts.sides, key=lambda s: s.xg)
        other = facts.other(better)
        top = max(facts.sides, key=lambda s: s.field_tilt)
        top_other = facts.other(top)
        if reds:
            sent = surname(reds[0]["player"])
            title = _cap_headline(
                prefix,
                f"How {sent}'s Dismissal Reshaped a Shared Tactical Contest",
                f"{sent}'s Red Reshapes the Match",
            )
        elif _second_half_flip(top, top_other):
            if _has_set_piece(top_other):
                title = _cap_headline(
                    prefix,
                    "High-Press Traps and Set Pieces Flip a One-Way First Half",
                    "Press Traps & Set Pieces Flip It",
                )
            elif _has_error_goal(top_other):
                title = _cap_headline(
                    prefix,
                    "High-Press Traps Flip a One-Way First Half",
                    "Press Traps Flip the First Half",
                )
            else:
                title = _cap_headline(
                    prefix,
                    "Two Opposite Halves Turn Territorial Control Into a Stalemate",
                    "Opposite Halves Split the Spoils",
                )
        elif top.field_tilt >= 60 and _only_dead_balls(top) and _fading_penetration(top):
            title = _cap_headline(
                prefix,
                "Full Control, Fading Penetration — and a Set-Piece Rescue",
                "Territory Stalls Until a Set Piece",
            )
        elif top.field_tilt >= 60 and claim_gate(top.xg, top_other.xg, margin=0.6):
            if _has_set_piece(top_other) and not _only_dead_balls(top):
                title = _cap_headline(
                    prefix,
                    "All the Territory, Wasted Chances — and a Dead-Ball Equaliser",
                    "Dominance Undone by a Dead Ball",
                )
            elif _fading_penetration(top):
                title = _cap_headline(
                    prefix,
                    "Heavy Ball Control Runs Out of Ideas Against a Compact Block",
                    "Control Stalls Against a Low Block",
                )
            else:
                title = _cap_headline(
                    prefix,
                    "Territorial Siege Falls Short When Clear Box Chances Go Begging",
                    "Siege Without Clinical Finishing",
                )
        elif top.field_tilt >= 60 and top_other.xg >= top.xg:
            # Dead balls are named only where one was scored: Fulham 1-1 Newcastle
            # was two open-play goals, one of them from an error.
            if _has_set_piece(top_other):
                title = _cap_headline(
                    prefix,
                    "Direct Press Traps and Dead Balls Rival Sustained Possession",
                    "Direct Transitions Rival Territory",
                )
            elif _has_error_goal(top_other):
                title = _cap_headline(
                    prefix,
                    "Direct Press Traps Rival Sustained Possession",
                    "Direct Transitions Rival Territory",
                )
            else:
                title = _cap_headline(
                    prefix,
                    "Counter-Punching Precision Answers Heavy Final-Third Control",
                    "Sharp Counters Meet Possession Siege",
                )
        elif home.goals + away.goals >= 4:
            title = _cap_headline(
                prefix,
                "Pressed Build-Up and Vertical Breaks Trade Blows All Match",
                "Open Transitions Trade Blows",
            )
        elif max(home.xg, away.xg) < 1.1:
            title = _cap_headline(
                prefix,
                "Mid-Block Discipline Starves Both Boxes in a Tight Stalemate",
                "Compact Blocks Starve Both Boxes",
            )
        else:
            title = _cap_headline(
                prefix,
                "Balanced Territory and Matched Pressing Keep Both Plans Level",
                "Balanced Control Splits the Points",
            )
    else:
        lose = facts.other(win)
        dominated = lose.field_tilt >= 58 and lose.xg >= win.xg
        if reds:
            red = reds[0]
            sent = surname(red["player"])
            if red.get("side") == lose.key:
                title = _cap_headline(
                    prefix,
                    f"How {sent}'s Red Card Broke Open a Compact Defensive Shape",
                    f"{sent}'s Red Unlocks the Block",
                )
            else:
                title = _cap_headline(
                    prefix,
                    "Compact Rest Defence Down to Ten Holds Under Heavy Pressure",
                    f"{win.name} Hold Firm Down to Ten",
                )
        elif dominated and lose.on_target == 0:
            title = _cap_headline(
                prefix,
                "Compressing the Central Lanes Leaves Full Possession Toothless",
                "Low Block Shuts Down Every Lane",
            )
        elif dominated and win.gk_prevented >= 0.8:
            keeper = surname(win.gk_name) or "Keeper"
            title = _cap_headline(
                prefix,
                f"{keeper}'s Shot-Stopping Defies a Sustained Territorial Siege",
                f"{keeper} Holds Out Under Siege",
            )
        elif dominated and _has_set_piece(win) and win.possession_share < 45:
            title = _cap_headline(
                prefix,
                "Defensive Block Discipline and Set-Piece Bite Topple Ball Share",
                "Compact Block & Set Pieces Win It",
            )
        elif dominated:
            title = _cap_headline(
                prefix,
                "Clinical Transition Strikes Outlast Heavy Territorial Control",
                "Transitions Beat Territorial Edge",
            )
        elif win.xg >= lose.xg * 1.8 and win.field_tilt >= 55:
            title = _cap_headline(
                prefix,
                "Final-Third Lockout Turns Territorial Pressure Into Clean Chances",
                f"{win.name} Lock Out All Phases",
            )
        elif _second_half_flip(lose, win):
            title = _cap_headline(
                prefix,
                "Second-Half Tactical Adjustment Reverses a One-Way Opening Half",
                "Half-Time Shift Swings the Match",
            )
        elif _only_dead_balls(win) and abs(win.goals - lose.goals) == 1:
            title = _cap_headline(
                prefix,
                "When Open Play Locks Up, Set-Piece Design Breaks the Balance",
                "Dead-Ball Routines Settle It",
            )
        elif has_late_goal and abs(win.goals - lose.goals) == 1:
            title = _cap_headline(
                prefix,
                "Patience Against a Compact Block Finds Its Closing Opening",
                "Late Opening Unlocks the Block",
            )
        elif claim_gate(win.xg, lose.xg, margin=0.5):
            title = _cap_headline(
                prefix,
                "Sharper Interior Box Access Converts Control Into a Clear Win",
                f"{win.name} Own the Crucial Zones",
            )
        elif abs(win.goals - lose.goals) >= 2:
            title = _cap_headline(
                prefix,
                "Clinical Box Execution Turns Balanced Play Into a Clear Win",
                "Clinical Finishing Decides the Match",
            )
        else:
            title = _cap_headline(
                prefix,
                "Rest-Defence Margins Settle a Tightly Contested Tactical Duel",
                "Rest-Defence Margins Decide It",
            )

    info_title = str(facts.info.get("headline") or "").strip()
    title = info_title or title

    # Standfirst: the result, how it was won, and the shape of the game.
    first = _decisive_goal(facts, x)
    sentences = []
    if win is None:
        sentences.append(f"{home.name} and {away.name} drew {facts.score.replace(':', '–')}.")
    else:
        sentences.append(
            f"{win.name} beat {facts.other(win).name} {max(home.goals, away.goals)}–"
            f"{min(home.goals, away.goals)}."
        )
    if first is not None:
        how = _goal_mechanism(first, _margins(x.goals)[x.goals.index(first)])
        label = "The equaliser came on" if win is None else "The decisive moment came on"
        sentences.append(f"{label} {_minute(first['minute'])}: {how}.")
    top = max(facts.sides, key=lambda s: s.field_tilt)
    if win is top and top.xg >= facts.other(top).xg:
        tail = "and turned that territory into the better chances."
    elif win is top:
        # Atletico 1-2 Barcelona: Barcelona had the territory and the win, but
        # Atletico had the better chances. Saying otherwise contradicts the xG
        # two paragraphs later.
        tail = (
            f"but {facts.other(top).name} created the better chances "
            f"({_n(facts.other(top).xg, 2)} expected goals to {_n(top.xg, 2)})."
        )
    elif win is None:
        tail = "but could not turn that territory into a win."
    else:
        tail = "but could not turn that territory into goals."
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


def _goal_mechanism(goal, margin: int | None = None) -> str:
    """One clause describing how a goal was made.

    ``margin`` is the scoring side's lead before the goal; the own-goal clause
    used to say "to put {side} ahead" even when it made it 0-2.
    """
    scorer = surname(goal["scorer"])
    side = goal["side"].name
    chain = goal.get("chain") or {}
    route = str(chain.get("sequence_type") or "")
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
        pressed = (
            str(chain.get("started_from") or "") == "recovery"
            and float(chain.get("start_x") or 0) >= 60
        )
        if pressed:
            return (
                f"{side} pressed {culprits} into a mistake, won the ball high and {scorer} finished "
                f"the move" + (f" from {surname(goal['assist'])}'s pass" if goal["assist"] else "")
            )
        return f"a mistake by {culprits} let {side} in, and {scorer} finished" + (
            f" from {surname(goal['assist'])}'s pass" if goal["assist"] else ""
        )
    if route == "counter":
        return f"{side} broke quickly after winning the ball and {scorer} finished" + (
            f" from {surname(goal['assist'])}'s pass" if goal["assist"] else ""
        )
    if route in ("build_up", "sustained") and float(chain.get("duration") or 0) >= 15:
        passes = int(chain.get("passes") or 0)
        article = "an" if str(passes)[:1] == "8" or passes in (11, 18) else "a"
        return f"{scorer} finished {article} {passes}-pass move that {side} built patiently"
    if goal["xg"] < 0.08:
        return f"{scorer} scored from distance, a chance the model valued at only {goal['xg']:.2f}"
    return f"{scorer} scored for {side}" + (
        f" from {surname(goal['assist'])}'s pass" if goal["assist"] else ""
    )


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------


def _a(name: str) -> str:
    """'an Arsenal shot', 'a Liverpool shot'."""
    return ("an " if name[:1].lower() in "aeiou" else "a ") + name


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
        f"Before it, {full.name} were producing {full_before:.2f} expected goals per half-hour and "
        f"{down.name} {down_before:.2f}; afterwards it was {full_after:.2f} against {down_after:.2f}."
    )
    if round(down_before, 2) > 0 and down_after <= 0.6 * down_before:
        lead = "The red card changed the game."
        verdict = f"With ten men, {down.name} could no longer build pressure" + (
            f", and {full.name} had the space a missing player leaves."
            if round(full_after, 2) > round(full_before, 2)
            else "."
        )
    elif full_after >= 1.5 * max(full_before, 0.05):
        lead = "The red card opened the game up."
        verdict = f"{full.name} used the extra man to attack the space it opened."
    else:
        lead = "The red card changed less than expected."
        verdict = (
            f"{down.name} kept coming with ten men, so the extra man changed less than it might have."
            if facts.winner() is full and down_after > 0
            else f"{full.name} did not turn the extra man into clearly better chances."
        )
    return f"{lead} {numbers} {verdict}"


def _story(facts, x: _Extras) -> list[str]:
    home, away = facts.home, facts.away
    out = []
    if not x.goals:
        out.append(
            f"There were no goals, so the match has to be read through what each side built. "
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
    win = facts.winner()
    if win is None:
        turning = []
        reds = [c for c in facts.cards if c.get("colour") == "Red"]
        for c in reds:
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
        if turning:
            out.append("Around the goals: " + _listed([t for _, t in sorted(turning)]) + ".")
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
                    f"{_listed(sorted(set(leads)))} led at different points, and each time the lead was taken "
                    f"away again. A draw that has to be read as two halves of an argument rather than a stalemate."
                    if len(set(leads)) > 1
                    else f"{leads[0]} led {len(leads)} {_plural(len(leads), 'time')} and could not hold on."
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
        if chaser.field_tilt > opener.field_tilt:
            given = (
                f"{chaser.name}'s territory was partly the territory a side is given when its opponent "
                f"has something to protect."
            )
        else:
            given = (
                f"some of {chaser.name}'s possession was the ball a side is given when its opponent "
                f"has something to protect."
            )
        out.append(
            f"Because it came so early, the match became {chaser.name} with the ball and {opener.name} without "
            f"it for well over an hour. That frame matters for everything below: {given}"
        )
    elif first_minute <= 30 and opener is not win:
        out.append(
            f"{opener.name} scored first and still lost: {win.name} had to come from behind, so most of "
            f"what follows describes a side chasing the game and one trying to protect a lead."
        )
    elif first_minute >= 70:
        out.append(
            "The game was level for most of its length, so the numbers describe a genuine contest "
            "rather than one side sitting on a lead."
        )
    elif opener is win and led_for >= 0.5 * max(90 - first_minute, 1):
        out.append(
            f"From then on {win.name} had something to protect, and the balance of the game shifted with it."
        )
    elif opener is win:
        out.append(
            f"{win.name} scored first, but the lead did not hold, and the game had to be won again."
        )
    else:
        out.append(f"{opener.name} led first, so {win.name} won the game from behind.")
    turning = []
    reds = [c for c in facts.cards if c.get("colour") == "Red"]
    for c in reds:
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
    if turning:
        out.append("Around the goals: " + _listed([t for _, t in sorted(turning)]) + ".")
    if reds:
        effect = _red_card_effect(facts, reds[0])
        if effect:
            out.append(effect)

    if lose.xg > win.xg:
        if lose.on_target == 0:
            out.append(
                f"{lose.name} ended with more expected goals, {_n(lose.xg, 2)} to {_n(win.xg, 2)}, and not a "
                f"single one of their {lose.shots} shots on target. That is not bad luck; it is a defence "
                f"getting bodies between the ball and the goal every time."
            )
        else:
            out.append(
                f"{lose.name} created more, {_n(lose.xg, 2)} expected goals to {_n(win.xg, 2)}, but {win.name} "
                f"took their moment and {lose.name} did not take theirs."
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
    deterministic order) if it is already in that set.
    """
    import zlib

    idx = zlib.crc32(key.encode("utf-8")) % len(options)
    if used is None:
        return options[idx]
    for offset in range(len(options)):
        candidate = options[(idx + offset) % len(options)]
        if candidate not in used:
            used.add(candidate)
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

    # 1. Shape and intent
    shape = f" in a {side.formation}" if side.formation else ""
    if side.possession_share >= 58:
        intent = _vary(
            k + "poss",
            [
                f"{side.name} lined up{shape} and had the ball for long spells, {_pct(side.possession_share)} of it in all.",
                f"Set up{shape}, {side.name} controlled the ball: {_pct(side.possession_share)} of possession.",
                f"{side.name} played{shape} and kept the ball for most of the afternoon, {_pct(side.possession_share)} of possession.",
            ],
            used,
        )
        if context == "trailing":
            intent += " Some of that was their own plan and some of it was the scoreline handing it to them."
    elif side.possession_share <= 42:
        intent = _vary(
            k + "poss",
            [
                f"{side.name} lined up{shape} and were comfortable without the ball, with {_pct(side.possession_share)} of possession.",
                f"Set up{shape}, {side.name} were happy to let the other side have it: {_pct(side.possession_share)} of possession.",
            ],
            used,
        )
        if context == "leading":
            intent += " With a lead to protect, there was no reason to take risks on the ball."
    else:
        intent = _vary(
            k + "poss",
            [
                f"{side.name} lined up{shape} and shared the ball roughly evenly, with {_pct(side.possession_share)} of possession.",
                f"Set up{shape}, {side.name} had {_pct(side.possession_share)} of the ball, neither dominating it nor giving it up.",
            ],
            used,
        )
    if side.directness >= 55:
        intent += _vary(
            k + "dir",
            [
                " When they had it, they went forward quickly: more than half the distance their passes covered was towards goal.",
                " Their passing was vertical and quick, looking for the space behind before the opponent could settle.",
            ],
            used,
        )
    elif side.directness <= 42:
        intent += _vary(
            k + "dir",
            [
                " They moved it patiently, more across the pitch than forward, waiting for an opening rather than forcing one.",
                " The circulation was slow and lateral, the ball worked side to side in search of a gap.",
                " Most of their passing went across the pitch rather than up it; they were trying to move the block before breaking it.",
            ],
            used,
        )
    out.append(intent)

    # 2. Build-up under pressure
    if side.build_up_attempts:
        rate = side.build_up_success_rate
        own = t["own"]
        if rate <= 35:
            text = _vary(
                k + "build",
                [
                    f"Playing out from the back was a problem. Only {_pct(rate)} of their attempts got the ball cleanly into midfield",
                    f"The first phase was where they lost control: just {_pct(rate)} of their attempts to play out reached midfield cleanly",
                ],
                used,
            )
            text += (
                f", and {other.name}'s pressure forced "
                + ("long balls" if own["forward"] >= 55 else "them back and sideways")
                + " more often than they would have liked."
            )
        elif rate >= 50:
            text = (
                f"Playing out from the back was not an issue: {_pct(rate)} of their attempts reached midfield "
                f"cleanly, so {other.name}'s first line rarely forced a mistake."
            )
        else:
            text = _vary(
                k + "build",
                [
                    f"Their build-up was solid without being smooth: {_pct(rate)} of their attempts to play out reached midfield cleanly.",
                    f"They got out from the back often enough, {_pct(rate)} of the time cleanly into midfield, without ever making it look easy.",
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
            f"In midfield they completed {_pct(mid['completion'])} of their passes and reached the final third {side.final_third_entries} times",
            f"Through the middle third their passing held up at {_pct(mid['completion'])}, and they got into the final third {side.final_third_entries} times",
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
                    f", most of it down the {top_lane}: {_pct(share)} of those entries came on that side, a clear plan to overload one flank.",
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
                f"They got into the box {side.box_entries} times, and {led} of those entries led to a shot",
                f"They reached the penalty area {side.box_entries} times, and {led} of those visits led to a shot",
            ],
            used,
        )
        text += (
            " — a side that made its few visits count."
            if side.box_entries <= 10 and led >= 0.7 * side.box_entries
            else "."
        )
    else:
        text = "They never got into the box with the ball, which says everything about how the attack worked."
    if side.crosses >= 15:
        rate = _share(side.completed_crosses, side.crosses)
        if rate < 25:
            text += (
                f" Too much of the attack ended with a cross: {side.crosses} of them, only "
                f"{side.completed_crosses} reaching a teammate."
            )
            text += " " + _vary(
                k + "crossreliance",
                [
                    "That is usually a sign the way through the middle has been closed and the ball keeps "
                    "arriving at the touchline with nowhere else to go.",
                    "It points to the middle being shut off, leaving the touchline as the only way to keep "
                    "the ball moving forward.",
                ],
                used,
            )
        elif rate >= 35:
            # A completion rate is not a weapon on its own: Hull found a
            # teammate with 6 of 15 and finished with 0.35 xG in all. Judge
            # the crossing by what the attack produced.
            if side.xg >= 1.0:
                text += (
                    f" Their crossing was a real weapon: {side.completed_crosses} of "
                    f"{side.crosses} found a teammate."
                )
            else:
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
                f"The chances were the problem. {side.shots} shots at an average of {_n(side.xg_per_shot, 2)} "
                f"expected goals each, {side.blocked} of them blocked: shooting into a crowded box rather than "
                f"creating clear openings."
            )
        elif side.xg_per_shot >= 0.14:
            text = (
                f"When they shot it was from good positions: {_n(side.xg_per_shot, 2)} expected goals per shot "
                f"across {side.shots} attempts, {_n(side.xg, 2)} in total."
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
            text += (
                f" Not one of them was on target, so {_keeper(other)} did not have to make a save."
            )
        elif (
            side.goals == side.own_goals_for and other.gk_prevented >= 0.6 and other.gk_whole_match
        ):
            text += (
                f" When they did hit the target, {_keeper(other)} was equal to everything: {side.on_target} on "
                f"target and nothing to show for it."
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
    context = _lead_context(facts, x, side)
    k = side.name
    out = []
    # Thresholds read the 0-100 mean of the six defensive actions; what is
    # printed is the board's figure, in metres, over the balls actually won.
    height = side.def_action_avg_x
    won_m = side.ball_won_height_m
    ppda = side.ppda or 0
    if ppda and ppda <= 8 and height >= 38:
        text = _vary(
            k + "press",
            [
                f"{side.name} pressed high and with intent: {other.name} managed only {_n(ppda, 1)} build-up passes for every defensive action, and {side.name} won the ball on average {won_m:.0f} m from their own goal.",
                f"The press was the identity of {side.name}'s game without the ball. {other.name} got {_n(ppda, 1)} build-up passes for every defensive action, and {side.name} won the ball on average {won_m:.0f} m from their own goal.",
            ],
            used,
        )
    elif ppda and ppda <= 8:
        block = "a mid-block" if height >= 33 else "a deep block"
        text = _vary(
            k + "press",
            [
                f"{side.name} were aggressive whenever {other.name} built out — {_n(ppda, 1)} passes per defensive action — but the rest of the time they settled into {block}, with the ball won on average {won_m:.0f} m from their own goal.",
                f"Without the ball {side.name} mixed two plans: short, sharp pressing when {other.name} played out ({_n(ppda, 1)} passes per defensive action), then a drop into {block}, winning the ball on average {won_m:.0f} m from their own goal.",
            ],
            used,
        )
    elif ppda >= 13:
        text = (
            f"{side.name} did not press. They let {other.name} circulate the ball in build-up "
            f"({_n(ppda, 1)} passes per defensive action) and won the ball on average {won_m:.0f} m from their own goal."
        )
    else:
        text = (
            f"{side.name} pressed selectively — {_n(ppda, 1)} passes per defensive action — and defended "
            f"{'in a mid-block' if height >= 35 else 'deep'}, winning the ball on average {won_m:.0f} m from their own goal."
        )
    if context == "leading" and height < 35:
        text += " With the lead, that was the sensible way to play the game."
    out.append(text)

    if side.high_regains:
        # The same set and the same count as the high-regains board beside
        # this paragraph: regains in the attacking 40% and the possessions that
        # went on to a shot. It used to quote every transition's shots here.
        text = _vary(
            k + "regain",
            [
                f"They won the ball back high {side.high_regains} times",
                f"They took the ball off {other.name} high up the pitch {side.high_regains} times",
            ],
            used,
        )
        if side.high_regain_shots:
            text += (
                f", and {side.high_regain_shots} of those regains "
                f"led to a shot, worth {_n(side.high_regain_xg, 2)} expected goals."
            )
            if side.high_regain_xg >= 0.5:
                text += " " + _vary(
                    k + "regaingoal",
                    [
                        "Winning the ball and going straight at goal was one of their main routes to a chance.",
                        "Turning the ball over high and driving at goal straight away was one of their better routes to a chance.",
                    ],
                    used,
                )
        else:
            text += ", but none of those regains turned into a shot."
        out.append(text)

    text = _vary(
        k + "boxdef",
        [
            f"Closer to their own goal, {other.name} got into the box {other.box_entries} times and shot {other.shots} times.",
            f"In their own third, they faced {other.box_entries} box entries and {other.shots} shots.",
        ],
        used,
    )
    if other.shots and other.xg_per_shot < 0.09 and other.blocked >= 0.3 * other.shots:
        text += (
            f" Most of those attempts came from poor positions and {other.blocked} were blocked: the box was "
            f"defended with numbers, and {other.name} were made to shoot from where {side.name} wanted them to."
        )
    elif other.shots and other.xg_per_shot < 0.09:
        text += f" {other.name} rarely got a clean look: their shots averaged {_n(other.xg_per_shot, 2)} expected goals."

    elif other.big_chances >= 2:
        text += " " + _vary(
            k + "gaveaway",
            [
                f"They still gave away {_words(other.big_chances)} clear chances, which is where the defending broke down.",
                f"The defending broke down {_words(other.big_chances)} times, each one a clear chance given away.",
            ],
            used,
        )
    out.append(text)

    if side.losses_to_shot:
        out.append(
            _vary(
                k + "loss",
                [
                    f"The risk of losing the ball was real: {side.losses_to_shot} of their {side.losses} open-play losses led to {_a(other.name)} shot within twelve seconds, worth {_n(side.loss_xg_conceded, 2)} expected goals.",
                    f"Losing the ball cost them {side.losses_to_shot} times: that many of their {side.losses} open-play losses became {_a(other.name)} shot inside twelve seconds, {_n(side.loss_xg_conceded, 2)} expected goals in all.",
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
            if len(decisive):
                text += (
                    f" The bench changed the game: {_listed([surname(r['player']) for _, r in decisive.iterrows()])} "
                    f"had a direct hand in {int(decisive['goals'].sum() + decisive['assists'].sum())} "
                    f"goal {_plural(int(decisive['goals'].sum() + decisive['assists'].sum()), 'involvement')}."
                )
            elif float(mine["xG"].sum() + mine["xA"].sum()) >= 0.3:
                text += " " + _vary(
                    side.key + "subthreat",
                    [
                        f"The substitutes added threat without a goal: "
                        f"{_n(mine['xG'].sum() + mine['xA'].sum(), 2)} expected goals and assists between them.",
                        f"Without a goal to show for it, the bench still carried "
                        f"{_n(mine['xG'].sum() + mine['xA'].sum(), 2)} expected goals and assists between them.",
                    ],
                    used,
                )
            else:
                text += " " + _vary(
                    side.key + "subnochange",
                    [
                        "The substitutes' direct shot and assist numbers remained limited across their minutes.",
                        "Individual shot and assist contributions from the bench stayed modest late on.",
                    ],
                    used,
                )
            out.append(text)
    for side in facts.sides:
        trailing = side.states.get("trailing", {})
        minutes = float(trailing.get("minutes") or 0)
        if minutes >= 20:
            rate = 30 * float(trailing.get("xG") or 0) / minutes
            # Barcelona trailed for 35 minutes and equalised on 44'; "never
            # enough to force an equaliser" said the opposite of the scoreline.
            if side.key in came_back:
                ending = ", and they did score while behind."
            elif rate >= 0.45:
                ending = ", a sustained push that deserved more."
            else:
                ending = ", which was never enough to force an equaliser."
            out.append(
                f"Chasing the game for {minutes:.0f} minutes, {side.name} produced {rate:.2f} expected goals every "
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


def _player_paragraph(side, p, goals_for: list, used: set[str] | None = None) -> str:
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
        g = scored[0]
        sentences.append(
            f"{name} scored on {_minute(g['minute'])}"
            + (" and again later" if len(scored) > 1 else "")
            + "."
        )
    elif assisted:
        made: dict[str, list[str]] = {}
        for g in assisted:
            made.setdefault(surname(g["scorer"]), []).append(_minute(g["minute"]))
        what = "the goal" if len(assisted) == 1 else f"{_words(len(assisted))} goals,"
        whose = _listed([f"for {scorer} on {_listed(on)}" for scorer, on in made.items()])
        sentences.append(f"{name} made {what} {whose}.")
    elif minutes >= 85:
        sentences.append(f"{name} played the full match{at}.")
    else:
        sentences.append(f"{name} played {minutes:.0f} minutes{at}.")
    detail = []
    if p.get("progressive_passes", 0) >= 6:
        detail.append(f"moved the ball forward with {p['progressive_passes']} progressive passes")
    if p.get("progressive_carries", 0) >= 3:
        detail.append(f"carried it {p['progressive_carries']} times into more dangerous areas")
    if p.get("xA", 0) >= 0.25:
        detail.append(f"set up chances worth {p['xA']:.2f} expected goals")
    if p.get("shots", 0) >= 3 and not scored:
        detail.append(
            f"took {p['shots']} shots worth {p.get('xG', 0):.2f} expected goals without scoring"
        )
    if p.get("takeons_won", 0) >= 3:
        detail.append(f"beat his man {p['takeons_won']} times")
    defending = p.get("recoveries", 0) + p.get("interceptions", 0) + p.get("tackles_won", 0)
    if defending >= 8:
        detail.append(f"won the ball back {defending} times")
    if p.get("clearances", 0) >= 5:
        detail.append(f"made {p['clearances']} clearances")
    if not detail:
        if p.get("key_passes", 0) >= 2:
            detail.append(f"created {p['key_passes']} shooting chances for teammates")
        if p.get("touches", 0) >= 40:
            detail.append(
                f"was on the ball {p['touches']} times and completed {p.get('pass_pct', 0):.0f}% of his passes"
            )
        if p.get("box_entries", 0) >= 2:
            detail.append(f"got the ball into the box {p['box_entries']} times")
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
                    f"His real value was earlier in the move: the possessions he touched carried {chain:.2f} "
                    f"expected goals, far more than his own shooting and passing account for.",
                    f"He mattered most before the final pass: possessions he was part of carried {chain:.2f} "
                    f"expected goals, well beyond his own shooting and passing numbers.",
                ],
                used,
            )
        )
    elif p.get("pass_pct", 0) >= 88 and p.get("passes", 0) >= 50:
        sentences.append(
            _vary(
                name + "metronome",
                [
                    f"He was the side's metronome, completing {p['pass_pct']:.0f}% of {p['passes']} passes.",
                    f"He kept things ticking over, completing {p['pass_pct']:.0f}% of his {p['passes']} passes.",
                ],
                used,
            )
        )
    return " ".join(sentences)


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
        for i, p in enumerate(chosen):
            text = _player_paragraph(side, p, goals_for, used)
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
                f"{side.gk_name} deserves his own line: he faced shots worth {side.gk_psxg_faced:.2f} post-shot "
                f"expected goals and {conceded}, about {side.gk_prevented:.1f} goals prevented."
            )
    return out


def _draw_verdict(facts) -> str:
    """A draw read from the territory and chances, not assumed to be even."""
    top = max(facts.sides, key=lambda s: s.field_tilt)
    other_top = facts.other(top)
    better = max(facts.sides, key=lambda s: s.xg)
    other_better = facts.other(better)
    tilt_decisive = claim_gate(top.field_tilt, other_top.field_tilt, margin=15)
    xg_decisive = claim_gate(better.xg, other_better.xg, margin=0.6)
    if not tilt_decisive and not xg_decisive:
        return "Balanced phases kept the match level, with neither side able to hold the decisive edge for long."
    xg = f"{_n(better.xg, 2)} expected goals to {_n(other_better.xg, 2)}"
    territory = f"{top.name} held {_pct(top.field_tilt)} of the final-third passing"
    if tilt_decisive and xg_decisive and top is better:
        return f"{territory} and carried the stronger chance edge ({xg}), yet wastefulness in the box kept {other_better.name} level."
    if tilt_decisive and xg_decisive:
        return f"Contrasting models shared the points: {territory}, while {better.name} posed the sharper box threat ({xg})."
    if tilt_decisive:
        return f"Contrasting tactical plans kept the contest tight on the scoreboard: {territory}, while direct breaks and restarts narrowed chances ({xg})."
    return f"Territory stayed shared between both sides, while {better.name} generated the higher-quality chances ({xg})."


def _verdict(facts, x: _Extras) -> list[str]:
    win = facts.winner()
    if win is None:
        return [_draw_verdict(facts)]
    lose = facts.other(win)
    # What they scored themselves: a chance is not taken by the other side's own goal.
    lose_scored = lose.goals - lose.own_goals_for
    out = []
    if lose.field_tilt > win.field_tilt and lose.xg >= win.xg:
        if win.possession_share < 45:
            out.append(
                f"{win.name} won without the ball. They defended their box with numbers, took the opening their "
                f"press created, and left {lose.name} trying to beat a compact block from wide areas."
            )
        else:
            out.append(
                f"{win.name} won although {lose.name} had more of the final-third passing "
                f"({_pct(lose.field_tilt)}) and chances worth {_n(lose.xg, 2)} expected goals to {_n(win.xg, 2)}."
            )
        if lose.big_chances <= 1:
            out.append(
                f"For {lose.name} the problem was not getting the ball forward; it was what happened once it arrived. "
                f"The territory and the entries were there, the clear chances were not, and the shots that came "
                + ("never tested the goalkeeper." if lose.on_target == 0 else "were dealt with.")
            )
        else:
            scored = (
                "they did not score from any of them"
                if lose_scored == 0
                else f"they scored only {_words(lose_scored)}"
            )
            out.append(
                f"For {lose.name} the problem was not getting the ball forward or making chances: "
                f"{_words(lose.big_chances)} of them were clear, and {scored}."
            )
    elif lose.xg > win.xg:
        # Barcelona won with the territory but Atletico had the better chances:
        # "better chances" in the verdict contradicted the xG in the article.
        out.append(
            f"{win.name} won it with the territory rather than with the better chances: "
            f"{lose.name} created {_n(lose.xg, 2)} expected goals to {_n(win.xg, 2)}, and the margin came "
            + (
                "from an own goal."
                if win.goals - win.own_goals_for <= lose_scored
                else "from finishing and goalkeeping."
            )
        )
        out.append(
            f"{lose.name} lost the game in front of goal"
            + (
                f": {_words(lose.big_chances)} clear {_plural(lose.big_chances, 'chance')} and "
                f"{lose_scored} {_plural(lose_scored, 'goal')}."
                if lose.big_chances > lose_scored
                else "."
            )
        )
    elif lose.field_tilt > win.field_tilt:
        out.append(
            f"{win.name} had less of the ball where it mattered but made the better chances, "
            f"{_n(win.xg, 2)} expected goals to {_n(lose.xg, 2)}, and took them."
        )
        out.append(
            f"{lose.name} lost the game in "
            + (
                "their build-up, where they could not get out under pressure."
                if lose.build_up_success_rate < 40
                else "the final third, where they could not create clear chances."
            )
        )
    else:
        out.append(
            f"{win.name} were the better side and the result reflects it: more of the ball where it mattered, "
            f"better chances and the composure to take them."
        )
        out.append(
            f"{lose.name} lost the game in "
            + (
                "their build-up, where they could not get out under pressure."
                if lose.build_up_success_rate < 40
                else "the final third, where they could not create clear chances."
            )
        )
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
        f"Replay every shot at its expected-goals value and {home.name} win "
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
                f"{dead:.2f} of {side.name}'s {total:.2f} expected goals came from "
                f"dead balls, so the set pieces were a real part of their threat"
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
            f"{side.name} took {s['corners']} corners and {s['corners_to_shot']} of them brought a shot within ten seconds."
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
    out = [
        f"On VAEP, which values every action by how much it changed the chance of scoring and of "
        f"conceding, the biggest contributions came from {', '.join(names[:-1])} and {names[-1]}."
    ]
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
        h_hs, a_hs = int(round(hm["half_space_passes"])), int(round(am["half_space_passes"]))
        h_z14, a_z14 = (
            int(round(hm.get("zone14_passes", 0))),
            int(round(am.get("zone14_passes", 0))),
        )
        leader, other = (home, away) if h_hs >= a_hs else (away, home)
        lm, om = (hm, am) if h_hs >= a_hs else (am, hm)
        out.append(
            f"{leader.name} generated more interior pocket access with {int(round(lm['half_space_passes']))} "
            f"completed half-space passes ({int(round(lm.get('left_half_space_passes', 0)))} left, "
            f"{int(round(lm.get('right_half_space_passes', 0)))} right) and "
            f"{int(round(lm.get('zone14_passes', 0)))} passes into central Zone Fourteen, compared with "
            f"{int(round(om['half_space_passes']))} half-space passes ({int(round(om.get('left_half_space_passes', 0)))} left, "
            f"{int(round(om.get('right_half_space_passes', 0)))} right) and {int(round(om.get('zone14_passes', 0)))} "
            f"in Zone Fourteen for {other.name}."
        )
    if "npxG" in hm and "npxG" in am:
        for side, m in ((home, hm), (away, am)):
            out.append(
                f"{side.name} produced {m['npxG']:.2f} non-penalty expected goals: "
                f"{_plural_count(int(round(m.get('small_box_shots', 0))), 'shot')} in the six-yard box "
                f"({m.get('small_box_xg', 0.0):.2f} xG), {_plural_count(int(round(m.get('box_shots', 0))), 'effort')} "
                f"inside the penalty box overall ({m.get('box_xg', 0.0):.2f} xG) and "
                f"{_plural_count(int(round(m.get('out_of_box_shots', 0))), 'attempt')} from outside "
                f"({m.get('out_of_box_xg', 0.0):.2f} xG), including "
                f"{_plural_count(int(round(m.get('headed_shots', 0))), 'header')} and "
                f"{_plural_count(int(round(m.get('first_touch_shots', 0))), 'first-touch effort')}."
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
        out.append(
            f"{side.name} forced {_plural_count(hi, 'high turnover')} in the attacking third "
            f"({hi_sh} leading to a shot, {hi_xg:.2f} xG) and logged {_plural_count(errs, 'defensive error')} "
            f"({err_sh} ending in an opponent shot, {err_gl} leading to a goal)."
        )
    return out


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

    extras = _extras(facts, events)
    story_paras = [
        "Tactical context — Reading the scoreline through chance timing and possession origins: "
        "Final scores flatten ninety minutes of territorial momentum into two digits. Anchoring every goal "
        "and clear opening beside its expected-goals step curve and origin chain separates sustained tactical "
        "superiority from isolated finishing streaks.",
        "How to read Visuals (xG Flow & Goal Origins): Each upward step marks a shot scaled by chance quality, "
        "while horizontal stretches capture spells without an attempt; the origin pitch traces every scoring "
        "sequence back to the zone where possession began.",
        *_story(facts, x),
        f"Next visual — Weighing chance value against dead balls and field control: Having mapped when "
        f"breakthroughs arrived between {home.name} and {away.name}, the next section replays every shot at its "
        "expected-goals weight to test who carried the underlying edge.",
    ]
    sections = [
        Section(
            "How the match was decided",
            story_paras,
            _visual(out, "xg_flow") + _visual(out, "goal_origins"),
        ),
    ]

    deserved = _deserved(facts, extras)
    if deserved:
        deserved_paras = [
            f"How to read Control & Expected Points and Set Pieces: Match simulations translate shot locations "
            f"between {home.name} and {away.name} into win, draw and loss probabilities alongside expected points, "
            "paired with set-piece xG shares from corners, free kicks and throw-in routines.",
            *deserved,
            f"Phase transition — From headline xG balance to creation corridors and shot anatomy: Knowing who held "
            f"the overall chance edge poses the next tactical question between {home.name} and {away.name}: which "
            "interior pockets fed those shots, and where inside the box did they land?",
        ]
        sections.append(
            Section(
                "What the chances were worth",
                deserved_paras,
                _visual(out, "control_and_points") + _visual(out, "set_pieces"),
            )
        )

    corridor_vis = _visual(out, "creation_corridors") + _visual(out, "shot_zones_map")
    corridor_data = _corridor_and_shot_paragraphs(facts, enriched)
    if corridor_vis or corridor_data:
        corridor_paras = [
            f"Tactical context — Interior pocket access and penalty-box geometry: Unlocking compact blocks between "
            f"{home.name} and {away.name} depends on completing passes into central Zone Fourteen and the left "
            "or right half-spaces outside the box before converting them into cutbacks, through-balls and close-range finishes.",
            f"How to read Creation Corridors & Shot Zones Maps: The two creation pitches show completed passes "
            "into Zone Fourteen and both half-spaces, with cutbacks and through balls in colours of their own; the "
            "shot pitches place every shot, bigger for a better chance, and the rows below them count the shots by "
            "distance, headers and first-time efforts.",
            *corridor_data,
            f"Phase transition — Rewinding from final-third pockets to Phase One build-up: Having isolated the creation "
            f"corridors and box zones, we now trace how {home.name} initiated possession from their own third and "
            "progressed through midfield.",
        ]
        sections.append(
            Section(
                "Creation corridors and shot anatomy",
                corridor_paras,
                corridor_vis[:3],
            )
        )

    # Shared across both sides so the second side's _vary picks never repeat
    # a sentence the first side already placed (see _vary's docstring).
    used_sentences: set[str] = set()
    for idx, side in enumerate(facts.sides):
        other = facts.other(side)
        if side.possession_share < 45:
            with_ctx = (
                f"Tactical context — {side.name}'s vertical build-up and direct progression into space: "
                f"Playing with reduced ball share against {other.name}, escaping first-phase pressure quickly and "
                "exploiting vacated lanes behind the opposing full-backs was central to reaching the final third."
            )
        else:
            with_ctx = (
                f"Tactical context — {side.name}'s territorial circulation and block manipulation: "
                f"Dominating possession against {other.name} required shifting their compact defensive shape across "
                "the width of the pitch before punching incisive vertical passes between the lines."
            )
        with_paras = [
            with_ctx,
            f"How to read {side.name}'s Pass Map & Box Entries: Pass lines trace completed progression across thirds "
            f"against turnovers, while the box-entry pitch isolates passes crossing into the penalty box and compares "
            "flank delivery with central penetration.",
            *_with_ball(facts, x, side, used_sentences),
            f"Next visual — Switching from {side.name}'s ball progression to out-of-possession defending: "
            f"Commitment in {other.name}'s half directly shapes transition spacing, so the defensive maps test "
            f"where {side.name} engaged and what their counter-press recovered.",
        ]
        sections.append(
            Section(
                f"{side.name} with the ball",
                with_paras,
                _visual(out, "pass_map", side.slug) + _visual(out, "box_entries", side.slug),
            )
        )

        next_bridge = (
            f"Phase transition — Comparing both game models: Having followed {home.name}'s full in-possession and "
            f"defensive sequence, the study turns to how {away.name} organised progression in possession."
            if idx == 0
            else f"Phase transition — From team phases to the match pressing timeline: Placing {home.name} beside "
            f"{away.name} across fifteen-minute windows shows how pressing height shifted with fatigue and scoreline."
        )
        if (side.ppda or 10.0) <= 8.5:
            without_ctx = (
                f"Tactical context — {side.name}'s pressing traps, ball-winning height and counter-press risk: "
                f"Stepping aggressively onto {other.name}'s build-up targets high turnovers close to goal, at the "
                "cost of exposing space behind the midfield line whenever the initial trap is played through."
            )
        else:
            without_ctx = (
                f"Tactical context — {side.name}'s defensive block compactness and transition absorption: "
                f"Holding a selective block limits central access near their own penalty area and hinges on clear "
                f"first-contact clearances plus rapid counter-launches once {other.name} turn the ball over."
            )
        without_paras = [
            without_ctx,
            f"How to read {side.name}'s Defensive Activity & High Regains: Pitch shading locates tackles, "
            f"interceptions and loose-ball recoveries, while the regain pitch marks every ball won back in the "
            "40% nearest the other goal and which of them led to a shot.",
            *_without_ball(facts, x, side, used_sentences),
            next_bridge,
        ]
        sections.append(
            Section(
                f"{side.name} without the ball",
                without_paras,
                _visual(out, "defensive_activity", side.slug)
                + _visual(out, "high_regains", side.slug),
            )
        )

    pressing = _pressing_over_time(facts, extras) + _high_turnover_paragraphs(facts, enriched)
    if pressing:
        pressing_paras = [
            f"Tactical context — Pressing cadence, high turnovers and errors under pressure: As match legs tire "
            f"between {home.name} and {away.name}, PPDA curves reveal when teams stepped onto build-up versus dropping "
            "into containment, and whether high turnovers or individual defensive mistakes yielded shots.",
            f"How to read Pressing Timeline & High Turnovers Maps: Fifteen-minute PPDA windows track "
            "pressing intensity across the match (lower values press tighter), while the two pitches mark every ball "
            "won in the final third, brighter where a shot followed, and the other side's errors in that half with a cross.",
            *pressing,
            "Phase transition — From pressing intensity to substitutions and score-state swings: Next we test how "
            "bench changes and game state altered momentum through the closing half-hour.",
        ]
        sections.append(
            Section(
                "Pressing through the match",
                pressing_paras,
                _visual(out, "pressing_timeline") + _visual(out, "high_turnovers_errors"),
            )
        )

    changes = _changes(facts, x.goals, used_sentences)
    if changes:
        changes_paras = [
            f"Tactical context — Bench adjustments and scoreline risk management: Once a goal alters the scoreline "
            f"between {home.name} and {away.name}, teams trade risk differently while leading, level or chasing, "
            "making game-state rates vital beside late substitution timing.",
            f"How to read Match Momentum & Game-State Splits: The momentum shape is the danger (xT) each "
            "side's passes made over a rolling eight minutes, while the score board sets out shots, chances, breaks "
            "and box entries for the time the match was level and the time one side was ahead.",
            *changes,
            "Phase transition — From team phases to individual catalysts: Having traced collective rhythm and "
            "substitutions, the next section isolates the players who moved action value and chance creation most.",
        ]
        sections.append(
            Section(
                "Changes, game state and the last half-hour",
                changes_paras,
                _visual(out, "match_momentum") + _visual(out, "game_state"),
            )
        )

    players_text = _players(facts, x, used_sentences) + _vaep_lines(events, facts)
    players_paras = [
        f"How to read Action Value (VAEP) & Player Contributions: Action-value totals price every on-ball touch "
        f"for {home.name} and {away.name} by how much it raised scoring probability and lowered conceding risk, "
        "paired beside pre-shot possession involvement across scoring moves.",
        *players_text,
        "Phase transition — Synthesising territory, transitions and finishing into the match verdict: Finally, "
        "we place spatial control beside transition outcomes to establish what actually decided the contest.",
    ]
    sections.append(
        Section("The players who shaped it", players_paras, _visual(out, "action_value"))
    )

    verdict_body = _verdict(facts, x)
    verdict_tail = "Position: " + (verdict_body[-1] if verdict_body else standfirst)
    verdict_paras = [
        f"How to read Zones of Control & Transition Outcomes: The zone map shows whether {home.name} or {away.name} "
        "touched the ball more in each part of the pitch, while transition pathways show how many fast breaks converted into shots "
        "versus dying against organised rest defence.",
        *verdict_body[:-1],
        verdict_tail,
        "Next section — Complete visual guide: Every remaining board and individual player profile follows below "
        "with its own reading and inter-board hand-off.",
    ]
    verdict_quote = (
        f"{home.name} {_n(home.xg, 2)} xG ({_pct(home.field_tilt)} field tilt) vs. "
        f"{away.name} {_n(away.xg, 2)} xG ({_pct(away.field_tilt)} field tilt)"
    )
    sections.append(
        Section(
            "What decided it",
            verdict_paras,
            (_visual(out, "dominating_zones") + _visual(out, "transition_outcomes"))[:3],
            pull_quote=verdict_quote,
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
            [
                "Every remaining visual in the match package appears below in analytical reading order. "
                "Read each board's subtitle for the denominator or window, use the reading underneath to connect "
                "numbers to on-pitch behaviour, and follow the hand-off line into the next chart."
            ],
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
