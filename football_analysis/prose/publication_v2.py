"""Short, source-led publication assembled from the same chart contracts as PDF."""

from pathlib import Path
from football_analysis.prose.match_editorial import (
    headline,
    result_read,
    state_read,
    reading,
    visual_section,
)


def observed_contrast(c, group):
    pairs = {
        "Chance Creation": (
            "box_entries",
            "final_third_entries",
            "box entries",
            "final-third entries",
        ),
        "Possession and Progression": (
            "progressive_passes",
            "deep_completions",
            "progressive passes",
            "deep completions",
        ),
        "Pressing and Rest Defence": (
            "high_regains",
            "rest_defence_exposures",
            "high regains",
            "advanced-loss exposures",
        ),
        "Transitions and Efficiency": (
            "transitions",
            "transition_shots",
            "transitions",
            "transition shots",
        ),
        "Match Story": ("shots", "big_chances", "shots", "source-tagged big chances"),
        "Player Impact Appendix": (
            "touches",
            "progressive_passes",
            "touches",
            "progressive passes",
        ),
    }
    first, second, first_label, second_label = pairs[group]
    h, a = c.get("home_" + first, 0), c.get("away_" + first, 0)
    leader = c["home"] if h > a else c["away"] if a > h else "Neither team"
    opening = (
        f"{leader} recorded more {first_label}"
        if h != a
        else f"The teams were level on {first_label}"
    )
    opening += f": {c['home']} had {h:.0f} and {c['away']} {a:.0f}. The accompanying {second_label} totals were {c.get('home_' + second, 0):.0f} and {c.get('away_' + second, 0):.0f}. "
    interpretations = {
        "Chance Creation": "The distinction is between arriving near the attack and accessing the penalty area. Those event totals can include repeated entries in one possession. The nested funnel below therefore asks a different question: how many distinct possessions continued from territory into the box and then a shot. Read both before deciding whether an attack lacked access or failed after gaining it.",
        "Possession and Progression": "Progression and deep completion are different stages of ball movement. A progressive pass can start far from goal; a deep completion places the next action much nearer the penalty area. The player scatter identifies who contributed to the first stage and who also supplied a shot-creating pass. Their minutes and roles remain part of that comparison.",
        "Pressing and Rest Defence": "Regains describe the ball being recovered, while the loss measure describes the opponent opportunities left behind. They are not opposite ends of one percentage. A useful review pairs the location of a high regain with its next attacking action, then checks the first opponent actions after an advanced loss. The event record cannot identify the spacing of players who never touched the ball.",
        "Transitions and Efficiency": "Frequency alone does not show the return from transition play. The conversion rate asks how many of those transition possessions contained a shot; xG then describes the quality of the attempts. Duration is shown separately so that a short possession with no chance value remains visible alongside the few direct attacks that produced a meaningful opportunity.",
        "Match Story": "Shot counts and big-chance tags give two perspectives on the attempts, and neither substitutes for the score-state timeline. A side can spend very different amounts of time level, ahead or behind. The rates below use the actual time observed in each state, so a short spell is not compared with most of the match as though the opportunities were equal.",
        "Player Impact Appendix": "The player comparisons break those team totals into individual observations. Being above the median on one axis describes this match sample and does not rank players across positions or across a season. Start with the role, then the minutes, and finally inspect the actions on the profile map to see where the contribution occurred.",
    }
    return opening + interpretations[group]


def review_method(c, group):
    """A distinct, actionable reading method for each analytical section."""
    methods = {
        "Chance Creation": "Use the shot map to connect access with chance quality: compare distance, angle and the final action before the attempt. A route that repeatedly reaches the area but ends in a blocked or low-value shot raises a different review question from a route that never crosses the boundary. Keep crosses and cut-back candidates separate when checking the underlying actions. Several entries may belong to one attack, so entry-to-shot associations must not be added as though they were unique chances.",
        "Possession and Progression": "The next comparison is between the amount of involvement and the value added by that involvement. Positive xT rewards successful movement into a more threatening zone; it does not deduct every failed action and it is not measured in goals. A player can therefore accumulate a high total through repeated circulation. Inspect xT per 100 touches in the individual profile alongside the raw total, and read the pass network within one half so that different periods of participation are not mistaken for simultaneous positions.",
        "Pressing and Rest Defence": "PPDA describes the frequency of defensive actions relative to opponent passing in the defined zone. It should be read with regain outcomes because frequent attempts do not necessarily recover the ball. The loss tiles use a different denominator: each tile is a possession loss, with the highlighted subset showing the opponent outcome inside twelve seconds. The final-third, box and shot rows are independent outcomes. Their percentages cannot be summed, and the position of the lost ball does not reveal the cover supplied by teammates.",
        "Transitions and Efficiency": "Start with the regains that did not reach the final third as well as those that did. The time-to-progress scatter contains only regains with an observed arrival; the table retains the unsuccessful journeys so that the denominator stays visible. For a fast successful attack, inspect whether the value came from one long pass, a carry or several short actions. A direct route can save time without producing a good shooting location, while a longer possession can still end in the strongest chance of the match.",
        "Match Story": "Locate every goal against the cumulative xG curve before interpreting the next spell. The goal event belongs to the score state immediately before it; subsequent events belong to the new state. The before-and-after substitution chart uses equally observable windows and flags goals or cards inside them. A difference between the two dots describes output in those windows, not the effect of the substitution. Use the timestamps to inspect the change in the video and consider the opponent actions and score state at the same time.",
        "Player Impact Appendix": "The advanced profile distinguishes individual action value from involvement credit. xGChain credits each participant with the non-penalty xG of a shot possession; xGBuildup removes the shooter and key-pass provider from that credit. Several teammates can receive the same possession value, so their totals cannot be added to reconstruct team xG. Percentile dots appear only with enough eligible players in the same broad role. Raw numbers remain visible beside them, and an unknown substitute position is kept unknown rather than assigned an attacking role.",
    }
    return methods[group]


def _findings(events, xg, team_metrics, player_metrics, match_info, out, *, most=3):
    """The strongest findings this match supports, as sections.

    Never raises: a finding that cannot be built is one paragraph the reader
    does not get, not an article that fails to publish.
    """
    try:
        from football_analysis.prose.match_article import BUILDERS, _Match

        m = _Match(events, xg, team_metrics, player_metrics, match_info, out)
        found = []
        for build in BUILDERS:
            try:
                finding = build(m)
            except Exception:
                continue
            if finding is not None:
                found.append(finding)
        found.sort(key=lambda f: f.weight, reverse=True)
        seen, chosen = set(), []
        for finding in found:
            if finding.section.heading in seen:
                continue
            seen.add(finding.section.heading)
            chosen.append(finding.section)
            if len(chosen) == most:
                break
        return chosen
    except Exception:
        return []


def section_heading(group, c):
    """The group name carrying this match's finding, not the topic alone.

    "Pressing and Rest Defence" sat above the press section of every article in
    the archive, so the heading told a reader which subject was coming and
    nothing about the match -- and two articles could be told apart only by
    reading the paragraphs. The group is still the key everything else looks
    the section up by; only what is printed changes. Anything missing from the
    context falls back to the plain name rather than to a half-written claim.
    """

    def pair(key):
        home, away = c.get("home_" + key), c.get("away_" + key)
        if home is None or away is None:
            return None
        try:
            home, away = float(home), float(away)
        except (TypeError, ValueError):
            return None
        leader = c["home"] if home >= away else c["away"]
        other = c["away"] if leader == c["home"] else c["home"]
        return leader, other, max(home, away), min(home, away)

    try:
        if group == "Chance Creation":
            found = pair("xG")
            entries = pair("box_entries")
            if found and entries:
                # Whoever led the entries is often not whoever led the chances,
                # so the second clause names its own side rather than reading
                # as more of the first one's.
                shared = (
                    f"the box entries split {entries[2]:.0f} each"
                    if entries[2] == entries[3]
                    else f"{entries[0]} led the box entries {entries[2]:.0f} to {entries[3]:.0f}"
                )
                return (
                    f"{found[0]} created {found[2]:.2f} expected goals to {found[3]:.2f}, {shared}"
                )
        elif group == "Possession and Progression":
            found = pair("field_tilt")
            if found:
                if found[2] - found[3] < 1:
                    return "The final-third passing split evenly, half each"
                return (
                    f"{found[0]} held {found[2]:.0f}% of the final-third passing, "
                    f"{found[1]} {found[3]:.0f}%"
                )
        elif group == "Pressing and Rest Defence":
            found = pair("high_regains")
            rate = pair("regain_to_shot_rate")
            if found and rate:
                if rate[0] == found[0]:
                    return (
                        f"{found[0]} won the ball back {found[2]:.0f} times in "
                        f"{found[1]}'s half and turned {rate[2]:.0f}% of regains "
                        f"into a shot"
                    )
                return (
                    f"{found[0]} won the ball back {found[2]:.0f} times in "
                    f"{found[1]}'s half, and {rate[0]} did more with fewer"
                )
        elif group == "Transitions and Efficiency":
            found = pair("transition_xG")
            if found:
                return (
                    f"{found[0]} took {found[2]:.2f} expected goals out of the "
                    f"turnovers, {found[1]} {found[3]:.2f}"
                )
        elif group == "Match Story":
            home_goals, away_goals = c.get("home_goals"), c.get("away_goals")
            if home_goals is not None and away_goals is not None:
                return f"How {c['home']} {int(home_goals)}–{int(away_goals)} {c['away']} arrived"
    except (KeyError, TypeError, ValueError):
        pass
    return group


def build_article(
    events, xg, team_metrics, player_metrics, match_info, out_dir, *, max_sections=5, players=None
):
    from football_analysis.prose.match_article import Article, Section
    from football_analysis.reports.tactical_pdf_report import build_context

    c = build_context(events, xg, team_metrics, player_metrics, match_info)
    out = Path(out_dir)
    # The tactical article: one section per phase of play for each side,
    # figures inside them as evidence. The figure-by-figure assembly below is
    # kept as the fallback for a package that lacks the tables it reads.
    try:
        from football_analysis.prose.tactical_article import build_tactical_article

        tactical = build_tactical_article(out, match_info, c)
        if tactical is not None:
            return tactical
    except Exception as error:
        print(
            f"  ! tactical article fell back to the figure article: {type(error).__name__}: {error}"
        )
    paths = sorted(out.glob("[0-9]*.png"))
    # Each figure has to earn a place in the argument. The PDF remains the reference.
    preferred = [
        "xg_flow",
        "possession_funnel",
        "entry_routes",
        "game_state_rates",
        "possession_speed_value",
        "player_progression_creation",
        "player_involvement_value",
        "sequence_story",
        "ppda_pressing",
        "box_entries",
    ]
    selected = []
    for token in preferred:
        candidate = next((p for p in paths if token in p.stem and p not in selected), None)
        if candidate is not None:
            selected.append(candidate)
    selected = selected[:10]
    from football_analysis.prose.match_prose import (
        section_reading,
        handoff,
        finishing_reading,
        player_section,
    )

    # Every section: what this match's figures say, the mechanism behind them,
    # then the question they leave for the section that follows. The templated
    # "X recorded more Y" opener and the constant methodology paragraph that
    # used to fill this space said the same words in every match.
    sections = [
        Section(
            "The result and the chances",
            [result_read(c), finishing_reading(c), handoff("The result and the chances")],
            [p for p in selected if "xg_flow" in p.stem],
        )
    ]
    # match_article builds a dozen findings -- the press and what it bought,
    # the broken play, the dead balls, the side camped in the other's half --
    # each with the weight of the gap behind it. Nothing read them: the article
    # went straight from the result to the thematic groups, so the sharpest
    # thing the package knew about a match was written and never published.
    # The strongest three run here, above the groups, in the order the match
    # ranks them.
    sections.extend(_findings(events, xg, team_metrics, player_metrics, match_info, out))
    groups = [
        "Chance Creation",
        "Possession and Progression",
        "Pressing and Rest Defence",
        "Transitions and Efficiency",
        "Match Story",
        "Player Impact Appendix",
    ]
    for group in groups:
        chosen = [p for p in selected if visual_section(p) == group and "xg_flow" not in p.stem]
        heading = (
            "Player involvement" if group == "Player Impact Appendix" else section_heading(group, c)
        )
        paragraphs = []
        reading = section_reading(c, group)
        if reading:
            # The tactical reading already states the figures it argues from,
            # so observed_contrast repeated them a sentence later and then
            # followed with a methodology note identical in every match. It is
            # only used where no reading exists for the section.
            paragraphs.append(reading)
        else:
            paragraphs.append(observed_contrast(c, group))
        # section_copy(c)[group]['implication'] used to go here. It is a standing
        # instruction -- "Trace the strongest chances back to the entry route
        # and the final pass" -- written once per section and identical in
        # every match. The boards below the heading now each close on the
        # figure that follows them, which is the same job done with this
        # match's own evidence.
        if group == "Player Impact Appendix":
            from football_analysis.metrics.match_insights import player_observations

            if players is None:
                import pandas as _pd

                players = _pd.read_csv(out / "players.csv")
            from football_analysis.metrics.player_advanced import enrich

            observed = enrich(player_observations(events, players), events, players)
            paragraphs.extend(player_section(observed, c))
        else:
            paragraphs.append(handoff(group))
        sections.append(Section(heading, [p for p in paragraphs if p], chosen))
    profiles = sorted((out / "player_profiles").glob("*/*.png"))
    if profiles:
        # Select two leaders per side from the match observations, then show
        # their advanced profile cards. The ranking is explicitly match-only.
        # The profile cards go to the same five the section above names. A
        # second, differently-weighted shortlist of two per side put a "key
        # players" heading over a set that disagreed with the ranking a page
        # earlier, and a reader had no way to tell which the article meant.
        from football_analysis.metrics.match_insights import player_observations
        from football_analysis.metrics.player_advanced import enrich
        from football_analysis.prose.match_prose import top_players

        if players is None:
            import pandas as pd

            players = pd.read_csv(out / "players.csv")
        observations = enrich(player_observations(events, players), events, players)
        named = []
        for side in ("home", "away"):
            named.extend(str(row.player) for row in top_players(observations, c.get(f"{side}_id")))
        wanted = {name.lower() for name in named}
        chosen = [
            p
            for p in profiles
            if p.stem.replace("_", " ").lower() in wanted
            or p.stem.lower() in {n.replace(" ", "_") for n in wanted}
        ]
        if chosen:
            sections.append(
                Section(
                    "The players named above",
                    [
                        "A profile card for each of the ten. The radar compares the player with "
                        "eligible same-role observations when the sample is large enough; the map "
                        "shows where his recorded actions happened. Read both through his minutes "
                        "and his role.",
                        "This is a shortlist for video review, not a season rating: one match is a "
                        "small sample, and a card describes what a player did here rather than how "
                        "good he is.",
                    ],
                    chosen,
                )
            )
    sections.append(
        Section(
            "What to take into the video review",
            [
                state_read(c),
                "Start with the three selected possession chains. Locate the entry, the reception and the shot in order, then review the surrounding video to test the proposed mechanism. Event data shows the recorded actions but cannot establish off-ball spacing, receiving orientation or the coach’s intent.",
                "Separate observed output from an explanation of why it happened. Compare attacks under the same score state, and keep the number of possessions or minutes beside every conversion rate. This makes the next review question specific without presenting an association as a cause.",
                "The complete chart set, role profiles and analysis tables accompany the reference PDF. Local xG, post-shot estimates, expected threat and average-position influence are model outputs, not tracking measurements or calibrated forecasts. Their definitions and versions are recorded in the package manifest.",
            ],
        )
    )
    # A poster is a summary of this article, not a figure in it. Including the
    # four of them put the whole argument in picture form inside a document
    # that then went on to make the same argument in prose, and a reader who
    # met the summary first had no reason to read what followed. They ship
    # beside the package for posting; the appendix is the chart set.
    numbered = [p for p in sorted(out.glob("[0-9]*.png"))]
    all_visuals = numbered + sorted((out / "player_profiles").glob("*/*.png"))
    already = {p.resolve() for section in sections for p in section.visuals}
    appendix = [p for p in all_visuals if p.resolve() not in already]
    sections.append(
        Section(
            "Complete visual guide",
            [
                "The following pages explain every exported visual in the match package. Read each title with its subtitle and footer: the subtitle defines the denominator or time window, while the footer states the main limitation."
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
    match_title, standfirst = match_headline(
        events, xg, team_metrics, player_metrics, match_info, out_dir
    )
    # match_article._cover_image renders page one of the finished report, which
    # is the comparison card: competition, both crests, the score and the eight
    # rows. It was written for exactly this and nothing ever called it, so the
    # article opened on its headline while the report opened on a cover.
    # Rendering the report's own first page makes the two identical by
    # construction rather than by two layouts agreeing.
    from football_analysis.prose.match_article import _cover_image

    article = Article(
        match_title,
        standfirst or result_read(c),
        strap,
        sections,
        _cover_image(out),
        c["home"],
        c["away"],
        c,
    )
    return article


def write_markdown(article, out):
    out = Path(out)
    lines = [f"# {article.title}", article.strap, article.standfirst]
    for section in article.sections:
        lines.extend(["", f"## {section.heading}", *section.paragraphs])
        for p in section.visuals:
            lines.append(f"![{p.stem}]({p.relative_to(out).as_posix()})")
            note = reading(p, article.context) if getattr(section, "notes", True) else ""
            if note:
                lines.append(note)
    (out / "match_article.md").write_text("\n\n".join(lines), encoding="utf-8")


def match_headline(events, xg, team_metrics, player_metrics, info, out_dir="."):
    """The fixture's own headline and standfirst, from the findings engine.

    This module replaced the v1 article, and in doing so it replaced the
    headline with ``f"{home} {score} {away} — Match study"``. That reads as a
    filename rather than a finding, and because ``match_article`` re-exports
    this module's names from its last line, the thirteen ``_finding_*``
    builders and the ranked ``_title_candidates`` behind them stopped being
    reachable from anywhere. Fifty-five rendered fixtures then shipped one
    sentence between them:

        AssertionError: 55 fixtures share only 1 sentences: X #–# X — Match study

    The section assembly below is still v2's. Only the title comes from the
    older engine, which is the part v2 never replaced.

    Both this and the article go through here so the cover and the Word file
    cannot open on different sentences about the same match.
    """
    if events is None or xg is None or not info.get("home_name") or not info.get("away_name"):
        return "", ""
    from football_analysis.prose.match_article import _Match, _title

    return _title(_Match(events, xg, team_metrics, player_metrics, info, out_dir))


def cover_headline(events, xg, team_metrics, player_metrics, info, out_dir=None):
    """The headline the article prints, for the story cover and the PDF cover.

    With the package folder this is ``tactical_article.package_headline``; without
    an ``out_dir`` it uses ``tactical_article.headline_from_frames`` so cover
    and article always compute the identical tactical title.
    """
    if out_dir is not None:
        try:
            from football_analysis.prose.tactical_article import package_headline

            title = package_headline(out_dir)[0]
            if title:
                return title
        except Exception:
            pass
    if events is not None and xg is not None and info.get("home_name") and info.get("away_name"):
        try:
            from football_analysis.prose.tactical_article import headline_from_frames

            title = headline_from_frames(events, xg, team_metrics, player_metrics, info)[0]
            if title:
                return title
        except Exception:
            pass
    return match_headline(events, xg, team_metrics, player_metrics, info)[0]


def pdf_verdict(self):
    from football_analysis.reports.tactical_pdf_report import PAGE_W, PAGE_H, FOCUS, HOME, AWAY
    from html import escape

    self._start("final_verdict", "Match conclusions")
    self._header(
        "Match conclusions",
        "Observed output, score-state context and questions for review",
        "SYNTHESIS",
    )
    self._card_box(42, 490, PAGE_W - 84, 200, "Result and chance balance", FOCUS)
    self._paragraph(escape(result_read(self.context)), 60, 645, PAGE_W - 120, 130, self.body)
    self._card_box(42, 285, PAGE_W - 84, 165, "Score-state context", HOME)
    self._paragraph(escape(state_read(self.context)), 60, 410, PAGE_W - 120, 110, self.body)
    self._card_box(42, 80, PAGE_W - 84, 165, "Questions for the next review", AWAY)
    self._paragraph(
        escape(
            "Trace the largest chances back to their entries and the first action after a regain. Compare the same score state and exposure minutes. Review video before attributing the result to off-ball spacing, pressing coordination or substitutions. These are testable review questions; the totals alone do not establish those causes."
        ),
        60,
        205,
        PAGE_W - 120,
        110,
        self.body,
    )
    self._finish()
