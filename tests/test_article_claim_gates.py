"""Every sentence in the tactical article has to be true of the match it describes.

A review of built articles found sentences that assert claims their gates never
test. "Liverpool won without the ball" printed when Liverpool had 55% of it,
because the gate only compared field tilt and xG. "The draw reflected how
evenly the main battles were split" printed for a 73-27 field tilt, because it
had no gate at all. "Aston Villa and Man Utd led at different points" printed
when Man Utd never led, because the loop recorded the scorer, not the leader.

Each test below builds the minimal facts for one sentence and checks that the
claim only appears when the data supports it.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from football_analysis.metrics.match_facts import MatchFacts, Side
from football_analysis.prose import report_narrative as rn
from football_analysis.prose import tactical_article as ta


def _side(key, name, **kw):
    return Side(
        key=key,
        team_id=1 if key == "home" else 2,
        name=name,
        slug=name.lower().replace(" ", "_"),
        colour="#000000",
        **kw,
    )


def _facts(home, away):
    return MatchFacts(
        directory=Path("."),
        info={},
        home=home,
        away=away,
        score=f"{home.goals}:{away.goals}",
        date="",
        venue="",
        competition="",
        season="",
        round_name="",
    )


def _goal(side, minute, scorer, **kw):
    goal = {
        "minute": minute,
        "scorer": scorer,
        "side": side,
        "own_goal": False,
        "category": "Open Play",
        "subtype": "",
        "xg": 0.2,
        "assist": "",
        "header": False,
        "penalty": False,
        "errors": [],
        "chain": None,
    }
    goal.update(kw)
    return goal


def _extras(goals=(), thirds=None):
    return SimpleNamespace(goals=list(goals), missed_penalties=[], woodwork=[], thirds=thirds or {})


# a. "won without the ball" / "the clear chances were not"
def test_verdict_does_not_say_winner_won_without_the_ball_when_it_had_the_ball():
    # Crystal Palace 1-3 Liverpool: Palace had the territory and the xG, but
    # Liverpool had 55% of the ball and Palace five clear chances.
    palace = _side(
        "home",
        "Crystal Palace",
        goals=1,
        field_tilt=58,
        xg=2.1,
        possession_share=45,
        big_chances=5,
        on_target=4,
    )
    liverpool = _side(
        "away", "Liverpool", goals=3, field_tilt=42, xg=1.6, possession_share=55, big_chances=2
    )
    text = " ".join(ta._verdict(_facts(palace, liverpool), _extras()))
    assert "won without the ball" not in text
    assert "the clear chances were not" not in text


def test_verdict_keeps_won_without_the_ball_when_the_data_supports_it():
    home = _side("home", "Home", goals=0, field_tilt=65, xg=1.2, possession_share=62, big_chances=1)
    away = _side("away", "Away", goals=1, field_tilt=35, xg=0.8, possession_share=38)
    text = " ".join(ta._verdict(_facts(home, away), _extras()))
    assert "Away won without the ball" in text


def test_a_side_with_45_percent_did_not_win_without_the_ball():
    home = _side("home", "Home", goals=0, field_tilt=65, xg=1.2, possession_share=56, big_chances=1)
    away = _side("away", "Away", goals=1, field_tilt=35, xg=0.8, possession_share=44)
    text = " ".join(ta._verdict(_facts(home, away), _extras()))
    assert "without the ball" not in text
    assert "Away won with less of the ball, 44% of possession" in text
    assert "the clear chances were not" in text


# b. "the draw reflected how evenly the main battles were split"
def test_draw_verdict_does_not_call_a_lopsided_game_even():
    # Man Utd 4-4 Aston Villa with field tilt 73-27.
    utd = _side("home", "Man Utd", goals=4, field_tilt=73, xg=2.9, possession_share=60)
    villa = _side("away", "Aston Villa", goals=4, field_tilt=27, xg=2.0, possession_share=40)
    text = " ".join(ta._verdict(_facts(utd, villa), _extras()))
    assert "Neither side had a clear edge" not in text
    assert "Man Utd" in text and "73%" in text


def test_draw_verdict_keeps_even_sentence_for_an_even_game():
    home = _side("home", "Home", goals=1, field_tilt=52, xg=1.1)
    away = _side("away", "Away", goals=1, field_tilt=48, xg=1.0)
    text = " ".join(ta._verdict(_facts(home, away), _extras()))
    assert "Neither side had a clear edge" in text


# c. "X and Y led at different points"
def test_story_counts_the_side_ahead_not_the_scorer():
    # Aston Villa 2-0 up, Man Utd pull one back and equalise: Man Utd never led.
    villa = _side("home", "Aston Villa", goals=2)
    utd = _side("away", "Man Utd", goals=2)
    goals = [
        _goal(villa, 10, "Ollie Watkins"),
        _goal(villa, 30, "Ollie Watkins"),
        _goal(utd, 60, "Bruno Fernandes"),
        _goal(utd, 80, "Bruno Fernandes"),
    ]
    text = " ".join(ta._story(_facts(villa, utd), _extras(goals)))
    assert "led at different points" not in text
    assert "Aston Villa led once" in text


# d. own goal "to put {side} ahead"
def test_own_goal_clause_follows_the_score_before_it():
    # Ipswich 1-2 Bournemouth: the own goal made it 0-2.
    ipswich = _side("home", "Ipswich", goals=1)
    bournemouth = _side("away", "Bournemouth", goals=2)
    goals = [
        _goal(bournemouth, 10, "Antoine Semenyo"),
        _goal(bournemouth, 50, "Dara O'Shea", own_goal=True),
        _goal(ipswich, 80, "Liam Delap"),
    ]
    text = " ".join(ta._story(_facts(ipswich, bournemouth), _extras(goals)))
    assert "to put Bournemouth ahead" not in text
    assert "further ahead" in text


# e. goalkeeper "conceded {gk_conceded}"
def test_goalkeeper_line_does_not_contradict_the_scoreline():
    # A penalty was scored past Alisson; gk_conceded leaves penalties out.
    palace = _side("home", "Crystal Palace", goals=1)
    liverpool = _side(
        "away",
        "Liverpool",
        goals=3,
        gk_name="Alisson",
        gk_psxg_faced=1.9,
        gk_conceded=0,
        gk_prevented=1.9,
    )
    goals = [_goal(palace, 20, "Jean-Philippe Mateta", penalty=True)]
    text = " ".join(ta._players(_facts(palace, liverpool), _extras(goals)))
    assert "conceded 0," not in text
    assert "conceded 1, 0 excluding the penalty" in text


def test_a_keeper_taken_off_is_not_given_the_final_score():
    # Napoli 0-1 Arsenal: Meret went off at half-time, the goal beat his deputy.
    napoli = _side("home", "Napoli", goals=0, gk_name="Alex Meret", gk_psxg_faced=0.83)
    napoli.gk_prevented, napoli.gk_whole_match = 0.83, False
    arsenal = _side("away", "Arsenal", goals=1, gk_name="David Raya")
    facts, goals = _facts(napoli, arsenal), [_goal(arsenal, 74, "Noni Madueke")]
    text = " ".join(ta._players(facts, _extras(goals)))
    assert "conceded 0 while he was on the pitch, about 0.8 goals prevented" in text
    lines = " ".join(rn._goalkeeper_saves(None, facts))
    assert "while Alex Meret was on the pitch, Arsenal put 0.83" in lines
    assert "puts his goalkeeping above" in lines
    assert "while David Raya" not in lines


# f. "as a attacking midfielder"
def test_player_role_takes_the_right_article():
    side = _side("home", "Arsenal")
    text = ta._player_paragraph(side, {"name": "Martin Odegaard", "role": "AMC", "minutes": 90}, [])
    assert "as a attacking" not in text
    assert "as an attacking midfielder" in text


# g. "most of it down the {lane}" at 45-49%
_THIRDS = {
    "own": {"passes": 0, "completion": 0, "forward": 0, "onward": 0, "long": 0},
    "middle": {"passes": 50, "completion": 80, "forward": 30, "onward": 0, "long": 0},
    "final": {"passes": 20, "completion": 60, "forward": 20, "onward": 0, "long": 0},
}


def _lane_text(name, left, centre, right):
    side = _side(
        "home",
        name,
        lane_left=left,
        lane_centre=centre,
        lane_right=right,
        final_third_entries=left + centre + right,
    )
    other = _side("away", "Other")
    x = _extras(thirds={"home": _THIRDS, "away": _THIRDS})
    return " ".join(ta._with_ball(_facts(side, other), x, side))


def test_lane_sentence_does_not_say_most_below_half():
    # Cover every phrasing _vary can pick: the side name chooses one.
    names = [f"Side {i}" for i in range(12)]
    for name in names:
        assert "most of it" not in _lane_text(name, 47, 30, 23), name
    assert "most of it" not in _lane_text("Side 0", 30, 47, 23)


def test_lane_sentence_keeps_most_at_half_or_more():
    assert "most of it straight through the middle" in _lane_text("Side 0", 25, 55, 20)


# h. "stopped pressing after the break"
def _timeline(first, second):
    rows = []
    for start, ppda in ((0, first), (15, first), (45, second), (60, second)):
        rows.append(
            {"start": start, "end": start + 15, "ppda": ppda, "passes": ppda * 10, "actions": 10}
        )
    return rows


def test_pressing_less_is_not_stopping():
    # 13.5 -> 17.0 for a side that never pressed to begin with.
    home, away = _side("home", "Home"), _side("away", "Away")
    extras = {"home": {"ppda_timeline": _timeline(13.5, 17.0)}, "away": {"ppda_timeline": []}}
    text = " ".join(ta._pressing_over_time(_facts(home, away), extras))
    assert "stopped pressing" not in text
    assert "Home pressed less after the break" in text


def test_stopped_pressing_kept_for_a_real_drop_off():
    home, away = _side("home", "Home"), _side("away", "Away")
    extras = {"home": {"ppda_timeline": _timeline(8.0, 15.0)}, "away": {"ppda_timeline": []}}
    text = " ".join(ta._pressing_over_time(_facts(home, away), extras))
    assert "Home stopped pressing after the break" in text


# i. early-goal frame claims the chaser's "territory" while testing possession
def test_early_goal_frame_does_not_credit_territory_the_chaser_lacked():
    # Ipswich had more of the ball, Bournemouth had the territory.
    ipswich = _side("home", "Ipswich", goals=1, possession_share=56, field_tilt=40)
    bournemouth = _side(
        "away",
        "Bournemouth",
        goals=2,
        possession_share=44,
        field_tilt=60,
        states={"leading": {"minutes": 75}},
    )
    goals = [
        _goal(bournemouth, 12, "Antoine Semenyo"),
        _goal(bournemouth, 50, "Evanilson"),
        _goal(ipswich, 85, "Liam Delap"),
    ]
    story = ta._story(_facts(ipswich, bournemouth), _extras(goals))
    frame = next(p for p in story if p.startswith("Because it came so early"))
    assert "territory" not in frame


def test_a_player_who_made_two_goals_is_given_both():
    side = _side("away", "Aston Villa")
    goals = [{"scorer": "Alysson", "assist": "Johan Manzambi", "minute": m} for m in (8, 36)]
    text = ta._player_paragraph(
        side, {"name": "Johan Manzambi", "role": "AML", "minutes": 80}, goals
    )
    assert "made two goals, for Alysson on 8' and 36'." in text


# A goalless draw gives both xG totals in its opening sentence.
def test_a_goalless_draw_does_not_print_the_same_xg_twice():
    hull = _side("home", "Hull", goals=0, xg=0.63, shots=11)
    villa = _side("away", "Aston Villa", goals=0, xg=1.43, shots=13)
    story = " ".join(ta._story(_facts(hull, villa), _extras()))
    assert story.count("1.43") == 1 and story.count("0.63") == 1
    assert "Aston Villa deserved more than a draw" in story


def test_a_scoring_draw_still_says_what_the_chances_were_worth():
    home = _side("home", "Hull", goals=1, xg=0.93, shots=11)
    away = _side("away", "Liverpool", goals=1, xg=2.34, shots=21)
    goals = [_goal(away, 45, "Mac Allister"), _goal(home, 59, "Egan")]
    story = " ".join(ta._story(_facts(home, away), _extras(goals)))
    assert "On chances Liverpool deserved more: 2.34 expected goals to 0.93." in story


# A draw headline names dead balls only where the side scored from one.
def _draw_title(monkeypatch, goal, flip=False):
    top = _side("home", "Fulham", goals=1, xg=1.0, field_tilt=65)
    other = _side("away", "Newcastle", goals=1, xg=1.2, field_tilt=35)
    halves = {1: (1.0, 0.0), 2: (0.1, 1.1)} if flip else {1: (0.5, 0.5), 2: (0.6, 0.6)}
    monkeypatch.setattr(ta, "_half_xg", lambda _events, team_id: halves[team_id])
    extras = _extras([_goal(top, 20, "Home Scorer"), _goal(other, 60, "Away Scorer", **goal)])
    extras.events = None
    return ta.headline(_facts(top, other), extras)[0]


def test_an_error_goal_is_not_called_a_dead_ball(monkeypatch):
    error, corner = {"errors": ["a loose pass"]}, {"category": "Set Piece"}
    assert "Dead Ball" not in _draw_title(monkeypatch, error)
    assert "A Mistake" in _draw_title(monkeypatch, error)
    assert "Dead Balls" in _draw_title(monkeypatch, corner)
    assert "Set Piece" not in _draw_title(monkeypatch, error, flip=True)
    assert "Set Pieces" in _draw_title(monkeypatch, corner, flip=True)


@pytest.mark.parametrize(
    "own_goal, expected",
    [
        (False, "Maddison scored the only goal on 11'."),
        (True, "The only goal was an own goal by Maddison on 11'."),
    ],
)
def test_a_one_goal_match_does_not_open_with_the_same_sentence_twice(own_goal, expected):
    """Tottenham 1-0 Bournemouth printed how the goal was made in the standfirst
    and again, word for word, as the first line under it."""
    home = _side("home", "Tottenham", goals=1, xg=1.4, field_tilt=41, possession_share=49)
    away = _side("away", "Bournemouth", goals=0, xg=1.3, field_tilt=59, possession_share=51)
    facts, extras = (
        _facts(home, away),
        _extras([_goal(home, 11, "James Maddison", own_goal=own_goal)]),
    )
    extras.events = None
    standfirst = ta.headline(facts, extras)[1]
    assert expected in standfirst
    for line in ta._story(facts, extras):
        assert line not in standfirst
