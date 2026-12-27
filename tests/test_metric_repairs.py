"""Each test pins one defect found in the December 2026 audit of the metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from football_analysis.metrics import advanced_events as ae


def _rows(*rows: dict) -> pd.DataFrame:
    """Events with the columns the metrics read; each row states what differs."""
    base = {
        "period_code": "1h",
        "minute": 10,
        "second": 0,
        "team_id": 1,
        "player": "A",
        "type": "Pass",
        "outcome": "Successful",
        "x": 50.0,
        "y": 50.0,
        "end_x": 60.0,
        "end_y": 50.0,
        "xG": 0.0,
        "qualifier_names": "[]",
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    frame["event_id"] = range(len(frame))
    frame["is_pass"] = frame["type"].eq("Pass")
    frame["is_shot"] = frame["type"].isin(["Goal", "SavedShot", "MissedShots"])
    for column in ("is_goal", "is_own_goal", "is_penalty", "is_penalty_shootout"):
        if column not in frame:
            frame[column] = frame["type"].eq("Goal") if column == "is_goal" else False
        frame[column] = frame[column].fillna(False).astype(bool)
    return frame


def test_first_half_added_time_is_read_before_the_second_half():
    from football_analysis.metrics.match_metrics import pass_links, shot_situation

    events = _rows(
        {"minute": 47, "player": "A"},
        {"minute": 47, "second": 5, "player": "B"},
        {"minute": 47, "second": 6, "type": "MissedShots", "player": "C"},
        {"period_code": "2h", "minute": 47, "second": 2, "player": "D"},
        {
            "period_code": "2h",
            "minute": 47,
            "second": 5,
            "player": "E",
            "qualifier_names": "['CornerTaken']",
        },
    )
    links = pass_links(events, 1)
    assert links[("A", "B")] == 1
    assert ("A", "D") not in links
    # The second half's corner is not what led to the first half's shot.
    assert shot_situation(events).tolist() == ["open_play"]


def test_a_corner_played_back_is_a_set_piece_not_a_cutback():
    corner = {"x": 99.5, "y": 0.5, "end_x": 90.0, "end_y": 45.0, "is_cross": True}
    events = _rows({**corner, "qualifier_names": "['Cross', 'CornerTaken']"}, {**corner, "x": 95.0})
    assert ae.classify_crosses(events)["cross_type"].tolist() == ["Set-Piece", "Cutback"]


def test_a_substitution_row_does_not_start_a_build_up_sequence():
    on = {"type": "SubstitutionOn", "x": 0.0, "end_x": float("nan"), "second": 1}
    move = [{"second": 3 + i, "x": 60.0 + 5 * i, "end_x": 65.0 + 5 * i} for i in range(3)]
    with_sub = ae.buildup_sequences(_rows(on, *move))
    assert with_sub["progress_m"].tolist() == [pytest.approx(15.0 * 1.05)]
    pd.testing.assert_frame_equal(with_sub, ae.buildup_sequences(_rows(*move)))


def test_a_counterpress_wins_the_ball_only_when_it_is_won():
    loss = {"type": "Dispossessed", "x": 60.0, "outcome": "Unsuccessful"}

    def response(**row):
        found = ae.counterpress_windows(_rows(loss, {"second": 2, **row}))
        return found.iloc[0][["response_type", "success"]].tolist()

    assert response(type="Tackle") == ["Tackle", True]
    assert response(type="Interception") == ["Interception", True]
    assert response(type="Tackle", outcome="Unsuccessful") == ["Tackle", False]
    assert response(type="BlockedPass") == ["BlockedPass", False]
    assert response(type="Foul", outcome="Unsuccessful") == ["Foul", False]
    assert response(type="Foul") == ["None", False]  # a foul won is no response


def test_a_ball_that_went_out_is_not_a_loss_to_counterpress():
    out = {"outcome": "Unsuccessful", "end_x": 70.0}
    for restart in ("ThrowIn", "GoalKick"):
        restarted = {"second": 4, "team_id": 2, "qualifier_names": f"['{restart}']"}
        assert ae.counterpress_windows(_rows(out, restarted)).empty


def test_half_xg_is_split_by_period_and_leaves_own_goals_out():
    from football_analysis.prose.tactical_article import _half_xg

    shot = {"type": "MissedShots", "xG": 0.2}
    events = _rows(
        {**shot, "minute": 47},
        {**shot, "period_code": "2h", "minute": 45, "xG": 0.3},
        {**shot, "period_code": "2h", "minute": 80, "type": "Goal", "is_own_goal": True},
        {**shot, "period_code": "pso", "minute": 120, "is_penalty_shootout": True},
    )
    assert _half_xg(events, 1) == (pytest.approx(0.2), pytest.approx(0.3))


def _sent_off(before, after, winner=None):
    """The red-card sentence for a home player sent off on 60'; each value is (home, away) xG."""
    from football_analysis.prose.tactical_article import _red_card_effect

    home, away = (SimpleNamespace(key=k, name=k.title()) for k in ("home", "away"))
    shots = [
        {"side": side, "minute": minute, "xG": xg}
        for minute, pair in ((30, before), (75, after))
        for side, xg in zip(("home", "away"), pair)
    ]
    facts = SimpleNamespace(
        sides=(home, away),
        shots=shots,
        other=lambda side: away if side is home else home,
        winner=lambda: {"home": home, "away": away}.get(winner),
    )
    return _red_card_effect(facts, {"minute": 60, "side": "home"})


def test_the_red_card_sentence_agrees_with_the_numbers_it_prints():
    collapse = "Home created less"
    assert collapse in _sent_off(before=(1.0, 1.0), after=(0.1, 0.5))
    # Ten men who created more than before did not stop building pressure.
    assert collapse not in _sent_off(before=(0.4, 1.0), after=(0.9, 0.3))
    # Nor did a side that had created nothing with eleven.
    assert collapse not in _sent_off(before=(0.0, 1.0), after=(0.0, 0.5))


def test_nobody_is_said_to_have_been_chasing():
    # The final result does not say who was behind when the card was shown.
    for winner in (None, "away"):
        assert "chasing" not in _sent_off(before=(0.4, 1.0), after=(0.9, 0.3), winner=winner)


@pytest.mark.parametrize("role", ["DML", "DMR", "DMC", "DC", "AML", "FWL", "SS", "GK", "Sub", None])
def test_a_role_belongs_to_one_group_everywhere(role):
    from football_analysis.visuals.insight_visuals import role_group

    assert ae._role_group_simple(role) == role_group(role)
    if str(role).startswith("DM"):
        assert role_group(role) == "Midfielder"


def test_a_corner_ending_the_first_half_does_not_lead_to_a_second_half_shot():
    from football_analysis.metrics.match_extras import set_piece_summary

    corner = {"minute": 45, "second": 3, "qualifier_names": "['CornerTaken']"}
    shot = {"minute": 45, "second": 8, "type": "MissedShots"}
    assert set_piece_summary(_rows(corner, shot), 1)["corners_to_shot"] == 1
    assert (
        set_piece_summary(_rows(corner, {**shot, "period_code": "2h"}), 1)["corners_to_shot"] == 0
    )


def test_goals_prevented_in_the_season_store_is_the_keepers_own_figure():
    from football_analysis.metrics.aggregate import aggregate_teams
    from football_analysis.metrics.match_metrics import goalkeeper_shot_stopping
    from football_analysis.metrics.store_enrichment import enrich_team_store_frame

    shot = {"team_id": 2, "type": "Goal", "x": 92.0, "xG": 0.4}
    events = _rows(
        shot,
        {**shot, "team_id": 1, "is_own_goal": True},  # conceded, and not a shot at the keeper
        {**shot, "is_penalty": True, "xG": 0.79},
    )
    events["shot_whoscored_type"] = events["type"]
    info = {"home_id": 1, "away_id": 2, "home_name": "H", "away_name": "A", "score": "0 - 3"}
    base = pd.DataFrame([{"side": "home", "team": "H", "team_id": 1, "xGoT_against": 1.3}])
    row = enrich_team_store_frame(base, events, info).iloc[0]
    want = goalkeeper_shot_stopping(events, 1)["goals_prevented"]
    assert row["goals_prevented"] == pytest.approx(want)

    match = {"team": "H", "goals_for": 0, "goals_against": 3, "xGoT_against": 1.3}
    season = pd.DataFrame([{**match, "match_id": m, "goals_prevented": want} for m in "ab"])
    assert aggregate_teams(season)[0].iloc[0]["goals_prevented"] == pytest.approx(2 * want)


def test_the_season_store_keeps_own_goals_apart_from_finishing():
    from football_analysis.metrics.store_enrichment import enrich_team_store_frame

    goal = {"team_id": 2, "type": "Goal", "x": 92.0, "xG": 0.4}
    events = _rows(goal, {**goal, "team_id": 1, "is_own_goal": True, "xG": None})
    events["shot_whoscored_type"] = events["type"]
    info = {"home_id": 1, "away_id": 2, "home_name": "H", "away_name": "A", "score": "0 - 2"}
    base = pd.DataFrame(
        [
            {"side": "home", "team": "H", "team_id": 1, "xG": 0.0},
            {"side": "away", "team": "A", "team_id": 2, "xG": 0.4},
        ]
    )
    home, away = enrich_team_store_frame(base, events, info).to_dict("records")
    assert (away["own_goals_for"], home["own_goals_against"]) == (1, 1)
    assert (home["own_goals_for"], away["own_goals_against"]) == (0, 0)
    assert away["goals_minus_xG"] == pytest.approx(1 - 0.4)


def test_an_own_goal_does_not_make_a_leading_scorer():
    from football_analysis.reports.tactical_pdf_report import _player_leaders

    events = _rows(
        {"type": "Goal", "player": "Own Goaler", "is_own_goal": True, "xG": 0.9},
        {"type": "Goal", "player": "Own Goaler", "is_own_goal": True, "xG": 0.9},
        {"type": "Goal", "player": "Striker", "xG": 0.3},
    )
    events["xT"] = 0.0
    metrics = pd.DataFrame([{"team": "H", "team_id": 1, "player": "Striker"}])
    leaders = " ".join(str(v) for v in _player_leaders(events, metrics, "H").values())
    assert "Striker" in leaders
    assert "Own Goaler" not in leaders


def test_goals_are_listed_in_the_order_they_were_scored():
    from football_analysis.reports.tactical_pdf_report import _goal_summary

    late = {"type": "Goal", "minute": 47, "player": "First Half"}
    early = {"type": "Goal", "minute": 46, "player": "Second Half", "period_code": "2h"}
    rows, _timeline = _goal_summary(_rows(late, early), {1: "H"})
    assert [row["player"] for row in rows] == ["First Half", "Second Half"]


def test_the_red_card_verdict_claims_only_what_the_match_shows():
    # The side with the extra man created nothing: it did not create more.
    assert "Away created more" not in _sent_off(before=(1.0, 1.0), after=(0.1, 0.0))
    assert "Away created more" in _sent_off(before=(1.0, 0.2), after=(0.1, 0.5))
    # 0.00 before and 0.00 after is not a collapse.
    assert "created less" not in _sent_off(before=(0.009, 1.0), after=(0.0, 0.5))


def test_extra_time_counts_with_the_second_half():
    from football_analysis.prose.tactical_article import _half_xg

    shot = {"type": "MissedShots", "xG": 0.2, "period_code": "et1", "minute": 95}
    assert _half_xg(_rows(shot), 1) == (0.0, pytest.approx(0.2))


def test_a_shot_from_a_throw_in_move_is_not_itself_a_restart():
    out = {"outcome": "Unsuccessful", "end_x": 70.0}
    shot = {"second": 2, "team_id": 2, "type": "SavedShot"}
    tagged = _rows(out, {**shot, "qualifier_names": "['ThrowinSetPiece']"})
    assert (
        len(ae.counterpress_windows(tagged)) == len(ae.counterpress_windows(_rows(out, shot))) == 1
    )


def test_a_shot_outside_the_match_periods_counts_in_neither_half():
    from football_analysis.prose.tactical_article import _half_xg

    shot = {"type": "MissedShots", "xG": 0.79, "minute": 120, "period_code": "pso"}
    assert _half_xg(_rows(shot), 1) == (0.0, 0.0)


def test_the_space_claim_follows_the_figures_as_printed():
    # 0.200 and 0.202 both print as 0.20.
    assert "space" not in _sent_off(before=(1.0, 0.4), after=(0.1, 0.202))


def _match_with_an_own_goal():
    """Rennes win 2-1: one goal of their own, one put in by Angers' Lefort."""
    from football_analysis.metrics import match_facts as mf

    home = mf.Side("home", 1, "Angers", "angers", "", xg=1.83, xgot=1.2, shots=9, goals=1)
    away = mf.Side("away", 2, "Rennes", "rennes", "", xg=1.75, xgot=1.6, shots=8, goals=2)
    facts = SimpleNamespace(shots=[], goals=[], cards=[], substitutions=[], errors=[])
    facts.home, facts.away, facts.score = home, away, "1 : 2"
    facts.sides = (home, away)
    facts.side = lambda key: home if key == "home" else away
    facts.other = lambda side: away if side is home else home
    events = _rows(
        {"type": "Goal", "team_id": 2, "minute": 8, "player": "Frankowski", "xG": 0.12},
        {"type": "Goal", "team_id": 1, "minute": 16, "player": "Lefort", "is_own_goal": True},
        {"type": "Goal", "team_id": 1, "minute": 34, "player": "Arcus", "xG": 0.30},
    )
    mf._fill_timeline(facts, events, {"home": home, "away": away})
    return facts, events


def test_an_own_goal_belongs_to_the_side_it_counted_for():
    from football_analysis.prose import report_narrative as rn

    facts, _ = _match_with_an_own_goal()
    assert [(g["player"], g["team"]) for g in facts.goals] == [
        ("Frankowski", "Rennes"),
        ("Lefort", "Rennes"),
        ("Arcus", "Angers"),
    ]
    assert [s["player"] for s in facts.shots] == ["Frankowski", "Arcus"]
    text = " ".join(rn._xg_flow(None, facts))
    assert "Lefort 16' (own goal for Rennes)" in text
    assert "Lefort 16' (Angers)" not in text


def test_an_own_goal_is_not_finishing():
    from football_analysis.prose import match_editorial, match_prose
    from football_analysis.prose import report_narrative as rn
    from football_analysis.reports.tactical_pdf_report import _goal_summary

    facts, events = _match_with_an_own_goal()
    text = " ".join(rn._finishing_quality(None, facts))
    assert "became 1 goal, with an own goal on top" in text
    assert "2 actual goals" not in text

    rows, _ = _goal_summary(events, {1: "Angers", 2: "Rennes"})
    assert rows[-1]["score"] == {1: 1, 2: 2}
    context = {"home": "Angers", "away": "Rennes", "home_goals": 1, "away_goals": 2}
    context |= {"home_xG": 1.83, "away_xG": 1.75, "home_id": 1, "away_id": 2, "goal_rows": rows}
    context |= {"home_shots": 9, "away_shots": 8, "home_xG_per_shot": 0.2, "away_xG_per_shot": 0.21}
    # One goal from 1.75 is a shortfall; counting the own goal made it an excess.
    assert "Rennes scored 0.75 fewer than its xG" in match_editorial.result_read(context)
    assert "-0.83 and -0.75 against the chances" in match_prose.finishing_reading(context)


def test_a_gift_does_not_make_the_finishing_run_ahead(tmp_path):
    """Three goals from 1.5 xG is a hot night; two of them were own goals."""
    from football_analysis.prose import match_article

    events = _rows(
        {"type": "Goal", "team_id": 1, "minute": 8, "player": "Striker", "xG": 0.8},
        {"type": "Goal", "team_id": 2, "minute": 16, "player": "Back", "is_own_goal": True},
        {"type": "Goal", "team_id": 2, "minute": 34, "player": "Half", "is_own_goal": True},
    )
    xg = pd.DataFrame(
        {"team": ["Home", "Away"], "goals": [3, 0], "xG": [0.8, 0.7], "shots": [6, 6]}
    )
    sides = pd.DataFrame({"side": ["home", "away"], "team_id": [1, 2]})
    info = {"home_name": "Home", "away_name": "Away", "home_id": 1, "away_id": 2}
    match = match_article._Match(events, xg, sides, pd.DataFrame(), info, tmp_path)
    headline, standfirst = match_article._title(match)
    assert "Finishing" not in headline
    assert "conversion, not creation" not in standfirst


def test_the_verdict_counts_only_goals_from_clear_chances():
    from football_analysis.prose import tactical_article as ta

    facts, _ = _match_with_an_own_goal()
    lose, win = facts.home, facts.away
    # Angers create more and lose; one of their two goals is a gift.
    lose.xg, lose.big_chances, lose.goals, lose.own_goals_for = 2.5, 2, 2, 1
    win.goals, win.own_goals_for = 3, 0
    lose.field_tilt, win.field_tilt = 40.0, 60.0
    lose.box_entries, win.box_entries = 5, 9
    facts.winner = lambda: win
    text = " ".join(ta._verdict(facts, SimpleNamespace(goals=[])))
    assert "Angers lost the game in front of goal: two clear chances and 1 goal." in text
