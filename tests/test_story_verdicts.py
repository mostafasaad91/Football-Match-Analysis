"""Story slides must not name a side on a near-tie (same measure as the article: team xG)."""

from types import SimpleNamespace

import pandas as pd

from football_analysis.visuals import poster_story as ps


def _story(hxg, axg, score="4-4"):
    xg = pd.DataFrame({"team": ["Man Utd", "Aston Villa"], "xG": [hxg, axg]})
    return SimpleNamespace(hname="Man Utd", aname="Aston Villa", score=score, xg=xg)


def _extras():
    sp = {"set_piece_goals": 0, "set_piece_xg": 0.0}
    return {
        "expected_points": {"home_xpts": 1.41, "away_xpts": 1.44},
        "home": {"set_pieces": sp},
        "away": {"set_pieces": sp},
        "game_control": {"home": 50, "away": 50},
    }


def test_near_tie_draw_does_not_name_a_side_for_better_chances():
    lines = ps._takeaway_lines(_story(3.48, 3.43), _extras(), pd.DataFrame())
    first = lines[0].replace("\n", " ")
    assert "Aston Villa creating the better chances" not in first
    assert "Man Utd creating the better chances" not in first
    assert "level" in first


def test_clear_xg_gap_still_names_a_side():
    first = ps._takeaway_lines(_story(2.5, 1.2, "1-1"), _extras(), pd.DataFrame())[0].replace(
        "\n", " "
    )
    assert "Man Utd creating the better chances" in first


def test_press_headline_similar_intensity_inside_ten_percent():
    assert "pressed harder" not in ps._press_headline("A", "B", 6.8, 7.1)
    assert "similar" in ps._press_headline("A", "B", 6.8, 7.1)


def test_press_headline_names_side_on_clear_gap():
    assert ps._press_headline("A", "B", 6.0, 9.0) == "A pressed harder: PPDA 6.0 against 9.0"
