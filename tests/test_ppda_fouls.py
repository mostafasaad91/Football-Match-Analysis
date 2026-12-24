import pandas as pd

from football_analysis.reports.match_report import calculate_ppda

A, B = 1, 2


def _row(team, typ, outcome, x, is_pass=False):
    return {
        "team_id": team,
        "type": typ,
        "outcome": outcome,
        "x": x,
        "y": 50.0,
        "is_pass": is_pass,
        "period_code": "FirstHalf",
    }


def _opp_passes(n):
    return [_row(B, "Pass", "Successful", 30.0, is_pass=True) for _ in range(n)]


def test_ppda_ignores_fouls_won_in_paired_feed():
    # One incident, two rows: committed (Unsuccessful) and won (Successful).
    rows = [
        _row(A, "Foul", "Unsuccessful", 70.0),
        _row(A, "Foul", "Successful", 70.0),
        _row(A, "Tackle", "Successful", 70.0),
        *_opp_passes(6),
    ]
    out = calculate_ppda(pd.DataFrame(rows), A, B)
    assert out["defensive_actions"] == 2  # committed foul + tackle, not the won foul
    assert out["passes_allowed"] == 6
    assert out["ppda"] == 3.0


def test_ppda_counts_fouls_in_single_sided_feed():
    rows = [_row(A, "Foul", "", 70.0), *_opp_passes(4)]
    out = calculate_ppda(pd.DataFrame(rows), A, B)
    assert out["defensive_actions"] == 1
    assert out["ppda"] == 4.0
