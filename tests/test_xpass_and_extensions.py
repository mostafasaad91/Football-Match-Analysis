"""Tests for xPass, advanced event metrics, 8 extension visuals, Player Dossier & title formatting."""

from pathlib import Path

import pandas as pd
import pytest

from football_analysis.metrics import advanced_events as ae
from football_analysis.metrics import xpass as xp
from football_analysis.visuals.visual_guide import guide
from football_analysis.visuals.visual_redesign_full import _format_catalog_title

SAMPLE_DIR = Path("output/England_Premier_League/2026-2027/Matchweek_15/Arsenal_vs_Bournemouth_4-1")


def test_role_helpers_and_xpass_bundle():
    bundle = xp.load_bundle()
    assert bundle is not None, "data/models/xpass_model.joblib should be trained"
    assert bundle["validation"]["val_auc"] > 0.85
    assert ae.infer_specific_role("Midfielder", 52.0, 62.0) == "Left Half-Space #8"
    assert ae._role_group_simple("DC") == "Defender"
    assert ae._role_group_simple("DMC") == "Midfielder"
    assert ae._role_group_simple("AML") == "Forward"
    assert ae._role_group_simple("GK") == "Goalkeeper"
    tags = ae.player_style_tags({"line_breaking_passes": 5, "box_entries": 4}, None, 70.0)
    assert len(tags) == 3


@pytest.mark.skipif(
    not (SAMPLE_DIR / "events.csv").is_file(),
    reason="local output/ sample package not present in CI checkout",
)
def test_xpass_and_advanced_events_on_real_fixture():
    ev = pd.read_csv(SAMPLE_DIR / "events.csv")
    scored = xp.score_passes(ev)
    assert not scored.empty
    assert {"xpass", "actual", "archetype", "difficulty"}.issubset(scored.columns)
    assert scored["xpass"].between(0.0, 1.0).all()
    summary = xp.player_xpass_summary(scored, min_passes=10)
    assert not summary.empty
    assert "xpass_delta_pct" in summary.columns

    assert len(ae.inferred_carries(ev)) >= 20
    assert len(ae.classify_crosses(ev)) >= 5
    assert len(ae.counterpress_windows(ev)) >= 20
    assert len(ae.buildup_sequences(ev)) >= 20
    assert len(ae.set_piece_routines(ev)) >= 5
    assert len(ae.season_role_pool("Midfielder", competition="Premier League")) >= 60


def test_catalog_titles_and_guides():
    cases = {
        "xg_flow": "xG Flow",
        "xt_map_arsenal": "xT Map — Arsenal",
        "pass_network_arsenal_1h": "Pass Network — Arsenal (1H)",
        "control_and_points": "Field Control & Expected Points",
        "action_value": "Action Value (VAEP)",
        "history_territory_chances": "Season Context: Territory vs. Chances",
        "xpass_risk_reward": "xPass Risk vs. Reward Matrix",
        "crosses_cutbacks": "Crosses & Cutbacks Atlas",
        "carries_progression": "Inferred Carries vs. Passes Progression",
        "pass_archetypes": "Pass Archetypes Share (8 Clusters)",
        "counterpress_5s": "Counterpress 5-Second Window",
        "buildup_tempo": "Build-Up Speed, Directness & Phase Flow",
        "set_piece_routines": "Set-Piece Routine Map",
        "gk_distribution": "GK Sweeper & Distribution Map",
    }
    for stem, expected in cases.items():
        assert _format_catalog_title(stem) == expected

    generic = "Read the stated event, time window and denominator"
    for name in (
        "40_xpass_risk_reward.png",
        "41_crosses_cutbacks.png",
        "42_carries_progression.png",
        "43_pass_archetypes.png",
        "44_counterpress_5s.png",
        "45_buildup_tempo.png",
        "46_set_piece_routines.png",
        "47_gk_distribution.png",
    ):
        g = guide(name)
        assert not g.startswith(generic), f"Missing guide for {name}"
