"""Each test pins one defect fixed in the visual repair pass."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
from matplotlib.text import Text
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import pandas as pd
import pytest

from football_analysis.metrics import match_facts
from football_analysis.metrics.match_metrics import (
    BOX_X,
    FINAL_THIRD_X,
    channel_creation_breakdown,
)
from football_analysis.visuals import (
    player_dossier as pdoss,
    tactical_extensions as te,
    visual_redesign_full as vr_full,
    visual_redesign_preview as vr_preview,
)


def _rows(*rows: dict) -> pd.DataFrame:
    """Events with the columns the visuals read; each row states what differs."""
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
        "xT": 0.0,
        "qualifier_names": "[]",
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    frame["event_id"] = range(len(frame))
    frame["is_pass"] = frame["type"].eq("Pass")
    frame["is_shot"] = frame["type"].isin(
        ["Goal", "SavedShot", "MissedShots", "BlockedShot", "ShotOnPost"]
    )
    frame["shot_whoscored_type"] = frame["type"]
    for column in ("is_goal", "is_own_goal", "is_penalty", "is_penalty_shootout", "is_key_pass"):
        if column not in frame:
            frame[column] = frame["type"].eq("Goal") if column == "is_goal" else False
        frame[column] = frame[column].fillna(False).astype(bool)
    return frame


def _configure(tmp_path) -> dict:
    info = {
        "home_id": 1,
        "away_id": 2,
        "home_name": "Home",
        "away_name": "Away",
        "home_color": "#C8102E",
        "away_color": "#1D4ED8",
        "score": "1-1",
    }
    vr_full.configure_match(info, tmp_path)
    return info


def _dossier_palette() -> dict[str, str]:
    return {
        "bg": "#030616",
        "panel": "#090F22",
        "grid": "#1C2033",
        "fg": "#FFFFFF",
        "muted": "#B4BACB",
        "gold": "#FFC23C",
        "good": "#22C55E",
        "bad": "#EF4444",
    }


def test_f15a_momentum_separates_first_half_stoppage_from_second_half(monkeypatch, tmp_path):
    _configure(tmp_path)
    events = _rows(
        {"period_code": "1h", "minute": 48, "second": 0, "team_id": 1, "xT": 1.0},
        {"period_code": "2h", "minute": 47, "second": 0, "team_id": 2, "xT": 1.0},
        {
            "period_code": "2h",
            "minute": 47,
            "second": 0,
            "team_id": 2,
            "type": "Goal",
            "player": "Striker",
            "xG": 0.4,
        },
        {"period_code": "2h", "minute": 90, "second": 0, "team_id": 1, "xT": 0.1},
    )
    threat = pd.to_numeric(events["xT"], errors="coerce").fillna(0.0)
    grid, home, away, last = vr_full._momentum_rolling(events, "xT", threat > 0)
    assert last > 92.0
    assert grid[int(away.argmax())] > grid[int(home.argmax())]

    captured = {}

    def fake_save(fig, name):
        captured["fig"] = fig
        return tmp_path / name

    monkeypatch.setattr(vr_full, "save", fake_save)
    vr_full.momentum(events)
    fig = captured["fig"]
    try:
        ht = next(t for ax in fig.axes for t in ax.texts if t.get_text() == "HT")
        # The chart is laid out in inches: its full width is the last minute played.
        shape = ht.axes
        minute = last / shape.get_xlim()[1]
        half_time = next(line for line in shape.lines if line.get_linestyle() == "--")
        assert half_time.get_xdata()[0] * minute > 47.5

        assert any(t.get_text() == "Striker 47′" for t in shape.texts)
        goal = next(p for p in shape.patches if hasattr(p, "center"))
        assert goal.center[0] * minute > 49.0

        clock = next(ax for ax in fig.axes if "60′" in [t.get_text() for t in ax.get_xticklabels()])
        ticks = {t.get_text(): at for at, t in zip(clock.get_xticks(), clock.get_xticklabels())}
        assert ticks["60′"] > 62.0
    finally:
        plt.close(fig)


def test_f15b_goals_breakdown_uses_play_order_and_blocks_halftime_assist(monkeypatch, tmp_path):
    _configure(tmp_path)
    events = _rows(
        {
            "period_code": "1h",
            "minute": 45,
            "second": 50,
            "team_id": 1,
            "player": "Creator",
            "is_key_pass": True,
        },
        {
            "period_code": "1h",
            "minute": 47,
            "second": 0,
            "team_id": 1,
            "type": "Goal",
            "player": "FirstHalfScorer",
            "xG": 0.5,
        },
        {
            "period_code": "2h",
            "minute": 46,
            "second": 0,
            "team_id": 1,
            "type": "Goal",
            "player": "SecondHalfScorer",
            "xG": 0.5,
        },
    )
    captured = {}

    def fake_save(fig, name):
        captured["fig"] = fig
        return tmp_path / name

    monkeypatch.setattr(vr_full, "save", fake_save)
    vr_full.goals_breakdown(events)
    fig = captured["fig"]
    try:
        labels = [t.get_text() for ax in fig.axes for t in ax.texts]
        first = next(lbl for lbl in labels if "FirstHalfScorer" in lbl)
        second = next(lbl for lbl in labels if "SecondHalfScorer" in lbl)
        assert labels.index(first) < labels.index(second)
        assert "UNASSISTED" in second
        assert "Creator" not in second
    finally:
        plt.close(fig)


def test_f15b_goal_origins_and_xg_flow_use_play_order(monkeypatch, tmp_path):
    _configure(tmp_path)
    events = _rows(
        {"period_code": "1h", "minute": 47, "second": 0, "team_id": 1, "x": 60.0, "end_x": 80.0},
        {
            "period_code": "1h",
            "minute": 47,
            "second": 2,
            "team_id": 1,
            "type": "Goal",
            "player": "First",
            "x": 90.0,
            "xG": 0.5,
        },
        {"period_code": "2h", "minute": 46, "second": 0, "team_id": 2, "x": 60.0, "end_x": 80.0},
        {
            "period_code": "2h",
            "minute": 46,
            "second": 2,
            "team_id": 2,
            "type": "Goal",
            "player": "Second",
            "x": 90.0,
            "xG": 0.5,
        },
    )
    drawn = []
    monkeypatch.setattr(vr_full, "save", lambda fig, name: drawn.append(fig))
    vr_full.goal_origins(events)
    vr_full.xg_flow(events)
    try:
        origins, flow = drawn
        names = [t.get_text() for t in origins.texts if t.get_text()[-3:] in ("47′", "46′")]
        assert names == ["First 47′", "Second 46′"]
        score = [t.get_text() for t in flow.findobj(Text)]
        assert "1–0" in score and "0–1" not in score
    finally:
        for fig in drawn:
            plt.close(fig)


def test_f15c_action_clock_keeps_first_half_stoppage_vaep_in_30_45():
    p_ev = _rows(
        {"period_code": "1h", "minute": 47},
        {"period_code": "2h", "minute": 47},
    )
    p_vaep = pd.DataFrame(
        [
            {"period_code": "1h", "minute": 47, "vaep": 0.50},
            {"period_code": "2h", "minute": 47, "vaep": -0.50},
        ]
    )
    pal = _dossier_palette()
    fig, ax = plt.subplots()
    try:
        pdoss._action_clock(ax, p_ev, p_vaep, pal, "#38BDF8")
        rims = [p for p in ax.patches if hasattr(p, "r") and abs(p.r - 1.08) < 1e-6]
        assert len(rims) == 6
        assert mcolors.to_hex(rims[2].get_facecolor()).lower() == pal["good"].lower()
        assert mcolors.to_hex(rims[3].get_facecolor()).lower() == pal["bad"].lower()
    finally:
        plt.close(fig)


def test_f16_mini_phase_flow_marks_non_goal_shots_lost_and_labels_other():
    p_ev = _rows(
        {"type": "SavedShot", "outcome": "Successful", "x": 85.0},
        {"type": "MissedShots", "outcome": "Successful", "x": 85.0},
        {"type": "BlockedShot", "outcome": "Successful", "x": 85.0},
        {"type": "ShotOnPost", "outcome": "Successful", "x": 85.0},
        {"type": "BallTouch", "outcome": "Unsuccessful", "x": 50.0},
    )
    fig, ax = plt.subplots()
    try:
        pdoss._mini_phase_flow(ax, p_ev, _dossier_palette(), "#38BDF8")
        labels = [t.get_text() for t in ax.texts]
        assert "Lost\n5" in labels
        assert not any(lbl.startswith("Retained") for lbl in labels)
        assert "Other\n1" in labels
        assert not any(lbl.startswith("Duel") for lbl in labels)
    finally:
        plt.close(fig)


def test_f17_carries_progression_uses_canonical_progressive_pass_mask(monkeypatch, tmp_path):
    info = _configure(tmp_path)
    events = _rows(
        {
            "second": 0,
            "team_id": 1,
            "player": "A",
            "x": 50.0,
            "y": 50.0,
            "end_x": 55.0,
            "end_y": 50.0,
        },
        {
            "second": 3,
            "team_id": 1,
            "player": "B",
            "x": 70.0,
            "y": 50.0,
            "end_x": 76.0,
            "end_y": 50.0,
        },
        {
            "second": 30,
            "team_id": 1,
            "player": "C",
            "x": 40.0,
            "y": 50.0,
            "end_x": 70.0,
            "end_y": 50.0,
            "qualifier_names": "['FreekickTaken']",
        },
        {
            "second": 60,
            "team_id": 1,
            "player": "D",
            "x": 50.0,
            "y": 50.0,
            "end_x": 62.0,
            "end_y": 50.0,
        },
    )
    captured = {}
    monkeypatch.setattr(vr_full, "save", lambda fig, name: captured.setdefault("fig", fig))
    te.plot_carries_progression(events, info, tmp_path)
    fig = captured["fig"]
    try:
        texts = [t.get_text() for t in fig.findobj(Text)]
        # The free kick and the passes short of the canonical mask are not in the total.
        assert texts[texts.index("Forward by pass") + 1] == "13 m"
    finally:
        plt.close(fig)


def test_f18_gk_distribution_gives_the_mean_distance_from_goal(monkeypatch, tmp_path):
    info = _configure(tmp_path)
    events = _rows(
        {
            "team_id": 1,
            "player": "Keeper",
            "type": "KeeperSweeper",
            "x": 10.0,
            "y": 90.0,
        }
    )
    players = pd.DataFrame(
        [{"team_id": 1, "player": "Keeper", "role": "Goalkeeper", "minutes": 90}]
    )
    captured = {}
    monkeypatch.setattr(vr_full, "save", lambda fig, name: captured.setdefault("fig", fig))
    te.plot_gk_distribution(events, players, info, tmp_path)
    fig = captured["fig"]
    try:
        texts = [t.get_text() for t in fig.findobj(Text)]
        assert texts[texts.index("Those actions, on average") + 1] == "29 m from goal"
    finally:
        plt.close(fig)


def test_f24_gk_saves_excludes_penalty_shootout(monkeypatch, tmp_path):
    _configure(tmp_path)
    events = _rows(
        {
            "period_code": "2h",
            "team_id": 2,
            "type": "SavedShot",
            "xG": 0.2,
            "is_penalty_shootout": False,
        },
        {
            "period_code": "2h",
            "team_id": 1,
            "player": "Keeper",
            "type": "Save",
            "is_penalty_shootout": False,
        },
        {
            "period_code": "pso",
            "team_id": 1,
            "player": "Keeper",
            "type": "Save",
            "is_penalty_shootout": False,
        },
        {
            "period_code": "2h",
            "team_id": 2,
            "type": "Goal",
            "xG": 0.79,
            "is_penalty_shootout": True,
        },
        {
            "period_code": "pso",
            "team_id": 2,
            "type": "Goal",
            "xG": 0.79,
            "is_penalty_shootout": False,
        },
    )
    players = pd.DataFrame(
        [{"team_id": 1, "name": "Keeper", "position": "GK", "is_first_xi": True}]
    )
    captured = {}

    def fake_save(fig, name):
        captured["fig"] = fig
        return tmp_path / name

    monkeypatch.setattr(vr_full, "save", fake_save)
    vr_full.gk_saves(events, pd.DataFrame(), players)
    fig = captured["fig"]
    try:
        printed = " ".join(t.get_text() for t in fig.texts)
        # One save from the one shot on target he faced: neither kick of the shootout counts.
        assert "1 of 1 on target saved 0 goals let in" in printed
    finally:
        plt.close(fig)


def test_f25_zone14_bounds_match_channel_creation_breakdown(monkeypatch, tmp_path):
    assert match_facts.ZONE14 == ((FINAL_THIRD_X, BOX_X), (36.8, 63.2))

    _configure(tmp_path)
    events = _rows(
        {"team_id": 1, "x": 50.0, "y": 50.0, "end_x": 68.0, "end_y": 50.0},
        {"team_id": 1, "x": 50.0, "y": 50.0, "end_x": 75.0, "end_y": 36.0},
        {"team_id": 1, "x": 50.0, "y": 50.0, "end_x": 83.0, "end_y": 50.0},
    )
    assert channel_creation_breakdown(events, team_id=1)["zone14_passes"] == 1

    captured = {}

    def fake_save(fig, name):
        captured["fig"] = fig
        return tmp_path / name

    monkeypatch.setattr(vr_full, "save", fake_save)
    vr_full.zone14(events, 1, 12)
    fig = captured["fig"]
    try:
        side_texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert "Zone 14 entries: 1" in side_texts
        rect = next(
            p
            for ax in fig.axes
            for p in ax.patches
            if getattr(p, "get_hatch", lambda: None)() == "//"
        )
        assert rect.get_y() == pytest.approx(FINAL_THIRD_X * 1.05)
        assert rect.get_height() == pytest.approx((BOX_X - FINAL_THIRD_X) * 1.05)
        assert rect.get_x() == pytest.approx((50.0 - 63.2) * 0.68)
        assert rect.get_width() == pytest.approx((63.2 - 36.8) * 0.68)
    finally:
        plt.close(fig)


def test_a_player_card_prints_the_place_he_holds():
    """Every even place was printed one lower: no card could say "2 of 8"."""
    from football_analysis.visuals import advanced_profiles as cards

    values = [80, 70, 60, 50, 40, 30, 20, 10]
    people = pd.DataFrame({"role_group": "Defender", "minutes": 90, "aerials_won": values})
    places = []
    for _, row in people.iterrows():
        _, _, _, basis, _ = cards.profile_percentiles(people, row)
        places.append(cards.place_in_pool(basis["aerials_won"], row["aerials_won"]))
    assert places == [1, 2, 3, 4, 5, 6, 7, 8]


def test_the_trigger_board_says_when_it_leaves_triggers_out(monkeypatch, tmp_path):
    """Bars adding up to 17 stood under "20 of 20 high regains"."""
    _configure(tmp_path)
    names = [f"trigger {n}" for n in range(8)]
    table = pd.DataFrame({"trigger": names, "regains": 2, "share": 12.5})
    monkeypatch.setattr(vr_full, "pressing_triggers", lambda events, team: table)
    kept = []
    monkeypatch.setattr(vr_full, "save", lambda fig, name: kept.append(fig))
    vr_full.press_and_rest(_rows({"type": "Pass"}, {"type": "Pass", "team_id": 2}))
    fig = kept[0]
    boxes = [(t.get_text(), t.get_window_extent()) for t in fig.texts]
    texts = [text for text, _ in boxes]
    plt.close("all")
    # The note has its own line, clear of everything round it.
    others = [box for text, box in boxes if text and "most frequent" not in text]
    notes = [box for text, box in boxes if "most frequent" in text]
    assert not any(note.overlaps(other) for note in notes for other in others)
    assert sum("6 most frequent of 8 are shown" in t for t in texts) == 2


def test_the_shot_zone_board_says_when_a_penalty_is_in_its_box_total(monkeypatch, tmp_path):
    """ "npxG 2.13 · Box 10 (2.70 xG)": a part larger than its whole."""
    _configure(tmp_path)
    shot = {"type": "Goal", "is_shot": True, "x": 88.5, "y": 50.0}
    events = _rows(
        {**shot, "xG": 0.79, "is_penalty": True},
        {**shot, "xG": 0.2, "is_penalty": False},
        {**shot, "xG": 0.3, "is_penalty": False, "team_id": 2},
    )
    said = []
    monkeypatch.setattr(
        vr_full, "save", lambda fig, name: said.extend(t.get_text() for t in fig.texts)
    )
    vr_full.shot_zones_map(events)
    plt.close("all")
    home, away = [i for i, text in enumerate(said) if text.startswith("Inside the box")]
    assert said[home : home + 2] == ["Inside the box, 1 penalty", "2  ·  0.99 xG"]
    assert said[away : away + 2] == ["Inside the box", "1  ·  0.30 xG"]


def test_story_slide2_draws_shot_entries_in_the_theme_highlight(monkeypatch, tmp_path):
    """They were white on every theme, and the light page is near white."""
    from football_analysis.metrics import match_metrics
    from football_analysis.visuals import poster_story as ps

    monkeypatch.setattr(ps, "EVENT_HIGHLIGHT", "#14505C", raising=False)
    monkeypatch.setattr(ps, "HIGHLIGHT_LABEL", "Petrol outline", raising=False)
    side = {"progressive_passes": 1, "deep_completions": 1}
    monkeypatch.setattr(
        match_metrics, "team_advanced_metrics", lambda *a: {"home": side, "away": side}
    )
    done = {"outcome": "Successful", "y": 50.0}
    events = _rows(
        {**done, "type": "Pass", "x": 75.0, "end_x": 90.0, "end_y": 50.0},
        {**done, "type": "SavedShot", "x": 90.0, "xG": 0.25, "is_shot": True},
    )
    info = {"home_id": 1, "away_id": 2, "home_name": "Home", "away_name": "Away"}
    story = ps.Story(
        events, pd.DataFrame(), info, tmp_path, "#0A0A0A", "#E76F51", "1-0", "Cup", "2026-01-01"
    )
    kept = {}
    monkeypatch.setattr(story, "save", lambda fig, name: kept.setdefault("fig", fig))
    situations = ("Open play", "Counter", "Corner", "Free kick", "Throw-in", "Penalty")
    nothing = {"xg_by_situation": {name: {"xG": 0.0} for name in situations}}
    story.attack({"home": nothing, "away": nothing})
    fig = kept["fig"]
    arrows = [t for ax in fig.axes for t in ax.texts if getattr(t, "arrowprops", None)]
    caption = next(t.get_text() for t in fig.texts if t.get_text().startswith("Box entries"))
    plt.close(fig)
    assert [mcolors.to_hex(a.arrowprops["color"]).upper() for a in arrows] == ["#14505C"]
    assert "petrol arrows" in caption


def test_story_slide4_labels_clear_other_discs_and_have_leaders(monkeypatch, tmp_path):
    """Player name labels overlapped other players' discs with no leader line."""
    import math

    from matplotlib.text import Text

    from football_analysis.metrics import vaep
    from football_analysis.visuals import poster_story as ps

    # Reproduce the crowded midfield cluster from 030_story_04_players.png.
    players_data = [
        (1, "Pokatilov", 7.0, 50.0, 1.49),
        (1, "McCarthy", 36.0, 62.0, 0.50),
        (1, "Solvet", 37.0, 40.0, 0.55),
        (1, "Lepinjica", 46.0, 50.0, 0.21),
        (1, "Puchacz", 42.0, 82.0, 0.27),
        (2, "Guirassy", 68.0, 48.0, 0.78),
        (2, "Chukwuemeka", 60.0, 72.0, 0.32),
        (2, "Veerman", 51.0, 63.0, 0.58),
        (2, "Nmecha", 58.0, 26.0, 0.45),
        (2, "Kobel", 8.0, 50.0, 0.57),
    ]
    rows = []
    for tid, name, x, y, total in players_data:
        for _ in range(8):
            rows.append(
                {
                    "team_id": tid,
                    "player": name,
                    "x": x,
                    "y": y,
                    "vaep": total / 8.0,
                    "offensive": total / 16.0,
                    "defensive": total / 16.0,
                }
            )
    values = pd.DataFrame(rows)
    monkeypatch.setattr(vaep, "action_values", lambda events: values)
    info = {"home_id": 1, "away_id": 2, "home_name": "Sabah FK", "away_name": "Borussia Dortmund"}
    story = ps.Story(
        _rows({"type": "Pass", "team_id": 1}, {"type": "Pass", "team_id": 2}),
        pd.DataFrame(),
        info,
        tmp_path,
        "#0066CC",
        "#FDE100",
        "1-2",
        "Champions League",
        "2026-10-20",
    )
    captured = {}
    monkeypatch.setattr(
        story, "save", lambda fig, name: captured.setdefault("fig", fig) and tmp_path / name
    )
    table = pd.DataFrame(
        [{"player": name, "team_id": tid, "vaep": total} for tid, name, _, _, total in players_data]
    ).sort_values("vaep", ascending=False)
    story.players(None, table=table)
    fig = captured["fig"]
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pitch_ax = max(fig.axes, key=lambda a: len(a.collections))
        labels = [
            t
            for t in pitch_ax.texts
            if hasattr(t, "xy") and t.get_visible() and t.get_text().strip()
        ]
        assert len(labels) == 10
        assert all(t.arrow_patch is not None for t in labels)

        discs = []
        for coll in pitch_ax.collections:
            sizes = coll.get_sizes()
            for idx, (dx, dy) in enumerate(coll.get_offsets()):
                area = float(sizes[idx if idx < len(sizes) else 0])
                if area < 50:
                    continue
                cx, cy = pitch_ax.transData.transform((dx, dy))
                discs.append((float(cx), float(cy), 0.5 * math.sqrt(area) * fig.dpi / 72.0))
        for label in labels:
            box = Text.get_window_extent(label, renderer)
            for dx, dy, r in discs:
                nx = min(max(dx, box.x0), box.x1)
                ny = min(max(dy, box.y0), box.y1)
                assert (dx - nx) ** 2 + (dy - ny) ** 2 >= r**2, label.get_text()
    finally:
        plt.close(fig)


def test_story_slide5_keeps_each_label_inside_its_part_of_the_bar(monkeypatch, tmp_path):
    from football_analysis.visuals import poster_story as ps

    info = {
        "home_id": 1,
        "away_id": 2,
        "home_name": "Bournemouth",
        "away_name": "Nottingham Forest",
    }
    story = ps.Story(
        _rows({"type": "Pass"}),
        pd.DataFrame(),
        info,
        tmp_path,
        "#D8261C",
        "#EFB017",
        "2-0",
        "Cup",
        "2026-01-01",
    )
    kept = {}
    monkeypatch.setattr(story, "save", lambda fig, name: kept.setdefault("fig", fig))
    situations = ("Open play", "Counter", "Corner", "Free kick", "Throw-in", "Penalty")
    side = {
        "xg_by_situation": {name: {"xG": 0.0} for name in situations},
        "set_pieces": {
            "set_piece_xg": 0.0,
            "set_piece_goals": 0,
            "set_piece_shots": 0,
            "corners": 0,
        },
    }
    extras = {
        "home": side,
        "away": side,
        "expected_points": {"home_win": 0.57, "draw": 0.20, "away_win": 0.23},
        "game_control": {"home": 80, "level": 5, "away": 15},
    }
    lines = ["Bournemouth deserved it.", "Bournemouth were the likelier winner."]
    story.takeaways(lines, extras, pd.DataFrame())
    fig = kept["fig"]
    parts = [p.get_window_extent() for p in fig.artists if type(p) is plt.Rectangle]
    labels = [t for t in fig.texts if t.get_text().endswith("%")]
    spans = {t.get_text(): t.get_window_extent() for t in labels}
    plt.close(fig)
    assert len(spans) == 5, "every part of 14% or more says its share"
    for text, box in spans.items():
        assert any(p.x0 <= box.x0 and box.x1 <= p.x1 and p.y0 <= box.y0 <= p.y1 for p in parts), (
            text
        )


def test_the_season_boards_tell_other_teams_from_a_side_in_grey(monkeypatch, tmp_path):
    """Every other team was a filled grey dot, and so were the matches of a side whose colour is grey."""
    from football_analysis.visuals import insight_visuals as iv

    info = {"home_id": 1, "away_id": 2, "home_name": "Celtic", "away_name": "Ferencvaros"}
    info |= {"home_color": "#0B8A4B", "away_color": "#9CA3AF", "score": "1-1"}
    vr_full.configure_match(info, tmp_path)
    drawn = []
    monkeypatch.setattr(vr_full, "save", lambda fig, name: drawn.append(fig))
    teams = ["Celtic", "Ferencvaros", "Lyon", "Roma", "Porto"]
    hist = pd.DataFrame({"team": teams, "field_tilt": range(5), "xG": range(5)})
    vr_full.season_board(hist, pd.DataFrame(), "field_tilt", "xG", iv.SEASON_TERRITORY, "x.png")
    dots = {
        c.get_label(): (len(c.get_offsets()), len(c.get_facecolor()))
        for ax in drawn[0].axes
        for c in ax.collections
    }
    plt.close(drawn[0])
    assert dots["Other teams"] == (3, 0), "hollow, and only the teams that did not play this match"
    assert dots["Ferencvaros"] == (1, 1)


def test_the_game_state_caption_gives_the_rule_the_board_uses():
    from football_analysis.visuals.visual_guide import guide

    assert "possession starts" in guide("22_game_state_splits.png")
