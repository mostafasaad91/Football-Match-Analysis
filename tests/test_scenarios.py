"""Every match shape the prose can meet, not only the two that are rendered.

The rest of the suite reads the two fixtures in `output/`. Both are home wins,
both were settled without the lead changing hands, neither finished level on
anything, and in both the home side's name is one word. So a large part of the
generated prose has never executed: the level branches, the draw branches, the
away-win branches, the lead-change branch, the goalless branch.

That is exactly where the defects lived. "Man City shot more often, 9 to 12"
survived because the home side happened to shoot fewer; the team matcher's slug
bug was invisible for a one-word away side. A branch nobody has run is a branch
nobody has checked.

These fixtures are derived from a real match by transformation, so the frames
stay internally consistent, and every prose writer is run over every board for
each of them. The assertions are the ones that hold for any match: no crash, no
placeholder, no filler, no sentence that claims a difference over a tie.
"""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from conftest import match_dir, match_dir_or_sample
from football_analysis.prose.match_article import build_article
from football_analysis.reports.tactical_pdf_report import (
    _section_copy,
    build_context,
    visual_data_read,
    visual_explanation,
    visual_implication,
)

ROOT = Path(__file__).resolve().parent.parent
BASE = "Arsenal_vs_Man_City_3-0"

WRITERS = (visual_explanation, visual_implication, visual_data_read)

# Strings that mean the generator gave up or leaked its own plumbing.
FILLER = (
    "The deeper reading is the causal chain behind the pattern",
    "Translate the pattern into a coachable behaviour",
    "The numerical layer should confirm the visual pattern",
)
# Whole words only: "nan" hides inside "dominance" and "inf" inside
# "reinforced". "None" is a real English word — "None of that is the striker's
# doing" is correct prose — so it counts as a leak only mid-sentence, where a
# repr would land and the pronoun would not.
LEAK = re.compile(r"\b(nan|NaN|inf)\b|(?<![.!?:]\s)\bNone\b|[{}]|\s\|\s|No qualifying player")


def _leaks(text: str) -> list[str]:
    return [m.group(0) for m in LEAK.finditer(text)]


def _base():
    out = match_dir_or_sample(BASE)
    if not (out / "match_info.json").exists():
        pytest.skip(f"{BASE} has not been rendered")
    return (
        pd.read_csv(out / "events.csv"),
        pd.read_csv(out / "xg.csv"),
        pd.read_csv(out / "team_advanced_metrics.csv"),
        pd.read_csv(out / "player_sequence_metrics.csv"),
        json.loads((out / "match_info.json").read_text(encoding="utf-8")),
        out,
    )


def _boards(out: Path) -> list[Path]:
    """Board paths only — the writers read the filename, not the pixels."""
    return sorted(out.glob("[0-9]*.png"))


# --------------------------------------------------------------------------
# the shapes
# --------------------------------------------------------------------------


def _rename(events, xg, team_metrics, player_metrics, info, home, away):
    """Give the two sides different names, keeping every id intact."""
    old_home, old_away = str(info["home_name"]), str(info["away_name"])
    mapping = {old_home: home, old_away: away}
    xg, team_metrics, player_metrics = xg.copy(), team_metrics.copy(), player_metrics.copy()
    for frame in (xg, team_metrics, player_metrics):
        if "team" in frame:
            frame["team"] = frame["team"].map(lambda v: mapping.get(str(v), v))
    info = dict(info, home_name=home, away_name=away)
    return events, xg, team_metrics, player_metrics, info


def _goalless(events, xg, team_metrics, player_metrics, info):
    """Nobody scored: the score-state and first-goal branches have nothing."""
    events = events.copy()
    events["is_goal"] = False
    xg = xg.copy()
    xg["goals"] = 0
    return events, xg, team_metrics, player_metrics, info


def _level(events, xg, team_metrics, player_metrics, info):
    """Both sides equal on everything the prose compares."""
    xg = xg.copy()
    for column in xg.select_dtypes("number").columns:
        xg[column] = xg[column].mean()
    team_metrics = team_metrics.copy()
    for column in team_metrics.select_dtypes("number").columns:
        if column.endswith("_id"):
            continue
        team_metrics[column] = team_metrics[column].mean()
    events = events.copy()
    events["is_goal"] = False
    xg["goals"] = 1
    # One goal each, so the match is a draw that was level throughout.
    goals = events.index[:2]
    events.loc[goals, "is_goal"] = True
    ids = [int(info["home_id"]), int(info["away_id"])]
    for position, index in enumerate(goals):
        events.loc[index, "team_id"] = ids[position]
    return events, xg, team_metrics, player_metrics, info


def _away_win(events, xg, team_metrics, player_metrics, info):
    """The away side wins — the mirror of every rendered fixture."""
    xg = xg.copy()
    home_name = str(info["home_name"])
    is_home = xg["team"].astype(str).eq(home_name)
    xg.loc[is_home, "goals"] = 0
    xg.loc[~is_home, "goals"] = 2
    events = events.copy()
    events["is_goal"] = False
    away_id = int(info["away_id"])
    away_rows = events.index[events["team_id"].eq(away_id)][:2]
    events.loc[away_rows, "is_goal"] = True
    return events, xg, team_metrics, player_metrics, info


def _lead_changed(events, xg, team_metrics, player_metrics, info):
    """Away scores first, home turns it round: the lead changes hands."""
    xg = xg.copy()
    home_name = str(info["home_name"])
    is_home = xg["team"].astype(str).eq(home_name)
    xg.loc[is_home, "goals"] = 2
    xg.loc[~is_home, "goals"] = 1
    events = events.copy()
    events["is_goal"] = False
    home_id, away_id = int(info["home_id"]), int(info["away_id"])
    away_first = events.index[events["team_id"].eq(away_id)][0]
    home_later = [i for i in events.index[events["team_id"].eq(home_id)] if i > away_first][:2]
    events.loc[[away_first, *home_later], "is_goal"] = True
    return events, xg, team_metrics, player_metrics, info


def _without_optional_columns(events, xg, team_metrics, player_metrics, info):
    """A thinner export: the optional metrics simply are not there."""
    drop = [
        "ppda",
        "rest_defence_dangerous_counters",
        "counterpress_success_rate",
        "transition_goals",
        "deep_completions",
        "build_up_success_rate",
    ]
    team_metrics = team_metrics.drop(
        columns=[c for c in drop if c in team_metrics], errors="ignore"
    )
    return events, xg, team_metrics, player_metrics, info


def _unnamed_scorers(events, xg, team_metrics, player_metrics, info):
    """The goals are there; the scorer column is not filled in.

    This is what a provider gives for an own goal it has not attributed, and
    what a partial parse gives for everything. It used to print "scored through
    nan" and, in the xG-flow chart, raise IndexError on "".split()[-1].
    """
    events = events.copy()
    goals = events.index[events["is_goal"].astype(str).str.lower().eq("true")]
    events.loc[goals, "player"] = None
    return events, xg, team_metrics, player_metrics, info


def _no_shots_for_one_side(events, xg, team_metrics, player_metrics, info):
    """One side did not attempt a shot: every per-shot rate divides by zero."""
    xg = xg.copy()
    away = ~xg["team"].astype(str).eq(str(info["home_name"]))
    for column in ("shots", "on_target", "goals", "big_chances", "xG", "xGoT", "xG_per_shot"):
        if column in xg:
            xg.loc[away, column] = 0
    return events, xg, team_metrics, player_metrics, info


def _empty_player_metrics(events, xg, team_metrics, player_metrics, info):
    """No player frame at all — the player sections have nothing to rank."""
    return events, xg, team_metrics, player_metrics.iloc[0:0], info


def _blank_cells(events, xg, team_metrics, player_metrics, info):
    """Optional columns present but empty, which is not the same as absent."""
    team_metrics = team_metrics.copy()
    for column in (
        "rest_defence_dangerous_counters",
        "counterpress_success_rate",
        "deep_completions",
        "transition_goals",
    ):
        if column in team_metrics:
            team_metrics[column] = pd.NA
    return events, xg, team_metrics, player_metrics, info


def _high_scoring(events, xg, team_metrics, player_metrics, info):
    """A scoreline far above the chances, which the finishing cards must name."""
    xg = xg.copy()
    home = xg["team"].astype(str).eq(str(info["home_name"]))
    xg.loc[home, "goals"] = 6
    xg.loc[~home, "goals"] = 4
    events = events.copy()
    events["is_goal"] = False
    for team_id, count in ((int(info["home_id"]), 6), (int(info["away_id"]), 4)):
        rows = events.index[events["team_id"].eq(team_id)][:count]
        events.loc[rows, "is_goal"] = True
    return events, xg, team_metrics, player_metrics, info


SHAPES = {
    "as_rendered": lambda *a: a,
    "unnamed_scorers": _unnamed_scorers,
    "no_shots_one_side": _no_shots_for_one_side,
    "empty_player_metrics": _empty_player_metrics,
    "blank_cells": _blank_cells,
    "high_scoring": _high_scoring,
    "two_word_home": lambda e, x, t, p, i: _rename(e, x, t, p, i, "Real Sociedad", "Leeds"),
    "one_word_both": lambda e, x, t, p, i: _rename(e, x, t, p, i, "Porto", "Ajax"),
    "goalless": _goalless,
    "level_everything": _level,
    "away_win": _away_win,
    "lead_changed_hands": _lead_changed,
    "thin_export": _without_optional_columns,
}


def _shaped(name):
    events, xg, team_metrics, player_metrics, info, out = _base()
    events, xg, team_metrics, player_metrics, info = SHAPES[name](
        events, xg, team_metrics, player_metrics, info
    )
    return events, xg, team_metrics, player_metrics, info, out


# --------------------------------------------------------------------------
# what must hold for any of them
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_report_writes_every_board_without_filler_or_leaks(shape):
    events, xg, team_metrics, player_metrics, info, out = _shaped(shape)
    context = build_context(events, xg, team_metrics, player_metrics, info)
    boards = _boards(out)
    if shape in ("two_word_home", "one_word_both"):
        # The renamed sides own no files, so team-specific boards cannot be
        # attributed. Only the whole-match boards are meaningful here.
        boards = [b for b in boards if b.stem[-1].isdigit() or "_" not in b.stem]

    for board in boards:
        for write in WRITERS:
            text = write(board, context)
            assert text and text.strip(), (shape, board.name, write.__name__)
            for filler in FILLER:
                assert filler not in text, (shape, board.name, write.__name__)
            found = _leaks(text)
            assert not found, (shape, board.name, write.__name__, found, text[:160])


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_section_copy_survives_every_shape(shape):
    events, xg, team_metrics, player_metrics, info, _ = _shaped(shape)
    context = build_context(events, xg, team_metrics, player_metrics, info)
    copy = _section_copy(context)
    assert copy, shape
    for section in copy.values():
        for heading, text in section["performance"] + section["data"]:
            assert heading and text, (shape, heading)
            found = _leaks(text)
            assert not found, (shape, heading, found, text[:160])
        assert section["implication"].strip(), shape


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_article_is_written_for_every_shape(shape):
    events, xg, team_metrics, player_metrics, info, out = _shaped(shape)
    article = build_article(events, xg, team_metrics, player_metrics, info, out)
    assert article.sections, shape
    assert article.title.strip() and article.standfirst.strip(), shape
    prose = " ".join(p for s in article.sections for p in s.paragraphs)
    found = _leaks(prose)
    assert not found, (shape, found)
    assert "in minute 0" not in prose, shape


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_no_goal_is_timed_as_minute_zero_in_any_shape(shape):
    events, xg, team_metrics, player_metrics, info, out = _shaped(shape)
    context = build_context(events, xg, team_metrics, player_metrics, info)
    text = " ".join(write(b, context) for b in _boards(out) for write in WRITERS)
    for section in _section_copy(context).values():
        text += " " + " ".join(t for _, t in section["performance"] + section["data"])
    assert "minute 0" not in text, shape
    assert not re.search(r"\b0'", text), shape


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_no_count_of_one_is_printed_as_a_plural_in_any_shape(shape):
    events, xg, team_metrics, player_metrics, info, out = _shaped(shape)
    context = build_context(events, xg, team_metrics, player_metrics, info)
    texts = [write(b, context) for b in _boards(out) for write in WRITERS]
    for section in _section_copy(context).values():
        texts += [t for _, t in section["performance"] + section["data"]]
    offenders = []
    for text in texts:
        for found in re.finditer(r"(?<![\d—–-]\s)(?<![\d.—–-])\b1 (\w+?)(s|es)\b", text):
            if not found.group(0).endswith(("ss", "ess")):
                offenders.append(found.group(0))
    assert not offenders, (shape, sorted(set(offenders)))


def test_a_level_match_is_never_described_as_having_a_leader():
    """Every comparison in a match where both sides are identical."""
    events, xg, team_metrics, player_metrics, info, out = _shaped("level_everything")
    context = build_context(events, xg, team_metrics, player_metrics, info)
    text = " ".join(write(b, context) for b in _boards(out) for write in WRITERS)
    for section in _section_copy(context).values():
        text += " " + " ".join(t for _, t in section["performance"] + section["data"])
    for claim in (
        "shot more often",
        "The same asymmetry",
        "And it was paid for",
        "stronger field tilt",
        "'s curve finished above",
    ):
        assert claim not in text, (claim, "claimed in a match where the sides are equal")


def test_a_goalless_match_does_not_describe_an_opening_goal():
    events, xg, team_metrics, player_metrics, info, out = _shaped("goalless")
    context = build_context(events, xg, team_metrics, player_metrics, info)
    text = " ".join(write(b, context) for b in _boards(out) for write in WRITERS)
    for section in _section_copy(context).values():
        text += " " + " ".join(t for _, t in section["performance"] + section["data"])
    assert "The first goal arrived" not in text
    assert "The opening goal" not in text
    assert "scored first" not in text


@pytest.mark.parametrize(
    "home, away, filename, owner",
    [
        # One side's name inside the other's — a derby the matcher used to give
        # entirely to whichever side was listed at home.
        ("Milan", "Inter Milan", "03_shot_map_inter_milan.png", "Inter Milan"),
        ("Inter Milan", "Milan", "03_shot_map_milan.png", "Milan"),
        ("United", "Manchester United", "03_shot_map_manchester_united.png", "Manchester United"),
        # A name that sits inside the board's own vocabulary. "cross" is a
        # substring of "crosses", so a side called Cross claimed every
        # crossing board in the report.
        ("Cross", "Arsenal", "18_crosses_arsenal.png", "Arsenal"),
        ("Zone", "Arsenal", "12_zone14_arsenal.png", "Arsenal"),
        ("Arsenal", "Man City", "03_shot_map_man_city.png", "Man City"),
        ("Arsenal", "Man City", "06a_pass_network_man_city_1h.png", "Man City"),
        ("Arsenal", "Man City", "05b_pass_network_arsenal_2h.png", "Arsenal"),
    ],
)
def test_a_board_is_attributed_to_the_side_whose_name_ends_it(home, away, filename, owner):
    from football_analysis.reports.tactical_pdf_report import _visual_team

    team, side = _visual_team(Path(filename), {"home": home, "away": away})
    assert team == owner, (filename, home, away, team)
    assert side == ("home" if owner == home else "away")


@pytest.mark.parametrize(
    "home, away, filename, owner",
    [
        ("Milan", "Inter Milan", "03_shot_map_inter_milan.png", "Inter Milan"),
        ("Cross", "Arsenal", "18_crosses_arsenal.png", "Arsenal"),
        ("Arsenal", "Man City", "07_xt_map_arsenal.png", "Arsenal"),
        ("Arsenal", "Man City", "06a_pass_network_man_city_1h.png", "Man City"),
    ],
)
def test_the_article_caption_names_the_same_side(home, away, filename, owner):
    """The caption builder had its own copy of the substring match."""
    from football_analysis.prose.match_article import _caption

    # The caption does not always lead with the name — "Where Arsenal's
    # possession added threat" — so check that the chosen side is named, and
    # that the other one is not. The second half only means anything when
    # neither name contains the other: "Milan" is inside "Inter Milan".
    caption = _caption(Path(filename), home, away)
    other = away if owner == home else home
    assert owner in caption, (filename, caption, owner)
    if owner not in other and other not in owner:
        assert other not in caption, (filename, caption)


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["unnamed_scorers", "no_shots_one_side", "goalless"])
def test_the_whole_package_builds_for_a_hostile_fixture(shape, tmp_path, capsys):
    """Everything above tests the prose. This tests the charts too.

    A paragraph that cannot name a scorer is a bad sentence; a chart that
    cannot label one used to raise IndexError and take the run down. Only
    generating the package proves the difference.
    """
    import shutil

    events, xg, team_metrics, player_metrics, info, out = _shaped(shape)
    players = pd.read_csv(out / "players.csv")
    from football_analysis.pipeline.match_sanity import check_goals_match_the_score
    from football_analysis.visuals.visual_redesign_full import generate_match_package

    target = tmp_path / shape
    target.mkdir(parents=True, exist_ok=True)
    try:
        generate_match_package(events, players, xg, team_metrics, player_metrics, info, target)
        assert len(list(target.glob("*.png"))) > 40, shape
        # The article and its two documents are part of a package again; a
        # fixture that breaks one of them must not pass on its boards alone.
        assert (target / "full_visual_redesign_real_data.pdf").stat().st_size > 0, shape
        # Clearing one side's row in xg.csv leaves its goals in the events, and
        # an article is refused for a match whose own files disagree. A base
        # match in which that side did not score has nothing to disagree about.
        refused = bool(check_goals_match_the_score(events, xg, info))
        for name in ("match_article.md", "match_article.docx"):
            size = (target / name).stat().st_size if (target / name).exists() else 0
            assert (size == 0) == refused, (shape, name)
        # The board-by-board report stands in for an article PDF that failed.
        assert ("article PDF missing" in capsys.readouterr().out) == refused, shape
    finally:
        shutil.rmtree(target, ignore_errors=True)


def test_an_away_win_is_named_as_an_away_win():
    events, xg, team_metrics, player_metrics, info, out = _shaped("away_win")
    context = build_context(events, xg, team_metrics, player_metrics, info)
    assert context["winner"] == str(info["away_name"]), context["winner"]
    text = " ".join(write(b, context) for b in _boards(out) for write in WRITERS)
    # The loser must not be described as protecting a lead.
    assert f"{info['home_name']} protected a lead" not in text
