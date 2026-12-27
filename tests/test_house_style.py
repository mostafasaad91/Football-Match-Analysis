"""The report's templates keep to the writing rules, and print only what was measured.

``football_analysis.prose.house_style`` holds the rules. These tests hold the
templates to them twice: once over the source, so a branch no sample match
reaches is still read, and once over a finished article.
"""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from football_analysis.prose import house_style
from football_analysis.prose import report_narrative as rn
from football_analysis.prose import tactical_article as ta
from football_analysis.visuals import advanced_profiles
from football_analysis.visuals.visual_guide import GUIDES


# the rules themselves
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Tactical context — Bench adjustments: Once a goal alters the scoreline",
        "Next visual: the shot map",
        "That is not bad luck; it is a defence getting bodies in the way.",
        "The numbers describe a genuine contest rather than one side sitting on a lead.",
        "Their crossing says everything about the plan.",
        "City were happy to let them have the ball.",
        "They took the chances with composure.",
        "The full-back played a pivotal role.",
        "Newcastle had the ball — and nothing else.",
    ],
)
def test_a_machine_phrase_is_caught(text):
    assert house_style.tells(text)


@pytest.mark.parametrize(
    "text",
    [
        "Newcastle had 48% of the ball and took 12 shots worth 1.46 expected goals.",
        "Newcastle 1–2 Man City: A Mistake Settles It",
        "None of the 12 shots was on target, and 5 were blocked.",
        "Haaland did not score after the break.",
        "The winning goal came on 43': a mistake by Burn let Man City in, and Doku finished.",
    ],
)
def test_an_ordinary_sentence_is_left_alone(text):
    assert house_style.tells(text) == []


# the templates
# --------------------------------------------------------------------------


def _templates(tree):
    """Every string in the code that can be printed, with X where a value goes."""
    skip = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for line in body:  # docstrings
                if isinstance(line, ast.Expr) and isinstance(line.value, ast.Constant):
                    skip.add(id(line.value))
        if isinstance(node, ast.JoinedStr):
            skip.update(id(part) for part in node.values)
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts = (p.value if isinstance(p, ast.Constant) else "X" for p in node.values)
            yield node.lineno, "".join(parts)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in skip:
                yield node.lineno, node.value


def _broken(tree):
    return [(line, tell) for line, text in _templates(tree) for tell in house_style.tells(text)]


@pytest.mark.parametrize("module", [ta, rn], ids=["tactical_article", "report_narrative"])
def test_no_template_breaks_the_rules(module):
    found = _broken(ast.parse(Path(module.__file__).read_text(encoding="utf-8")))
    assert not found, found


def test_the_player_card_reading_keeps_to_the_rules():
    tree = ast.parse(Path(advanced_profiles.__file__).read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    found = _broken(functions["_profile_reading"])
    assert not found, found


def test_the_board_descriptions_keep_to_the_rules():
    found = [(str(entry)[:60], tell) for entry in GUIDES for tell in house_style.tells(entry[-1])]
    assert not found, found


def test_a_finished_article_keeps_to_the_rules(sample_package_dir, monkeypatch):
    from football_analysis.prose import match_article
    from football_analysis.visuals import cover_art

    out = sample_package_dir
    # Text only: neither may write a cover into the package.
    monkeypatch.setattr(cover_art, "build_cover_art", lambda *a, **k: None)
    monkeypatch.setattr(match_article, "_cover_image", lambda *a, **k: None)
    info = json.loads((out / "match_info.json").read_text(encoding="utf-8-sig"))
    article = ta.build_tactical_article(out, info, {})
    assert house_style.article_tells(article) == []


def test_a_name_with_an_apostrophe_still_has_a_card_reading(sample_package_dir, tmp_path):
    """The file name loses the punctuation: "Nico_O_Reilly.png" matched nobody,
    and Nico O'Reilly's card went without its reading."""
    from football_analysis.prose.match_editorial import reading

    # Nobody who played in the sample has one, so one of them is given it.
    for name in ("match_info.json", "events.csv", "players.csv"):
        text = (sample_package_dir / name).read_text(encoding="utf-8-sig")
        (tmp_path / name).write_text(text.replace("Declan Rice", "Declan O'Rice"), encoding="utf-8")
    cards = tmp_path / "player_profiles" / "England"
    for stem, name in (("Declan_O_Rice", "Declan O'Rice"), ("Marc_Guéhi", "Marc Guéhi")):
        text = reading(cards / f"{stem}.png", {})
        assert text.startswith(f"{name} played "), text
        assert house_style.tells(text) == []


# claims the match has to support
# --------------------------------------------------------------------------


def _unbroken(*rows):
    columns = ["minute", "second", "type", "outcome", "team_id", "is_pass"]
    events = pd.DataFrame(rows, columns=columns).assign(period_code="1h")
    return ta._Extras._unbroken(SimpleNamespace(events=events), events.iloc[-1], {"duration": 20.0})


def test_a_move_the_opponent_touched_is_not_counted_as_one_move():
    kept = [(10, 40, "Pass", "Successful", 1, True), (10, 50, "Pass", "Successful", 1, True)]
    goal = (10, 59, "Goal", "Successful", 1, False)
    assert _unbroken(*kept, goal)
    assert not _unbroken(*kept, (10, 55, "BallTouch", "Unsuccessful", 2, False), goal)
    assert not _unbroken(*kept, (10, 54, "Pass", "Unsuccessful", 1, True), goal)
    # A missed challenge does not touch the ball, and an earlier spell is not this move.
    assert _unbroken(*kept, (10, 55, "Challenge", "Unsuccessful", 2, False), goal)
    assert _unbroken((9, 0, "Pass", "Successful", 2, True), *kept, goal)


def test_the_pass_count_is_printed_only_for_an_unbroken_move():
    goal = {
        "minute": 16,
        "scorer": "Erling Haaland",
        "side": SimpleNamespace(name="Man City", key="away"),
        "own_goal": False,
        "category": "Open Play",
        "subtype": "",
        "xg": 0.39,
        "assist": "Josko Gvardiol",
        "penalty": False,
        "errors": [],
        "chain": {"sequence_type": "build_up", "passes": 17, "duration": 46.0},
    }
    assert "17-pass" in ta._goal_mechanism({**goal, "unbroken": True}, 0)
    assert (
        ta._goal_mechanism({**goal, "unbroken": False}, 0)
        == "Haaland scored for Man City from Gvardiol's pass"
    )


def test_a_player_taken_off_did_not_play_the_full_match():
    side = SimpleNamespace(
        name="Newcastle",
        players=[
            {"name": "Barnes", "role": "ML", "minutes": 88},
            {"name": "Hall", "role": "DL", "minutes": 102},
        ],
    )
    off = {"minute": 85, "player": "Barnes", "team": "Newcastle", "direction": "off"}
    facts = SimpleNamespace(substitutions=[off], cards=[])
    whole = ta._whole_match_players(facts, side)
    assert whole == {"Hall"}
    barnes, hall = (ta._player_paragraph(side, p, [], None, whole) for p in side.players)
    assert "88 minutes" in barnes and "full match" in hall


def test_the_two_sides_do_not_get_the_same_sentence():
    def options(share):
        return [f"just {share}% of their attempts reached midfield.", f"{share}% got the ball out."]

    used = set()
    first = ta._vary("Home", options(32), used)
    second = ta._vary("Home", options(33), used)
    assert first.replace("32", "") != second.replace("33", "")


@pytest.mark.parametrize(
    ("name", "expected"),
    [("RBL", "an RBL"), ("PSG", "a PSG"), ("Arsenal", "an Arsenal"), ("Man City", "a Man City")],
)
def test_the_article_before_a_club(name, expected):
    assert ta._a(name) == expected


def test_every_board_writer_runs_and_keeps_to_the_rules(sample_package_dir):
    """The report swallows a writer's error and prints the old text instead, so
    a writer that raises has to be caught here."""
    from football_analysis.metrics.match_facts import load_match

    facts = load_match(sample_package_dir)
    # The sample match has no player table and no possession funnel.
    no_data = {"player_sequence_leaders", "action_value", "possession_funnel"}
    for slug in rn.WRITERS:
        for side in facts.sides:
            for half in ("first", "second"):
                board = rn.Visual(Path(f"01_{slug}.png"), "01", slug, side, half, slug)
                text = " ".join(rn.paragraphs_for(board, facts))
                assert text or slug in no_data, slug
                assert not house_style.tells(text), (slug, house_style.tells(text))
                assert "nan" not in text.split(), slug


def test_box_entries_that_led_to_a_shot_are_a_count_of_entries(sample_package_dir):
    """The rate is per possession: "60% of those entries" was printed for 11."""
    from football_analysis.metrics.match_facts import load_match

    facts = load_match(sample_package_dir)
    side = facts.sides[0]
    for slug in ("box_entries", "zone14"):
        board = rn.Visual(Path(f"01_{slug}.png"), "01", slug, side, None, slug)
        text = rn.paragraphs_for(board, facts)[0]
        assert f"{side.box_entries_to_shot} of those entries led to a shot" in text


def test_no_sentence_is_printed_twice_in_the_sample_article(sample_package_dir):
    """The two sides' figures were explained in the same words, one section apart."""
    import re

    info = json.loads((sample_package_dir / "match_info.json").read_text(encoding="utf-8"))
    article = ta.build_tactical_article(sample_package_dir, info, {})
    prose = " ".join(p for s in article.sections for p in s.paragraphs)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", prose) if len(s) > 40]
    assert not {s for s in sentences if sentences.count(s) > 1}
