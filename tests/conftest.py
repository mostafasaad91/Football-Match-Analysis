"""Keep one test's fixture out of the next one's numbers.

``visual_redesign_full.configure_match`` writes eleven module-level constants —
the two team ids, their names, their colours, the output directory, the match
key and the score — and ``visual_redesign_preview`` keeps a parallel set of
twelve. Nothing puts either back, so a test that renders a package leaves both
renderers pointing at that match.

The damage is not obvious, because the module that reads them reads *half* its
state from somewhere else. ``visual_redesign_preview.load_data`` opens the
sample match from a DATA_DIR fixed at import time, and then builds its ``info``
from whatever HOME_ID and AWAY_ID happen to be now. Point those at Arsenal and
it computes France vs England's events under Arsenal's ids: no event matches
either side, every frame comes back empty, and the failure surfaces three
functions later as ``KeyError: 'transition_shots'``.

A full run reported three failures that each passed on their own — Arsenal's
#EF0107 turning up where #2F5BFF was expected, and two half-by-half tests
raising that KeyError. Same code, same data, a different answer depending on
collection order, which makes a green suite mean less than it should.

The baseline is taken once, at session start, before any test has run. Saving
per-test would capture whatever the previous test left behind and restore the
pollution rather than the truth.
"""

import importlib
import os

import pytest

_STATEFUL_MODULES = (
    "football_analysis.visuals.visual_redesign_full",
    "football_analysis.visuals.visual_redesign_preview",
)


def _module_constants(module) -> dict:
    return {
        name: getattr(module, name)
        for name in dir(module)
        if name.isupper() and not name.startswith("_")
    }


@pytest.fixture(scope="session")
def _pristine_renderer_state():
    """Every module constant as it was before the first test ran.

    Captured wholesale rather than from a list of the ones configure_match is
    known to touch. Two attempts at that list missed something — the first left
    the preview module's parallel copy behind, the second still missed
    COMPARE_DIR — and each miss looked exactly like no fix at all.
    """
    baseline = []
    for name in _STATEFUL_MODULES:
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        baseline.append((module, _module_constants(module)))
    return baseline


@pytest.fixture(autouse=True)
def _restore_renderer_globals(_pristine_renderer_state):
    """Hand every test the renderers in the state the session started in."""

    def restore():
        for module, values in _pristine_renderer_state:
            for name, value in values.items():
                setattr(module, name, value)

    restore()
    try:
        yield
    finally:
        restore()


# --------------------------------------------------------------------------
# finding a fixture after the shelving
# --------------------------------------------------------------------------
#
# Matches used to sit directly in output/. They are now filed under their
# competition, season and round, so every test that opened
# ``output/PSG_vs_Aston_Villa_2-1`` broke at once — and the failure was a
# FileNotFoundError several frames deep rather than a missing fixture.
#
# Tests ask for a match by folder name and this finds it wherever it is
# shelved, so moving a fixture again costs nothing.

from pathlib import Path as _Path

_OUTPUT = _Path(__file__).resolve().parent.parent / "output"
_FOUND: dict = {}


def match_dir(name: str) -> _Path:
    """The folder holding one parsed match.

    Always a path, never None: a caller that has not found its fixture writes
    ``if not (out / "match_info.json").exists(): pytest.skip(...)``, and a None
    there raises a TypeError instead of skipping. The unshelved location is
    returned when nothing is on disk, so the skip reads the way it should.
    """
    if name in _FOUND:
        return _FOUND[name]

    direct = _OUTPUT / name
    found = direct if (direct / "match_info.json").exists() else None
    if found is None:
        for candidate in sorted(_OUTPUT.rglob(f"{name}/match_info.json")):
            # The light-theme package is a rendering of the same match, not a
            # second match: its frames live one level up.
            if candidate.parent.name == "light":
                continue
            # Dot-prefixed folders are transactional_package's staging and
            # rollback trees. A render running while the suite collects leaves
            # one on disk, and pointing a test at it means reading a package
            # that is being written or is about to be renamed away.
            if any(part.startswith(".") for part in candidate.parent.relative_to(_OUTPUT).parts):
                continue
            found = candidate.parent
            break

    _FOUND[name] = found or direct
    return _FOUND[name]


@pytest.fixture(scope="session")
def find_match():
    """Session fixture wrapping :func:`match_dir` for tests that want it."""
    return match_dir


# --------------------------------------------------------------------------
# a committed stand-in for the rendered packages
# --------------------------------------------------------------------------
#
# CI has no output/, so every test that opens a rendered package used to skip
# there -- about 240 of them -- and a green CI said nothing about the article,
# the verdicts or the scenarios. The sample match is committed, so a package
# can be built from it: the same frames the pipeline writes, plus the article.
# Boards are not drawn (minutes of matplotlib), so tests that read a PNG or
# the board text stay match-specific skips.
#
# ``match_dir_or_sample`` is for tests whose assertions hold for any match
# (they re-derive the claim from the frames). A test that asserts something
# about a named fixture -- "Arsenal 3-0", Hull's own goal -- keeps
# ``match_dir`` and skips when that match is not on disk.

import atexit as _atexit
import json as _json
import shutil as _shutil
import tempfile as _tempfile

_SAMPLE_SRC = _Path(__file__).resolve().parent.parent / "sample_data" / "France_vs_England_4-6"
_SAMPLE_INFO = {
    "home_id": 341,
    "away_id": 345,
    "home_name": "France",
    "away_name": "England",
    "score": "4 : 6",
    "venue": "",
    "date": "2026-01-01",
}
_SAMPLE: dict = {}


def sample_package() -> _Path | None:
    """A package built once per session from the committed sample match.

    Built lazily so a run that never needs it pays nothing, in a temp folder
    removed at exit. None when the sample itself is missing.
    """
    if "dir" in _SAMPLE:
        return _SAMPLE["dir"]
    _SAMPLE["dir"] = None
    if not (_SAMPLE_SRC / "events.csv").exists():
        return None

    import pandas as pd

    from football_analysis.metrics.expected_threat import rescore
    from football_analysis.metrics.match_metrics import advanced_metrics_frames
    from football_analysis.prose.match_article import build_match_article

    out = _Path(_tempfile.mkdtemp(prefix="fma_sample_package_")) / "France_vs_England_4-6"
    out.mkdir()
    _atexit.register(_shutil.rmtree, out.parent, True)

    events = rescore(
        pd.read_csv(_SAMPLE_SRC / "events.csv", encoding="utf-8-sig", low_memory=False)
    )
    players = pd.read_csv(_SAMPLE_SRC / "players.csv", encoding="utf-8-sig")
    from football_analysis.visuals import visual_redesign_full as full

    # The committed xg.csv predates the placement-aware counts; the pipeline
    # recomputes them from the events before writing, so the package does too.
    xg = full.shot_counts_from_events(
        events, pd.read_csv(_SAMPLE_SRC / "xg.csv", encoding="utf-8-sig"), _SAMPLE_INFO
    )
    team_metrics, player_metrics = advanced_metrics_frames(events, _SAMPLE_INFO)

    (out / "match_info.json").write_text(_json.dumps(_SAMPLE_INFO), encoding="utf-8")
    for name, frame in (
        ("events.csv", events),
        ("players.csv", players),
        ("xg.csv", xg),
        ("team_advanced_metrics.csv", team_metrics),
        ("player_sequence_metrics.csv", player_metrics),
    ):
        frame.to_csv(out / name, index=False, encoding="utf-8-sig")
    # Needs the frames above on disk. Never raises; a missing article just
    # leaves the tests that read it to skip.
    build_match_article(events, xg, team_metrics, player_metrics, _SAMPLE_INFO, out, players)
    _SAMPLE["dir"] = out
    return out


def match_dir_or_sample(name: str) -> _Path:
    """The named package when it is on disk, otherwise the sample package.

    Like :func:`match_dir` it always returns a path, so the caller's own
    ``match_info.json`` check still skips when nothing could be built.
    """
    found = match_dir(name)
    if (found / "match_info.json").exists() or _SAMPLE.get("off"):
        return found
    return sample_package() or found


@pytest.fixture(scope="session")
def sample_package_dir():
    """Session fixture wrapping :func:`sample_package`; skips if unavailable."""
    path = sample_package()
    if path is None:
        pytest.skip("the committed sample match is missing")
    return path


# Tests that read the sample package and fail on it for a reason in the sample,
# not in the code: they assert about boards that are not drawn, about a named
# match's own wording, or they hit the sample's placement-less export. They
# keep skipping unless the named match is on disk. Each entry is
# "module::function"; parametrised cases share one entry.
_NEEDS_THE_NAMED_MATCH = {
    # asserts what the statistics board prints / board_text.json
    "test_aggregate::test_the_plain_counts_agree_with_the_statistics_page",
    "test_match_article::test_it_argues_in_sections_rather_than_walking_the_visuals",
    "test_match_article::test_it_shows_five_radars_a_side",
    "test_match_article::test_every_section_earns_its_place",
    "test_match_article::test_the_pull_quotes_repeat_numbers_that_are_in_the_frames",
    "test_match_article::test_no_finding_is_recycled_between_matches",
    "test_match_article::test_the_docx_is_built_for_pasting_into_an_editor",
    # a named match's scoreline, competition shelf or verdict
    "test_article_numbers::test_the_scoreline_in_the_standfirst_is_the_scoreline",
    "test_cover_card::test_the_competition_line_is_read_not_typed",
    "test_cover_card::test_the_cover_page_carries_the_figures_and_no_verdict",
    "test_match_verdict::test_villa_is_the_case_this_exists_for",
    "test_match_verdict::test_the_article_and_the_report_reach_the_same_verdict",
    "test_pdf_cover::test_the_lead_ranks_on_the_relative_gap",
    "test_pdf_cover::test_the_thesis_wraps_instead_of_touching_both_margins",
    # the sample export carries no shot placement (goal_mouth_y / goal_mouth_z)
    "test_post_shot_xg::test_the_radar_and_the_team_card_agree",
    "test_post_shot_xg::test_an_old_export_still_produces_a_consistent_package",
    "test_post_shot_xg::test_the_correction_leaves_an_export_without_placement_alone",
    # read the rendered shot-volume card / plural scan of the full render
    "test_prose_quality::test_the_shot_volume_card_agrees_with_the_counts",
    "test_prose_quality::test_no_count_of_one_is_printed_as_a_plural",
    "test_scenarios::test_no_count_of_one_is_printed_as_a_plural_in_any_shape",
    # expectations about the named match's xG story
    "test_report_claims::test_the_xg_curve_names_the_side_that_created_more",
    "test_report_claims::test_the_shot_volume_card_never_says_two_numbers_are_equal",
    "test_report_claims::test_chance_quality_names_the_side_with_the_better_xg_per_shot",
    "test_report_claims::test_the_overview_names_the_territory_and_the_xg_sides_correctly",
    "test_report_claims::test_the_contradiction_is_only_claimed_when_there_is_one",
}


@pytest.fixture(autouse=True)
def _sample_fallback_scope(request):
    """Switch the sample fallback off for the tests listed above."""
    key = f"{request.node.module.__name__}::{request.node.originalname}"
    _SAMPLE["off"] = key in _NEEDS_THE_NAMED_MATCH
    yield
    _SAMPLE["off"] = False


# --------------------------------------------------------------------------
# skip budget
# --------------------------------------------------------------------------
#
# 242 tests skipped in CI for as long as nobody counted them, because they
# needed renders only a developer machine has. A skip is a test that did not
# run, so the count may fall but not rise: raise SKIP_CEILING only on purpose,
# in a commit that says why. Checked on the full fast run only -- a developer
# running one file, or a run with -k/-m selection, skips for its own reasons.

SKIP_CEILING = int(os.environ.get("FMA_SKIP_CEILING", 87))
_FULL_RUN_MIN_TESTS = int(os.environ.get("FMA_SKIP_BUDGET_MIN_TESTS", 800))


def pytest_sessionfinish(session, exitstatus):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None or session.config.getoption("collectonly", False):
        return
    skipped = len(reporter.stats.get("skipped", []))
    ran = sum(len(reporter.stats.get(k, [])) for k in ("passed", "failed", "skipped"))
    if ran < _FULL_RUN_MIN_TESTS:
        return
    if skipped > SKIP_CEILING:
        reporter.write_line(
            f"SKIP BUDGET EXCEEDED: {skipped} tests skipped, ceiling is {SKIP_CEILING}. "
            "Find out why they skip (pytest -rs); raise SKIP_CEILING in tests/conftest.py "
            "only if that is intended.",
            red=True,
        )
        if session.exitstatus == 0:
            session.exitstatus = 1
