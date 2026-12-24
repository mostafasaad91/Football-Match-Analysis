"""Can a package built by older code, or missing a file, be told from a good one."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from football_analysis import paths
from football_analysis.metrics import build_id
from football_analysis.metrics.facts import events_record
from football_analysis.pipeline import package_io
from football_analysis.verify import structural
from scripts import record_removed, verify_package, verify_structural


@pytest.fixture
def tree(tmp_path) -> tuple[Path, Path]:
    """A small copy of the package and models that a test may edit."""
    package, models = tmp_path / "football_analysis", tmp_path / "models"
    for name in (
        "metrics/vaep.py",
        "xg/psxg_model.py",
        "visuals/typography.py",
        "verify/structural.py",
    ):
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(build_id.PACKAGE / name, package / name)
    models.mkdir()
    shutil.copy(paths.MODELS_DIR / "psxg_model.json", models)
    return package, models


def _changed(tree, before: dict) -> set[str]:
    build_id.build_id.cache_clear()
    after = build_id.build_id(*tree)
    return {part for part in before if before[part] != after[part]}


def test_an_edited_metric_or_model_changes_its_own_part(tree):
    before = build_id.build_id(*tree)
    source = tree[0] / "metrics" / "vaep.py"
    source.write_text(source.read_text(encoding="utf-8") + "\nEXTRA = 1\n", encoding="utf-8")
    assert _changed(tree, before) == {"metrics"}
    # A refit keeps the model's name, which is all the old stamp recorded.
    model = tree[1] / "psxg_model.json"
    model.write_text(model.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert _changed(tree, before) == {"metrics", "models"}


def test_layout_comments_line_endings_and_the_checks_change_nothing(tree):
    before = build_id.build_id(*tree)
    source = tree[0] / "metrics" / "vaep.py"
    text = "# a comment\n" + source.read_text(encoding="utf-8")
    source.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    checks = tree[0] / "verify" / "structural.py"
    checks.write_text(checks.read_text(encoding="utf-8") + "\nEXTRA = 1\n", encoding="utf-8")
    assert _changed(tree, before) == set()


def _package(root: Path, build: dict | None) -> Path:
    folder = root / "League" / "A_vs_B_1-0"
    folder.mkdir(parents=True)
    pd.DataFrame({"event_id": [1]}).to_csv(folder / "events.csv", index=False)
    (folder / "match_info.json").write_text("{}", encoding="utf-8")
    (folder / "match_article.md").write_text("# T\n", encoding="utf-8")
    for name in ("21_xt_flow.png", "report.docx"):
        (folder / name).write_bytes(b"x")
    package_io.write_manifest(folder, {})
    meta = {"build": build} if build else {}
    (folder / "facts.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
    return folder


def test_a_package_is_stale_until_it_carries_this_code_and_these_models(tmp_path):
    now = build_id.build_id()
    assert structural.stale_parts(_package(tmp_path / "now", now)) == []
    refit = {**now, "models": "0" * 16}
    assert structural.stale_parts(_package(tmp_path / "refit", refit)) == ["models"]
    assert structural.stale_parts(_package(tmp_path / "old", None)) == list(now)


def test_a_recorded_removal_is_accepted_and_any_other_missing_file_fails(tmp_path):
    folder = _package(tmp_path / "out", None)
    (folder / "report.docx").unlink()
    record = tmp_path / "removed.json"
    record.write_text(json.dumps(record_removed.build_record(tmp_path / "out")), encoding="utf-8")
    removed = structural.load_removed(record)[folder.resolve()]
    assert structural.file_problems(folder, removed) == []
    assert [p.artefact for p in structural.file_problems(folder)] == ["report.docx"]

    (folder / "21_xt_flow.png").unlink()
    status, found = verify_structural.check(folder, removed)
    assert status == "INCOMPLETE"
    assert [p.artefact for p in found if p.code == "file_missing"] == ["21_xt_flow.png"]


def test_the_removal_record_never_covers_data_or_the_article(tmp_path):
    folder = _package(tmp_path, None)
    (folder / "events.csv").unlink()
    (folder / "match_article.md").unlink()
    assert record_removed.build_record(tmp_path)["removed"] == {}
    assert {p.artefact for p in structural.file_problems(folder)} == {
        "events.csv",
        "match_article.md",
    }


def test_a_data_file_edited_after_the_build_is_reported(tmp_path):
    folder = _package(tmp_path, None)
    pd.DataFrame({"event_id": [1], "xG": [0.9]}).to_csv(folder / "events.csv", index=False)
    assert [p.code for p in structural.file_problems(folder)] == ["inputs_changed"]


def test_the_manifest_leaves_a_staging_folder_out(tmp_path):
    folder = _package(tmp_path, None)
    (folder / ".light.stage-x").mkdir()
    (folder / ".light.stage-x" / "xg.csv").write_text("a\n", encoding="utf-8")
    package_io.write_manifest(folder, {})
    manifest = json.loads((folder / "package_manifest.json").read_text(encoding="utf-8"))
    assert not [name for name in manifest["outputs"] if name.startswith(".")]


def test_a_figure_is_matched_as_a_whole_number():
    assert verify_package._quotes("a PPDA of 5.4, the lowest", "5.4")
    assert verify_package._quotes("It ended at 5.4.", "5.4")
    assert not verify_package._quotes("a PPDA of 15.4", "5.4")
    assert not verify_package._quotes("a PPDA of 5.43", "5.4")


def _render(output_dir, events, match_info):
    (Path(output_dir) / "01_board.png").write_bytes(b"new")
    return (Path(output_dir) / "events_fingerprint.json").read_text(encoding="utf-8")


def _published(tmp_path) -> Path:
    folder = tmp_path / "match"
    folder.mkdir()
    (folder / "01_board.png").write_bytes(b"old")
    (folder / "events_fingerprint.json").write_text('{"rows": 7}', encoding="utf-8")
    return folder


def test_the_last_events_fingerprint_reaches_the_new_build(tmp_path):
    folder = _published(tmp_path)
    build = package_io.transactional_package(_render)
    seen = build(output_dir=folder, events=pd.DataFrame({"event_id": [1]}), match_info={})
    assert seen == '{"rows": 7}'


def test_a_revised_end_point_or_own_goal_changes_the_events_record():
    events = pd.DataFrame({"event_id": [1], "end_x": [50.0], "is_own_goal": [False]})
    before = events_record(events)
    for column, value in (("end_x", 90.0), ("is_own_goal", True)):
        after = events_record(events.assign(**{column: value}))
        assert after["detail"] != before["detail"]
        assert after["sha1"] == before["sha1"]  # stored in every facts.json so far


def test_a_file_held_open_during_an_in_place_publish_is_an_error(tmp_path, monkeypatch):
    folder = _published(tmp_path)

    def locked(*_args, **_kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr(package_io.time, "sleep", lambda _s: None)
    monkeypatch.setattr(Path, "rename", locked)
    (folder / "01_board.png").chmod(0o444)  # refuses to be written, as an open file does
    build = package_io.transactional_package(_render)
    try:
        with pytest.raises(RuntimeError, match="01_board.png"):
            build(output_dir=folder, events=pd.DataFrame({"event_id": [1]}), match_info={})
    finally:
        (folder / "01_board.png").chmod(0o666)


def test_files_left_from_the_last_build_are_named_after_an_in_place_publish(
    tmp_path, monkeypatch, capsys
):
    folder = _published(tmp_path)
    (folder / "99_old_board.png").write_bytes(b"old")

    def locked(*_args, **_kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr(package_io.time, "sleep", lambda _s: None)
    monkeypatch.setattr(Path, "rename", locked)
    build = package_io.transactional_package(_render)
    build(output_dir=folder, events=pd.DataFrame({"event_id": [1]}), match_info={})
    printed = capsys.readouterr().out
    assert "99_old_board.png" in printed and "01_board.png" not in printed


def test_a_package_without_its_manifest_or_its_facts_is_incomplete(tmp_path):
    folder = _package(tmp_path, build_id.build_id())
    (folder / "printed_metrics.json").write_text("[]", encoding="utf-8")
    facts = (folder / "facts.json").read_bytes()
    (folder / "facts.json").unlink()
    status, found = verify_structural.check(folder, frozenset())
    assert (status, [p.artefact for p in found]) == ("INCOMPLETE", ["facts.json"])
    (folder / "facts.json").write_bytes(facts)
    (folder / "package_manifest.json").unlink()
    status, found = verify_structural.check(folder, frozenset())
    assert status == "INCOMPLETE" and "package_manifest.json" in [p.artefact for p in found]


def test_a_revised_qualifier_changes_the_events_record():
    events = pd.DataFrame({"event_id": [1], "qualifier_names": ["[]"]})
    corner = events.assign(qualifier_names="['CornerTaken']")
    assert events_record(corner)["detail"] != events_record(events)["detail"]
