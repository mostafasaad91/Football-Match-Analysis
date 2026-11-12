"""Which facts.json numbers each artefact printed, written to printed_metrics.json.

An artefact (a board, a story slide, the cover, the square poster, the article)
that prints a match number with an id in facts.json says so here: "I printed
metric X for side S with value V". A verifier can then compare the record with
facts.json by id, instead of regex-matching English in the article and the
boards' text.

The recorder is deliberately small and failure-proof. A build turns it on with
:func:`begin` (configure_match does) and every call below is then cheap; with no
build active, or after any error, nothing is recorded and nothing raises.

Two ways in:

* :func:`record` names the artefact outright (the article, which knows its own
  name);
* :func:`pend` collects entries while a figure is being drawn, and
  :func:`attach` hands them to the file name when the figure is saved, because a
  board's number is read deep inside its draw function, long before the name is
  known.

:func:`flush` writes the file next to facts.json. It merges into an existing
file, replacing only the artefacts recorded in this build, so a rebuild that
rewrites the article alone leaves the boards' entries standing.
"""

from __future__ import annotations

import json
from pathlib import Path

PRINTED_NAME = "printed_metrics.json"

_dir: Path | None = None  # the package folder the active build writes to
_entries: list[dict] = []
_pending: list[dict] = []


def begin(out_dir) -> None:
    """Start recording for one build of ``out_dir``; forget any earlier build."""
    global _dir
    try:
        _dir = Path(out_dir).resolve()
    except Exception:
        _dir = None
    _entries.clear()
    _pending.clear()


def end() -> None:
    """Stop recording (tests; a build simply leaves the last folder active)."""
    global _dir
    _dir = None
    _entries.clear()
    _pending.clear()


def is_active(out_dir=None) -> bool:
    """True when a build is recording, and (given a folder) it is that folder's."""
    if _dir is None:
        return False
    if out_dir is None:
        return True
    try:
        return Path(out_dir).resolve() == _dir
    except Exception:
        return False


def _entry(artefact, metric, side, value, shown) -> dict | None:
    if value is None:
        return None
    try:
        value = value.item() if hasattr(value, "item") else value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        row = {"artefact": str(artefact), "metric": str(metric), "side": str(side), "value": value}
        if shown is not None:
            row["shown"] = str(shown)
        return row
    except Exception:
        return None


def _put(rows: list[dict], row: dict) -> None:
    """Add ``row``, replacing an earlier one for the same artefact, metric and side."""
    key = (row["artefact"], row["metric"], row["side"])
    for index, old in enumerate(rows):
        if (old["artefact"], old["metric"], old["side"]) == key:
            rows[index] = row
            return
    rows.append(row)


def record(artefact: str, metric_id: str, side: str, value, shown: str | None = None) -> None:
    """Record that ``artefact`` printed ``metric_id`` for ``side`` with ``value``."""
    if _dir is None:
        return
    try:
        row = _entry(artefact, metric_id, side, value, shown)
        if row is not None:
            _put(_entries, row)
    except Exception:
        pass


def pend(metric_id: str, side: str, value, shown: str | None = None) -> None:
    """Hold an entry for the figure being drawn; :func:`attach` names it on save."""
    if _dir is None:
        return
    try:
        row = _entry("", metric_id, side, value, shown)
        if row is not None:
            _put(_pending, row)
    except Exception:
        pass


def attach(artefact: str) -> None:
    """Give the held entries to ``artefact`` (a saved file's name) and clear them."""
    if _dir is None or not _pending:
        return
    try:
        for row in _pending:
            _put(_entries, {**row, "artefact": str(artefact)})
    except Exception:
        pass
    finally:
        _pending.clear()


def discard_pending() -> None:
    _pending.clear()


def rename(mapping: dict[str, str]) -> None:
    """Follow files renamed after they were saved (the boards are renumbered)."""
    if _dir is None or not mapping:
        return
    try:
        for row in _entries:
            row["artefact"] = mapping.get(row["artefact"], row["artefact"])
    except Exception:
        pass


def flush(out_dir) -> Path | None:
    """Write printed_metrics.json into ``out_dir``; None when nothing was written.

    Only for the folder the active build is writing to. The entries recorded in
    this build replace the file's entries for the same artefacts; the file's
    others stay.
    """
    if not _entries or not is_active(out_dir):
        return None
    try:
        path = Path(out_dir) / PRINTED_NAME
        names = {row["artefact"] for row in _entries}
        kept: list[dict] = []
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            kept = [r for r in old if isinstance(r, dict) and r.get("artefact") not in names]
        except Exception:
            pass
        rows = kept + [dict(row) for row in _entries]
        rows.sort(key=lambda r: (r["artefact"], r["metric"], r["side"]))
        path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        return path
    except Exception:
        return None
