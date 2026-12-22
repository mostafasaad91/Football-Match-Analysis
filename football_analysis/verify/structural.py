"""The structural package check: printed numbers against facts.json, by metric id.

scripts/verify_package.py regex-matches English in the article and recomputes
every metric with the functions the artefacts themselves use, so it can only
agree with them, and it passes silently when a template changes. This check
asks a different question. Each artefact says in ``printed_metrics.json`` which
metric ids it printed and the values it read; facts.json says what those
values are. The two are compared by id. No prose is parsed and no metric is
recomputed, with one exception: the writing-hygiene scan over the article
(group ``hygiene``) is a regex on prose, because "nan" and "1 shots" have no id.

Problem codes, grouped:

* facts.json: ``facts_unreadable``, ``facts_schema``, ``facts_stale`` (its
  events fingerprint is not the package's events.csv), ``facts_unregistered``;
* the record: ``printed_file_missing``, ``printed_unreadable``,
  ``printed_unregistered``, ``printed_bad_side``, ``printed_no_fact``,
  ``printed_mismatch``, ``shown_mismatch``, ``printed_orphan``;
* coverage: ``coverage_missing`` (an artefact printed numbers but recorded none,
  or a board family recorded one side only);
* the files: ``file_missing`` (the manifest lists it, it is not on disk, and no
  record says it was removed on purpose), ``inputs_changed`` (a data file is not
  the one the package was built from);
* ``cross_artefact_mismatch``: two artefacts printed different values of one
  metric for one side;
* ``label_duplicate``: two registered ids wear one label;
* ``hygiene``: nan / None / "1 shots" / a repeated word in the article.

A package with no facts.json is *legacy*: built before the record existed, so
there is nothing to compare with. ``check_package`` returns no problems for it;
callers report it with :func:`is_legacy`. ``file_problems`` covers both kinds.

:func:`stale_parts` answers another question: was the package built by the code
and models of this checkout. A stale package is not broken, so it is reported
by name and is not a problem.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from football_analysis.metrics import build_id
from football_analysis.metrics.facts import FACTS_NAME, SCHEMA, events_sha1, load_facts
from football_analysis.metrics.metric_registry import METRICS, SIDE_SPECS, SPECS, format_metric
from football_analysis.metrics.printed import PRINTED_NAME

SIDES = ("home", "away")
TOLERANCE = 1e-9
GUIDE_HEADING = "## Complete visual guide"
MANIFEST_NAME = "package_manifest.json"
ARTICLE_NAME = "match_article.md"

# The boards one team each: one numbered PNG per side, the family in the name.
BOARD_FAMILIES = ("shot_map", "box_entries", "high_regains", "defensive_activity")
_BOARD_FILE = re.compile(r"^\d+_(" + "|".join(BOARD_FAMILIES) + r")_.+\.png$")
# Artefacts that print both sides' numbers: a glob each (file names carry a suffix).
BOTH_SIDES_ARTEFACTS = (
    "story_02_*.png",
    "story_03_*.png",
    "story_05_*.png",
    "cover_art.png",
    "match_summary_square.png",
    "match_article.md",
)
HYGIENE_PATTERNS = (
    (r"\b0\.00 per possession", "0.00 per possession"),
    (r"\bnan\b", "nan"),
    (r"\bNone\b", "None"),
    (r"(?<![\d.])1 (shots|entries|goals|chances|corners|saves|regains)\b", "plural after 1"),
    (r"\b(\w{3,}) \1\b", "repeated word"),
)


class Problem(NamedTuple):
    code: str
    artefact: str
    metric: str
    side: str
    detail: str

    def __str__(self) -> str:
        where = " ".join(x for x in (self.artefact, self.metric, self.side) if x)
        return f"{self.code}: {where + ' - ' if where else ''}{self.detail}"


def is_legacy(folder: Path | str) -> bool:
    """True for a package built before facts.json existed."""
    return not (Path(folder) / FACTS_NAME).exists()


def stale_parts(folder: Path | str) -> list[str]:
    """What has changed since the package was built; [] for a current one."""
    try:
        meta = (load_facts(folder) or {}).get("meta") or {}
    except (OSError, ValueError):
        meta = {}
    return build_id.stale_parts(meta.get("build"))


def load_removed(path: Path | str) -> dict[Path, frozenset[str]]:
    """The removal record: each package folder and the files deleted from it on purpose."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(record["root"])
    return {(root / name).resolve(): frozenset(files) for name, files in record["removed"].items()}


def missing_files(folder: Path | str) -> list[str]:
    """Files the manifest lists, or every package must have, that are not on disk."""
    folder = Path(folder)
    path = folder / MANIFEST_NAME
    # Written by every build that writes the file beside it, and in no list.
    lost = [
        name
        for name, witness in ((MANIFEST_NAME, FACTS_NAME), (FACTS_NAME, PRINTED_NAME))
        if (folder / witness).exists() and not (folder / name).exists()
    ]
    if not path.exists():
        return lost
    manifest = json.loads(path.read_text(encoding="utf-8"))
    listed = {str(name) for name in manifest.get("outputs") or []} | {ARTICLE_NAME}
    listed |= set(manifest.get("inputs") or {})
    # Manifests written before 2026-12-22 also list a renderer's staging folder.
    return lost + sorted(
        name
        for name in listed
        if not any(part.startswith(".") for part in Path(name).parts)
        and not (folder / name).exists()
    )


def file_problems(folder: Path | str, removed: frozenset[str] = frozenset()) -> list[Problem]:
    """Files gone without a record, and data files edited after the build."""
    folder = Path(folder)
    path = folder / MANIFEST_NAME
    found = [
        Problem("file_missing", name, "", "", "not on disk, and not recorded as removed")
        for name in missing_files(folder)
        if name not in removed
    ]
    if not path.exists():
        return found
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, stored in (manifest.get("inputs") or {}).items():
        source = folder / name
        if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest() != stored["sha256"]:
            found.append(
                Problem("inputs_changed", name, "", "", "not the file the package was built from")
            )
    return found


def _same(a, b) -> bool:
    """Equal: exact for two integers, within rounding noise otherwise."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    try:
        return abs(float(a) - float(b)) <= TOLERANCE
    except (TypeError, ValueError):
        return False


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def label_problems(specs) -> list[Problem]:
    """Registered ids that share a label: two measures wearing one name."""
    by_label: dict[str, list[str]] = {}
    for spec in specs:
        if getattr(spec, "alias_of", ""):
            continue  # a declared alias shares its target's label on purpose
        by_label.setdefault(spec.label, []).append(spec.key)
    return [
        Problem("label_duplicate", "", "", "", f"label {label!r} is worn by {', '.join(keys)}")
        for label, keys in by_label.items()
        if len(keys) > 1
    ]


def _facts_problems(folder: Path, facts: dict) -> list[Problem]:
    found: list[Problem] = []
    if facts.get("schema") != SCHEMA:
        found.append(
            Problem(
                "facts_schema",
                FACTS_NAME,
                "",
                "",
                f"schema {facts.get('schema')!r}, this check reads {SCHEMA}",
            )
        )
    recorded = (facts.get("meta") or {}).get("events_sha1")
    try:
        events = pd.read_csv(folder / "events.csv", encoding="utf-8-sig", low_memory=False)
        actual = events_sha1(events)
    except Exception as error:  # noqa: BLE001
        found.append(
            Problem("facts_stale", FACTS_NAME, "", "", f"events.csv unreadable: {error!r}")
        )
    else:
        if recorded != actual:
            found.append(
                Problem(
                    "facts_stale",
                    FACTS_NAME,
                    "",
                    "",
                    f"facts.json was made from events {recorded}, events.csv is {actual}",
                )
            )
    for side in SIDES:
        for metric in (facts.get("sides") or {}).get(side, {}):
            if metric not in METRICS:
                found.append(
                    Problem(
                        "facts_unregistered", FACTS_NAME, metric, side, "id is not in the registry"
                    )
                )
    return found


def _entry_problems(facts: dict, rows: list) -> list[Problem]:
    """Each recorded entry against facts.json, by id."""
    found: list[Problem] = []
    sides = facts.get("sides") or {}
    for row in rows:
        if not isinstance(row, dict):
            found.append(
                Problem("printed_unreadable", "", "", "", f"entry is not an object: {row!r}")
            )
            continue
        art, metric, side = (str(row.get(k, "")) for k in ("artefact", "metric", "side"))
        if metric not in METRICS:
            found.append(
                Problem("printed_unregistered", art, metric, side, "id is not in the registry")
            )
            continue
        if side not in SIDES:
            found.append(Problem("printed_bad_side", art, metric, side, f"side {side!r}"))
            continue
        if metric not in sides.get(side, {}):
            found.append(Problem("printed_no_fact", art, metric, side, "facts.json has no such id"))
            continue
        fact, value = sides[side][metric], row.get("value")
        if not _number(value) or not _number(fact) or not _same(value, fact):
            found.append(
                Problem(
                    "printed_mismatch",
                    art,
                    metric,
                    side,
                    f"printed {value!r}, facts.json has {fact!r}",
                )
            )
            continue
        if "shown" in row:
            want = format_metric(metric, fact)
            if str(row["shown"]) != want:
                found.append(
                    Problem(
                        "shown_mismatch",
                        art,
                        metric,
                        side,
                        f"printed text {row['shown']!r}, the registry formats {fact!r} as {want!r}",
                    )
                )
    return found


def _cross_artefact_problems(rows: list) -> list[Problem]:
    """One metric and side printed by several artefacts: every value the same."""
    groups: dict[tuple[str, str], list[tuple[str, object]]] = {}
    for row in rows:
        if isinstance(row, dict) and _number(row.get("value")):
            key = (str(row.get("metric")), str(row.get("side")))
            groups.setdefault(key, []).append((str(row.get("artefact")), row["value"]))
    found: list[Problem] = []
    for (metric, side), printed in sorted(groups.items()):
        if len({a for a, _ in printed}) < 2:
            continue
        first = printed[0][1]
        if all(_same(first, v) for _, v in printed):
            continue
        listing = "; ".join(f"{a} = {v!r}" for a, v in sorted(printed))
        found.append(
            Problem("cross_artefact_mismatch", "", metric, side, f"artefacts disagree: {listing}")
        )
    return found


def _coverage_problems(folder: Path, rows: list, removed: frozenset[str]) -> list[Problem]:
    """An artefact that printed numbers must have recorded some, for each side."""
    seen: dict[str, set[str]] = {}
    for row in rows:
        if isinstance(row, dict):
            seen.setdefault(str(row.get("artefact")), set()).add(str(row.get("side")))
    found: list[Problem] = []

    families: dict[str, list[str]] = {}
    for path in sorted(folder.glob("*.png")):
        match = _BOARD_FILE.match(path.name)
        if match:
            families.setdefault(match[1], []).append(path.name)
    for family, names in families.items():
        for name in names:
            if name not in seen:
                found.append(
                    Problem(
                        "coverage_missing",
                        name,
                        "",
                        "",
                        "the board printed numbers and recorded none",
                    )
                )
        for side in SIDES:
            if not any(side in seen.get(name, ()) for name in names):
                found.append(
                    Problem(
                        "coverage_missing",
                        family,
                        "",
                        side,
                        f"no {family} board recorded a number for {side}",
                    )
                )
    for pattern in BOTH_SIDES_ARTEFACTS:
        for path in sorted(folder.glob(pattern)):
            for side in SIDES:
                if side not in seen.get(path.name, ()):
                    found.append(
                        Problem(
                            "coverage_missing",
                            path.name,
                            "",
                            side,
                            "the artefact printed numbers and recorded none for this side",
                        )
                    )
    on_disk = {p.name for p in folder.iterdir()}
    for name in sorted(seen):
        if name not in on_disk and name not in removed:
            found.append(
                Problem("printed_orphan", name, "", "", "recorded, but no such file in the package")
            )
    return found


def hygiene_problems(folder: Path) -> list[Problem]:
    """nan / None / '1 shots' / a repeated word in the article. The only prose regex here."""
    article = folder / "match_article.md"
    if not article.exists():
        return []
    body = article.read_text(encoding="utf-8").partition(GUIDE_HEADING)[0]
    found: list[Problem] = []
    for pattern, label in HYGIENE_PATTERNS:
        hits = re.findall(pattern, body)
        if hits:
            found.append(Problem("hygiene", article.name, "", "", f"{label}: {hits[:3]}"))
    return found


def _wants_a_record(folder: Path) -> bool:
    if any(_BOARD_FILE.match(p.name) for p in folder.glob("*.png")):
        return True
    return any(
        next(iter(folder.glob(pattern)), None) is not None
        for pattern in BOTH_SIDES_ARTEFACTS
        if pattern.endswith(".png")
    )


def check_package(folder: Path | str, removed: frozenset[str] = frozenset()) -> list[Problem]:
    """Every structural problem in one package folder; [] for a clean or legacy one.

    ``removed`` names files deleted on purpose: those are not orphans.
    """
    folder = Path(folder)
    if is_legacy(folder):
        return []
    try:
        facts = load_facts(folder)
    except Exception as error:  # noqa: BLE001
        return [Problem("facts_unreadable", FACTS_NAME, "", "", repr(error))]
    if not isinstance(facts, dict):
        return [Problem("facts_unreadable", FACTS_NAME, "", "", "not a JSON object")]

    found = _facts_problems(folder, facts)
    found += label_problems(SPECS)

    record = folder / PRINTED_NAME
    if not record.exists():
        if _wants_a_record(folder):
            found.append(
                Problem(
                    "printed_file_missing",
                    PRINTED_NAME,
                    "",
                    "",
                    "the package has boards or posters but no record of what they printed",
                )
            )
    else:
        try:
            rows = json.loads(record.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("not a list")
        except Exception as error:  # noqa: BLE001
            found.append(Problem("printed_unreadable", PRINTED_NAME, "", "", repr(error)))
        else:
            found += _entry_problems(facts, rows)
            found += _cross_artefact_problems(rows)
            found += _coverage_problems(folder, rows, removed)

    found += hygiene_problems(folder)
    return found
