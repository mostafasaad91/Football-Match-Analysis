"""Structural package check: what each artefact printed, against facts.json, by metric id.

    python scripts/verify_structural.py <package dir> [...]
    python scripts/verify_structural.py --all <output root>
    python scripts/verify_structural.py --strict ...      # legacy or stale is a failure
    python scripts/verify_structural.py --removed removed_files.json ...

One line per package (OK / FAIL / INCOMPLETE / LEGACY), then each problem. Exit 1
if any package has a problem. A package built before facts.json existed is
reported as LEGACY and is not a failure unless --strict. A package built by other
code or models is marked stale, with the parts that changed, and listed by name
at the end. INCOMPLETE means a file is missing with no record that it was removed
on purpose; scripts/record_removed.py writes that record. The comparison lives in
football_analysis/verify/structural.py; scripts/verify_package.py stays as the
older, regex-based checker.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from football_analysis.verify import structural  # noqa: E402


def packages(root: Path) -> list[Path]:
    """Every package folder under ``root`` (light/ copies too, hidden and _wk folders skipped)."""
    found = [p.parent for p in root.rglob("match_info.json")]
    return sorted(
        p for p in found if not any(part.startswith(".") or part == "_wk" for part in p.parts)
    )


def check(folder: Path, removed: frozenset[str]) -> tuple[str, list[structural.Problem]]:
    """('OK' | 'FAIL' | 'INCOMPLETE' | 'LEGACY', problems) for one folder; never raises."""
    try:
        found = structural.file_problems(folder, removed)
        found += structural.check_package(folder, removed)
    except Exception:  # noqa: BLE001
        trace = traceback.format_exc(limit=2).replace("\n", " | ")
        found = [structural.Problem("check_crashed", "", "", "", trace)]
    if any(problem.code == "file_missing" for problem in found):
        return "INCOMPLETE", found
    if found:
        return "FAIL", found
    return ("LEGACY" if structural.is_legacy(folder) else "OK"), found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--all", metavar="ROOT")
    parser.add_argument("--strict", action="store_true", help="a legacy or stale package fails")
    parser.add_argument("--removed", metavar="FILE", help="record of files removed on purpose")
    parser.add_argument("--light", action="store_true", help="with --all, include light/ copies")
    args = parser.parse_args(argv)
    folders = [Path(p) for p in args.paths]
    if args.all:
        folders += [p for p in packages(Path(args.all)) if args.light or p.name != "light"]

    removals = structural.load_removed(args.removed) if args.removed else {}
    bad = clean = legacy = incomplete = trimmed = 0
    stale: list[tuple[Path, list[str]]] = []
    for folder in folders:
        gone = removals.get(folder.resolve(), frozenset())
        status, found = check(folder, gone)
        old = structural.is_legacy(folder)
        parts = [] if old else structural.stale_parts(folder)
        if parts:
            stale.append((folder, parts))
        legacy += old
        trimmed += bool(gone)
        clean += status == "OK"
        incomplete += status == "INCOMPLETE"
        bad += status in ("FAIL", "INCOMPLETE") or bool(args.strict and (old or parts))
        notes = (f"  [stale: {', '.join(parts)}]" if parts else "") + (
            f"  [trimmed: {len(gone)} files]" if gone else ""
        )
        if status == "LEGACY":
            print(f"LEGACY (no facts.json)  {folder}{notes}", flush=True)
            continue
        print(f"{status:<4} {len(found):3d} problem(s)  {folder}{notes}", flush=True)
        for problem in found:
            print(f"       x {problem}", flush=True)
    if stale:
        print(f"\n{len(stale)} stale package(s), built by other code or models:")
        for folder, parts in stale:
            print(f"  {folder}  ({', '.join(parts)})")
    print(
        f"\n{clean} clean, {legacy} legacy, {bad} failing of {len(folders)} package(s); "
        f"{len(stale)} stale, {trimmed} trimmed on purpose, {incomplete} incomplete"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
