"""Structural package check: what each artefact printed, against facts.json, by metric id.

    python scripts/verify_structural.py <package dir> [...]
    python scripts/verify_structural.py --all <output root>
    python scripts/verify_structural.py --strict ...      # a legacy package is a failure

One line per package (OK / FAIL / LEGACY), then each problem. Exit 1 if any
package has a problem. A package built before facts.json existed is reported as
LEGACY and is not a failure unless --strict. The comparison itself lives in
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


def check(folder: Path) -> tuple[str, list[structural.Problem]]:
    """('OK' | 'FAIL' | 'LEGACY', problems) for one folder; never raises."""
    if structural.is_legacy(folder):
        return "LEGACY", []
    try:
        found = structural.check_package(folder)
    except Exception:  # noqa: BLE001
        trace = traceback.format_exc(limit=2).replace("\n", " | ")
        found = [structural.Problem("check_crashed", "", "", "", trace)]
    return ("FAIL" if found else "OK"), found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--all", metavar="ROOT")
    parser.add_argument("--strict", action="store_true", help="a legacy package is a failure")
    parser.add_argument("--light", action="store_true", help="with --all, include light/ copies")
    args = parser.parse_args(argv)
    folders = [Path(p) for p in args.paths]
    if args.all:
        folders += [p for p in packages(Path(args.all)) if args.light or p.name != "light"]

    bad = clean = legacy = 0
    for folder in folders:
        status, found = check(folder)
        if status == "LEGACY":
            legacy += 1
            bad += bool(args.strict)
            print(f"LEGACY (no facts.json)  {folder}", flush=True)
            continue
        clean += status == "OK"
        bad += status == "FAIL"
        print(f"{status:<4} {len(found):3d} problem(s)  {folder}", flush=True)
        for problem in found:
            print(f"       x {problem}", flush=True)
    print(f"\n{clean} clean, {legacy} legacy, {bad} failing of {len(folders)} package(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
