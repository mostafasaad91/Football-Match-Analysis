"""Record the charts, PDFs and Word files that were deleted on purpose.

    python scripts/record_removed.py <output root> <record.json>

Run it right after deleting files, once: every listed picture, PDF or Word file
that is missing at that moment is taken as removed on purpose, and from then on
a file that goes missing is reported by both verifiers. Data files and the
article are never recorded. The output folder is only read; keep the record
outside it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from football_analysis.verify.structural import missing_files  # noqa: E402
from scripts.verify_structural import packages  # noqa: E402

REMOVABLE = {".png", ".pdf", ".docx"}


def build_record(root: Path) -> dict:
    root = root.resolve()
    removed = {}
    for folder in packages(root):
        names = [n for n in missing_files(folder) if Path(n).suffix in REMOVABLE]
        if names:
            removed[folder.relative_to(root).as_posix()] = names
    return {"root": str(root), "removed": removed}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("record", type=Path)
    args = parser.parse_args(argv)
    if args.record.resolve().is_relative_to(args.root.resolve()):
        parser.error("keep the record outside the output folder")
    record = build_record(args.root)
    args.record.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    count = sum(len(names) for names in record["removed"].values())
    print(f"{count} removed files in {len(record['removed'])} packages -> {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
