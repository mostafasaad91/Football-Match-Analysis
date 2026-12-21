"""Fit the xPass and Pass Archetypes models on every match stored under output/.

    python scripts/fit_xpass.py

Writes data/models/xpass_model.joblib and prints held-out AUC, Brier score,
and the discovered K-Means pass archetype labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from football_analysis.metrics.xpass import MODEL_PATH, fit  # noqa: E402

COLUMNS = [
    "type",
    "outcome",
    "x",
    "y",
    "end_x",
    "end_y",
    "is_pass",
    "is_cross",
    "is_header",
    "is_penalty_shootout",
    "qualifier_names",
]


def frames():
    for path in sorted(ROOT.glob("output/*/*/Matchweek_*/*/events.csv")):
        if "light" in path.parts:
            continue
        try:
            yield pd.read_csv(path, usecols=lambda c: c in COLUMNS, low_memory=False)
        except Exception as error:
            print(f"  skipped {path.parent.name}: {error}")


def main() -> int:
    bundle = fit(frames())
    print(
        f"xPass fitted on {bundle['matches']} matches, {bundle['passes']:,} passes -> {MODEL_PATH}"
    )
    print("Validation:", json.dumps(bundle["validation"], indent=2))
    print("Archetypes:", json.dumps(bundle["archetype_names"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
