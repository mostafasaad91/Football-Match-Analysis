"""Rebuild whole packages from their saved frames: boards, article, PDF, posters.

No scraping: the events, squad and shot summary saved in the folder are the
input, so a rebuild does not depend on the network or on WhoScored answering.
The dark package is drawn first and the light copy follows in its own process,
exactly as a fresh build does. Each rebuilt package is then checked twice:
scripts/verify_structural.py (what each artefact printed against facts.json, by
metric id) and the older scripts/verify_package.py (regex over the article).

    python scripts/rebuild_package.py <package dir> [...]
    python scripts/rebuild_package.py --list file.txt
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rebuild(folder: Path) -> None:
    import pandas as pd

    from football_analysis.pipeline.football_match_analysis import choose_matchup_colors
    from football_analysis.visuals.visual_redesign_full import generate_match_package

    info = json.loads((folder / "match_info.json").read_text(encoding="utf-8-sig"))
    # The stored pair is the one chosen when the package was first built.
    info["home_color"], info["away_color"] = choose_matchup_colors(
        info["home_name"], info["away_name"], info.get("home_kit_type"), info.get("away_kit_type")
    )
    generate_match_package(
        pd.read_csv(folder / "events.csv", low_memory=False),
        pd.read_csv(folder / "players.csv"),
        pd.read_csv(folder / "xg.csv"),
        pd.read_csv(folder / "team_advanced_metrics.csv"),
        pd.read_csv(folder / "player_sequence_metrics.csv"),
        info,
        folder,
        clean=True,
    )


def main(argv: list[str]) -> int:
    dark_only = "--with-light" not in argv
    argv = [a for a in argv if a not in {"--dark-only", "--with-light"}]
    if argv[:1] == ["--list"]:
        argv = [ln.strip() for ln in Path(argv[1]).read_text().splitlines() if ln.strip()]
    if argv[:1] == ["--one"]:
        # Child mode: one package per process, so memory is returned between builds.
        rebuild(Path(argv[1]))
        return 0
    failed = 0
    for arg in argv:
        folder = Path(arg.strip())
        started = time.time()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        env["MATCH_ANALYSIS_LIGHT_COPY"] = "0" if dark_only else "1"
        done = subprocess.run(
            [sys.executable, str(Path(__file__)), "--one", str(folder)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        took = (time.time() - started) / 60
        light_ok = (
            dark_only
            or (folder / "light" / "match_article.md").exists()
            and (folder / "light" / "match_article.md").stat().st_mtime >= started
        )
        dark_ok = (folder / "match_article.md").exists() and (
            folder / "match_article.md"
        ).stat().st_mtime >= started
        if done.returncode != 0 or not (dark_ok and light_ok):
            failed += 1
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-4:]
            print(
                f"FAILED  {took:5.1f} min  {folder}  (dark {dark_ok}, light {light_ok})", flush=True
            )
            for line in tail:
                print(f"        {line}", flush=True)
            continue
        check = subprocess.run(
            [sys.executable, "scripts/verify_package.py", str(folder)]
            + ([] if dark_only else [str(folder / "light")]),
            cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        problems = [ln.strip() for ln in check.stdout.splitlines() if ln.strip().startswith("✗")]
        structural = subprocess.run(
            [sys.executable, "scripts/verify_structural.py", "--strict", str(folder)],
            cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        problems += [
            "structural " + ln.strip()
            for ln in structural.stdout.splitlines()
            if ln.strip().startswith("x ")
        ]
        if structural.returncode and not any(p.startswith("structural") for p in problems):
            problems.append(
                "structural check did not run: "
                + (structural.stdout + structural.stderr).strip()[-200:]
            )
        status = "ok     " if not problems else "CHECK  "
        print(f"{status} {took:5.1f} min  {folder}", flush=True)
        for p in problems:
            print(f"        {p}", flush=True)
        failed += bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
