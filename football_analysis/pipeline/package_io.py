"""Recoverable package replacement and reproducible provenance."""

from pathlib import Path
from functools import wraps
import hashlib
import inspect
import json
import shutil
import tempfile
import uuid
import time
from datetime import datetime, timezone
from football_analysis.metrics.metric_registry import METRIC_VERSION, definitions


def xg_model_version(events) -> str | None:
    """Which model produced a package's xG, read off the shots themselves.

    Every shot carries the name of what priced it in ``xg_source``. Taking the
    version from there rather than from a constant means an offline re-render
    of an old package is labelled with the model its numbers actually came
    from, and a package mixing sources says so instead of passing as either.
    """
    if events is None or "xg_source" not in events or "is_shot" not in events:
        return None
    shot = events["is_shot"]
    if shot.dtype != bool:
        shot = shot.astype(str).str.lower().isin({"true", "1", "1.0"})
    sources = sorted(
        {str(value) for value in events.loc[shot, "xg_source"].dropna() if str(value).strip()}
        - {"nan"}
    )
    return " | ".join(sources) or None


def write_manifest(out, info):
    out = Path(out)
    sources = {}
    for name in [
        "events.csv",
        "players.csv",
        "xg.csv",
        "team_advanced_metrics.csv",
        "player_sequence_metrics.csv",
        "match_info.json",
    ]:
        p = out / name
        if p.exists():
            sources[name] = {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
    chart_file = out / "analysis_tables" / "chart_contracts.json"
    manifest = {
        "schema_version": 1,
        "metric_version": METRIC_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "fixture": info,
        "inputs": sources,
        "definitions": definitions(),
        "models": {
            "xG": info.get("xg_model_version")
            or "input snapshot; calibration provenance must be supplied by the collector",
            "post_shot": "fitted to Opta xGOT from pre-shot xG, placement and body part "
            "(data/models/psxg_model.json); placement heuristic where no fit is stored",
            "xT": "input grid values, local approximation",
            "influence": "duration-weighted 5-minute touch windows split at substitutions/cards; 105 x 68 m; uncalibrated",
            "win_probability": "uncalibrated score/xG heuristic; completed terminal result is known",
        },
        "charts": json.loads(chart_file.read_text(encoding="utf-8")) if chart_file.exists() else {},
        "outputs": sorted(
            str(p.relative_to(out)).replace("\\", "/")
            for p in out.rglob("*")
            if p.is_file()
            and p.suffix in [".png", ".pdf", ".docx", ".md", ".csv"]
            # A light render works in a dot-folder here that is gone afterwards.
            and not any(part.startswith(".") for part in p.relative_to(out).parts)
        ),
    }
    (out / "package_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def transactional_package(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        bound = inspect.signature(function).bind(*args, **kwargs)
        bound.apply_defaults()
        original = Path(bound.arguments["output_dir"]).resolve()
        if original == original.parent or original.name in ["", ".", ".."]:
            raise ValueError("A dedicated match output directory is required")
        original.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(
            tempfile.mkdtemp(prefix="." + original.name + ".stage-", dir=original.parent)
        ).resolve()
        if stage.parent != original.parent:
            raise ValueError("Staging must stay beside the match output")
        try:
            # Build into a clean staging tree. Copying the previous package
            # first can fail when Word/ImageMagick/Explorer has one of its
            # files open, and every published artifact is regenerated from
            # the supplied snapshot anyway.
            bound.arguments["output_dir"] = stage
            # Stamped before the render, because the history charts read it
            # while the package is being drawn: only packages priced by the
            # same model are compared, and a package without the stamp was
            # never compared with anything.
            version = xg_model_version(bound.arguments["events"])
            if version and isinstance(bound.arguments.get("match_info"), dict):
                bound.arguments["match_info"]["xg_model_version"] = version
            bound.arguments["events"].to_csv(
                stage / "events.csv", index=False, encoding="utf-8-sig"
            )
            # The renderer compares the new events with the last build's.
            last = original / "events_fingerprint.json"
            if last.exists():
                shutil.copy2(last, stage)
            result = function(*bound.args, **bound.kwargs)
            # The article and the report are no longer produced -- see the note
            # above build_pdf in visual_redesign_full -- so their absence is
            # the expected state and cannot be the completeness test. What a
            # package must have is its boards: a staging tree with no visuals
            # in it is a failed render whatever else it wrote.
            if not list(stage.glob("[0-9]*.png")):
                raise RuntimeError(
                    "Publication incomplete: no visuals were rendered; "
                    "original package preserved; inspect " + str(stage)
                )
            write_manifest(stage, bound.arguments["match_info"])
            backup = original.with_name("." + original.name + ".previous-" + uuid.uuid4().hex[:8])
            published_in_place = False
            # Windows can briefly lock the destination directory (usually an
            # image viewer or the antivirus indexer). Retry the backup move;
            # if it remains locked, publish the validated staging tree in
            # place instead of failing the complete render.
            backup_error = None
            if original.exists():
                for attempt in range(8):
                    try:
                        original.rename(backup)
                        backup_error = None
                        break
                    except PermissionError as error:
                        backup_error = error
                        time.sleep(0.5 * (attempt + 1))
            if backup_error is not None:
                try:
                    shutil.copytree(stage, original, dirs_exist_ok=True)
                except shutil.Error as error:
                    # Every other file was copied; these are still the old ones,
                    # so the package mixes two builds until it is published again.
                    held = ", ".join(sorted(str(Path(item[1]).name) for item in error.args[0]))
                    raise RuntimeError(
                        f"Published in part: {held} could not be replaced (open in another "
                        f"program?). Close it and build again; the new files are in {stage}"
                    ) from error
                # The folder was not replaced, so files the new build did not write stay.
                left = sorted(
                    p.relative_to(original).as_posix()
                    for p in original.rglob("*")
                    if p.is_file() and not (stage / p.relative_to(original)).exists()
                )
                if left:
                    print(
                        f"  ! {original.name} was locked; left from the last build: {', '.join(left)}"
                    )
                shutil.rmtree(stage, ignore_errors=True)
                backup = None
                published_in_place = True
            try:
                # Windows can briefly hold a generated PDF/PNG while the light
                # child process and antivirus indexer release it. Retry the
                # atomic rename, then fall back to a same-volume copy so a
                # completed package is not reported as failed.
                if not published_in_place:
                    last_error = None
                    for attempt in range(5):
                        try:
                            stage.rename(original)
                            last_error = None
                            break
                        except PermissionError as error:
                            last_error = error
                            time.sleep(0.5 * (attempt + 1))
                    if last_error is not None:
                        shutil.copytree(stage, original, dirs_exist_ok=False)
                        shutil.rmtree(stage)
            except Exception:
                if backup is not None and backup.exists() and not original.exists():
                    backup.rename(original)
                raise

            def relocate(item):
                if isinstance(item, Path):
                    try:
                        return original / item.relative_to(stage)
                    except ValueError:
                        return item
                if isinstance(item, list):
                    return [relocate(v) for v in item]
                if isinstance(item, dict):
                    return {k: relocate(v) for k, v in item.items()}
                return item

            result = relocate(result)
            # A successful replacement is the published state. Do not leave a
            # second match folder beside it; callers can opt into backups at
            # the filesystem level if they need historical snapshots.
            if backup is not None and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            # Restore module globals for callers that inspect the renderer after use.
            function.__globals__["OUT"] = original
            return result
        except Exception:
            # Keep failed staging for diagnosis; never delete the last good output.
            print("Incomplete staging retained at " + str(stage))
            raise

    return wrapped
