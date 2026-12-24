"""xPass (Expected Pass Completion) and Pass Archetype Clustering.

Trained on every stored WhoScored/Opta match under ``output/`` via
``scripts/fit_xpass.py`` and saved to ``data/models/xpass_model.joblib``.

Uses only columns already present in ``events.csv``:
- Start/end coordinates (0..100 pitch scale, 105x68m geometry)
- Distance, dx, dy, angle, distance to goal (start and end)
- Qualifier flags: cross, through ball, long ball, header, corner, free kick,
  throw-in, goal kick, open play

Also ships an 8-cluster K-Means model over open-play passes to classify every
pass into an interpretable tactical archetype (e.g., *Short Recycle*, *Switch of
Play*, *Line-Breaker*, *Wide Cross*, *Box Entry*, *Long Direct*, *Left Prog.*,
*Right Prog.*).

Falls back to a smooth geometric heuristic if the fitted bundle is absent, so
fresh checkouts and unit tests always work cleanly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from football_analysis.paths import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "data" / "models" / "xpass_model.joblib"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

FEATURE_COLUMNS = [
    "x",
    "y",
    "end_x",
    "end_y",
    "dx_m",
    "dy_m",
    "abs_dy_m",
    "dist_m",
    "angle_rad",
    "is_forward",
    "goal_dist_start_m",
    "goal_dist_end_m",
    "is_cross",
    "is_through_ball",
    "is_long_ball",
    "is_header",
    "is_corner",
    "is_freekick",
    "is_throwin",
    "is_goalkick",
    "is_open_play",
]

ARCHETYPE_COLUMNS = ["x", "y", "end_x", "end_y", "dx_m", "abs_dy_m", "dist_m"]


def _truthy(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.fillna(False).to_numpy(dtype=bool)
    return series.astype(str).str.lower().isin({"true", "1", "yes", "1.0"}).to_numpy(dtype=bool)


def _qual_contains(qual: pd.Series, token: str) -> np.ndarray:
    return qual.str.contains(token, regex=False, case=False).to_numpy(dtype=bool)


def extract_passes(events: pd.DataFrame) -> pd.DataFrame:
    """Return every attempted pass row with standardized coordinates and flags."""
    if events is None or events.empty or "type" not in events.columns:
        return pd.DataFrame()
    is_pass = events["type"].astype(str).eq("Pass")
    if "is_pass" in events.columns:
        is_pass = is_pass | _truthy(events["is_pass"])
    passes = events.loc[is_pass].copy()
    if passes.empty:
        return passes
    if "is_penalty_shootout" in passes.columns:
        passes = passes.loc[~_truthy(passes["is_penalty_shootout"])].copy()
    if passes.empty:
        return passes

    for col in ("x", "y", "end_x", "end_y"):
        passes[col] = pd.to_numeric(passes.get(col, np.nan), errors="coerce")
    passes = passes.dropna(subset=["x", "y", "end_x", "end_y"]).copy()
    if passes.empty:
        return passes

    passes["_row_idx"] = passes.index
    passes["actual"] = (
        passes.get("outcome", pd.Series("", index=passes.index))
        .astype(str)
        .str.lower()
        .eq("successful")
        .astype(int)
    )

    q = passes.get("qualifier_names", pd.Series("", index=passes.index)).fillna("").astype(str)
    dx_m = (passes["end_x"] - passes["x"]) * (PITCH_LENGTH_M / 100.0)
    dy_m = (passes["end_y"] - passes["y"]) * (PITCH_WIDTH_M / 100.0)
    dist_m = np.hypot(dx_m, dy_m)

    passes["dx_m"] = dx_m
    passes["dy_m"] = dy_m
    passes["abs_dy_m"] = np.abs(dy_m)
    passes["dist_m"] = dist_m
    passes["angle_rad"] = np.arctan2(dy_m, dx_m)
    passes["is_forward"] = (dx_m > 0).astype(int)
    passes["goal_dist_start_m"] = np.hypot(
        (100.0 - passes["x"]) * (PITCH_LENGTH_M / 100.0),
        (50.0 - passes["y"]) * (PITCH_WIDTH_M / 100.0),
    )
    passes["goal_dist_end_m"] = np.hypot(
        (100.0 - passes["end_x"]) * (PITCH_LENGTH_M / 100.0),
        (50.0 - passes["end_y"]) * (PITCH_WIDTH_M / 100.0),
    )

    is_cross = (
        _truthy(passes["is_cross"]) if "is_cross" in passes.columns else np.zeros(len(passes), bool)
    ) | _qual_contains(q, "Cross")
    is_through = _qual_contains(q, "Throughball")
    is_long = _qual_contains(q, "Longball") | (dist_m.to_numpy() >= 30.0)
    is_header = (
        _truthy(passes["is_header"])
        if "is_header" in passes.columns
        else np.zeros(len(passes), bool)
    ) | _qual_contains(q, "Head")
    is_corner = _qual_contains(q, "CornerTaken")
    is_fk = _qual_contains(q, "FreekickTaken") | _qual_contains(q, "IndirectFreekickTaken")
    is_throwin = _qual_contains(q, "ThrowIn")
    is_goalkick = _qual_contains(q, "GoalKick")
    is_open_play = ~(is_corner | is_fk | is_throwin | is_goalkick)

    passes["is_cross"] = is_cross.astype(int)
    passes["is_through_ball"] = is_through.astype(int)
    passes["is_long_ball"] = is_long.astype(int)
    passes["is_header"] = is_header.astype(int)
    passes["is_corner"] = is_corner.astype(int)
    passes["is_freekick"] = is_fk.astype(int)
    passes["is_throwin"] = is_throwin.astype(int)
    passes["is_goalkick"] = is_goalkick.astype(int)
    passes["is_open_play"] = is_open_play.astype(int)
    return passes


def _name_clusters(centroids: np.ndarray, columns: list[str]) -> dict[int, str]:
    """Assign readable tactical labels to K-Means pass centroids uniquely."""
    col_idx = {c: i for i, c in enumerate(columns)}
    names: dict[int, str] = {}
    used: set[str] = set()

    def _score_row(c: np.ndarray) -> dict[str, float]:
        x, y = c[col_idx["x"]], c[col_idx["y"]]
        ex, ey = c[col_idx["end_x"]], c[col_idx["end_y"]]
        dx, ady, dist = c[col_idx["dx_m"]], c[col_idx["abs_dy_m"]], c[col_idx["dist_m"]]
        return {
            "Switch of Play": ady * 1.6 + dist * 0.4 - abs(dx) * 0.3,
            "Box Entry": ex * 1.1 + max(dx, 0) * 1.4 - (20.0 if ady > 28 else 0.0),
            "Long Direct": dist * 1.2 + dx * 0.8 - ady * 0.4,
            "Deep Recycle": -ex * 0.6 - dx * 0.9 - dist * 0.5 + 80.0,
            "Short Control": -dist * 1.4 + (35.0 if abs(dx) < 8 else 0.0),
            "Line-Breaker": dx * 1.8 - ady * 0.6 + (20.0 if 30 <= x <= 75 else 0.0),
            "Left Channel Prog.": (y - 50.0) * 0.9 + max(dx, 0) * 1.1,
            "Right Channel Prog.": (50.0 - y) * 0.9 + max(dx, 0) * 1.1,
        }

    # Greedy matching by highest score across (cluster, label) pairs.
    pairs: list[tuple[float, int, str]] = []
    for k, row in enumerate(centroids):
        for label, score in _score_row(row).items():
            pairs.append((float(score), k, label))
    pairs.sort(reverse=True)
    for _score, k, label in pairs:
        if k not in names and label not in used:
            names[k] = label
            used.add(label)
    for k in range(len(centroids)):
        names.setdefault(k, f"Pattern {k + 1}")
    return names


def rule_archetype(df: pd.DataFrame) -> np.ndarray:
    """Fast deterministic pass archetype fallback (matches K-Means naming)."""
    x = df["x"].to_numpy()
    y = df["y"].to_numpy()
    ex = df["end_x"].to_numpy()
    ey = df["end_y"].to_numpy()
    dx = df["dx_m"].to_numpy()
    ady = df["abs_dy_m"].to_numpy()
    dist = df["dist_m"].to_numpy()
    is_cross = df["is_cross"].to_numpy().astype(bool)
    is_set = ~df["is_open_play"].to_numpy().astype(bool)
    in_box = (ex >= 83.0) & (ey >= 21.0) & (ey <= 79.0)

    out = np.full(len(df), "Short Control", dtype=object)
    out[dx < -4.0] = "Deep Recycle"
    out[(dx >= 8.0) & (y >= 55.0)] = "Left Channel Prog."
    out[(dx >= 8.0) & (y <= 45.0)] = "Right Channel Prog."
    out[(dx >= 12.0) & (y > 30.0) & (y < 70.0)] = "Line-Breaker"
    out[dist >= 28.0] = "Long Direct"
    out[(ady >= 26.0) & (dist >= 24.0)] = "Switch of Play"
    out[in_box] = "Box Entry"
    out[is_cross] = "Wide Cross"
    out[is_set] = "Set-Piece Delivery"
    return out


def _heuristic_xpass(passes: pd.DataFrame) -> np.ndarray:
    """Smooth logistic fallback when no trained joblib model is present."""
    dist = passes["dist_m"].to_numpy()
    dx = passes["dx_m"].to_numpy()
    ex = passes["end_x"].to_numpy()
    is_cross = passes["is_cross"].to_numpy()
    is_through = passes["is_through_ball"].to_numpy()
    is_header = passes["is_header"].to_numpy()
    is_corner = passes["is_corner"].to_numpy()
    is_fk = passes["is_freekick"].to_numpy()
    is_throwin = passes["is_throwin"].to_numpy()

    logit = (
        2.55
        - 0.052 * dist
        - 0.032 * np.maximum(dx, 0.0)
        + 0.015 * np.maximum(-dx, 0.0)
        - 0.012 * np.maximum(ex - 66.7, 0.0)
        - 1.35 * is_cross
        - 1.15 * is_through
        - 0.85 * is_header
        - 1.10 * is_corner
        - 0.35 * is_fk
        - 0.15 * is_throwin
    )
    return np.clip(1.0 / (1.0 + np.exp(-logit)), 0.02, 0.98)


@lru_cache(maxsize=2)
def _load_bundle_cached(path_str: str, mtime: float):
    import joblib

    return joblib.load(path_str)


def load_bundle(model_path: Path | None = None):
    path = Path(model_path or MODEL_PATH)
    if not path.is_file():
        return None
    try:
        return _load_bundle_cached(str(path), path.stat().st_mtime)
    except Exception:
        return None


def fit(event_frames: Iterable[pd.DataFrame], *, model_path: Path | None = None) -> dict:
    """Fit xPass HistGradientBoostingClassifier + 8-cluster K-Means archetypes."""
    import joblib
    from sklearn.cluster import KMeans
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    parts = []
    match_count = 0
    for idx, frame in enumerate(event_frames):
        p = extract_passes(frame)
        if p.empty:
            continue
        match_count += 1
        p = p[FEATURE_COLUMNS + ["actual"]].copy()
        p["_match"] = idx
        parts.append(p)
    if not parts:
        raise RuntimeError("No pass events found to train xPass model.")
    data = pd.concat(parts, ignore_index=True)

    # Hold out every 10th match for honest validation.
    val_mask = (data["_match"] % 10) == 0
    train_df = data.loc[~val_mask]
    val_df = data.loc[val_mask]

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["actual"].to_numpy(dtype=np.int32)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = val_df["actual"].to_numpy(dtype=np.int32)

    val_model = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.06,
        max_depth=6,
        min_samples_leaf=80,
        random_state=42,
    )
    val_model.fit(X_train, y_train)
    val_probs = val_model.predict_proba(X_val)[:, 1]
    validation = {
        "matches_total": int(match_count),
        "passes_total": int(len(data)),
        "passes_val": int(len(val_df)),
        "val_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
        "val_brier": round(float(brier_score_loss(y_val, val_probs)), 4),
        "completion_rate": round(float(data["actual"].mean()), 4),
        "mean_pred": round(float(val_probs.mean()), 4),
    }

    # Final fit on all matches.
    X_all = data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_all = data["actual"].to_numpy(dtype=np.int32)
    final_model = HistGradientBoostingClassifier(
        max_iter=260,
        learning_rate=0.06,
        max_depth=6,
        min_samples_leaf=80,
        random_state=42,
    )
    final_model.fit(X_all, y_all)

    # K-Means on open-play non-cross passes (sample up to 250k for speed).
    open_play = data[(data["is_open_play"] == 1) & (data["is_cross"] == 0)]
    if len(open_play) > 250_000:
        open_play = open_play.sample(250_000, random_state=42)
    scaler = StandardScaler()
    X_arch = scaler.fit_transform(open_play[ARCHETYPE_COLUMNS].to_numpy(dtype=np.float32))
    kmeans = KMeans(n_clusters=8, n_init=10, random_state=42)
    kmeans.fit(X_arch)
    centroids_raw = scaler.inverse_transform(kmeans.cluster_centers_)
    archetype_names = _name_clusters(centroids_raw, ARCHETYPE_COLUMNS)

    bundle = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "archetype_scaler": scaler,
        "archetype_kmeans": kmeans,
        "archetype_columns": ARCHETYPE_COLUMNS,
        "archetype_names": archetype_names,
        "matches": int(match_count),
        "passes": int(len(data)),
        "validation": validation,
    }
    target = Path(model_path or MODEL_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target, compress=3)
    _load_bundle_cached.cache_clear()
    return bundle


def score_passes(events: pd.DataFrame, *, model_path: Path | None = None) -> pd.DataFrame:
    """Score every attempted pass with ``xpass``, ``xpass_delta``, ``difficulty``, ``archetype``."""
    passes = extract_passes(events)
    if passes.empty:
        return passes
    bundle = load_bundle(model_path)
    if bundle is not None and "model" in bundle:
        try:
            X = passes[bundle["feature_columns"]].to_numpy(dtype=np.float32)
            probs = bundle["model"].predict_proba(X)[:, 1]
            passes["xpass"] = np.clip(probs, 0.01, 0.99)
            passes["xpass_source"] = "model"
        except Exception:
            passes["xpass"] = _heuristic_xpass(passes)
            passes["xpass_source"] = "heuristic"
    else:
        passes["xpass"] = _heuristic_xpass(passes)
        passes["xpass_source"] = "heuristic"

    passes["difficulty"] = 1.0 - passes["xpass"]
    passes["xpass_delta"] = passes["actual"].astype(float) - passes["xpass"]
    if "xT" in passes.columns:
        xt = pd.to_numeric(passes["xT"], errors="coerce").fillna(0.0)
    else:
        xt = pd.Series(0.0, index=passes.index)
    passes["xt_gained"] = np.where(passes["actual"] == 1, xt.clip(lower=0.0), 0.0)

    # Archetypes: explicit Cross / Set-Piece Delivery override cluster labels.
    if bundle is not None and "archetype_kmeans" in bundle:
        try:
            X_arch = bundle["archetype_scaler"].transform(
                passes[bundle["archetype_columns"]].to_numpy(dtype=np.float32)
            )
            labels_idx = bundle["archetype_kmeans"].predict(X_arch)
            name_map = bundle["archetype_names"]
            arch = np.array(
                [name_map.get(int(k), f"Pattern {int(k) + 1}") for k in labels_idx], dtype=object
            )
            arch[passes["is_cross"].to_numpy() == 1] = "Wide Cross"
            arch[passes["is_open_play"].to_numpy() == 0] = "Set-Piece Delivery"
            passes["archetype"] = arch
        except Exception:
            passes["archetype"] = rule_archetype(passes)
    else:
        passes["archetype"] = rule_archetype(passes)
    return passes


def player_xpass_summary(scored_passes: pd.DataFrame, *, min_passes: int = 1) -> pd.DataFrame:
    """Aggregate xPass, completion above expected, difficulty and value per player."""
    cols = [
        "team_id",
        "player",
        "passes",
        "completed",
        "expected_completed",
        "actual_pct",
        "expected_pct",
        "xpass_delta_total",
        "xpass_delta_pct",
        "avg_difficulty",
        "xt_gained",
    ]
    if scored_passes is None or scored_passes.empty or "player" not in scored_passes.columns:
        return pd.DataFrame(columns=cols)
    work = scored_passes.dropna(subset=["player"]).copy()
    g = work.groupby(["team_id", "player"], as_index=False).agg(
        passes=("actual", "size"),
        completed=("actual", "sum"),
        expected_completed=("xpass", "sum"),
        xpass_delta_total=("xpass_delta", "sum"),
        avg_difficulty=("difficulty", "mean"),
        xt_gained=("xt_gained", "sum"),
    )
    if min_passes > 1:
        g = g[g["passes"] >= min_passes].copy()
    if g.empty:
        return pd.DataFrame(columns=cols)
    g["actual_pct"] = np.where(g["passes"] > 0, 100.0 * g["completed"] / g["passes"], 0.0)
    g["expected_pct"] = np.where(
        g["passes"] > 0, 100.0 * g["expected_completed"] / g["passes"], 0.0
    )
    g["xpass_delta_pct"] = np.where(
        g["passes"] > 0, 100.0 * g["xpass_delta_total"] / g["passes"], 0.0
    )
    return g.sort_values("xpass_delta_total", ascending=False)
