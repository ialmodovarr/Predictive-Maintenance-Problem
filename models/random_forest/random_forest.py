#!/usr/bin/env python3
"""Random Forest printer-health model: one model, probability of failure per 10-second window.

Run from the project root:
    python models/random_forest/random_forest.py train              # fit on train runs, score validation runs
    python models/random_forest/random_forest.py test               # score the held-out test runs once
    python models/random_forest/random_forest.py predict --run run_0012
    python models/random_forest/random_forest.py live               # score the run being recorded, every 2 s

Data: data/final_runs (written by run_pipeline.py), split by whole run into
about 70% train, 15% validation and 15% test by data/final_runs/split.json
(written by python -m pipeline.final_split).
- Each run's features/api_features.csv and features/sensor_features.csv are
  joined on run_id + window_id into ONE row per 10-second window (windows
  start every 2 s). All 28 features are inputs; each is computed only from the
  measurements inside its own 10-second window.
- Target: printer_health (failing = 1, healthy = 0), entered once per print and
  read per window (a relabelled run can switch from healthy to failing mid-print).

Learning windows, not memorizing runs:
- Every 10-second window of every training run is one training example.
- Each run gets the same total sample weight, so long prints do not dominate.
- The model is fitted on the train runs only and scored on the validation
  runs, which it never saw; the test runs are scored once by the test command.
- A memorization check compares the validation score with holding out 1-minute
  blocks of train runs the model has seen. A large gap means the model relies
  on recognising runs.

Missing values: a missing feature value is replaced by the mean of the nearest
valid value before and after it in the same run. Gaps at a run's start/end, or
features never recorded in a run, stay NaN; the forest handles NaN natively.

Shared by models/random_forest_* (they replace make_model and the output
folders), models/xgboost (data loading) and models/cnn_1d (load_run).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
FINAL_RUNS_DIR = ROOT/"data"/"final_runs"
SPLIT_FILE = FINAL_RUNS_DIR/"split.json"
ARTIFACTS = Path(__file__).resolve().parent/"artifacts"
PREDICTIONS = Path(__file__).resolve().parent/"predictions"
MODEL_FILE = "failure_model.joblib"

TARGET = "printer_health"
TARGETS = (TARGET,)
LEGACY_LABELS = ("nozzle_health", "feeder_health", "motion_system_health")
ID_COLUMNS = ("run_id", "window_id", "window_start_utc", "window_end_utc")
NON_FEATURES = {*ID_COLUMNS, *TARGETS, *LEGACY_LABELS, "processing_delay_s", "diagnostics"}
SEED = 42
THRESHOLD = 0.5   # failure_probability >= 0.5 -> predicted failing
BLOCK_WINDOWS = 30   # memorization check: 1-minute time blocks (a window starts every 2 s)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def feature_version(run_dir: Path) -> int | None:
    try:
        return json.loads((run_dir/"settings.json").read_text(encoding="utf-8-sig")).get("feature_version")
    except (OSError, json.JSONDecodeError):
        return None


def read_complete_csv(path: Path) -> pd.DataFrame:
    """Read a CSV that may still be growing, ignoring an unfinished last line."""
    text = path.read_bytes()
    return pd.read_csv(io.BytesIO(text[:text.rfind(b"\n")+1]))


def load_features(run_dir: Path, complete_only: bool = False) -> tuple[pd.DataFrame, list[str], list[str]]:
    """One row per window with API and sensor features; labels are not required.

    complete_only keeps just the windows already written to both files, which
    is what a run that is still recording has.
    """
    api = read_complete_csv(run_dir/"features"/"api_features.csv")
    sensor = read_complete_csv(run_dir/"features"/"sensor_features.csv")
    api_cols = [c for c in api.columns if c not in NON_FEATURES]
    sensor_cols = [c for c in sensor.columns if c not in NON_FEATURES]
    sensor = sensor[[c for c in sensor.columns if c not in ("processing_delay_s", "diagnostics")]]
    merged = api.merge(sensor, on=["run_id", "window_id"], suffixes=("", "_sensor"),
                       how="inner" if complete_only else "outer", validate="one_to_one")
    if not complete_only and (len(merged) != len(api) or len(merged) != len(sensor)):
        raise ValueError(f"{run_dir.name}: API and sensor feature files have different windows")
    for column in ("window_start_utc", "window_end_utc", *[t for t in TARGETS if t+"_sensor" in merged]):
        if not merged[column].equals(merged[column+"_sensor"]):
            raise ValueError(f"{run_dir.name}: {column} differs between API and sensor files")
    keep = [*ID_COLUMNS, *[c for c in TARGETS if c in merged], *api_cols, *sensor_cols]
    return merged[keep], api_cols, sensor_cols


def load_run(run_dir: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """One labelled row per window; checks printer_health against print_labels.csv.

    Window labels may change within a run (healthy, then failing). The run label in
    print_labels.csv must then be "failing if any window is failing".
    """
    frame, api_cols, sensor_cols = load_features(run_dir)
    labels = pd.read_csv(run_dir/"labels"/"print_labels.csv")
    if TARGET not in labels or TARGET not in frame:
        raise ValueError(f"{run_dir.name}: no {TARGET} label; record runs with run_pipeline.py "
                         f"into data/final_runs")
    if not frame[TARGET].isin(["healthy", "failing"]).all():
        raise ValueError(f"{run_dir.name}: invalid window {TARGET} values")
    expected = "failing" if (frame[TARGET] == "failing").any() else "healthy"
    if len(labels) != 1 or labels[TARGET].iloc[0] != expected:
        raise ValueError(f"{run_dir.name}: feature-file {TARGET} disagrees with print_labels.csv")
    return frame, api_cols, sensor_cols


def load_dataset(run_names: list[str] | None,
                 data_dir: Path = FINAL_RUNS_DIR) -> tuple[pd.DataFrame, list[str], list[str]]:
    run_dirs = sorted(p for p in data_dir.glob("run_*") if (p/"features").is_dir())
    if run_names:
        run_dirs = [data_dir/name for name in run_names]
    versions = {feature_version(d) for d in run_dirs}
    if len(versions) > 1:
        raise ValueError(f"Selected runs mix feature versions {sorted(versions, key=str)}; "
                         "features are not comparable across versions")
    frames, api_cols, sensor_cols = [], None, None
    for run_dir in run_dirs:
        frame, a, s = load_run(run_dir)
        if api_cols is not None and (a != api_cols or s != sensor_cols):
            raise ValueError(f"{run_dir.name}: feature columns differ from other runs")
        api_cols, sensor_cols = a, s
        frames.append(frame)
    if not frames:
        raise ValueError(f"No runs with feature files found in {data_dir}")
    return pd.concat(frames, ignore_index=True), api_cols, sensor_cols


def select_features(api_cols: list[str], sensor_cols: list[str], group: str,
                    exclude: list[str]) -> list[str]:
    """Feature subset used by the XGBoost script (--features / --exclude)."""
    columns = {"api": api_cols, "sensor": sensor_cols, "all": api_cols + sensor_cols}[group]
    unknown = set(exclude) - set(columns)
    if unknown:
        raise ValueError(f"--exclude names unknown features: {sorted(unknown)}")
    return [c for c in columns if c not in exclude]


def split_runs(split_file: Path, part: str, data_dir: Path) -> tuple[list[str], list[str]]:
    """Run names of one split part that exist on disk, and those that are missing."""
    if not split_file.exists():
        raise FileNotFoundError(f"{split_file} not found; create it with: python -m pipeline.final_split")
    listed = json.loads(split_file.read_text(encoding="utf-8-sig"))[part]
    present = [r for r in listed if (data_dir/r/"features").is_dir()]
    missing = [r for r in listed if r not in present]
    if missing:
        print(f"Skipping {part} runs not found in {data_dir}: {', '.join(missing)}")
    if not present:
        raise ValueError(f"No {part} runs from {split_file} found in {data_dir}")
    return present, missing


def interpolate_missing(data: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fill each missing feature value with the mean of its nearest valid neighbours in the same run.

    Windows are ordered by window_start_utc inside each run; the "before" and
    "after" values are the closest earlier and later windows where that feature
    is present. Values are never taken from another run. A value is filled only
    when both neighbours exist, so gaps at a run's start/end and features that
    are absent for a whole run remain NaN.

    Returns the filled copy (original row order) and the number of filled
    values per feature.
    """
    start = pd.to_datetime(data["window_start_utc"], format="ISO8601")
    order = data.assign(_start=start).sort_values(["run_id", "_start"], kind="stable").index
    ordered = data.loc[order, features]
    by_run = ordered.groupby(data.loc[order, "run_id"], sort=False)
    neighbour_mean = (by_run.ffill() + by_run.bfill()) / 2   # NaN unless both sides exist
    filled_mask = ordered.isna() & neighbour_mean.notna()

    result = data.copy()
    result.loc[order, features] = ordered.fillna(neighbour_mean)
    counts = {column: int(n) for column, n in filled_mask.sum().items() if n}
    return result, counts


def prepare(runs: list[str], data_dir: Path) -> dict:
    """Load runs, build the target, interpolate, and drop windows with no measured feature."""
    data, api_cols, sensor_cols = load_dataset(runs, data_dir)
    features = api_cols + sensor_cols
    usable = data[features].notna().any(axis=1)
    raw = data[usable].reset_index(drop=True)
    filled, interpolated = interpolate_missing(data, features)
    filled = filled[usable].reset_index(drop=True)
    y = (filled[TARGET] == "failing").astype(int).to_numpy()
    print(f"{filled['run_id'].nunique()} runs, {len(filled)} windows, {len(features)} features "
          f"({len(api_cols)} API + {len(sensor_cols)} sensor); "
          f"{int((~usable).sum())} windows without any feature dropped")
    remaining = int(filled[features].isna().sum().sum())
    print(f"Interpolated {sum(interpolated.values())} missing values; {remaining} remain missing")
    return {"data": filled, "raw": raw, "X": filled[features], "y": y, "features": features,
            "api_cols": api_cols, "sensor_cols": sensor_cols,
            "missing_values": {"method": "mean of nearest valid previous and next window in the same run",
                               "interpolated_per_feature": interpolated, "remaining_missing": remaining}}


# ---------------------------------------------------------------------------
# Model and evaluation
# ---------------------------------------------------------------------------

def make_model() -> RandomForestClassifier:
    """scikit-learn defaults; random_state for reproducibility, n_jobs for speed only."""
    return RandomForestClassifier(random_state=SEED, n_jobs=-1)


def run_weights(groups: np.ndarray) -> np.ndarray:
    """Sample weights giving every run the same total weight (mean weight 1)."""
    runs, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return (len(groups)/(len(runs)*counts))[inverse]


def failure_probability(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def smooth(data: pd.DataFrame, probability: np.ndarray, windows: int) -> np.ndarray:
    """Trailing mean of each window's probability over the last `windows` windows of its run.

    Uses past windows only, so it gives the same answer live. NaN windows are skipped.
    """
    if windows <= 1:
        return np.asarray(probability, dtype=float)
    start = pd.to_datetime(data["window_start_utc"], format="ISO8601")
    order = data.assign(_start=start).sort_values(["run_id", "_start"], kind="stable").index
    values = pd.Series(probability, index=data.index, dtype=float).loc[order]
    smoothed = values.groupby(data.loc[order, "run_id"]).transform(
        lambda x: x.rolling(windows, min_periods=1).mean())
    return smoothed.reindex(data.index).to_numpy()


def leave_one_run_out(make, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Window probabilities where each run is scored by a model trained on the other runs."""
    probability, skipped = np.full(len(y), np.nan), []
    for run in pd.unique(groups):
        held_out = groups == run
        if len(np.unique(y[~held_out])) < 2:
            skipped.append(run)
            continue
        model = make().fit(X[~held_out], y[~held_out], sample_weight=run_weights(groups[~held_out]))
        probability[held_out] = failure_probability(model, X[held_out])
    return probability, skipped


def memorization_check(make, data: pd.DataFrame, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                       loro_probability: np.ndarray | None = None,
                       unseen_balanced_accuracy: float | None = None) -> dict:
    """Compare accuracy on runs the model has seen with accuracy on unseen runs.

    "Seen": each run is cut into BLOCK_WINDOWS-long time blocks (1 minute) and
    5-fold CV holds out whole blocks, so the model trains on other minutes of
    the same print. Whole blocks are used because neighbouring windows overlap
    by 8 of 10 seconds; holding out single windows would leave near-copies in
    training. "Unseen" is the validation-run score when
    unseen_balanced_accuracy is given, otherwise the leave-one-run-out score
    from loro_probability. A model that learns transferable window patterns
    scores about the same on both; a large gap means it relies on recognising runs.
    """
    start = pd.to_datetime(data["window_start_utc"], format="ISO8601")
    position = data.assign(_start=start).sort_values(["run_id", "_start"]).groupby("run_id").cumcount()
    blocks = data["run_id"].astype(str) + "#" + (position.reindex(data.index) // BLOCK_WINDOWS).astype(str)
    seen_probability = np.full(len(y), np.nan)
    for train_idx, test_idx in GroupKFold(5, shuffle=True, random_state=SEED).split(X, y, blocks):
        model = make().fit(X.iloc[train_idx], y[train_idx], sample_weight=run_weights(groups[train_idx]))
        seen_probability[test_idx] = failure_probability(model, X.iloc[test_idx])
    if unseen_balanced_accuracy is None:
        scored = ~np.isnan(loro_probability)
        unseen = balanced_accuracy_score(y[scored], loro_probability[scored] >= THRESHOLD)
        unseen_source = "leave-one-run-out"
    else:
        unseen, unseen_source = unseen_balanced_accuracy, "validation runs"
    seen = balanced_accuracy_score(y, seen_probability >= THRESHOLD)
    gap = seen - unseen
    verdict = ("memorizing runs: accuracy depends on having seen the run" if gap > 0.15 else
               "some run-specific learning" if gap > 0.05 else
               "learning window patterns that transfer to unseen runs")
    print(f"\nMemorization check (window-level balanced accuracy, no smoothing):")
    print(f"  held-out 1-minute blocks (runs seen)   {seen:.3f}")
    print(f"  {unseen_source + ' (runs unseen)':38s} {unseen:.3f}")
    print(f"  gap {gap:+.3f} -> {verdict}")
    return {"seen_runs_block_split_balanced_accuracy": float(seen),
            "unseen_runs_balanced_accuracy": float(unseen), "unseen_runs_source": unseen_source,
            "gap": float(gap),
            "block_windows": BLOCK_WINDOWS, "verdict": verdict}


def leakage_check(data: pd.DataFrame, y: np.ndarray, api_cols, sensor_cols, features) -> list[str]:
    """Warn when a feature group is present for one class only (a data-collection shortcut)."""
    warnings = []
    for name, columns in (("API", api_cols), ("sensor", sensor_cols)):
        columns = [c for c in columns if c in features]
        if not columns:
            continue
        present = data[columns].notna().any(axis=1).to_numpy()
        rates = {label: float(present[y == value].mean()) if (y == value).any() else 0.0
                 for value, label in ((0, "healthy"), (1, "failing"))}
        if min(rates.values()) == 0 < max(rates.values()):
            only = max(rates, key=rates.get)
            warnings.append(f"{name} features exist only in {only} runs "
                            f"(healthy {rates['healthy']:.0%}, failing {rates['failing']:.0%} of windows). "
                            f"The model can separate classes by whether {name} data was recorded, "
                            f"not by printer condition.")
    return warnings


def prediction_table(data: pd.DataFrame, y, window_probability: np.ndarray,
                     failure_probability_: np.ndarray) -> pd.DataFrame:
    table = data[list(ID_COLUMNS)].copy()
    if y is not None:
        table["true_failing"] = y
    table["window_probability"] = window_probability
    table["failure_probability"] = failure_probability_
    table["predicted_failing"] = (failure_probability_ >= THRESHOLD).astype(int)
    return table


def score(table: pd.DataFrame) -> dict:
    """Window-level metrics plus a per-run summary."""
    t, p = table["true_failing"].to_numpy(), table["predicted_failing"].to_numpy()
    has_both = len(np.unique(t)) == 2
    per_run = table.groupby("run_id").agg(true_failing=("true_failing", "max"),
                                          mean_failure_probability=("failure_probability", "mean"),
                                          fraction_windows_predicted_failing=("predicted_failing", "mean"))
    run_correct = (per_run["mean_failure_probability"] >= THRESHOLD).astype(int) == per_run["true_failing"]
    return {
        "runs": sorted(table["run_id"].unique().tolist()),
        "windows": int(len(table)),
        "classes_present": sorted(int(v) for v in np.unique(t)),
        "accuracy": float(accuracy_score(t, p)),
        "run_accuracy": float(run_correct.mean()),   # run called failing if its mean probability >= threshold
        "precision": float(precision_score(t, p, zero_division=0)) if has_both else None,
        "recall": float(recall_score(t, p, zero_division=0)) if 1 in t else None,
        "f1": float(f1_score(t, p, zero_division=0)) if has_both else None,
        "balanced_accuracy": float(balanced_accuracy_score(t, p)) if has_both else None,
        "roc_auc": float(roc_auc_score(t, table["failure_probability"])) if has_both else None,
        "confusion_matrix": confusion_matrix(t, p, labels=[0, 1]).tolist(),
        "per_run": per_run.reset_index().to_dict(orient="records"),
    }


def report(title: str, metrics: dict) -> None:
    print(f"\n{title} ({metrics['windows']} windows, {len(metrics['runs'])} runs)")
    if len(metrics["classes_present"]) < 2:
        print("  WARNING: only one class present; precision, F1, balanced accuracy and ROC AUC are undefined.")
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "run_accuracy"):
        if metrics.get(key) is not None:
            print(f"  {key:18s} {metrics[key]:.3f}")
    cm = metrics["confusion_matrix"]
    print("  Confusion matrix (rows true, cols predicted) [healthy, failing]:")
    print(f"    healthy {cm[0]}\n    failing {cm[1]}")
    print("  Per run:")
    for row in metrics["per_run"]:
        truth = "failing" if row["true_failing"] else "healthy"
        print(f"    {row['run_id']} ({truth}): mean failure probability {row['mean_failure_probability']:.2f}, "
              f"{row['fraction_windows_predicted_failing']:.0%} of windows predicted failing")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def output_dirs(args) -> tuple[Path, Path]:
    """Artifacts and predictions go to a subfolder named after the dataset folder."""
    return ARTIFACTS/args.data_dir.name, PREDICTIONS/args.data_dir.name


def load_bundle(args) -> dict:
    path = output_dirs(args)[0]/MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the train command first")
    return joblib.load(path)


def save_training(args, d: dict, model, validation: pd.DataFrame, validation_metrics: dict,
                  memorization: dict, warnings: list[str], runs: list[str], missing_runs: list[str],
                  smoothing_windows: int, extra: dict | None = None,
                  validation_runs: list[str] | None = None) -> None:
    """Write the model bundle and the training artifacts (shared by all Random Forest models)."""
    artifacts = output_dirs(args)[0]
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": d["features"], "smoothing_windows": smoothing_windows,
                 "data_dir": str(args.data_dir), "train_runs": runs,
                 "validation_runs": validation_runs or [], "threshold": THRESHOLD,
                 "target": TARGET}, artifacts/MODEL_FILE)
    validation.to_csv(artifacts/"validation_predictions.csv", index=False)
    importance = pd.DataFrame({"feature": d["features"], "importance": model.feature_importances_}
                              ).sort_values("importance", ascending=False)
    importance.to_csv(artifacts/"feature_importance.csv", index=False)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(args.data_dir),
               "train_runs": runs, **({"validation_runs": validation_runs} if validation_runs else {}),
               "split_runs_not_found": missing_runs,
               "target": f"{TARGET} (failing = 1)", "model_parameters": model.get_params(),
               "features": d["features"],
               "sample_weighting": "equal total weight per run", "smoothing_windows": smoothing_windows,
               "threshold": THRESHOLD, **(extra or {}), "missing_values": d["missing_values"],
               "leakage_warnings": warnings, "memorization_check": memorization,
               "validation": validation_metrics}
    (artifacts/"train_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print("\nTop features (impurity importance, final model):")
    for _, row in importance.head(8).iterrows():
        print(f"  {row.feature:45s} {row.importance:.3f}")
    print(f"\nArtifacts written to {artifacts}")


def train(args) -> None:
    """Fit on the train runs, score the validation runs, run the memorization check."""
    runs, missing_train = split_runs(args.split, "train", args.data_dir)
    validation_runs, missing_validation = split_runs(args.split, "validation", args.data_dir)
    overlap = set(runs) & set(validation_runs)
    if overlap:
        raise ValueError(f"Runs listed in both train and validation: {sorted(overlap)}")
    print("Train runs:")
    d = prepare(runs, args.data_dir)
    X, y, groups = d["X"], d["y"], d["data"]["run_id"].to_numpy()
    print(f"Train runs with healthy windows: {len(set(groups[y == 0]))}, with failing windows: "
          f"{len(set(groups[y == 1]))}")
    if len(np.unique(y)) < 2:
        raise ValueError("Training runs contain only one class; record both healthy and failing prints")
    warnings = leakage_check(d["raw"], y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    model = make_model().fit(X, y, sample_weight=run_weights(groups))

    print("Validation runs:")
    v = prepare(validation_runs, args.data_dir)
    if v["features"] != d["features"]:
        raise ValueError("Validation runs have different feature columns from the train runs")
    probability = failure_probability(model, v["X"])
    validation = prediction_table(v["data"], v["y"], probability, probability)
    validation_metrics = score(validation)
    report("Validation (runs not used for training)", validation_metrics)
    unseen = validation_metrics["balanced_accuracy"]
    if unseen is None:
        print("\nMemorization check skipped: validation runs contain only one class.")
        memorization = {"skipped": "validation runs contain only one class"}
    else:
        memorization = memorization_check(make_model, d["data"], X, y, groups,
                                          unseen_balanced_accuracy=unseen)

    save_training(args, d, model, validation, validation_metrics, memorization, warnings,
                  runs, missing_train + missing_validation, smoothing_windows=1,
                  validation_runs=validation_runs)


def test(args) -> None:
    bundle = load_bundle(args)
    runs, missing_runs = split_runs(args.split, "test", args.data_dir)
    overlap = set(runs) & (set(bundle["train_runs"]) | set(bundle.get("validation_runs", [])))
    if overlap:
        raise ValueError(f"Test runs were used for training or validation: {sorted(overlap)}")
    d = prepare(runs, args.data_dir)
    # Same preparation as training; XGBoost trains on raw NaNs and sets interpolate=False.
    data = d["data"] if bundle.get("interpolate", True) else d["raw"]
    window = failure_probability(bundle["model"], data[bundle["features"]])
    result = prediction_table(data, d["y"], window,
                              smooth(data, window, bundle["smoothing_windows"]))
    metrics = score(result)
    report("Held-out test", metrics)
    artifacts = output_dirs(args)[0]
    artifacts.mkdir(parents=True, exist_ok=True)
    result.to_csv(artifacts/"test_predictions.csv", index=False)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(args.data_dir),
               "test_runs": runs, "split_runs_not_found": missing_runs,
               "smoothing_windows": bundle["smoothing_windows"],
               "missing_values": (d["missing_values"] if bundle.get("interpolate", True) else
                                  {"method": "none; XGBoost handles NaN natively"}),
               "test": metrics}
    (artifacts/"test_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print(f"\nArtifacts written to {artifacts}")


def score_windows(bundle: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Score every window of unlabelled feature rows (used by predict and live)."""
    features = bundle["features"]
    measured = data[features].notna().any(axis=1).to_numpy()
    # Same preparation as training; XGBoost trains on raw NaNs and sets interpolate=False.
    filled = interpolate_missing(data, features)[0] if bundle.get("interpolate", True) else data
    window = np.full(len(data), np.nan)
    if measured.any():
        window[measured] = failure_probability(bundle["model"], filled.loc[measured, features])
    smoothed = smooth(data, window, bundle["smoothing_windows"])
    out = data[list(ID_COLUMNS)].copy()
    out["window_probability"] = window
    out["failure_probability"] = smoothed
    out["printer_health_predicted"] = np.where(np.isnan(smoothed), "unknown",
                                               np.where(smoothed >= THRESHOLD, "failing", "healthy"))
    out["status"] = np.where(measured, "scored", "insufficient_data")
    return out


def format_probability(probability: float) -> str:
    """How predict and live print a failure probability; model scripts may replace it."""
    return "   n/a" if np.isnan(probability) else f"{probability:.2f}"


def predict(args) -> None:
    bundle = load_bundle(args)
    data, _, _ = load_features(args.data_dir/args.run)
    table = score_windows(bundle, data)
    print(f"{args.run}: mean failure probability {format_probability(table['failure_probability'].mean())}, "
          f"{(table['printer_health_predicted'] == 'failing').mean():.0%} of windows predicted failing "
          f"(smoothed over {bundle['smoothing_windows']} windows; probabilities are not calibrated)")
    predictions = output_dirs(args)[1]
    predictions.mkdir(parents=True, exist_ok=True)
    path = predictions/f"{args.run}_predictions.csv"
    table.to_csv(path, index=False)
    print(f"Saved {path}")


def live_output(table: pd.DataFrame) -> pd.DataFrame:
    """Columns written to the live CSV; model scripts may replace it."""
    return table


def latest_run(data_dir: Path) -> Path:
    runs = sorted((p for p in data_dir.glob("run_*") if (p/"features"/"api_features.csv").exists()),
                  key=lambda p: int(p.name[4:]))
    if not runs:
        raise FileNotFoundError(f"No recording found in {data_dir}; start python run_pipeline.py first")
    return runs[-1]


def live(args, bundle: dict | None = None, destination: Path | None = None) -> None:
    """Score each new window of a run while run_pipeline.py is still recording it.

    Other model scripts can pass their own bundle (model, features,
    smoothing_windows) and output folder.
    """
    bundle = bundle or load_bundle(args)
    run_dir = args.data_dir/args.run if args.run else latest_run(args.data_dir)
    destination = destination or output_dirs(args)[1]/"live"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination/f"{run_dir.name}_live_predictions.csv"
    seen = set(pd.read_csv(path)["window_id"]) if path.exists() else set()
    existing_columns = list(pd.read_csv(path, nrows=0).columns) if path.exists() else None
    print(f"Live scoring {run_dir} every {args.interval:g} s (smoothing {bundle['smoothing_windows']} windows). "
          f"Ctrl+C to stop.\nWriting {path}")
    try:
        while True:
            try:
                data, _, _ = load_features(run_dir, complete_only=True)
            except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
                data = None   # files not created yet or a row is mid-write; try again next cycle
            if data is not None and len(data):
                table = score_windows(bundle, data)
                new = table[~table["window_id"].isin(seen)].copy()
                if len(new):
                    now = datetime.now(timezone.utc)
                    new["scored_utc"] = now.isoformat()
                    new["latency_s"] = (now - pd.to_datetime(new["window_end_utc"], format="ISO8601",
                                                             utc=True)).dt.total_seconds().round(3)
                    out = live_output(new)
                    if existing_columns is not None and list(out.columns) != existing_columns:
                        raise ValueError(f"{path} has different columns from this model's live output; "
                                         "move or rename it, then start live again")
                    out.to_csv(path, mode="a", header=not path.exists(), index=False)
                    seen.update(new["window_id"])
                    for _, row in new.iterrows():
                        probability = format_probability(row["failure_probability"])
                        print(f"{row['window_id']} {row['window_end_utc']}  failure probability {probability}  "
                              f"-> {row['printer_health_predicted'].upper()}"
                              f"{'' if row['status'] == 'scored' else '  (insufficient data)'}", flush=True)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    print(f"Stopped; {len(seen)} windows scored, saved in {path}")


def add_live_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run", help="run folder name (default: the newest run in --data-dir)")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between checks (default: 2)")
    parser.add_argument("--once", action="store_true", help="score the windows written so far and exit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=FINAL_RUNS_DIR,
                        help="folder of run_NNNN directories (default: data/final_runs)")
    common.add_argument("--split", type=Path, default=None,
                        help="split JSON with train, validation and test runs (default: <data-dir>/split.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", parents=[common],
                   help="fit on train runs, score validation runs, memorization check"
                   ).set_defaults(func=train)
    sub.add_parser("test", parents=[common],
                   help="score the held-out test runs with the trained model").set_defaults(func=test)
    p = sub.add_parser("predict", parents=[common], help="score every window of one finished run")
    p.add_argument("--run", required=True, help="run folder name, e.g. run_0012")
    p.set_defaults(func=predict)
    p = sub.add_parser("live", parents=[common], help="score new windows of a run while it is recorded")
    add_live_arguments(p)
    p.set_defaults(func=live)
    args = parser.parse_args()
    args.split = args.split or args.data_dir/"split.json"
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
