#!/usr/bin/env python3
"""Random Forest printer-failure model: one model, probability of failure per window.

Run from the project root:
    python models/random_forest/random_forest.py train               # validate + fit on train_validation runs
    python models/random_forest/random_forest.py test                # score the held-out test runs
    python models/random_forest/random_forest.py predict --run run_0012

Data (default data/mock_runs, split from data/mock_metadata/split.json):
- Each run's features/api_features.csv and features/sensor_features.csv are
  joined on run_id + window_id into ONE row per 10-second window holding all
  API and sensor features. Window times and labels are checked to agree.
- Target: failing = 1 if the print is labelled failing for any component
  (nozzle, feeder or motion), else 0. The model outputs failure_probability.
- Runs listed in split.json but absent on disk are skipped with a message.

Missing values: a missing feature value is replaced by the mean of the nearest
valid value before and after it in the same run. Gaps at a run's start/end, or
features never recorded in a run, stay NaN; the forest handles NaN natively.

Model: scikit-learn RandomForestClassifier with default hyperparameters. Only
random_state (reproducibility) and n_jobs (speed) are set.

Mock results show workflow behaviour under simulated assumptions; they do not
establish real-world fault-detection performance (MOCK_RUNS.md).

The functions TARGETS, ID_COLUMNS, load_dataset, select_features and
print_metrics are also imported by models/xgboost/xgboost_model.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT/"data"/"runs"
MOCK_RUNS_DIR = ROOT/"data"/"mock_runs"
SPLIT_FILE = ROOT/"data"/"mock_metadata"/"split.json"
ARTIFACTS = Path(__file__).resolve().parent/"artifacts"
PREDICTIONS = Path(__file__).resolve().parent/"predictions"
MODEL_FILE = "failure_model.joblib"

TARGETS = ("nozzle_health", "feeder_health", "motion_system_health")
ID_COLUMNS = ("run_id", "window_id", "window_start_utc", "window_end_utc")
NON_FEATURES = {*ID_COLUMNS, *TARGETS, "processing_delay_s", "diagnostics"}
SEED = 42
THRESHOLD = 0.5   # failure_probability >= 0.5 -> predicted failing (same as model.predict)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def feature_version(run_dir: Path) -> int | None:
    try:
        return json.loads((run_dir/"settings.json").read_text(encoding="utf-8-sig")).get("feature_version")
    except (OSError, json.JSONDecodeError):
        return None


def load_run(run_dir: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """One row per window: ids, labels, API features and sensor features."""
    api = pd.read_csv(run_dir/"features"/"api_features.csv")
    sensor = pd.read_csv(run_dir/"features"/"sensor_features.csv")
    api_cols = [c for c in api.columns if c not in NON_FEATURES]
    sensor_cols = [c for c in sensor.columns if c not in NON_FEATURES]

    merged = api.merge(sensor, on=["run_id", "window_id"], suffixes=("", "_sensor"),
                       validate="one_to_one")
    if len(merged) != len(api) or len(merged) != len(sensor):
        raise ValueError(f"{run_dir.name}: API and sensor feature files have different windows")
    for column in ("window_start_utc", "window_end_utc", *TARGETS):
        if not merged[column].equals(merged[column+"_sensor"]):
            raise ValueError(f"{run_dir.name}: {column} differs between API and sensor files")

    labels = pd.read_csv(run_dir/"labels"/"print_labels.csv").iloc[0]
    for target in TARGETS:
        if not (merged[target] == labels[target]).all():
            raise ValueError(f"{run_dir.name}: feature-file {target} disagrees with print_labels.csv")

    keep = [*ID_COLUMNS, *TARGETS, *api_cols, *sensor_cols]
    return merged[keep], api_cols, sensor_cols


def load_dataset(run_names: list[str] | None,
                 data_dir: Path = RUNS_DIR) -> tuple[pd.DataFrame, list[str], list[str]]:
    run_dirs = sorted(p for p in data_dir.glob("run_*") if (p/"features").is_dir())
    if run_names:
        run_dirs = [data_dir/name for name in run_names]
        versions = {feature_version(d) for d in run_dirs}
        if len(versions) > 1:
            raise ValueError(f"Selected runs mix feature versions {sorted(versions, key=str)}; "
                             "features are not comparable across versions")
    else:
        newest = max(v for v in map(feature_version, run_dirs) if v is not None)
        skipped = [d.name for d in run_dirs if feature_version(d) != newest]
        run_dirs = [d for d in run_dirs if feature_version(d) == newest]
        if skipped:
            print(f"Using feature_version {newest} runs; skipping older-format runs: {', '.join(skipped)}")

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
    """Used by the XGBoost script; the Random Forest always uses all features."""
    columns = {"api": api_cols, "sensor": sensor_cols, "all": api_cols + sensor_cols}[group]
    unknown = set(exclude) - set(columns)
    if unknown:
        raise ValueError(f"--exclude names unknown features: {sorted(unknown)}")
    return [c for c in columns if c not in exclude]


def split_runs(split_file: Path, part: str, data_dir: Path) -> tuple[list[str], list[str]]:
    """Run names of one split part that exist on disk, and those that are missing."""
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
    """Load runs, build the failure target, interpolate, and drop windows with no measured feature."""
    data, api_cols, sensor_cols = load_dataset(runs, data_dir)
    features = api_cols + sensor_cols
    usable = data[features].notna().any(axis=1)
    raw = data[usable].reset_index(drop=True)
    filled, interpolated = interpolate_missing(data, features)
    filled = filled[usable].reset_index(drop=True)
    y = (filled[list(TARGETS)] == "failing").any(axis=1).astype(int).to_numpy()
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


def failure_probability(model: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def leakage_check(data: pd.DataFrame, y: np.ndarray, api_cols, sensor_cols, features) -> list[str]:
    """Warn when a feature group is present for one class only (a data-collection shortcut)."""
    warnings = []
    for name, columns in (("API", api_cols), ("sensor", sensor_cols)):
        columns = [c for c in columns if c in features]
        if not columns:
            continue
        present = data[columns].notna().any(axis=1).to_numpy()
        rates = {label: float(present[y == value].mean()) for value, label in ((0, "healthy"), (1, "failing"))}
        if min(rates.values()) == 0 < max(rates.values()):
            only = max(rates, key=rates.get)
            warnings.append(f"{name} features exist only in {only} runs "
                            f"(healthy {rates['healthy']:.0%}, failing {rates['failing']:.0%} of windows). "
                            f"The model can separate classes by whether {name} data was recorded, "
                            f"not by component condition.")
    return warnings


def prediction_table(data: pd.DataFrame, y: np.ndarray | None, probability: np.ndarray) -> pd.DataFrame:
    table = data[list(ID_COLUMNS)].copy()
    if y is not None:
        table["true_failing"] = y
    table["failure_probability"] = probability
    table["predicted_failing"] = (probability >= THRESHOLD).astype(int)
    return table


def score(table: pd.DataFrame) -> dict:
    """Window-level metrics plus a per-run summary."""
    t, p = table["true_failing"].to_numpy(), table["predicted_failing"].to_numpy()
    has_both = len(np.unique(t)) == 2
    per_run = table.groupby("run_id").agg(true_failing=("true_failing", "first"),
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


def print_metrics(target: str, metrics: dict) -> None:
    """Report format used by the XGBoost script (per-label leave-one-run-out metrics)."""
    print(f"\n  Leave-one-run-out evaluation ({metrics['windows'] if metrics.get('windows') else 0} windows)")
    if metrics["skipped_runs"]:
        print(f"  Not evaluable (training runs would contain one class only): {', '.join(metrics['skipped_runs'])}")
    if not metrics["evaluated_runs"]:
        print("  No run could be evaluated.")
        return
    if len(metrics["classes_in_evaluation"]) < 2:
        print("  WARNING: evaluated windows contain only one class; precision, F1 and "
              "balanced accuracy are undefined. This is not evidence of real performance.")
    for key in ("precision", "recall", "f1", "balanced_accuracy"):
        if metrics[key] is not None:
            print(f"  {key:18s} {metrics[key]:.3f}")
    cm = metrics["confusion_matrix"]
    print("  Confusion matrix (rows true, cols predicted) [healthy, failing]:")
    print(f"    healthy {cm[0]}\n    failing {cm[1]}")
    print("  Per held-out run:")
    for row in metrics["per_run"]:
        truth = "failing" if row["true"] else "healthy"
        print(f"    {row['run_id']} ({truth}): {row['fraction_predicted_failing']:.0%} of windows predicted failing, "
              f"mean score {row['mean_failing_score']:.2f}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def load_bundle() -> dict:
    path = ARTIFACTS/MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the train command first")
    return joblib.load(path)


def train(args) -> None:
    runs, missing_runs = split_runs(args.split, "train_validation", args.data_dir)
    d = prepare(runs, args.data_dir)
    X, y, groups = d["X"], d["y"], d["data"]["run_id"].to_numpy()
    print(f"Runs per class: healthy {len(set(groups[y == 0]))}, failing {len(set(groups[y == 1]))}")
    warnings = leakage_check(d["raw"], y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    # Leave-one-run-out validation: each run is scored by a model that never saw it.
    folds, skipped = [], []
    for run in pd.unique(groups):
        held_out = groups == run
        if len(np.unique(y[~held_out])) < 2:
            skipped.append(run)
            continue
        model = make_model().fit(X[~held_out], y[~held_out])
        folds.append(prediction_table(d["data"][held_out], y[held_out],
                                      failure_probability(model, X[held_out])))
    validation = pd.concat(folds, ignore_index=True)
    validation_metrics = {**score(validation), "skipped_runs": skipped}
    report("Leave-one-run-out validation", validation_metrics)

    # Final model on all train_validation runs.
    model = make_model().fit(X, y)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": d["features"], "data_dir": str(args.data_dir),
                 "train_runs": runs, "threshold": THRESHOLD}, ARTIFACTS/MODEL_FILE)
    validation.to_csv(ARTIFACTS/"validation_predictions.csv", index=False)
    importance = pd.DataFrame({"feature": d["features"], "importance": model.feature_importances_}
                              ).sort_values("importance", ascending=False)
    importance.to_csv(ARTIFACTS/"feature_importance.csv", index=False)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(args.data_dir),
               "train_runs": runs, "split_runs_not_found": missing_runs,
               "target": "failing = any of nozzle/feeder/motion labelled failing",
               "model_parameters": model.get_params(), "features": d["features"],
               "missing_values": d["missing_values"], "leakage_warnings": warnings,
               "validation": validation_metrics}
    (ARTIFACTS/"train_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print("\nTop features (impurity importance, final model):")
    for _, row in importance.head(8).iterrows():
        print(f"  {row.feature:45s} {row.importance:.3f}")
    print(f"\nArtifacts written to {ARTIFACTS}")


def test(args) -> None:
    bundle = load_bundle()
    runs, missing_runs = split_runs(args.split, "test", args.data_dir)
    overlap = set(runs) & set(bundle["train_runs"])
    if overlap:
        raise ValueError(f"Test runs were used for training: {sorted(overlap)}")
    d = prepare(runs, args.data_dir)
    table = prediction_table(d["data"], d["y"], failure_probability(bundle["model"], d["X"][bundle["features"]]))
    metrics = score(table)
    report("Held-out test", metrics)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(ARTIFACTS/"test_predictions.csv", index=False)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(args.data_dir),
               "test_runs": runs, "split_runs_not_found": missing_runs,
               "missing_values": d["missing_values"], "test": metrics}
    (ARTIFACTS/"test_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print(f"\nArtifacts written to {ARTIFACTS}")


def predict(args) -> None:
    bundle = load_bundle()
    d = prepare([args.run], args.data_dir)
    table = prediction_table(d["data"], None, failure_probability(bundle["model"], d["X"][bundle["features"]]))
    print(f"{args.run}: mean failure probability {table['failure_probability'].mean():.2f}, "
          f"{table['predicted_failing'].mean():.0%} of windows predicted failing "
          f"(probabilities are forest vote shares, not calibrated)")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS/f"{args.run}_predictions.csv"
    table.to_csv(path, index=False)
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=MOCK_RUNS_DIR,
                        help="folder of run_NNNN directories (default: data/mock_runs)")
    common.add_argument("--split", type=Path, default=SPLIT_FILE,
                        help="split.json with train_validation and test run lists")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", parents=[common],
                   help="leave-one-run-out validation, then fit the final model").set_defaults(func=train)
    sub.add_parser("test", parents=[common],
                   help="score the held-out test runs with the trained model").set_defaults(func=test)
    p = sub.add_parser("predict", parents=[common], help="score every window of one run")
    p.add_argument("--run", required=True, help="run folder name, e.g. run_0012")
    p.set_defaults(func=predict)
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
