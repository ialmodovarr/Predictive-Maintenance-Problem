#!/usr/bin/env python3
"""Random Forest model 3: variability features, validated leaf size and time smoothing.

Run from the project root:
    python models/random_forest_rec/random_forest_rec.py train
    python models/random_forest_rec/random_forest_rec.py test
    python models/random_forest_rec/random_forest_rec.py predict --run run_0012

Same data, target, missing-value interpolation, train/test split and output
files as models/random_forest/random_forest.py (imported). Differences:

1. Features: the 7 "level" features are dropped (DROPPED_FEATURES). They vary
   mostly between runs (temperature set points, typical speeds, resonance
   frequencies), so the forest used them to recognise individual runs instead
   of nozzle condition. The 21 remaining features describe variability
   (std, slope, rms, peak-to-peak, kurtosis, filament stalls), which is where
   the nozzle fault shows up.
2. Forest: scikit-learn defaults except min_samples_leaf, chosen from
   LEAF_GRID. Larger leaves stop trees from isolating single runs' windows.
3. Smoothing: each window's failure probability is averaged with the previous
   windows of the same run (trailing mean, SMOOTHING_GRID windows; one window
   starts every 2 s). Uses past windows only, so it also works live.

min_samples_leaf and the smoothing length are chosen by leave-one-run-out
validation on the train_validation runs only (highest balanced accuracy, then
run accuracy). The test runs are never used for any choice. The full
validation grid is saved to artifacts/model_selection.csv.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent

DROPPED_FEATURES = (
    "api_extruder_temperature_mean", "thermocouple_temperature_mean",
    "api_head_velocity_mean", "filament_velocity_mean",
    "accel_x_dominant_frequency", "accel_y_dominant_frequency", "accel_z_dominant_frequency",
)
LEAF_GRID = (1, 20, 50)              # min_samples_leaf candidates
SMOOTHING_GRID = (1, 30, 60, 150)    # windows: none, 1 min, 2 min, 5 min


def _load_base_module():
    """Import the base Random Forest script by path (models/ is not a package)."""
    path = HERE.parent/"random_forest"/"random_forest.py"
    spec = importlib.util.spec_from_file_location("random_forest_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base_module()
base.ARTIFACTS = HERE/"artifacts"
base.PREDICTIONS = HERE/"predictions"
base.__doc__ = __doc__


def make_model(min_samples_leaf: int) -> RandomForestClassifier:
    """scikit-learn defaults except the validated min_samples_leaf."""
    return RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        bootstrap=True,
        ccp_alpha=0.0,
        class_weight=None,
        random_state=base.SEED,
        n_jobs=-1,
    )


def prepare(runs: list[str], data_dir: Path) -> dict:
    d = base.prepare(runs, data_dir)
    d["features"] = [c for c in d["features"] if c not in DROPPED_FEATURES]
    d["X"] = d["data"][d["features"]]
    print(f"Using {len(d['features'])} variability features ({len(DROPPED_FEATURES)} level features dropped)")
    return d


def smooth(data: pd.DataFrame, probability: np.ndarray, windows: int) -> np.ndarray:
    """Trailing mean of each window's probability over the last `windows` windows of its run."""
    start = pd.to_datetime(data["window_start_utc"], format="ISO8601")
    order = data.assign(_start=start).sort_values(["run_id", "_start"], kind="stable").index
    values = pd.Series(probability, index=data.index).loc[order]
    smoothed = values.groupby(data.loc[order, "run_id"]).transform(
        lambda x: x.rolling(windows, min_periods=1).mean())
    return smoothed.reindex(data.index).to_numpy()


def table(data: pd.DataFrame, y, raw: np.ndarray, windows: int) -> pd.DataFrame:
    out = base.prediction_table(data, y, smooth(data, raw, windows))
    out.insert(out.columns.get_loc("failure_probability"), "window_probability", raw)
    return out


def train(args) -> None:
    runs, missing_runs = base.split_runs(args.split, "train_validation", args.data_dir)
    d = prepare(runs, args.data_dir)
    X, y, data, groups = d["X"], d["y"], d["data"], d["data"]["run_id"].to_numpy()
    warnings = base.leakage_check(d["raw"], y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    # Leave-one-run-out probabilities for every leaf size; smoothing is applied afterwards.
    rows, raw_by_leaf = [], {}
    for leaf in LEAF_GRID:
        raw = np.full(len(data), np.nan)
        for run in pd.unique(groups):
            held_out = groups == run
            if len(np.unique(y[~held_out])) < 2:
                continue
            model = make_model(leaf).fit(X[~held_out], y[~held_out])
            raw[held_out] = base.failure_probability(model, X[held_out])
        raw_by_leaf[leaf] = raw
        evaluated = ~np.isnan(raw)
        for windows in SMOOTHING_GRID:
            m = base.score(table(data[evaluated], y[evaluated], raw[evaluated], windows))
            rows.append({"min_samples_leaf": leaf, "smoothing_windows": windows,
                         "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"],
                         "run_accuracy": m["run_accuracy"], "roc_auc": m["roc_auc"]})
            print(f"  leaf {leaf:3d}, smoothing {windows:3d} windows: balanced accuracy "
                  f"{m['balanced_accuracy']:.3f}, run accuracy {m['run_accuracy']:.3f}")
    selection = pd.DataFrame(rows)
    best = selection.sort_values(["balanced_accuracy", "run_accuracy", "min_samples_leaf"],
                                 ascending=False).iloc[0]
    leaf, windows = int(best["min_samples_leaf"]), int(best["smoothing_windows"])
    print(f"Selected min_samples_leaf={leaf}, smoothing={windows} windows ({windows*2} s)")

    raw = raw_by_leaf[leaf]
    evaluated = ~np.isnan(raw)
    validation = table(data[evaluated], y[evaluated], raw[evaluated], windows)
    validation_metrics = {**base.score(validation),
                          "skipped_runs": sorted(set(groups[~evaluated]))}
    base.report("Leave-one-run-out validation (selected settings)", validation_metrics)

    model = make_model(leaf).fit(X, y)
    base.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": d["features"], "smoothing_windows": windows,
                 "data_dir": str(args.data_dir), "train_runs": runs, "threshold": base.THRESHOLD},
                base.ARTIFACTS/base.MODEL_FILE)
    validation.to_csv(base.ARTIFACTS/"validation_predictions.csv", index=False)
    selection.to_csv(base.ARTIFACTS/"model_selection.csv", index=False)
    importance = pd.DataFrame({"feature": d["features"], "importance": model.feature_importances_}
                              ).sort_values("importance", ascending=False)
    importance.to_csv(base.ARTIFACTS/"feature_importance.csv", index=False)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(args.data_dir),
               "train_runs": runs, "split_runs_not_found": missing_runs,
               "target": "failing = any of nozzle/feeder/motion labelled failing",
               "model_parameters": model.get_params(), "features": d["features"],
               "dropped_features": list(DROPPED_FEATURES),
               "smoothing_windows": windows, "threshold": base.THRESHOLD,
               "selection": {"criterion": "leave-one-run-out balanced accuracy, then run accuracy",
                             "min_samples_leaf_grid": list(LEAF_GRID),
                             "smoothing_grid": list(SMOOTHING_GRID), "results": rows},
               "missing_values": d["missing_values"], "leakage_warnings": warnings,
               "validation": validation_metrics}
    (base.ARTIFACTS/"train_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print("\nTop features (impurity importance, final model):")
    for _, row in importance.head(8).iterrows():
        print(f"  {row.feature:45s} {row.importance:.3f}")
    print(f"\nArtifacts written to {base.ARTIFACTS}")


def test(args) -> None:
    bundle = base.load_bundle()
    runs, missing_runs = base.split_runs(args.split, "test", args.data_dir)
    overlap = set(runs) & set(bundle["train_runs"])
    if overlap:
        raise ValueError(f"Test runs were used for training: {sorted(overlap)}")
    d = prepare(runs, args.data_dir)
    raw = base.failure_probability(bundle["model"], d["data"][bundle["features"]])
    result = table(d["data"], d["y"], raw, bundle["smoothing_windows"])
    metrics = base.score(result)
    base.report("Held-out test", metrics)
    base.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    result.to_csv(base.ARTIFACTS/"test_predictions.csv", index=False)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_dir": str(args.data_dir),
               "test_runs": runs, "split_runs_not_found": missing_runs,
               "smoothing_windows": bundle["smoothing_windows"],
               "missing_values": d["missing_values"], "test": metrics}
    (base.ARTIFACTS/"test_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf8")
    print(f"\nArtifacts written to {base.ARTIFACTS}")


def predict(args) -> None:
    bundle = base.load_bundle()
    d = prepare([args.run], args.data_dir)
    raw = base.failure_probability(bundle["model"], d["data"][bundle["features"]])
    result = table(d["data"], None, raw, bundle["smoothing_windows"])
    print(f"{args.run}: mean failure probability {result['failure_probability'].mean():.2f}, "
          f"{result['predicted_failing'].mean():.0%} of windows predicted failing "
          f"(smoothed over {bundle['smoothing_windows']} windows; not calibrated)")
    base.PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path = base.PREDICTIONS/f"{args.run}_predictions.csv"
    result.to_csv(path, index=False)
    print(f"Saved {path}")


# The base command-line interface dispatches to these functions.
base.train, base.test, base.predict = train, test, predict

if __name__ == "__main__":
    base.main()
