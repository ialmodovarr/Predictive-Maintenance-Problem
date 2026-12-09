#!/usr/bin/env python3
"""Random Forest recommended model: validated leaf size and time smoothing.

Run from the project root:
    python models/random_forest_rec/random_forest_rec.py train
    python models/random_forest_rec/random_forest_rec.py test
    python models/random_forest_rec/random_forest_rec.py predict --run run_0012
    python models/random_forest_rec/random_forest_rec.py live

Same data (data/final_runs), printer_health target, all 28 window features,
run-balanced weights, missing-value interpolation, split, evaluation, live
scoring and output files as models/random_forest/random_forest.py (imported).
Differences:

1. Forest: scikit-learn defaults except min_samples_leaf, chosen from
   LEAF_GRID. Larger leaves stop trees from isolating single runs' windows.
2. Smoothing: each window's failure probability is averaged with the previous
   windows of the same run (trailing mean over SMOOTHING_GRID windows; one
   window starts every 2 s). Uses past windows only, so live scores match.

min_samples_leaf and the smoothing length are chosen by leave-one-run-out
validation on the train_validation runs only (highest balanced accuracy, then
run accuracy, then the larger leaf). The test runs are never used for any
choice. The full validation grid is saved to model_selection.csv.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent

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


def make_model(min_samples_leaf: int = 20) -> RandomForestClassifier:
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


def train(args) -> None:
    runs, missing_runs = base.split_runs(args.split, "train_validation", args.data_dir)
    d = base.prepare(runs, args.data_dir)
    X, y, data, groups = d["X"], d["y"], d["data"], d["data"]["run_id"].to_numpy()
    print(f"Runs per class: healthy {len(set(groups[y == 0]))}, failing {len(set(groups[y == 1]))}")
    if len(np.unique(y)) < 2:
        raise ValueError("Training runs contain only one class; record both healthy and failing prints")
    warnings = base.leakage_check(d["raw"], y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    # Leave-one-run-out probabilities for every leaf size; smoothing is applied afterwards.
    rows, by_leaf, skipped = [], {}, []
    for leaf in LEAF_GRID:
        probability, skipped = base.leave_one_run_out(lambda: make_model(leaf), X, y, groups)
        by_leaf[leaf] = probability
        scored = ~np.isnan(probability)
        for windows in SMOOTHING_GRID:
            smoothed = base.smooth(data[scored], probability[scored], windows)
            m = base.score(base.prediction_table(data[scored], y[scored], probability[scored], smoothed))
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

    probability = by_leaf[leaf]
    scored = ~np.isnan(probability)
    validation = base.prediction_table(data[scored], y[scored], probability[scored],
                                       base.smooth(data[scored], probability[scored], windows))
    validation_metrics = {**base.score(validation), "skipped_runs": skipped}
    base.report("Leave-one-run-out validation (selected settings)", validation_metrics)
    memorization = base.memorization_check(lambda: make_model(leaf), data, X, y, groups, probability)

    model = make_model(leaf).fit(X, y, sample_weight=base.run_weights(groups))
    base.save_training(args, d, model, validation, validation_metrics, memorization, warnings,
                       runs, missing_runs, smoothing_windows=windows,
                       extra={"selection": {"criterion": "leave-one-run-out balanced accuracy, then run accuracy",
                                            "min_samples_leaf_grid": list(LEAF_GRID),
                                            "smoothing_grid": list(SMOOTHING_GRID), "results": rows}})
    selection.to_csv(base.output_dirs(args)[0]/"model_selection.csv", index=False)


# The base command-line interface dispatches train to this function; test,
# predict and live come from the base script and use the saved smoothing length.
base.train = train
base.make_model = make_model

if __name__ == "__main__":
    base.main()
