#!/usr/bin/env python3
"""Random Forest demo model: random-searched hyperparameters, trained on every recorded run.

Run from the project root:
    python models/random_forest_demo/random_forest_demo.py train               # search (40 candidates) + final fit
    python models/random_forest_demo/random_forest_demo.py train --n-iter 100  # more candidates
    python models/random_forest_demo/random_forest_demo.py live                # during a demo print
    python models/random_forest_demo/random_forest_demo.py predict --run run_0028

For demo day, where the same print jobs are printed again. The model is fitted
on all runs in split.json (train + validation + test), so it has seen every
recorded job. A re-print is still a new run with new sensor data, so the
expected demo performance is estimated by 4-fold cross-validation over whole
runs (stratified by run label, seed 42): each run is scored by a model that did
not see it. That estimate, not a score on seen windows, is what train reports.

Random search (seed 42) over SEARCH_SPACE, as in models/xgboost_demo. Every
candidate is scored by the same 4 run folds; the candidate with the highest
out-of-fold window balanced accuracy is selected (ties: higher ROC AUC), and
every candidate is saved to search_results.csv. random_state is fixed at 42
rather than searched: searching seeds would only select a lucky seed. The
decision threshold stays at 0.5.

Because the reported estimate comes from the same folds used to pick the
candidate, it is somewhat optimistic. There is no unseen test set, so this
model's results must not be reported as held-out test performance; use the
models trained on the split for that. Without --holdout-test the test command
refuses to run because every test run is a training run.

With --holdout-test, train uses only the train + validation runs of split.json
and writes to artifacts_holdout/ and predictions_holdout/, leaving the
all-runs demo model untouched; test then scores the held-out test runs once:
    python models/random_forest_demo/random_forest_demo.py train --holdout-test
    python models/random_forest_demo/random_forest_demo.py test --holdout-test
Outputs go to models/random_forest_demo/artifacts/ and .../predictions/.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold

HERE = Path(__file__).resolve().parent
N_FOLDS = 4
DEFAULT_N_ITER = 40
HOLDOUT_TEST = False   # set by --holdout-test
THRESHOLD = 0.55

SEARCH_SPACE = {
    "n_estimators": [100, 200, 300, 500, 800],
    "max_depth": [3, 5, 8, 12, None],
    "min_samples_split": [2, 5, 10, 20, 50],             # windows a node needs before it may split
    "min_samples_leaf": [1, 2, 5, 10, 20, 50],           # windows each leaf must cover
    "ccp_alpha": [0.0, 0.0001, 0.001, 0.005, 0.01],      # cost-complexity pruning strength
    "class_weight": [None, "balanced", "balanced_subsample"],
    "criterion": ["gini", "entropy"],                    # "log_loss" is identical to "entropy" in sklearn
    "max_features": ["sqrt", "log2", 0.3, 0.5, None],    # features tried per split (None: all 28)
    "bootstrap": [True, False],
    "random_state": [42],                                # fixed for reproducibility, not tuned
}


def _load_module(name: str, path: Path):
    """Import a model script by path (models/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_module("random_forest_base", HERE.parent/"random_forest"/"random_forest.py")


def make_model(params: dict) -> RandomForestClassifier:
    """RandomForestClassifier from one search candidate; n_jobs affects speed only."""
    return RandomForestClassifier(**params, n_jobs=-1)


def all_runs(args) -> tuple[list[str], list[str]]:
    """Runs listed in the split that exist on disk: all parts, or train + validation with --holdout-test."""
    if not args.split.exists():
        raise FileNotFoundError(f"{args.split} not found; create it with: python -m pipeline.final_split")
    split = json.loads(args.split.read_text(encoding="utf-8-sig"))
    parts = ("train", "validation") if HOLDOUT_TEST else ("train", "validation", "test")
    listed = sorted({run for part in parts for run in split[part]})
    present = [r for r in listed if (args.data_dir/r/"features").is_dir()]
    missing = [r for r in listed if r not in present]
    if missing:
        print(f"Skipping runs not found in {args.data_dir}: {', '.join(missing)}")
    return present, missing


def run_folds(groups: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Boolean window masks (fit, score) for 4 folds of whole runs, stratified by run label."""
    runs = np.array(sorted(set(groups)))
    run_label = np.array([int(y[groups == run].max()) for run in runs])   # failing if any window fails
    if min(np.bincount(run_label, minlength=2)) < N_FOLDS:
        raise ValueError(f"{N_FOLDS}-fold run CV needs at least {N_FOLDS} runs of each class")
    return [(np.isin(groups, runs[f]), np.isin(groups, runs[s]))
            for f, s in StratifiedKFold(N_FOLDS, shuffle=True, random_state=base.SEED).split(runs, run_label)]


def out_of_fold(params: dict, X, y: np.ndarray, groups: np.ndarray, folds) -> np.ndarray:
    """Each window's failure probability from a fold model that never saw its run."""
    probability = np.full(len(y), np.nan)
    for fit, score in folds:
        model = make_model(params).fit(X[fit], y[fit], sample_weight=base.run_weights(groups[fit]))
        probability[score] = base.failure_probability(model, X[score])
    return probability


def train(args, n_iter: int = DEFAULT_N_ITER) -> None:
    runs, missing_runs = all_runs(args)
    d = base.prepare(runs, args.data_dir)
    X, y, data, groups = d["X"], d["y"], d["data"], d["data"]["run_id"].to_numpy()
    print(f"Runs per class: healthy {len(set(groups[y == 0]))}, failing {len(set(groups[y == 1]))}")
    if len(np.unique(y)) < 2:
        raise ValueError("Runs contain only one class; record both healthy and failing prints")
    warnings = base.leakage_check(d["raw"], y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    folds = run_folds(groups, y)
    candidates = list(ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=base.SEED))
    print(f"\nRandom search: {len(candidates)} candidates x {N_FOLDS} run folds")
    rows, probabilities = [], []
    for i, params in enumerate(candidates):
        probability = out_of_fold(params, X, y, groups, folds)
        predicted = probability >= base.THRESHOLD
        row = {"candidate": i, **params,
               "balanced_accuracy": balanced_accuracy_score(y, predicted),
               "f1": f1_score(y, predicted, zero_division=0), "roc_auc": roc_auc_score(y, probability)}
        rows.append(row)
        probabilities.append(probability)
        print(f"  [{i + 1:3d}/{len(candidates)}] balanced accuracy {row['balanced_accuracy']:.3f}, "
              f"ROC AUC {row['roc_auc']:.3f}  {params}", flush=True)
    table = pd.DataFrame(rows).sort_values(["balanced_accuracy", "roc_auc"], ascending=False, kind="stable")
    best_index = int(table.iloc[0]["candidate"])
    best = candidates[best_index]
    print(f"\nSelected candidate {best_index}: {best}")

    probability = probabilities[best_index]
    estimate = base.prediction_table(data, y, probability, probability)
    estimate_metrics = base.score(estimate)
    base.report(f"Expected demo performance: {N_FOLDS}-fold run cross-validation "
                "(each run scored by a model that did not see it)", estimate_metrics)

    def make_final() -> RandomForestClassifier:
        return make_model(best)

    memorization = base.memorization_check(make_final, data, X, y, groups,
                                           unseen_balanced_accuracy=estimate_metrics["balanced_accuracy"])
    memorization["unseen_runs_source"] = f"{N_FOLDS}-fold run cross-validation (out-of-fold)"

    model = make_final().fit(X, y, sample_weight=base.run_weights(groups))
    base.save_training(args, d, model, estimate, estimate_metrics, memorization, warnings,
                       runs, missing_runs, smoothing_windows=1,
                       validation_runs=runs,   # makes the test command refuse: no run is unseen
                       extra={"purpose": ("train + validation runs; test runs held out" if HOLDOUT_TEST else
                                          "demo model trained on all runs; no held-out test set"),
                              "performance_estimate": f"{N_FOLDS}-fold run-stratified CV over the training runs",
                              "selection": {"method": "randomized search, sklearn ParameterSampler",
                                            "criterion": "out-of-fold window balanced accuracy at "
                                                         f"threshold {base.THRESHOLD}, then ROC AUC",
                                            "n_iter": n_iter, "seed": base.SEED,
                                            "search_space": SEARCH_SPACE, "selected": best}})
    table.to_csv(base.output_dirs(args)[0]/"search_results.csv", index=False)


def format_probability(probability: float) -> str:
    """Print the failure probability as a percent chance of failing (a model score, not calibrated)."""
    return " n/a" if np.isnan(probability) else f"{probability:4.0%}"


_base_score_windows = base.score_windows


def score_windows(bundle: dict, data):
    """Base window scores plus failure_chance_pct (failure_probability x 100) in the saved CSVs."""
    table = _base_score_windows(bundle, data)
    table["failure_chance_pct"] = (table["failure_probability"]*100).round(1)
    return table


def live_output(table):
    """Live CSV columns: IDs, health_risk (window failure score 0-1), risk_chance_pct,
    printer_health_predicted (failing if health_risk >= threshold, unknown without data), timing."""
    out = table.rename(columns={"window_probability": "health_risk", "failure_chance_pct": "risk_chance_pct"})
    return out[[*base.ID_COLUMNS, "health_risk", "risk_chance_pct", "printer_health_predicted",
                "scored_utc", "latency_s"]]


def main() -> None:
    """Base CLI; --n-iter is read here and removed before the base parser sees it."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER)
    parser.add_argument("--holdout-test", action="store_true")
    own, sys.argv[1:] = parser.parse_known_args(sys.argv[1:])
    if own.n_iter < 1:
        sys.exit("ERROR: --n-iter must be at least 1")
    global HOLDOUT_TEST
    HOLDOUT_TEST = own.holdout_test
    suffix = "_holdout" if HOLDOUT_TEST else ""
    base.train = lambda args: train(args, own.n_iter)
    base.format_probability = format_probability
    base.THRESHOLD = THRESHOLD
    base.score_windows = score_windows
    base.live_output = live_output
    base.ARTIFACTS = HERE/f"artifacts{suffix}"
    base.PREDICTIONS = HERE/f"predictions{suffix}"
    base.__doc__ = __doc__
    base.main()


if __name__ == "__main__":
    main()
