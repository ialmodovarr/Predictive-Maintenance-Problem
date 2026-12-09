#!/usr/bin/env python3
"""XGBoost demo model: random-searched hyperparameters, trained on every recorded run.

Run from the project root:
    python models/xgboost_demo/xgboost_demo.py train               # search (40 candidates) + final fit
    python models/xgboost_demo/xgboost_demo.py train --n-iter 100  # more candidates
    python models/xgboost_demo/xgboost_demo.py live                # during a demo print
    python models/xgboost_demo/xgboost_demo.py predict --run run_0028

Same structure as models/random_forest_demo: the final model is fitted on all
runs in split.json (train + validation + test), so it has seen every recorded
job; predict and live come from models/random_forest/random_forest.py and print
the failure probability as a percent (failure_chance_pct column in the CSVs).
There is no unseen test set, so the test command refuses to run, unless
--holdout-test is used.

With --holdout-test, train uses only the train + validation runs of split.json
and writes to artifacts_holdout/ and predictions_holdout/, leaving the
all-runs demo model untouched; test then scores the held-out test runs once:
    python models/xgboost_demo/xgboost_demo.py train --holdout-test
    python models/xgboost_demo/xgboost_demo.py test --holdout-test

Random search (seed 42) over SEARCH_SPACE. Every candidate is scored by 4-fold
cross-validation over whole runs (stratified by run label, seed 42): each run
is scored by a model that never saw it, the situation of a demo re-print.
- Early stopping, when sampled, monitors runs held out from the fold's fitting
  runs (never the fold's scored runs); the final model then uses the median
  best number of rounds over the folds, because no held-out runs remain.
- Class weights: "balanced" sets scale_pos_weight to the weighted
  healthy/failing ratio of the fitting windows.
- The threshold turns the out-of-fold probability into healthy/failing.
The candidate with the highest out-of-fold window balanced accuracy is
selected (ties: higher ROC AUC). Every candidate is saved to search_results.csv.

As in models/xgboost, missing feature values are left as NaN (XGBoost handles
them natively); no interpolation. Run-balanced sample weights as in all models.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
N_FOLDS = 4
DEFAULT_N_ITER = 40
HOLDOUT_TEST = False   # set by --holdout-test

SEARCH_SPACE = {
    "n_estimators": [100, 200, 300, 500, 800],          # boosting rounds (maximum when early stopping)
    "max_depth": [2, 3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.5, 0.7, 0.8, 1.0],                  # training sample fraction per tree
    "colsample_bytree": [0.5, 0.7, 0.8, 1.0],           # feature sampling fraction per tree
    "min_child_weight": [1, 3, 5, 10, 20],
    "reg_lambda": [0.1, 1, 5, 10, 50],                  # L2 regularization
    "objective": ["binary:logistic"],                   # the only binary objective that outputs probabilities
    "eval_metric": ["logloss", "auc", "aucpr"],         # only affects training through early stopping
    "tree_method": ["hist", "approx", "exact"],
    "class_weight": [None, "balanced"],
    "early_stopping_rounds": [None, 20, 50],
    "threshold": [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7],
}


def _load_module(name: str, path: Path):
    """Import a model script by path (models/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_module("random_forest_base", HERE.parent/"random_forest"/"random_forest.py")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def positive_weight(y: np.ndarray, weights: np.ndarray, class_weight: str | None) -> float:
    """scale_pos_weight: 1, or weighted healthy/failing ratio of the fitting windows for "balanced"."""
    if class_weight != "balanced":
        return 1.0
    return float(weights[y == 0].sum() / weights[y == 1].sum())


def make_model(params: dict, scale_pos_weight: float, n_estimators: int | None = None,
               early_stopping: bool = True) -> XGBClassifier:
    """XGBClassifier from searched parameters; n_estimators overrides the searched value."""
    return XGBClassifier(
        n_estimators=n_estimators or params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"],
        objective=params["objective"],
        eval_metric=params["eval_metric"],
        tree_method=params["tree_method"],
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=params["early_stopping_rounds"] if early_stopping else None,
        random_state=base.SEED,
        n_jobs=-1,
    )


def run_labels(groups: np.ndarray, y: np.ndarray, runs: np.ndarray) -> np.ndarray:
    return np.array([int(y[groups == run].max()) for run in runs])   # failing if any window fails


def fit_with_optional_early_stopping(params: dict, X: pd.DataFrame, y: np.ndarray,
                                     groups: np.ndarray) -> tuple[XGBClassifier, int]:
    """Fit on these windows; with early stopping, monitor about a quarter of the runs.

    Returns the model and the number of boosting rounds it uses.
    """
    weights = base.run_weights(groups)
    if params["early_stopping_rounds"] is None:
        model = make_model(params, positive_weight(y, weights, params["class_weight"]))
        return model.fit(X, y, sample_weight=weights), params["n_estimators"]
    runs = np.array(sorted(set(groups)))
    labels = run_labels(groups, y, runs)
    n_splits = min(N_FOLDS, int(np.bincount(labels, minlength=2).min()))
    if n_splits < 2:
        raise ValueError("Early stopping needs at least two runs of each class among the fitting runs")
    fit_runs, stop_runs = next(StratifiedKFold(n_splits, shuffle=True, random_state=base.SEED
                                               ).split(runs, labels))
    fit = np.isin(groups, runs[fit_runs])
    stop = ~fit
    fit_weights = base.run_weights(groups[fit])
    model = make_model(params, positive_weight(y[fit], fit_weights, params["class_weight"]))
    model.fit(X[fit], y[fit], sample_weight=fit_weights, verbose=False,
              eval_set=[(X[stop], y[stop])], sample_weight_eval_set=[base.run_weights(groups[stop])])
    return model, int(model.best_iteration) + 1


def run_folds(groups: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Boolean window masks (fit, score) for 4 folds of whole runs, stratified by run label."""
    runs = np.array(sorted(set(groups)))
    labels = run_labels(groups, y, runs)
    if np.bincount(labels, minlength=2).min() < N_FOLDS:
        raise ValueError(f"{N_FOLDS}-fold run CV needs at least {N_FOLDS} runs of each class")
    return [(np.isin(groups, runs[f]), np.isin(groups, runs[s]))
            for f, s in StratifiedKFold(N_FOLDS, shuffle=True, random_state=base.SEED).split(runs, labels)]


def out_of_fold(params: dict, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                folds) -> tuple[np.ndarray, list[int]]:
    """Each window's probability from the fold model that never saw its run, and rounds used per fold."""
    probability, rounds = np.full(len(y), np.nan), []
    for fit, score in folds:
        model, used = fit_with_optional_early_stopping(params, X[fit], y[fit], groups[fit])
        probability[score] = base.failure_probability(model, X[score])
        rounds.append(used)
    return probability, rounds


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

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


def train(args, n_iter: int = DEFAULT_N_ITER) -> None:
    runs, missing_runs = all_runs(args)
    d = base.prepare(runs, args.data_dir)
    data = d["raw"]                      # not interpolated: XGBoost handles NaN natively
    X, y, groups = data[d["features"]], d["y"], data["run_id"].to_numpy()
    d = {**d, "data": data, "X": X,
         "missing_values": {"method": "none; XGBoost handles NaN natively",
                            "remaining_missing": int(X.isna().sum().sum())}}
    print(f"Runs per class: healthy {len(set(groups[y == 0]))}, failing {len(set(groups[y == 1]))} "
          f"(runs that switch mid-print count in both)")
    if len(np.unique(y)) < 2:
        raise ValueError("Runs contain only one class; record both healthy and failing prints")
    warnings = base.leakage_check(data, y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    folds = run_folds(groups, y)
    candidates = list(ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=base.SEED))
    print(f"\nRandom search: {len(candidates)} candidates x {N_FOLDS} run folds")
    rows, results = [], []
    for i, params in enumerate(candidates):
        probability, rounds = out_of_fold(params, X, y, groups, folds)
        predicted = probability >= params["threshold"]
        row = {"candidate": i, **params, "rounds_per_fold": rounds,
               "balanced_accuracy": balanced_accuracy_score(y, predicted),
               "f1": f1_score(y, predicted, zero_division=0), "roc_auc": roc_auc_score(y, probability)}
        rows.append(row)
        results.append((probability, rounds))
        print(f"  [{i + 1:3d}/{len(candidates)}] balanced accuracy {row['balanced_accuracy']:.3f}, "
              f"ROC AUC {row['roc_auc']:.3f}, rounds {rounds}  {params}", flush=True)
    table = pd.DataFrame(rows).sort_values(["balanced_accuracy", "roc_auc"], ascending=False, kind="stable")
    best_index = int(table.iloc[0]["candidate"])
    best = candidates[best_index]
    probability, rounds = results[best_index]
    final_rounds = int(np.median(rounds))
    print(f"\nSelected candidate {best_index}: {best}")
    print(f"Final model: {final_rounds} boosting rounds"
          + (" (median early-stopping round over the folds)" if best["early_stopping_rounds"] else ""))

    base.THRESHOLD = best["threshold"]   # used by the shared scoring, saving, predict and live
    estimate = base.prediction_table(data, y, probability, probability)
    estimate_metrics = base.score(estimate)
    base.report(f"Expected demo performance: {N_FOLDS}-fold run cross-validation "
                "(each run scored by a model that did not see it)", estimate_metrics)

    weights = base.run_weights(groups)
    scale = positive_weight(y, weights, best["class_weight"])

    def make_final() -> XGBClassifier:
        return make_model(best, scale, n_estimators=final_rounds, early_stopping=False)

    memorization = base.memorization_check(make_final, data, X, y, groups,
                                           unseen_balanced_accuracy=estimate_metrics["balanced_accuracy"])
    memorization["unseen_runs_source"] = f"{N_FOLDS}-fold run cross-validation (out-of-fold)"

    model = make_final().fit(X, y, sample_weight=weights)
    base.save_training(args, d, model, estimate, estimate_metrics, memorization, warnings,
                       runs, missing_runs, smoothing_windows=1,
                       validation_runs=runs,   # makes the test command refuse: no run is unseen
                       extra={"purpose": ("train + validation runs; test runs held out" if HOLDOUT_TEST else
                                          "demo model trained on all runs; no held-out test set"),
                              "performance_estimate": f"{N_FOLDS}-fold run-stratified CV over the training runs",
                              "selection": {"method": "randomized search, sklearn ParameterSampler",
                                            "criterion": "out-of-fold window balanced accuracy at the "
                                                         "candidate's threshold, then ROC AUC",
                                            "n_iter": n_iter, "seed": base.SEED,
                                            "search_space": SEARCH_SPACE, "selected": best,
                                            "rounds_per_fold": rounds, "final_rounds": final_rounds,
                                            "scale_pos_weight": scale}})
    artifacts = base.output_dirs(args)[0]
    bundle_path = artifacts/base.MODEL_FILE
    bundle = joblib.load(bundle_path)
    bundle["interpolate"] = False        # predict/live score raw NaNs, as in training
    joblib.dump(bundle, bundle_path)
    table.to_csv(artifacts/"search_results.csv", index=False)


# ---------------------------------------------------------------------------
# Live/predict output (same as random_forest_demo) and the selected threshold
# ---------------------------------------------------------------------------

def format_probability(probability: float) -> str:
    """Print the failure probability as a percent (a model score, not calibrated)."""
    return " n/a" if np.isnan(probability) else f"{probability:4.0%}"


_base_score_windows = base.score_windows
_base_load_bundle = base.load_bundle


def score_windows(bundle: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Base window scores plus failure_chance_pct (failure_probability x 100) in the saved CSVs."""
    table = _base_score_windows(bundle, data)
    table["failure_chance_pct"] = (table["failure_probability"]*100).round(1)
    return table


def load_bundle(args) -> dict:
    """Load the saved model and apply its selected threshold to the shared scoring."""
    bundle = _base_load_bundle(args)
    base.THRESHOLD = bundle["threshold"]
    return bundle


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
    base.score_windows = score_windows
    base.load_bundle = load_bundle
    base.ARTIFACTS = HERE/f"artifacts{suffix}"
    base.PREDICTIONS = HERE/f"predictions{suffix}"
    base.__doc__ = __doc__
    base.main()


if __name__ == "__main__":
    main()
