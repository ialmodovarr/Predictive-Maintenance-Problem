#!/usr/bin/env python3
"""Random Forest with randomized hyperparameter search (run-isolated cross-validation).

Run from the project root:
    python models/random_forest_rs/random_forest_rs.py train              # search + final fit
    python models/random_forest_rs/random_forest_rs.py train --n-iter 60  # more candidates
    python models/random_forest_rs/random_forest_rs.py test
    python models/random_forest_rs/random_forest_rs.py predict --run run_0012
    python models/random_forest_rs/random_forest_rs.py live

Same data (data/final_runs), printer_health target, all 28 window features,
run-balanced sample weights, missing-value interpolation, test/predict/live
commands and output files as models/random_forest/random_forest.py (imported).

Search: --n-iter candidates are drawn (seeded) from SEARCH_SPACE for
n_estimators, max_depth, min_samples_split, min_samples_leaf, ccp_alpha and
class_weight; other settings are scikit-learn defaults. Each candidate is scored
with 4-fold cross-validation over whole runs of the train_validation split
(stratified by run label, shuffled with seed 42, the same scheme as XGBoost and
the CNN), so a run's windows are never in both the fitting and scoring folds.
The candidate with the highest pooled out-of-fold window balanced accuracy is
selected (ties: higher run accuracy, then higher ROC AUC). The final model is
fitted on all train_validation runs. Test runs are never used for any choice.
Every candidate's scores are saved to search_results.csv.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler, StratifiedKFold

HERE = Path(__file__).resolve().parent
N_FOLDS = 4
DEFAULT_N_ITER = 30

SEARCH_SPACE = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [None, 5, 10, 15, 20, 30],
    "min_samples_split": [2, 5, 10, 20, 50],
    "min_samples_leaf": [1, 2, 5, 10, 20, 50],
    "ccp_alpha": [0.0, 1e-4, 1e-3, 1e-2],
    "class_weight": [None, "balanced", "balanced_subsample"],
}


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


def make_model(**params) -> RandomForestClassifier:
    """scikit-learn defaults overridden by the searched parameters."""
    return RandomForestClassifier(random_state=base.SEED, n_jobs=-1, **params)


def run_folds(groups: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Window index pairs (fit, score) for 4 folds of whole runs, stratified by run label."""
    runs = np.array(sorted(set(groups)))
    run_label = np.array([int(y[groups == run].max()) for run in runs])   # failing if any window fails
    if min(np.bincount(run_label, minlength=2)) < N_FOLDS:
        raise ValueError(f"{N_FOLDS}-fold run CV needs at least {N_FOLDS} runs of each class")
    folds = []
    for fit_runs, score_runs in StratifiedKFold(N_FOLDS, shuffle=True, random_state=base.SEED
                                                ).split(runs, run_label):
        folds.append((np.flatnonzero(np.isin(groups, runs[fit_runs])),
                      np.flatnonzero(np.isin(groups, runs[score_runs]))))
    return folds


def out_of_fold_probability(params: dict, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                            folds) -> np.ndarray:
    """Failure probability of every window from the fold model that did not see its run."""
    probability = np.full(len(y), np.nan)
    for fit_idx, score_idx in folds:
        model = make_model(**params).fit(X.iloc[fit_idx], y[fit_idx],
                                         sample_weight=base.run_weights(groups[fit_idx]))
        probability[score_idx] = base.failure_probability(model, X.iloc[score_idx])
    return probability


def train(args, n_iter: int = DEFAULT_N_ITER) -> None:
    runs, missing_runs = base.split_runs(args.split, "train_validation", args.data_dir)
    d = base.prepare(runs, args.data_dir)
    X, y, data, groups = d["X"], d["y"], d["data"], d["data"]["run_id"].to_numpy()
    print(f"Runs per class: healthy {len(set(groups[y == 0]))}, failing {len(set(groups[y == 1]))}")
    if len(np.unique(y)) < 2:
        raise ValueError("Training runs contain only one class; record both healthy and failing prints")
    warnings = base.leakage_check(d["raw"], y, d["api_cols"], d["sensor_cols"], d["features"])
    for warning in warnings:
        print(f"LEAKAGE WARNING: {warning}")

    folds = run_folds(groups, y)
    candidates = list(ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=base.SEED))
    print(f"\nRandom search: {len(candidates)} candidates x {N_FOLDS} run folds")
    rows, probabilities = [], []
    for i, params in enumerate(candidates):
        probability = out_of_fold_probability(params, X, y, groups, folds)
        m = base.score(base.prediction_table(data, y, probability, probability))
        rows.append({"candidate": i, **params, "balanced_accuracy": m["balanced_accuracy"],
                     "f1": m["f1"], "run_accuracy": m["run_accuracy"], "roc_auc": m["roc_auc"]})
        probabilities.append(probability)
        print(f"  [{i + 1:3d}/{len(candidates)}] balanced accuracy {m['balanced_accuracy']:.3f}, "
              f"F1 {m['f1']:.3f}, run accuracy {m['run_accuracy']:.3f}  {params}", flush=True)
    results = pd.DataFrame(rows)
    ranked = results.sort_values(["balanced_accuracy", "run_accuracy", "roc_auc"],
                                 ascending=False, kind="stable")
    best_index = int(ranked.iloc[0]["candidate"])
    best = candidates[best_index]
    print(f"\nSelected candidate {best_index}: {best}")

    probability = probabilities[best_index]
    validation = base.prediction_table(data, y, probability, probability)
    validation_metrics = base.score(validation)
    base.report(f"{N_FOLDS}-fold run cross-validation (selected parameters, out-of-fold)",
                validation_metrics)
    memorization = base.memorization_check(lambda: make_model(**best), data, X, y, groups,
                                           unseen_balanced_accuracy=validation_metrics["balanced_accuracy"])
    memorization["unseen_runs_source"] = f"{N_FOLDS}-fold run cross-validation (out-of-fold)"

    model = make_model(**best).fit(X, y, sample_weight=base.run_weights(groups))
    fold_runs = [{"fit": sorted(set(groups[f])), "score": sorted(set(groups[s]))} for f, s in folds]
    base.save_training(args, d, model, validation, validation_metrics, memorization, warnings,
                       runs, missing_runs, smoothing_windows=1,
                       extra={"selection": {
                           "method": "randomized search, sklearn ParameterSampler",
                           "criterion": "pooled out-of-fold window balanced accuracy, "
                                        "then run accuracy, then ROC AUC",
                           "n_iter": n_iter, "seed": base.SEED, "search_space": SEARCH_SPACE,
                           "folds": fold_runs, "selected": best}})
    ranked.to_csv(base.output_dirs(args)[0]/"search_results.csv", index=False)


def main() -> None:
    """Base CLI; --n-iter is read here and removed before the base parser sees it."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER)
    own, sys.argv[1:] = parser.parse_known_args(sys.argv[1:])
    if own.n_iter < 1:
        sys.exit("ERROR: --n-iter must be at least 1")
    base.train = lambda args: train(args, own.n_iter)
    base.make_model = make_model
    base.main()


if __name__ == "__main__":
    main()
