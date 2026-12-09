#!/usr/bin/env python3
"""Random Forest model 6: printer-failure probability per window with tuned hyperparameters.

Run from the project root:
    python models/random_forest_6/random_forest_6.py train
    python models/random_forest_6/random_forest_6.py test
    python models/random_forest_6/random_forest_6.py predict --run run_0012
    python models/random_forest_6/random_forest_6.py live

Same data, target, missing-value interpolation, train/test split, evaluation
and output files as models/random_forest/random_forest.py, which this script
imports. Only the forest hyperparameters and the output folder differ, so the
models are directly comparable. Outputs go to models/random_forest_6/artifacts/
and .../predictions/.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent


def _load_base_module():
    """Import the base Random Forest script by path (models/ is not a package)."""
    path = HERE.parent/"random_forest"/"random_forest.py"
    spec = importlib.util.spec_from_file_location("random_forest_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base_module()


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=0.5,          # 50% of the 28 features (14) tried at each split
        criterion="gini",
        class_weight="balanced",   # classes weighted inversely to their window counts in the training data
        bootstrap=True,
        ccp_alpha=0.0,             # no pruning (scikit-learn does not accept None)
        random_state=base.SEED,    # reproducibility
        n_jobs=-1,                 # speed only
    )


# Point the shared pipeline at this model and this folder.
base.make_model = make_model
base.ARTIFACTS = HERE/"artifacts"
base.PREDICTIONS = HERE/"predictions"
base.__doc__ = __doc__

if __name__ == "__main__":
    base.main()
