#!/usr/bin/env python3
"""Random Forest model 4: printer-failure probability per window with tuned hyperparameters.

Run from the project root:
    python models/random_forest_4/random_forest_4.py train
    python models/random_forest_4/random_forest_4.py test
    python models/random_forest_4/random_forest_4.py predict --run run_0012
    python models/random_forest_4/random_forest_4.py live

Same data, target, missing-value interpolation, train/test split, evaluation
and output files as models/random_forest/random_forest.py, which this script
imports. Only the forest hyperparameters and the output folder differ, so the
models are directly comparable. Outputs go to models/random_forest_4/artifacts/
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
        n_estimators=300,
        max_depth=10,            # trees stop after 10 levels
        min_samples_split=10,    # a node needs at least 10 windows to be split
        min_samples_leaf=5,      # each leaf covers at least 5 windows
        max_features="sqrt",     # sqrt(28) ~ 5 features tried at each split
        criterion="gini",
        class_weight=None,
        bootstrap=True,
        ccp_alpha=0.001,         # cost-complexity pruning removes weak branches
        random_state=base.SEED,  # reproducibility
        n_jobs=-1,               # speed only
    )


# Point the shared pipeline at this model and this folder.
base.make_model = make_model
base.ARTIFACTS = HERE/"artifacts"
base.PREDICTIONS = HERE/"predictions"
base.__doc__ = __doc__

if __name__ == "__main__":
    base.main()
