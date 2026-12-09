#!/usr/bin/env python3
"""Random Forest final model: fixed hyperparameters, printer-failure probability per window.

Run from the project root:
    python models/random_forest_final/random_forest_final.py train
    python models/random_forest_final/random_forest_final.py test
    python models/random_forest_final/random_forest_final.py predict --run run_0012
    python models/random_forest_final/random_forest_final.py live

Same data, target, missing-value interpolation, train/validation/test split,
evaluation and output files as models/random_forest/random_forest.py, which this
script imports. Only the forest hyperparameters and the output folder differ.
Outputs go to models/random_forest_final/artifacts/ and .../predictions/.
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
        max_depth=5,                # trees stop after 5 levels
        min_samples_split=10,       # a node needs at least 10 windows to be split
        min_samples_leaf=2,         # each leaf covers at least 2 windows
        ccp_alpha=0.001,            # cost-complexity pruning removes weak branches
        class_weight="balanced",    # classes weighted inversely to their window counts in the training data
        criterion="gini",
        max_features="sqrt",        # sqrt(28) ~ 5 features tried at each split
        bootstrap=True,
        random_state=base.SEED,     # reproducibility
        n_jobs=-1,                  # speed only
    )


# Point the shared pipeline at this model and this folder.
base.make_model = make_model
base.ARTIFACTS = HERE/"artifacts"
base.PREDICTIONS = HERE/"predictions"
base.__doc__ = __doc__

if __name__ == "__main__":
    base.main()
