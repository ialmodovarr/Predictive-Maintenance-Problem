#!/usr/bin/env python3
"""Random Forest model 2 without bootstrap: printer-failure probability per window.

Run from the project root:
    python models/random_forest_2_nbs/random_forest_2_nbs.py train
    python models/random_forest_2_nbs/random_forest_2_nbs.py test
    python models/random_forest_2_nbs/random_forest_2_nbs.py predict --run run_0012
    python models/random_forest_2_nbs/random_forest_2_nbs.py live

Same data, target, missing-value interpolation, train/test split, evaluation
and output files as models/random_forest/random_forest.py, which this script
imports. Identical to models/random_forest_2 except bootstrap=False: every tree
is trained on all training windows, so trees differ only through the random
feature subsets (max_features=0.5). Outputs go to
models/random_forest_2_nbs/artifacts/ and .../predictions/.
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
        max_features=0.5,        # 50% of the 28 features (14) tried at each split
        criterion="entropy",
        class_weight=None,
        bootstrap=False,         # each tree sees every training window
        ccp_alpha=0.0,
        random_state=base.SEED,  # reproducibility (also fixes the feature subsets)
        n_jobs=-1,               # speed only
    )


# Point the shared pipeline at this model and this folder.
base.make_model = make_model
base.ARTIFACTS = HERE/"artifacts"
base.PREDICTIONS = HERE/"predictions"
base.__doc__ = __doc__

if __name__ == "__main__":
    base.main()
