# Models

Every model here predicts **`printer_health`** (`failing` = 1, `healthy` = 0)
for each 10-second window of a print (a new window starts every 2 s). They all
read recordings from `data/final_runs/` and use the same whole-run split, so
their results can be compared directly.

Design rationale, features and evaluation rules live in
[ML_MODELS.md](../ML_MODELS.md); this file covers how to run each model and what
makes each one different.

| Folder | Model | Validation | Commands |
|---|---|---|---|
| [random_forest](random_forest/) | Random Forest, scikit-learn defaults (baseline) | train → validation runs | `train`, `test`, `predict`, `live` |
| [random_forest_2](random_forest_2/) | RF, 500 deep trees, entropy, 50% features per split | train → validation runs | same |
| [random_forest_2_nbs](random_forest_2_nbs/) | `random_forest_2` without bootstrap | train → validation runs | same |
| [random_forest_3](random_forest_3/) | RF, entropy, `sqrt` features, leaves ≥ 10 windows | train → validation runs | same |
| [random_forest_4](random_forest_4/) | RF, strongly regularized (depth 10, pruning) | train → validation runs | same |
| [random_forest_5](random_forest_5/) | RF, moderately regularized (depth 20, 70% features) | train → validation runs | same |
| [random_forest_6](random_forest_6/) | `random_forest_2` with gini + `class_weight="balanced"` | train → validation runs | same |
| [random_forest_rec](random_forest_rec/) | RF with leaf size and time smoothing chosen by validation (recommended RF) | leave-one-run-out on train+validation | same |
| [random_forest_final](random_forest_final/) | RF with fixed parameters: 500 trees, depth 5, split 10, leaf 2, `ccp_alpha=0.001`, `class_weight="balanced"` | train → validation runs | same |
| [random_forest_demo](random_forest_demo/) | RF with 9 random-searched settings (seed fixed), trained on **all** runs, for demo day | 4-fold run CV over all runs; `--holdout-test`: CV on train+validation, then test runs | `train [--n-iter N] [--holdout-test]`, `test --holdout-test`, `predict`, `live` |
| [random_forest_rs](random_forest_rs/) | RF with 6 hyperparameters chosen by random search | 4-fold run-stratified CV on train+validation | same, plus `train --n-iter N` |
| [xgboost_demo](xgboost_demo/) | XGBoost with 13 random-searched settings, trained on **all** runs, for demo day | 4-fold run CV over all runs; `--holdout-test`: CV on train+validation, then test runs | `train [--n-iter N] [--holdout-test]`, `test --holdout-test`, `predict`, `live` |
| [xgboost](xgboost/) | Gradient-boosted trees | 4-fold run-stratified CV, then test | `train`, `predict`, `live` |
| [cnn_1d](cnn_1d/) | Hybrid-fusion 1D-CNN (raw acceleration + engineered features) | 4-fold run-stratified CV, then test | `prepare`, `train`, `cross-validate`, `final-train`, `evaluate`, `predict` |

## Before running any model

Run every command from the **project root**, not from `models/`.

1. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt          # Random Forest and XGBoost
   python -m venv .venv-cnn                           # 1D-CNN (separate env with PyTorch)
   .\.venv-cnn\Scripts\python.exe -m pip install -r requirements-cnn.txt
   ```

2. Record runs with `python run_pipeline.py` (see the [project README](../README.md)).
   Each run needs `features/api_features.csv`, `features/sensor_features.csv` and
   a `printer_health` label.

3. Assign finished runs to the shared split (writes `data/final_runs/split.json`):

   ```powershell
   python -m pipeline.final_split          # add new runs to the split
   python -m pipeline.final_split --show   # print the split without changing it
   ```

   Runs are split by **whole run** (about 70% train / 15% validation / 15% test
   per class), never by window, so overlapping windows of one print cannot end up
   on both sides. Runs already assigned never move. The file also has a
   `train_validation` list used by the models that do their own cross-validation
   (`random_forest_rec`, XGBoost, CNN). The CV models need at least 4 development
   runs of each class.

## Shared behaviour of the tree models

The Random Forest variants and XGBoost reuse the data code in
[random_forest/random_forest.py](random_forest/random_forest.py):

- **Inputs:** API and sensor feature files are joined on `run_id` + `window_id`
  into one row per window. All 28 features are used (6 API + 22 sensor); each is
  computed only from measurements inside its own window.
- **Run-balanced weights:** each run gets the same total sample weight, so long
  prints do not dominate.
- **Missing values (Random Forest only):** a missing feature value is replaced by
  the mean of the nearest valid earlier and later window *in the same run*. Gaps
  at a run's start/end and features never recorded in a run stay NaN (the forest
  handles NaN). Windows with no feature at all are dropped. XGBoost does not
  interpolate; it handles NaN natively.
- **Checks printed during training:** a leakage check (features that separate the
  classes suspiciously well) and, for the train/validation RFs, a memorization
  check that compares validation accuracy on unseen runs with accuracy on held-out
  1-minute blocks of seen runs. A large gap means the model is recognising runs
  rather than learning failure behaviour.
- **Threshold:** a window is predicted `failing` when its failure probability is
  ≥ 0.5. Probabilities are not calibrated.
- **Seed:** 42.

## Random Forest models

All ten Random Forest scripts have the same four commands. Replace
`random_forest` with the folder/script name of the variant you want, e.g.
`models/random_forest_4/random_forest_4.py`.

```powershell
# 1. Fit on the train runs and score the validation runs
python models/random_forest/random_forest.py train

# 2. Score the held-out test runs (do this once, after choosing a model)
python models/random_forest/random_forest.py test

# 3. Score every window of one finished run
python models/random_forest/random_forest.py predict --run run_0012

# 4. Score a run live while run_pipeline.py is recording it (second terminal)
python models/random_forest/random_forest.py live
python models/random_forest/random_forest.py live --run run_0012 --interval 2 --once
```

Options available on every command:

| Option | Default | Meaning |
|---|---|---|
| `--data-dir PATH` | `data/final_runs` | folder of `run_NNNN` directories |
| `--split PATH` | `<data-dir>/split.json` | split file with train / validation / test runs |

`live` options: `--run` (default: newest run in `--data-dir`), `--interval`
seconds between checks (default 2), `--once` (score what exists and exit).

To develop on synthetic data, pass the mock dataset explicitly, e.g.
`--data-dir data/mock_runs` (see [MOCK_RUNS.md](../MOCK_RUNS.md)). Mock metrics do
not demonstrate real fault-detection performance.

### Outputs

Outputs go in a subfolder named after the dataset folder, so real and mock
results do not overwrite each other:

```
models/<model>/artifacts/<dataset>/
    failure_model.joblib         model bundle (model, feature list, smoothing, train/validation runs)
    train_metrics.json           parameters, validation metrics, memorization + leakage checks
    validation_predictions.csv   per-window validation predictions
    feature_importance.csv       impurity importance of each feature
    test_metrics.json            written by `test`
    test_predictions.csv         written by `test`
    model_selection.csv          random_forest_rec only: the full validation grid
models/<model>/predictions/<dataset>/
    <run>_predictions.csv        written by `predict`
    live/<run>_live_predictions.csv   written by `live` (appended each cycle)
```

Metrics reported: precision, recall, F1, balanced accuracy, confusion matrix and
per-run results. `test` refuses to run if any test run was used for training or
validation.

> The files currently committed directly under `models/random_forest*/artifacts/`
> (without a `<dataset>/` subfolder) were produced by an earlier version of the
> scripts on `data/mock_runs`. Re-run `train` to get outputs from the current code.

### Hyperparameters of each variant

Everything except the forest settings (data, target, split, interpolation,
evaluation, outputs) is identical across `random_forest` … `random_forest_6`, so
differences in their metrics come from the hyperparameters alone. Unlisted
settings are scikit-learn defaults (`n_estimators=100`, `criterion="gini"`,
`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`,
`max_features="sqrt"`, `bootstrap=True`, `ccp_alpha=0`, `class_weight=None`).

| Model | Trees | Criterion | max_depth | min_samples_split | min_samples_leaf | max_features | Other | Intent |
|---|---|---|---|---|---|---|---|---|
| `random_forest` | 100 | gini | None | 2 | 1 | sqrt (≈5) | — | Baseline, all defaults |
| `random_forest_2` | 500 | entropy | None | 2 | 1 | 0.5 (14) | — | More, fully grown trees, more features per split |
| `random_forest_2_nbs` | 500 | entropy | None | 2 | 1 | 0.5 (14) | `bootstrap=False` | Every tree sees all windows; trees differ only through feature subsets |
| `random_forest_3` | 500 | entropy | None | 2 | 10 | sqrt (≈5) | — | Larger leaves to reduce memorising single runs |
| `random_forest_4` | 300 | gini | 10 | 10 | 5 | sqrt (≈5) | `ccp_alpha=0.001` | Strong regularization: shallow, pruned trees |
| `random_forest_5` | 500 | entropy | 20 | 5 | 2 | 0.7 (19) | — | Moderate regularization |
| `random_forest_6` | 500 | gini | None | 2 | 1 | 0.5 (14) | `class_weight="balanced"` | Reweights classes by window count (on top of run-balanced weights) |
| `random_forest_final` | 500 | gini | 5 | 10 | 2 | sqrt (≈5) | `ccp_alpha=0.001`, `class_weight="balanced"` | Shallow, pruned, class-balanced trees |
| `random_forest_rec` | 100 | gini | None | 2 | **validated** {1, 20, 50} | sqrt (≈5) | **smoothing validated** | See below |

`random_forest_2` … `random_forest_6` import the baseline script and only replace
`make_model()` and the output folders. To try a new variant, copy one of them and
change `make_model()`.

### `random_forest_rec` (recommended Random Forest)

Differs from the others in two ways:

1. **Leaf size** `min_samples_leaf` is chosen from `LEAF_GRID = (1, 20, 50)`.
   Larger leaves stop trees from isolating the windows of a single run.
2. **Time smoothing:** each window's probability is averaged with the previous
   windows of the same run, over `SMOOTHING_GRID = (1, 30, 60, 150)` windows
   (none, 1 min, 2 min, 5 min). It uses past windows only, so live scoring gives
   the same answer as offline scoring.

Both are chosen by **leave-one-run-out** validation on the `train_validation`
runs (highest balanced accuracy, then run accuracy, then the larger leaf). The
final model is then fit on all `train_validation` runs. The test runs are never
used for any choice. `predict` and `live` apply the saved smoothing length.

### `random_forest_rs` (random search)

```powershell
python models/random_forest_rs/random_forest_rs.py train              # 30 candidates (default)
python models/random_forest_rs/random_forest_rs.py train --n-iter 60  # more candidates
python models/random_forest_rs/random_forest_rs.py test
```

`train` draws `--n-iter` random combinations (seed 42) from this search space.
All other settings are scikit-learn defaults (`max_features="sqrt"`, gini,
bootstrap).

| Parameter | Candidates |
|---|---|
| `n_estimators` | 100, 200, 300, 500 |
| `max_depth` | None, 5, 10, 15, 20, 30 |
| `min_samples_split` | 2, 5, 10, 20, 50 |
| `min_samples_leaf` | 1, 2, 5, 10, 20, 50 |
| `ccp_alpha` | 0, 0.0001, 0.001, 0.01 |
| `class_weight` | None, `"balanced"`, `"balanced_subsample"` |

Each candidate is scored by 4-fold cross-validation over **whole runs** of
`train_validation`. The folds are stratified by run label using seed 42, the
same scheme as XGBoost and the CNN. The selected candidate has the highest
pooled out-of-fold window balanced accuracy; ties go to higher run accuracy,
then higher ROC AUC. The final model is fitted on all `train_validation` runs,
and test runs are never used for selection. `class_weight` multiplies the
run-balanced sample weights. Every candidate's scores are saved to
`artifacts/<dataset>/search_results.csv`. The selected parameters, search space
and fold runs are saved in `train_metrics.json`. No time smoothing is applied.

Choosing the best of many candidates by CV score makes that score optimistic:
with about 22 runs, some candidates win partly by chance. The test-run
evaluation is the unbiased check.

### `random_forest_demo` (demo day)

```powershell
python models/random_forest_demo/random_forest_demo.py train               # 40 candidates
python models/random_forest_demo/random_forest_demo.py train --n-iter 100  # more candidates
python models/random_forest_demo/random_forest_demo.py live      # in a second terminal during the demo print
```

**Held-out test (`--holdout-test`).** For a genuine test score, train on the
`train` + `validation` runs of `split.json` only, then score the `test` runs once:

```powershell
python models/random_forest_demo/random_forest_demo.py train --holdout-test
python models/random_forest_demo/random_forest_demo.py test --holdout-test
```

Outputs go to `models/random_forest_demo/artifacts_holdout/` and `predictions_holdout/`, so the
all-runs demo model in `artifacts/` is untouched. Report this test score, not the
CV score, as test performance; do not change settings after seeing it. The test
set is small (4 runs, 1 healthy), so report per-run results alongside it.


For demo day, when the same print jobs are printed again. It fits on every run
in `split.json`, including validation and test runs. Hyperparameters come from a
random search (seed 42, `SEARCH_SPACE` in the script) over `n_estimators`,
`max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha`,
`class_weight`, `criterion`, `max_features` and `bootstrap`; `random_state` is
fixed at 42 because searching seeds only selects a lucky seed. Each candidate is
scored by the same 4 run folds and the highest out-of-fold window balanced
accuracy wins (ties: ROC AUC); the threshold stays 0.5. All candidates are saved
to `search_results.csv`. The selected candidate's CV score is optimistic because
it was chosen on those folds. A 40-candidate search takes roughly an hour. A re-print is still a new run with new sensor
data, so `train` reports **4-fold cross-validation over whole runs** as the
expected demo performance, not a score on seen windows. Without `--holdout-test`
there is no held-out test set, so `test` refuses to run, and these results must
not be reported as test performance.

#### Live demo and dashboard integration

Run the recorder and the live scorer in two terminals, in the same Python
environment the model was trained in (a different scikit-learn version gives
an `InconsistentVersionWarning` and may change predictions):

```powershell
python run_pipeline.py                                                   # terminal 1: record the print
python models/random_forest_demo/random_forest_demo.py live              # terminal 2: newest run, every 2 s
python models/random_forest_demo/random_forest_demo.py live --run run_0030 --interval 2
python models/random_forest_demo/random_forest_demo.py live --run run_0030 --once   # score what exists and exit
```

`live` loads `artifacts/final_runs/failure_model.joblib`, checks the run's feature
files every `--interval` seconds, scores each new complete window and appends it to

```
models/random_forest_demo/predictions/final_runs/live/<run>_live_predictions.csv
```

One row per window; the header is written once and rows are only appended. If
the file already exists with different columns (for example an older output
format), `live` stops: move or rename the old file first. The terminal also
prints each window with its healthy/failing call.

`health_risk` is the score at the moment the window was scored. Re-scoring a
finished run with `predict` can give slightly different scores, likely because
gaps in a window's features are filled from the windows before and after it and
the later window does not exist yet during a live print (a different
scikit-learn version also changes scores) (for run_0031, 143 of 628
windows differed and 2 calls changed). The live CSV records what was shown live.

| Column | Meaning |
|---|---|
| `run_id`, `window_id` | Run and window (`window_0001`, ...); unique key of a row |
| `window_start_utc`, `window_end_utc` | 10 s window, ISO-8601 UTC |
| `health_risk` | Failure score 0-1 from the 500 trees (higher = more likely failing). Empty when the window had no usable features |
| `risk_chance_pct` | `health_risk` x 100, one decimal |
| `printer_health_predicted` | `failing` if `health_risk >= 0.5` (the model threshold), `healthy` below it, `unknown` when `health_risk` is empty |
| `scored_utc` | When the window was scored |
| `latency_s` | Seconds from window end to scoring (recording + feature + scoring delay) |

**Reading the file from a dashboard**

- Poll the CSV (every 2 s matches `live`), read only complete lines and key rows
  by `window_id`; ignore a last line that is still being written.
- Use `printer_health_predicted` for the healthy/failing call; it applies the
  model threshold (`threshold` in `train_metrics.json`, 0.5) to `health_risk`.
- Scores are not calibrated probabilities: label them "risk score" or "risk %",
  not "chance of failure". Show an empty `health_risk` as "insufficient data".

**Live metrics a dashboard can compute from the CSV**

| Metric | How |
|---|---|
| Current risk | `risk_chance_pct` and `printer_health_predicted` of the latest window |
| Risk trend | `health_risk` against `window_end_utc` |
| Run risk so far | Mean `health_risk` of the run's windows; >= 0.5 means the run is called failing (the same rule as the run-level results) |
| Windows flagged | Share of rows with `printer_health_predicted == "failing"` |
| Windows scored / insufficient data | Row count; rows with `printer_health_predicted == "unknown"` |
| Delay | Latest or mean `latency_s` |

Accuracy cannot be computed live: the true label is only known once the
operator labels the finished print. Afterwards, compare the live calls with the
`printer_health` column of the run's feature CSVs.

**Model performance to display (static)**

Read from `models/random_forest_demo/artifacts/final_runs/train_metrics.json`;
it is rewritten by every `train`, so read it instead of copying numbers:

| Metric | JSON key |
|---|---|
| Balanced accuracy | `validation.balanced_accuracy` |
| ROC AUC | `validation.roc_auc` |
| Precision / recall / F1 (failing) | `validation.precision`, `validation.recall`, `validation.f1` |
| Whole-run accuracy | `validation.run_accuracy` |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `validation.confusion_matrix` |
| Seen vs unseen runs gap | `memorization_check.gap` |
| Hyperparameters, threshold, training runs | `model_parameters`, `threshold`, `train_runs` |
| Trained at | `created_utc` |

Label these "4-fold cross-validation on prints the model did not see", not
test results. For a held-out test score, show `test.*` from
`artifacts_holdout/final_runs/test_metrics.json` (written by
`test --holdout-test`; same keys, from a model trained without the test runs).

## XGBoost

Script: [xgboost/xgboost_model.py](xgboost/xgboost_model.py). `train` does the
whole protocol in one command: 4-fold run-stratified cross-validation on the
`train_validation` runs (out-of-fold metrics), a final fit on all of them, and one
evaluation on the held-out `test` runs. There is no separate `test` command.

```powershell
python models/xgboost/xgboost_model.py train
python models/xgboost/xgboost_model.py predict --run run_0012
python models/xgboost/xgboost_model.py live
```

`train` options:

| Option | Default | Meaning |
|---|---|---|
| `--trees` | 300 | boosting rounds (`n_estimators`) |
| `--max-depth` | 3 | depth of each tree |
| `--learning-rate` | 0.05 | shrinkage |
| `--min-child-weight` | 5.0 | minimum weight in a leaf |
| `--threshold` | 0.5 | decision threshold |
| `--features {api,sensor,all}` | all | feature group (ablation) |
| `--exclude NAME ...` | none | drop named features (ablation) |
| `--dataset` | final_runs | folder under `data/` or absolute path (also on `predict`/`live`) |
| `--split-file` | `data/<dataset>/split.json` | split file |
| `--runs ...` | — | must match the full split; for a consistency check only |

Uses run-balanced sample weights and raw NaNs (no interpolation). Outputs go to
`models/xgboost/artifacts/<dataset>/` (model, `metrics.json`, feature importance,
out-of-fold and test predictions) and `models/xgboost/predictions/<dataset>/`.
Do not tune hyperparameters against the test metrics it prints; choose them from
the out-of-fold CV metrics.

### `xgboost_demo` (demo day)

```powershell
python models/xgboost_demo/xgboost_demo.py train              # 40 candidates (default), about 3 minutes
python models/xgboost_demo/xgboost_demo.py train --n-iter 100
python models/xgboost_demo/xgboost_demo.py live               # second terminal during the demo print
```

**Held-out test (`--holdout-test`).** For a genuine test score, train on the
`train` + `validation` runs of `split.json` only, then score the `test` runs once:

```powershell
python models/xgboost_demo/xgboost_demo.py train --holdout-test
python models/xgboost_demo/xgboost_demo.py test --holdout-test
```

Outputs go to `models/xgboost_demo/artifacts_holdout/` and `predictions_holdout/`, so the
all-runs demo model in `artifacts/` is untouched. Report this test score, not the
CV score, as test performance; do not change settings after seeing it. The test
set is small (4 runs, 1 healthy), so report per-run results alongside it.


Same structure as `random_forest_demo`. The final model is fitted on all runs,
`predict` and `live` print the failure probability as a percent, the CSVs have
a `failure_chance_pct` column, and `test` refuses to run unless the model was
trained with `--holdout-test`. Its live CSV keeps the full shared column set
(`window_probability`, `failure_probability`, `printer_health_predicted`,
`status`, `failure_chance_pct`), not the reduced `random_forest_demo` columns.
Outputs go to
`models/xgboost_demo/artifacts/final_runs/`, including `search_results.csv`, and
`.../predictions/final_runs/live/`.

The random search (seed 42) covers these settings:
- boosting rounds, max depth, learning rate;
- `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda`;
- objective, evaluation metric, tree method;
- class weights (`scale_pos_weight`);
- early stopping;
- the classification threshold.

The objective is fixed to `binary:logistic`, the only binary objective that
outputs probabilities. The evaluation metric only matters when early stopping is
on. Each candidate is scored by 4-fold cross-validation over whole runs. Early
stopping monitors runs held out from each fold's fitting runs, and the final
model uses the median stopping round. The selected candidate has the highest
out-of-fold balanced accuracy at its own threshold. That threshold is saved
with the model and used by `predict` and `live`. As in `xgboost`, missing values
stay NaN and are not interpolated.


Package: [cnn_1d/](cnn_1d/) (`cnn_1d.py` CLI, `model.py` network, `data.py`
preprocessing and caching, `train.py`, `evaluate.py`, `predict.py`). Run with the
CNN virtual environment. Settings are in [cnn_1d/config.json](cnn_1d/config.json).

**Architecture** (`HybridCNN`): a 3-layer 1D convolutional branch reads the raw
3-axis acceleration of each window (resampled to 767 Hz; Conv 3→16→32→64 with
kernels 15/7/5, ReLU, max-pooling, global average pooling → 64 values). Its
output is concatenated with 13 engineered auxiliary features (77 values), passed
through a 32-unit hidden layer with dropout 0.2, and a single logit output
(`failing` score). Trained with AdamW (lr 1e-3, weight decay 1e-4), batch 32, up
to 50 epochs with early stopping (patience 10) and learning-rate reduction on
plateau. Preprocessing statistics are fitted on training runs only and saved
with the model.

```powershell
$py = ".\.venv-cnn\Scripts\python.exe"
& $py models/cnn_1d/cnn_1d.py prepare                                   # cache development runs (optional; done on demand)
& $py models/cnn_1d/cnn_1d.py train --experiment smoke_001 --smoke      # quick execution check (2 epochs, few windows)
& $py models/cnn_1d/cnn_1d.py train --experiment baseline_001           # one train/validation fold
& $py models/cnn_1d/cnn_1d.py train --experiment baseline_001 --resume  # continue an interrupted run
& $py models/cnn_1d/cnn_1d.py cross-validate --experiment cv_001        # 4-fold run-stratified CV
& $py models/cnn_1d/cnn_1d.py final-train --experiment final_001 --cv-experiment cv_001
& $py models/cnn_1d/cnn_1d.py evaluate --experiment final_001           # held-out test runs, once
& $py models/cnn_1d/cnn_1d.py predict --experiment final_001 --runs run_0012
```

Typical order: smoke check → `cross-validate` → `final-train` (fits on all
development runs, using the epoch count and learning-rate schedule from the CV
plan) → `evaluate`. `evaluate` only accepts a non-smoke, final-trained model.
Each experiment is written to `models/cnn_1d/experiments/<name>/` (config,
splits, preprocessing, provenance, history, `model.pt`, metrics, predictions);
use a new name for each experiment. Other options: `--config PATH`,
`--split-file PATH`. Details: [ML_MODELS.md](../ML_MODELS.md) and the
[hybrid data pipeline](../DATA_PIPELINE.md#hybrid-fusion-1d-cnn-data-pipeline).

## Comparing models fairly

- Compare validation / cross-validation metrics to choose a model; run the test
  evaluation once for the chosen model(s). Repeatedly checking test metrics turns
  the test set into a validation set.
- The train/validation RFs and the CV models (`random_forest_rec`, XGBoost, CNN)
  are validated differently, so their validation numbers are not strictly
  comparable; the shared held-out test runs are.
- With few runs per class, metrics are coarse: one misclassified run moves them a
  lot. Look at per-run results and confusion matrices, not only F1.
