# Machine learning models

## Current data, target and workflow

The hybrid 1D-CNN defaults to `data/final_runs` and predicts each window's
`printer_health` (healthy = 0, failing = 1). It uses
`data/final_runs/cnn_split.json` for its whole-run assignments. The Random Forest
and XGBoost split described below is separate. Explicit CNN options
`--dataset mock` and `--dataset real` retain the legacy nozzle target for
`data/mock_runs` and `data/runs`, respectively.

Models learn from individual 10-second windows (2-second stride) of their training
runs. For the 28 tabular features, every feature, including the means and dominant
frequencies, is computed only from measurements inside its own window. To guard
against memorizing runs, weights start with equal total weight per run, validation
holds out whole runs, and RF training reports a memorization check comparing
held-out 1-minute blocks of seen (train) runs with accuracy on the unseen validation runs. Window means
that stay nearly constant within a print but differ between prints (for example
temperature set points) can let a model recognise prints; a large memorization gap
is the signal to investigate. The CNN uses 13 auxiliary inputs and gives
healthy and failing windows equal total training weight.

RF and XGBoost provide a `live` command that scores each new window of the run being
recorded and appends to `predictions/<dataset>/live/<run>_live_predictions.csv`.
Every window inherits its print label; this is not a verified instantaneous fault-onset
label. Exception: a run relabelled after recording (currently `run_0002`, failing from
`window_0321`; `run_0006`, failing from `window_0177`; `run_0007`, failing from `window_0147`; `run_0008`, failing from `window_0153`, with its post-print windows `window_0621`–`window_0772` removed; `run_0009`, failing from `window_0074`; and `run_0010`, failing from `window_0369` at about 80% of the run although its filament stall begins at `window_0088`, with its last two zero-velocity windows removed; `run_0011`, failing in full, with its last three zero-velocity windows removed; `run_0012`, failing from `window_0050` (last 90% of the print) although no window shows forward feed, printed 5 °C cooler than the other runs; `run_0015`, failing from `window_0151`; `run_0016`, failing from `window_0085`, with its post-print zero-velocity windows `window_0457`–`window_0515` removed; `run_0017`, failing from `window_0089`; `run_0018`, failing from `window_0037` (last 90% of the print) although no window after the start-of-print purge shows feed, printed 10 °C cooler than the healthy runs; `run_0019`, failing in full, recorded from 19% progress; `run_0021`, failing in full; `run_0024`, failing from `window_0179`, an under-feeding run whose feed partly recovers after the switch; `run_0026`, failing from `window_0134`, an under-feeding run printed 20 °C cooler than the healthy runs; and `run_0027`, failing in full, also at 175 °C, with its last 91 windows `window_0489`–`window_0579` removed because their sensor features are missing after a clock discontinuity) has window labels that switch from healthy to failing, recorded in its
`labels/label_changes.json`. The window labels are the training and evaluation targets;
run-level uses (split stratification, per-run summaries) treat a run as failing if any
window is failing, matching its `print_labels.csv`. The switch point is an operator
annotation, not a measured onset (see DATA_PIPELINE.md §4). Scores are not calibrated physical probabilities. No live CNN integration
is implemented. `run_pipeline.py` remains the live recording/feature entry point.
Sections below that describe mock datasets, nozzle_health and data/runs record the
earlier mock-data workflow and results.

Mock recordings are temporary workflow data. Generated vibration, thermal and
fault responses are provisional. Shared references include held-out recordings,
so run-isolated mock tests are not independent experimental validation. Never
combine `data/mock_runs` and `data/runs` implicitly. Temperature error can encode
experimental temperature interventions; retain it in this approved baseline and
interpret results accordingly. Stationary filament intervals can be normal pauses.

## Random Forest and XGBoost

Random Forest (`models/random_forest`) fits on the `train` runs only, scores the
`validation` runs, and its `test` command scores the `test` runs once; the saved model
is the one trained on `train` alone, so validation metrics describe it. With few runs
per class, validation and test each hold only a few runs (for example one healthy run),
so their metrics are coarse. `random_forest_rec` keeps leave-one-run-out validation
on `train_validation`.
XGBoost trains printer_health (healthy=0, failing=1) on `--dataset final_runs`
(default) using `data/final_runs/split.json` unless `--split-file` is given. Unexpected labels,
mixed feature versions, mismatched windows and invalid numeric inputs are rejected.
The shared RF per-run loader remains unchanged. All 28 features remain selected by
default; --features and --exclude remain available, including temperature error.
XGBoost validates predictor names against the six API and 22 sensor features in
DATA_PIPELINE.md. Unexpected feature columns are rejected during training and
prediction, including numeric generation metadata. Saved-model feature selections
are checked against the same allowlist; CSV and model feature order is preserved.

XGBoost uses the shared split and the CNN's four run-stratified folds
(sorted development IDs, shuffle=True, seed=42). Each fold trains from scratch;
run-balanced sample weights (equal total weight per run) come from that fold's
training windows. The final model starts fresh on
all development runs, then scores the held-out test runs. Hyperparameters remain
300 trees, depth 3, learning rate .05, subsample 1.0, colsample_bytree .8,
min_child_weight 5, reg_lambda 1, binary:logistic, logloss, hist, default max_bin
256, n_jobs=-1 and seed 42. Threshold is .5; no early stopping, tuning, calibration,
scaling or imputation is performed. Native NaN handling retains partial windows.
All-selected-features-missing windows receive insufficient_data and blank predictions;
they are counted explicitly and excluded from metric calculations and fitting.

Generated outputs are under models/xgboost/artifacts/final_runs/:
printer_health_model.joblib, printer_health_oof_predictions.csv,
printer_health_test_predictions.csv, printer_health_feature_importance.csv and
metrics.json (earlier mock outputs keep their nozzle_health names). Existing nonempty output directories refuse training; deliberately
archive prior outputs before rerunning. Legacy outputs remain untouched.
The model bundle retains model/features/target/threshold and adds dataset,
feature_version, training_runs, creation time and library versions. Only the final
model is saved. metrics.json retains the existing evaluation path for pooled OOF
metrics and adds fold_evaluations, test_evaluation, exact splits, effective model
configuration, separate coverage diagnostics and eligibility counts. Precision,
recall, F1, balanced accuracy, confusion matrices and per-run summaries retain
Bella's calculations; coverage warnings retain the >=10 percentage-point rule.

Prediction loads only the selected dataset's nozzle model, checks feature version
and ordered inputs, and accepts fully unlabeled feature files. If labels are present,
the existing label consistency checks apply. Outputs under predictions/<dataset>/
retain identifiers, UTC boundaries, failing score and predicted class, adding status,
available_feature_count and seen_in_training. A run absent from training is not
necessarily independent of synthetic generation. Scores are not calibrated failure
probabilities. `live` scores new windows of a recording in progress.

```powershell
python models/xgboost/xgboost_model.py train
python models/xgboost/xgboost_model.py predict --run run_0008
python models/xgboost/xgboost_model.py live
```

Mock tests retain shared generation references, including held-out recordings;
these are workflow evaluations, not independent experimental validation. CNN and
XGBoost share run partitions but differ in eligible windows. RF's existing outputs
use a different dataset and protocol. Direct performance comparisons require these
differences to be addressed explicitly.

## Compact hybrid architecture

The PyTorch model jointly learns from acceleration `(B,3,7670)` and 13
standardized auxiliary inputs `(B,13)` in 10-second windows on a 767 Hz grid.
The CLI reads the root configuration for new training by default and the saved
experiment configuration for prediction and evaluation.

| Stage | Saved 24-filter model | Default training configuration |
|---|---|---|
| Conv1/ReLU, kernel 15 | 3 → 8 channels | 3 → 8 channels |
| Conv2/ReLU, kernel 7 | 8 → 16 channels | 8 → 16 channels |
| Conv3/ReLU, kernel 5 | 16 → 24 channels | 16 → 32 channels |
| Global average pooling | 24 vibration features | 32 vibration features |
| Concatenate 13 auxiliary features | 37 inputs | 45 inputs |
| Hidden layer and dropout | 37 → 16, dropout 0.35 | 45 → 16, dropout 0.20 |
| Output | 16 → 1 logit | 16 → 1 logit |
| Trainable parameters | **3,849** | **4,625** |

The convolution stride and dilation are 1, and the symmetric padding is 7, 3,
and 2. Each convolution is followed by ReLU and max pooling with kernel and
stride 2. The pooled sequence lengths are 3,835, 1,917, and 958. The fused
hidden layer uses ReLU before dropout. Kaiming normal initialization applies
to convolution and hidden weights, with zero biases. The output layer retains
PyTorch initialization. The local receptive field is 50 samples, about 65 ms.
Global average pooling summarizes local responses over the full window and
discards their order. Max pooling does not provide anti-aliasing.

Legacy configs without architecture settings reconstruct the original
16 → 32 → 64 model with 17,185 parameters. Eren (2017), DOI
10.1155/2017/8617315, provides precedent for compact raw-vibration CNNs.

## Auxiliary feature order and units

1. `api_extruder_temperature_mean` (degrees C)
2. `api_extruder_temperature_std` (degrees C)
3. `api_extruder_temperature_slope` (degrees C/s)
4. `api_extruder_temperature_error` (current minus target, degrees C)
5. `api_head_velocity_mean` (scalar 3D speed, mm/s)
6. `api_head_velocity_std` (mm/s)
7. `filament_velocity_mean` (signed mm/s, including retractions)
8. `filament_movement_rate_std` (mm/s)
9. `filament_movement_fraction_pct` (percentage, not fraction)
10. `filament_longest_no_movement_interval_s` (seconds)
11. `thermocouple_temperature_mean` (degrees C)
12. `thermocouple_temperature_std` (degrees C)
13. `thermocouple_temperature_slope` (degrees C/s)

Read existing saved features without recomputing them. All 13 must be finite.
Do not impute, forward-fill, add missingness indicators, or require the 15 unused
engineered acceleration features to be present. See FEATURE_DEFINITIONS_PROPOSAL.md
for formulas and DATA_PIPELINE.md for the complete hybrid input contract.

## Window preparation and cache

Use existing IDs and exact UTC boundaries: ten-second half-open windows every two
seconds. Match API and sensor outputs by run/window ID and verify timestamps and
labels. The raw branch uses mapped UTC; receipt time is not an acquisition clock.
Version 5 acceleration uses m/s^2, including the recorded X gravity offset. Reject
unverified older feature versions rather than silently mixing units.

Baseline: 767 Hz, uniform grid `start + n/767`, n = 0..7669; at least
ceil(0.99 * 10 * 767) = 7594 in-window observations; span >= 9.99 seconds;
maximum internal/interpolation gap 0.0025 seconds; one continuous segment and
finite XYZ. Adjacent observations outside the window may bracket grid points
only within the same run/segment and gap bound. Reject unsupported endpoints;
never extrapolate, zero-fill, stretch time, or interpolate across segments.
A future online implementation must wait for boundary observations and respect
arrival latency; the offline algorithm is not a zero-look-ahead guarantee.

`data/cnn_cache/<dataset>/<fingerprint>/run_NNNN/` contains unnormalized
`acceleration.npy`, `auxiliary.npy`, `windows.csv`, `eligibility.csv`, and
`manifest.json`. Each run has its own source/preprocessing fingerprint. Source
hashes cover raw sensor CSV, both feature CSVs, print labels, settings, and for
final runs any label change annotation. Final-run manifests record the target
and label mapping as well as feature order, configuration, and version. Changing
preparation semantics requires incrementing that version. No cache crosses dataset
roots. Preparation streams CSV and retains compact arrays for one run at a time.

The .npy files reserve candidate-window capacity; the first manifest `eligible`
rows are populated and indexed by windows.csv. Unused trailing capacity is never
loaded. Memory maps avoid loading the complete cache. This trades modest disk
space for simpler incremental writing. About 1.59 GB holds all 17,246 candidate
mock acceleration tensors, before metadata. Original recordings remain untouched.

The cache holds input data, not learned CNN features or weights. Every epoch uses
the inputs again but avoids repeated CSV parsing and interpolation. Test caches
are prepared only in explicit final evaluation (or explicit recorded-run prediction).

## Normalization and training weights

Fit separate XYZ and 13-feature population Z-score statistics on eligible training
windows only. Compute each run's mean and second moment, then average these moments
equally across training runs. Overlapping windows remain part of this input
population. Compute variance as E[x^2]-E[x]^2 with numerical nonnegativity clipping.
Standard deviation below 1e-8 uses scale 1; affected indices are recorded in the
preprocessing artifact. Do not normalize per window. Validation, test and inference
reuse fitted scales; each CV fold gets independent statistics. Smoke runs fit
statistics only on their selected window subset.

The training loss uses binary cross-entropy with logits. For N eligible windows
from R runs, a window from run r with n_r eligible windows starts with weight
w=N/(R*n_r). The `class_balanced` mode divides each weight by the total initial
weight of its window class, then rescales all weights to mean one. Healthy and
failing windows each receive half of the total training weight. The training
batch loss is mean(w * BCE). Validation loss averages per-run mean BCE.
Legacy configurations without `weight_mode` use equal-run weights directly.

## Training configuration

Defaults in models/cnn_1d/config.json:

- AdamW with initial learning rate 0.0003, weight decay 0.0001, betas (0.9, 0.999),
  and epsilon 1e-8.
- Batch size 32; maximum 50 epochs; FP32; seed 42; automatic CUDA/CPU selection.
- Four CPU threads by default; DataLoader workers zero for predictable Windows use.
- ReduceLROnPlateau on run-balanced validation loss: factor 0.5, patience 3,
  absolute threshold 0.0001, minimum LR 1e-6. Four consecutive bad epochs trigger
  reduction after a baseline/best observation.
- Early stopping: ten non-improving epochs with absolute minimum improvement
  0.0001. Save every lower-loss checkpoint; restore the best checkpoint afterward.
- Training windows shuffled each epoch; validation/test ordered; final partial
  batches retained. Dropout is disabled for evaluation.
- Output is a logit during training; sigmoid exactly once during inference.
  Score >= 0.5 is failing. Any later threshold tuning must use development data.

Software/hardware can affect exact reproducibility. Save versions, effective
settings, splits, source fingerprints and random states. Current cache loading is
single-process; benchmark before introducing workers or mixed precision.

## Splits, cross-validation and final training

Test and development runs come from the `test` and `train_validation` lists in
`data/final_runs/cnn_split.json`. The five test runs are 0008, 0013, 0016, 0025
and 0027. The 22 development run IDs are sorted and stratified on their
`print_labels.csv` label in four folds with shuffle=True and seed 42. The
training/validation counts are 16/6, 16/6, 17/5 and 17/5. The fixed `train`
command uses fold 0. CV saves the exact IDs in each fold and validates each
development run once. Four-fold operation requires at least four development
runs per run-level class. Runs with zero eligible windows remain assigned but
are excluded from fitting and scoring and listed in the experiment reports.
Each final-runs training and validation partition needs eligible windows of both
classes. Normalization uses eligible training runs only.

After non-smoke CV, final_plan.json records the integer median best epoch (minimum
one) and per-epoch median learning rate across folds, carrying a fold's last LR
forward when needed. Final training starts a fresh network on all 22 development
runs, refits normalization, and uses that fixed epoch count/LR schedule without
validation or test-driven stopping. Final testing then evaluates the saved final
model on the reserved five runs. Dataset/target/config/split mismatches and smoke-derived
final plans are rejected. Do not repeatedly tune against the final test report.

## Comparing learning rate and dropout

The `compact_tuning_001` sweep trained four configurations of the 32-filter
model across the same four development folds for 16 fits. All fits used
per-epoch validation, checkpoint selection, learning-rate scheduling, and early
stopping.

| Experiment | Config under `models/cnn_1d/` | Initial learning rate | Dropout | Mean fold balanced accuracy |
|---|---|---:|---:|---:|
| `cv_default` | `config.json` | 0.0003 | 0.20 | 52.6% |
| `cv_lower_lr` | `configs/compact_lower_lr.json` | 0.0001 | 0.20 | 53.3% |
| `cv_higher_lr` | `configs/compact_higher_lr.json` | 0.0006 | 0.20 | 52.7% |
| `cv_higher_dropout` | `configs/compact_higher_dropout.json` | 0.0003 | 0.35 | 53.6% |

To repeat the sweep, use a new group name:

```powershell
$cnnGroup = "compact_tuning_002"
python models/cnn_1d/cnn_1d.py cross-validate --experiment-group $cnnGroup --experiment cv_default
python models/cnn_1d/cnn_1d.py cross-validate --experiment-group $cnnGroup --experiment cv_lower_lr --config models/cnn_1d/configs/compact_lower_lr.json
python models/cnn_1d/cnn_1d.py cross-validate --experiment-group $cnnGroup --experiment cv_higher_lr --config models/cnn_1d/configs/compact_higher_lr.json
python models/cnn_1d/cnn_1d.py cross-validate --experiment-group $cnnGroup --experiment cv_higher_dropout --config models/cnn_1d/configs/compact_higher_dropout.json
```

Compare mean balanced accuracy from the four fold-level reports in
`fold_*/artifacts/metrics.json`. Also inspect healthy and failing recall and
individual fold results. Use the selected experiment's `--cv-experiment` and
matching `--config` for `final-train`. Reserve the test runs for final evaluation.

A separate one-epoch comparison on the same folds used 0.35 dropout for both
widths and reached 55.3% mean balanced accuracy with 32 filters and 51.7% with
24 filters. The 24-filter model carried forward the dropout setting selected
by the 32-filter sweep.

## Evaluation report generation

`evaluate.py` scores the selected checkpoint against recorded labels. It writes
precision, recall, F1 (failing class), balanced accuracy, confusion matrix ordered
[healthy,failing], window counts, evaluated runs and per-run summaries matching
existing RF/XGBoost conventions. Per-run summaries use the original print label
and include scored window counts by true label, a window confusion matrix,
the fraction predicted failing and the mean score.
Undefined metrics are null. Classification metrics pool windows; early stopping
uses run-balanced BCE. Clearly distinguish these weightings.

Fixed training produces validation_predictions.csv and metrics.json. CV saves fold
reports and pooled printer_health_oof_predictions.csv plus metrics.json. Final test
reports live in test_evaluation/ to preserve prior experiment records. history.csv
contains epoch training/validation losses and learning rates. No graphical report
is generated in this baseline. Eligibility reports record rejection reasons and
run IDs and retention counts by window label; auxiliary completeness can reduce acceleration-only
retention. Final numbers must come from preparation rather than assumed audit values.

## Source files, interfaces and artifacts

`cnn_1d.py` is the CLI; model.py defines the network; data.py prepares/loads inputs;
train.py trains and cross-validates; evaluate.py reports metrics; predict.py loads
saved models. requirements-cnn.txt adds PyTorch while preserving recorder requirements.

Run from repository root with the environment containing requirements-cnn.txt:

```powershell
python models/cnn_1d/cnn_1d.py prepare
python models/cnn_1d/cnn_1d.py train --experiment smoke_001 --smoke
python models/cnn_1d/cnn_1d.py train --experiment baseline_001
python models/cnn_1d/cnn_1d.py train --experiment baseline_001 --resume
python models/cnn_1d/cnn_1d.py cross-validate --experiment cv_001
python models/cnn_1d/cnn_1d.py final-train --experiment final_001 --cv-experiment cv_001
python models/cnn_1d/cnn_1d.py evaluate --experiment final_001
python models/cnn_1d/cnn_1d.py predict --experiment final_001 --runs run_0006
```

`--dataset` defaults to `final_runs`. Use `--config` for alternate settings and
`--split-file` to override `data/final_runs/cnn_split.json`. The legacy mock
workflow defaults to `data/mock_metadata/split.json`, and legacy real recordings
require an explicit `--split-file`.
The prepare command defaults to development runs; --runs can restrict preparation.
Smoke mode uses two training runs and two validation runs (both classes), eight
eligible windows per run, and two epochs. Its metrics are execution checks only.

`experiments/final_runs/<name>/artifacts/` holds model.pt (state dictionary), config.json,
preprocessing.json, splits.json, provenance.json, selection.json, history.csv,
metrics.json and validation predictions as applicable. Resume checkpoints contain
current weights, optimizer/scheduler state, RNG state and stopping counters. Resume
only trusted local checkpoints; it uses full PyTorch deserialization. Resume
requires the same configuration, split and normalization. CV has fold_0..fold_3
subdirectories plus combined artifacts. New experiments refuse existing names.
Legacy experiment paths remain `experiments/<name>/`.

Use `--experiment-group compact_tuning_001` to store related experiments under
`models/cnn_1d/experiments/final_runs/compact_tuning_001/`. Give each CV
configuration a distinct `--experiment` name, such as `cv_default` or
`cv_lower_lr`. Pass the same group to `final-train` along with the winning
`--cv-experiment`, its matching config, and a new experiment name such as
`final`. Use that group and final experiment name for `evaluate` or `predict`.
The held-out report then goes in `compact_tuning_001/final/test_evaluation/`.

## Saved 24-filter final model

The selected model is in
`models/cnn_1d/experiments/final_runs/final_cnn/final/`. Keep
`artifacts/model.pt`, `artifacts/config.json`, and `artifacts/preprocessing.json`
together for prediction. The final fit used 20 eligible development prints,
one epoch at 0.0003, 50/50 class-balanced loss, 0.35 dropout, batch size 32,
and weight decay 0.0001. New training with the root config uses up to 50 epochs
and 0.20 dropout. With a validation split it can stop early.

At the 0.50 threshold, the selected model evaluated 1,879 eligible windows from
all five reserved prints. The saved report and predictions are under
`test_evaluation/`.

| Metric | Held-out result |
|---|---:|
| Accuracy | 73.4% |
| Balanced accuracy | 72.1% |
| Healthy recall | 92.9% |
| Failing recall | 51.4% |
| Failing precision | 86.5% |
| Failing F1 | 64.5% |
| ROC AUC | 0.826 |
| Run accuracy using mean score per print | 60.0% (3 of 5) |

| Actual ↓ / Predicted → | Healthy | Failing |
|---|---:|---:|
| Healthy | 925 | 71 |
| Failing | 429 | 454 |

Accuracy and ROC AUC were computed from saved window predictions. Run accuracy
uses the mean failing score of each print with the same 0.50 threshold. The
five test prints informed the architecture comparison. Use new prints to
confirm performance of the selected design.

Recreate the 24-filter training recipe from the repository root:

```powershell
python models/cnn_1d/cnn_1d.py final-train --experiment-group final_cnn --experiment reproduced_001 --retrain-from final
```

This starts a fresh fit with the saved seed, class balancing, architecture, and
one-epoch schedule. It verifies dataset, target, and run assignments before
fitting on development windows. Use the original recordings, labels, and
software environment. Weight values can vary with hardware or library versions.
For the exact original weights, use the checkpoint in `final_cnn/final/`.

Prediction loads saved settings/scales and does not refit them. Outputs preserve
run/window identifiers and UTC boundaries and contain printer_health scores and labels.
Existing run labels are required by the current recorded-run loader. Live unlabeled
inference is a later integration task. Never delete original data to rebuild a cache.

## Verification and limitations

Use `python -m unittest discover -s tests -p test_cnn_final_runs.py -v` in the
CNN environment for migration checks without training. Existing CNN tests
cover shapes, parameter count, gradients, serialization, interpolation, endpoint
support, gaps, segments, invalid XYZ, equal-run normalization/weighting, metric
conventions and scheduler patience. Integration smoke training verifies actual mock
files, artifact writing and checkpoint evaluation. Passing these tests establishes
software behavior, not fault detection accuracy. Full CV and final testing are
separate expensive commands after data correctness is verified.

In the final-runs experiments, `run_0002` and `run_0028` had no eligible windows
and were skipped. Both lacked windows with all 13 required auxiliary values
and failed the raw acceleration checks. `run_0028` has five candidate windows
and no raw sensor samples. The other 20 development runs supplied 9,347
eligible windows.

### Implementation verification record

The initial smoke experiment `smoke_001` prepared development runs 0001, 0002,
0010 and 0005. Exact eligible counts including boundary support were 671/707,
611/647, 614/650 and 400/421 respectively. Training used eight windows per run
from 0001/0002 and validation used eight per run from 0010/0005 for two epochs.
These are smoke execution results, not full development or test performance.
Reserved test measurements were not used. Full experiments were subsequently completed; see the results below.


### Completed full mock experiments

The five-stage workflow completed using the approved baseline configuration and
seed 42. No settings were tuned against reserved test measurements.

- Development preparation: 12,968 / 13,804 windows eligible (6,580 healthy,
  6,388 failing); all 24 runs retained.
- `full_fixed_001`: 18 training / 6 validation runs; 3,233 validation windows.
- `full_cv_001`: four run-stratified folds, pooled OOF predictions for all 12,968
  eligible development windows.
- Fixed training and all CV folds selected epoch 1 as best, and stopped after
  epoch 11 under patience 10. Later training reduced training loss while worsening
  validation loss. This baseline generalizes poorly on these mock partitions.
- `full_final_001`: a fresh model trained on all 24 development runs for one epoch
  at LR 0.001, as selected by the agreed median-best-epoch rule. This was the
  development-selected full final fit, not smoke mode.
- Final test evaluation ran once on all six reserved runs, retaining 3,084 windows.

| Evaluation | Precision | Recall | F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| Fixed validation | 0.538462 | 0.340688 | 0.417329 | 0.537365 |
| Four-fold pooled OOF | 0.402907 | 0.290701 | 0.337728 | 0.436232 |
| Final held-out mock test | 0.349912 | 0.437454 | 0.388817 | 0.395198 |

Final test confusion matrix (rows true, columns predicted, healthy then failing):
`[[606, 1111], [769, 598]]`. Threshold remained 0.5. Test predictions, scores,
window identities and metrics were checked for consistency. These results do not
establish real-world nozzle detection and must not be compared directly against
the existing RF/XGBoost results on different data and evaluation partitions.

Reports are under each experiment's artifacts/metrics.json; the final test report
is full_final_001/test_evaluation/metrics.json with test_predictions.csv. Final
weights and fitted preprocessing are in full_final_001/artifacts/. No additional
training or threshold tuning was performed after examining test results.

### XGBoost mock migration verification

The initial migrated baseline completed four CV fits and one final development fit.
OOF evaluation retained 13,804 windows; final test evaluation retained 3,442.
OOF precision/recall/F1/balanced accuracy: 0.496800 / 0.543783 / 0.519231 / 0.500459.
Test precision/recall/F1/balanced accuracy: 0.356145 / 0.607208 / 0.448961 / 0.305820.
Saved-model prediction on run_0008 succeeded; this run belongs to final training.
Checks verified partition isolation, unique window identities, report counts,
all-missing abstention, partial-input scoring, empty evaluation handling and invalid
schema/run-path rejection. No settings were tuned after inspecting test results.
These mock results do not demonstrate real-world fault detection.
