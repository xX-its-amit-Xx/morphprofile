# Modeling and interpretation

The model module trains classifiers to predict the experimental **treatment**
of each cell from its morphological feature vector, evaluates them with
**group-aware cross-validation by plate**, and explains the best model by
mapping SHAP importances back onto Cell Painting channels and compartments.

```python
from morphprofile import model

result = model.train_and_evaluate(df, config, outdir)   # -> ModelResult
result.metrics                  # per-model balanced accuracy + per-fold detail
result.figures                  # confusion_matrix, shap_channels (Paths)
result.shap_channel_importance  # tidy DataFrame (channel/compartment/family)
result.shap_feature_importance  # per-feature mean |SHAP|
result.models                   # fitted final estimators (fit on all data)
result.cv_predictions           # out-of-fold predictions of the first model
```

All heavy/optional dependencies (`lightgbm`, `shap`) are imported lazily, so
`import morphprofile.model` stays cheap and works without the `full` extras.

---

## Why group-aware CV by plate

The danger in a screen is that residual per-plate **batch structure** leaks into
the model. If cells from the *same plate* appear in both the training and the
test fold, the classifier can memorize that plate's nuisance fingerprint and
recognize its test cells by batch rather than by biology. The reported accuracy
then looks great but **does not generalize** to a new plate.

### A concrete leakage example

Suppose plate `Plate1` happens to have a slightly elevated Mito intensity
(a batch artifact, not biology) and also contains some `TreatmentA` wells. With
ordinary random K-fold, `Plate1`'s cells are scattered across all folds. A model
trained on the other folds still sees `Plate1` cells in training, learns
"elevated Mito on this plate ↔ these label proportions", and predicts the
held-out `Plate1` cells using that leaked batch signal. Accuracy is inflated.

**Group-aware CV** fixes this: every plate is assigned wholly to one fold.
`Plate1` is either entirely in train or entirely in test for a given split, so
the model can never see *any* `Plate1` cell at training time when `Plate1` is the
test set. The score now measures generalization to *unseen plates* — exactly the
question that matters.

`cross_validate_grouped` enforces this with a hard assertion per fold: it
computes the train and test group sets and asserts they are disjoint, raising
`AssertionError` on any leakage.

### `StratifiedGroupKFold`

`make_group_cv(n_splits, n_groups, random_state)` returns an sklearn
`StratifiedGroupKFold(shuffle=True, random_state=...)`. It is:

- **Grouped**: folds are split along `config.model.group` (default
  `Metadata_Plate`), so no plate spans the train/test boundary.
- **Stratified**: it also tries to keep the class (treatment) proportions
  similar across folds, so every fold has a usable label mix.

The number of splits is clamped to `min(cv_folds, max(2, n_groups))` — you
cannot have more plate-disjoint folds than you have plates, and never fewer than
2. This is why the synthetic generator places **every treatment on every plate**:
group-aware stratified CV needs each plate to contain a mix of classes.

---

## Estimators

`build_estimator(name, class_weight, random_state)` returns an sklearn
`Pipeline` that ingests the raw, NaN-containing feature matrix directly (it
median-imputes inside the pipeline, so you never have to pre-impute):

| `name` | Pipeline | Notes |
|--------|----------|-------|
| `logreg` | median-impute -> `StandardScaler` -> multinomial `LogisticRegression(max_iter=2000)` | The **baseline**: linear, fast, well-calibrated, hard to overfit. If a fancy model barely beats logreg, the extra complexity is not buying signal. |
| `random_forest` | median-impute -> `RandomForestClassifier(n_estimators=300)` | Nonlinear, no scaling needed, handles feature interactions. |
| `lightgbm` | median-impute -> `LGBMClassifier(n_estimators=300, verbosity=-1)` | Gradient-boosted trees; usually the strongest on tabular morphology. **Optional** (lazy import). |

`class_weight` (`config.model.class_weight`, default `balanced`) reweights
classes inversely to frequency so rare treatments are not ignored; `"none"` maps
to `None` (no reweighting). `random_state` is threaded into every stochastic
component.

### LightGBM is optional and degrades gracefully

`lightgbm` is part of the `full` extra and is imported lazily inside
`build_estimator`. If it is **not installed** and `lightgbm` is in
`config.model.models`, `build_estimator` raises a clear `ImportError`;
`train_and_evaluate` **catches it**, records `metrics["lightgbm"] =
{"skipped": "lightgbm not installed"}`, notes it, and continues with the other
models. The pipeline never crashes for a missing optional model. Drop
`lightgbm` from `config.model.models` (e.g. `models: [logreg]`) to silence it
entirely, or `pip install morphprofile[full]` to enable it.

---

## Metrics and figures

For each requested model, `train_and_evaluate` runs group-aware CV and records:

- `balanced_accuracy_mean` and `balanced_accuracy_std` across folds;
- `per_fold`: a list of `{fold, balanced_accuracy, n_test, test_groups}`.

**Balanced accuracy** (the mean per-class recall) is used instead of plain
accuracy because treatment classes are usually imbalanced (many DMSO controls,
fewer of each compound). Plain accuracy would let a model score well by always
predicting the majority class; balanced accuracy does not.

The **confusion matrix** (`figures["confusion_matrix"]`) is built from the
out-of-fold predictions of the **best** model (highest mean balanced accuracy)
and plotted **row-normalized** (each row sums to 1, i.e. per-true-class
fractions). This shows *which* treatments get confused with *which* — a far more
diagnostic view than a single number. Off-diagonal mass concentrated between two
compounds suggests they produce similar morphologies.

`cv_predictions` holds the first successful model's out-of-fold predictions with
columns `y_true, y_pred, fold, row_index`, so you can audit individual mistakes.

A final estimator per successful model is also fit on **all** data and returned
in `result.models` (for reuse / interpretation), separate from the CV scoring.

---

## SHAP mapped back to morphology

When `config.model.shap = true`, the best model is explained with SHAP
(`shap`, lazy import). `compute_shap` unwraps the fitted pipeline — pushing the
data through every preprocessing step so the explainer sees exactly the array
the final estimator was trained on — and computes the **mean `|SHAP|` per
feature**:

- tree models (`lightgbm`, `random_forest`) use `shap.TreeExplainer`;
- `logreg` uses `shap.LinearExplainer`;
- for multiclass problems the absolute SHAP values are averaged across classes.

To keep SHAP tractable, at most `config.model.max_shap_samples` rows (default
`500`) are fed to the explainer, subsampled reproducibly with the model's
`random_state`.

### From features to biology

A per-feature importance list is hard to interpret across hundreds of features.
`map_shap_to_channels` parses every feature name with
`io.parse_feature_names` and **averages importance within each group** of three
groupings: `channel` (DNA/RNA/ER/AGP/Mito/...), `compartment`
(Cells/Nuclei/Cytoplasm/Image), and `family` (Intensity/Texture/AreaShape/...).
Features whose part is unrecognized (e.g. channel-agnostic AreaShape features)
are labeled `"unknown"`. The result is a tidy long DataFrame with columns
`[grouping, group, importance, n_features]`.

This is the payoff of the data contract: you can ask *"which stain drives the
treatment separation?"* and read it straight off `shap_channel_importance`, and
`figures["shap_channels"]` renders it as horizontal bar charts (by channel and
by compartment). If SHAP errors for any reason, it is caught and noted — it
**never** crashes training; the metrics and confusion matrix are still produced.

### `config.model` reference

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `target` | str | `Metadata_Treatment` | Column to predict. |
| `group` | str | `Metadata_Plate` | CV group — never leak this across folds. |
| `models` | list of `logreg`/`random_forest`/`lightgbm` | `[logreg, lightgbm]` | Estimators to train. |
| `cv_folds` | int | `5` | Requested folds (clamped to the number of groups). |
| `shap` | bool | `true` | Compute SHAP importance + figure for the best model. |
| `max_shap_samples` | int | `500` | Cap on rows fed to SHAP. |
| `class_weight` | `balanced` \| `none` | `balanced` | Class reweighting. |
| `random_state` | int | `0` | Seed threaded into every stochastic component. |
