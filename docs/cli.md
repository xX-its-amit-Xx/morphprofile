# CLI and config reference

morphprofile installs a single command-line entry point, `morphprofile`
(a [Typer](https://typer.tiangolo.com/) app, registered as
`morphprofile = morphprofile.cli:app`). Every analytic command takes a path to a
YAML config and writes its outputs under `config.output.dir`.

```bash
morphprofile --help
morphprofile <command> --help
```

All commands are reproducible: the random seed(s) in the config are threaded
into every stochastic step, and figures are saved (never shown) honoring
`config.output.figure_format` and `config.output.dpi`.

---

## Commands

Each command loads and validates the config with
`morphprofile.config.load_config`, loads the feature table with
`morphprofile.io.load_features`, derives feature/metadata columns internally,
and calls the matching orchestration entrypoint.

### `make-example-data`

Generate a synthetic per-cell Cell Painting table for offline use (no download
required), via `morphprofile.datasets.make_synthetic_cell_table`. Use this to
produce the input the example config points at.

```bash
# Default 1440-cell table (3 plates x 24 wells x 20 cells, 31 features + 6 metadata).
morphprofile make-example-data --out examples/data/synthetic_features.parquet

# Smaller/larger variants and a fixed seed.
morphprofile make-example-data --out data/tiny.csv --plates 2 --rows 3 --cols 4 \
    --cells-per-well 8 --seed 1
```

This is the only command that does not require an existing input table.

### `qc`

Run quality control (`qc.run_qc` + `qc.apply_qc`): flag low/near-zero-variance,
high-NaN, and plate-position-correlated features; report per-plate/well counts
and edge-well bias; optionally drop flagged features
(`config.qc.drop_flagged`). See [Quality control](qc.md).

```bash
morphprofile qc examples/example_config.yaml
```

### `normalize`

Run batch correction + feature selection (`normalize.normalize_table`):
control-anchored per-plate `mad_robustize` / `standardize`, optional ZCA/PCA
sphering, and pycytominer-style feature selection. Writes the normalized feature
table under the output directory. See [Normalization](normalization.md).

```bash
morphprofile normalize examples/example_config.yaml
```

### `embed`

Compute the PCA + UMAP embedding and the side-by-side colored scatter figures
(`embed.run_embedding`), colored by the `config.embed.color_by` tokens
(e.g. treatment and batch). UMAP is skipped gracefully if `umap-learn` is not
installed (the PCA figure is still produced). See
[Architecture](architecture.md) for the result shape.

```bash
morphprofile embed examples/example_config.yaml
```

### `train`

Train and evaluate treatment classifiers with group-aware CV by plate
(`model.train_and_evaluate`): balanced accuracy, confusion matrix, and
SHAP-by-channel for the best model. LightGBM is skipped gracefully if not
installed. See [Modeling](modeling.md).

```bash
morphprofile train examples/example_config.yaml
```

### `report`

Run (or assemble) the full pipeline and write one self-contained report tying
configs, figures, and metrics together (`report.generate_report`). Returns the
path to the report file.

```bash
morphprofile report examples/example_config.yaml
```

### `run`

Run the whole pipeline end to end — load -> validate -> QC -> normalize ->
embed -> train -> report — from a single config.

```bash
morphprofile run examples/example_config.yaml
```

---

## Full config reference

The config is a single YAML file validated by pydantic v2; **unknown keys are
rejected** so typos fail fast. Every field has a default, so a minimal config is
just:

```yaml
input:
  path: examples/data/synthetic_features.parquet
```

See [`examples/example_config.yaml`](../examples/example_config.yaml) for a
fully-annotated example. The tables below list every field, its type, default,
and meaning (the defaults are also valid for the synthetic table, whose column
names match them).

### Top level (`Config`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `input` | `InputConfig` | (required) | Where the table lives and which columns are metadata. |
| `qc` | `QCConfig` | defaults | Quality-control thresholds. |
| `normalize` | `NormalizeConfig` | defaults | Batch correction + feature selection. |
| `embed` | `EmbedConfig` | defaults | PCA + UMAP embedding. |
| `model` | `ModelConfig` | defaults | Group-aware classifier training. |
| `output` | `OutputConfig` | defaults | Output directory and figure format. |
| `seed` | int | `0` | Global seed. |

### `input` (`InputConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `path` | str | (required) | Path to the feature table (CSV or Parquet). |
| `format` | `auto` \| `csv` \| `parquet` | `auto` | Override format detection. |
| `metadata_columns` | list of str \| null | `null` | Explicit metadata columns; `null` auto-detects the `Metadata_` prefix. |
| `plate_column` | str | `Metadata_Plate` | Plate id column (normalization / CV group). |
| `well_column` | str | `Metadata_Well` | Well id column. |
| `row_column` | str | `Metadata_Row` | Numeric plate-row index column. |
| `column_column` | str | `Metadata_Column` | Numeric plate-column index column. |
| `treatment_column` | str | `Metadata_Treatment` | Perturbation label column. |
| `batch_column` | str | `Metadata_Batch` | Experimental batch column. |
| `negative_control` | `NegativeControl` | defaults | How to identify negative-control wells. |

### `input.negative_control` (`NegativeControl`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `column` | str | `Metadata_Treatment` | Column identifying controls. |
| `value` | str | `DMSO` | Value marking a control well. |

### `qc` (`QCConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `nan_threshold` | float | `0.05` | Flag a feature when its NaN fraction exceeds this. |
| `low_variance_threshold` | float | `1e-5` | Absolute variance floor for the low-variance flag. |
| `freq_cut` | float | `0.05` | Near-zero-variance frequency-ratio cut. |
| `unique_cut` | float | `0.01` | Near-zero-variance unique-fraction cut. |
| `position_correlation_threshold` | float | `0.5` | `|corr|` with row/column index at/above which to flag. |
| `drop_flagged` | bool | `false` | If true, drop flagged features downstream. |

### `normalize` (`NormalizeConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `enabled` | bool | `true` | If false, the whole step is a pass-through. |
| `method` | `mad_robustize` \| `standardize` \| `spherize_only` | `mad_robustize` | Location/scale method. |
| `groupby` | str | `Metadata_Plate` | Group within which to normalize. |
| `use_negative_controls` | bool | `true` | Anchor to negative controls per group. |
| `sphering` | `SpheringConfig` | defaults | Whitening transform. |
| `feature_select` | `FeatureSelectConfig` | defaults | Feature pruning. |
| `use_pycytominer` | bool | `true` | Use pycytominer backend when installed. |

### `normalize.sphering` (`SpheringConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `enabled` | bool | `true` | Apply whitening after normalization. |
| `method` | `zca` \| `pca` \| `zca-cor` \| `pca-cor` | `zca` | Whitening variant. |
| `epsilon` | float | `1e-6` | Eigenvalue regularizer. |
| `fit_on_controls` | bool | `true` | Fit the transform on controls, apply to all. |

### `normalize.feature_select` (`FeatureSelectConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `enabled` | bool | `true` | Run feature selection after normalization. |
| `operations` | list of `variance_threshold` / `correlation_threshold` / `drop_na_columns` / `blocklist` | `[variance_threshold, correlation_threshold, drop_na_columns]` | Operations, applied in order. |
| `corr_threshold` | float | `0.9` | Drop one of any pair with `|corr|` above this. |
| `na_cutoff` | float | `0.05` | Drop features with NaN fraction above this. |
| `freq_cut` | float | `0.05` | Near-zero-variance frequency-ratio cut. |
| `unique_cut` | float | `0.01` | Near-zero-variance unique-fraction cut. |

### `embed` (`EmbedConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `pca_components` | int | `50` | PCA components (capped at `min(n_features, n_samples-1)`). |
| `umap` | `UMAPConfig` | defaults | UMAP parameters. |
| `color_by` | list of str | `[treatment, batch]` | Metadata tokens to color the scatter panels by. `treatment`/`batch`/`plate` resolve to the matching `input` columns; other tokens are literal column names. |
| `aggregate` | bool | `false` | If true, embed per-well aggregated (mean) profiles instead of per-cell. |
| `random_state` | int | `0` | Seed for PCA/UMAP. |

### `embed.umap` (`UMAPConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `n_neighbors` | int | `15` | UMAP neighborhood size (capped at `n_samples-1`). |
| `min_dist` | float | `0.1` | UMAP minimum distance. |
| `metric` | str | `euclidean` | Distance metric. |

### `model` (`ModelConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `target` | str | `Metadata_Treatment` | Column to predict. |
| `group` | str | `Metadata_Plate` | CV group (never leaked across folds). |
| `models` | list of `logreg` / `random_forest` / `lightgbm` | `[logreg, lightgbm]` | Estimators to train. |
| `cv_folds` | int | `5` | Requested folds (clamped to the number of groups). |
| `shap` | bool | `true` | Compute SHAP importance + figure for the best model. |
| `max_shap_samples` | int | `500` | Cap on rows fed to SHAP. |
| `class_weight` | `balanced` \| `none` | `balanced` | Class reweighting. |
| `random_state` | int | `0` | Seed for stochastic components. |

### `output` (`OutputConfig`)

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `dir` | str | `outputs` | Directory for figures, tables, and the report. |
| `figure_format` | `png` \| `pdf` \| `svg` | `png` | Saved figure format. |
| `dpi` | int | `150` | Figure resolution. |
