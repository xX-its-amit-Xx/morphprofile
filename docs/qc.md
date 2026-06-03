# Quality control

Quality control is the first analytic step. `qc.run_qc(df, config)` inspects a
per-cell feature table and flags features that are unlikely to carry useful
biological signal, then reports per-plate / per-well cell counts and an
edge-well bias summary. Everything in `qc` is pure numpy/pandas — no heavy or
optional dependencies — so importing it is always cheap.

Feature and metadata columns are derived internally via
`io.split_columns(df, config.input.metadata_columns)`. Thresholds come from
`config.qc`; plate-map column names come from `config.input`.

```python
from morphprofile import qc

qc_result = qc.run_qc(df, config)            # -> QCResult
df, feature_cols = qc.apply_qc(df, config, qc_result)
```

---

## What gets flagged

A feature is **flagged** when any one of three conditions holds:

```text
flagged = low_variance OR high_nan OR position_correlated
```

### 1. Low / near-zero variance (`low_variance`)

Catches (near-)constant features that cannot separate anything and that break
downstream linear algebra (e.g. division by zero in normalization). Two
complementary rules are OR'd together:

- **Absolute variance threshold** — `variance < config.qc.low_variance_threshold`
  (default `1e-5`). Variance is computed on the non-NaN values with `ddof=1`.
- **Near-zero-variance** (caret / pycytominer rule) — a feature is near-zero
  variance when the ratio of its most-common value count to its
  second-most-common value count exceeds `1 / config.qc.freq_cut`
  **and** the fraction of unique values (`n_unique / n`) is below
  `config.qc.unique_cut`. A feature with a single distinct value (after
  dropping NaN) is always near-zero variance.

In the synthetic dataset, `Nuclei_AreaShape_EulerNumber` and
`Cells_AreaShape_ConstantFeature` are planted near-constants
(value ≈ 1 with ~`1e-4` jitter) and are flagged here.

### 2. High NaN fraction (`high_nan`)

Features whose missing-value fraction is **strictly greater** than
`config.qc.nan_threshold` (default `0.05`, i.e. 5%) are flagged: they are
unreliable and propagate NaNs into covariance estimates and models. In the
synthetic dataset, `Cytoplasm_Correlation_Costes_DNA_RNA` and
`Nuclei_Correlation_Overlap_ER_Mito` carry ~40% NaN and are flagged.

### 3. Plate-position correlation (`position_correlated`)

Features whose value correlates with plate **row** or **column** index are
spatial / edge artifacts rather than biology (uneven illumination, edge
evaporation, dispensing gradients). For each feature the Pearson correlation
against the numeric row index (`config.input.row_column`) and the numeric column
index (`config.input.column_column`) is computed on the non-NaN pairs, and the
feature is flagged when

```text
max(|corr_row|, |corr_col|) >= config.qc.position_correlation_threshold   # default 0.5
```

Correlations are computed safely: a constant feature, a constant position axis,
or fewer than two non-NaN pairs all yield `0.0` (and therefore are not flagged).
In the synthetic dataset `Cells_Location_Center_X` (rises with column) and
`Image_Intensity_MeanIntensity_AGP_Edge` (rises with edge-ness) are planted
position artifacts.

---

## The `QCResult`

`run_qc` returns a `QCResult` dataclass with:

### `feature_table` — one row per feature

| Column | Meaning |
|--------|---------|
| `n` | Number of rows (cells) inspected. |
| `nan_fraction` | Fraction of missing values. |
| `variance` | Per-feature variance (ddof=1, on non-NaN values). |
| `near_zero_variance` | Caret/pycytominer near-zero-variance flag (bool). |
| `low_variance` | `variance < threshold` OR near-zero variance (bool). |
| `high_nan` | `nan_fraction > nan_threshold` (bool). |
| `corr_row` | Pearson correlation with the row index. |
| `corr_col` | Pearson correlation with the column index. |
| `max_abs_position_corr` | `max(|corr_row|, |corr_col|)`. |
| `position_correlated` | `max_abs_position_corr >= threshold` (bool). |
| `flagged` | OR of `low_variance`, `high_nan`, `position_correlated`. |

### `plate_counts` — one row per plate

Columns: `n_cells`, `n_wells`, `mean_cells_per_well`, `min_cells_per_well`,
`median_cells_per_well`, `max_cells_per_well`. Use these to surface plate-map
problems and under-populated wells (a well with far fewer cells than its
neighbors is suspect). On the default synthetic table each plate has 480 cells
across 24 wells (20 cells/well).

### `well_counts` — one row per (plate, well)

Columns: `plate`, `well`, `n_cells`. The fine-grained version of `plate_counts`,
sorted by plate then well.

### `edge_bias` — one row per plate

Edge wells are those on the plate border: row equals the min or max row, or
column equals the min or max column, for that plate. The summary compares edge
vs. interior feature distributions:

| Column | Meaning |
|--------|---------|
| `n_edge_wells`, `n_interior_wells` | Distinct wells in each region. |
| `n_edge_cells`, `n_interior_cells` | Cells in each region. |
| `edge_cell_fraction` | `n_edge_cells / total`. |
| `median_abs_std_mean_diff` | Median across features of `|mean_edge − mean_interior| / pooled_std` — a standardized effect size of edge vs. interior. |

A large `median_abs_std_mean_diff` is a warning that edge effects dominate the
signal; consider excluding edge wells or trusting the per-plate normalization
and position-correlation flagging to handle it.

### `flagged_features` and `summary`

`flagged_features` is the list of feature names with `flagged == True`.
`summary` is a dict of headline counts: `n_features`, `n_flagged`,
`n_low_variance`, `n_high_nan`, `n_position_correlated`, `n_plates`,
`total_cells`.

---

## Dropping flagged features

QC only **flags** by default — it does not mutate your table. Dropping is opt-in
via `config.qc.drop_flagged`:

```python
df_out, feature_cols = qc.apply_qc(df, config, qc_result)
```

- If `config.qc.drop_flagged` is **false** (the default), `apply_qc` returns
  `df` unchanged together with the full feature-column list. QC then serves as a
  *diagnostic*: you see the report but keep all features (downstream
  `feature_select` in normalization will still prune redundant/constant ones).
- If `config.qc.drop_flagged` is **true**, the flagged feature columns are
  removed and `apply_qc` returns the reduced DataFrame plus the surviving
  feature columns.

### `config.qc` reference

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `nan_threshold` | float | `0.05` | Flag a feature when NaN fraction exceeds this. |
| `low_variance_threshold` | float | `1e-5` | Absolute variance floor for the low-variance flag. |
| `freq_cut` | float | `0.05` | Near-zero-variance frequency-ratio cut (flag if ratio > `1/freq_cut`). |
| `unique_cut` | float | `0.01` | Near-zero-variance unique-fraction cut (flag if `n_unique/n` below this). |
| `position_correlation_threshold` | float | `0.5` | `|corr|` with row/column index at or above which a feature is flagged. |
| `drop_flagged` | bool | `false` | If true, `apply_qc` removes flagged features. |
