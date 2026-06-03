# Normalization (batch correction) and feature selection

`normalize.normalize_table(df, config)` removes the nuisance variation in a
Cell Painting screen and prunes redundant features, following the pycytominer
`normalize -> feature_select` workflow. It has a pure numpy/pandas/sklearn
fallback that runs everywhere, plus an optional pycytominer backend.

```python
from morphprofile import normalize

result = normalize.normalize_table(df, config)   # -> NormalizeResult
result.data          # normalized + feature-selected DataFrame (metadata kept)
result.feature_cols  # surviving feature columns
result.steps         # human-readable list of operations applied, in order
```

All transforms **preserve metadata columns, row order, and the original index**.

---

## The nuisance to remove

In a screen the plate a cell was imaged on and the experimental batch add
*additive shifts* to every feature. These shifts are shared by every well on a
plate — **including the DMSO negative controls**. Because the controls carry the
same shift as the treated wells, *subtracting the per-plate control center*
removes the shift while leaving the biological (treatment) signal intact. This
is the whole reason normalization is **control-anchored** and **per-plate**.

The synthetic generator bakes this in: a per-plate and per-batch additive shift
is added to all features, the DMSO controls carry the same shift, so per-plate
MAD normalization to controls removes it.

---

## `mad_robustize` (the default)

`config.normalize.method = "mad_robustize"` calls `robust_mad_normalize`, the
pycytominer `mad_robustize` equivalent. Within each group
(`config.normalize.groupby`, default `Metadata_Plate`):

```text
center = median(anchor)                         # per feature
scale  = MAD(anchor) * 1.4826                   # per feature
x_norm = (x − center) / (scale + epsilon)       # applied to ALL rows of the group
```

- **`anchor`** is the set of rows used to estimate `center`/`scale`. When
  control-anchored (`config.normalize.use_negative_controls = true`), the anchor
  is the negative-control rows *within that plate only*; the transform is then
  applied to every row of the plate. If a plate has no controls, the estimate
  falls back to all rows of that plate.
- **MAD** is the median absolute deviation, `median(|x − median(x)|)`.
- **`1.4826`** (`normalize.MAD_SCALE`, = `1 / Φ⁻¹(3/4)`) makes `MAD * 1.4826` a
  consistent estimator of the standard deviation for normally distributed data,
  so robust scores are on roughly the same scale as a z-score.
- **`epsilon`** (`config.normalize.sphering.epsilon` is separate; the
  location/scale epsilon defaults to `1e-6` inside `robust_mad_normalize`)
  prevents division by zero for (near-)constant features.

Robust statistics (median/MAD) are used instead of mean/std because raw
per-cell morphology features are heavy-tailed and full of outliers; the median
and MAD are not dragged around by a handful of extreme cells.

---

## `standardize`

`config.normalize.method = "standardize"` calls `standardize_normalize`:
per-group **z-scoring** with mean and standard deviation (optionally
control-anchored the same way):

```text
x_norm = (x − mean(anchor)) / std(anchor)
```

A zero or NaN standard deviation is replaced by `1`, so constant features map to
`0`. Use this when your features are already reasonably Gaussian and
outlier-free; otherwise prefer `mad_robustize`.

---

## Sphering / whitening

After location/scale normalization, `normalize.sphere` optionally **whitens** the
features so that the transformed covariance is the identity — decorrelating
features and equalizing their variances. Controlled by
`config.normalize.sphering`.

NaNs are first imputed with the per-column median (computed on the fit rows),
then the data are centered by the per-feature mean (estimated on the fit rows
when `fit_on_controls` is set). The whitening matrix comes from the
eigendecomposition of the covariance `C = V diag(w) Vᵀ` of the centered fit
data:

| `method` | Transform | Notes |
|----------|-----------|-------|
| `zca` (default) | `Xw = Xc · V · diag(1/√(w+ε)) · Vᵀ` | **ZCA**: whitened data stay in the original feature space (rotation-preserving), so dimensions remain interpretable as "feature-like". |
| `pca` | `Xw = Xc · V · diag(1/√(w+ε))` | **PCA whitening**: whitened data live in the principal-component basis (axes are PCs, not original features). |
| `zca-cor` | as `zca`, on the **correlation** matrix | Features are divided by their std before forming `C`, so `C` is the correlation (not covariance) matrix. Use when feature scales differ wildly. |
| `pca-cor` | as `pca`, on the correlation matrix | PCA-whitening variant of the `-cor` family. |

`epsilon` (default `1e-6`) regularizes the eigenvalues before the
inverse-square-root, stabilizing the transform when some directions have
near-zero variance. With `fit_on_controls = true` (default) the centering and
whitening matrix are fit on the negative controls and applied to all rows;
falls back to all rows if the mask selects nothing.

---

## Feature selection

After normalization, `normalize.feature_select` prunes feature columns
following pycytominer-style operations. Controlled by
`config.normalize.feature_select`. Operations are applied **in the order listed**
(default `[variance_threshold, correlation_threshold, drop_na_columns]`):

| Operation | What it drops |
|-----------|---------------|
| `variance_threshold` | Zero / near-zero-variance features: variance at or below `LOW_VARIANCE_FLOOR` (`1e-5`, also catches *noisy-constant* columns whose values are all distinct) **or** matching the caret rule via `freq_cut` / `unique_cut`. |
| `correlation_threshold` | For each pair with `|corr| > corr_threshold` (default `0.9`), drops the **lower-variance** member, greedily, so no surviving pair exceeds the threshold. (Missing values are mean-imputed first so the correlation is well-defined.) |
| `drop_na_columns` | Features whose NaN fraction exceeds `na_cutoff` (default `0.05`). |
| `blocklist` | Features whose names contain a known-bad substring (`normalize.BLOCKLIST_SUBSTRINGS`): `Costes` colocalization coefficients (notoriously noisy) and raw absolute location/center columns (`Location_Center`, `Location_CenterMassIntensity`, `Location_MaxIntensity`) that encode plate position, not biology. |

`blocklist` is **not** in the default operation list; add it explicitly to use
it. The low-variance floor (`LOW_VARIANCE_FLOOR = 1e-5`) intentionally matches
`config.qc.low_variance_threshold`, so QC flagging and feature selection agree
on what "near-constant" means.

---

## The pycytominer convention

The orchestrator follows pycytominer's **`normalize -> feature_select`** order.
When `config.normalize.use_pycytominer = true` **and** `pycytominer` is
importable, the location/scale and feature-select steps are delegated to
pycytominer inside a guarded `try`/`except`:

- `pycytominer.normalize(..., method="mad_robustize" | "standardize",
  samples="<control column> == '<value>'" )` for the control-anchored step;
- `pycytominer.feature_select(..., operation=[...], corr_threshold, na_cutoff,
  freq_cut, unique_cut)` for selection.

If pycytominer is **not installed** (as in this environment) or the call raises,
the numpy/sklearn fallback above runs automatically — same math, same config,
no behavior change required. `result.steps` records which path ran (e.g.
`pycytominer_normalize[mad_robustize]` vs `mad_robustize[groupby=Metadata_Plate]`).

---

## When and how to disable correction

Set `config.normalize.enabled = false` to make the **entire** step a
pass-through: `normalize_table` returns the table unchanged with
`steps == ["disabled"]`. This is the recommended way to compare *corrected vs.
uncorrected* results — run the embedding/model once with `enabled: true` and
once with `enabled: false` and compare the UMAP-by-batch plots and the
group-aware CV scores. (Uncorrected data typically clusters by batch and yields
a misleadingly high score that does not generalize across plates.)

Finer-grained switches:

- `method: spherize_only` skips location/scale normalization but still spheres.
- `sphering.enabled: false` keeps location/scale normalization but no whitening.
- `feature_select.enabled: false` keeps all features after normalization.
- `use_negative_controls: false` anchors normalization to *all* rows of each
  plate instead of the controls (use only when you have no reliable controls;
  see the [FAQ](faq.md)).

### `config.normalize` reference

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `enabled` | bool | `true` | If false, the whole step is a pass-through. |
| `method` | `mad_robustize` \| `standardize` \| `spherize_only` | `mad_robustize` | Location/scale method (`spherize_only` skips it). |
| `groupby` | str | `Metadata_Plate` | Column whose unique values define the normalization groups. |
| `use_negative_controls` | bool | `true` | Anchor center/scale to negative controls per group. |
| `use_pycytominer` | bool | `true` | Delegate to pycytominer when it is importable. |
| `sphering.enabled` | bool | `true` | Apply whitening after normalization. |
| `sphering.method` | `zca` \| `pca` \| `zca-cor` \| `pca-cor` | `zca` | Whitening variant. |
| `sphering.epsilon` | float | `1e-6` | Eigenvalue regularizer. |
| `sphering.fit_on_controls` | bool | `true` | Fit the whitening transform on controls only. |
| `feature_select.enabled` | bool | `true` | Run feature selection after normalization. |
| `feature_select.operations` | list | `[variance_threshold, correlation_threshold, drop_na_columns]` | Operations, applied in order. |
| `feature_select.corr_threshold` | float | `0.9` | Drop one of any pair with `|corr|` above this. |
| `feature_select.na_cutoff` | float | `0.05` | Drop features with NaN fraction above this. |
| `feature_select.freq_cut` | float | `0.05` | Near-zero-variance frequency-ratio cut. |
| `feature_select.unique_cut` | float | `0.01` | Near-zero-variance unique-fraction cut. |
