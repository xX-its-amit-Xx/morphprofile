# Architecture

morphprofile is a small library plus a thin Typer CLI. Each analytic stage
lives in its own module, exposes a single uniform **orchestration entrypoint**
that takes `(df, config, ...)`, and returns a plain dataclass. The CLI and the
report generator are just orchestrators that call these entrypoints in order.

The package is deliberately **import-light at the top level**: heavy optional
dependencies (`lightgbm`, `shap`, `umap-learn`, `pycytominer`) are imported
*lazily* inside the functions that use them, so `import morphprofile` is fast
and works even when the optional `full` extras are absent. `morphprofile/__init__.py`
eagerly imports only `config` and `io`.

---

## Module map

| Module | Responsibility | Heavy deps (all lazy) |
|--------|----------------|-----------------------|
| `morphprofile.io` | Ingestion, schema validation, column splitting, feature-name parsing, negative-control masks, writing. The **contract** every other module builds on. | none (pandera imported at module top with a version shim) |
| `morphprofile.config` | Pydantic v2 typed config schema (`Config` + sub-models), `Config.from_dict`, `load_config`. Unknown keys are forbidden. | none |
| `morphprofile.datasets` | `make_synthetic_cell_table(...)` — a realistic offline per-cell table with planted batch effects, treatment signal, and QC problems. | none |
| `morphprofile.qc` | Quality-control flagging (variance, NaN, position correlation), per-plate/well counts, edge-well bias. Pure numpy/pandas. | none |
| `morphprofile.normalize` | Batch correction (`mad_robustize`, `standardize`), sphering (ZCA/PCA), feature selection. Optional pycytominer backend. | `pycytominer` (lazy, guarded) |
| `morphprofile.embed` | PCA + UMAP embedding and side-by-side colored scatter figures. | `umap-learn` (lazy), matplotlib/seaborn |
| `morphprofile.model` | Group-aware treatment classification, balanced accuracy, confusion matrix, SHAP mapped to channels/compartments. | `lightgbm`, `shap` (lazy), matplotlib/seaborn |
| `morphprofile.report` | `generate_report(config, outdir=None)` — runs/loads the stages and writes one self-contained report document. | (delegates to the above) |
| `morphprofile.cli` | Typer app exposing `qc`, `normalize`, `embed`, `train`, `report`, `run`, `make-example-data`. Entry point `morphprofile = morphprofile.cli:app`. | none directly |

---

## The uniform orchestration contract

Every stage exposes one top-level entrypoint with the same shape. Each
entrypoint derives its own feature/metadata columns *internally* via
`io.split_columns(df, config.input.metadata_columns)` and reads its sub-config
and column names from `config`. Callers (the CLI and `report.py`) never have to
pre-split columns.

```python
qc.run_qc(df, config) -> QCResult
qc.apply_qc(df, config, qc_result) -> (DataFrame, list[str] feature_cols)

normalize.normalize_table(df, config) -> NormalizeResult
    # .data: DataFrame, .feature_cols: list[str], .steps: list[str]

embed.run_embedding(df, config, outdir, tag="") -> EmbedResult
    # .figures: dict[str, Path], .pca_coords, .umap_coords,
    # .feature_cols, .explained_variance

model.train_and_evaluate(df, config, outdir) -> ModelResult
    # .metrics: dict, .figures: dict[str, Path],
    # .shap_channel_importance, .shap_feature_importance,
    # .models: dict, .cv_predictions

report.generate_report(config, outdir=None) -> Path
```

Each result object is a simple `@dataclass` defined in its own module
(`QCResult`, `NormalizeResult`, `EmbedResult`, `ModelResult`). Because the
synthetic feature-table column names match the config defaults,
`Config.from_dict({"input": {"path": "x"}})` is a valid config for working over
a `make_synthetic_cell_table()` frame.

### Typical wiring (what `report` / `run` do)

```python
from morphprofile import load_config, io
from morphprofile import qc, normalize, embed, model

config = load_config("examples/example_config.yaml")
df = io.load_features(config.input.path, config.input.format)
df = io.validate_features(df, metadata_columns=config.input.metadata_columns)

qc_result = qc.run_qc(df, config)
df, _feat = qc.apply_qc(df, config, qc_result)        # drops flags iff qc.drop_flagged

norm = normalize.normalize_table(df, config)          # batch correction + select
embedded = embed.run_embedding(norm.data, config, outdir)   # PCA + UMAP figures
result = model.train_and_evaluate(norm.data, config, outdir) # group-aware CV + SHAP
```

---

## The data contract

morphprofile follows the **pycytominer / Cell Painting** conventions so that
real CellProfiler exports work without renaming.

### Metadata vs feature columns

A column is **metadata** if its name starts with the `Metadata_` prefix
(`io.METADATA_PREFIX`, case-sensitive) *or* it is non-numeric. Everything else
is a **feature**. `io.split_columns(df, metadata_columns=None)` returns
`(feature_cols, meta_cols)`:

- If `metadata_columns` is given explicitly (from `config.input.metadata_columns`),
  exactly those columns are metadata and all remaining *numeric* columns are
  features.
- If it is `None`, metadata is auto-detected via `io.infer_metadata_columns`.
- Feature columns are **always restricted to numeric dtype**; any leftover
  non-numeric column is pushed into metadata so downstream math never sees
  strings.

The canonical plate-map metadata columns (configurable in `config.input`) are:

| Column | Default name | Meaning |
|--------|--------------|---------|
| plate | `Metadata_Plate` | Imaging plate (the normalization / CV group). |
| well | `Metadata_Well` | Well id, e.g. `A01`. |
| row | `Metadata_Row` | Numeric plate row index (1-based). |
| column | `Metadata_Column` | Numeric plate column index (1-based). |
| treatment | `Metadata_Treatment` | Perturbation label (the classifier target). |
| batch | `Metadata_Batch` | Experimental batch. |

The **negative control** is identified by a `(column, value)` pair, default
`(Metadata_Treatment, DMSO)`. `io.negative_control_mask(df, column, value)`
returns a boolean Series; it raises `KeyError` if the column is missing but
returns an all-`False` mask (no exception) if the value is simply absent, so
callers can decide how to handle plates with no controls.

### Feature-name parsing

CellProfiler feature names follow the pattern
`<Compartment>_<Family>_<...measurement...>_<Channel>`, e.g.
`Cells_Intensity_MeanIntensity_DNA`. `io.parse_feature_name(name)` decodes one
name into a frozen `FeatureName(raw, compartment, family, measurement, channel)`;
`io.parse_feature_names(names)` returns a tidy DataFrame with columns
`feature, compartment, family, measurement, channel`.

Recognized vocabularies (module constants in `io`):

- `COMPARTMENTS = ("Cells", "Cytoplasm", "Nuclei", "Image")`
- `FEATURE_FAMILIES = ("AreaShape", "Intensity", "Texture", "Granularity",
  "Correlation", "RadialDistribution", "Neighbors", "Location", "Number",
  "Children", "Parent")`
- `CHANNELS = ("DNA", "RNA", "ER", "AGP", "Mito", "Brightfield")`

Channel matching is **exact on whole tokens** (case-insensitive) to avoid false
hits such as `Center` matching `er` -> `ER`. Known imaging prefixes
(`Orig`, `Corr`, `Illum`, `Rescale`, `Smooth`) are stripped first so `OrigDNA`
-> `DNA`. A `CHANNEL_ALIASES` map normalizes raw stain tokens (e.g. `Hoechst`,
`DAPI` -> `DNA`; `Phalloidin`, `WGA`, `Actin`, `Golgi` -> `AGP`;
`MitoTracker` -> `Mito`). Any part that cannot be recognized is `None`.

This parsing is exactly what lets `model.map_shap_to_channels` aggregate
per-feature SHAP importances back onto interpretable biology.

### Validation

`io.validate_features(df, ...)` builds and runs a `pandera` schema
(`io.build_feature_schema`):

- feature columns must be numeric (`float`), may be `NaN` (`nullable=True`);
- metadata columns accept any dtype;
- `required_metadata` columns must be present and non-null;
- extra columns are allowed (`strict=False`);
- with `lazy=True` (default) all schema violations are collected and reported
  together instead of failing on the first error.

### I/O formats

`io.load_features(path, format="auto")` reads CSV or Parquet, inferring the
format from the suffix (`.parquet`/`.pq` -> parquet; `.csv`/`.txt`/`.tsv`/`.gz`
-> csv, tab-separated for `.tsv`). `io.write_features(df, path, format="auto")`
writes the matching format and creates parent directories.
