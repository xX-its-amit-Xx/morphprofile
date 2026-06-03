# morphprofile

A reproducible machine-learning pipeline for **image-based morphological
profiling** (Cell Painting style). morphprofile takes a CellProfiler /
pycytominer-style **per-cell feature table** — hundreds of morphological
measurements (shape, intensity, texture, granularity, ...) plus `Metadata_`
columns — and runs it through schema validation, quality control, batch
correction, embedding/visualization, group-aware classification, and a single
self-contained HTML/Markdown report.

There is **no image segmentation** in this package: it starts from features
that a tool such as CellProfiler already extracted. morphprofile is the
*downstream* analysis: clean the features, remove the plate/batch nuisance
variation, and recover (and interpret) the biological treatment signal.

License: GNU GPL v3.0. Target Python 3.11+.

---

## The pipeline at a glance

```text
                 ┌───────────────────────────────────────────────────────────┐
                 │                  morphprofile pipeline                      │
                 └───────────────────────────────────────────────────────────┘

   feature table (CSV / Parquet)
            │
            ▼
   ┌──────────────┐    io.load_features / io.split_columns
   │     load     │    read table; partition columns into features vs Metadata_
   └──────┬───────┘
          ▼
   ┌──────────────┐    io.validate_features (pandera schema)
   │   validate   │    features numeric/nullable; required metadata present
   └──────┬───────┘
          ▼
   ┌──────────────┐    qc.run_qc / qc.apply_qc
   │      QC      │    flag low/near-zero variance, high-NaN, position-correlated
   └──────┬───────┘    + per-plate counts + edge-well bias (optionally drop flags)
          ▼
   ┌──────────────┐    normalize.normalize_table
   │  normalize   │    per-plate mad_robustize / standardize anchored to controls
   └──────┬───────┘    (removes the batch/plate shift)
          ▼
   ┌──────────────┐    (part of normalize.normalize_table)
   │feature_select│    variance / correlation / NaN / blocklist pruning
   └──────┬───────┘    + optional ZCA/PCA sphering (whitening)
          ▼
   ┌──────────────┐    embed.run_embedding
   │    embed     │    PCA -> UMAP, plotted side-by-side colored by treatment & batch
   └──────┬───────┘
          ▼
   ┌──────────────┐    model.train_and_evaluate
   │    model     │    group-aware CV by plate; logreg / random_forest / lightgbm;
   └──────┬───────┘    balanced accuracy + confusion matrix + SHAP-by-channel
          ▼
   ┌──────────────┐    report.generate_report
   │    report    │    one document tying configs, figures, and metrics together
   └──────────────┘
```

The whole run is driven by a single YAML config (see
[`examples/example_config.yaml`](../examples/example_config.yaml) and the
[CLI / config reference](cli.md)). Random seeds are threaded from the config
into every stochastic step, so a run is reproducible end to end.

---

## Why each step matters

- **Batch effect is the enemy.** In a real screen, the plate a cell was imaged
  on and the experimental batch add large nuisance shifts to every feature.
  Without correction, an embedding clusters by plate/batch and a classifier
  "cheats" by reading off the batch. morphprofile removes this with robust
  per-plate normalization anchored to the DMSO negative controls, then *checks*
  the removal visually (UMAP colored by batch) and quantitatively
  (group-aware CV by plate).
- **Group-aware evaluation is honest.** Cross-validation folds are split by
  plate so no plate is ever shared between train and test. This measures how
  well the *biological* signal generalizes to unseen plates rather than how
  well the model memorized residual batch structure.
- **Interpretation maps back to biology.** SHAP feature importances are
  aggregated back onto Cell Painting channels (DNA, RNA, ER, AGP, Mito),
  compartments (Cells, Nuclei, Cytoplasm, Image), and measurement families
  (Intensity, Texture, ...), so you can ask "which stain drives the
  separation?" and get an answer.

---

## Documentation

| Page | What's in it |
|------|--------------|
| [Architecture](architecture.md) | Module-by-module map, the uniform orchestration entrypoints, and the data contract (`Metadata_` convention, feature-name parsing). |
| [Quality control](qc.md) | What each QC flag means, the thresholds, per-plate counts, edge-well bias, and how flagged features are dropped. |
| [Normalization](normalization.md) | The math of `mad_robustize`, standardize, ZCA/PCA sphering, feature selection, the pycytominer convention, and when to disable correction. |
| [Modeling](modeling.md) | Group-aware CV (with a leakage example), `StratifiedGroupKFold`, balanced accuracy / confusion matrix, LightGBM vs logreg, and SHAP-by-channel interpretation. |
| [CLI & config reference](cli.md) | Every command (`qc`, `normalize`, `embed`, `train`, `report`, `run`, `make-example-data`) with examples, plus a full config field reference. |
| [Datasets](datasets.md) | Public real data (JUMP cpg0016 via the Cell Painting Gallery; BBBC021), how the cookbook accesses them, and the offline synthetic generator. |
| [FAQ](faq.md) | Do I need CellProfiler? Why per-plate? No DMSO controls? Suspiciously high accuracy? Missing optional deps? And more. |

---

## Quick start

```bash
# 1. Generate a synthetic dataset to play with offline (no download needed).
morphprofile make-example-data --out examples/data/synthetic_features.parquet

# 2. Run the whole pipeline from a config.
morphprofile run examples/example_config.yaml

# or run one stage at a time:
morphprofile qc        examples/example_config.yaml
morphprofile normalize examples/example_config.yaml
morphprofile embed     examples/example_config.yaml
morphprofile train     examples/example_config.yaml
morphprofile report    examples/example_config.yaml
```

A minimal config only needs an input path; every other field has a sensible
default:

```yaml
input:
  path: examples/data/synthetic_features.parquet
```
