# Changelog

All notable changes to **morphprofile** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-01

Initial public release: a reproducible, config-driven ML pipeline for
image-based morphological profiling (Cell Painting style) that operates on
CellProfiler / pycytominer-style **per-cell feature tables** (no image
segmentation).

### Added

- **Ingestion & schema (`io`)** — load CSV/Parquet feature tables, auto-detect
  `Metadata_`-prefixed metadata vs. numeric feature columns, and validate with a
  generated [pandera](https://pandera.readthedocs.io/) schema. CellProfiler
  feature-name parsing into `(compartment, family, measurement, channel)` parts
  for interpretable downstream importances.
- **Typed configuration (`config`)** — a single annotated YAML drives the whole
  pipeline via pydantic v2 models; unknown keys are rejected so typos fail fast.
- **Synthetic data (`datasets`)** — `make_synthetic_cell_table` produces a
  realistic per-cell table with a known batch/plate effect to remove, a
  treatment signal to keep, DMSO controls on every plate, and planted QC
  problems. Enables fully offline tests and demos.
- **Quality control (`qc`)** — flag near-constant / low-variance features,
  high-NaN features, and position-correlated (edge-effect) features, with
  optional dropping.
- **Normalization / batch correction (`normalize`)** — per-plate robust
  (MAD) normalization anchored to negative controls, standardization, optional
  whitening/sphering, and pycytominer-style feature selection. Uses the
  `pycytominer` backend when installed and otherwise falls back to an equivalent
  numpy/scikit-learn implementation.
- **Embedding & visualization (`embed`)** — PCA + UMAP embeddings with
  side-by-side plots colored by treatment and batch.
- **Modeling (`model`)** — group-aware (leak-free by plate) cross-validated
  classification with logistic regression / random forest / LightGBM and SHAP
  feature- and channel-level importances.
- **Reporting (`report`) & CLI (`cli`)** — a typer-based command line
  (`qc`, `normalize`, `embed`, `train`, `run`, `make-example-data`) and an HTML
  report summarizing the run.
- **Packaging & CI** — `pyproject.toml` with `full`/`dev` extras, a
  Dockerfile, a conda `env.yml`, and a GitHub Actions workflow testing on
  Python 3.11 and 3.12.

### Notes

- Heavy optional dependencies (`lightgbm`, `shap`, `umap-learn`,
  `pycytominer`) are imported lazily so `import morphprofile` works without
  them; install them via the `full` extra.
- Licensed under the **GNU General Public License v3.0**.

[Unreleased]: https://github.com/morphprofile/morphprofile/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/morphprofile/morphprofile/releases/tag/v0.1.0
