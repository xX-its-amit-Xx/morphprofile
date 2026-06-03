# morphprofile

A reproducible ML pipeline for image-based morphological profiling (Cell Painting style).

[![CI](https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?logo=githubactions&logoColor=white)](https://github.com/morphprofile/morphprofile/actions)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

`morphprofile` takes a CellProfiler / pycytominer-style **per-cell feature table**
(CSV or Parquet) and runs a reproducible pipeline: schema validation -> quality
control -> per-plate batch correction -> embedding/visualization -> group-aware
classification with interpretable, channel-level feature importances. There is
**no image segmentation** here; the input is the feature table that upstream
tools (CellProfiler) already produced.

---

## What is Cell Painting?

Cell Painting is a high-content microscopy assay in which a population of cells
is stained with roughly six inexpensive fluorescent dyes that mark distinct
organelles and structures — **DNA** (Hoechst), **RNA** (SYTO 14), the
**ER** (concanavalin A), **AGP** (phalloidin + WGA, marking actin, Golgi, and
the plasma membrane), and **Mito** (MitoTracker) — and then imaged across the
corresponding fluorescence channels. Image-analysis software such as
[CellProfiler](https://cellprofiler.org/) segments each cell into compartments
(Cells, Nuclei, Cytoplasm) and measures **hundreds to thousands of morphological
features per cell** — shape (`AreaShape`), intensity (`Intensity`), texture
(`Texture`), granularity (`Granularity`), correlation between channels, radial
distribution, and so on. Stacked together, these per-cell measurements form a
high-dimensional **phenotypic profile** that captures how a perturbation
(a compound, a gene knockdown) reshapes cellular morphology — without anyone
having to name the phenotype in advance.

## Why plate-position batch effects cause false phenotypes

Morphological readouts are exquisitely sensitive to *where* and *when* a sample
was processed, not just to the biology. Wells on the **edge** of a plate
evaporate faster and sit at slightly different temperatures than interior wells,
so their cells systematically differ. Plates run on different **days**, by
different operators, on different **instruments**, or in different reagent
**batches** drift relative to one another. None of this is biology — it is
nuisance variation. The danger is **confounding**: if the treatment layout is
correlated with plate or well position (for example, a compound always lives in
the same corner, or all of TreatmentB is on Plate 3), a classifier can hit high
accuracy by quietly learning *"which plate is this?"* or *"is this an edge
well?"* instead of *"what did the drug do?"*. The result is a **false
phenotype** — a signal that looks impressive in-sample but does not replicate on
a new plate or in another lab. `morphprofile` defends against this on two
fronts: it **normalizes each plate to its own negative controls** so the shared
per-plate/per-batch shift cancels out, and it uses **group-aware
cross-validation** in which a whole plate is held out at a time, so the same
plate never appears in both the training and test folds. The synthetic dataset
shipped with the package plants exactly this structure (a per-plate + per-batch
additive shift on every feature, anchored by DMSO controls on every plate) so
you can watch correction work.

## The normalize -> select -> model workflow

The pipeline follows the [pycytominer](https://github.com/cytomining/pycytominer)
convention, in this fixed order:

1. **Normalize (per plate, anchored to controls).** Within each plate, every
   feature is robustly centered and scaled — median and MAD (median absolute
   deviation, the `mad_robustize` method) — using the **DMSO negative-control**
   wells on that same plate as the reference distribution. Because the
   nuisance shift is shared by the controls, this subtraction removes the
   plate/batch effect while preserving treatment signal.
2. **Sphering / whitening (optional).** A ZCA/PCA whitening transform
   (`normalize.sphering`) can be fit on the controls and applied to all wells to
   decorrelate features.
3. **Feature selection.** pycytominer-style operations drop uninformative
   columns: `variance_threshold` (near-zero-variance), `correlation_threshold`
   (one of each highly correlated pair), and `drop_na_columns` (too many NaNs).
4. **Group-aware modeling.** Only *then* do we train classifiers, with
   cross-validation grouped by plate so no plate leaks across folds, and map
   SHAP importances back to interpretable Cell Painting channels.

The entire normalization step is **toggleable** (`normalize.enabled: false`),
which makes it easy to run the pipeline twice — corrected vs. uncorrected — and
see for yourself how much "phenotype" was really batch effect.

---

## Features

- **`io`** — load CSV/Parquet feature tables, split `Metadata_` columns from
  numeric features, validate with a generated [pandera](https://pandera.readthedocs.io/)
  schema, and parse CellProfiler feature names into
  `(compartment, family, measurement, channel)` parts.
- **`qc`** — flag high-NaN, low/near-zero-variance, and position-correlated
  (edge-effect) features; report per-plate and per-well cell counts and
  edge-well bias.
- **`normalize`** — per-plate robust (median/MAD) normalization anchored to
  negative controls, optional sphering, and pycytominer-style feature selection,
  with a pure numpy/sklearn fallback when pycytominer is not installed.
- **`embed`** — PCA + UMAP embeddings with side-by-side plots colored by
  treatment and batch, so batch correction is visible at a glance.
- **`model`** — group-aware (leave-plate-out) cross-validated classifiers
  (logistic regression, random forest, optional LightGBM) with SHAP importances
  aggregated to the channel level.
- **`report`** — assemble figures and metrics from a run into a single report.
- **`cli`** — a [Typer](https://typer.tiangolo.com/) command-line interface that
  drives the whole pipeline (or any single step) from one YAML config.

---

## Install

`morphprofile` targets **Python 3.11+**. The core install pulls only
lightweight, broadly-available scientific dependencies.

```bash
# Core install (editable, from a clone)
pip install -e .

# Optional heavy extras: lightgbm, shap, umap-learn, pycytominer
pip install -e ".[full]"

# Development extras: pytest, pytest-cov
pip install -e ".[dev]"
```

The optional libraries (`umap-learn`, `shap`, `lightgbm`, `pycytominer`) are
imported **lazily**, so `import morphprofile` works without them. When they are
absent the pipeline degrades gracefully — UMAP/SHAP steps are skipped, LightGBM
falls back to the always-available models, and normalization uses a built-in
numpy/sklearn implementation of the pycytominer convention.

### conda

```bash
conda env create -f env.yml
conda activate morphprofile
pip install -e .
```

### Docker

```bash
docker build -t morphprofile .
docker run --rm -v "$PWD:/work" -w /work morphprofile \
  morphprofile run examples/example_config.yaml
```

---

## Quickstart

### 1. Generate the example dataset

```bash
morphprofile make-example-data examples/data/synthetic_features.parquet
```

This writes the synthetic per-cell Cell Painting table (3 plates x 24 wells x 20
cells = 1440 rows, 37 columns) used throughout the docs. Its column names match
the config defaults, so the bundled config works against it out of the box.

### 2. Run the full pipeline

```bash
morphprofile run examples/example_config.yaml
```

The config's `input.path` points at
`examples/data/synthetic_features.parquet`, and outputs (figures, metrics,
report) land under `outputs/` (`output.dir`).

### 3. Run individual steps

Each step reads the same YAML config and can be run on its own:

```bash
morphprofile qc        examples/example_config.yaml   # QC flags + count plots
morphprofile normalize examples/example_config.yaml   # per-plate MAD + select
morphprofile embed     examples/example_config.yaml   # PCA + UMAP figures
morphprofile train     examples/example_config.yaml   # group-aware classifiers
morphprofile report    examples/example_config.yaml   # assemble the report
```

### Python API

```python
import morphprofile as mp
from morphprofile import qc, normalize

config = mp.Config.from_dict({"input": {"path": "examples/data/synthetic_features.parquet"}})
df = mp.io.load_features(config.input.path)
qc_result = qc.run_qc(df, config)                 # QCResult: flags, counts, summary
norm = normalize.normalize_table(df, config)      # NormalizeResult: data, feature_cols, steps
print(qc_result.flagged_features, norm.steps)
```

Every orchestration entrypoint (`qc.run_qc`, `normalize.normalize_table`,
`embed.run_embedding`, `model.train_and_evaluate`, `report.generate_report`)
derives its feature/metadata columns internally via
`io.split_columns(df, config.input.metadata_columns)` and reads its own
sub-config from `config`. Because the synthetic table's column names match the
config defaults, `Config.from_dict({"input": {"path": "..."}})` is a complete,
valid configuration.

---

## Project layout

```
morphprofile/
├── src/morphprofile/
│   ├── __init__.py        # import-light top level; lazy heavy deps
│   ├── io.py              # load / split / validate / parse feature names
│   ├── config.py          # pydantic v2 config schema (Config + sub-models)
│   ├── datasets.py        # make_synthetic_cell_table()
│   ├── qc.py              # run_qc / apply_qc
│   ├── normalize.py       # normalize_table (MAD, sphering, feature select)
│   ├── embed.py           # run_embedding (PCA + UMAP)
│   ├── model.py           # train_and_evaluate (group-aware CV + SHAP)
│   ├── report.py          # generate_report
│   └── cli.py             # Typer CLI (run / qc / normalize / embed / train / report)
├── examples/
│   ├── example_config.yaml
│   └── data/              # generated by `make-example-data` (git-ignored)
├── tests/                 # pytest suite + conftest fixtures
├── docs/                  # narrative documentation
├── cookbook/              # real-data demos (JUMP cpg0016, BBBC021)
├── pyproject.toml
├── LICENSE                # GNU GPL v3.0
└── README.md
```

---

## Documentation and cookbook

- **[`docs/`](docs/)** — narrative guides covering the config schema, the QC
  flags, the normalization math, and group-aware evaluation.
- **[`cookbook/`](cookbook/)** — end-to-end demos on real public data:
  - the [JUMP-Cell Painting Consortium **cpg0016**](https://github.com/jump-cellpainting/datasets)
    dataset, and
  - the [**BBBC021**](https://bbbc.broadinstitute.org/BBBC021) MCF-7 compound
    dataset (Broad Bioimage Benchmark Collection).

---

## Credits and citation

`morphprofile` builds directly on the methods, conventions, and public datasets
of the image-based profiling community. If you use it, please cite the
underlying work:

- **Cell Painting assay** — Bray, M.-A., Singh, S., Han, H. *et al.* "Cell
  Painting, a high-content image-based assay for morphological profiling using
  multiplexed fluorescent dyes." *Nature Protocols* **11**, 1757–1774 (2016).
- **JUMP-Cell Painting Consortium** — the `cpg0016` Cell Painting dataset.
  <https://github.com/jump-cellpainting/datasets>
- **BBBC021** — Broad Bioimage Benchmark Collection, image set BBBC021v1.
  <https://bbbc.broadinstitute.org/BBBC021>
- **pycytominer** — the normalization and feature-selection conventions this
  package follows. <https://github.com/cytomining/pycytominer>
- **CellProfiler** — the upstream tool that produces the per-cell feature
  tables. <https://cellprofiler.org/>

### License

Distributed under the **GNU General Public License v3.0** (GPL-3.0-or-later).
See [`LICENSE`](LICENSE) for the full text.
