# morphprofile Cookbook

Worked, runnable examples that take a Cell Painting per-cell / per-well feature
table all the way through the morphprofile pipeline:

```
schema validation -> QC -> batch correction -> embedding -> group-aware classification -> SHAP
```

Every example runs **fully offline** against a synthetic table, and the same
code runs against **real public Cell Painting data** when you have network
access and the optional dependencies installed.

---

## What's here

| File | What it does |
| ---- | ------------ |
| `01_download_data.py` | Fetch a feature table: real JUMP profile from public S3, or synthetic fallback. Writes `data/features.parquet`. |
| `config.yaml` | A complete morphprofile config pointing at `data/features.parquet`, writing figures to `outputs/`. |
| `02_run_pipeline.py` | Run the whole pipeline step-by-step with narration; saves all figures to `outputs/` and prints metrics. |
| `cookbook.ipynb` | The same analysis as a Jupyter notebook, one figure per section, with explanations. |
| `integration/pycytominer_integration.{md,py}` | How morphprofile interoperates with pycytominer. |
| `integration/cellprofiler_integration.{md,py}` | How to ingest raw CellProfiler per-object CSV output. |

---

## Data sources

### PRIMARY (real): JUMP Cell Painting Consortium `cpg0016`

The [JUMP Cell Painting Consortium](https://jump-cellpainting.broadinstitute.org/)
dataset `cpg0016-jump` is hosted on the
[**Cell Painting Gallery**](https://registry.opendata.aws/cellpainting-gallery/)
(AWS Open Data) in a **public, anonymous** S3 bucket:

```
s3://cellpainting-gallery/cpg0016-jump/...
```

These are real morphological profiles produced by CellProfiler + pycytominer,
already using the `Metadata_` column convention. `01_download_data.py` reads a
small per-plate profile parquet directly with:

```python
pd.read_parquet(uri, storage_options={"anon": True})   # requires s3fs
```

> **Note:** the exact S3 object keys evolve over time. The script tries a short
> list of known-shaped paths and, if none resolve, prints a clear, actionable
> error telling you to list the live bucket:
>
> ```bash
> aws s3 ls --no-sign-request s3://cellpainting-gallery/cpg0016-jump/
> ```
>
> (`--no-sign-request` is the AWS CLI equivalent of `anon=True` — no AWS
> account needed.) On *any* failure the script falls back to synthetic data.

### SECONDARY (real): BBBC021 via pycytominer / quilt

The classic [BBBC021](https://bbbc.broadinstitute.org/BBBC021) compound-MoA
benchmark is distributed through pycytominer's data utilities, which use
[`quilt3`](https://docs.quiltdata.com/) to fetch from an S3-backed Quilt
package. To use that route, install the extra dependency:

```bash
pip install quilt3
```

then load a BBBC021 profile with pycytominer's helpers and hand the resulting
`Metadata_`-prefixed frame to `morphprofile.io.load_features` /
`split_columns` exactly like any other profile (see
`integration/pycytominer_integration.py` for the handoff pattern).

### FALLBACK (synthetic): fully offline

`morphprofile.datasets.make_synthetic_cell_table()` builds a small but realistic
per-cell table (1440 cells x 37 columns by default) with:

- CellProfiler-style feature names and `Metadata_` columns,
- a planted **per-plate + per-batch additive shift** (the batch effect to
  remove), shared by the DMSO controls so control-anchored per-plate
  normalization removes it,
- a **treatment signal** on a subset of features (the biology to recover),
- deliberate **QC problems**: near-constant features, high-NaN features, and
  position-correlated (edge-effect) features.

**The synthetic fallback reproduces the full pipeline offline** — no network, no
downloads, no AWS account. It is the default-safe path for trying the cookbook.

---

## Install

Core morphprofile works with no extras. The cookbook's embeddings, SHAP, and
LightGBM model use the optional `full` extra; the real-data download needs
`s3fs` + `pyarrow`:

```bash
# Everything the cookbook can use (real + synthetic):
pip install "morphprofile[full]" s3fs pyarrow

# Optional: the BBBC021 route via pycytominer/quilt
pip install quilt3
```

If you only want the **offline synthetic** walkthrough, plain
`pip install morphprofile` plus `umap-learn` and `shap` is enough; UMAP/SHAP
degrade gracefully when missing (the pipeline still produces PCA figures and CV
metrics).

---

## How to run

All commands are run from the **repository root** so the relative paths in
`config.yaml` resolve.

### 1 → 2: the two scripts

**Offline (synthetic, recommended first run):**

```bash
python cookbook/01_download_data.py --synthetic
python cookbook/02_run_pipeline.py --synthetic
```

**Real JUMP data (needs network + `s3fs`):**

```bash
python cookbook/01_download_data.py --rows 5000      # cap rows for speed
python cookbook/02_run_pipeline.py
```

`01_download_data.py` prints a prominent banner stating whether it used **REAL**
or **SYNTHETIC** data, and writes `cookbook/data/features.parquet`.
`02_run_pipeline.py` then validates → runs QC (printing flagged features, plate
counts, and edge bias) → embeds **before** correction → normalizes → embeds
**after** correction → trains a group-aware classifier and maps SHAP importances
to morphology channels. All figures land in `cookbook/outputs/`:

```
outputs/
  pca_raw.png            umap_raw.png           # BEFORE correction
  pca_normalized.png     umap_normalized.png    # AFTER correction
  confusion_matrix.png
  shap_channels.png
```

(`umap_*.png` are produced only when `umap-learn` is installed.)

### The notebook

```bash
pip install jupyter            # if needed
jupyter notebook cookbook/cookbook.ipynb
```

Run the cells top to bottom. Cell 2 ("get data") calls
`make_synthetic_cell_table()` so the notebook runs offline out of the box; swap
in the JUMP loader from `01_download_data.py` to use real data. The notebook
reproduces **every** figure the scripts produce, with markdown explaining what
to look for at each step (especially the batch-structure-before vs.
treatment-structure-after comparison in the embeddings).

---

## What you should see

1. **QC** flags the planted bad features (near-constant `*_EulerNumber` /
   `*_ConstantFeature`, high-NaN `*_Costes_*` / `*_Overlap_*`, and
   position-correlated `*_Location_Center_X` / `*_AGP_Edge`).
2. **Before correction**, PCA/UMAP colored by batch shows clear batch
   separation — the nuisance variation dominates.
3. **After** control-anchored per-plate MAD normalization, batch structure
   collapses and treatment clusters emerge.
4. The **group-aware classifier** (plate-disjoint CV folds, so no plate leaks
   between train and test) recovers the treatments with balanced accuracy well
   above chance, and **SHAP** attributes the signal to the Mito / RNA / ER
   channels that carry the planted biology.
