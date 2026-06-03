# Datasets

morphprofile consumes a **per-cell feature table** that some upstream tool
(CellProfiler) already produced — it does **not** segment images. This page
covers the real public datasets the cookbook can pull from, how it accesses
them, and the offline synthetic generator used for tests and demos.

---

## Synthetic data (offline, the default)

`morphprofile.datasets.make_synthetic_cell_table(...)` builds a small but
*realistic* per-cell Cell Painting table with no network access and no heavy
dependencies. It is what the test suite and the quick-start use, and what
`morphprofile make-example-data` writes.

```python
from morphprofile.datasets import make_synthetic_cell_table

df = make_synthetic_cell_table(seed=0)   # default: 1440 rows x 37 columns
```

**Default shape: `(1440, 37)`** — 3 plates × 24 wells (4 rows × 6 columns) × 20
cells per well = 1440 cells; 31 feature columns + 6 `Metadata_` columns
(`Metadata_Plate`, `Metadata_Well`, `Metadata_Row`, `Metadata_Column`,
`Metadata_Batch`, `Metadata_Treatment`). Treatments are `DMSO`, `TreatmentA`,
`TreatmentB`, `TreatmentC`, with `DMSO` negative controls on **every** plate and
each treatment present on every plate (so group-aware CV by plate works).

What it deliberately bakes in (the known ground truth tests assert against):

- **A batch + plate effect** — an additive per-plate and per-batch shift on
  *all* features. This is the nuisance variation batch correction must remove.
  Crucially the DMSO controls carry the *same* per-plate shift, so per-plate MAD
  normalization to controls removes it (see [Normalization](normalization.md)).
- **A treatment effect** — per-treatment shifts on a subset of *signal*
  features (the biology a classifier should recover after correction): e.g.
  `Cells_Intensity_MeanIntensity_Mito`, the `*_RNA` and `*_ER` intensities,
  `Cells_AreaShape_Area`, `Nuclei_AreaShape_Area`.
- **Planted QC problems** so the QC module has something to find:
  - near-constant -> low variance: `Nuclei_AreaShape_EulerNumber`,
    `Cells_AreaShape_ConstantFeature`;
  - high NaN (~40%): `Cytoplasm_Correlation_Costes_DNA_RNA`,
    `Nuclei_Correlation_Overlap_ER_Mito`;
  - position-correlated: `Cells_Location_Center_X` (rises with column),
    `Image_Intensity_MeanIntensity_AGP_Edge` (rises with edge-ness).

Key parameters (all have defaults): `n_plates`, `n_rows`, `n_cols`,
`cells_per_well`, `treatments`, `n_batches`, `control`, `control_fraction`,
`batch_effect`, `plate_effect`, `treatment_effect`, `noise`, `nan_fraction`,
`seed`. Tune `batch_effect`/`plate_effect`/`treatment_effect` to make correction
easier or harder; set `seed` for reproducibility.

Because the synthetic column names match the config defaults, you can drive a
full run with `Config.from_dict({"input": {"path": "<your synthetic file>"}})`.

---

## Real public data

The package targets standard Cell Painting feature tables, so any
CellProfiler/pycytominer export drops in. The cookbook demonstrates two
well-known public sources, both accessible without credentials.

### JUMP cpg0016 — Cell Painting Gallery on AWS Open Data

The [JUMP-Cell Painting Consortium](https://jump-cellpainting.broadinstitute.org/)
dataset **cpg0016** is the largest public Cell Painting resource: thousands of
chemical and genetic perturbations imaged across many plates and labs. It is
hosted in the **Cell Painting Gallery** on the
[AWS Registry of Open Data](https://registry.opendata.aws/cellpainting-gallery/),
in the public S3 bucket `cellpainting-gallery` (no AWS account needed for
anonymous reads).

How the cookbook accesses it:

- Browse/list with the AWS CLI in **no-sign-request** mode, e.g.
  `aws s3 ls --no-sign-request s3://cellpainting-gallery/cpg0016-jump/`.
- Pull the pre-computed **profile** tables (per-well aggregated morphological
  profiles as CSV/Parquet) rather than raw images — these are exactly the
  feature tables morphprofile expects. Read them directly with
  `pandas`/`pyarrow` (`pd.read_parquet("s3://...")`) or download first.
- Point a config at the downloaded file:
  `input.path: <local copy of a cpg0016 profile table>`. The columns already
  follow the `Metadata_` + `<Compartment>_<Family>_..._<Channel>` convention, so
  no renaming is needed.

morphprofile itself **does not download anything** — the cookbook notebook does
the (optional, network-bound) fetch and hands the resulting table to the
pipeline.

### BBBC021 — Broad Bioimage Benchmark Collection

[BBBC021](https://bbbc.broadinstitute.org/BBBC021) (MCF-7 breast-cancer cells
treated with a panel of compounds at several concentrations, with known
mechanism-of-action labels) is a classic benchmark for morphological profiling
and mechanism-of-action prediction. It is distributed by the
[Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/) with
images plus accompanying per-image/per-cell feature tables and metadata.

How the cookbook uses it: download the feature table and metadata from the
BBBC021 page, map its compound/MoA columns into `Metadata_*` columns
(`Metadata_Treatment`, `Metadata_Plate`, etc.), and run the standard pipeline —
the mechanism-of-action labels make a good target for the group-aware
classifier and SHAP-by-channel interpretation.

---

## Bringing your own data

Any CellProfiler / pycytominer per-cell (or per-well) feature table works as
long as it follows the [data contract](architecture.md#the-data-contract):

1. Metadata columns prefixed `Metadata_` (or listed explicitly in
   `input.metadata_columns`).
2. Feature columns named `<Compartment>_<Family>_..._<Channel>` so SHAP can map
   back to channels/compartments. (Other names still work; unrecognized parts
   are simply labeled `unknown`.)
3. A plate column and, ideally, negative-control wells on every plate to anchor
   per-plate normalization.

Save as CSV or Parquet and set `input.path`. Parquet is preferred for large
tables (faster, typed, smaller).
