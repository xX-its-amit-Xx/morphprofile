# Ingesting raw CellProfiler output into morphprofile

morphprofile starts from a **single per-object feature table** with `Metadata_`
columns. Raw [CellProfiler](https://cellprofiler.org/) output instead arrives as
**several CSVs**, one per object type plus an image-level table, all keyed by
`ImageNumber`:

```
Cells.csv    ImageNumber, ObjectNumber, Cells_AreaShape_Area, Cells_Intensity_..., ...
Nuclei.csv   ImageNumber, ObjectNumber, Nuclei_AreaShape_Area, Nuclei_Intensity_..., ...
Image.csv    ImageNumber, Image_Metadata_Plate, Image_Metadata_Well, Image_Count_Cells, ...
```

The companion script `cellprofiler_integration.py` builds tiny synthetic
versions of these CSVs (so **no real CellProfiler run is required**) and walks
through the standard reshaping into a morphprofile-ready table.

---

## The reshaping recipe

### 1. Merge per-object tables on the `(ImageNumber, ObjectNumber)` key

Each object table has one row per object within an image. Join them on both keys
so the cell and its nucleus line up:

```python
import pandas as pd

cells  = pd.read_csv("Cells.csv")
nuclei = pd.read_csv("Nuclei.csv")
objects = cells.merge(nuclei, on=["ImageNumber", "ObjectNumber"],
                      how="inner", validate="one_to_one")
```

> In a real export, `Cytoplasm.csv` is merged the same way. If object numbering
> is not shared across object types, relate them through the parent/child
> columns CellProfiler emits (e.g. `Cells_Parent_Nuclei`) instead of
> `ObjectNumber`.

### 2. Join image-level metadata on `ImageNumber`

The Image table carries the plate-map metadata (one row per image):

```python
image  = pd.read_csv("Image.csv")
merged = objects.merge(image, on="ImageNumber", how="left")
```

### 3. Rename to the `Metadata_` convention

CellProfiler writes plate-map fields as `Image_Metadata_<X>`; morphprofile wants
`Metadata_<X>`. Also push the bookkeeping ids and per-image counts into metadata
so they are not mistaken for numeric features:

```python
merged = merged.rename(columns={
    c: "Metadata_" + c[len("Image_Metadata_"):]
    for c in merged.columns if c.startswith("Image_Metadata_")
})
merged = merged.rename(columns={
    "ImageNumber": "Metadata_ImageNumber",
    "ObjectNumber": "Metadata_ObjectNumber",
    "Image_Count_Cells": "Metadata_Count_Cells",
})
```

The result is a single per-cell table with `Metadata_Plate`, `Metadata_Well`,
`Metadata_Row`, `Metadata_Column`, `Metadata_Treatment`, plus
`Cells_*` / `Nuclei_*` feature columns.

### 4. Feed it into morphprofile

```python
from morphprofile import io, qc
from morphprofile.config import Config

config = Config.from_dict({"input": {"path": "unused.parquet"}})

feature_cols, meta_cols = io.split_columns(merged, config.input.metadata_columns)
io.validate_features(merged, feature_columns=feature_cols, metadata_columns=meta_cols)

qc_result = qc.run_qc(merged, config)
print(qc_result.summary)
```

Because everything `Metadata_`-prefixed is treated as metadata and the rest
(numeric) as features, `split_columns` cleanly separates the table. Persist it
with `io.write_features(merged, "features.parquet")` and you have a standard
cookbook input for `02_run_pipeline.py`.

---

## Notes for real CellProfiler exports

- **Single-cell vs. aggregated:** the recipe above keeps per-cell rows. To go
  straight to per-well profiles, aggregate after merging (or use pycytominer's
  `aggregate`), then run morphprofile with `embed.aggregate: false` since the
  table is already per-well.
- **CSV vs. SQLite:** CellProfiler's `ExportToDatabase` writes one SQLite file
  instead of CSVs; read the per-object tables with `pandas.read_sql` and follow
  the identical merge/rename steps.
- **Plate map:** if treatment/plate metadata lives in a separate platemap CSV
  rather than the Image table, join it on `(Metadata_Plate, Metadata_Well)`
  after step 3.

---

## Run it

```bash
python cookbook/integration/cellprofiler_integration.py
python cookbook/integration/cellprofiler_integration.py --workdir /tmp/cp_demo
```
