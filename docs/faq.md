# FAQ

### 1. Do I need CellProfiler to use morphprofile?

No — but you need its *output*. morphprofile does **no image segmentation**. It
starts from a per-cell (or per-well) **feature table** that an upstream tool
such as CellProfiler already extracted: hundreds of morphological measurements
(shape, intensity, texture, granularity, ...) plus `Metadata_` columns. If you
have a CellProfiler or pycytominer CSV/Parquet export, you are ready. If you just
want to try the pipeline, generate a synthetic table with
`morphprofile make-example-data` (no CellProfiler, no download — see
[Datasets](datasets.md)).

### 2. Why normalize *per plate* instead of globally?

Because the dominant nuisance variation in a screen is **per-plate / per-batch**.
The plate a cell was imaged on adds a shift to every feature (illumination,
staining, dispensing, imaging-session drift). A single global normalization
cannot remove a shift that differs from plate to plate. Normalizing *within each
plate*, anchored to that plate's negative controls, subtracts exactly the shift
that plate added. See [Normalization](normalization.md).

### 3. What if I have no DMSO (negative-control) wells?

You have options:

- Set `normalize.use_negative_controls: false`. Each plate is then normalized to
  *all* its rows (median/MAD over the whole plate) instead of the controls. This
  still removes a per-plate location/scale shift, but it is less principled: if
  treatments are unevenly distributed across plates, you can partially normalize
  away real biology.
- If only *some* plates lack controls, leave `use_negative_controls: true`;
  `morphprofile` automatically falls back to all rows *for those plates only*
  and records it in `result.steps` (`no_controls_found_using_all_rows`).
- Point `input.negative_control` at whatever you use as a control
  (`column`/`value`), even if it is not literally DMSO.

### 4. Why is my classification accuracy suspiciously high?

The usual culprit is **batch leakage**. If your evaluation does not split folds
by plate, the model can recognize test cells by their plate's residual batch
fingerprint rather than by biology, and the score is inflated and will not
generalize. morphprofile defends against this with group-aware CV by plate
(`StratifiedGroupKFold`, `model.group: Metadata_Plate`) and a hard per-fold
assertion that train and test plates are disjoint. If accuracy is still very
high, sanity-check by (a) running with `normalize.enabled: false` — uncorrected
data scoring *higher* is a red flag — and (b) confirming each treatment really
appears on multiple plates. See [Modeling](modeling.md).

### 5. An optional dependency (lightgbm / shap / umap-learn / pycytominer) is missing — will it break?

No. All four are **optional** (the `full` extra) and imported **lazily**, so
`import morphprofile` always works. Each degrades gracefully:

- **lightgbm** — if `lightgbm` is in `model.models` but not installed, that model
  is skipped (`metrics["lightgbm"] = {"skipped": ...}`) and training continues
  with the other estimators.
- **umap-learn** — `embed.run_embedding` still produces the PCA figure and just
  omits the UMAP figure/coords, noting it.
- **shap** — if SHAP fails or is absent, it is caught; metrics and the confusion
  matrix are still produced, only the SHAP figure is skipped.
- **pycytominer** — normalization and feature selection fall back to the built-in
  numpy/sklearn implementations (same math, same config).

Install everything with `pip install morphprofile[full]`.

### 6. How do I compare corrected vs. uncorrected results?

Run the pipeline twice: once with `normalize.enabled: true` and once with
`normalize.enabled: false` (a full pass-through, `steps == ["disabled"]`).
Compare the **UMAP colored by batch** (corrected data should *stop* clustering
by batch) and the **group-aware CV balanced accuracy** (corrected data should
generalize better across plates). This A/B is the quickest way to see whether
batch correction is helping. See [Normalization](normalization.md#when-and-how-to-disable-correction).

### 7. Is a run reproducible?

Yes. Seeds are threaded from the config into every stochastic step:
`embed.random_state` (PCA/UMAP), `model.random_state` (CV shuffle, estimators,
SHAP subsampling), and the global `seed`. Figures are always saved (never shown)
honoring `output.figure_format` and `output.dpi`, and matplotlib runs on the
headless `Agg` backend. Given the same config and input table, you get the same
numbers and figures.

### 8. Per-cell or per-well — which should I feed in?

Either. The pipeline accepts a per-cell table directly. To analyze **per-well**
aggregated profiles instead (mean over the cells in each well — the common
profiling unit, and what most public profile tables already are), set
`embed.aggregate: true`, which aggregates within `(plate, well)` before
embedding. Per-well aggregation reduces single-cell noise but shrinks your
sample count, so keep enough wells per plate for group-aware CV to have folds to
work with.

### 9. What do the feature names need to look like for SHAP-by-channel to work?

The interpretation step parses names of the form
`<Compartment>_<Family>_..._<Channel>` (e.g.
`Cells_Intensity_MeanIntensity_DNA`). Recognized compartments are
Cells/Cytoplasm/Nuclei/Image; recognized channels are DNA/RNA/ER/AGP/Mito/
Brightfield (with aliases like Hoechst/DAPI -> DNA, Phalloidin/WGA -> AGP). Names
that don't match still work — their unrecognized parts are grouped under
`unknown`. CellProfiler exports already follow this convention, so usually there
is nothing to do. See [Architecture](architecture.md#feature-name-parsing).
