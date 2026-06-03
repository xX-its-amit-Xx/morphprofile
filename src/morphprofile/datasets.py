"""Synthetic Cell Painting feature tables for tests, demos, and offline use.

:func:`make_synthetic_cell_table` builds a small but *realistic* per-cell
feature table with the structure morphprofile is designed to handle:

* CellProfiler-style feature names (``<Compartment>_<Family>_..._<Channel>``).
* ``Metadata_`` columns: Plate, Well, Row, Column, Batch, Treatment.
* A **batch/plate effect** (additive per-plate and per-batch shifts on every
  feature) — this is the nuisance variation batch correction must remove.
* A **treatment effect** (per-treatment shifts on a subset of features) — the
  biological signal a classifier should recover *after* correction.
* DMSO **negative-control** wells on every plate (so per-plate normalization
  has an anchor).
* Deliberate QC problems: near-constant features, high-NaN features, and
  features that correlate with well position (edge effects).

Because the plate/batch shift is shared by the controls on each plate, robust
per-plate normalization to the controls removes it and exposes the treatment
structure — exactly the behaviour the cookbook demonstrates with UMAP.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Feature names that carry biological signal (respond to treatment).
_SIGNAL_FEATURES = [
    "Cells_Intensity_MeanIntensity_Mito",
    "Cytoplasm_Intensity_MeanIntensity_Mito",
    "Cells_Intensity_MeanIntensity_RNA",
    "Cytoplasm_Intensity_MeanIntensity_RNA",
    "Cells_Intensity_MeanIntensity_ER",
    "Cells_Texture_Contrast_Mito_3_00",
    "Cytoplasm_Granularity_2_Mito",
    "Nuclei_Intensity_MeanIntensity_DNA",
    "Cells_AreaShape_Area",
    "Nuclei_AreaShape_Area",
]

# Additional well-behaved features (carry batch/plate noise but no treatment signal).
_NEUTRAL_FEATURES = [
    "Cells_AreaShape_Eccentricity",
    "Cells_AreaShape_FormFactor",
    "Nuclei_AreaShape_Solidity",
    "Cytoplasm_AreaShape_Area",
    "Nuclei_Intensity_IntegratedIntensity_DNA",
    "Nuclei_Intensity_StdIntensity_DNA",
    "Cytoplasm_Intensity_MeanIntensity_ER",
    "Cells_Intensity_MeanIntensity_AGP",
    "Cytoplasm_Intensity_MeanIntensity_AGP",
    "Cells_Intensity_MaxIntensity_AGP",
    "Cells_Texture_Contrast_DNA_3_00",
    "Cells_Texture_Correlation_RNA_3_00",
    "Cytoplasm_Granularity_1_RNA",
    "Cells_RadialDistribution_FracAtD_ER_1of4",
    "Nuclei_Texture_Entropy_DNA_3_00",
]

# Features that are (nearly) constant -> should be flagged as low variance.
_LOW_VARIANCE_FEATURES = [
    "Nuclei_AreaShape_EulerNumber",
    "Cells_AreaShape_ConstantFeature",
]

# Features with a high fraction of missing values.
_HIGH_NAN_FEATURES = [
    "Cytoplasm_Correlation_Costes_DNA_RNA",
    "Nuclei_Correlation_Overlap_ER_Mito",
]

# Features that correlate with plate position (edge effects).
_POSITION_FEATURES = [
    "Cells_Location_Center_X",
    "Image_Intensity_MeanIntensity_AGP_Edge",
]


def make_synthetic_cell_table(
    n_plates: int = 3,
    n_rows: int = 4,
    n_cols: int = 6,
    cells_per_well: int = 20,
    treatments: tuple[str, ...] = ("DMSO", "TreatmentA", "TreatmentB", "TreatmentC"),
    n_batches: int = 2,
    control: str = "DMSO",
    control_fraction: float = 0.25,
    batch_effect: float = 5.0,
    plate_effect: float = 2.0,
    treatment_effect: float = 3.0,
    noise: float = 1.0,
    nan_fraction: float = 0.4,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate a synthetic per-cell Cell Painting feature table.

    Parameters
    ----------
    n_plates, n_rows, n_cols, cells_per_well:
        Plate layout and depth. Total rows = ``n_plates * n_rows * n_cols *
        cells_per_well`` (default 3 * 4 * 6 * 20 = 1440).
    treatments:
        Treatment labels; ``treatments[0]`` (``DMSO`` by default) is the
        negative control. Non-control wells are assigned the remaining
        treatments in a fixed layout replicated across every plate, so each
        treatment appears on every plate (needed for group-aware CV by plate).
    n_batches:
        Plates are split across this many experimental batches; each batch adds
        a shared shift to every feature.
    batch_effect, plate_effect:
        Magnitude of the additive nuisance shifts (the thing to remove).
    treatment_effect:
        Magnitude of the per-treatment shift on signal features (the thing to
        keep).
    noise:
        Per-cell Gaussian noise scale.
    nan_fraction:
        Fraction of values set to NaN in the high-NaN features.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        One row per cell, with ``Metadata_*`` columns followed by feature
        columns.
    """
    rng = np.random.default_rng(seed)

    feature_names = (
        _SIGNAL_FEATURES
        + _NEUTRAL_FEATURES
        + _LOW_VARIANCE_FEATURES
        + _HIGH_NAN_FEATURES
        + _POSITION_FEATURES
    )
    n_features = len(feature_names)
    feat_index = {name: i for i, name in enumerate(feature_names)}

    wells_per_plate = n_rows * n_cols
    non_control = [t for t in treatments if t != control]

    # Fixed well layout (same on every plate): which wells are control vs which
    # treatment. Spread controls across the plate rather than on an edge.
    n_control_wells = max(1, int(round(control_fraction * wells_per_plate)))
    well_order = rng.permutation(wells_per_plate)
    control_wells = set(well_order[:n_control_wells].tolist())
    well_treatment: dict[int, str] = {}
    k = 0
    for w in range(wells_per_plate):
        if w in control_wells:
            well_treatment[w] = control
        else:
            well_treatment[w] = non_control[k % len(non_control)] if non_control else control
            k += 1

    # Nuisance shift vectors.
    batch_shift = rng.normal(0.0, batch_effect, size=(n_batches, n_features))
    plate_shift = rng.normal(0.0, plate_effect, size=(n_plates, n_features))

    # Treatment shift vectors (only signal features move; control = 0).
    treat_shift = {t: np.zeros(n_features) for t in treatments}
    for t in non_control:
        vec = np.zeros(n_features)
        for f in _SIGNAL_FEATURES:
            vec[feat_index[f]] = rng.normal(0.0, treatment_effect)
        treat_shift[t] = vec

    base_mean = rng.normal(50.0, 10.0, size=n_features)

    records = []
    matrix = []
    for p in range(n_plates):
        plate = f"Plate{p + 1}"
        batch_id = p % n_batches
        batch = f"Batch{batch_id + 1}"
        for w in range(wells_per_plate):
            row = w // n_cols  # 0-based
            col = w % n_cols
            well = f"{chr(ord('A') + row)}{col + 1:02d}"
            treatment = well_treatment[w]
            # Edge-ness in [0, 1]: 1 on the plate border, decaying inward.
            edge = 1.0 - min(
                min(row, n_rows - 1 - row) / max(1, (n_rows - 1) / 2),
                min(col, n_cols - 1 - col) / max(1, (n_cols - 1) / 2),
            )
            well_mean = (
                base_mean
                + batch_shift[batch_id]
                + plate_shift[p]
                + treat_shift[treatment]
            )
            # Position features correlate with location / edge.
            well_mean = well_mean.copy()
            well_mean[feat_index["Cells_Location_Center_X"]] = (
                100.0 + 30.0 * col + rng.normal(0, 0.5)
            )
            well_mean[feat_index["Image_Intensity_MeanIntensity_AGP_Edge"]] = (
                40.0 + 20.0 * edge
            )
            for _ in range(cells_per_well):
                vals = well_mean + rng.normal(0.0, noise, size=n_features)
                # Near-constant features.
                for f in _LOW_VARIANCE_FEATURES:
                    vals[feat_index[f]] = 1.0 + rng.normal(0, 1e-4)
                records.append(
                    {
                        "Metadata_Plate": plate,
                        "Metadata_Well": well,
                        "Metadata_Row": row + 1,
                        "Metadata_Column": col + 1,
                        "Metadata_Batch": batch,
                        "Metadata_Treatment": treatment,
                    }
                )
                matrix.append(vals)

    feat_df = pd.DataFrame(np.vstack(matrix), columns=feature_names)
    meta_df = pd.DataFrame.from_records(records)
    df = pd.concat([meta_df, feat_df], axis=1)

    # Inject missing values into the high-NaN features.
    n = len(df)
    for f in _HIGH_NAN_FEATURES:
        mask = rng.random(n) < nan_fraction
        df.loc[mask, f] = np.nan

    return df


__all__ = ["make_synthetic_cell_table"]
