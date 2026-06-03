"""Tests for :mod:`morphprofile.datasets`.

These pin down the shape and ground-truth structure of the synthetic Cell
Painting table: the default layout, the ``Metadata_`` columns, DMSO controls on
every plate, every non-control treatment on every plate, seed reproducibility,
the planted high-NaN features, and the planted near-constant features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from morphprofile.datasets import make_synthetic_cell_table

# Planted-problem feature names (mirror datasets.py; kept local so the test
# documents the contract rather than importing private module globals).
_HIGH_NAN_FEATURES = [
    "Cytoplasm_Correlation_Costes_DNA_RNA",
    "Nuclei_Correlation_Overlap_ER_Mito",
]
_LOW_VARIANCE_FEATURES = [
    "Nuclei_AreaShape_EulerNumber",
    "Cells_AreaShape_ConstantFeature",
]
_METADATA_COLUMNS = [
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Row",
    "Metadata_Column",
    "Metadata_Batch",
    "Metadata_Treatment",
]


# ---------------------------------------------------------------------------
# Shape and columns
# ---------------------------------------------------------------------------
def test_default_shape():
    df = make_synthetic_cell_table()
    assert df.shape == (1440, 37)


def test_has_all_metadata_columns():
    df = make_synthetic_cell_table()
    for col in _METADATA_COLUMNS:
        assert col in df.columns


def test_row_count_matches_layout():
    df = make_synthetic_cell_table(
        n_plates=2, n_rows=2, n_cols=3, cells_per_well=5
    )
    assert len(df) == 2 * 2 * 3 * 5


# ---------------------------------------------------------------------------
# Treatment / control layout
# ---------------------------------------------------------------------------
def test_every_plate_has_dmso_controls():
    df = make_synthetic_cell_table()
    plates = df["Metadata_Plate"].unique()
    assert len(plates) == 3
    for plate in plates:
        plate_rows = df[df["Metadata_Plate"] == plate]
        n_dmso = (plate_rows["Metadata_Treatment"] == "DMSO").sum()
        assert n_dmso > 0


def test_every_nondmso_treatment_on_every_plate():
    df = make_synthetic_cell_table()
    treatments = set(df["Metadata_Treatment"].unique())
    non_dmso = treatments - {"DMSO"}
    assert non_dmso == {"TreatmentA", "TreatmentB", "TreatmentC"}
    plates = df["Metadata_Plate"].unique()
    for plate in plates:
        present = set(df.loc[df["Metadata_Plate"] == plate, "Metadata_Treatment"].unique())
        for t in non_dmso:
            assert t in present, f"{t} missing from {plate}"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def test_same_seed_reproducible():
    a = make_synthetic_cell_table(seed=0)
    b = make_synthetic_cell_table(seed=0)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = make_synthetic_cell_table(seed=0)
    b = make_synthetic_cell_table(seed=1)
    assert a.shape == b.shape
    # Frames must not be element-wise identical.
    with np.testing.assert_raises(AssertionError):
        pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# Planted QC problems
# ---------------------------------------------------------------------------
def test_high_nan_features_contain_nan():
    df = make_synthetic_cell_table()
    for feat in _HIGH_NAN_FEATURES:
        assert feat in df.columns
        assert df[feat].isna().sum() > 0


def test_low_variance_features_are_near_constant():
    df = make_synthetic_cell_table()
    for feat in _LOW_VARIANCE_FEATURES:
        assert feat in df.columns
        assert df[feat].var() < 1e-3
