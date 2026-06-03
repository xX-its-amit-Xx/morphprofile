"""Tests for the quality-control module (:mod:`morphprofile.qc`).

These tests use the ``synthetic_df`` fixture, whose ground truth includes
planted QC problems: two near-constant (low-variance) features, two high-NaN
features, and two position-correlated features. A minimal config is enough
because the synthetic table's column names match the config defaults.
"""

from __future__ import annotations

import pandas as pd

from morphprofile import qc as qc_mod
from morphprofile.config import Config


# Ground-truth feature names planted by ``make_synthetic_cell_table``.
LOW_VARIANCE_FEATURES = [
    "Nuclei_AreaShape_EulerNumber",
    "Cells_AreaShape_ConstantFeature",
]
HIGH_NAN_FEATURES = [
    "Cytoplasm_Correlation_Costes_DNA_RNA",
    "Nuclei_Correlation_Overlap_ER_Mito",
]
POSITION_FEATURE = "Cells_Location_Center_X"


def _make_config() -> Config:
    """Minimal config valid for the synthetic table (defaults match columns)."""
    return Config.from_dict({"input": {"path": "x"}})


def test_run_qc_flags_low_variance_features(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    ft = result.feature_table
    for feat in LOW_VARIANCE_FEATURES:
        assert feat in ft.index, f"{feat} missing from feature table"
        assert bool(ft.loc[feat, "low_variance"]), f"{feat} not flagged low_variance"
        assert bool(ft.loc[feat, "flagged"]), f"{feat} not flagged overall"


def test_run_qc_flags_high_nan_features(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    ft = result.feature_table
    for feat in HIGH_NAN_FEATURES:
        assert feat in ft.index, f"{feat} missing from feature table"
        assert bool(ft.loc[feat, "high_nan"]), f"{feat} not flagged high_nan"
        assert bool(ft.loc[feat, "flagged"]), f"{feat} not flagged overall"


def test_run_qc_flags_position_correlated_feature(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    ft = result.feature_table
    assert POSITION_FEATURE in ft.index
    assert bool(ft.loc[POSITION_FEATURE, "position_correlated"])
    assert bool(ft.loc[POSITION_FEATURE, "flagged"])


def test_plate_counts_shape(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    plate_counts = result.plate_counts
    assert plate_counts.shape[0] == 3
    for col in (
        "n_cells",
        "n_wells",
        "mean_cells_per_well",
        "min_cells_per_well",
        "median_cells_per_well",
        "max_cells_per_well",
    ):
        assert col in plate_counts.columns
    assert (plate_counts["n_wells"] == 24).all()
    assert (plate_counts["n_cells"] == 480).all()


def test_well_counts_shape(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    well_counts = result.well_counts
    assert list(well_counts.columns) == ["plate", "well", "n_cells"]
    # 3 plates x 24 wells.
    assert well_counts.shape[0] == 72
    assert (well_counts["n_cells"] == 20).all()


def test_edge_bias_columns_and_fraction(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    edge_bias = result.edge_bias
    assert edge_bias.shape[0] > 0
    expected = [
        "n_edge_wells",
        "n_interior_wells",
        "n_edge_cells",
        "n_interior_cells",
        "edge_cell_fraction",
        "median_abs_std_mean_diff",
    ]
    for col in expected:
        assert col in edge_bias.columns
    fractions = edge_bias["edge_cell_fraction"]
    assert ((fractions >= 0.0) & (fractions <= 1.0)).all()


def test_summary_counts(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    summary = result.summary
    assert summary["n_plates"] == 3
    assert summary["total_cells"] == len(synthetic_df)
    assert summary["n_flagged"] == len(result.flagged_features)
    assert summary["n_low_variance"] >= 2
    assert summary["n_high_nan"] >= 2
    assert summary["n_position_correlated"] >= 1


def test_apply_qc_no_drop_returns_all(synthetic_df: pd.DataFrame) -> None:
    cfg = _make_config()
    result = qc_mod.run_qc(synthetic_df, cfg)
    out_df, feature_cols = qc_mod.apply_qc(synthetic_df, cfg, result)
    assert out_df is synthetic_df
    # No columns dropped, so flagged features still present.
    for feat in result.flagged_features:
        assert feat in out_df.columns
        assert feat in feature_cols


def test_apply_qc_drop_flagged_removes_features(synthetic_df: pd.DataFrame) -> None:
    cfg = Config.from_dict({"input": {"path": "x"}, "qc": {"drop_flagged": True}})
    result = qc_mod.run_qc(synthetic_df, cfg)
    assert len(result.flagged_features) > 0

    full_df, full_cols = qc_mod.apply_qc(synthetic_df, _make_config(), result)
    reduced_df, reduced_cols = qc_mod.apply_qc(synthetic_df, cfg, result)

    assert len(reduced_cols) < len(full_cols)
    for feat in result.flagged_features:
        assert feat not in reduced_cols
        assert feat not in reduced_df.columns
