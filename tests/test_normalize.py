"""Tests for :mod:`morphprofile.normalize`.

These exercise the numpy/pandas fallback that runs everywhere (pycytominer is
not installed in the test environment). The synthetic table has a known
ground-truth plate/batch shift that control-anchored per-plate MAD
normalization should remove, planted near-constant and high-NaN features that
feature selection should drop, and signal features whose per-plate control
means should collapse after correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphprofile.config import Config
from morphprofile.datasets import _SIGNAL_FEATURES, _LOW_VARIANCE_FEATURES, _HIGH_NAN_FEATURES
from morphprofile.io import negative_control_mask
from morphprofile.normalize import (
    NormalizeResult,
    feature_select,
    normalize_table,
    robust_mad_normalize,
    sphere,
    standardize_normalize,
)


def _dmso_mask(df: pd.DataFrame) -> pd.Series:
    return negative_control_mask(df, "Metadata_Treatment", "DMSO")


# ---------------------------------------------------------------------------
# robust_mad_normalize
# ---------------------------------------------------------------------------
def test_mad_normalize_centers_controls_per_plate(synthetic_df, feature_cols):
    """Per plate, the control median of each (non-constant) feature is ~0."""
    mask = _dmso_mask(synthetic_df)
    out = robust_mad_normalize(synthetic_df, feature_cols, "Metadata_Plate", control_mask=mask)

    # Index, row order, and metadata preserved.
    assert list(out.index) == list(synthetic_df.index)
    assert len(out) == len(synthetic_df)
    assert (out["Metadata_Plate"] == synthetic_df["Metadata_Plate"]).all()

    # Exclude planted near-constant features (their MAD is ~0 -> noisy result).
    test_feats = [f for f in feature_cols if f not in set(_LOW_VARIANCE_FEATURES)]

    for plate, plate_df in out.groupby("Metadata_Plate"):
        ctrl = plate_df[plate_df["Metadata_Treatment"] == "DMSO"]
        medians = ctrl[test_feats].median(axis=0)
        # The control median should sit at ~0 after centering.
        assert np.nanmax(np.abs(medians.to_numpy())) < 0.5


def test_mad_normalize_removes_batch_effect(synthetic_df, feature_cols):
    """Spread of per-plate control means collapses after normalization."""
    mask = _dmso_mask(synthetic_df)
    feat = _SIGNAL_FEATURES[0]  # Cells_Intensity_MeanIntensity_Mito

    def plate_control_means(df: pd.DataFrame) -> np.ndarray:
        means = []
        for _, pdf in df.groupby("Metadata_Plate"):
            ctrl = pdf[pdf["Metadata_Treatment"] == "DMSO"]
            means.append(ctrl[feat].mean())
        return np.asarray(means, dtype=float)

    before = np.nanstd(plate_control_means(synthetic_df))

    out = robust_mad_normalize(synthetic_df, feature_cols, "Metadata_Plate", control_mask=mask)
    after = np.nanstd(plate_control_means(out))

    assert after < 0.5 or after < before / 5.0


def test_standardize_normalize_controls_anchored(synthetic_df, feature_cols):
    """Per-plate z-scoring anchored to controls centers control means at ~0."""
    mask = _dmso_mask(synthetic_df)
    out = standardize_normalize(synthetic_df, feature_cols, "Metadata_Plate", control_mask=mask)
    test_feats = [f for f in feature_cols if f not in set(_LOW_VARIANCE_FEATURES)]
    for _, pdf in out.groupby("Metadata_Plate"):
        ctrl = pdf[pdf["Metadata_Treatment"] == "DMSO"]
        means = ctrl[test_feats].mean(axis=0)
        assert np.nanmax(np.abs(means.to_numpy())) < 0.5


# ---------------------------------------------------------------------------
# normalize_table disabled
# ---------------------------------------------------------------------------
def test_normalize_table_disabled_is_passthrough(synthetic_df):
    cfg = Config.from_dict({"input": {"path": "x"}, "normalize": {"enabled": False}})
    result = normalize_table(synthetic_df, cfg)
    assert isinstance(result, NormalizeResult)
    assert result.steps == ["disabled"]
    assert len(result.data) == len(synthetic_df)
    # Feature columns unchanged when disabled.
    assert len(result.feature_cols) > 0


# ---------------------------------------------------------------------------
# sphere
# ---------------------------------------------------------------------------
def test_sphere_whitens_covariance():
    """ZCA sphering of correlated Gaussian data yields ~identity covariance."""
    rng = np.random.default_rng(0)
    n, d = 600, 5
    # Build correlated features via a random mixing matrix.
    base = rng.normal(size=(n, d))
    mixing = rng.normal(size=(d, d))
    X = base @ mixing
    cols = [f"Cells_Intensity_MeanIntensity_F{i}" for i in range(d)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "Metadata_Plate", "Plate1")

    out = sphere(df, cols, method="zca", epsilon=1e-6)
    W = out[cols].to_numpy()
    cov = np.cov(W, rowvar=False)

    diag = np.diag(cov)
    assert np.all(diag > 0.5) and np.all(diag < 1.5)
    off = cov - np.diag(diag)
    assert np.mean(np.abs(off)) < 0.2
    # Metadata + index preserved.
    assert "Metadata_Plate" in out.columns
    assert len(out) == len(df)


def test_sphere_pca_cor_runs_and_is_finite():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    cols = [f"Cells_Intensity_MeanIntensity_G{i}" for i in range(4)]
    df = pd.DataFrame(X, columns=cols)
    out = sphere(df, cols, method="pca-cor", epsilon=1e-6)
    assert np.isfinite(out[cols].to_numpy()).all()


def test_sphere_imputes_nans():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 3))
    cols = ["Cells_AreaShape_Area", "Nuclei_AreaShape_Area", "Cells_Intensity_MeanIntensity_ER"]
    df = pd.DataFrame(X, columns=cols)
    df.loc[0:10, cols[0]] = np.nan
    out = sphere(df, cols, method="zca")
    assert np.isfinite(out[cols].to_numpy()).all()


# ---------------------------------------------------------------------------
# feature_select
# ---------------------------------------------------------------------------
def test_feature_select_drops_constant_features(synthetic_df, feature_cols):
    """Both planted near-constant features are removed by variance_threshold."""
    reduced, selected = feature_select(
        synthetic_df,
        feature_cols,
        operations=["variance_threshold"],
        freq_cut=0.05,
        unique_cut=0.01,
    )
    for f in _LOW_VARIANCE_FEATURES:
        assert f not in selected
        assert f not in reduced.columns


def test_feature_select_drops_one_of_correlated_pair():
    """Two perfectly correlated columns -> exactly one survives."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=200)
    b = a * 2.0 + 1.0  # perfectly correlated with a
    c = rng.normal(size=200)  # independent
    df = pd.DataFrame(
        {
            "Metadata_Plate": "Plate1",
            "Cells_Intensity_MeanIntensity_A": a,
            "Cells_Intensity_MeanIntensity_B": b,
            "Cells_Intensity_MeanIntensity_C": c,
        }
    )
    feats = [
        "Cells_Intensity_MeanIntensity_A",
        "Cells_Intensity_MeanIntensity_B",
        "Cells_Intensity_MeanIntensity_C",
    ]
    reduced, selected = feature_select(
        df, feats, operations=["correlation_threshold"], corr_threshold=0.9
    )
    # One of A/B dropped, the other plus C kept.
    a_in = "Cells_Intensity_MeanIntensity_A" in selected
    b_in = "Cells_Intensity_MeanIntensity_B" in selected
    assert a_in != b_in  # exactly one
    assert "Cells_Intensity_MeanIntensity_C" in selected


def test_feature_select_drops_high_nan_columns(synthetic_df, feature_cols):
    """High-NaN planted features are removed by drop_na_columns."""
    reduced, selected = feature_select(
        synthetic_df,
        feature_cols,
        operations=["drop_na_columns"],
        na_cutoff=0.05,
    )
    for f in _HIGH_NAN_FEATURES:
        assert f not in selected
        assert f not in reduced.columns


def test_feature_select_blocklist():
    """Blocklisted substrings (Costes, Location_Center) are removed."""
    df = pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1"],
            "Cytoplasm_Correlation_Costes_DNA_RNA": [1.0, 2.0],
            "Cells_Location_Center_X": [3.0, 4.0],
            "Cells_AreaShape_Area": [5.0, 6.0],
        }
    )
    feats = [
        "Cytoplasm_Correlation_Costes_DNA_RNA",
        "Cells_Location_Center_X",
        "Cells_AreaShape_Area",
    ]
    reduced, selected = feature_select(df, feats, operations=["blocklist"])
    assert "Cytoplasm_Correlation_Costes_DNA_RNA" not in selected
    assert "Cells_Location_Center_X" not in selected
    assert "Cells_AreaShape_Area" in selected


# ---------------------------------------------------------------------------
# normalize_table end-to-end
# ---------------------------------------------------------------------------
def test_normalize_table_end_to_end_finite(small_df):
    cfg = Config.from_dict({"input": {"path": "x"}})
    from morphprofile.io import split_columns

    orig_feats, _ = split_columns(small_df)
    result = normalize_table(small_df, cfg)

    assert isinstance(result, NormalizeResult)
    assert len(result.data) == len(small_df)
    assert len(result.feature_cols) <= len(orig_feats)
    assert len(result.feature_cols) > 0
    # All surviving feature values are finite.
    vals = result.data[result.feature_cols].to_numpy(dtype=float)
    assert np.isfinite(vals).all()
    # Steps recorded for each operation.
    assert len(result.steps) >= 1
    assert "disabled" not in result.steps


def test_normalize_table_mad_only_no_sphere_feature_select(small_df):
    """mad_robustize with sphering+feature_select off keeps all features."""
    from morphprofile.io import split_columns

    orig_feats, _ = split_columns(small_df)
    cfg = Config.from_dict(
        {
            "input": {"path": "x"},
            "normalize": {
                "method": "mad_robustize",
                "sphering": {"enabled": False},
                "feature_select": {"enabled": False},
            },
        }
    )
    result = normalize_table(small_df, cfg)
    assert len(result.feature_cols) == len(orig_feats)
    assert any("mad_robustize" in s for s in result.steps)


def test_normalize_table_spherize_only_skips_location_scale(small_df):
    cfg = Config.from_dict(
        {
            "input": {"path": "x"},
            "normalize": {
                "method": "spherize_only",
                "feature_select": {"enabled": False},
            },
        }
    )
    result = normalize_table(small_df, cfg)
    assert "skip_location_scale" in result.steps
    assert any("sphere" in s for s in result.steps)
    assert np.isfinite(result.data[result.feature_cols].to_numpy(dtype=float)).all()


# ---------------------------------------------------------------------------
# pycytominer branch (skipped unless installed)
# ---------------------------------------------------------------------------
def test_pycytominer_branch(small_df):
    """If pycytominer is installed, the delegating branch must still work."""
    pytest.importorskip("pycytominer")
    cfg = Config.from_dict(
        {
            "input": {"path": "x"},
            "normalize": {"use_pycytominer": True, "sphering": {"enabled": False}},
        }
    )
    result = normalize_table(small_df, cfg)
    assert isinstance(result, NormalizeResult)
    assert len(result.data) == len(small_df)
    assert np.isfinite(result.data[result.feature_cols].to_numpy(dtype=float)).all()
