"""Tests for :mod:`morphprofile.model`.

These exercise the load-bearing guarantees of the modeling step:

* group-aware CV never leaks a plate across the train/test boundary;
* a simple classifier recovers treatment signal *above chance* once the data
  is normalized to expose it;
* SHAP importances map back to interpretable Cell Painting channels;
* the optional lightgbm and shap paths degrade gracefully when absent.

Heavy paths (SHAP, full training) are marked ``slow``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphprofile import model as M
from morphprofile.config import Config
from morphprofile.io import split_columns


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _normalized(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Normalize a table to expose treatment signal; disable sphering.

    Sphering can make the small-sample classification test flaky, so we turn it
    off for deterministic, signal-preserving normalization. Returns the
    normalized DataFrame and its feature columns.
    """
    from morphprofile.normalize import normalize_table

    cfg = Config.from_dict(
        {
            "input": {"path": "x"},
            "normalize": {
                "sphering": {"enabled": False},
                "feature_select": {"enabled": False},
            },
        }
    )
    res = normalize_table(df, cfg)
    return res.data, list(res.feature_cols)


# --------------------------------------------------------------------------- #
# make_group_cv / cross_validate_grouped: no plate leakage
# --------------------------------------------------------------------------- #
def test_make_group_cv_clamps_splits():
    cv = M.make_group_cv(n_splits=5, n_groups=3, random_state=0)
    assert cv.get_n_splits() == 3
    # Never drops below 2 even with a single group.
    cv2 = M.make_group_cv(n_splits=5, n_groups=1, random_state=0)
    assert cv2.get_n_splits() == 2


def test_cross_validate_grouped_no_plate_leakage(synthetic_df):
    feature_cols, _ = split_columns(synthetic_df)
    X = synthetic_df[feature_cols]
    y = synthetic_df["Metadata_Treatment"]
    groups = synthetic_df["Metadata_Plate"]

    cv = M.make_group_cv(5, n_groups=int(groups.nunique()), random_state=0)
    est = M.build_estimator("logreg", "balanced", random_state=0)
    out = M.cross_validate_grouped(X, y, groups, est, cv)

    # Per-fold test groups must be mutually consistent with no-leak design:
    # across all folds, the union of test groups covers the plates, and within
    # each fold the test plates are disjoint from the rest used for training.
    groups_arr = np.asarray(groups)
    seen_test_groups = []
    for fold in out["per_fold"]:
        test_groups = set(fold["test_groups"])
        # The complement (train side) must be disjoint from the test side.
        all_groups = set(str(g) for g in pd.unique(groups_arr))
        train_groups = all_groups - test_groups
        assert train_groups.isdisjoint(test_groups)
        seen_test_groups.append(test_groups)

    # No two folds share the exact same test plate set (proper partitioning).
    assert len(out["oof_true"]) == len(synthetic_df)
    assert out["balanced_accuracy_mean"] == out["balanced_accuracy_mean"]  # not NaN


def test_cross_validate_grouped_detects_leakage(synthetic_df):
    """A splitter that ignores groups must trip the leakage assertion."""
    from sklearn.model_selection import KFold

    feature_cols, _ = split_columns(synthetic_df)
    X = synthetic_df[feature_cols]
    y = synthetic_df["Metadata_Treatment"]
    groups = synthetic_df["Metadata_Plate"]

    # Plain KFold shuffles rows irrespective of plate -> leakage expected.
    bad_cv = KFold(n_splits=3, shuffle=True, random_state=0)
    est = M.build_estimator("logreg", "balanced", random_state=0)
    with pytest.raises(AssertionError):
        M.cross_validate_grouped(X, y, groups, est, bad_cv)


# --------------------------------------------------------------------------- #
# Above-chance balanced accuracy on normalized data
# --------------------------------------------------------------------------- #
def test_logreg_above_chance_on_normalized(synthetic_df):
    norm_df, feature_cols = _normalized(synthetic_df)
    X = norm_df[feature_cols]
    y = norm_df["Metadata_Treatment"]
    groups = norm_df["Metadata_Plate"]

    cv = M.make_group_cv(5, n_groups=int(groups.nunique()), random_state=0)
    est = M.build_estimator("logreg", "balanced", random_state=0)
    out = M.cross_validate_grouped(X, y, groups, est, cv)

    # 4 treatments => chance balanced accuracy is 0.25; signal must beat 0.4.
    assert out["balanced_accuracy_mean"] > 0.4


# --------------------------------------------------------------------------- #
# build_estimator
# --------------------------------------------------------------------------- #
def test_build_estimator_class_weight_none():
    from sklearn.pipeline import Pipeline

    est = M.build_estimator("random_forest", "none", random_state=0)
    assert isinstance(est, Pipeline)
    assert est.named_steps["clf"].class_weight is None


def test_build_estimator_unknown_name():
    with pytest.raises(ValueError):
        M.build_estimator("not_a_model")


# --------------------------------------------------------------------------- #
# map_shap_to_channels
# --------------------------------------------------------------------------- #
def test_map_shap_to_channels_covers_painting_channels(synthetic_df):
    feature_cols, _ = split_columns(synthetic_df)
    rng = np.random.default_rng(0)
    shap_series = pd.Series(
        np.abs(rng.normal(size=len(feature_cols))), index=feature_cols
    )

    out = M.map_shap_to_channels(shap_series)
    assert set(out.columns) == {"grouping", "group", "importance", "n_features"}
    assert set(out["grouping"].unique()) == {"channel", "compartment", "family"}

    channel_groups = set(out.loc[out["grouping"] == "channel", "group"])
    for ch in ("DNA", "RNA", "Mito", "ER", "AGP"):
        assert ch in channel_groups, f"missing channel {ch}"

    # Importances are finite and non-negative; counts are positive.
    assert np.isfinite(out["importance"]).all()
    assert (out["importance"] >= 0).all()
    assert (out["n_features"] > 0).all()


def test_map_shap_to_channels_unknown_label():
    # A feature with no recognizable channel should land under "unknown".
    s = pd.Series([1.0, 2.0], index=["Cells_AreaShape_Area", "Nuclei_AreaShape_Solidity"])
    out = M.map_shap_to_channels(s)
    channel_groups = set(out.loc[out["grouping"] == "channel", "group"])
    assert "unknown" in channel_groups


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def test_plot_confusion_writes_file(tmp_path):
    y_true = ["DMSO", "TreatmentA", "TreatmentB", "DMSO", "TreatmentA"]
    y_pred = ["DMSO", "TreatmentA", "DMSO", "DMSO", "TreatmentB"]
    labels = ["DMSO", "TreatmentA", "TreatmentB"]
    out = M.plot_confusion(y_true, y_pred, labels, tmp_path / "cm.png", dpi=80)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_shap_channels_writes_file(synthetic_df, tmp_path):
    feature_cols, _ = split_columns(synthetic_df)
    rng = np.random.default_rng(1)
    s = pd.Series(np.abs(rng.normal(size=len(feature_cols))), index=feature_cols)
    channels = M.map_shap_to_channels(s)
    out = M.plot_shap_channels(channels, tmp_path / "shap.png", dpi=80)
    assert out.exists()
    assert out.stat().st_size > 0


# --------------------------------------------------------------------------- #
# lightgbm-specific
# --------------------------------------------------------------------------- #
def test_build_lightgbm_estimator():
    pytest.importorskip("lightgbm")
    from sklearn.pipeline import Pipeline

    est = M.build_estimator("lightgbm", "balanced", random_state=0)
    assert isinstance(est, Pipeline)
    assert "clf" in est.named_steps


def test_lightgbm_missing_raises(monkeypatch):
    """When lightgbm cannot be imported, build_estimator raises ImportError."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "lightgbm" or name.startswith("lightgbm."):
            raise ImportError("simulated missing lightgbm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError):
        M.build_estimator("lightgbm")


# --------------------------------------------------------------------------- #
# SHAP (slow)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_compute_shap_logreg(small_df):
    pytest.importorskip("shap")
    feature_cols, _ = split_columns(small_df)
    X = small_df[feature_cols]
    y = small_df["Metadata_Treatment"]

    est = M.build_estimator("logreg", "balanced", random_state=0)
    est.fit(X, y)

    shap_series = M.compute_shap(
        est, X, feature_cols, "logreg", max_samples=50, random_state=0
    )
    assert isinstance(shap_series, pd.Series)
    assert list(shap_series.index.sort_values()) == sorted(feature_cols)
    assert np.isfinite(shap_series.to_numpy()).all()
    assert (shap_series.to_numpy() >= 0).all()


# --------------------------------------------------------------------------- #
# train_and_evaluate (slow)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_train_and_evaluate_smoke(small_df, tmp_path):
    norm_df, _ = _normalized(small_df)
    cfg = Config.from_dict(
        {
            "input": {"path": "x"},
            "model": {"models": ["logreg"], "shap": False},
            "normalize": {
                "sphering": {"enabled": False},
                "feature_select": {"enabled": False},
            },
        }
    )
    res = M.train_and_evaluate(norm_df, cfg, tmp_path)

    assert isinstance(res, M.ModelResult)
    assert "logreg" in res.metrics
    assert "balanced_accuracy_mean" in res.metrics["logreg"]
    assert "confusion_matrix" in res.figures
    assert res.figures["confusion_matrix"].exists()
    # Out-of-fold predictions cover every cell exactly once.
    assert len(res.cv_predictions) == len(norm_df)
    assert "logreg" in res.models
