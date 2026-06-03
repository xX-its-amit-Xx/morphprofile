"""Tests for :mod:`morphprofile.embed`.

The PCA / matrix tests run without any optional heavy dependency. The UMAP
tests are marked ``slow`` and skipped automatically when ``umap-learn`` is not
installed, so the default test run never imports UMAP.
"""

from __future__ import annotations

import numpy as np
import pytest

from morphprofile.config import Config
from morphprofile.embed import (
    _prepare_matrix,
    compute_pca,
    run_embedding,
)
from morphprofile.io import split_columns


def _make_config() -> Config:
    """Minimal valid config; synthetic column names match the defaults."""
    return Config.from_dict({"input": {"path": "unused.parquet"}})


def test_compute_pca_shapes_and_variance(small_df):
    feature_cols, _ = split_columns(small_df)
    X = _prepare_matrix(small_df, feature_cols)

    coords, evr = compute_pca(X, n_components=10, random_state=0)

    assert coords.ndim == 2
    assert coords.shape[0] == X.shape[0]
    k = coords.shape[1]
    assert k >= 2
    assert evr.shape == (k,)
    # Explained-variance ratios are a fraction of total variance.
    assert float(evr.sum()) <= 1.0 + 1e-6
    assert np.all(evr >= -1e-12)


def test_prepare_matrix_has_no_nan(small_df):
    feature_cols, _ = split_columns(small_df)
    X = _prepare_matrix(small_df, feature_cols)

    assert X.dtype == np.float64
    assert X.flags["C_CONTIGUOUS"]
    assert not np.isnan(X).any()
    assert np.isfinite(X).all()


def test_prepare_matrix_all_nan_column_filled():
    import pandas as pd

    df = pd.DataFrame(
        {
            "Feat_A": [1.0, np.nan, 3.0],
            "Feat_B": [np.nan, np.nan, np.nan],
        }
    )
    X = _prepare_matrix(df, ["Feat_A", "Feat_B"])

    assert not np.isnan(X).any()
    # The all-NaN column is filled with 0.0.
    assert np.allclose(X[:, 1], 0.0)
    # The median-imputed value for Feat_A is the median of {1, 3} == 2.
    assert X[1, 0] == pytest.approx(2.0)


def test_run_embedding_writes_pca_figure(small_df, tmp_path):
    """run_embedding must produce a non-empty PCA figure without needing umap."""
    config = _make_config()
    outdir = tmp_path / "embed_out"

    result = run_embedding(small_df, config, outdir)

    assert "pca" in result.figures
    pca_path = result.figures["pca"]
    assert pca_path.exists()
    assert pca_path.stat().st_size > 0

    assert result.pca_coords.shape[0] == len(small_df)
    assert result.explained_variance is not None
    assert len(result.feature_cols) > 0


def test_run_embedding_with_tag_names_file(small_df, tmp_path):
    config = _make_config()
    outdir = tmp_path / "tagged"

    result = run_embedding(small_df, config, outdir, tag="normalized")

    pca_path = result.figures["pca"]
    assert pca_path.name == "pca_normalized.png"
    assert pca_path.exists()


@pytest.mark.slow
def test_compute_umap_tiny_matrix():
    pytest.importorskip("umap")
    from morphprofile.embed import compute_umap

    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 5))

    coords = compute_umap(X, n_neighbors=5, random_state=0)

    assert coords.shape == (20, 2)
    assert np.isfinite(coords).all()


@pytest.mark.slow
def test_run_embedding_produces_umap_figure(small_df, tmp_path):
    pytest.importorskip("umap")
    config = _make_config()
    outdir = tmp_path / "embed_umap"

    result = run_embedding(small_df, config, outdir)

    assert "umap" in result.figures
    umap_path = result.figures["umap"]
    assert umap_path.exists()
    assert umap_path.stat().st_size > 0
    assert result.umap_coords is not None
    assert result.umap_coords.shape == (len(small_df), 2)
