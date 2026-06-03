"""Shared pytest fixtures.

Every test builds on a small, deterministic synthetic Cell Painting table from
:func:`morphprofile.datasets.make_synthetic_cell_table`. The table has a known
ground truth (batch/plate effects to remove, treatment signal to keep, planted
QC problems), so tests can assert real behaviour without any network access or
heavy data download.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphprofile.datasets import make_synthetic_cell_table
from morphprofile.io import split_columns


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    """A reproducible per-cell synthetic feature table (1440 cells)."""
    return make_synthetic_cell_table(seed=0)


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    """A tiny table for fast embedding/model smoke tests."""
    return make_synthetic_cell_table(
        n_plates=3, n_rows=3, n_cols=4, cells_per_well=8, seed=1
    )


@pytest.fixture
def columns(synthetic_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(feature_columns, metadata_columns) for ``synthetic_df``."""
    return split_columns(synthetic_df)


@pytest.fixture
def feature_cols(columns) -> list[str]:
    return columns[0]


@pytest.fixture
def metadata_cols(columns) -> list[str]:
    return columns[1]


@pytest.fixture
def csv_path(synthetic_df: pd.DataFrame, tmp_path) -> str:
    """Write the synthetic table to a CSV and return its path."""
    p = tmp_path / "features.csv"
    synthetic_df.to_csv(p, index=False)
    return str(p)


@pytest.fixture
def parquet_path(synthetic_df: pd.DataFrame, tmp_path) -> str:
    """Write the synthetic table to a Parquet file and return its path."""
    p = tmp_path / "features.parquet"
    synthetic_df.to_parquet(p, index=False)
    return str(p)


@pytest.fixture(autouse=True)
def _mpl_headless(monkeypatch):
    """Force a non-interactive matplotlib backend during tests."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _seed_everything():
    np.random.seed(0)
