"""Tests for the :mod:`morphprofile.cli` Typer application.

Each test drives the CLI through :class:`typer.testing.CliRunner` against a
small synthetic feature table written into ``tmp_path``, with a config that
keeps the model cheap (``logreg`` only, 3 folds). The ``train`` / ``report``
commands are marked ``slow`` because they fit classifiers and (when available)
run SHAP / UMAP.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from morphprofile.cli import app
from morphprofile.datasets import make_synthetic_cell_table

runner = CliRunner()


def _write_dataset(tmp_path: Path) -> Path:
    """Write a small synthetic table to ``features.parquet`` and return its path."""
    df = make_synthetic_cell_table(
        n_plates=3, n_rows=3, n_cols=4, cells_per_well=8, seed=1
    )
    path = tmp_path / "features.parquet"
    df.to_parquet(path, index=False)
    return path


def _write_config(tmp_path: Path, data_path: Path) -> Path:
    """Write a config.yaml pointing at ``data_path`` and return its path."""
    out_dir = tmp_path / "outputs"
    config = {
        "input": {"path": str(data_path)},
        "output": {"dir": str(out_dir)},
        "embed": {"pca_components": 10},
        "model": {"cv_folds": 3, "models": ["logreg"]},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return cfg_path


def test_make_example_data(tmp_path):
    demo = tmp_path / "demo.parquet"
    result = runner.invoke(app, ["make-example-data", str(demo)])

    assert result.exit_code == 0, result.output
    assert demo.exists()
    assert demo.stat().st_size > 0


def test_qc_command_writes_outputs(tmp_path):
    data = _write_dataset(tmp_path)
    cfg = _write_config(tmp_path, data)

    result = runner.invoke(app, ["qc", str(cfg)])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "outputs" / "qc_features.csv").exists()
    assert (tmp_path / "outputs" / "plate_counts.csv").exists()


def test_normalize_command_writes_parquet(tmp_path):
    data = _write_dataset(tmp_path)
    cfg = _write_config(tmp_path, data)

    result = runner.invoke(app, ["normalize", str(cfg)])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "outputs" / "normalized.parquet").exists()


@pytest.mark.slow
def test_train_command(tmp_path):
    data = _write_dataset(tmp_path)
    cfg = _write_config(tmp_path, data)

    result = runner.invoke(app, ["train", str(cfg)])

    assert result.exit_code == 0, result.output


@pytest.mark.slow
def test_report_command(tmp_path):
    data = _write_dataset(tmp_path)
    cfg = _write_config(tmp_path, data)

    result = runner.invoke(app, ["report", str(cfg)])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "outputs" / "report.html").exists()


def test_missing_config_exits_nonzero(tmp_path):
    missing = tmp_path / "does_not_exist.yaml"

    result = runner.invoke(app, ["qc", str(missing)])

    assert result.exit_code == 1
