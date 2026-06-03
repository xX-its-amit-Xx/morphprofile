"""End-to-end integration test for :func:`morphprofile.report.generate_report`.

Runs the entire pipeline (load -> QC -> raw embed -> normalize -> normalized
embed -> train) on a small synthetic table and asserts the report, metrics, at
least one normalized embedding figure, and the ``logreg`` model metric are all
produced. Marked ``slow`` because it fits a classifier (and, when installed,
runs SHAP / UMAP).
"""

from __future__ import annotations

import json

import pytest

from morphprofile.config import Config
from morphprofile.report import generate_report


def _small_config(data_path: str, out_dir: str) -> Config:
    """A cheap, valid config: logreg only, few folds, small PCA."""
    return Config.from_dict(
        {
            "input": {"path": data_path},
            "output": {"dir": out_dir},
            "embed": {"pca_components": 10},
            "model": {"cv_folds": 3, "models": ["logreg"]},
        }
    )


@pytest.mark.slow
def test_generate_report_end_to_end(small_df, tmp_path):
    data_path = tmp_path / "features.parquet"
    small_df.to_parquet(data_path, index=False)
    out_dir = tmp_path / "outputs"

    config = _small_config(str(data_path), str(out_dir))

    report_path = generate_report(config, out_dir)

    # The report HTML exists.
    assert report_path.exists()
    assert report_path.name == "report.html"
    assert report_path.stat().st_size > 0

    # metrics.json exists and parses.
    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert isinstance(metrics, dict)

    # At least one normalized embedding figure was written.
    norm_figs = list(out_dir.glob("*normalized*.png"))
    assert norm_figs, f"no normalized embedding figure in {out_dir}"

    # Model metrics contain the logreg entry.
    assert "model" in metrics
    assert "logreg" in metrics["model"]
