"""Tests for :mod:`morphprofile.config`.

These verify that a minimal config (just ``input.path``) loads with all the
documented defaults, that unknown keys (top-level or nested) are rejected by
pydantic, and that nested overrides actually take effect.
"""

from __future__ import annotations

import textwrap

import pytest
from pydantic import ValidationError

from morphprofile.config import Config, load_config


def _write_yaml(tmp_path, text: str):
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Minimal config + defaults
# ---------------------------------------------------------------------------
def test_load_config_minimal_defaults(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        input:
          path: data/features.parquet
        """,
    )
    cfg = load_config(path)
    assert isinstance(cfg, Config)

    # Input.
    assert cfg.input.path == "data/features.parquet"
    assert cfg.input.format == "auto"
    assert cfg.input.metadata_columns is None
    assert cfg.input.plate_column == "Metadata_Plate"
    assert cfg.input.treatment_column == "Metadata_Treatment"
    assert cfg.input.negative_control.column == "Metadata_Treatment"
    assert cfg.input.negative_control.value == "DMSO"

    # QC defaults.
    assert cfg.qc.nan_threshold == 0.05
    assert cfg.qc.low_variance_threshold == 1e-5
    assert cfg.qc.drop_flagged is False

    # Normalize defaults.
    assert cfg.normalize.enabled is True
    assert cfg.normalize.method == "mad_robustize"
    assert cfg.normalize.groupby == "Metadata_Plate"
    assert cfg.normalize.use_negative_controls is True
    assert cfg.normalize.use_pycytominer is True
    assert cfg.normalize.sphering.enabled is True
    assert cfg.normalize.sphering.method == "zca"
    assert cfg.normalize.feature_select.enabled is True
    assert cfg.normalize.feature_select.corr_threshold == 0.9

    # Embed defaults.
    assert cfg.embed.pca_components == 50
    assert cfg.embed.umap.n_neighbors == 15
    assert cfg.embed.umap.min_dist == 0.1
    assert cfg.embed.color_by == ["treatment", "batch"]
    assert cfg.embed.random_state == 0

    # Model defaults.
    assert cfg.model.target == "Metadata_Treatment"
    assert cfg.model.group == "Metadata_Plate"
    assert cfg.model.cv_folds == 5
    assert cfg.model.shap is True
    assert cfg.model.class_weight == "balanced"
    assert cfg.model.random_state == 0

    # Output defaults.
    assert cfg.output.dir == "outputs"
    assert cfg.output.figure_format == "png"
    assert cfg.output.dpi == 150

    # Top-level.
    assert cfg.seed == 0


def test_from_dict_minimal_is_valid():
    cfg = Config.from_dict({"input": {"path": "x"}})
    assert cfg.input.path == "x"
    assert cfg.normalize.method == "mad_robustize"
    assert cfg.model.group == "Metadata_Plate"


# ---------------------------------------------------------------------------
# Unknown keys rejected (extra="forbid")
# ---------------------------------------------------------------------------
def test_unknown_top_level_key_raises(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        input:
          path: data/features.parquet
        bogus_top_level: 123
        """,
    )
    with pytest.raises(ValidationError):
        load_config(path)


def test_unknown_nested_key_raises(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        input:
          path: data/features.parquet
        model:
          not_a_real_field: 7
        """,
    )
    with pytest.raises(ValidationError):
        load_config(path)


def test_unknown_key_from_dict_raises():
    with pytest.raises(ValidationError):
        Config.from_dict({"input": {"path": "x", "nope": 1}})


# ---------------------------------------------------------------------------
# Nested overrides take effect
# ---------------------------------------------------------------------------
def test_nested_override_cv_folds(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        input:
          path: data/features.parquet
        model:
          cv_folds: 3
        """,
    )
    cfg = load_config(path)
    assert cfg.model.cv_folds == 3
    # Other model defaults are untouched.
    assert cfg.model.group == "Metadata_Plate"
    assert cfg.model.cv_folds != 5


def test_nested_override_multiple_sections(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        input:
          path: data/features.parquet
        normalize:
          method: standardize
        embed:
          pca_components: 10
          umap:
            n_neighbors: 30
        output:
          figure_format: pdf
          dpi: 300
        seed: 42
        """,
    )
    cfg = load_config(path)
    assert cfg.normalize.method == "standardize"
    assert cfg.embed.pca_components == 10
    assert cfg.embed.umap.n_neighbors == 30
    # Unspecified nested defaults survive.
    assert cfg.embed.umap.min_dist == 0.1
    assert cfg.output.figure_format == "pdf"
    assert cfg.output.dpi == 300
    assert cfg.seed == 42


def test_missing_required_input_path_raises():
    # input.path has no default; an empty config must fail.
    with pytest.raises(ValidationError):
        Config.from_dict({})


def test_invalid_enum_value_raises(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        input:
          path: data/features.parquet
        normalize:
          method: not_a_method
        """,
    )
    with pytest.raises(ValidationError):
        load_config(path)
