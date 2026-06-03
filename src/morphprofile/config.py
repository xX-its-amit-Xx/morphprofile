"""Configuration schema for morphprofile pipelines.

The whole pipeline is driven by a single YAML file. This module defines the
typed schema for that file using pydantic v2, so that misconfigured runs fail
fast with a readable error instead of deep inside numpy.

Load a config with :func:`load_config`. Every field has a sensible default, so
a minimal config only needs to point at an input table::

    input:
      path: data/features.parquet

See ``examples/example_config.yaml`` for a fully-annotated example.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Base(BaseModel):
    """Base model: forbid unknown keys so typos surface immediately."""

    model_config = ConfigDict(extra="forbid")


class NegativeControl(_Base):
    """How to identify negative-control (e.g. DMSO) wells.

    Negative controls anchor robust per-plate normalization: features are
    centered/scaled relative to the controls on the *same* plate, which is the
    pycytominer ``mad_robustize`` convention.
    """

    column: str = "Metadata_Treatment"
    value: str = "DMSO"


class InputConfig(_Base):
    """Where the feature table lives and which columns are metadata."""

    path: str
    format: Literal["auto", "csv", "parquet"] = "auto"
    # When None, metadata columns are auto-detected by the ``Metadata_`` prefix.
    metadata_columns: Optional[list[str]] = None
    plate_column: str = "Metadata_Plate"
    well_column: str = "Metadata_Well"
    row_column: str = "Metadata_Row"
    column_column: str = "Metadata_Column"
    treatment_column: str = "Metadata_Treatment"
    batch_column: str = "Metadata_Batch"
    negative_control: NegativeControl = Field(default_factory=NegativeControl)


class QCConfig(_Base):
    """Thresholds for quality-control flagging."""

    nan_threshold: float = 0.05  # flag feature if NaN fraction exceeds this
    low_variance_threshold: float = 1e-5  # flag feature if variance below this
    freq_cut: float = 0.05  # near-zero-variance: minority/majority value ratio
    unique_cut: float = 0.01  # near-zero-variance: fraction of unique values
    position_correlation_threshold: float = 0.5  # |corr| with row/col index
    drop_flagged: bool = False  # if True, remove flagged features downstream


class SpheringConfig(_Base):
    """Whitening / sphering transform applied after normalization."""

    enabled: bool = True
    method: Literal["zca", "pca", "zca-cor", "pca-cor"] = "zca"
    epsilon: float = 1e-6
    # If set, fit the sphering transform only on these control wells
    # (column/value of input.negative_control), then apply to all.
    fit_on_controls: bool = True


class FeatureSelectConfig(_Base):
    """pycytominer-style feature selection run after normalization."""

    enabled: bool = True
    operations: list[
        Literal[
            "variance_threshold",
            "correlation_threshold",
            "drop_na_columns",
            "blocklist",
        ]
    ] = Field(default_factory=lambda: ["variance_threshold", "correlation_threshold", "drop_na_columns"])
    corr_threshold: float = 0.9
    na_cutoff: float = 0.05
    freq_cut: float = 0.05
    unique_cut: float = 0.01


class NormalizeConfig(_Base):
    """Batch-correction / normalization settings.

    The workflow follows pycytominer's ``normalize -> feature_select`` order.
    ``enabled: false`` makes the whole step a pass-through so users can compare
    corrected vs. uncorrected results.
    """

    enabled: bool = True
    method: Literal["mad_robustize", "standardize", "spherize_only"] = "mad_robustize"
    groupby: str = "Metadata_Plate"  # normalize within each plate
    use_negative_controls: bool = True  # anchor to negative controls per plate
    sphering: SpheringConfig = Field(default_factory=SpheringConfig)
    feature_select: FeatureSelectConfig = Field(default_factory=FeatureSelectConfig)
    use_pycytominer: bool = True  # use pycytominer backend when installed


class UMAPConfig(_Base):
    n_neighbors: int = 15
    min_dist: float = 0.1
    metric: str = "euclidean"


class EmbedConfig(_Base):
    """PCA + UMAP embedding and the side-by-side colored plots."""

    pca_components: int = 50
    umap: UMAPConfig = Field(default_factory=UMAPConfig)
    color_by: list[str] = Field(default_factory=lambda: ["treatment", "batch"])
    aggregate: bool = False  # if True, embed per-well aggregated profiles
    random_state: int = 0


class ModelConfig(_Base):
    """Group-aware classifier training settings."""

    target: str = "Metadata_Treatment"
    group: str = "Metadata_Plate"  # CV groups: never leak a plate across folds
    models: list[Literal["logreg", "random_forest", "lightgbm"]] = Field(
        default_factory=lambda: ["logreg", "lightgbm"]
    )
    cv_folds: int = 5
    shap: bool = True
    max_shap_samples: int = 500  # cap rows fed to SHAP for tractability
    class_weight: Literal["balanced", "none"] = "balanced"
    random_state: int = 0


class OutputConfig(_Base):
    dir: str = "outputs"
    figure_format: Literal["png", "pdf", "svg"] = "png"
    dpi: int = 150


class Config(_Base):
    """Top-level pipeline configuration."""

    input: InputConfig
    qc: QCConfig = Field(default_factory=QCConfig)
    normalize: NormalizeConfig = Field(default_factory=NormalizeConfig)
    embed: EmbedConfig = Field(default_factory=EmbedConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        return cls.model_validate(data or {})


def load_config(path: str | Path) -> Config:
    """Load and validate a pipeline config from a YAML file.

    Raises ``pydantic.ValidationError`` (with a readable message) on any
    unknown key, wrong type, or missing required field.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return Config.from_dict(data)


__all__ = [
    "Config",
    "InputConfig",
    "NegativeControl",
    "QCConfig",
    "NormalizeConfig",
    "SpheringConfig",
    "FeatureSelectConfig",
    "EmbedConfig",
    "UMAPConfig",
    "ModelConfig",
    "OutputConfig",
    "load_config",
]
