"""Ingestion, schema validation, and feature-name parsing.

This module is the *contract* the rest of morphprofile is built on:

* ``load_features`` reads a CellProfiler / pycytominer-style feature table
  (CSV or Parquet) into a :class:`pandas.DataFrame`.
* ``split_columns`` partitions columns into **feature** columns and
  **metadata** columns following the pycytominer ``Metadata_`` prefix
  convention (with an explicit-override escape hatch).
* ``validate_features`` builds and runs a :mod:`pandera` schema so malformed
  tables fail fast and legibly.
* ``parse_feature_name`` decodes CellProfiler feature names like
  ``Cells_Intensity_MeanIntensity_DNA`` into structured
  (compartment, family, measurement, channel) parts. This is what lets the
  model module map SHAP importances back to interpretable morphology channels.

Conventions (pycytominer / Cell Painting):
    Metadata columns are prefixed ``Metadata_`` (e.g. ``Metadata_Plate``).
    Feature columns are named ``<Compartment>_<Family>_<...>_<Channel>``
    where Compartment in {Cells, Nuclei, Cytoplasm, Image}.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

# Newer pandera (>=0.20) namespaces the pandas backend under ``pandera.pandas``.
try:  # pragma: no cover - import shim
    import pandera.pandas as pa
    from pandera.pandas import Check, Column, DataFrameSchema
except Exception:  # pragma: no cover - older pandera fallback
    import pandera as pa
    from pandera import Check, Column, DataFrameSchema


METADATA_PREFIX = "Metadata_"

#: CellProfiler compartments, in the order they typically appear in names.
COMPARTMENTS = ("Cells", "Cytoplasm", "Nuclei", "Image")

#: CellProfiler measurement families.
FEATURE_FAMILIES = (
    "AreaShape",
    "Intensity",
    "Texture",
    "Granularity",
    "Correlation",
    "RadialDistribution",
    "Neighbors",
    "Location",
    "Number",
    "Children",
    "Parent",
)

#: Canonical Cell Painting channels / stains. ``DNA``=Hoechst, ``RNA``=SYTO14,
#: ``ER``=concanavalin A, ``AGP``=phalloidin+WGA (actin/Golgi/plasma membrane),
#: ``Mito``=MitoTracker. Aliases map raw CellProfiler channel tokens to these.
CHANNELS = ("DNA", "RNA", "ER", "AGP", "Mito", "Brightfield")

CHANNEL_ALIASES = {
    "DNA": "DNA",
    "Hoechst": "DNA",
    "DAPI": "DNA",
    "RNA": "RNA",
    "SYTO": "RNA",
    "SYTO14": "RNA",
    "ER": "ER",
    "ConA": "ER",
    "Concanavalin": "ER",
    "AGP": "AGP",
    "Actin": "AGP",
    "Phalloidin": "AGP",
    "WGA": "AGP",
    "Golgi": "AGP",
    "Mito": "Mito",
    "Mitochondria": "Mito",
    "MitoTracker": "Mito",
    "Brightfield": "Brightfield",
    "BF": "Brightfield",
}


@dataclass(frozen=True)
class FeatureName:
    """Structured parts of a CellProfiler feature name.

    Attributes
    ----------
    raw:
        The original feature column name.
    compartment:
        One of :data:`COMPARTMENTS`, or ``None`` if not recognized.
    family:
        One of :data:`FEATURE_FAMILIES`, or ``None``.
    channel:
        Canonical channel from :data:`CHANNELS`, or ``None`` if the feature is
        channel-agnostic (e.g. most AreaShape features).
    measurement:
        The middle tokens describing the specific measurement
        (e.g. ``MeanIntensity``), or ``None``.
    """

    raw: str
    compartment: Optional[str] = None
    family: Optional[str] = None
    measurement: Optional[str] = None
    channel: Optional[str] = None


def detect_format(path: str | Path) -> str:
    """Infer ``'csv'`` or ``'parquet'`` from a file suffix."""
    suffix = Path(path).suffix.lower()
    if suffix in (".parquet", ".pq"):
        return "parquet"
    if suffix in (".csv", ".txt", ".tsv", ".gz"):
        return "csv"
    raise ValueError(
        f"Cannot infer format from suffix {suffix!r}; pass format='csv' or 'parquet'."
    )


def load_features(path: str | Path, format: str = "auto") -> pd.DataFrame:
    """Load a feature table from CSV or Parquet.

    Parameters
    ----------
    path:
        File path.
    format:
        ``'auto'`` (default, infer from suffix), ``'csv'``, or ``'parquet'``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}")
    fmt = detect_format(path) if format == "auto" else format
    if fmt == "parquet":
        return pd.read_parquet(path)
    if fmt == "csv":
        sep = "\t" if path.suffix.lower() in (".tsv",) else ","
        return pd.read_csv(path, sep=sep, low_memory=False)
    raise ValueError(f"Unknown format: {fmt!r}")


def infer_metadata_columns(df: pd.DataFrame, prefix: str = METADATA_PREFIX) -> list[str]:
    """Return columns that look like metadata.

    A column is metadata if its name starts with ``Metadata_`` (case-sensitive
    pycytominer convention) or it is non-numeric. Everything else is treated as
    a feature.
    """
    meta: list[str] = []
    for col in df.columns:
        if str(col).startswith(prefix):
            meta.append(col)
        elif not pd.api.types.is_numeric_dtype(df[col]):
            meta.append(col)
    return meta


def split_columns(
    df: pd.DataFrame,
    metadata_columns: Optional[Iterable[str]] = None,
) -> tuple[list[str], list[str]]:
    """Partition columns into ``(feature_columns, metadata_columns)``.

    If ``metadata_columns`` is given, those exact columns are treated as
    metadata and all remaining columns as features. Otherwise metadata is
    auto-detected via :func:`infer_metadata_columns`.

    Feature columns are always restricted to numeric dtype; non-numeric leftover
    columns are pushed into metadata so downstream math never sees strings.
    """
    if metadata_columns is not None:
        meta = [c for c in metadata_columns if c in df.columns]
    else:
        meta = infer_metadata_columns(df)
    meta_set = set(meta)
    features = [
        c for c in df.columns if c not in meta_set and pd.api.types.is_numeric_dtype(df[c])
    ]
    # Anything left over (numeric but in meta, or non-numeric not in meta) is
    # reconciled: non-numeric non-meta columns become metadata.
    leftover_nonnumeric = [
        c for c in df.columns if c not in meta_set and c not in features
    ]
    meta = meta + leftover_nonnumeric
    return features, meta


def build_feature_schema(
    feature_columns: Iterable[str],
    metadata_columns: Iterable[str],
    required_metadata: Optional[Iterable[str]] = None,
    *,
    coerce: bool = True,
) -> DataFrameSchema:
    """Build a pandera schema for a feature table.

    * Feature columns must be numeric (float), may be NaN.
    * Metadata columns are accepted with any dtype.
    * ``required_metadata`` columns must be present and non-null.
    * Extra columns not listed are allowed (``strict=False``).
    """
    required_metadata = set(required_metadata or [])
    columns: dict[str, Column] = {}
    for col in feature_columns:
        columns[col] = Column(float, nullable=True, coerce=coerce, required=False)
    for col in metadata_columns:
        nullable = col not in required_metadata
        columns[col] = Column(
            nullable=nullable,
            coerce=False,
            required=col in required_metadata,
        )
    return DataFrameSchema(columns, strict=False, coerce=coerce)


def validate_features(
    df: pd.DataFrame,
    feature_columns: Optional[Iterable[str]] = None,
    metadata_columns: Optional[Iterable[str]] = None,
    required_metadata: Optional[Iterable[str]] = None,
    *,
    lazy: bool = True,
) -> pd.DataFrame:
    """Validate ``df`` against a generated pandera schema.

    Returns the (possibly coerced) DataFrame. Raises
    ``pandera.errors.SchemaError(s)`` on failure. With ``lazy=True`` all schema
    violations are collected and reported together.
    """
    if feature_columns is None or metadata_columns is None:
        feat, meta = split_columns(df, metadata_columns)
        feature_columns = feature_columns or feat
        metadata_columns = metadata_columns or meta
    schema = build_feature_schema(feature_columns, metadata_columns, required_metadata)
    return schema.validate(df, lazy=lazy)


#: Imaging prefixes CellProfiler prepends to channel tokens, e.g. ``OrigDNA``.
_CHANNEL_PREFIXES = ("Orig", "Corr", "Illum", "Rescale", "Smooth")


def _canonical_channel(token: str) -> Optional[str]:
    """Map a raw channel token to a canonical channel name, if recognized.

    Matching is *exact* on whole tokens (case-insensitive) to avoid false hits
    such as ``Center`` containing ``er`` -> ER. Known imaging prefixes
    (``Orig``/``Corr``/...) are stripped first so ``OrigDNA`` -> DNA.
    """
    lowered = token.lower()
    for alias, canon in CHANNEL_ALIASES.items():
        if lowered == alias.lower():
            return canon
    for pre in _CHANNEL_PREFIXES:
        if token.startswith(pre) and len(token) > len(pre):
            rest = token[len(pre):].lower()
            for alias, canon in CHANNEL_ALIASES.items():
                if rest == alias.lower():
                    return canon
    return None


def parse_feature_name(name: str) -> FeatureName:
    """Parse a CellProfiler feature name into structured parts.

    Examples
    --------
    >>> parse_feature_name("Cells_Intensity_MeanIntensity_DNA").channel
    'DNA'
    >>> parse_feature_name("Nuclei_AreaShape_Area").family
    'AreaShape'
    >>> parse_feature_name("Cytoplasm_Texture_Contrast_Mito_3_00").channel
    'Mito'
    """
    tokens = str(name).split("_")
    compartment = tokens[0] if tokens and tokens[0] in COMPARTMENTS else None
    family = None
    for tok in tokens:
        if tok in FEATURE_FAMILIES:
            family = tok
            break
    channel = None
    for tok in tokens:
        canon = _canonical_channel(tok)
        if canon is not None:
            channel = canon
            break
    # Measurement = tokens between family and channel (best effort).
    measurement = None
    if family is not None and family in tokens:
        start = tokens.index(family) + 1
        mid = tokens[start:]
        # strip trailing numeric scale/size suffixes and the channel token
        mid = [t for t in mid if _canonical_channel(t) is None and not t.isdigit()]
        if mid:
            measurement = "_".join(mid)
    return FeatureName(
        raw=str(name),
        compartment=compartment,
        family=family,
        measurement=measurement,
        channel=channel,
    )


def parse_feature_names(names: Iterable[str]) -> pd.DataFrame:
    """Parse many feature names into a tidy DataFrame (one row per feature)."""
    rows = [parse_feature_name(n) for n in names]
    return pd.DataFrame(
        {
            "feature": [r.raw for r in rows],
            "compartment": [r.compartment for r in rows],
            "family": [r.family for r in rows],
            "measurement": [r.measurement for r in rows],
            "channel": [r.channel for r in rows],
        }
    )


def negative_control_mask(
    df: pd.DataFrame, column: str, value: str
) -> "pd.Series[bool]":
    """Boolean mask selecting negative-control rows.

    Raises ``KeyError`` if ``column`` is missing. Returns an all-False mask (and
    does not raise) if the value is simply absent, so callers can decide how to
    handle plates with no controls.
    """
    if column not in df.columns:
        raise KeyError(
            f"Negative-control column {column!r} not found in table columns."
        )
    # Compare as strings for robustness against numeric/categorical columns,
    # then coerce to a plain numpy ``bool`` Series (the ``"string"`` comparison
    # yields a nullable ``boolean`` dtype; missing values are treated as
    # non-control, i.e. ``False``).
    mask = df[column].astype("string") == str(value)
    return mask.fillna(False).astype(bool)


def write_features(df: pd.DataFrame, path: str | Path, format: str = "auto") -> Path:
    """Write a feature table to CSV or Parquet, inferring format by default."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = detect_format(path) if format == "auto" else format
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


__all__ = [
    "METADATA_PREFIX",
    "COMPARTMENTS",
    "FEATURE_FAMILIES",
    "CHANNELS",
    "CHANNEL_ALIASES",
    "FeatureName",
    "detect_format",
    "load_features",
    "infer_metadata_columns",
    "split_columns",
    "build_feature_schema",
    "validate_features",
    "parse_feature_name",
    "parse_feature_names",
    "negative_control_mask",
    "write_features",
]
