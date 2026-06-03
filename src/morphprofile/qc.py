"""Quality-control flagging for per-cell morphological feature tables.

Quality control is the first analytic step of the morphprofile pipeline. It
inspects a CellProfiler / pycytominer-style per-cell feature table and flags
features that are unlikely to carry useful biological signal:

* **Low variance** — (near-)constant features. Two complementary rules are
  used: an absolute variance threshold, and the caret / pycytominer
  ``near_zero_variance`` rule (a value distribution dominated by one or two
  values).
* **High NaN rate** — features whose missing-value fraction exceeds a
  threshold; these are unreliable and break downstream linear algebra.
* **Position correlation** — features whose value correlates with plate row or
  column index, i.e. spatial / edge artifacts rather than biology.

It also reports per-plate and per-well cell counts (to surface plate-map
problems and under-populated wells) and an **edge-well bias** summary that
compares feature distributions on the plate border to the interior.

Everything here is pure :mod:`numpy` / :mod:`pandas`; there are no heavy or
optional dependencies, so importing this module is always cheap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from . import io


@dataclass
class QCResult:
    """Outcome of a quality-control pass over a feature table.

    Attributes
    ----------
    feature_table:
        One row per feature (indexed by feature name) with columns
        ``n``, ``nan_fraction``, ``variance``, ``near_zero_variance``,
        ``low_variance``, ``high_nan``, ``corr_row``, ``corr_col``,
        ``max_abs_position_corr``, ``position_correlated`` and ``flagged``.
    plate_counts:
        One row per plate with ``n_cells``, ``n_wells``,
        ``mean_cells_per_well``, ``min_cells_per_well``,
        ``median_cells_per_well`` and ``max_cells_per_well``.
    well_counts:
        One row per (plate, well) with columns ``plate``, ``well`` and
        ``n_cells``.
    edge_bias:
        One row per plate with ``n_edge_wells``, ``n_interior_wells``,
        ``n_edge_cells``, ``n_interior_cells``, ``edge_cell_fraction`` and
        ``median_abs_std_mean_diff`` (median across features of
        ``|mean_edge - mean_interior| / pooled_std``).
    flagged_features:
        List of feature names with ``flagged == True``.
    summary:
        Dict of headline counts (see :func:`run_qc`).
    """

    feature_table: pd.DataFrame
    plate_counts: pd.DataFrame
    well_counts: pd.DataFrame
    edge_bias: pd.DataFrame
    flagged_features: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def flag_high_nan(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    threshold: float,
) -> "pd.Series[bool]":
    """Flag features whose NaN fraction exceeds ``threshold``.

    Parameters
    ----------
    df:
        Per-cell feature table.
    feature_cols:
        Feature column names to inspect.
    threshold:
        Maximum tolerated NaN fraction; a feature is flagged when its NaN
        fraction is **strictly greater** than this value.

    Returns
    -------
    pandas.Series
        Boolean series indexed by feature name (``nan_fraction > threshold``).
    """
    feature_cols = list(feature_cols)
    if not feature_cols:
        return pd.Series([], dtype=bool, name="high_nan")
    n = len(df)
    if n == 0:
        nan_fraction = pd.Series(0.0, index=feature_cols)
    else:
        nan_fraction = df[feature_cols].isna().mean()
    flags = nan_fraction > threshold
    flags.name = "high_nan"
    return flags.astype(bool)


def flag_low_variance(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    var_threshold: float,
    freq_cut: float,
    unique_cut: float,
) -> pd.DataFrame:
    """Flag (near-)constant features.

    Two complementary rules are combined:

    * **Variance threshold** — ``variance < var_threshold``.
    * **Near-zero variance** (caret / pycytominer rule) — the ratio of the
      most-common value count to the second-most-common value count exceeds
      ``1 / freq_cut`` **and** the fraction of unique values
      (``n_unique / n``) is below ``unique_cut``.

    Parameters
    ----------
    df:
        Per-cell feature table.
    feature_cols:
        Feature column names to inspect.
    var_threshold:
        Absolute variance threshold.
    freq_cut:
        Frequency-ratio cut for the near-zero-variance rule.
    unique_cut:
        Unique-fraction cut for the near-zero-variance rule.

    Returns
    -------
    pandas.DataFrame
        Indexed by feature name with columns ``variance``,
        ``near_zero_variance`` (bool) and ``low_variance`` (bool, the OR of
        the two rules).
    """
    feature_cols = list(feature_cols)
    variances: dict[str, float] = {}
    nzv: dict[str, bool] = {}
    n = len(df)
    for col in feature_cols:
        series = df[col]
        values = series.dropna()
        variances[col] = float(values.var(ddof=1)) if len(values) > 1 else 0.0
        nzv[col] = _is_near_zero_variance(values, n, freq_cut, unique_cut)

    variance = pd.Series(variances, name="variance")
    near_zero_variance = pd.Series(nzv, name="near_zero_variance").astype(bool)
    low_variance = (variance < var_threshold) | near_zero_variance
    low_variance.name = "low_variance"
    out = pd.DataFrame(
        {
            "variance": variance,
            "near_zero_variance": near_zero_variance,
            "low_variance": low_variance.astype(bool),
        }
    )
    out.index = pd.Index(feature_cols, name="feature")
    return out


def _is_near_zero_variance(
    values: "pd.Series",
    n: int,
    freq_cut: float,
    unique_cut: float,
) -> bool:
    """Caret/pycytominer near-zero-variance test on a single feature."""
    if n <= 0 or len(values) == 0:
        return False
    counts = values.value_counts()
    n_unique = int(counts.shape[0])
    if n_unique <= 1:
        # A single distinct value (after dropping NaN) is constant.
        return True
    most = int(counts.iloc[0])
    second = int(counts.iloc[1])
    if second <= 0:
        return False
    freq_ratio = most / second
    percent_unique = n_unique / n
    return (freq_ratio > (1.0 / freq_cut)) and (percent_unique < unique_cut)


def flag_position_correlated(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    row_col: str,
    col_col: str,
    threshold: float,
) -> pd.DataFrame:
    """Flag features that correlate with plate row or column index.

    For each feature the Pearson correlation against the numeric row index and
    the numeric column index is computed on the non-NaN pairs. A feature is
    flagged when ``max(|corr_row|, |corr_col|) >= threshold``. Constant
    features (zero variance in either the feature or the position axis) yield a
    correlation of 0 and are not flagged.

    Parameters
    ----------
    df:
        Per-cell feature table.
    feature_cols:
        Feature column names to inspect.
    row_col, col_col:
        Metadata columns holding the (numeric) plate row and column indices.
    threshold:
        Absolute-correlation flag threshold.

    Returns
    -------
    pandas.DataFrame
        Indexed by feature name with columns ``corr_row``, ``corr_col``,
        ``max_abs_position_corr`` and ``position_correlated`` (bool).
    """
    feature_cols = list(feature_cols)
    row_vals = (
        pd.to_numeric(df[row_col], errors="coerce")
        if row_col in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    col_vals = (
        pd.to_numeric(df[col_col], errors="coerce")
        if col_col in df.columns
        else pd.Series(np.nan, index=df.index)
    )

    corr_row: dict[str, float] = {}
    corr_col: dict[str, float] = {}
    for col in feature_cols:
        feat = df[col]
        corr_row[col] = _safe_corr(feat, row_vals)
        corr_col[col] = _safe_corr(feat, col_vals)

    cr = pd.Series(corr_row, name="corr_row")
    cc = pd.Series(corr_col, name="corr_col")
    max_abs = pd.concat([cr.abs(), cc.abs()], axis=1).max(axis=1)
    max_abs.name = "max_abs_position_corr"
    position_correlated = (max_abs >= threshold).astype(bool)
    position_correlated.name = "position_correlated"
    out = pd.DataFrame(
        {
            "corr_row": cr,
            "corr_col": cc,
            "max_abs_position_corr": max_abs,
            "position_correlated": position_correlated,
        }
    )
    out.index = pd.Index(feature_cols, name="feature")
    return out


def _safe_corr(a: "pd.Series", b: "pd.Series") -> float:
    """Pearson correlation on non-NaN pairs; 0.0 when undefined."""
    pair = pd.concat([a, b], axis=1).dropna()
    if pair.shape[0] < 2:
        return 0.0
    av = pair.iloc[:, 0].to_numpy(dtype=float)
    bv = pair.iloc[:, 1].to_numpy(dtype=float)
    if np.std(av) == 0.0 or np.std(bv) == 0.0:
        return 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(av, bv)[0, 1]
    if not np.isfinite(c):
        return 0.0
    return float(c)


def plate_cell_counts(
    df: pd.DataFrame,
    plate_col: str,
    well_col: str,
) -> pd.DataFrame:
    """Summarize cell counts per plate.

    Parameters
    ----------
    df:
        Per-cell feature table.
    plate_col, well_col:
        Metadata columns identifying the plate and well.

    Returns
    -------
    pandas.DataFrame
        Indexed by plate with columns ``n_cells``, ``n_wells``,
        ``mean_cells_per_well``, ``min_cells_per_well``,
        ``median_cells_per_well`` and ``max_cells_per_well``.
    """
    cols = ["n_cells", "n_wells", "mean_cells_per_well", "min_cells_per_well",
            "median_cells_per_well", "max_cells_per_well"]
    if plate_col not in df.columns:
        empty = pd.DataFrame(columns=cols)
        empty.index = pd.Index([], name="plate")
        return empty

    wells = well_cell_counts(df, plate_col, well_col)
    rows = []
    index = []
    for plate, grp in wells.groupby("plate", sort=True):
        per_well = grp["n_cells"]
        index.append(plate)
        rows.append(
            {
                "n_cells": int(per_well.sum()),
                "n_wells": int(per_well.shape[0]),
                "mean_cells_per_well": float(per_well.mean()),
                "min_cells_per_well": int(per_well.min()),
                "median_cells_per_well": float(per_well.median()),
                "max_cells_per_well": int(per_well.max()),
            }
        )
    out = pd.DataFrame(rows, columns=cols)
    out.index = pd.Index(index, name="plate")
    return out


def well_cell_counts(
    df: pd.DataFrame,
    plate_col: str,
    well_col: str,
) -> pd.DataFrame:
    """Count cells per (plate, well).

    Returns
    -------
    pandas.DataFrame
        Columns ``plate``, ``well`` and ``n_cells`` (one row per well),
        sorted by plate then well.
    """
    cols = ["plate", "well", "n_cells"]
    if plate_col not in df.columns or well_col not in df.columns:
        return pd.DataFrame(columns=cols)
    grouped = (
        df.groupby([plate_col, well_col], sort=True)
        .size()
        .reset_index(name="n_cells")
    )
    grouped = grouped.rename(columns={plate_col: "plate", well_col: "well"})
    grouped = grouped[cols].reset_index(drop=True)
    grouped["n_cells"] = grouped["n_cells"].astype(int)
    return grouped


def edge_well_bias(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    plate_col: str,
    row_col: str,
    col_col: str,
) -> pd.DataFrame:
    """Compare edge-well and interior-well feature distributions per plate.

    Edge wells are those whose row equals the minimum or maximum row, or whose
    column equals the minimum or maximum column, on that plate. The headline
    statistic ``median_abs_std_mean_diff`` is the median across features of
    ``|mean_edge - mean_interior| / pooled_std`` — a standardized effect size
    of edge vs. interior.

    Parameters
    ----------
    df:
        Per-cell feature table.
    feature_cols:
        Feature column names used for the effect-size summary.
    plate_col, row_col, col_col:
        Metadata columns identifying plate, row index and column index.

    Returns
    -------
    pandas.DataFrame
        Indexed by plate with columns ``n_edge_wells``, ``n_interior_wells``,
        ``n_edge_cells``, ``n_interior_cells``, ``edge_cell_fraction`` and
        ``median_abs_std_mean_diff``.
    """
    feature_cols = list(feature_cols)
    cols = ["n_edge_wells", "n_interior_wells", "n_edge_cells",
            "n_interior_cells", "edge_cell_fraction", "median_abs_std_mean_diff"]
    needed = (plate_col, row_col, col_col)
    if any(c not in df.columns for c in needed):
        empty = pd.DataFrame(columns=cols)
        empty.index = pd.Index([], name="plate")
        return empty

    rows: list[dict] = []
    index: list = []
    for plate, grp in df.groupby(plate_col, sort=True):
        row_vals = pd.to_numeric(grp[row_col], errors="coerce")
        col_vals = pd.to_numeric(grp[col_col], errors="coerce")
        row_min, row_max = row_vals.min(), row_vals.max()
        col_min, col_max = col_vals.min(), col_vals.max()
        edge_mask = (
            (row_vals == row_min)
            | (row_vals == row_max)
            | (col_vals == col_min)
            | (col_vals == col_max)
        )
        edge_mask = edge_mask.fillna(False)
        interior_mask = ~edge_mask

        edge = grp[edge_mask]
        interior = grp[interior_mask]

        # Distinct wells in each region.
        well_id = list(zip(row_vals, col_vals))
        well_series = pd.Series(well_id, index=grp.index)
        n_edge_wells = int(well_series[edge_mask].nunique())
        n_interior_wells = int(well_series[interior_mask].nunique())

        n_edge_cells = int(len(edge))
        n_interior_cells = int(len(interior))
        total_cells = n_edge_cells + n_interior_cells
        edge_cell_fraction = (
            float(n_edge_cells / total_cells) if total_cells > 0 else 0.0
        )

        median_abs = _edge_effect_size(edge, interior, feature_cols)

        index.append(plate)
        rows.append(
            {
                "n_edge_wells": n_edge_wells,
                "n_interior_wells": n_interior_wells,
                "n_edge_cells": n_edge_cells,
                "n_interior_cells": n_interior_cells,
                "edge_cell_fraction": edge_cell_fraction,
                "median_abs_std_mean_diff": median_abs,
            }
        )

    out = pd.DataFrame(rows, columns=cols)
    out.index = pd.Index(index, name="plate")
    return out


def _edge_effect_size(
    edge: pd.DataFrame,
    interior: pd.DataFrame,
    feature_cols: list[str],
) -> float:
    """Median over features of ``|mean_edge - mean_interior| / pooled_std``."""
    if not feature_cols or len(edge) == 0 or len(interior) == 0:
        return float("nan")
    effects: list[float] = []
    for col in feature_cols:
        e = edge[col].dropna()
        i = interior[col].dropna()
        if len(e) < 1 or len(i) < 1:
            continue
        mean_diff = abs(float(e.mean()) - float(i.mean()))
        # Pooled standard deviation across the two groups.
        ve = float(e.var(ddof=1)) if len(e) > 1 else 0.0
        vi = float(i.var(ddof=1)) if len(i) > 1 else 0.0
        pooled = np.sqrt((ve + vi) / 2.0)
        if pooled == 0.0:
            # No spread: effect is 0 if means equal, else undefined -> skip.
            if mean_diff == 0.0:
                effects.append(0.0)
            continue
        effects.append(mean_diff / pooled)
    if not effects:
        return float("nan")
    return float(np.median(effects))


def run_qc(df: pd.DataFrame, config) -> QCResult:
    """Run the full quality-control pass over ``df``.

    Feature and metadata columns are derived via
    :func:`morphprofile.io.split_columns`. Thresholds are read from
    ``config.qc`` and the plate-map column names from ``config.input``.

    Parameters
    ----------
    df:
        Per-cell feature table.
    config:
        A :class:`morphprofile.config.Config`.

    Returns
    -------
    QCResult
        Assembled per-feature flags plus plate/well/edge summaries.
    """
    feature_cols, _meta_cols = io.split_columns(df, config.input.metadata_columns)

    qc = config.qc
    inp = config.input

    # Per-feature flags.
    high_nan = flag_high_nan(df, feature_cols, qc.nan_threshold)
    low_var = flag_low_variance(
        df, feature_cols, qc.low_variance_threshold, qc.freq_cut, qc.unique_cut
    )
    pos = flag_position_correlated(
        df,
        feature_cols,
        inp.row_column,
        inp.column_column,
        qc.position_correlation_threshold,
    )

    nan_fraction = (
        df[feature_cols].isna().mean()
        if (feature_cols and len(df) > 0)
        else pd.Series(0.0, index=feature_cols)
    )

    feature_table = pd.DataFrame(index=pd.Index(feature_cols, name="feature"))
    feature_table["n"] = len(df)
    feature_table["nan_fraction"] = nan_fraction.reindex(feature_cols).astype(float)
    feature_table["variance"] = low_var["variance"].reindex(feature_cols).astype(float)
    feature_table["near_zero_variance"] = (
        low_var["near_zero_variance"].reindex(feature_cols).fillna(False).astype(bool)
    )
    feature_table["low_variance"] = (
        low_var["low_variance"].reindex(feature_cols).fillna(False).astype(bool)
    )
    feature_table["high_nan"] = (
        high_nan.reindex(feature_cols).fillna(False).astype(bool)
    )
    feature_table["corr_row"] = pos["corr_row"].reindex(feature_cols).astype(float)
    feature_table["corr_col"] = pos["corr_col"].reindex(feature_cols).astype(float)
    feature_table["max_abs_position_corr"] = (
        pos["max_abs_position_corr"].reindex(feature_cols).astype(float)
    )
    feature_table["position_correlated"] = (
        pos["position_correlated"].reindex(feature_cols).fillna(False).astype(bool)
    )
    feature_table["flagged"] = (
        feature_table["low_variance"]
        | feature_table["high_nan"]
        | feature_table["position_correlated"]
    ).astype(bool)

    flagged_features = feature_table.index[feature_table["flagged"]].tolist()

    # Plate / well / edge summaries.
    plate_counts = plate_cell_counts(df, inp.plate_column, inp.well_column)
    well_counts = well_cell_counts(df, inp.plate_column, inp.well_column)
    edge_bias = edge_well_bias(
        df, feature_cols, inp.plate_column, inp.row_column, inp.column_column
    )

    summary = {
        "n_features": int(len(feature_cols)),
        "n_flagged": int(len(flagged_features)),
        "n_low_variance": int(feature_table["low_variance"].sum()),
        "n_high_nan": int(feature_table["high_nan"].sum()),
        "n_position_correlated": int(feature_table["position_correlated"].sum()),
        "n_plates": int(plate_counts.shape[0]),
        "total_cells": int(len(df)),
    }

    return QCResult(
        feature_table=feature_table,
        plate_counts=plate_counts,
        well_counts=well_counts,
        edge_bias=edge_bias,
        flagged_features=flagged_features,
        summary=summary,
    )


def apply_qc(
    df: pd.DataFrame,
    config,
    qc_result: QCResult,
) -> tuple[pd.DataFrame, list[str]]:
    """Optionally drop flagged features from ``df``.

    When ``config.qc.drop_flagged`` is true the flagged feature columns are
    removed and the remaining feature columns returned; otherwise ``df`` is
    returned unchanged with all feature columns.

    Parameters
    ----------
    df:
        Per-cell feature table.
    config:
        A :class:`morphprofile.config.Config`.
    qc_result:
        The :class:`QCResult` produced by :func:`run_qc` on ``df``.

    Returns
    -------
    tuple
        ``(dataframe, feature_cols)``.
    """
    feature_cols, _meta_cols = io.split_columns(df, config.input.metadata_columns)
    if not config.qc.drop_flagged:
        return df, feature_cols

    flagged = set(qc_result.flagged_features)
    remaining = [c for c in feature_cols if c not in flagged]
    drop = [c for c in df.columns if c in flagged]
    reduced = df.drop(columns=drop)
    return reduced, remaining


__all__ = [
    "QCResult",
    "flag_high_nan",
    "flag_low_variance",
    "flag_position_correlated",
    "plate_cell_counts",
    "well_cell_counts",
    "edge_well_bias",
    "run_qc",
    "apply_qc",
]
