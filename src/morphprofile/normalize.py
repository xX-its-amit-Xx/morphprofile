"""Batch correction (normalization) and feature selection.

This module implements the pycytominer ``normalize -> feature_select`` workflow
with a pure numpy/pandas/sklearn fallback that runs everywhere — including
machines where :mod:`pycytominer` is not installed.

The nuisance variation in a Cell Painting screen (per-plate and per-batch
shifts shared by every well, including the DMSO controls) is removed by
*robust, control-anchored, per-plate normalization*: within each plate the
features are centered/scaled using the median and MAD of the negative-control
wells only. Because the controls carry the same plate/batch shift as the
treated wells, subtracting the control median removes the shift and exposes the
biological (treatment) signal.

The public entrypoints are:

* :func:`robust_mad_normalize` — pycytominer ``mad_robustize`` equivalent.
* :func:`standardize_normalize` — per-group z-scoring.
* :func:`sphere` — ZCA/PCA whitening (the ``spherize`` operation).
* :func:`feature_select` — variance / correlation / NaN / blocklist pruning.
* :func:`normalize_table` — the config-driven orchestrator that wires the above
  together following :class:`morphprofile.config.NormalizeConfig`.

All transforms preserve metadata columns, row order, and the original index.
Heavy/optional backends (:mod:`pycytominer`) are imported lazily and guarded so
``import morphprofile.normalize`` never fails when they are absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from . import io
from .config import Config

#: Scale factor making the MAD a consistent estimator of the standard
#: deviation for normally distributed data (1 / Phi^{-1}(3/4)).
MAD_SCALE = 1.4826

#: Conservative built-in blocklist of CellProfiler feature *substrings* that
#: are known to be unreliable for downstream profiling: Costes colocalization
#: coefficients (notoriously noisy) and raw absolute location/center columns
#: (encode plate position, not biology).
BLOCKLIST_SUBSTRINGS: tuple[str, ...] = (
    "Costes",
    "Location_Center",
    "Location_CenterMassIntensity",
    "Location_MaxIntensity",
)


@dataclass
class NormalizeResult:
    """Outcome of :func:`normalize_table`.

    Attributes
    ----------
    data:
        The normalized (and optionally feature-selected) feature table,
        including metadata columns and in the original row order.
    feature_cols:
        The feature columns that survive normalization / selection.
    steps:
        Human-readable names of the operations that were applied, in order.
        ``["disabled"]`` when normalization is turned off.
    """

    data: pd.DataFrame
    feature_cols: list[str]
    steps: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _as_float_matrix(df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    """Return the feature columns as a float ``ndarray`` (copy)."""
    return df.loc[:, list(feature_cols)].to_numpy(dtype=float, copy=True)


def _group_indices(df: pd.DataFrame, groupby_col: Optional[str]) -> list[np.ndarray]:
    """Return a list of positional-index arrays, one per group.

    When ``groupby_col`` is ``None`` or absent, the whole frame is one group.
    """
    n = len(df)
    if groupby_col is None or groupby_col not in df.columns:
        return [np.arange(n)]
    groups: list[np.ndarray] = []
    codes = df[groupby_col].to_numpy()
    # Preserve first-appearance order of group labels for determinism.
    seen: list[object] = []
    seen_set: set = set()
    for v in codes:
        key = v
        if key not in seen_set:
            seen_set.add(key)
            seen.append(key)
    pos = np.arange(n)
    for key in seen:
        groups.append(pos[codes == key])
    return groups


# ---------------------------------------------------------------------------
# Location / scale normalization
# ---------------------------------------------------------------------------
def robust_mad_normalize(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    groupby_col: Optional[str],
    control_mask: Optional["pd.Series"] = None,
    epsilon: float = 1e-6,
) -> pd.DataFrame:
    """Robust per-group median/MAD normalization (pycytominer ``mad_robustize``).

    Within each group (value of ``groupby_col``) the per-feature center is the
    median and the per-feature scale is ``MAD * 1.4826``. When ``control_mask``
    is given the center/scale are estimated from the control rows *within that
    group only*; the transform ``(x - median) / (mad + epsilon)`` is then
    applied to **all** rows of the group. This matches the convention of
    centering treated wells relative to the negative controls on the same
    plate, which removes the shared plate/batch shift.

    Parameters
    ----------
    df:
        Feature table with metadata + feature columns.
    feature_cols:
        Names of the numeric feature columns to normalize.
    groupby_col:
        Column whose unique values define the normalization groups (e.g.
        ``Metadata_Plate``). If ``None`` the whole table is one group.
    control_mask:
        Optional boolean mask (aligned to ``df``) selecting the rows used to
        estimate the median/MAD. If a group has no control rows the estimate
        falls back to all rows of that group.
    epsilon:
        Small constant added to the scale to avoid division by zero.

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` with the feature columns normalized; metadata columns,
        row order, and the original index are preserved.
    """
    feature_cols = list(feature_cols)
    out = df.copy()
    values = _as_float_matrix(df, feature_cols)

    if control_mask is not None:
        ctrl = np.asarray(control_mask.to_numpy(dtype=bool))
    else:
        ctrl = None

    for idx in _group_indices(df, groupby_col):
        block = values[idx]
        if ctrl is not None:
            ctrl_local = ctrl[idx]
            if ctrl_local.any():
                anchor = block[ctrl_local]
            else:
                # No controls in this group: fall back to all rows of the group.
                anchor = block
        else:
            anchor = block
        median = np.nanmedian(anchor, axis=0)
        mad = np.nanmedian(np.abs(anchor - median), axis=0) * MAD_SCALE
        median = np.where(np.isfinite(median), median, 0.0)
        mad = np.where(np.isfinite(mad), mad, 0.0)
        values[idx] = (block - median) / (mad + epsilon)

    out.loc[:, feature_cols] = values
    return out


def standardize_normalize(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    groupby_col: Optional[str],
    control_mask: Optional["pd.Series"] = None,
) -> pd.DataFrame:
    """Per-group z-score normalization (mean/std), optionally control-anchored.

    Within each group the per-feature mean and standard deviation are computed
    (from the control rows only when ``control_mask`` is given) and used to
    z-score *all* rows of the group: ``(x - mean) / std``. A zero/NaN standard
    deviation is replaced by 1 so constant features map to 0.

    Parameters mirror :func:`robust_mad_normalize`.
    """
    feature_cols = list(feature_cols)
    out = df.copy()
    values = _as_float_matrix(df, feature_cols)

    if control_mask is not None:
        ctrl = np.asarray(control_mask.to_numpy(dtype=bool))
    else:
        ctrl = None

    for idx in _group_indices(df, groupby_col):
        block = values[idx]
        if ctrl is not None:
            ctrl_local = ctrl[idx]
            anchor = block[ctrl_local] if ctrl_local.any() else block
        else:
            anchor = block
        mean = np.nanmean(anchor, axis=0)
        std = np.nanstd(anchor, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
        values[idx] = (block - mean) / std

    out.loc[:, feature_cols] = values
    return out


# ---------------------------------------------------------------------------
# Sphering (whitening)
# ---------------------------------------------------------------------------
def sphere(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    method: str = "zca",
    epsilon: float = 1e-6,
    fit_mask: Optional["pd.Series"] = None,
) -> pd.DataFrame:
    """Whiten (sphere) the feature columns with a ZCA/PCA transform.

    NaNs are first imputed with the per-column median (computed on the fit rows)
    so the covariance estimate is well-defined; the imputation only fills
    missing entries and is documented here as the sole NaN-handling step. The
    data are then centered by the per-feature mean (estimated on the fit rows
    when ``fit_mask`` is given). The whitening matrix is derived from the
    eigendecomposition of the covariance matrix ``C = V diag(w) V.T`` of the
    centered fit data:

    * ``zca``  : ``Xw = Xc @ V @ diag(1/sqrt(w + eps)) @ V.T``
    * ``pca``  : ``Xw = Xc @ V @ diag(1/sqrt(w + eps))``
    * ``zca-cor`` / ``pca-cor`` : same, but the data are standardized (divided
      by their std) before forming the covariance, i.e. ``C`` is the
      *correlation* matrix.

    Parameters
    ----------
    df:
        Feature table with metadata + feature columns.
    feature_cols:
        Numeric feature columns to whiten.
    method:
        One of ``{"zca", "pca", "zca-cor", "pca-cor"}``.
    epsilon:
        Regularizer added to eigenvalues before inverse-square-root.
    fit_mask:
        Optional boolean mask selecting the rows used to fit the centering and
        whitening transform (e.g. negative controls). The transform is applied
        to all rows. Falls back to all rows if the mask selects nothing.

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` with whitened feature columns (same names) and
        metadata, row order, and index preserved.
    """
    method = str(method).lower()
    if method not in ("zca", "pca", "zca-cor", "pca-cor"):
        raise ValueError(
            f"Unknown sphering method {method!r}; expected one of "
            "'zca', 'pca', 'zca-cor', 'pca-cor'."
        )
    use_corr = method.endswith("-cor")

    feature_cols = list(feature_cols)
    out = df.copy()
    X = _as_float_matrix(df, feature_cols)

    if fit_mask is not None:
        fit = np.asarray(fit_mask.to_numpy(dtype=bool))
        if not fit.any():
            fit = np.ones(X.shape[0], dtype=bool)
    else:
        fit = np.ones(X.shape[0], dtype=bool)

    # NaN imputation: per-column median computed on the fit rows.
    col_median = np.nanmedian(X[fit], axis=0)
    col_median = np.where(np.isfinite(col_median), col_median, 0.0)
    nan_pos = np.isnan(X)
    if nan_pos.any():
        X[nan_pos] = np.take(col_median, np.where(nan_pos)[1])

    fit_block = X[fit]
    mean = fit_block.mean(axis=0)
    Xc = X - mean
    fit_c = fit_block - mean

    if use_corr:
        std = fit_c.std(axis=0)
        std = np.where(std > 0, std, 1.0)
        fit_c = fit_c / std
        Xc = Xc / std

    n_fit = fit_c.shape[0]
    denom = max(n_fit - 1, 1)
    cov = (fit_c.T @ fit_c) / denom
    # Symmetrize defensively, then eigendecompose (cov is symmetric PSD).
    cov = (cov + cov.T) / 2.0
    w, V = np.linalg.eigh(cov)
    w = np.clip(w, 0.0, None)
    inv_sqrt = 1.0 / np.sqrt(w + epsilon)

    if method.startswith("zca"):
        whiten = V @ np.diag(inv_sqrt) @ V.T
    else:  # pca
        whiten = V @ np.diag(inv_sqrt)

    Xw = Xc @ whiten
    out.loc[:, feature_cols] = Xw
    return out


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------
#: Absolute variance floor below which a feature is treated as (near-)constant.
#: Matches :class:`morphprofile.config.QCConfig.low_variance_threshold` so QC
#: flagging and feature selection agree on what "near-constant" means. The
#: planted ``ConstantFeature`` / ``EulerNumber`` columns (var ~1e-8) fall well
#: below this while genuine features (var >> 1) are kept.
LOW_VARIANCE_FLOOR = 1e-5


def _near_zero_variance(
    values: np.ndarray,
    freq_cut: float,
    unique_cut: float,
    var_threshold: float = LOW_VARIANCE_FLOOR,
) -> np.ndarray:
    """Boolean mask of columns that are (near-)zero variance.

    A column is flagged when:

    * it is all-NaN, or
    * its variance is at or below ``var_threshold`` (the absolute low-variance
      rule that also catches *noisy-constant* features whose values are all
      distinct, so the caret rule alone would miss them), or
    * it satisfies the caret/pycytominer near-zero-variance rule: the ratio of
      the most-common to the second-most-common value frequency exceeds
      ``1 / freq_cut`` *and* the fraction of distinct values is below
      ``unique_cut``.
    """
    n_rows, n_cols = values.shape
    flagged = np.zeros(n_cols, dtype=bool)
    for j in range(n_cols):
        col = values[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            flagged[j] = True
            continue
        if np.nanvar(finite) <= var_threshold:
            flagged[j] = True
            continue
        vals, counts = np.unique(np.round(finite, 12), return_counts=True)
        n_unique = vals.size
        percent_unique = n_unique / finite.size
        if counts.size >= 2:
            counts_sorted = np.sort(counts)[::-1]
            freq_ratio = counts_sorted[0] / counts_sorted[1]
        else:
            freq_ratio = np.inf
        if freq_ratio > (1.0 / freq_cut) and percent_unique < unique_cut:
            flagged[j] = True
    return flagged


def _high_correlation_drops(
    values: np.ndarray,
    cols: Sequence[str],
    corr_threshold: float,
) -> set[str]:
    """Greedily select columns to drop so no remaining pair exceeds threshold.

    For each correlated pair ``|corr| > corr_threshold`` the column with the
    *lower* variance is dropped (the higher-variance feature is kept).
    """
    cols = list(cols)
    n_cols = len(cols)
    if n_cols < 2:
        return set()
    # Pairwise correlation on complete features; columns with no variance are
    # left to the variance filter, treat their correlations as 0 here.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    variances = np.nanvar(values, axis=0)

    dropped: set[str] = set()
    abs_corr = np.abs(corr)
    # Iterate over upper-triangle pairs in a deterministic order.
    for i in range(n_cols):
        if cols[i] in dropped:
            continue
        for k in range(i + 1, n_cols):
            if cols[k] in dropped:
                continue
            if abs_corr[i, k] > corr_threshold:
                # Drop the lower-variance member of the pair.
                if variances[i] >= variances[k]:
                    dropped.add(cols[k])
                else:
                    dropped.add(cols[i])
                    break  # cols[i] is gone; move to next i
    return dropped


def feature_select(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    operations: Iterable[str],
    corr_threshold: float = 0.9,
    na_cutoff: float = 0.05,
    freq_cut: float = 0.05,
    unique_cut: float = 0.01,
    var_threshold: float = LOW_VARIANCE_FLOOR,
) -> tuple[pd.DataFrame, list[str]]:
    """Prune feature columns following pycytominer-style operations.

    Supported ``operations`` (applied in the given order):

    ``variance_threshold``
        Drop zero / near-zero-variance features: any feature with variance at or
        below ``var_threshold`` (catches noisy-constant columns) or matching the
        caret rule via ``freq_cut`` and ``unique_cut``.
    ``correlation_threshold``
        For each pair with ``|corr| > corr_threshold`` drop the lower-variance
        feature.
    ``drop_na_columns``
        Drop features whose NaN fraction exceeds ``na_cutoff``.
    ``blocklist``
        Drop features whose names contain a known-bad substring
        (:data:`BLOCKLIST_SUBSTRINGS`).

    Parameters
    ----------
    df:
        Feature table.
    feature_cols:
        Candidate feature columns.
    operations:
        Iterable of operation names (see above).
    corr_threshold, na_cutoff, freq_cut, unique_cut:
        Thresholds for the respective operations.
    var_threshold:
        Absolute variance floor for ``variance_threshold`` (default
        :data:`LOW_VARIANCE_FLOOR`).

    Returns
    -------
    (DataFrame, list of str)
        The DataFrame with dropped feature columns removed (metadata kept) and
        the list of surviving feature columns (order preserved).
    """
    selected = list(feature_cols)
    operations = list(operations)

    for op in operations:
        if not selected:
            break
        if op == "variance_threshold":
            values = _as_float_matrix(df, selected)
            flagged = _near_zero_variance(values, freq_cut, unique_cut, var_threshold)
            selected = [c for c, drop in zip(selected, flagged) if not drop]
        elif op == "correlation_threshold":
            values = _as_float_matrix(df, selected)
            # Impute column means so corrcoef is well-defined for NaN columns.
            col_mean = np.nanmean(values, axis=0)
            col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
            nan_pos = np.isnan(values)
            if nan_pos.any():
                values[nan_pos] = np.take(col_mean, np.where(nan_pos)[1])
            dropped = _high_correlation_drops(values, selected, corr_threshold)
            selected = [c for c in selected if c not in dropped]
        elif op == "drop_na_columns":
            na_frac = df[selected].isna().mean(axis=0)
            selected = [c for c in selected if na_frac[c] <= na_cutoff]
        elif op == "blocklist":
            selected = [
                c
                for c in selected
                if not any(sub in c for sub in BLOCKLIST_SUBSTRINGS)
            ]
        else:
            raise ValueError(f"Unknown feature_select operation {op!r}.")

    keep_meta = [c for c in df.columns if c not in set(feature_cols)]
    selected_set = set(selected)
    keep_features = [c for c in feature_cols if c in selected_set]
    new_cols = [c for c in df.columns if c in keep_meta or c in selected_set]
    reduced = df.loc[:, new_cols].copy()
    return reduced, keep_features


# ---------------------------------------------------------------------------
# Optional pycytominer delegation
# ---------------------------------------------------------------------------
def _pycytominer_available() -> bool:
    """Return ``True`` if :mod:`pycytominer` can be imported."""
    try:  # pragma: no cover - environment dependent
        import importlib.util

        return importlib.util.find_spec("pycytominer") is not None
    except Exception:  # pragma: no cover
        return False


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def normalize_table(df: pd.DataFrame, config: Config) -> NormalizeResult:
    """Run the configured normalization + feature-selection pipeline.

    The behaviour is driven entirely by ``config.normalize`` and
    ``config.input`` (see :class:`morphprofile.config.NormalizeConfig`). The
    sequence is:

    1. Split columns into features/metadata via :func:`io.split_columns`.
    2. If ``config.normalize.enabled`` is ``False`` return the table unchanged
       with ``steps == ["disabled"]``.
    3. Build the negative-control mask when
       ``config.normalize.use_negative_controls`` is set.
    4. Location/scale normalize per ``config.normalize.groupby`` using the
       chosen ``method`` (``mad_robustize`` -> :func:`robust_mad_normalize`,
       ``standardize`` -> :func:`standardize_normalize`, ``spherize_only`` skips
       this step).
    5. Optionally sphere (``config.normalize.sphering``).
    6. Optionally feature-select (``config.normalize.feature_select``).

    When ``config.normalize.use_pycytominer`` is set *and* :mod:`pycytominer` is
    importable the location/scale and feature-select steps are delegated to
    pycytominer inside a guarded ``try``/``except``; otherwise (as in this
    environment, where pycytominer is not installed) the numpy/sklearn fallback
    above runs.
    """
    ncfg = config.normalize
    icfg = config.input

    feature_cols, _meta_cols = io.split_columns(df, icfg.metadata_columns)

    if not ncfg.enabled:
        return NormalizeResult(data=df.copy(), feature_cols=list(feature_cols), steps=["disabled"])

    steps: list[str] = []

    # Negative-control mask (per-plate anchor).
    control_mask: Optional[pd.Series] = None
    if ncfg.use_negative_controls:
        control_mask = io.negative_control_mask(
            df, icfg.negative_control.column, icfg.negative_control.value
        )
        if not bool(control_mask.any()):
            # No controls anywhere: drop the anchor and note the fallback.
            control_mask = None
            steps.append("no_controls_found_using_all_rows")

    use_pcm = bool(ncfg.use_pycytominer) and _pycytominer_available()

    current = df
    cols = list(feature_cols)

    # ---- Location / scale normalization ----
    if ncfg.method == "spherize_only":
        steps.append("skip_location_scale")
    else:
        delegated = False
        if use_pcm:
            try:  # pragma: no cover - exercised only when pycytominer present
                import pycytominer

                pcm_method = (
                    "mad_robustize" if ncfg.method == "mad_robustize" else "standardize"
                )
                samples = (
                    f"{icfg.negative_control.column} == '{icfg.negative_control.value}'"
                    if control_mask is not None
                    else "all"
                )
                current = pycytominer.normalize(
                    profiles=current,
                    features=cols,
                    meta_features="infer",
                    samples=samples,
                    method=pcm_method,
                )
                steps.append(f"pycytominer_normalize[{pcm_method}]")
                delegated = True
            except Exception:
                delegated = False
        if not delegated:
            if ncfg.method == "mad_robustize":
                current = robust_mad_normalize(
                    current, cols, ncfg.groupby, control_mask=control_mask
                )
                steps.append(f"mad_robustize[groupby={ncfg.groupby}]")
            elif ncfg.method == "standardize":
                current = standardize_normalize(
                    current, cols, ncfg.groupby, control_mask=control_mask
                )
                steps.append(f"standardize[groupby={ncfg.groupby}]")
            else:  # pragma: no cover - guarded by config Literal
                raise ValueError(f"Unknown normalize method {ncfg.method!r}.")

    # ---- Sphering ----
    if ncfg.sphering.enabled:
        fit_mask = control_mask if ncfg.sphering.fit_on_controls else None
        current = sphere(
            current,
            cols,
            method=ncfg.sphering.method,
            epsilon=ncfg.sphering.epsilon,
            fit_mask=fit_mask,
        )
        steps.append(f"sphere[{ncfg.sphering.method}]")

    # ---- Feature selection ----
    if ncfg.feature_select.enabled:
        fscfg = ncfg.feature_select
        delegated = False
        if use_pcm:
            try:  # pragma: no cover - exercised only when pycytominer present
                import pycytominer

                current = pycytominer.feature_select(
                    profiles=current,
                    features=cols,
                    operation=list(fscfg.operations),
                    corr_threshold=fscfg.corr_threshold,
                    na_cutoff=fscfg.na_cutoff,
                    freq_cut=fscfg.freq_cut,
                    unique_cut=fscfg.unique_cut,
                )
                new_feat, _ = io.split_columns(current, icfg.metadata_columns)
                cols = [c for c in cols if c in set(new_feat)]
                steps.append("pycytominer_feature_select")
                delegated = True
            except Exception:
                delegated = False
        if not delegated:
            current, cols = feature_select(
                current,
                cols,
                operations=list(fscfg.operations),
                corr_threshold=fscfg.corr_threshold,
                na_cutoff=fscfg.na_cutoff,
                freq_cut=fscfg.freq_cut,
                unique_cut=fscfg.unique_cut,
            )
            steps.append("feature_select[" + ",".join(fscfg.operations) + "]")

    return NormalizeResult(data=current, feature_cols=cols, steps=steps)


__all__ = [
    "MAD_SCALE",
    "BLOCKLIST_SUBSTRINGS",
    "LOW_VARIANCE_FLOOR",
    "NormalizeResult",
    "robust_mad_normalize",
    "standardize_normalize",
    "sphere",
    "feature_select",
    "normalize_table",
]
