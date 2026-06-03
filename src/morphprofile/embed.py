"""PCA + UMAP embedding and side-by-side colored visualizations.

This module reduces a (per-cell or per-well) morphological feature matrix to a
low-dimensional embedding and renders it as scatter plots colored by metadata.
The deliberate trick is to plot the *same* coordinates colored two ways -- by
treatment and by batch -- side by side, so a user can literally *see* whether
batch structure survives normalization (good embeddings cluster by treatment,
not by batch).

The pipeline is::

    feature table --(_prepare_matrix)--> X
    X --(compute_pca)--> PCA coords (+ explained variance)
    PCA coords --(compute_umap, optional)--> UMAP coords
    coords --(plot_embedding_grid)--> PNG figures

UMAP (``umap-learn``) is imported lazily inside :func:`compute_umap`; if it is
not installed, :func:`run_embedding` degrades gracefully -- it still produces
the PCA figure and simply omits the UMAP one.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .io import split_columns


@dataclass
class EmbedResult:
    """Result of an embedding run.

    Attributes
    ----------
    figures:
        Mapping of figure tag (``"pca"``, ``"umap"``) to the saved figure
        :class:`~pathlib.Path`. The ``"umap"`` key is omitted when UMAP is
        unavailable.
    pca_coords:
        PCA coordinates, shape ``(n_samples, n_components)``.
    umap_coords:
        UMAP coordinates, shape ``(n_samples, 2)``, or ``None`` if UMAP could
        not be computed (``umap-learn`` not installed).
    feature_cols:
        Feature columns used to build the embedding matrix.
    explained_variance:
        PCA explained-variance ratio per component, or ``None``.
    notes:
        Human-readable notes about anything that was skipped or degraded.
    """

    figures: dict[str, Path]
    pca_coords: np.ndarray
    umap_coords: Optional[np.ndarray]
    feature_cols: list[str]
    explained_variance: Optional[np.ndarray]
    notes: list[str] = field(default_factory=list)


def _prepare_matrix(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Build a clean float matrix from selected feature columns.

    NaNs are imputed with the per-column median; a column that is entirely NaN
    is filled with ``0.0``. The returned array is a contiguous ``float64``
    matrix with no NaNs.

    Parameters
    ----------
    df:
        Source table.
    feature_cols:
        Columns to assemble into the matrix.

    Returns
    -------
    numpy.ndarray
        Contiguous float matrix of shape ``(len(df), len(feature_cols))`` with
        no missing values.
    """
    if feature_cols:
        X = df.loc[:, feature_cols].to_numpy(dtype=float, copy=True)
    else:
        X = np.empty((len(df), 0), dtype=float)
    if X.size:
        # Per-column median over finite values; NaN if a whole column is NaN
        # (numpy warns on all-NaN slices -- expected, so silence it).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            col_median = np.nanmedian(X, axis=0)
        col_median = np.where(np.isfinite(col_median), col_median, 0.0)
        inds = np.where(np.isnan(X))
        if inds[0].size:
            X[inds] = np.take(col_median, inds[1])
        # Replace any residual non-finite values (e.g. +/-inf) with 0.
        X[~np.isfinite(X)] = 0.0
    return np.ascontiguousarray(X, dtype=float)


def compute_pca(
    X: np.ndarray,
    n_components: int,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a PCA embedding of ``X``.

    Parameters
    ----------
    X:
        Feature matrix, shape ``(n_samples, n_features)``.
    n_components:
        Requested number of components. Capped at
        ``min(n_components, n_features, n_samples - 1)``.
    random_state:
        Seed for the (randomized/arpack) solver.

    Returns
    -------
    coords:
        PCA coordinates, shape ``(n_samples, k)``.
    explained_variance_ratio:
        Fraction of variance explained by each of the ``k`` components.
    """
    from sklearn.decomposition import PCA

    X = np.ascontiguousarray(X, dtype=float)
    n_samples, n_features = X.shape if X.ndim == 2 else (X.shape[0], 0)
    k = min(int(n_components), n_features, max(1, n_samples - 1))
    k = max(1, k)
    pca = PCA(n_components=k, random_state=random_state)
    coords = pca.fit_transform(X)
    return np.asarray(coords), np.asarray(pca.explained_variance_ratio_)


def compute_umap(
    X: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    random_state: int = 0,
) -> np.ndarray:
    """Compute a 2-D UMAP embedding of ``X``.

    ``umap-learn`` is imported lazily so that importing this module (and the
    package) never requires UMAP. A clear :class:`ImportError` is raised if it
    is missing.

    Parameters
    ----------
    X:
        Feature (or PCA) matrix, shape ``(n_samples, n_features)``.
    n_neighbors:
        UMAP neighborhood size. Capped at ``max(2, min(n_neighbors,
        n_samples - 1))`` so tiny matrices do not crash UMAP.
    min_dist:
        UMAP minimum distance.
    metric:
        Distance metric.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    numpy.ndarray
        UMAP coordinates, shape ``(n_samples, 2)``.
    """
    try:
        import umap  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised only without umap
        raise ImportError(
            "umap-learn is required for compute_umap; install it with "
            "'pip install umap-learn' (or the morphprofile 'full' extra)."
        ) from exc

    X = np.ascontiguousarray(X, dtype=float)
    n_samples = X.shape[0]
    n_neighbors = max(2, min(int(n_neighbors), n_samples - 1))
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=float(min_dist),
        metric=metric,
        n_components=2,
        random_state=random_state,
    )
    coords = reducer.fit_transform(X)
    return np.asarray(coords)


def plot_embedding_grid(
    coords: np.ndarray,
    metadata_df: pd.DataFrame,
    color_by_cols: list[str],
    title: str,
    out_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Plot a row of scatter subplots of the same coordinates, colored by metadata.

    One subplot is drawn per entry in ``color_by_cols``; every subplot shows the
    same first two embedding coordinates but colors points by a different
    categorical metadata column, with the legend placed outside the axes.

    Parameters
    ----------
    coords:
        Embedding coordinates, shape ``(n_samples, >=2)``. Only the first two
        columns are plotted (a 1-D embedding is padded with zeros).
    metadata_df:
        Per-sample metadata aligned to ``coords`` (same row order).
    color_by_cols:
        Categorical metadata column names; one subplot each. If empty, a single
        uncolored scatter is drawn.
    title:
        Figure suptitle.
    out_path:
        Where to save the figure.
    dpi:
        Output resolution.

    Returns
    -------
    pathlib.Path
        The saved figure path.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords.reshape(-1, 1)
    if coords.shape[1] < 2:
        pad = np.zeros((coords.shape[0], 2 - coords.shape[1]))
        coords = np.hstack([coords, pad])
    x = coords[:, 0]
    y = coords[:, 1]

    cols = list(color_by_cols) if color_by_cols else [None]
    n_panels = len(cols)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1, n_panels, figsize=(5.5 * n_panels, 5.0), squeeze=False
    )
    axes = axes[0]

    try:
        for ax, col in zip(axes, cols):
            if col is not None and col in metadata_df.columns:
                series = metadata_df[col].reset_index(drop=True)
                categories = pd.unique(series.astype("object"))
                cmap = plt.get_cmap("tab10" if len(categories) <= 10 else "tab20")
                for i, cat in enumerate(categories):
                    mask = (series == cat).to_numpy()
                    ax.scatter(
                        x[mask],
                        y[mask],
                        s=6,
                        alpha=0.7,
                        color=cmap(i % cmap.N),
                        label=str(cat),
                        linewidths=0,
                    )
                ax.legend(
                    title=str(col),
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                    fontsize="small",
                    markerscale=2.0,
                    frameon=False,
                )
                ax.set_title(f"colored by {col}")
            else:
                ax.scatter(x, y, s=6, alpha=0.7, color="#3b6ea5", linewidths=0)
                ax.set_title("embedding")
            ax.set_xlabel("dim 1")
            ax.set_ylabel("dim 2")

        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_path


def _resolve_color_tokens(config, frame: pd.DataFrame) -> list[str]:
    """Map ``config.embed.color_by`` tokens to actual column names present in ``frame``.

    ``"treatment"`` / ``"batch"`` / ``"plate"`` resolve to the corresponding
    ``config.input`` column names; any other token is treated as a literal
    column name. Only columns actually present in ``frame`` are kept.
    """
    aliases = {
        "treatment": config.input.treatment_column,
        "batch": config.input.batch_column,
        "plate": config.input.plate_column,
    }
    resolved: list[str] = []
    for token in config.embed.color_by:
        col = aliases.get(token, token)
        if col in frame.columns and col not in resolved:
            resolved.append(col)
    return resolved


def _figure_path(outdir: Path, base: str, tag: str, ext: str) -> Path:
    """Build ``outdir/base[_tag].ext``."""
    suffix = f"_{tag}" if tag else ""
    return outdir / f"{base}{suffix}.{ext}"


def run_embedding(df: pd.DataFrame, config, outdir, tag: str = "") -> EmbedResult:
    """Run the full PCA + UMAP embedding and write the colored figures.

    Parameters
    ----------
    df:
        Feature table (per-cell, or already per-well).
    config:
        A :class:`morphprofile.config.Config`. Uses ``config.embed`` (components,
        UMAP params, ``color_by``, ``aggregate``, ``random_state``),
        ``config.input`` (column names), and ``config.output``
        (``figure_format``, ``dpi``).
    outdir:
        Directory to write figures into (created if missing).
    tag:
        Optional suffix appended to figure file names (e.g. ``"normalized"``).

    Returns
    -------
    EmbedResult
        Coordinates, explained variance, feature columns, and the saved figure
        paths. The ``"umap"`` figure/coords are omitted/``None`` when UMAP is
        unavailable.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    feature_cols, _meta_cols = split_columns(df, config.input.metadata_columns)

    frame = df
    if config.embed.aggregate:
        plate_col = config.input.plate_column
        well_col = config.input.well_column
        group_cols = [c for c in (plate_col, well_col) if c in df.columns]
        if group_cols:
            agg_map: dict[str, str] = {}
            present_features = [c for c in feature_cols if c not in group_cols]
            for c in present_features:
                agg_map[c] = "mean"
            other_cols = [
                c for c in df.columns if c not in group_cols and c not in agg_map
            ]
            for c in other_cols:
                agg_map[c] = "first"
            frame = (
                df.groupby(group_cols, sort=False, as_index=False)
                .agg(agg_map)
                .reset_index(drop=True)
            )
            feature_cols = present_features

    X = _prepare_matrix(frame, feature_cols)

    ext = config.output.figure_format
    dpi = config.output.dpi
    color_cols = _resolve_color_tokens(config, frame)

    figures: dict[str, Path] = {}
    notes: list[str] = []

    # --- PCA ---
    coords_pca, explained_variance = compute_pca(
        X, config.embed.pca_components, config.embed.random_state
    )
    pca_path = _figure_path(outdir, "pca", tag, ext)
    plot_embedding_grid(
        coords_pca[:, :2],
        frame,
        color_cols,
        title="PCA (PC1 vs PC2)" + (f" -- {tag}" if tag else ""),
        out_path=pca_path,
        dpi=dpi,
    )
    figures["pca"] = pca_path

    # --- UMAP (on the PCA coordinates) ---
    umap_coords: Optional[np.ndarray] = None
    try:
        umap_coords = compute_umap(
            coords_pca,
            n_neighbors=config.embed.umap.n_neighbors,
            min_dist=config.embed.umap.min_dist,
            metric=config.embed.umap.metric,
            random_state=config.embed.random_state,
        )
    except ImportError:
        notes.append(
            "umap-learn not installed; skipped UMAP embedding and figure."
        )

    if umap_coords is not None:
        umap_path = _figure_path(outdir, "umap", tag, ext)
        plot_embedding_grid(
            umap_coords,
            frame,
            color_cols,
            title="UMAP" + (f" -- {tag}" if tag else ""),
            out_path=umap_path,
            dpi=dpi,
        )
        figures["umap"] = umap_path

    return EmbedResult(
        figures=figures,
        pca_coords=coords_pca,
        umap_coords=umap_coords,
        feature_cols=feature_cols,
        explained_variance=explained_variance,
        notes=notes,
    )


__all__ = [
    "EmbedResult",
    "compute_pca",
    "compute_umap",
    "plot_embedding_grid",
    "run_embedding",
]
