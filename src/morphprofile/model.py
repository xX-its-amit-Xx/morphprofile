"""Group-aware classification of treatments from morphological features.

The model module is the *interpretation* end of the pipeline. It trains
classifiers to predict the experimental treatment of each cell from its
morphological feature vector, using **group-aware cross-validation** so that no
plate is ever shared between a training fold and its test fold. Leaking a plate
across folds would let the model cheat by memorizing residual per-plate batch
structure, inflating the score; group CV measures how well the *biological*
signal generalizes to unseen plates.

Three estimators are supported, all wrapped in scikit-learn pipelines so they
ingest the raw (NaN-containing) feature matrix directly:

* ``logreg`` — median-impute + standardize + multinomial logistic regression.
* ``random_forest`` — median-impute + random forest.
* ``lightgbm`` — median-impute + LightGBM (lazy import; optional).

Model interpretation uses SHAP (lazy import). Per-feature mean ``|SHAP|`` values
are mapped back to interpretable Cell Painting *channels* (DNA, RNA, ER, AGP,
Mito, ...), *compartments* (Cells, Nuclei, ...), and *families* (Intensity,
Texture, ...) via :func:`morphprofile.io.parse_feature_names`, so a user can ask
"which stain drives the treatment separation?" and get an answer.

All heavy/optional dependencies (``lightgbm``, ``shap``) are imported lazily
inside the functions that use them, so ``import morphprofile.model`` stays cheap
and works when the ``full`` extras are absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless: never pop a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import io


@dataclass
class ModelResult:
    """Result of group-aware training and evaluation.

    Attributes
    ----------
    metrics:
        Per-model metrics. Each successful model maps to a dict with
        ``balanced_accuracy_mean``, ``balanced_accuracy_std`` and ``per_fold``;
        a skipped model (e.g. lightgbm not installed) maps to
        ``{"skipped": ...}``.
    figures:
        Mapping of figure name -> saved path (e.g. ``confusion_matrix``,
        ``shap_channels``).
    shap_channel_importance:
        Tidy DataFrame of SHAP importance aggregated by channel / compartment /
        family, or ``None`` if SHAP was disabled or failed.
    shap_feature_importance:
        Per-feature mean ``|SHAP|`` Series-as-DataFrame, or ``None``.
    models:
        Mapping of model name -> fitted final estimator (fit on all data).
    cv_predictions:
        Out-of-fold predictions of the first successful model (columns
        ``y_true``, ``y_pred``, ``fold``, ``row_index``).
    """

    metrics: dict = field(default_factory=dict)
    figures: dict = field(default_factory=dict)
    shap_channel_importance: Optional[pd.DataFrame] = None
    shap_feature_importance: Optional[pd.DataFrame] = None
    models: dict = field(default_factory=dict)
    cv_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)


def make_group_cv(
    n_splits: int, n_groups: int, random_state: int = 0
) -> StratifiedGroupKFold:
    """Build a stratified, group-aware K-fold splitter.

    The number of splits is clamped so it never exceeds the number of available
    groups (you cannot have more plate-disjoint folds than plates), and never
    drops below 2.

    Parameters
    ----------
    n_splits:
        Requested number of folds.
    n_groups:
        Number of distinct groups (e.g. plates) in the data.
    random_state:
        Seed for the shuffle.

    Returns
    -------
    sklearn.model_selection.StratifiedGroupKFold
    """
    splits = min(n_splits, max(2, n_groups))
    return StratifiedGroupKFold(
        n_splits=splits, shuffle=True, random_state=random_state
    )


def build_estimator(
    name: str, class_weight: str = "balanced", random_state: int = 0
) -> Pipeline:
    """Construct a scikit-learn-compatible estimator pipeline.

    Parameters
    ----------
    name:
        One of ``"logreg"``, ``"random_forest"``, ``"lightgbm"``.
    class_weight:
        ``"balanced"`` or ``"none"``. ``"none"`` maps to ``None`` (no
        reweighting).
    random_state:
        Seed threaded into every stochastic component.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A pipeline that median-imputes (and, for ``logreg``, standardizes)
        before the final classifier, so it can be fed the raw NaN-containing
        feature matrix directly.

    Raises
    ------
    ImportError
        If ``name == "lightgbm"`` and lightgbm is not installed.
    ValueError
        For an unknown estimator name.
    """
    cw = None if class_weight == "none" else class_weight

    if name == "logreg":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, class_weight=cw),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight=cw,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "lightgbm":
        try:  # lazy + guarded: lightgbm is an optional 'full' extra
            from lightgbm import LGBMClassifier
        except ImportError as exc:  # pragma: no cover - exercised when absent
            raise ImportError(
                "lightgbm is required for the 'lightgbm' estimator but is not "
                "installed. Install the optional extras with "
                "`pip install morphprofile[full]` or `pip install lightgbm`."
            ) from exc
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "clf",
                    LGBMClassifier(
                        class_weight=cw,
                        random_state=random_state,
                        n_estimators=300,
                        verbosity=-1,
                    ),
                ),
            ]
        )
    raise ValueError(
        f"Unknown estimator name {name!r}; expected one of "
        "'logreg', 'random_forest', 'lightgbm'."
    )


def cross_validate_grouped(X, y, groups, estimator, cv) -> dict:
    """Run group-aware cross-validation, asserting no group leakage.

    For each fold, the train and test groups are asserted disjoint (a plate is
    never split across the train/test boundary). A fresh clone of ``estimator``
    is fit on the train rows and used to predict the held-out test rows; the
    out-of-fold predictions are accumulated for an honest overall score.

    Parameters
    ----------
    X:
        Feature matrix (DataFrame or array). Index is preserved for reporting.
    y:
        Target labels.
    groups:
        Group label per row (e.g. plate). Must align with ``X``/``y``.
    estimator:
        A scikit-learn estimator/pipeline; cloned per fold.
    cv:
        A splitter exposing ``split(X, y, groups)`` (e.g. from
        :func:`make_group_cv`).

    Returns
    -------
    dict
        Keys: ``balanced_accuracy_mean``, ``balanced_accuracy_std``,
        ``per_fold`` (list of per-fold dicts), ``oof_true``, ``oof_pred``,
        ``oof_index``, ``oof_fold``, ``labels``.

    Raises
    ------
    AssertionError
        If any fold's train and test groups intersect (group leakage).
    """
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    y_arr = np.asarray(y)
    groups_arr = np.asarray(groups)
    row_index = np.asarray(X_df.index)

    per_fold: list[dict] = []
    oof_true: list = []
    oof_pred: list = []
    oof_index: list = []
    oof_fold: list = []

    for fold_id, (train_idx, test_idx) in enumerate(cv.split(X_df, y_arr, groups_arr)):
        train_groups = set(groups_arr[train_idx].tolist())
        test_groups = set(groups_arr[test_idx].tolist())
        # Hard guarantee: no plate leaks across the fold boundary.
        assert train_groups.isdisjoint(test_groups), (
            f"Group leakage in fold {fold_id}: groups "
            f"{train_groups & test_groups} appear in both train and test."
        )

        est = clone(estimator)
        est.fit(X_df.iloc[train_idx], y_arr[train_idx])
        pred = est.predict(X_df.iloc[test_idx])
        true = y_arr[test_idx]

        fold_bal = float(balanced_accuracy_score(true, pred))
        per_fold.append(
            {
                "fold": fold_id,
                "balanced_accuracy": fold_bal,
                "n_test": int(len(test_idx)),
                "test_groups": sorted(str(g) for g in test_groups),
            }
        )

        oof_true.extend(true.tolist())
        oof_pred.extend(np.asarray(pred).tolist())
        oof_index.extend(row_index[test_idx].tolist())
        oof_fold.extend([fold_id] * len(test_idx))

    scores = np.array([f["balanced_accuracy"] for f in per_fold], dtype=float)
    labels = sorted(pd.unique(pd.Series(y_arr)).tolist(), key=str)

    return {
        "balanced_accuracy_mean": float(scores.mean()) if scores.size else float("nan"),
        "balanced_accuracy_std": float(scores.std()) if scores.size else float("nan"),
        "per_fold": per_fold,
        "oof_true": oof_true,
        "oof_pred": oof_pred,
        "oof_index": oof_index,
        "oof_fold": oof_fold,
        "labels": labels,
    }


def plot_confusion(y_true, y_pred, labels, out_path, dpi: int = 150) -> Path:
    """Plot a row-normalized confusion matrix heatmap and save it.

    Parameters
    ----------
    y_true, y_pred:
        True and predicted labels.
    labels:
        Ordered class labels for the axes.
    out_path:
        Destination path (parent dirs are created).
    dpi:
        Figure resolution.

    Returns
    -------
    pathlib.Path
        The saved figure path.
    """
    import seaborn as sns

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    # Row-normalize, leaving rows for classes with no true samples at 0.
    # `out` is pre-zeroed so the `where`-skipped entries are 0, not
    # uninitialized memory (which np.nan_to_num would NOT clean up).
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(1.6 + 0.7 * len(labels), 1.4 + 0.6 * len(labels)))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        xticklabels=[str(c) for c in labels],
        yticklabels=[str(c) for c in labels],
        cbar_kws={"label": "row-normalized fraction"},
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _transform_through_pipeline(estimator, X):
    """Push ``X`` through every pipeline step except the final estimator.

    Returns ``(final_estimator, X_transformed_array)``. If ``estimator`` is not a
    pipeline, the estimator is returned unchanged with ``X`` as a numpy array.
    """
    if isinstance(estimator, Pipeline):
        final = estimator.steps[-1][1]
        Xt = X
        for _, step in estimator.steps[:-1]:
            Xt = step.transform(Xt)
        return final, np.asarray(Xt)
    return estimator, np.asarray(X)


def compute_shap(
    fitted_estimator,
    X,
    feature_names,
    model_name: str,
    max_samples: int = 500,
    random_state: int = 0,
) -> pd.Series:
    """Compute mean ``|SHAP|`` importance per feature for a fitted estimator.

    The fitted scikit-learn pipeline is unwrapped: ``X`` is pushed through every
    preprocessing step so the explainer sees exactly the array the final
    estimator was trained on. Tree models use ``shap.TreeExplainer``; the linear
    ``logreg`` uses ``shap.LinearExplainer``. For multiclass problems the
    absolute SHAP values are averaged across classes.

    Parameters
    ----------
    fitted_estimator:
        A fitted estimator or pipeline.
    X:
        Feature matrix (DataFrame or array) with columns matching
        ``feature_names``.
    feature_names:
        Names used to index the returned Series.
    model_name:
        One of ``"logreg"``, ``"random_forest"``, ``"lightgbm"`` — selects the
        explainer.
    max_samples:
        Cap on the number of rows fed to SHAP (subsampled reproducibly).
    random_state:
        Seed for subsampling.

    Returns
    -------
    pandas.Series
        Mean absolute SHAP value per feature, indexed by ``feature_names``,
        sorted descending.
    """
    import shap  # lazy: optional 'full' extra

    feature_names = list(feature_names)
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=feature_names)

    # Reproducible subsample to keep SHAP tractable.
    n = len(X_df)
    if max_samples is not None and n > max_samples:
        rng = np.random.default_rng(random_state)
        sel = rng.choice(n, size=max_samples, replace=False)
        X_df = X_df.iloc[sel]

    final, X_trans = _transform_through_pipeline(fitted_estimator, X_df)

    if model_name in ("lightgbm", "random_forest"):
        explainer = shap.TreeExplainer(final)
        shap_values = explainer.shap_values(X_trans)
    elif model_name == "logreg":
        # Linear explainer needs a background; the transformed matrix works.
        explainer = shap.LinearExplainer(final, X_trans)
        shap_values = explainer.shap_values(X_trans)
    else:
        # Generic fallback explainer.
        explainer = shap.Explainer(final, X_trans)
        shap_values = explainer(X_trans).values

    mean_abs = _reduce_shap_values(shap_values)
    mean_abs = np.asarray(mean_abs, dtype=float).ravel()

    # Guard against shape mismatches by trimming/padding to feature count.
    if mean_abs.shape[0] != len(feature_names):
        mean_abs = mean_abs[: len(feature_names)]
        if mean_abs.shape[0] < len(feature_names):
            mean_abs = np.concatenate(
                [mean_abs, np.zeros(len(feature_names) - mean_abs.shape[0])]
            )

    series = pd.Series(mean_abs, index=feature_names, name="mean_abs_shap")
    return series.sort_values(ascending=False)


def _reduce_shap_values(shap_values) -> np.ndarray:
    """Reduce SHAP output of various shapes to mean ``|value|`` per feature.

    Handles:
    * a list of per-class arrays (older shap multiclass) -> mean over classes;
    * a 3D array ``(n_samples, n_features, n_classes)`` -> mean over classes;
    * a 2D array ``(n_samples, n_features)`` -> mean over samples.
    """
    if isinstance(shap_values, list):
        per_class = [np.abs(np.asarray(sv)) for sv in shap_values]
        # Each entry: (n_samples, n_features); mean over samples then classes.
        means = [pc.mean(axis=0) for pc in per_class]
        return np.mean(np.vstack(means), axis=0)

    arr = np.abs(np.asarray(shap_values, dtype=float))
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes) -> mean over samples & classes
        return arr.mean(axis=(0, 2))
    if arr.ndim == 2:
        return arr.mean(axis=0)
    if arr.ndim == 1:
        return arr
    # Unexpected: flatten conservatively over the leading axis.
    return arr.reshape(arr.shape[0], -1).mean(axis=0)


def map_shap_to_channels(
    shap_importance: pd.Series, feature_names=None
) -> pd.DataFrame:
    """Aggregate per-feature SHAP importance by channel, compartment, family.

    Each feature name is parsed via :func:`morphprofile.io.parse_feature_names`
    into its structured parts; importance is then averaged within each group of
    every grouping. ``None`` parts (channel-agnostic features, unrecognized
    compartments/families) are labeled ``"unknown"``.

    Parameters
    ----------
    shap_importance:
        Per-feature mean ``|SHAP|`` (indexed by feature name), or values whose
        order matches ``feature_names``.
    feature_names:
        Optional explicit feature names; defaults to ``shap_importance.index``.

    Returns
    -------
    pandas.DataFrame
        Tidy long form with columns ``[grouping, group, importance,
        n_features]`` covering grouping in ``{"channel", "compartment",
        "family"}``.
    """
    if feature_names is None:
        feature_names = list(shap_importance.index)
    else:
        feature_names = list(feature_names)

    values = np.asarray(shap_importance, dtype=float)
    parsed = io.parse_feature_names(feature_names)
    parsed = parsed.copy()
    parsed["importance"] = values

    frames: list[pd.DataFrame] = []
    for grouping in ("channel", "compartment", "family"):
        col = parsed[grouping].fillna("unknown").replace({None: "unknown"})
        agg = (
            parsed.assign(_g=col)
            .groupby("_g", dropna=False)
            .agg(importance=("importance", "mean"), n_features=("importance", "size"))
            .reset_index()
            .rename(columns={"_g": "group"})
        )
        agg.insert(0, "grouping", grouping)
        frames.append(agg)

    out = pd.concat(frames, ignore_index=True)
    out = out[["grouping", "group", "importance", "n_features"]]
    out["n_features"] = out["n_features"].astype(int)
    return out.sort_values(
        ["grouping", "importance"], ascending=[True, False]
    ).reset_index(drop=True)


def plot_shap_channels(
    channel_importance_df: pd.DataFrame, out_path, dpi: int = 150
) -> Path:
    """Horizontal bar chart of SHAP importance by channel (and compartment).

    Parameters
    ----------
    channel_importance_df:
        Output of :func:`map_shap_to_channels`.
    out_path:
        Destination path (parent dirs are created).
    dpi:
        Figure resolution.

    Returns
    -------
    pathlib.Path
        The saved figure path.
    """
    import seaborn as sns

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = channel_importance_df
    channel_df = df[df["grouping"] == "channel"].sort_values(
        "importance", ascending=True
    )
    compartment_df = df[df["grouping"] == "compartment"].sort_values(
        "importance", ascending=True
    )

    has_comp = not compartment_df.empty
    ncols = 2 if has_comp else 1
    fig, axes = plt.subplots(
        1, ncols, figsize=(5.0 * ncols, 0.45 * max(3, len(channel_df)) + 1.5)
    )
    if ncols == 1:
        axes = [axes]

    sns.barplot(
        data=channel_df,
        x="importance",
        y="group",
        hue="group",
        legend=False,
        palette="viridis",
        ax=axes[0],
    )
    axes[0].set_xlabel("mean |SHAP|")
    axes[0].set_ylabel("channel")
    axes[0].set_title("SHAP importance by channel")

    if has_comp:
        sns.barplot(
            data=compartment_df,
            x="importance",
            y="group",
            hue="group",
            legend=False,
            palette="magma",
            ax=axes[1],
        )
        axes[1].set_xlabel("mean |SHAP|")
        axes[1].set_ylabel("compartment")
        axes[1].set_title("SHAP importance by compartment")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def train_and_evaluate(df: pd.DataFrame, config, outdir) -> ModelResult:
    """Train and evaluate treatment classifiers with group-aware CV.

    For each requested model: build the estimator, run group-aware
    cross-validation (plate-disjoint folds), and record balanced accuracy. The
    best model (highest mean balanced accuracy) gets a confusion-matrix figure
    and, if ``config.model.shap`` is set, a SHAP channel-importance figure. A
    final estimator per successful model is fit on all data and returned.

    Parameters
    ----------
    df:
        Per-cell feature table (features + ``Metadata_`` columns).
    config:
        A :class:`morphprofile.config.Config`.
    outdir:
        Directory for figures (created if absent).

    Returns
    -------
    ModelResult
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    mcfg = config.model
    fmt = config.output.figure_format
    dpi = config.output.dpi
    random_state = mcfg.random_state

    feature_cols, _meta_cols = io.split_columns(df, config.input.metadata_columns)

    X = df[feature_cols].copy()  # keep NaN; imputers in the pipelines handle it
    y = df[mcfg.target]
    groups = df[mcfg.group]

    cv = make_group_cv(
        mcfg.cv_folds, n_groups=int(groups.nunique()), random_state=random_state
    )

    metrics: dict = {}
    models: dict = {}
    cv_results: dict = {}
    notes: list[str] = []

    for name in mcfg.models:
        try:
            est = build_estimator(name, mcfg.class_weight, random_state)
        except ImportError as exc:
            metrics[name] = {"skipped": "lightgbm not installed"}
            notes.append(f"{name}: {exc}")
            continue

        cv_out = cross_validate_grouped(X, y, groups, est, cv)
        cv_results[name] = cv_out
        metrics[name] = {
            "balanced_accuracy_mean": cv_out["balanced_accuracy_mean"],
            "balanced_accuracy_std": cv_out["balanced_accuracy_std"],
            "per_fold": cv_out["per_fold"],
        }

        # Fit a final estimator on all data for interpretation / reuse.
        final_est = clone(est)
        final_est.fit(X, y)
        models[name] = final_est

    figures: dict = {}
    cv_predictions = pd.DataFrame(
        columns=["y_true", "y_pred", "fold", "row_index"]
    )

    if cv_results:
        # cv_predictions: first successful model's out-of-fold predictions.
        first_name = next(iter(cv_results))
        first = cv_results[first_name]
        cv_predictions = pd.DataFrame(
            {
                "y_true": first["oof_true"],
                "y_pred": first["oof_pred"],
                "fold": first["oof_fold"],
                "row_index": first["oof_index"],
            }
        )

        # Best model = highest mean balanced accuracy.
        best_name = max(
            cv_results,
            key=lambda n: cv_results[n]["balanced_accuracy_mean"],
        )
        best = cv_results[best_name]
        figures["confusion_matrix"] = plot_confusion(
            best["oof_true"],
            best["oof_pred"],
            best["labels"],
            outdir / f"confusion_matrix.{fmt}",
            dpi=dpi,
        )

        shap_channel_importance = None
        shap_feature_importance = None
        if mcfg.shap and best_name in models:
            try:
                shap_feat = compute_shap(
                    models[best_name],
                    X,
                    feature_cols,
                    best_name,
                    mcfg.max_shap_samples,
                    random_state,
                )
                shap_channels = map_shap_to_channels(shap_feat)
                figures["shap_channels"] = plot_shap_channels(
                    shap_channels, outdir / f"shap_channels.{fmt}", dpi=dpi
                )
                shap_feature_importance = shap_feat.rename_axis("feature").reset_index()
                shap_channel_importance = shap_channels
            except Exception as exc:  # SHAP must never crash training
                notes.append(f"SHAP failed for {best_name}: {exc}")
    else:
        shap_channel_importance = None
        shap_feature_importance = None

    if notes:
        metrics["_notes"] = notes

    return ModelResult(
        metrics=metrics,
        figures=figures,
        shap_channel_importance=shap_channel_importance,
        shap_feature_importance=shap_feature_importance,
        models=models,
        cv_predictions=cv_predictions,
    )


__all__ = [
    "ModelResult",
    "make_group_cv",
    "build_estimator",
    "cross_validate_grouped",
    "plot_confusion",
    "compute_shap",
    "map_shap_to_channels",
    "plot_shap_channels",
    "train_and_evaluate",
]
