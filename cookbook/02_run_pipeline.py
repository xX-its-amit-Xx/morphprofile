"""Step 2 of the morphprofile cookbook: run the whole pipeline, explicitly.

This script is the educational, fully-narrated counterpart to ``morphprofile
run``. Instead of hiding the steps behind one command it calls each public
entrypoint in order and *prints what it sees*, so you can watch a Cell Painting
analysis unfold:

1.  ``io.validate_features``     -- fail fast on a malformed table.
2.  ``qc.run_qc``                -- flag bad features; show plate counts + edge bias.
3.  ``embed.run_embedding(tag="raw")``
                                 -- PCA + UMAP colored by treatment vs batch
                                    *before* correction (expect batch structure).
4.  ``normalize.normalize_table``-- robust, control-anchored, per-plate correction.
5.  ``embed.run_embedding(tag="normalized")``
                                 -- the same embedding *after* correction
                                    (batch structure should be gone, treatment
                                    structure should emerge).
6.  ``model.train_and_evaluate`` -- group-aware (plate-disjoint) CV, confusion
                                    matrix, and SHAP importances mapped to
                                    morphology channels.

All figures land in ``config.output.dir`` (``cookbook/outputs`` by default) and
the key metrics are printed.

Usage
-----
::

    python cookbook/02_run_pipeline.py
    python cookbook/02_run_pipeline.py --synthetic        # force offline data
    python cookbook/02_run_pipeline.py --config cookbook/config.yaml

If the configured input table is missing, the script builds the synthetic table
on the fly so it always runs offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from morphprofile import config as mp_config
from morphprofile import embed, io, model, normalize, qc
from morphprofile.datasets import make_synthetic_cell_table


def _rule(title: str) -> None:
    """Print a labeled section divider."""
    print("\n" + "-" * 72)
    print(title)
    print("-" * 72)


def _load_table(cfg, force_synthetic: bool) -> pd.DataFrame:
    """Load the configured table, or synthesize one if missing / forced."""
    path = Path(cfg.input.path)
    if force_synthetic or not path.exists():
        reason = "--synthetic requested" if force_synthetic else f"{path} not found"
        print(f"[data] {reason}; building synthetic table offline.")
        df = make_synthetic_cell_table()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        print(f"[data] wrote synthetic table to {path}")
        return df
    print(f"[data] loading {path}")
    return io.load_features(path, cfg.input.format)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the morphprofile pipeline step-by-step, with narration."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="cookbook/config.yaml",
        help="Path to the cookbook config YAML (default: cookbook/config.yaml).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Ignore the configured input and use synthetic data.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the full narrated pipeline."""
    args = parse_args(argv)

    cfg = mp_config.load_config(args.config)
    outdir = Path(cfg.output.dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = _load_table(cfg, args.synthetic)
    feature_cols, meta_cols = io.split_columns(df, cfg.input.metadata_columns)
    print(
        f"[data] {len(df):,} cells | {len(feature_cols)} feature cols "
        f"| {len(meta_cols)} metadata cols"
    )

    # ------------------------------------------------------------------ #
    # 1. Validate the schema. Raises a readable pandera error on failure.
    # ------------------------------------------------------------------ #
    _rule("1. Schema validation (io.validate_features)")
    io.validate_features(
        df,
        feature_columns=feature_cols,
        metadata_columns=meta_cols,
        required_metadata=[cfg.input.plate_column, cfg.input.treatment_column],
    )
    print("Schema OK: feature columns numeric; required metadata present.")

    # ------------------------------------------------------------------ #
    # 2. Quality control.
    # ------------------------------------------------------------------ #
    _rule("2. Quality control (qc.run_qc)")
    qc_result = qc.run_qc(df, cfg)
    print("Summary:", qc_result.summary)
    print(f"\nFlagged features ({len(qc_result.flagged_features)}):")
    for name in qc_result.flagged_features:
        row = qc_result.feature_table.loc[name]
        reasons = [
            r
            for r, on in (
                ("low_variance", row["low_variance"]),
                ("high_nan", row["high_nan"]),
                ("position_correlated", row["position_correlated"]),
            )
            if bool(on)
        ]
        print(f"  - {name}: {', '.join(reasons)}")

    print("\nPer-plate cell counts:")
    print(qc_result.plate_counts.to_string())

    print("\nEdge-well bias (|mean_edge - mean_interior| / pooled_std, median):")
    if not qc_result.edge_bias.empty:
        print(
            qc_result.edge_bias[
                ["n_edge_wells", "n_interior_wells", "median_abs_std_mean_diff"]
            ].to_string()
        )

    # apply_qc honors config.qc.drop_flagged (False here => nothing dropped).
    df_qc, feature_cols = qc.apply_qc(df, cfg, qc_result)
    print(f"\nAfter apply_qc: {len(feature_cols)} feature cols "
          f"(drop_flagged={cfg.qc.drop_flagged}).")

    # ------------------------------------------------------------------ #
    # 3. Embedding BEFORE correction. Expect points to separate by BATCH.
    # ------------------------------------------------------------------ #
    _rule("3. Embedding BEFORE correction (embed.run_embedding tag='raw')")
    embed_raw = embed.run_embedding(df_qc, cfg, outdir, tag="raw")
    print("Figures:", {k: str(v) for k, v in embed_raw.figures.items()})
    if embed_raw.explained_variance is not None:
        ev = embed_raw.explained_variance[:3]
        print("PC explained-variance ratio (first 3):", [round(float(x), 3) for x in ev])
    for note in embed_raw.notes:
        print("note:", note)
    print(
        "Interpretation: with the per-plate/per-batch nuisance shift still in "
        "place, the 'colored by batch' panel shows clear batch separation."
    )

    # ------------------------------------------------------------------ #
    # 4. Normalize (robust, control-anchored, per-plate) + feature select.
    # ------------------------------------------------------------------ #
    _rule("4. Normalization (normalize.normalize_table)")
    norm = normalize.normalize_table(df_qc, cfg)
    print("Steps applied:", norm.steps)
    print(f"Surviving feature cols: {len(norm.feature_cols)} "
          f"(from {len(feature_cols)} before selection).")
    df_norm = norm.data

    # ------------------------------------------------------------------ #
    # 5. Embedding AFTER correction. Batch structure should be gone;
    #    treatment structure should emerge.
    # ------------------------------------------------------------------ #
    _rule("5. Embedding AFTER correction (embed.run_embedding tag='normalized')")
    embed_norm = embed.run_embedding(df_norm, cfg, outdir, tag="normalized")
    print("Figures:", {k: str(v) for k, v in embed_norm.figures.items()})
    print(
        "Interpretation: after control-anchored per-plate MAD normalization the "
        "shared batch shift is removed -- the 'colored by batch' panel should "
        "now look mixed, while 'colored by treatment' shows biological clusters."
    )

    # ------------------------------------------------------------------ #
    # 6. Group-aware classification + interpretation.
    # ------------------------------------------------------------------ #
    _rule("6. Group-aware classification (model.train_and_evaluate)")
    model_result = model.train_and_evaluate(df_norm, cfg, outdir)
    for name, m in model_result.metrics.items():
        if name == "_notes":
            for note in m:
                print("note:", note)
            continue
        if "skipped" in m:
            print(f"  {name}: skipped ({m['skipped']})")
        else:
            print(
                f"  {name}: balanced_accuracy = "
                f"{m['balanced_accuracy_mean']:.3f} +/- "
                f"{m['balanced_accuracy_std']:.3f} "
                f"(plate-disjoint {cfg.model.cv_folds}-fold CV)"
            )
    print("Figures:", {k: str(v) for k, v in model_result.figures.items()})

    if model_result.shap_channel_importance is not None:
        chan = model_result.shap_channel_importance
        chan = chan[chan["grouping"] == "channel"].head(6)
        print("\nTop SHAP importance by morphology channel:")
        print(chan[["group", "importance", "n_features"]].to_string(index=False))

    _rule("Done")
    print(f"All figures written under: {outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
