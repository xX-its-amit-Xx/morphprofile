"""Command-line interface for the morphprofile pipeline.

A thin :mod:`typer` wrapper around the library entrypoints. Each command loads
and validates a YAML config (via :func:`_load`), then dispatches to the matching
orchestration function in :mod:`morphprofile.qc`, ``normalize``, ``embed``,
``model`` or ``report``. Heavy/optional dependencies (umap, shap, lightgbm,
pycytominer) stay lazy: importing this module — and running ``qc`` / ``normalize``
/ ``make-example-data`` — never pulls them in.

Examples
--------
::

    morphprofile make-example-data examples/data/synthetic_features.parquet
    morphprofile qc config.yaml
    morphprofile normalize config.yaml --outdir outputs
    morphprofile embed config.yaml
    morphprofile train config.yaml
    morphprofile report config.yaml
    morphprofile run config.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from . import embed as _embed
from . import io
from . import model as _model
from . import normalize as _normalize
from . import qc as _qc
from . import report as _report
from .config import Config, load_config

app = typer.Typer(
    add_completion=False,
    help="morphprofile - reproducible Cell Painting morphological profiling pipeline.",
)


def _load(config_path: Path) -> tuple[Config, "object"]:
    """Load + validate a config and its feature table.

    Returns ``(config, dataframe)``. On a missing config file or a pydantic
    validation error, prints a clean message and raises ``typer.Exit(1)``.
    """
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        typer.echo(f"Error: config file not found: {config_path}", err=True)
        raise typer.Exit(1)
    except Exception as exc:  # pydantic ValidationError + any parse error
        typer.echo(f"Error: invalid config {config_path}: {exc}", err=True)
        raise typer.Exit(1)

    try:
        df = io.load_features(config.input.path, config.input.format)
    except FileNotFoundError:
        typer.echo(
            f"Error: feature table not found: {config.input.path}", err=True
        )
        raise typer.Exit(1)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Error: failed to load {config.input.path}: {exc}", err=True)
        raise typer.Exit(1)

    # Validation issues are a warning, not a hard error.
    try:
        io.validate_features(df)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Warning: schema validation reported issues: {exc}", err=True)

    return config, df


def _resolve_outdir(config: Config, outdir: Optional[Path]) -> Path:
    """Resolve the effective output directory and create it."""
    out = Path(outdir) if outdir is not None else Path(config.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


_CONFIG_ARG = typer.Argument(..., help="Path to the YAML pipeline config.")
_OUTDIR_OPT = typer.Option(
    None, "--outdir", help="Output directory (overrides config.output.dir)."
)


@app.command()
def qc(
    config: Path = _CONFIG_ARG,
    outdir: Optional[Path] = _OUTDIR_OPT,
) -> None:
    """Run quality control and write per-feature flags + plate counts."""
    cfg, df = _load(config)
    out = _resolve_outdir(cfg, outdir)

    result = _qc.run_qc(df, cfg)

    feat_path = out / "qc_features.csv"
    plate_path = out / "plate_counts.csv"
    result.feature_table.to_csv(feat_path)
    result.plate_counts.to_csv(plate_path)

    summary = result.summary
    typer.echo("QC summary:")
    for key in (
        "n_features",
        "n_flagged",
        "n_low_variance",
        "n_high_nan",
        "n_position_correlated",
        "n_plates",
        "total_cells",
    ):
        if key in summary:
            typer.echo(f"  {key}: {summary[key]}")
    typer.echo(f"Wrote {feat_path}")
    typer.echo(f"Wrote {plate_path}")


@app.command()
def normalize(
    config: Path = _CONFIG_ARG,
    outdir: Optional[Path] = _OUTDIR_OPT,
) -> None:
    """Normalize (batch-correct) + feature-select; write normalized.parquet."""
    cfg, df = _load(config)
    out = _resolve_outdir(cfg, outdir)

    result = _normalize.normalize_table(df, cfg)

    norm_path = out / "normalized.parquet"
    io.write_features(result.data, norm_path, format="parquet")

    typer.echo("Normalization steps:")
    for step in result.steps:
        typer.echo(f"  - {step}")
    typer.echo(f"Final feature count: {len(result.feature_cols)}")
    typer.echo(f"Wrote {norm_path}")


@app.command()
def embed(
    config: Path = _CONFIG_ARG,
    outdir: Optional[Path] = _OUTDIR_OPT,
    no_normalize: bool = typer.Option(
        False,
        "--no-normalize",
        help="Embed the raw table instead of normalizing first.",
    ),
) -> None:
    """Embed (PCA + UMAP) and write colored scatter figures."""
    cfg, df = _load(config)
    out = _resolve_outdir(cfg, outdir)

    if no_normalize:
        frame = df
    else:
        frame = _normalize.normalize_table(df, cfg).data

    result = _embed.run_embedding(frame, cfg, out, tag="normalized")

    typer.echo("Embedding figures:")
    for tag, path in result.figures.items():
        typer.echo(f"  {tag}: {path}")
    for note in result.notes:
        typer.echo(f"  note: {note}")


@app.command()
def train(
    config: Path = _CONFIG_ARG,
    outdir: Optional[Path] = _OUTDIR_OPT,
) -> None:
    """Normalize then train group-aware treatment classifiers."""
    cfg, df = _load(config)
    out = _resolve_outdir(cfg, outdir)

    norm = _normalize.normalize_table(df, cfg)
    result = _model.train_and_evaluate(norm.data, cfg, out)

    typer.echo("Balanced accuracy (group-aware CV):")
    for name, m in result.metrics.items():
        if name == "_notes" or not isinstance(m, dict):
            continue
        if "skipped" in m:
            typer.echo(f"  {name}: skipped ({m['skipped']})")
        elif "balanced_accuracy_mean" in m:
            mean = m["balanced_accuracy_mean"]
            std = m.get("balanced_accuracy_std", float("nan"))
            typer.echo(f"  {name}: {mean:.3f} +/- {std:.3f}")
    typer.echo("Figures:")
    for tag, path in result.figures.items():
        typer.echo(f"  {tag}: {path}")


@app.command()
def report(
    config: Path = _CONFIG_ARG,
    outdir: Optional[Path] = _OUTDIR_OPT,
) -> None:
    """Run the full pipeline and write an HTML/Markdown report."""
    cfg, _df = _load(config)
    out = _resolve_outdir(cfg, outdir)

    report_path = _report.generate_report(cfg, out)
    typer.echo(f"Wrote report: {report_path}")


@app.command()
def run(
    config: Path = _CONFIG_ARG,
    outdir: Optional[Path] = _OUTDIR_OPT,
) -> None:
    """Run the full pipeline end-to-end (alias for ``report``)."""
    cfg, _df = _load(config)
    out = _resolve_outdir(cfg, outdir)

    report_path = _report.generate_report(cfg, out)
    typer.echo(f"Pipeline complete. Report: {report_path}")


@app.command(name="make-example-data")
def make_example_data(
    out: Path = typer.Argument(
        Path("examples/data/synthetic_features.parquet"),
        help="Destination parquet path for the demo feature table.",
    ),
    plates: int = typer.Option(3, "--plates", help="Number of plates."),
    rows_per_well: int = typer.Option(
        20, "--rows-per-well", help="Cells per well."
    ),
    seed: int = typer.Option(0, "--seed", help="RNG seed."),
) -> None:
    """Generate a synthetic demo Cell Painting feature table."""
    from .datasets import make_synthetic_cell_table

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = make_synthetic_cell_table(
        n_plates=plates, cells_per_well=rows_per_well, seed=seed
    )
    written = io.write_features(df, out)
    typer.echo(f"Wrote {df.shape[0]} cells x {df.shape[1]} columns to {written}")


__all__ = ["app"]
