#!/usr/bin/env python
"""Generate the demo feature table referenced by ``examples/example_config.yaml``.

This writes a synthetic per-cell Cell Painting feature table to
``examples/data/synthetic_features.parquet`` (by default) so the example config
can be run end-to-end offline::

    python examples/make_example_data.py
    morphprofile run examples/example_config.yaml

The data is produced by :func:`morphprofile.datasets.make_synthetic_cell_table`,
which plants a known batch/plate effect (to remove) and treatment signal (to
keep), plus deliberate QC problems. It is fully deterministic given ``--seed``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from morphprofile.datasets import make_synthetic_cell_table
from morphprofile.io import write_features

#: Default output path; matches ``input.path`` in ``examples/example_config.yaml``.
DEFAULT_OUT = "examples/data/synthetic_features.parquet"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the synthetic Cell Painting demo feature table used by "
            "examples/example_config.yaml."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(DEFAULT_OUT),
        help=f"Output path (CSV or Parquet, inferred by suffix). Default: {DEFAULT_OUT}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility. Default: 0",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Build the synthetic table and write it to ``args.out``."""
    args = parse_args(argv)
    out: Path = args.out
    # ``write_features`` already creates parents, but do it explicitly so the
    # intent is clear and a missing directory never surprises the caller.
    out.parent.mkdir(parents=True, exist_ok=True)

    df = make_synthetic_cell_table(seed=args.seed)
    written = write_features(df, out)
    print(f"Wrote {len(df)} cells x {df.shape[1]} columns to {written}")
    return written


if __name__ == "__main__":
    main()
