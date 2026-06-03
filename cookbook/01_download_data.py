"""Step 1 of the morphprofile cookbook: get a feature table.

This script produces ``cookbook/data/features.parquet`` -- the input every other
cookbook example consumes. It supports two data sources:

PRIMARY (real, requires network + ``s3fs``)
    A *small* per-well profile parquet from the **JUMP Cell Painting
    Consortium** dataset ``cpg0016-jump``, hosted on the public, anonymous
    **Cell Painting Gallery** S3 bucket (AWS Open Data):

        s3://cellpainting-gallery/cpg0016-jump/...

    These objects are real morphological profiles (pycytominer-style, already
    ``Metadata_``-prefixed). The exact object keys evolve over time, so this
    script tries a small list of known-shaped paths and prints a clear,
    actionable error (with a pointer to the AWS CLI listing command) if none
    resolve. On *any* failure it falls back to synthetic data so the cookbook
    always runs.

FALLBACK (synthetic, fully offline)
    ``morphprofile.datasets.make_synthetic_cell_table`` builds a realistic
    per-cell table with a planted batch effect, treatment signal, DMSO
    controls, and deliberate QC problems. The synthetic table reproduces the
    *entire* pipeline offline -- no network, no downloads.

Usage
-----
Synthetic (offline, default-safe)::

    python cookbook/01_download_data.py --synthetic

Real JUMP profile, capped to 5000 rows::

    python cookbook/01_download_data.py --rows 5000

Custom output path::

    python cookbook/01_download_data.py --synthetic --out cookbook/data/features.parquet

The real-vs-synthetic choice is printed prominently to stdout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# ``morphprofile`` is a sibling package; importing it here is light (no heavy
# optional deps are pulled in by ``datasets``).
from morphprofile.datasets import make_synthetic_cell_table


#: Candidate JUMP cpg0016 profile object keys on the public Cell Painting
#: Gallery bucket. These are *examples* of the path shape; the canonical keys
#: evolve, so the script treats this as a best-effort list and falls back to
#: synthetic data if none resolve. Browse the live layout with::
#:
#:     aws s3 ls --no-sign-request s3://cellpainting-gallery/cpg0016-jump/
#:
#: (the ``--no-sign-request`` flag is the CLI equivalent of ``anon=True``).
JUMP_CANDIDATE_KEYS: tuple[str, ...] = (
    # source_4 is one of the JUMP data-generating sites; the
    # ``workspace/profiles`` tree holds per-plate aggregated profiles.
    "cpg0016-jump/source_4/workspace/profiles/2021_08_23_Batch12/"
    "BR00126114/BR00126114.parquet",
    "cpg0016-jump/source_4/workspace/profiles/2021_08_23_Batch12/"
    "BR00126113/BR00126113.parquet",
    "cpg0016-jump/source_13/workspace/profiles/20210906_Run1/"
    "BR00127147/BR00127147.parquet",
)

S3_BUCKET = "cellpainting-gallery"


def _print_banner(source: str, detail: str) -> None:
    """Print a prominent, unmissable note about which data source was used."""
    line = "=" * 72
    print(line)
    print(f"  DATA SOURCE: {source}")
    print(f"  {detail}")
    print(line)


def _ensure_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a real JUMP profile to morphprofile's ``Metadata_`` convention.

    JUMP profiles are already pycytominer-style and carry many ``Metadata_*``
    columns, but the *exact* names morphprofile expects (``Metadata_Plate``,
    ``Metadata_Well``, ``Metadata_Row``, ``Metadata_Column``,
    ``Metadata_Batch``, ``Metadata_Treatment``) may be spelled differently
    (e.g. ``Metadata_Plate_Map_Name``, ``Metadata_well_position``). This
    function maps the common aliases onto the canonical names and synthesizes
    any missing plate-map fields so QC / normalize / model run unchanged.

    The mapping is intentionally forgiving: anything that is already correctly
    named is left alone.
    """
    df = df.copy()

    # Best-effort alias -> canonical mapping. Only applied when the canonical
    # column is not already present.
    alias_map = {
        "Metadata_Plate": (
            "Metadata_Plate",
            "Metadata_plate",
            "Metadata_Plate_Map_Name",
            "Metadata_Assay_Plate_Barcode",
            "Plate",
        ),
        "Metadata_Well": (
            "Metadata_Well",
            "Metadata_well",
            "Metadata_well_position",
            "Metadata_Well_Position",
            "Well",
        ),
        "Metadata_Treatment": (
            "Metadata_Treatment",
            "Metadata_pert_iname",
            "Metadata_broad_sample",
            "Metadata_perturbation",
            "Metadata_InChIKey",
        ),
        "Metadata_Batch": (
            "Metadata_Batch",
            "Metadata_batch",
            "Metadata_Batch_Name",
        ),
    }

    for canonical, aliases in alias_map.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns and alias != canonical:
                df[canonical] = df[alias]
                break

    # Derive Row / Column from a well id like "A01" / "P24" when absent.
    if "Metadata_Well" in df.columns:
        if "Metadata_Row" not in df.columns:
            df["Metadata_Row"] = df["Metadata_Well"].apply(_well_to_row)
        if "Metadata_Column" not in df.columns:
            df["Metadata_Column"] = df["Metadata_Well"].apply(_well_to_col)

    # Final safety net: synthesize anything still missing so the pipeline's
    # default column names always resolve.
    if "Metadata_Plate" not in df.columns:
        df["Metadata_Plate"] = "Plate1"
    if "Metadata_Batch" not in df.columns:
        df["Metadata_Batch"] = "Batch1"
    if "Metadata_Well" not in df.columns:
        df["Metadata_Well"] = [f"W{i:04d}" for i in range(len(df))]
    if "Metadata_Treatment" not in df.columns:
        df["Metadata_Treatment"] = "unknown"
    if "Metadata_Row" not in df.columns:
        df["Metadata_Row"] = 1
    if "Metadata_Column" not in df.columns:
        df["Metadata_Column"] = 1

    return df


def _well_to_row(well: object) -> int:
    """Convert a well id such as ``"A01"`` to a 1-based row index (A->1)."""
    s = str(well).strip()
    if not s or not s[0].isalpha():
        return 1
    return ord(s[0].upper()) - ord("A") + 1


def _well_to_col(well: object) -> int:
    """Convert a well id such as ``"A01"`` to a 1-based column index."""
    s = str(well).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else 1


def load_jump_profile(rows: int | None) -> pd.DataFrame:
    """Read a small JUMP cpg0016 profile from anonymous public S3.

    Uses ``pandas.read_parquet(path, storage_options={"anon": True})`` which
    requires ``s3fs`` (``pip install s3fs``). Tries each candidate key in
    :data:`JUMP_CANDIDATE_KEYS` and returns the first that loads.

    Parameters
    ----------
    rows:
        Optional cap on the number of rows kept (applied after download).

    Returns
    -------
    pandas.DataFrame
        A pycytominer-style profile normalized to morphprofile's
        ``Metadata_`` convention.

    Raises
    ------
    RuntimeError
        If ``s3fs`` is missing or none of the candidate keys resolve. The
        message explains exactly how to discover a valid object key.
    """
    try:
        import s3fs  # noqa: F401  (presence check; pandas uses it under the hood)
    except ImportError as exc:
        raise RuntimeError(
            "Reading from the Cell Painting Gallery requires 's3fs'. Install it "
            "with `pip install s3fs pyarrow` (or `pip install morphprofile[full] "
            "s3fs pyarrow`), then re-run without --synthetic."
        ) from exc

    storage_options = {"anon": True}
    errors: list[str] = []
    for key in JUMP_CANDIDATE_KEYS:
        uri = f"s3://{S3_BUCKET}/{key}"
        try:
            print(f"[jump] trying {uri} ...")
            df = pd.read_parquet(uri, storage_options=storage_options)
        except Exception as exc:  # noqa: BLE001 - any S3/parse error -> try next
            errors.append(f"  {uri}\n      -> {type(exc).__name__}: {exc}")
            continue
        print(f"[jump] loaded {df.shape[0]:,} rows x {df.shape[1]:,} columns")
        df = _ensure_metadata_columns(df)
        if rows is not None and len(df) > rows:
            df = df.head(rows).reset_index(drop=True)
            print(f"[jump] capped to first {rows:,} rows")
        return df

    raise RuntimeError(
        "Could not load any known JUMP cpg0016 profile object. The exact S3 "
        "object keys evolve over time; the keys hard-coded in this script may "
        "have moved.\n\n"
        "Discover a live key by listing the public bucket (no credentials "
        "needed):\n\n"
        "    aws s3 ls --no-sign-request "
        "s3://cellpainting-gallery/cpg0016-jump/\n\n"
        "then drill down to a '.../workspace/profiles/<batch>/<plate>/"
        "<plate>.parquet' object and add it to JUMP_CANDIDATE_KEYS.\n\n"
        "Attempts:\n" + "\n".join(errors)
    )


def build_synthetic(rows: int | None) -> pd.DataFrame:
    """Build the offline synthetic per-cell table, optionally row-capped."""
    df = make_synthetic_cell_table()
    if rows is not None and len(df) > rows:
        df = df.head(rows).reset_index(drop=True)
        print(f"[synthetic] capped to first {rows:,} rows")
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Fetch a Cell Painting feature table for the morphprofile cookbook. "
            "Defaults to the real JUMP cpg0016 profile on public S3, falling "
            "back to synthetic data on any failure."
        )
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force the offline synthetic table (no network access).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        metavar="N",
        help="Cap the table to the first N rows (applied to either source).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="cookbook/data/features.parquet",
        help="Output Parquet path (parents are created). "
        "Default: cookbook/data/features.parquet",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: fetch data and write it to the requested Parquet path."""
    args = parse_args(argv)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        _print_banner(
            "SYNTHETIC (offline)",
            "Generated by morphprofile.datasets.make_synthetic_cell_table().",
        )
        df = build_synthetic(args.rows)
    else:
        try:
            df = load_jump_profile(args.rows)
            _print_banner(
                "REAL JUMP cpg0016 (Cell Painting Gallery, public S3)",
                "Downloaded an anonymous public profile from "
                "s3://cellpainting-gallery/cpg0016-jump/.",
            )
        except RuntimeError as exc:
            print(f"\n[warn] Real data unavailable -> falling back to synthetic.\n{exc}\n",
                  file=sys.stderr)
            _print_banner(
                "SYNTHETIC (offline FALLBACK)",
                "Real JUMP download failed; using "
                "make_synthetic_cell_table() instead.",
            )
            df = build_synthetic(args.rows)

    df.to_parquet(out_path, index=False)
    print(f"\nWrote {len(df):,} rows x {df.shape[1]:,} columns to {out_path}")
    print("Next: python cookbook/02_run_pipeline.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
