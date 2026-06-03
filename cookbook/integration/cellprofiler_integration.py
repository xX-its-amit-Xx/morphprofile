"""Ingest raw CellProfiler per-object output into morphprofile.

CellProfiler typically exports one CSV per object type plus an image-level CSV,
all keyed by ``ImageNumber`` (and ``ObjectNumber`` within an image):

    Cells.csv    -- one row per cell  (ImageNumber, ObjectNumber, Cells_* features)
    Nuclei.csv   -- one row per nucleus(ImageNumber, ObjectNumber, Nuclei_* features)
    Image.csv    -- one row per image (ImageNumber, plate/well metadata)

morphprofile expects a *single* per-object feature table with ``Metadata_``
columns. This script shows the standard reshaping, with no real CellProfiler
required: it builds tiny synthetic CellProfiler-style CSVs, then

1. merges the per-object tables on ``(ImageNumber, ObjectNumber)``,
2. joins the per-image metadata on ``ImageNumber``,
3. renames the plate/well fields to the ``Metadata_`` convention,
4. feeds the result into :func:`morphprofile.io.split_columns` /
   :func:`morphprofile.io.validate_features`, and
5. runs :func:`morphprofile.qc.run_qc`.

Run::

    python cookbook/integration/cellprofiler_integration.py
    python cookbook/integration/cellprofiler_integration.py --workdir /tmp/cp_demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from morphprofile import io, qc
from morphprofile.config import Config


def write_synthetic_cellprofiler_csvs(workdir: Path, seed: int = 0) -> dict[str, Path]:
    """Write tiny CellProfiler-style ``Cells.csv``/``Nuclei.csv``/``Image.csv``.

    The Image table carries the plate/well metadata (one row per image); the
    object tables carry features keyed by ``(ImageNumber, ObjectNumber)``.
    Returns the paths of the three written CSVs.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Two plates x two wells x two images per well = 8 images; 5 objects each.
    image_rows = []
    cells_rows = []
    nuclei_rows = []
    image_number = 0
    objects_per_image = 5

    layout = [
        ("Plate1", "A01", "DMSO", 1, 1),
        ("Plate1", "A02", "TreatmentA", 1, 2),
        ("Plate2", "A01", "DMSO", 1, 1),
        ("Plate2", "A02", "TreatmentA", 1, 2),
    ]
    for plate, well, treatment, row, col in layout:
        for _img_in_well in range(2):
            image_number += 1
            plate_shift = 0.0 if plate == "Plate1" else 5.0  # nuisance batch shift
            signal = 3.0 if treatment == "TreatmentA" else 0.0
            image_rows.append(
                {
                    "ImageNumber": image_number,
                    "Image_Metadata_Plate": plate,
                    "Image_Metadata_Well": well,
                    "Image_Metadata_Row": row,
                    "Image_Metadata_Column": col,
                    "Image_Metadata_Treatment": treatment,
                    "Image_Count_Cells": objects_per_image,
                }
            )
            for obj in range(1, objects_per_image + 1):
                cells_rows.append(
                    {
                        "ImageNumber": image_number,
                        "ObjectNumber": obj,
                        "Cells_AreaShape_Area": 120 + plate_shift + rng.normal(0, 2),
                        "Cells_Intensity_MeanIntensity_Mito":
                            plate_shift + signal + rng.normal(0, 0.3),
                        "Cells_Intensity_MeanIntensity_RNA":
                            plate_shift - signal + rng.normal(0, 0.3),
                    }
                )
                nuclei_rows.append(
                    {
                        "ImageNumber": image_number,
                        "ObjectNumber": obj,
                        "Nuclei_AreaShape_Area": 40 + plate_shift + rng.normal(0, 1),
                        "Nuclei_Intensity_MeanIntensity_DNA":
                            plate_shift + rng.normal(0, 0.3),
                    }
                )

    paths = {
        "image": workdir / "Image.csv",
        "cells": workdir / "Cells.csv",
        "nuclei": workdir / "Nuclei.csv",
    }
    pd.DataFrame(image_rows).to_csv(paths["image"], index=False)
    pd.DataFrame(cells_rows).to_csv(paths["cells"], index=False)
    pd.DataFrame(nuclei_rows).to_csv(paths["nuclei"], index=False)
    return paths


def merge_cellprofiler_tables(paths: dict[str, Path]) -> pd.DataFrame:
    """Merge CellProfiler per-object CSVs into one morphprofile-ready table.

    Steps: load the three CSVs; inner-merge ``Cells`` and ``Nuclei`` on
    ``(ImageNumber, ObjectNumber)``; left-join the per-image metadata on
    ``ImageNumber``; rename ``Image_Metadata_<X>`` -> ``Metadata_<X>``.

    Returns
    -------
    pandas.DataFrame
        One row per cell, with ``Metadata_`` columns and CellProfiler feature
        columns.
    """
    cells = pd.read_csv(paths["cells"])
    nuclei = pd.read_csv(paths["nuclei"])
    image = pd.read_csv(paths["image"])

    # 1. Merge per-object tables on the (image, object) key.
    objects = cells.merge(
        nuclei, on=["ImageNumber", "ObjectNumber"], how="inner", validate="one_to_one"
    )

    # 2. Join image-level metadata on ImageNumber.
    merged = objects.merge(image, on="ImageNumber", how="left")

    # 3. Rename Image_Metadata_<X> -> Metadata_<X> (pycytominer convention).
    rename = {
        c: "Metadata_" + c[len("Image_Metadata_"):]
        for c in merged.columns
        if c.startswith("Image_Metadata_")
    }
    merged = merged.rename(columns=rename)

    # The CellProfiler bookkeeping ids are metadata, not features. Prefix them so
    # io.split_columns treats them as metadata rather than numeric features.
    merged = merged.rename(
        columns={
            "ImageNumber": "Metadata_ImageNumber",
            "ObjectNumber": "Metadata_ObjectNumber",
        }
    )
    # Image_Count_Cells is a per-image QC count, not a per-cell feature.
    if "Image_Count_Cells" in merged.columns:
        merged = merged.rename(columns={"Image_Count_Cells": "Metadata_Count_Cells"})

    return merged


def make_config() -> Config:
    """Minimal config whose column names match the merged CellProfiler table."""
    return Config.from_dict(
        {
            "input": {
                "path": "unused.parquet",
                # ImageNumber/ObjectNumber are numeric but we prefixed them
                # Metadata_, so prefix auto-detection treats them as metadata.
                "negative_control": {"column": "Metadata_Treatment", "value": "DMSO"},
            }
        }
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Ingest synthetic CellProfiler per-object CSVs into morphprofile."
    )
    parser.add_argument(
        "--workdir",
        type=str,
        default="cookbook/data/cellprofiler_demo",
        help="Directory to write the synthetic CSVs into "
        "(default: cookbook/data/cellprofiler_demo).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build synthetic CellProfiler CSVs, merge them, and run morphprofile QC."""
    args = parse_args(argv)
    workdir = Path(args.workdir)

    print("=" * 72)
    print("  Ingest raw CellProfiler per-object output into morphprofile")
    print("=" * 72)

    paths = write_synthetic_cellprofiler_csvs(workdir)
    print(f"Wrote synthetic CSVs to {workdir}:")
    for name, p in paths.items():
        print(f"  {name:>7}: {p}")

    merged = merge_cellprofiler_tables(paths)
    print(f"\nMerged per-cell table: {merged.shape[0]} cells x {merged.shape[1]} columns")

    cfg = make_config()
    feature_cols, meta_cols = io.split_columns(merged, cfg.input.metadata_columns)
    print(f"io.split_columns -> {len(feature_cols)} features, {len(meta_cols)} metadata")
    print("  features:", feature_cols)
    print("  metadata:", meta_cols)

    io.validate_features(merged, feature_columns=feature_cols, metadata_columns=meta_cols)
    print("io.validate_features passed.")

    qc_result = qc.run_qc(merged, cfg)
    print("\nQC summary:", qc_result.summary)
    print("Per-plate cell counts:")
    print(qc_result.plate_counts.to_string())

    print("\nThe merged table is now a standard morphprofile input: write it with "
          "io.write_features(merged, 'features.parquet') and run the cookbook "
          "pipeline (cookbook/02_run_pipeline.py).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
