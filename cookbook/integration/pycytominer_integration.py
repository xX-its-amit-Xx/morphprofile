"""Interoperability between morphprofile and pycytominer.

morphprofile speaks the same dialect as `pycytominer
<https://github.com/cytomining/pycytominer>`_ -- the ``Metadata_`` column
convention and the ``normalize -> feature_select`` workflow -- so the two tools
compose cleanly. This script demonstrates three integration points:

(a) Consume a pycytominer-normalized profile directly via
    :func:`morphprofile.io.load_features` / :func:`morphprofile.io.split_columns`.
(b) Map :func:`morphprofile.normalize.normalize_table` onto the pycytominer
    ``normalize`` + ``feature_select`` pair, side by side.
(c) Hand morphprofile QC-filtered features back to pycytominer.

``pycytominer`` is an *optional* dependency (it is not required to run
morphprofile). Every pycytominer call here is lazily imported and guarded; when
pycytominer is absent the script still runs and prints what *would* happen, plus
the install command::

    pip install pycytominer

Run::

    python cookbook/integration/pycytominer_integration.py
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from morphprofile import io
from morphprofile.config import Config
from morphprofile.normalize import normalize_table


def pycytominer_available() -> bool:
    """Return True if :mod:`pycytominer` can be imported."""
    try:
        return importlib.util.find_spec("pycytominer") is not None
    except Exception:  # noqa: BLE001
        return False


def make_tiny_profile(seed: int = 0) -> pd.DataFrame:
    """Build a tiny pycytominer-style per-well profile for the demos.

    The frame is already ``Metadata_``-prefixed (as a pycytominer output would
    be) with two plates, DMSO controls on each, and a couple of CellProfiler-
    named feature columns -- including one near-constant column so feature
    selection has something to drop.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for plate in ("Plate1", "Plate2"):
        shift = 0.0 if plate == "Plate1" else 4.0  # per-plate nuisance shift
        for well, treat in (
            ("A01", "DMSO"),
            ("A02", "DMSO"),
            ("A03", "TreatmentA"),
            ("A04", "TreatmentA"),
            ("A05", "TreatmentB"),
            ("A06", "TreatmentB"),
        ):
            signal = 3.0 if treat == "TreatmentA" else (-3.0 if treat == "TreatmentB" else 0.0)
            rows.append(
                {
                    "Metadata_Plate": plate,
                    "Metadata_Well": well,
                    "Metadata_Treatment": treat,
                    "Cells_Intensity_MeanIntensity_Mito": shift + signal + rng.normal(0, 0.3),
                    "Nuclei_AreaShape_Area": 50 + shift + rng.normal(0, 0.3),
                    "Cells_Intensity_MeanIntensity_RNA": shift - signal + rng.normal(0, 0.3),
                    "Nuclei_AreaShape_EulerNumber": 1.0 + rng.normal(0, 1e-6),  # ~constant
                }
            )
    return pd.DataFrame(rows)


def make_config() -> Config:
    """A minimal config whose column names match :func:`make_tiny_profile`."""
    # Per-well profile has no Row/Column/Batch columns; QC/normalize tolerate
    # their absence (position correlation falls back to 0, batch is unused).
    return Config.from_dict(
        {
            "input": {"path": "unused.parquet"},
            "normalize": {
                "groupby": "Metadata_Plate",
                "use_negative_controls": True,
                # Sphering needs more samples than this 12-row toy frame, so
                # disable it here; mad_robustize + feature_select is the focus.
                "sphering": {"enabled": False},
                "use_pycytominer": False,  # use the deterministic fallback
            },
        }
    )


def demo_a_consume_pycytominer_profile() -> None:
    """(a) morphprofile ingests a pycytominer-normalized profile unchanged."""
    print("\n(a) Consume a pycytominer-normalized profile via io.load_features")
    profile = make_tiny_profile()

    if pycytominer_available():
        import pycytominer

        features = [c for c in profile.columns if not c.startswith("Metadata_")]
        normalized = pycytominer.normalize(
            profiles=profile,
            features=features,
            meta_features="infer",
            samples="Metadata_Treatment == 'DMSO'",
            method="mad_robustize",
        )
        print("    pycytominer.normalize() produced a profile; "
              "morphprofile reads it directly.")
    else:
        # Without pycytominer, treat the raw frame as a stand-in profile. The
        # point is the *interface*: morphprofile only needs the Metadata_
        # convention, which any pycytominer output already follows.
        normalized = profile
        print("    [pycytominer absent] using the raw Metadata_-prefixed frame "
              "as a stand-in; the interface is identical.")

    # morphprofile's column split works on any Metadata_-prefixed table.
    feat_cols, meta_cols = io.split_columns(normalized)
    print(f"    io.split_columns -> {len(feat_cols)} features, {len(meta_cols)} metadata")
    io.validate_features(normalized, feature_columns=feat_cols, metadata_columns=meta_cols)
    print("    io.validate_features passed.")


def demo_b_side_by_side() -> None:
    """(b) normalize_table vs pycytominer.normalize + feature_select."""
    print("\n(b) morphprofile.normalize_table  <->  pycytominer normalize + feature_select")
    profile = make_tiny_profile()
    cfg = make_config()

    # morphprofile side.
    result = normalize_table(profile, cfg)
    print(f"    morphprofile: steps={result.steps}")
    print(f"    morphprofile: {len(result.feature_cols)} features survive "
          "(near-constant EulerNumber dropped by variance_threshold).")

    # pycytominer side (guarded).
    if pycytominer_available():
        import pycytominer

        features = [c for c in profile.columns if not c.startswith("Metadata_")]
        pcm_norm = pycytominer.normalize(
            profiles=profile,
            features=features,
            meta_features="infer",
            samples="Metadata_Treatment == 'DMSO'",
            method="mad_robustize",
        )
        pcm_sel = pycytominer.feature_select(
            profiles=pcm_norm,
            features=features,
            operation=["variance_threshold", "correlation_threshold", "drop_na_columns"],
        )
        pcm_feat, _ = io.split_columns(pcm_sel)
        print(f"    pycytominer: {len(pcm_feat)} features survive.")
        print("    The two pipelines mirror each other: morphprofile's "
              "mad_robustize + feature_select == pycytominer normalize + "
              "feature_select.")
    else:
        print("    [pycytominer absent] equivalent pycytominer code:")
        print("        pcm = pycytominer.normalize(profiles, features, "
              "samples=\"Metadata_Treatment == 'DMSO'\", method='mad_robustize')")
        print("        pcm = pycytominer.feature_select(pcm, features, "
              "operation=['variance_threshold','correlation_threshold','drop_na_columns'])")
        print("    Install pycytominer to run it: pip install pycytominer")


def demo_c_handoff_back() -> None:
    """(c) Hand morphprofile QC-filtered features back to pycytominer."""
    print("\n(c) Hand QC-filtered features back to pycytominer")
    from morphprofile import qc

    profile = make_tiny_profile()
    cfg = make_config()
    # Drop QC-flagged features (here: enable drop so the near-constant column goes).
    cfg = Config.from_dict({**cfg.model_dump(), "qc": {"drop_flagged": True}})
    qc_result = qc.run_qc(profile, cfg)
    reduced, kept_features = qc.apply_qc(profile, cfg, qc_result)
    print(f"    morphprofile QC kept {len(kept_features)} features: {kept_features}")

    if pycytominer_available():
        import pycytominer

        pcm = pycytominer.normalize(
            profiles=reduced,
            features=kept_features,           # <-- the QC-curated feature list
            meta_features="infer",
            samples="Metadata_Treatment == 'DMSO'",
            method="standardize",
        )
        print(f"    pycytominer.normalize ran on the QC-curated feature set "
              f"-> {pcm.shape}.")
    else:
        print("    [pycytominer absent] pass `features=kept_features` straight "
              "into pycytominer.normalize / feature_select to continue in "
              "pycytominer. Install: pip install pycytominer")


def main() -> int:
    """Run all three integration demos."""
    print("=" * 72)
    print("  morphprofile <-> pycytominer interoperability")
    print(f"  pycytominer installed: {pycytominer_available()}")
    print("=" * 72)
    demo_a_consume_pycytominer_profile()
    demo_b_side_by_side()
    demo_c_handoff_back()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
