"""Tests for :mod:`morphprofile.io`.

These exercise the ingestion / schema / feature-name-parsing *contract* the
rest of the package depends on: loading CSV and Parquet, splitting feature vs.
metadata columns, decoding CellProfiler feature names into structured parts
(including the channel-aliasing edge cases), negative-control masking, format
detection, round-trip writing, and pandera validation.
"""

from __future__ import annotations

import pandas as pd
import pytest

from morphprofile import io
from morphprofile.io import (
    FeatureName,
    detect_format,
    load_features,
    negative_control_mask,
    parse_feature_name,
    parse_feature_names,
    split_columns,
    validate_features,
    write_features,
)


# ---------------------------------------------------------------------------
# load_features
# ---------------------------------------------------------------------------
def test_load_features_csv_matches_synthetic_shape(csv_path, synthetic_df):
    loaded = load_features(csv_path)
    assert loaded.shape == synthetic_df.shape
    assert list(loaded.columns) == list(synthetic_df.columns)


def test_load_features_parquet_matches_synthetic_shape(parquet_path, synthetic_df):
    loaded = load_features(parquet_path)
    assert loaded.shape == synthetic_df.shape
    assert list(loaded.columns) == list(synthetic_df.columns)


def test_load_features_csv_and_parquet_same_shape(csv_path, parquet_path):
    csv_df = load_features(csv_path)
    parquet_df = load_features(parquet_path)
    assert csv_df.shape == parquet_df.shape


def test_load_features_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_features(tmp_path / "does_not_exist.csv")


# ---------------------------------------------------------------------------
# split_columns
# ---------------------------------------------------------------------------
def test_split_columns_counts(synthetic_df):
    feature_cols, meta_cols = split_columns(synthetic_df)
    assert len(feature_cols) == 31
    assert len(meta_cols) == 6


def test_split_columns_metadata_are_metadata_prefixed(synthetic_df):
    _, meta_cols = split_columns(synthetic_df)
    assert all(c.startswith(io.METADATA_PREFIX) for c in meta_cols)
    assert set(meta_cols) == {
        "Metadata_Plate",
        "Metadata_Well",
        "Metadata_Row",
        "Metadata_Column",
        "Metadata_Batch",
        "Metadata_Treatment",
    }


def test_split_columns_features_disjoint_from_metadata(synthetic_df):
    feature_cols, meta_cols = split_columns(synthetic_df)
    assert set(feature_cols).isdisjoint(set(meta_cols))
    # Together they cover every column exactly once.
    assert len(feature_cols) + len(meta_cols) == synthetic_df.shape[1]


def test_split_columns_explicit_metadata_override(synthetic_df):
    # Force Metadata_Row/Metadata_Column to NOT be metadata: with an explicit
    # list, only the listed columns are metadata and everything numeric else is
    # a feature. (Row/Column are numeric so they become features.)
    explicit = ["Metadata_Plate", "Metadata_Well", "Metadata_Batch", "Metadata_Treatment"]
    feature_cols, meta_cols = split_columns(synthetic_df, metadata_columns=explicit)
    assert set(meta_cols) == set(explicit)
    assert "Metadata_Row" in feature_cols
    assert "Metadata_Column" in feature_cols


# ---------------------------------------------------------------------------
# parse_feature_name / parse_feature_names
# ---------------------------------------------------------------------------
def test_parse_feature_name_intensity_dna():
    fn = parse_feature_name("Cells_Intensity_MeanIntensity_DNA")
    assert isinstance(fn, FeatureName)
    assert fn.compartment == "Cells"
    assert fn.family == "Intensity"
    assert fn.channel == "DNA"
    assert fn.measurement == "MeanIntensity"


def test_parse_feature_name_texture_mito_with_scale_suffix():
    fn = parse_feature_name("Cytoplasm_Texture_Contrast_Mito_3_00")
    assert fn.compartment == "Cytoplasm"
    assert fn.family == "Texture"
    assert fn.channel == "Mito"


def test_parse_feature_name_areashape_has_no_channel():
    fn = parse_feature_name("Nuclei_AreaShape_Area")
    assert fn.compartment == "Nuclei"
    assert fn.family == "AreaShape"
    assert fn.channel is None


def test_parse_feature_name_center_not_mapped_to_er():
    # "Center" contains the substring "er" but must NOT match channel ER:
    # channel aliasing is exact on whole tokens.
    fn = parse_feature_name("Cells_Location_Center_X")
    assert fn.compartment == "Cells"
    assert fn.family == "Location"
    assert fn.channel is None


def test_parse_feature_names_dataframe(feature_cols):
    parsed = parse_feature_names(feature_cols)
    assert isinstance(parsed, pd.DataFrame)
    assert list(parsed.columns) == [
        "feature",
        "compartment",
        "family",
        "measurement",
        "channel",
    ]
    assert len(parsed) == len(feature_cols)
    assert list(parsed["feature"]) == list(feature_cols)


# ---------------------------------------------------------------------------
# negative_control_mask
# ---------------------------------------------------------------------------
def test_negative_control_mask_counts_dmso(synthetic_df):
    mask = negative_control_mask(synthetic_df, "Metadata_Treatment", "DMSO")
    assert mask.dtype == bool
    assert mask.sum() > 0
    # Every selected row is in fact DMSO.
    assert (synthetic_df.loc[mask, "Metadata_Treatment"] == "DMSO").all()


def test_negative_control_mask_missing_column_raises(synthetic_df):
    with pytest.raises(KeyError):
        negative_control_mask(synthetic_df, "Metadata_DoesNotExist", "DMSO")


def test_negative_control_mask_absent_value_is_all_false(synthetic_df):
    mask = negative_control_mask(synthetic_df, "Metadata_Treatment", "NoSuchTreatment")
    assert mask.sum() == 0


# ---------------------------------------------------------------------------
# detect_format
# ---------------------------------------------------------------------------
def test_detect_format_csv():
    assert detect_format("table.csv") == "csv"


def test_detect_format_parquet():
    assert detect_format("table.parquet") == "parquet"


def test_detect_format_tsv():
    assert detect_format("table.tsv") == "csv"


def test_detect_format_unknown_suffix_raises():
    with pytest.raises(ValueError):
        detect_format("table.xlsx")


# ---------------------------------------------------------------------------
# write_features round-trip
# ---------------------------------------------------------------------------
def test_write_features_csv_round_trip(tmp_path):
    df = pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1", "P2"],
            "Cells_AreaShape_Area": [1.0, 2.0, 3.0],
        }
    )
    out = write_features(df, tmp_path / "small.csv")
    assert out.exists()
    back = load_features(out)
    assert back.shape == df.shape
    assert list(back.columns) == list(df.columns)
    pd.testing.assert_frame_equal(back, df, check_dtype=False)


def test_write_features_parquet_round_trip(tmp_path):
    df = pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1", "P2"],
            "Cells_AreaShape_Area": [1.0, 2.0, 3.0],
        }
    )
    out = write_features(df, tmp_path / "small.parquet")
    assert out.exists()
    back = load_features(out)
    assert back.shape == df.shape
    assert list(back.columns) == list(df.columns)
    pd.testing.assert_frame_equal(back, df, check_dtype=False)


# ---------------------------------------------------------------------------
# validate_features
# ---------------------------------------------------------------------------
def test_validate_features_passes_on_synthetic(synthetic_df):
    out = validate_features(synthetic_df)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == synthetic_df.shape


def test_validate_features_missing_required_metadata_raises(synthetic_df):
    import pandera.errors as pa_errors

    feature_cols, meta_cols = split_columns(synthetic_df)
    # Declare a metadata column that is required but absent from the table.
    missing = "Metadata_NotPresent"
    with pytest.raises((pa_errors.SchemaErrors, pa_errors.SchemaError)):
        validate_features(
            synthetic_df,
            feature_columns=feature_cols,
            metadata_columns=list(meta_cols) + [missing],
            required_metadata=[missing],
        )
