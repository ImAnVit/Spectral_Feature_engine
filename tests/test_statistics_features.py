"""
Test script for the spectral statistics feature extraction module.

Verifies that:
    1. An example spectrum can be loaded.
    2. All expected feature columns are generated.
    3. No NaN values are present in the generated features.
    4. The output columns exist in the feature table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the project root is on the path so `src` is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.spectral_statistics_features import (  # noqa: E402
    ALL_FEATURE_COLUMNS,
    FEATURE_QUALITY_FLAG,
    MINERAL_NAME_COLUMN,
    SOURCE_LIBRARY_COLUMN,
    SPECTRUM_ID_COLUMN,
    calculate_statistics_features,
    find_spectrum_files,
    load_metadata,
    load_spectrum,
    process_all_spectra,
    quality_check,
)


def test_load_metadata() -> None:
    """Verify the metadata CSV loads successfully."""
    metadata = load_metadata()
    assert isinstance(metadata, pd.DataFrame)
    assert not metadata.empty
    assert "spectrum_id" in metadata.columns
    assert "mineral_name" in metadata.columns
    print(f"[PASS] Metadata loaded: {len(metadata)} rows")


def test_find_spectrum_files() -> None:
    """Verify spectrum files are found."""
    files = find_spectrum_files()
    assert isinstance(files, list)
    assert len(files) > 0
    print(f"[PASS] Found {len(files)} spectrum files")


def test_load_example_spectrum() -> None:
    """Verify a single spectrum can be loaded and has valid data."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, spectrum_id = load_spectrum(files[0])
    assert len(wavelength) > 0
    assert len(reflectance) > 0
    assert len(wavelength) == len(reflectance)
    assert np.all(np.isfinite(reflectance)), "Reflectance contains NaN/Inf"
    print(f"[PASS] Loaded spectrum '{spectrum_id}' with {len(wavelength)} points")


def test_features_generated() -> None:
    """Verify all feature columns are generated for an example spectrum."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    features = calculate_statistics_features(wavelength, reflectance)

    # Verify all expected feature columns are present
    missing = [col for col in ALL_FEATURE_COLUMNS if col not in features]
    assert not missing, f"Missing feature columns: {missing}"
    print(f"[PASS] All {len(ALL_FEATURE_COLUMNS)} feature columns generated")


def test_no_nan_in_features() -> None:
    """Verify no NaN values in generated features for a good spectrum."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    features = calculate_statistics_features(wavelength, reflectance)

    nan_cols = [k for k, v in features.items() if pd.isna(v)]
    assert not nan_cols, f"NaN values found in features: {nan_cols}"
    print("[PASS] No NaN values in generated features")


def test_quality_check() -> None:
    """Verify quality check returns a valid flag."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    flag, issues = quality_check(wavelength, reflectance)
    assert flag in {"GOOD", "WARNING", "FAILED"}
    assert isinstance(issues, list)
    print(f"[PASS] Quality flag: {flag}")


def test_output_columns_exist() -> None:
    """Verify the feature table has the required first columns and features."""
    feature_table = process_all_spectra()

    required_columns = [
        SPECTRUM_ID_COLUMN,
        MINERAL_NAME_COLUMN,
        SOURCE_LIBRARY_COLUMN,
        *ALL_FEATURE_COLUMNS,
        FEATURE_QUALITY_FLAG,
    ]
    missing = [col for col in required_columns if col not in feature_table.columns]
    assert not missing, f"Missing output columns: {missing}"
    assert len(feature_table) > 0, "Feature table is empty"
    print(f"[PASS] Feature table columns verified: {len(feature_table)} rows x {len(feature_table.columns)} cols")


def test_example_output_row() -> None:
    """Print an example output row for demonstration."""
    feature_table = process_all_spectra()
    if not feature_table.empty:
        row = feature_table.iloc[0]
        print("\n=== Example Output Row ===")
        for col in feature_table.columns:
            print(f"  {col}: {row[col]}")
        print("==========================\n")


if __name__ == "__main__":
    test_load_metadata()
    test_find_spectrum_files()
    test_load_example_spectrum()
    test_features_generated()
    test_no_nan_in_features()
    test_quality_check()
    test_output_columns_exist()
    test_example_output_row()
    print("\nAll tests passed successfully!")
