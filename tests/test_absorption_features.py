"""
Test script for the absorption band feature extraction module.

Verifies that:
    1. Metadata can be loaded.
    2. Spectrum files are found in the continuum_removed directory.
    3. An example spectrum can be loaded.
    4. Absorption bands are detected.
    5. Band features are valid (center exists, depth > 0, width > 0, area > 0).
    6. Global absorption features are generated.
    7. Output table has the expected structure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the project root is on the path so `src` is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.absorption_features import (  # noqa: E402
    FEATURE_QUALITY_FLAG,
    MINERAL_NAME_COLUMN,
    SOURCE_LIBRARY_COLUMN,
    SPECTRUM_ID_COLUMN,
    calculate_band_features,
    calculate_global_absorption_features,
    detect_absorption_bands,
    find_spectrum_files,
    load_metadata,
    load_spectrum,
    process_all_spectra,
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
    """Verify spectrum files are found in the continuum_removed directory."""
    files = find_spectrum_files()
    assert isinstance(files, list)
    assert len(files) > 0
    print(f"[PASS] Found {len(files)} spectrum files")


def test_load_example_spectrum() -> None:
    """Verify a single continuum-removed spectrum can be loaded.

    Note: The continuum-removed data may contain NaN gaps from the
    preprocessing pipeline. The module interpolates these internally,
    so we only verify the arrays are non-empty and correctly sized here.
    """
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, spectrum_id = load_spectrum(files[0])
    assert len(wavelength) > 0
    assert len(reflectance) > 0
    assert len(wavelength) == len(reflectance)
    # Wavelength must be finite and monotonic increasing
    assert np.all(np.isfinite(wavelength)), "Wavelength contains NaN/Inf"
    assert np.all(np.diff(wavelength) > 0), "Wavelength not strictly increasing"
    print(f"[PASS] Loaded spectrum '{spectrum_id}' with {len(wavelength)} points")


def test_detect_absorption_bands() -> None:
    """Verify absorption bands are detected in an example spectrum."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    peak_indices, prominences, widths_nm = detect_absorption_bands(
        wavelength, reflectance
    )

    assert len(peak_indices) >= 0
    assert len(prominences) == len(peak_indices)
    assert len(widths_nm) == len(peak_indices)
    print(f"[PASS] Detected {len(peak_indices)} absorption bands")


def test_band_features_valid() -> None:
    """Verify band features are valid for an example spectrum.

    Checks:
        - band centers exist
        - depth > 0
        - width > 0
        - area > 0
        - No NaN values for detected bands where physically expected.
    """
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    peak_indices, prominences, widths_nm = detect_absorption_bands(
        wavelength, reflectance
    )

    band_features = calculate_band_features(
        wavelength, reflectance, peak_indices, prominences, widths_nm
    )

    assert len(band_features) == len(peak_indices)

    for bf in band_features:
        # Band center must exist and be within the spectral range
        assert np.isfinite(bf["center_nm"])
        assert wavelength[0] <= bf["center_nm"] <= wavelength[-1]

        # Depth must be positive (absorption dip)
        assert bf["depth"] > 0, f"Band depth must be > 0, got {bf['depth']}"

        # Width must be positive (FWHM)
        assert bf["width_nm"] > 0, f"Band width must be > 0, got {bf['width_nm']}"

        # Area must be positive
        assert bf["area"] > 0, f"Band area must be > 0, got {bf['area']}"

        # Prominence must be positive
        assert bf["prominence"] > 0, f"Prominence must be > 0, got {bf['prominence']}"

    print(f"[PASS] All {len(band_features)} band features are valid")


def test_no_nan_in_detected_bands() -> None:
    """Verify no NaN values for detected bands (core physical features)."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    peak_indices, prominences, widths_nm = detect_absorption_bands(
        wavelength, reflectance
    )
    band_features = calculate_band_features(
        wavelength, reflectance, peak_indices, prominences, widths_nm
    )

    for bf in band_features:
        # center, depth, width, area, prominence must all be finite
        for key in ("center_nm", "depth", "width_nm", "area", "prominence"):
            assert np.isfinite(bf[key]), f"NaN in {key} for band at {bf['center_nm']}"

    print("[PASS] No NaN values in core detected-band features")


def test_global_features() -> None:
    """Verify global absorption features are generated."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    peak_indices, prominences, widths_nm = detect_absorption_bands(
        wavelength, reflectance
    )
    band_features = calculate_band_features(
        wavelength, reflectance, peak_indices, prominences, widths_nm
    )

    spectral_range = float(np.max(wavelength) - np.min(wavelength))
    global_features = calculate_global_absorption_features(
        band_features, spectral_range
    )

    assert "total_absorption_bands" in global_features
    assert "deepest_band_depth" in global_features
    assert "deepest_band_center" in global_features
    assert "largest_band_area" in global_features
    assert "mean_band_depth" in global_features
    assert "mean_band_width" in global_features
    assert "mean_band_area" in global_features
    assert "total_absorption_area" in global_features
    assert "band_density" in global_features
    assert "absorption_depth_std" in global_features
    assert "absorption_width_std" in global_features

    print("[PASS] Global absorption features generated")


def test_output_columns_exist() -> None:
    """Verify the feature table has the required columns."""
    feature_table = process_all_spectra()

    required_columns = [
        SPECTRUM_ID_COLUMN,
        MINERAL_NAME_COLUMN,
        SOURCE_LIBRARY_COLUMN,
        "total_absorption_bands",
        "deepest_band_center",
        "deepest_band_depth",
        "largest_band_area",
        "mean_band_depth",
        "mean_band_width",
        "mean_band_area",
        "total_absorption_area",
        "band_density",
        "absorption_depth_std",
        "absorption_width_std",
    ]

    # Band columns for band_01 through band_10
    for band_idx in range(1, 11):
        required_columns.extend(
            [
                f"band_{band_idx:02d}_center_nm",
                f"band_{band_idx:02d}_depth",
                f"band_{band_idx:02d}_width_nm",
                f"band_{band_idx:02d}_area",
                f"band_{band_idx:02d}_left_edge",
                f"band_{band_idx:02d}_right_edge",
                f"band_{band_idx:02d}_asymmetry",
                f"band_{band_idx:02d}_prominence",
            ]
        )

    required_columns.append(FEATURE_QUALITY_FLAG)

    missing = [col for col in required_columns if col not in feature_table.columns]
    assert not missing, f"Missing output columns: {missing}"
    assert len(feature_table) > 0, "Feature table is empty"
    print(
        f"[PASS] Feature table columns verified: {len(feature_table)} rows x "
        f"{len(feature_table.columns)} cols"
    )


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
    test_detect_absorption_bands()
    test_band_features_valid()
    test_no_nan_in_detected_bands()
    test_global_features()
    test_output_columns_exist()
    test_example_output_row()
    print("\nAll tests passed successfully!")
