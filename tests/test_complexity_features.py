"""
Test script for the spectral complexity feature extraction module.

Verifies that:
    1. Metadata can be loaded.
    2. Spectrum files are found in the standardized directory.
    3. An example spectrum can be loaded.
    4. All expected feature columns are generated.
    5. Entropy exists and is >= 0.
    6. Fractal dimensions are valid (in [1, 2]).
    7. No NaN values are present in generated features.
    8. No missing columns in the output table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the project root is on the path so `src` is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.complexity_features import (  # noqa: E402
    ALL_FEATURE_COLUMNS,
    FEATURE_HIGUCHI_FD,
    FEATURE_KATZ_FD,
    FEATURE_QUALITY_FLAG,
    FEATURE_SPECTRAL_ENTROPY,
    MINERAL_NAME_COLUMN,
    SOURCE_LIBRARY_COLUMN,
    SPECTRUM_ID_COLUMN,
    calculate_entropy_features,
    calculate_fractal_features,
    find_spectrum_files,
    higuchi_fractal_dimension,
    katz_fractal_dimension,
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
    """Verify spectrum files are found in the standardized directory."""
    files = find_spectrum_files()
    assert isinstance(files, list)
    assert len(files) > 0
    print(f"[PASS] Found {len(files)} spectrum files")


def test_load_example_spectrum() -> None:
    """Verify a single standardized spectrum can be loaded."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, spectrum_id = load_spectrum(files[0])
    assert len(wavelength) > 0
    assert len(reflectance) > 0
    assert len(wavelength) == len(reflectance)
    assert np.all(np.isfinite(wavelength)), "Wavelength contains NaN/Inf"
    print(f"[PASS] Loaded spectrum '{spectrum_id}' with {len(wavelength)} points")


def test_entropy_exists_and_non_negative() -> None:
    """Verify entropy exists and is >= 0."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    features = calculate_entropy_features(reflectance)

    assert FEATURE_SPECTRAL_ENTROPY in features, "spectral_entropy missing"
    assert "normalized_entropy" in features, "normalized_entropy missing"

    entropy = features[FEATURE_SPECTRAL_ENTROPY]
    assert np.isfinite(entropy), "spectral_entropy is not finite"
    assert entropy >= 0, f"spectral_entropy must be >= 0, got {entropy}"

    normalized = features["normalized_entropy"]
    assert 0.0 <= normalized <= 1.0, (
        f"normalized_entropy must be in [0, 1], got {normalized}"
    )
    print(f"[PASS] Entropy = {entropy:.4f}, normalized = {normalized:.4f}")


def test_fractal_dimensions_valid() -> None:
    """Verify fractal dimensions are valid (in [1, 2])."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    features = calculate_fractal_features(reflectance)

    assert FEATURE_HIGUCHI_FD in features, "higuchi_fractal_dimension missing"
    assert FEATURE_KATZ_FD in features, "katz_fractal_dimension missing"

    hfd = features[FEATURE_HIGUCHI_FD]
    kfd = features[FEATURE_KATZ_FD]

    assert np.isfinite(hfd), "higuchi_fractal_dimension is not finite"
    assert np.isfinite(kfd), "katz_fractal_dimension is not finite"
    assert 1.0 <= hfd <= 2.0, f"higuchi_fractal_dimension out of range: {hfd}"
    assert 1.0 <= kfd <= 2.0, f"katz_fractal_dimension out of range: {kfd}"
    print(f"[PASS] Higuchi FD = {hfd:.4f}, Katz FD = {kfd:.4f}")


def test_features_generated() -> None:
    """Verify all feature columns are generated for an example spectrum."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])

    # Build feature dict from all group functions
    features = calculate_entropy_features(reflectance)
    from src.features.complexity_features import (
        calculate_curvature_features,
        calculate_derivative_features,
        calculate_fft_features,
        calculate_peak_features,
        calculate_signal_features,
        calculate_variation_features,
        calculate_wavelet_features,
    )

    features.update(calculate_variation_features(reflectance))
    deriv_features, derivative = calculate_derivative_features(wavelength, reflectance)
    features.update(deriv_features)
    curv_features, _ = calculate_curvature_features(wavelength, reflectance)
    features.update(curv_features)
    features.update(calculate_peak_features(wavelength, reflectance))
    features.update(calculate_fractal_features(reflectance))
    features.update(calculate_signal_features(wavelength, reflectance, derivative))
    features.update(calculate_fft_features(wavelength, reflectance))
    features.update(calculate_wavelet_features(reflectance))

    # Verify all expected feature columns are present
    missing = [col for col in ALL_FEATURE_COLUMNS if col not in features]
    assert not missing, f"Missing feature columns: {missing}"
    print(f"[PASS] All {len(ALL_FEATURE_COLUMNS)} feature columns generated")


def test_no_nan_in_features() -> None:
    """Verify no NaN values in generated features for a good spectrum."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])

    features = calculate_entropy_features(reflectance)
    from src.features.complexity_features import (
        calculate_curvature_features,
        calculate_derivative_features,
        calculate_fft_features,
        calculate_peak_features,
        calculate_signal_features,
        calculate_variation_features,
        calculate_wavelet_features,
    )

    features.update(calculate_variation_features(reflectance))
    deriv_features, derivative = calculate_derivative_features(wavelength, reflectance)
    features.update(deriv_features)
    curv_features, _ = calculate_curvature_features(wavelength, reflectance)
    features.update(curv_features)
    features.update(calculate_peak_features(wavelength, reflectance))
    features.update(calculate_fractal_features(reflectance))
    features.update(calculate_signal_features(wavelength, reflectance, derivative))
    features.update(calculate_fft_features(wavelength, reflectance))
    features.update(calculate_wavelet_features(reflectance))

    nan_cols = [k for k, v in features.items() if not np.isfinite(v)]
    assert not nan_cols, f"NaN/Inf values found in features: {nan_cols}"
    print("[PASS] No NaN/Inf values in generated features")


def test_quality_check() -> None:
    """Verify quality check returns a valid flag."""
    files = find_spectrum_files()
    assert len(files) > 0, "No spectrum files found"

    wavelength, reflectance, _ = load_spectrum(files[0])
    features = calculate_entropy_features(reflectance)
    features.update(calculate_fractal_features(reflectance))

    flag, issues = quality_check(wavelength, reflectance, features)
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
    print(
        f"[PASS] Feature table columns verified: {len(feature_table)} rows x "
        f"{len(feature_table.columns)} cols"
    )


def test_no_missing_columns() -> None:
    """Verify no feature column has all-NaN values."""
    feature_table = process_all_spectra()
    all_nan_cols = [
        col for col in ALL_FEATURE_COLUMNS if feature_table[col].isna().all()
    ]
    assert not all_nan_cols, f"Columns with all NaN: {all_nan_cols}"
    print("[PASS] No all-NaN feature columns")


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
    test_entropy_exists_and_non_negative()
    test_fractal_dimensions_valid()
    test_features_generated()
    test_no_nan_in_features()
    test_quality_check()
    test_output_columns_exist()
    test_no_missing_columns()
    test_example_output_row()
    print("\nAll tests passed successfully!")
