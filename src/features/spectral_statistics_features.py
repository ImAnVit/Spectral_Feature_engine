"""
Spectral Statistics Feature Extraction
=======================================

Purpose
-------
Extract basic scientifically meaningful spectral statistical features from
standardized reflectance spectra (400-2500 nm, 1 nm resolution).

The output is a feature table (CSV) that will later be merged with other
feature tables (absorption, derivative, complexity, chemistry) to build
a comprehensive ML-ready feature matrix for mineral identification.

Pipeline position
-----------------
    Raw standardized spectra
            |
            v
    Scientific spectral statistics  <-- THIS MODULE
            |
            v
    Feature table for machine learning

IMPORTANT
---------
This module ONLY extracts features. It does NOT:
  - normalize features
  - scale features
  - remove outliers
  - perform PCA
  - select features

Those steps belong later in the ML pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import kurtosis, skew
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - scipy is optional but recommended
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger = logging.getLogger("spectral_statistics_features")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(_handler)


# ---------------------------------------------------------------------------
# Column name constants
# ---------------------------------------------------------------------------
WAVELENGTH_COLUMN = "wavelength"
REFLECTANCE_COLUMN = "reflectance"
SPECTRUM_ID_COLUMN = "spectrum_id"
MINERAL_NAME_COLUMN = "mineral_name"
SOURCE_LIBRARY_COLUMN = "source_library"
ORIGINAL_FILENAME_COLUMN = "original_filename"

# Feature columns (A: basic statistics)
FEATURE_MEAN_REFLECTANCE = "mean_reflectance"
FEATURE_MEDIAN_REFLECTANCE = "median_reflectance"
FEATURE_MIN_REFLECTANCE = "min_reflectance"
FEATURE_MAX_REFLECTANCE = "max_reflectance"
FEATURE_SPECTRAL_RANGE = "spectral_range"
FEATURE_SPECTRAL_VARIANCE = "spectral_variance"
FEATURE_SPECTRAL_STD = "spectral_std"
FEATURE_SPECTRAL_CV = "spectral_cv"

# Feature columns (B: distribution)
FEATURE_Q25 = "reflectance_q25"
FEATURE_Q75 = "reflectance_q75"
FEATURE_IQR = "reflectance_iqr"
FEATURE_SKEWNESS = "spectral_skewness"
FEATURE_KURTOSIS = "spectral_kurtosis"

# Feature columns (C: shape)
FEATURE_ENERGY = "spectral_energy"
FEATURE_AREA = "spectral_area"
FEATURE_MEAN_SLOPE = "mean_spectral_slope"
FEATURE_MAX_POSITIVE_SLOPE = "max_positive_slope"
FEATURE_MAX_NEGATIVE_SLOPE = "max_negative_slope"

# Feature columns (D: variability)
FEATURE_TOTAL_VARIATION = "spectral_total_variation"
FEATURE_NUM_STRONG_CHANGES = "num_strong_changes"

# Quality control column
FEATURE_QUALITY_FLAG = "feature_quality_flag"

# All feature columns, in the order they will appear in the output table
ALL_FEATURE_COLUMNS: List[str] = [
    FEATURE_MEAN_REFLECTANCE,
    FEATURE_MEDIAN_REFLECTANCE,
    FEATURE_MIN_REFLECTANCE,
    FEATURE_MAX_REFLECTANCE,
    FEATURE_SPECTRAL_RANGE,
    FEATURE_SPECTRAL_VARIANCE,
    FEATURE_SPECTRAL_STD,
    FEATURE_SPECTRAL_CV,
    FEATURE_Q25,
    FEATURE_Q75,
    FEATURE_IQR,
    FEATURE_SKEWNESS,
    FEATURE_KURTOSIS,
    FEATURE_ENERGY,
    FEATURE_AREA,
    FEATURE_MEAN_SLOPE,
    FEATURE_MAX_POSITIVE_SLOPE,
    FEATURE_MAX_NEGATIVE_SLOPE,
    FEATURE_TOTAL_VARIATION,
    FEATURE_NUM_STRONG_CHANGES,
]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_metadata(metadata_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the metadata database CSV.

    Parameters
    ----------
    metadata_path : Path, optional
        Path to the metadata CSV. If None, looks for
        ``metadata/metadata_database.csv`` relative to the project root.

    Returns
    -------
    pd.DataFrame
        Metadata DataFrame with columns such as ``spectrum_id``,
        ``mineral_name``, ``original_filename``, etc.
    """
    if metadata_path is None:
        metadata_path = Path("metadata") / "metadata_database.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    logger.info("Loaded metadata: %d rows from %s", len(metadata), metadata_path)
    return metadata


def find_spectrum_files(standardized_dir: Optional[Path] = None) -> List[Path]:
    """Locate all parquet spectrum files in the standardized directory.

    Parameters
    ----------
    standardized_dir : Path, optional
        Path to the ``data/standardized`` directory. If None, uses
        ``data/standardized`` relative to the project root.

    Returns
    -------
    List[Path]
        Sorted list of parquet file paths.
    """
    if standardized_dir is None:
        standardized_dir = Path("data") / "standardized"

    if not standardized_dir.is_dir():
        raise FileNotFoundError(f"Standardized directory not found: {standardized_dir}")

    spectrum_files = sorted(standardized_dir.glob("*.parquet"))
    logger.info("Found %d spectrum files in %s", len(spectrum_files), standardized_dir)
    return spectrum_files


def load_spectrum(spectrum_path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load a single spectrum parquet file and extract wavelength/reflectance.

    Parameters
    ----------
    spectrum_path : Path
        Path to the parquet file.

    Returns
    -------
    wavelength : np.ndarray
        Wavelength array (nm).
    reflectance : np.ndarray
        Reflectance (or intensity) array.
    spectrum_id : str
        A spectrum identifier derived from the file stem. Used for logging
        and matching diagnostics.

    Raises
    ------
    ValueError
        If the parquet file does not contain wavelength/reflectance columns.
    """
    df = pd.read_parquet(spectrum_path)

    # Identify wavelength column - support common names
    wavelength_col = None
    for candidate in (WAVELENGTH_COLUMN, "wvl", "wavelength_nm", "wl", "x", "nm"):
        if candidate in df.columns:
            wavelength_col = candidate
            break
    if wavelength_col is None:
        # Fall back to first numeric column heuristics
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 2:
            wavelength_col = numeric_cols[0]
        else:
            raise ValueError(
                f"Could not identify wavelength column in {spectrum_path.name}. "
                f"Columns: {list(df.columns)}"
            )

    # Identify reflectance/intensity column
    reflectance_col = None
    for candidate in (
        REFLECTANCE_COLUMN,
        "intensity",
        "reflect",
        "refl",
        "y",
        "signal",
        "data",
    ):
        if candidate in df.columns:
            reflectance_col = candidate
            break
    if reflectance_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        remaining = [c for c in numeric_cols if c != wavelength_col]
        if remaining:
            reflectance_col = remaining[0]
        else:
            raise ValueError(
                f"Could not identify reflectance column in {spectrum_path.name}. "
                f"Columns: {list(df.columns)}"
            )

    wavelength = df[wavelength_col].to_numpy(dtype=float)
    reflectance = df[reflectance_col].to_numpy(dtype=float)

    # Sort by wavelength to guarantee monotonic increasing order for derivatives/integration
    sort_idx = np.argsort(wavelength)
    wavelength = wavelength[sort_idx]
    reflectance = reflectance[sort_idx]

    spectrum_id = spectrum_path.stem  # e.g. "Albite (1)"
    return wavelength, reflectance, spectrum_id


def _match_metadata(
    spectrum_id: str,
    mineral_name_hint: Optional[str],
    metadata: pd.DataFrame,
) -> Optional[pd.Series]:
    """Match a spectrum to a metadata row.

    Strategy:
        1. Try exact match on ``spectrum_id`` column.
        2. Try exact match on ``original_filename`` column (including .parquet
           and .tab extensions).
        3. Fall back to matching by ``mineral_name`` (parsed from filename).

    Parameters
    ----------
    spectrum_id : str
        The spectrum identifier (file stem).
    mineral_name_hint : str, optional
        Mineral name parsed from the filename, if available.
    metadata : pd.DataFrame
        Metadata DataFrame.

    Returns
    -------
    Optional[pd.Series]
        The matching metadata row, or None if no match found.
    """
    # 1. spectrum_id exact match
    if SPECTRUM_ID_COLUMN in metadata.columns:
        mask = metadata[SPECTRUM_ID_COLUMN].astype(str) == spectrum_id
        if mask.any():
            return metadata.loc[mask].iloc[0]

    # 2. original_filename match (with several extensions)
    if ORIGINAL_FILENAME_COLUMN in metadata.columns:
        candidates = [spectrum_id, f"{spectrum_id}.tab", f"{spectrum_id}.parquet"]
        mask = metadata[ORIGINAL_FILENAME_COLUMN].astype(str).isin(candidates)
        if mask.any():
            return metadata.loc[mask].iloc[0]

    # 3. mineral_name fallback
    if mineral_name_hint and MINERAL_NAME_COLUMN in metadata.columns:
        mask = metadata[MINERAL_NAME_COLUMN].astype(str) == mineral_name_hint
        if mask.any():
            return metadata.loc[mask].iloc[0]

    return None


def _parse_mineral_name(file_stem: str) -> Optional[str]:
    """Parse the mineral name from a file stem like ``Albite (1)``.

    Returns the leading alphabetic part before any digit or parenthesis.
    """
    import re

    match = re.match(r"^([A-Za-z]+)", file_stem)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Feature calculation
# ---------------------------------------------------------------------------
def calculate_statistics_features(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> Dict[str, float]:
    """Calculate all spectral statistical features for one spectrum.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength values (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        Feature dictionary with all 20 statistical features.
    """
    # Work on finite values to avoid NaN/inf propagation
    finite_mask = np.isfinite(reflectance)
    refl_finite = reflectance[finite_mask]
    wvl_finite = wavelength[finite_mask]

    features: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # A. Basic statistical spectral features
    # ------------------------------------------------------------------
    # Mean: average reflectance level - indicates overall brightness of the mineral
    features[FEATURE_MEAN_REFLECTANCE] = float(np.mean(refl_finite))

    # Median: robust central tendency, less sensitive to outliers
    features[FEATURE_MEDIAN_REFLECTANCE] = float(np.median(refl_finite))

    # Minimum: deepest absorption / darkest point of the spectrum
    features[FEATURE_MIN_REFLECTANCE] = float(np.min(refl_finite))

    # Maximum: brightest reflectance peak
    features[FEATURE_MAX_REFLECTANCE] = float(np.max(refl_finite))

    # Spectral range: total amplitude of the reflectance variation
    features[FEATURE_SPECTRAL_RANGE] = float(np.max(refl_finite) - np.min(refl_finite))

    # Variance: dispersion about the mean - overall spectral contrast
    features[FEATURE_SPECTRAL_VARIANCE] = float(np.var(refl_finite))

    # Standard deviation: scale of variation in reflectance units
    features[FEATURE_SPECTRAL_STD] = float(np.std(refl_finite))

    # Coefficient of variation: relative variability, normalized to mean,
    # useful for comparing spectra with different brightness levels
    mean = features[FEATURE_MEAN_REFLECTANCE]
    std = features[FEATURE_SPECTRAL_STD]
    features[FEATURE_SPECTRAL_CV] = float(std / mean) if mean != 0 else float("nan")

    # ------------------------------------------------------------------
    # B. Spectral distribution features
    # ------------------------------------------------------------------
    # Quartiles: describe the distribution of reflectance values
    q25, q75 = np.percentile(refl_finite, [25, 75])
    features[FEATURE_Q25] = float(q25)
    features[FEATURE_Q75] = float(q75)

    # Interquartile range: robust measure of spread, contains the central 50%
    features[FEATURE_IQR] = float(q75 - q25)

    # Skewness: asymmetry of the reflectance distribution.
    # Positive skew = long tail toward high reflectance.
    if _HAS_SCIPY:
        features[FEATURE_SKEWNESS] = float(skew(refl_finite))
        # Kurtosis: peakedness/tailedness of the distribution (Fisher's
        # definition - normal distribution = 0). High kurtosis = many
        # extreme values (sharp absorption features).
        features[FEATURE_KURTOSIS] = float(kurtosis(refl_finite, fisher=True))
    else:  # pragma: no cover - fallback using pandas
        features[FEATURE_SKEWNESS] = float(pd.Series(refl_finite).skew())
        features[FEATURE_KURTOSIS] = float(pd.Series(refl_finite).kurt())

    # ------------------------------------------------------------------
    # C. Spectral shape features
    # ------------------------------------------------------------------
    # Total spectral energy: sum of squared reflectance - emphasizes
    # dominant/high-reflectance regions (like a signal power measure)
    features[FEATURE_ENERGY] = float(np.sum(refl_finite**2))

    # Absolute spectral area: numerical integration of reflectance over
    # wavelength (trapezoidal rule). Represents the total "amount" of
    # reflected radiation across the measured range.
    features[FEATURE_AREA] = float(np.trapezoid(refl_finite, wvl_finite))

    # Slope of the spectrum (first derivative)
    dw = np.diff(wvl_finite)
    dr = np.diff(refl_finite)
    # Avoid division by zero on duplicate wavelengths
    slope = np.divide(dr, dw, out=np.full_like(dr, np.nan), where=dw != 0)
    slope_finite = slope[np.isfinite(slope)]

    # Average slope: overall trend of reflectance across the spectral range.
    # Positive = whitening/increasing reflectance; negative = darkening.
    features[FEATURE_MEAN_SLOPE] = float(np.mean(slope_finite))

    # Maximum positive slope: steepest rise - location of reflectance edge
    features[FEATURE_MAX_POSITIVE_SLOPE] = float(np.max(slope_finite))

    # Maximum negative slope: steepest drop - sharpest absorption edge
    features[FEATURE_MAX_NEGATIVE_SLOPE] = float(np.min(slope_finite))

    # ------------------------------------------------------------------
    # D. Spectral variability features
    # ------------------------------------------------------------------
    # Total variation: sum of absolute differences between consecutive points.
    # A global measure of spectral roughness / texture.
    features[FEATURE_TOTAL_VARIATION] = float(np.sum(np.abs(np.diff(refl_finite))))

    # Number of strong changes: count points where the absolute derivative
    # exceeds a threshold based on the derivative distribution.
    # Threshold = mean(|derivative|) + 2 * std(|derivative|)
    abs_slope = np.abs(slope_finite)
    if len(abs_slope) > 0:
        threshold = float(np.mean(abs_slope) + 2.0 * np.std(abs_slope))
        features[FEATURE_NUM_STRONG_CHANGES] = float(np.sum(abs_slope > threshold))
    else:
        features[FEATURE_NUM_STRONG_CHANGES] = 0.0

    return features


def quality_check(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> Tuple[str, List[str]]:
    """Run quality control on a spectrum.

    Checks:
        - number of wavelength points
        - missing values (NaN)
        - infinite values

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array.
    reflectance : np.ndarray
        Reflectance array.

    Returns
    -------
    flag : str
        One of ``GOOD``, ``WARNING``, ``FAILED``.
    issues : List[str]
        Human-readable list of detected issues.
    """
    issues: List[str] = []

    if len(wavelength) == 0 or len(reflectance) == 0:
        return "FAILED", ["Spectrum is empty"]

    n_points = len(wavelength)
    if n_points < 100:
        issues.append(f"Only {n_points} wavelength points (expected >= 100)")

    n_nan = int(np.isnan(reflectance).sum())
    if n_nan > 0:
        issues.append(f"{n_nan} NaN values in reflectance")

    n_inf = int(np.isinf(reflectance).sum())
    if n_inf > 0:
        issues.append(f"{n_inf} infinite values in reflectance")

    # Decide flag
    if n_nan > 0 or n_inf > 0:
        flag = "WARNING"
    elif n_points < 100:
        flag = "WARNING"
    else:
        flag = "GOOD"

    # Failed if entirely unusable
    if n_points == 0 or (n_nan + n_inf) >= len(reflectance):
        flag = "FAILED"

    return flag, issues


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def process_all_spectra(
    standardized_dir: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Process all spectra and build the complete feature table.

    Parameters
    ----------
    standardized_dir : Path, optional
        Path to the standardized spectra directory.
    metadata_path : Path, optional
        Path to the metadata CSV.

    Returns
    -------
    pd.DataFrame
        Feature table with first columns ``spectrum_id``, ``mineral_name``,
        ``source_library``, followed by all feature columns and
        ``feature_quality_flag``.
    """
    metadata = load_metadata(metadata_path)
    spectrum_files = find_spectrum_files(standardized_dir)

    rows: List[Dict] = []
    unmatched_files: List[str] = []

    for idx, spectrum_path in enumerate(spectrum_files, start=1):
        try:
            wavelength, reflectance, spectrum_id = load_spectrum(spectrum_path)
        except Exception as exc:  # noqa: BLE001 - log and continue with other spectra
            logger.warning("Failed to load %s: %s", spectrum_path.name, exc)
            unmatched_files.append(spectrum_path.name)
            continue

        mineral_hint = _parse_mineral_name(spectrum_id)
        metadata_row = _match_metadata(spectrum_id, mineral_hint, metadata)

        if metadata_row is None:
            logger.warning(
                "No metadata match for spectrum %s (mineral_hint=%s)",
                spectrum_id,
                mineral_hint,
            )
            unmatched_files.append(spectrum_path.name)
            mineral_name = mineral_hint or "unknown"
            source_library = "unknown"
        else:
            mineral_name = str(metadata_row.get(MINERAL_NAME_COLUMN, mineral_hint or "unknown"))
            source_library = str(metadata_row.get(SOURCE_LIBRARY_COLUMN, "unknown"))

        features = calculate_statistics_features(wavelength, reflectance)

        # Quality control
        flag, issues = quality_check(wavelength, reflectance)
        if issues:
            logger.warning("QC issues for %s: %s", spectrum_id, "; ".join(issues))

        row: Dict = {
            SPECTRUM_ID_COLUMN: spectrum_id,
            MINERAL_NAME_COLUMN: mineral_name,
            SOURCE_LIBRARY_COLUMN: source_library,
        }
        row.update(features)
        row[FEATURE_QUALITY_FLAG] = flag
        rows.append(row)

        if idx % 50 == 0 or idx == len(spectrum_files):
            logger.info("Processed %d/%d spectra", idx, len(spectrum_files))

    if unmatched_files:
        logger.warning(
            "Could not match %d spectra to metadata: %s",
            len(unmatched_files),
            ", ".join(unmatched_files[:10]) + ("..." if len(unmatched_files) > 10 else ""),
        )

    feature_table = pd.DataFrame(rows)
    # Ensure consistent column ordering
    first_columns = [SPECTRUM_ID_COLUMN, MINERAL_NAME_COLUMN, SOURCE_LIBRARY_COLUMN]
    ordered_columns = first_columns + ALL_FEATURE_COLUMNS + [FEATURE_QUALITY_FLAG]
    feature_table = feature_table.reindex(columns=ordered_columns)

    logger.info("Feature table created: %d rows x %d columns", *feature_table.shape)
    return feature_table


def save_feature_table(
    feature_table: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Save the feature table to a CSV file.

    Parameters
    ----------
    feature_table : pd.DataFrame
        The feature table to save.
    output_path : Path, optional
        Output CSV path. If None, uses ``features/processed_feature_table_statistics.csv``.

    Returns
    -------
    Path
        The path where the CSV was written.
    """
    if output_path is None:
        output_path = Path("features") / "processed_feature_table_statistics.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(output_path, index=False)
    logger.info("Feature table saved to %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full feature extraction pipeline."""
    feature_table = process_all_spectra()
    save_feature_table(feature_table)


if __name__ == "__main__":
    main()
