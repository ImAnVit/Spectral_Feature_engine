"""
Spectral Complexity Feature Extraction
=======================================

Purpose
-------
Extract quantitative scientific descriptors of spectral complexity from
standardized reflectance spectra (400-2500 nm, 1 nm resolution).

This module is Phase 3 of the feature engineering pipeline. It computes
individual descriptors of spectral complexity that will later be combined
into a scientifically defined complexity index. It does NOT:
  - classify minerals
  - compute a final complexity score
  - normalize / scale features
  - train ML models
  - perform PCA or feature selection

The output is a feature table (CSV) that will later be merged with other
feature tables (statistics, absorption, chemistry) using ``spectrum_id``
as the unique key.

Pipeline position
-----------------
    Raw spectra -> cleaned -> standardized -> derivatives
                                                  |
                                                  v
                              Spectral complexity features  <-- THIS MODULE
                                                  |
                                                  v
                              Feature table for machine learning

Feature groups
--------------
    A. Information Content          - Shannon entropy of the reflectance distribution
    B. Roughness                    - total/mean/RMS/max local variation
    C. Derivative Complexity        - statistics of the first derivative
    D. Curvature                    - statistics of the second derivative
    E. Peak Density                 - number, density, and spacing of peaks/valleys
    F. Fractal Features             - Higuchi & Katz fractal dimensions
    G. Signal Complexity            - zero crossings, turning points, oscillation rate
    H. Frequency Domain             - FFT-based spectral descriptors
    I. Multi-Scale Complexity       - wavelet energy/entropy (PyWavelets)

References
----------
- Shannon, C. E. (1948). A Mathematical Theory of Communication.
  Bell System Technical Journal, 27(3), 379-423.
- Higuchi, T. (1988). Approach to an irregular time series on the basis of
  the fractal theory. Physica D: Nonlinear Phenomena, 31(2), 277-283.
- Katz, M. J. (1988). Fractals and the analysis of waveforms.
  Computers in Biology and Medicine, 18(3), 145-156.
- Rosso, O. A., et al. (2001). Wavelet entropy: a new tool for analysis of
  short duration brain electrical signals. Journal of Neuroscience Methods,
  105(1), 65-75.
- Kannathal, N., et al. (2005). Entropies for detection of epilepsy in EEG.
  Computer Methods and Programs in Biomedicine, 80(3), 187-194.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.signal import find_peaks
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - scipy is required
    _HAS_SCIPY = False

try:
    import pywt
    _HAS_PYWT = True
except ImportError:  # pragma: no cover - PyWavelets is required for wavelet features
    _HAS_PYWT = False

try:
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend for headless plotting
    import matplotlib.pyplot as plt

    _HAS_MATPLOTLIB = True
except ImportError:  # pragma: no cover - matplotlib optional for debug mode
    _HAS_MATPLOTLIB = False


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger = logging.getLogger("spectral_complexity_features")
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

# Group A - Information Content
FEATURE_SPECTRAL_ENTROPY = "spectral_entropy"
FEATURE_NORMALIZED_ENTROPY = "normalized_entropy"

# Group B - Roughness
FEATURE_TOTAL_VARIATION = "total_variation"
FEATURE_MEAN_VARIATION = "mean_variation"
FEATURE_RMS_VARIATION = "rms_variation"
FEATURE_MAX_LOCAL_VARIATION = "max_local_variation"

# Group C - Derivative Complexity
FEATURE_MEAN_ABS_DERIVATIVE = "mean_absolute_derivative"
FEATURE_DERIVATIVE_STD = "derivative_std"
FEATURE_DERIVATIVE_ENERGY = "derivative_energy"
FEATURE_MAXIMUM_DERIVATIVE = "maximum_derivative"
FEATURE_MINIMUM_DERIVATIVE = "minimum_derivative"

# Group D - Curvature
FEATURE_MEAN_ABS_CURVATURE = "mean_absolute_curvature"
FEATURE_CURVATURE_STD = "curvature_std"
FEATURE_MAXIMUM_CURVATURE = "maximum_curvature"
FEATURE_CURVATURE_ENERGY = "curvature_energy"

# Group E - Peak Density
FEATURE_PEAK_COUNT = "peak_count"
FEATURE_VALLEY_COUNT = "valley_count"
FEATURE_PEAK_DENSITY = "peak_density"
FEATURE_MEAN_PEAK_SPACING = "mean_peak_spacing"
FEATURE_PEAK_SPACING_STD = "peak_spacing_std"

# Group F - Fractal Features
FEATURE_HIGUCHI_FD = "higuchi_fractal_dimension"
FEATURE_KATZ_FD = "katz_fractal_dimension"

# Group G - Signal Complexity
FEATURE_ZERO_CROSSINGS = "spectral_zero_crossings"
FEATURE_TURNING_POINTS = "turning_points"
FEATURE_OSCILLATION_RATE = "oscillation_rate"

# Group H - Frequency Domain
FEATURE_SPECTRAL_CENTROID = "spectral_centroid"
FEATURE_DOMINANT_FREQUENCY = "dominant_frequency"
FEATURE_SPECTRAL_BANDWIDTH = "spectral_bandwidth"
FEATURE_SPECTRAL_FLATNESS = "spectral_flatness"
FEATURE_SPECTRAL_ROLLOFF = "spectral_rolloff"

# Group I - Multi-Scale Complexity
FEATURE_WAVELET_ENERGY_1 = "wavelet_energy_level_1"
FEATURE_WAVELET_ENERGY_2 = "wavelet_energy_level_2"
FEATURE_WAVELET_ENERGY_3 = "wavelet_energy_level_3"
FEATURE_WAVELET_ENTROPY = "wavelet_entropy"

# Quality control
FEATURE_QUALITY_FLAG = "complexity_quality_flag"

# Output CSV
OUTPUT_CSV = Path("features") / "processed_feature_table_complexity.csv"

# All feature columns, in the exact order they will appear in the output table
ALL_FEATURE_COLUMNS: List[str] = [
    FEATURE_SPECTRAL_ENTROPY,
    FEATURE_NORMALIZED_ENTROPY,
    FEATURE_TOTAL_VARIATION,
    FEATURE_MEAN_VARIATION,
    FEATURE_RMS_VARIATION,
    FEATURE_MAX_LOCAL_VARIATION,
    FEATURE_MEAN_ABS_DERIVATIVE,
    FEATURE_DERIVATIVE_STD,
    FEATURE_DERIVATIVE_ENERGY,
    FEATURE_MAXIMUM_DERIVATIVE,
    FEATURE_MINIMUM_DERIVATIVE,
    FEATURE_MEAN_ABS_CURVATURE,
    FEATURE_CURVATURE_STD,
    FEATURE_MAXIMUM_CURVATURE,
    FEATURE_CURVATURE_ENERGY,
    FEATURE_PEAK_COUNT,
    FEATURE_VALLEY_COUNT,
    FEATURE_PEAK_DENSITY,
    FEATURE_MEAN_PEAK_SPACING,
    FEATURE_PEAK_SPACING_STD,
    FEATURE_HIGUCHI_FD,
    FEATURE_KATZ_FD,
    FEATURE_ZERO_CROSSINGS,
    FEATURE_TURNING_POINTS,
    FEATURE_OSCILLATION_RATE,
    FEATURE_SPECTRAL_CENTROID,
    FEATURE_DOMINANT_FREQUENCY,
    FEATURE_SPECTRAL_BANDWIDTH,
    FEATURE_SPECTRAL_FLATNESS,
    FEATURE_SPECTRAL_ROLLOFF,
    FEATURE_WAVELET_ENERGY_1,
    FEATURE_WAVELET_ENERGY_2,
    FEATURE_WAVELET_ENERGY_3,
    FEATURE_WAVELET_ENTROPY,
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

    # Sort by wavelength to guarantee monotonic increasing order
    sort_idx = np.argsort(wavelength)
    wavelength = wavelength[sort_idx]
    reflectance = reflectance[sort_idx]

    spectrum_id = spectrum_path.stem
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
# Group A: Information Content
# ---------------------------------------------------------------------------
def calculate_entropy_features(reflectance: np.ndarray) -> Dict[str, float]:
    """Calculate Shannon entropy features of the reflectance distribution.

    Reflectance values are normalized into a probability distribution
    (sum = 1) before computing Shannon entropy:

        H = -sum(p_i * log2(p_i))

    where p_i are the normalized reflectance values.

    References
    ----------
    Shannon, C. E. (1948). A Mathematical Theory of Communication.
    Bell System Technical Journal, 27(3), 379-423.

    Parameters
    ----------
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        Features:
            - spectral_entropy : Shannon entropy in bits (>= 0)
            - normalized_entropy : Shannon entropy normalized to [0, 1]
    """
    refl = reflectance[np.isfinite(reflectance)]

    features: Dict[str, float] = {}
    n = len(refl)

    if n == 0:
        features[FEATURE_SPECTRAL_ENTROPY] = 0.0
        features[FEATURE_NORMALIZED_ENTROPY] = 0.0
        return features

    # Normalize reflectance into a probability distribution (sum = 1)
    # Shift to ensure non-negative values (reflectance should already be >= 0)
    min_val = np.min(refl)
    shifted = refl - min_val
    total = np.sum(shifted)

    if total <= 0:
        # Constant spectrum -> zero entropy (no information)
        features[FEATURE_SPECTRAL_ENTROPY] = 0.0
        features[FEATURE_NORMALIZED_ENTROPY] = 0.0
        return features

    prob = shifted / total

    # Filter out zero probabilities to avoid log(0)
    prob = prob[prob > 0]

    # Shannon entropy in bits (log base 2)
    entropy = -np.sum(prob * np.log2(prob))

    # Normalized entropy: entropy / log2(N) -> [0, 1]
    # For N=1, normalized entropy is defined as 0 (no uncertainty)
    max_entropy = np.log2(len(prob)) if len(prob) > 1 else 0.0
    normalized = entropy / max_entropy if max_entropy > 0 else 0.0

    features[FEATURE_SPECTRAL_ENTROPY] = float(entropy)
    features[FEATURE_NORMALIZED_ENTROPY] = float(normalized)

    return features


# ---------------------------------------------------------------------------
# Group B: Roughness
# ---------------------------------------------------------------------------
def calculate_variation_features(reflectance: np.ndarray) -> Dict[str, float]:
    """Calculate spectral roughness (variation) features.

    These measure the "texture" or degree of oscillation in the reflectance
    curve. High variation indicates a spectrally complex mineral with many
    sharp absorption features.

    Parameters
    ----------
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        Features:
            - total_variation : sum of absolute first differences
            - mean_variation : mean of absolute first differences
            - rms_variation : root mean square of first differences
            - max_local_variation : maximum absolute first difference
    """
    refl = reflectance[np.isfinite(reflectance)]

    features: Dict[str, float] = {}

    if len(refl) < 2:
        features[FEATURE_TOTAL_VARIATION] = 0.0
        features[FEATURE_MEAN_VARIATION] = 0.0
        features[FEATURE_RMS_VARIATION] = 0.0
        features[FEATURE_MAX_LOCAL_VARIATION] = 0.0
        return features

    # First differences (reflectance units)
    diffs = np.diff(refl)
    abs_diffs = np.abs(diffs)

    features[FEATURE_TOTAL_VARIATION] = float(np.sum(abs_diffs))
    features[FEATURE_MEAN_VARIATION] = float(np.mean(abs_diffs))
    features[FEATURE_RMS_VARIATION] = float(np.sqrt(np.mean(diffs**2)))
    features[FEATURE_MAX_LOCAL_VARIATION] = float(np.max(abs_diffs))

    return features


# ---------------------------------------------------------------------------
# Group C: Derivative Complexity
# ---------------------------------------------------------------------------
def calculate_derivative_features(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> Tuple[Dict[str, float], np.ndarray]:
    """Calculate first-derivative complexity features.

    The first derivative (slope) of the reflectance spectrum highlights
    absorption edges and inflection points. Minerals with more complex
    crystal structures tend to have more pronounced derivative structure.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength values (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    features : Dict[str, float]
        Features:
            - mean_absolute_derivative
            - derivative_std
            - derivative_energy (sum of squared derivatives)
            - maximum_derivative
            - minimum_derivative
    derivative : np.ndarray
        The first derivative array (used by downstream groups).
    """
    features: Dict[str, float] = {}

    # Compute first derivative using np.gradient (central differences,
    # defaults to edge differences at boundaries). This is robust for
    # non-uniform wavelength spacing.
    derivative = np.gradient(reflectance, wavelength)

    # Work on finite values
    deriv_finite = derivative[np.isfinite(derivative)]

    if len(deriv_finite) == 0:
        features[FEATURE_MEAN_ABS_DERIVATIVE] = 0.0
        features[FEATURE_DERIVATIVE_STD] = 0.0
        features[FEATURE_DERIVATIVE_ENERGY] = 0.0
        features[FEATURE_MAXIMUM_DERIVATIVE] = 0.0
        features[FEATURE_MINIMUM_DERIVATIVE] = 0.0
        return features, derivative

    features[FEATURE_MEAN_ABS_DERIVATIVE] = float(np.mean(np.abs(deriv_finite)))
    features[FEATURE_DERIVATIVE_STD] = float(np.std(deriv_finite))
    features[FEATURE_DERIVATIVE_ENERGY] = float(np.sum(deriv_finite**2))
    features[FEATURE_MAXIMUM_DERIVATIVE] = float(np.max(deriv_finite))
    features[FEATURE_MINIMUM_DERIVATIVE] = float(np.min(deriv_finite))

    return features, derivative


# ---------------------------------------------------------------------------
# Group D: Curvature
# ---------------------------------------------------------------------------
def calculate_curvature_features(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> Tuple[Dict[str, float], np.ndarray]:
    """Calculate second-derivative (curvature) complexity features.

    The second derivative describes the curvature of the spectrum. It is
    sensitive to narrow absorption features and sharp changes in slope,
    which relate to the number and sharpness of vibrational absorption
    bands in minerals.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength values (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    features : Dict[str, float]
        Features:
            - mean_absolute_curvature
            - curvature_std
            - maximum_curvature
            - curvature_energy
    curvature : np.ndarray
        The second derivative array (used by downstream groups).
    """
    features: Dict[str, float] = {}

    # First derivative
    first_deriv = np.gradient(reflectance, wavelength)
    # Second derivative (curvature approximation)
    curvature = np.gradient(first_deriv, wavelength)

    curv_finite = curvature[np.isfinite(curvature)]

    if len(curv_finite) == 0:
        features[FEATURE_MEAN_ABS_CURVATURE] = 0.0
        features[FEATURE_CURVATURE_STD] = 0.0
        features[FEATURE_MAXIMUM_CURVATURE] = 0.0
        features[FEATURE_CURVATURE_ENERGY] = 0.0
        return features, curvature

    features[FEATURE_MEAN_ABS_CURVATURE] = float(np.mean(np.abs(curv_finite)))
    features[FEATURE_CURVATURE_STD] = float(np.std(curv_finite))
    features[FEATURE_MAXIMUM_CURVATURE] = float(np.max(curv_finite))
    features[FEATURE_CURVATURE_ENERGY] = float(np.sum(curv_finite**2))

    return features, curvature


# ---------------------------------------------------------------------------
# Group E: Peak Density
# ---------------------------------------------------------------------------
def calculate_peak_features(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> Dict[str, float]:
    """Calculate peak/valley density and spacing features.

    Peaks are detected on the reflectance curve using scipy's find_peaks.
    Valleys are detected on the inverted reflectance curve. The number and
    spacing of spectral features relates to the number of distinct absorption
    bands, which is influenced by the crystal structure and the number of
    unique vibrational modes.

    References
    ----------
    Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for
    scientific computing in Python. Nature Methods, 17, 261-272.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength values (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        Features:
            - peak_count
            - valley_count
            - peak_density : number of peaks per 1000 nm
            - mean_peak_spacing : mean distance between consecutive peaks (nm)
            - peak_spacing_std : std of peak spacing (nm)
    """
    features: Dict[str, float] = {}

    refl = reflectance[np.isfinite(reflectance)]
    wvl = wavelength[: len(refl)]

    if len(refl) < 3:
        features[FEATURE_PEAK_COUNT] = 0.0
        features[FEATURE_VALLEY_COUNT] = 0.0
        features[FEATURE_PEAK_DENSITY] = 0.0
        features[FEATURE_MEAN_PEAK_SPACING] = 0.0
        features[FEATURE_PEAK_SPACING_STD] = 0.0
        return features

    # Detect peaks on the reflectance curve
    peak_indices, _ = find_peaks(refl)
    n_peaks = len(peak_indices)

    # Detect valleys by inverting the signal
    valley_indices, _ = find_peaks(-refl)
    n_valleys = len(valley_indices)

    features[FEATURE_PEAK_COUNT] = float(n_peaks)
    features[FEATURE_VALLEY_COUNT] = float(n_valleys)

    # Peak density: number of peaks per 1000 nm
    spectral_range_nm = float(np.max(wvl) - np.min(wvl))
    if spectral_range_nm > 0:
        features[FEATURE_PEAK_DENSITY] = float(n_peaks / spectral_range_nm * 1000.0)
    else:
        features[FEATURE_PEAK_DENSITY] = 0.0

    # Peak spacing (nm) between consecutive peaks
    if n_peaks >= 2:
        peak_wavelengths = wvl[peak_indices]
        spacings = np.diff(peak_wavelengths)
        features[FEATURE_MEAN_PEAK_SPACING] = float(np.mean(spacings))
        features[FEATURE_PEAK_SPACING_STD] = float(np.std(spacings))
    else:
        features[FEATURE_MEAN_PEAK_SPACING] = 0.0
        features[FEATURE_PEAK_SPACING_STD] = 0.0

    return features


# ---------------------------------------------------------------------------
# Group F: Fractal Features
# ---------------------------------------------------------------------------
def higuchi_fractal_dimension(signal: np.ndarray, kmax: Optional[int] = None) -> float:
    """Compute the Higuchi fractal dimension of a 1D signal.

    The Higuchi algorithm (Higuchi, 1988) estimates the fractal dimension of
    a time series by measuring the total length of the curve at different
    scales (k). The fractal dimension is the slope of the linear fit of
    log(L(k)) vs log(1/k), where L(k) is the average curve length at scale k.

    For a self-similar (fractal) signal, the length scales as:
        L(k) ~ k^(-D)
    where D is the fractal dimension. D ranges from 1 (smooth curve) to 2
    (extremely irregular / space-filling curve).

The algorithm constructs k subseries for each scale k (starting at offsets
    m = 1, 2, ..., k). Let N_m = ⌊(N-m)/k⌋ be the number of differences in
    each subseries. The normalized length of the subseries starting at m is:

        L_m(k) = (N-1) / (k² · N_m) · Σ_{j=1}^{N_m} |x_{m+jk} - x_{m+(j-1)k}|

    and the average length across all k subseries is:

        L(k) = (1/k) · Σ_{m=1}^{k} L_m(k)

    This matches the published Higuchi (1988) algorithm and the reference
    implementation in antropy.

    References
    ----------
    Higuchi, T. (1988). Approach to an irregular time series on the basis of
    the fractal theory. Physica D: Nonlinear Phenomena, 31(2), 277-283.

    Parameters
    ----------
    signal : np.ndarray
        1D input signal (e.g., reflectance values).
    kmax : int, optional
        Maximum scale parameter. If None, defaults to min(N/4, 64).

    Returns
    -------
    float
        The Higuchi fractal dimension (typically between 1 and 2).
        Returns 1.0 for a constant or degenerate signal.
    """
    signal = signal[np.isfinite(signal)]
    n = len(signal)

    if n < 3:
        return 1.0

    # Set kmax adaptively: typically N/4 or a reasonable upper bound
    if kmax is None:
        kmax = min(n // 4, 64)
    kmax = max(2, min(kmax, n // 2))

    # Compute the average curve length L(k) for each scale k = 1, 2, ..., kmax-1
    lk = np.zeros(kmax - 1)

    for k in range(1, kmax):
        lengths = []
        for m in range(k):
            # Subseries starting at offset m, stepping by k (m = 1, 2, ..., k)
            indices = np.arange(m, n, k)
            if len(indices) < 2:
                continue
            subseries = signal[indices]
            # N_m = number of differences in this subseries = len(indices) - 1
            n_diffs = len(indices) - 1
            diff_sum = np.sum(np.abs(np.diff(subseries)))
            # Published Higuchi normalization:
            #   L_m(k) = (N-1) / (k^2 * N_m) * sum of absolute differences
            norm = (n - 1) / (n_diffs * k * k)
            lengths.append(diff_sum * norm)

        if lengths:
            # L(k) = (1/k) * sum_{m=1}^{k} L_m(k)
            lk[k - 1] = np.mean(lengths)

    # Filter out zero / invalid lengths
    valid = lk > 0
    if not np.any(valid) or np.sum(valid) < 2:
        return 1.0

    x = np.log(1.0 / np.arange(1, kmax)[valid])
    y = np.log(lk[valid])

    # Linear regression slope = fractal dimension
    slope, _ = np.polyfit(x, y, 1)

    # Clamp to physically meaningful range [1, 2]
    return float(np.clip(slope, 1.0, 2.0))


def katz_fractal_dimension(signal: np.ndarray) -> float:
    """Compute the Katz fractal dimension of a 1D signal.

    The Katz algorithm (Katz, 1988) estimates the fractal dimension of a
    waveform directly from the curve geometry:

        D = log10(L) / (log10(d) + log10(L / a))

    where:
        - L = total length of the curve (sum of Euclidean distances)
        - a = average step (L / (n - 1))
        - d = maximum distance from the first point to any other point

    The Katz dimension is bounded between 1 (straight line) and 2
    (extremely irregular curve).

    References
    ----------
    Katz, M. J. (1988). Fractals and the analysis of waveforms.
    Computers in Biology and Medicine, 18(3), 145-156.

    Parameters
    ----------
    signal : np.ndarray
        1D input signal (e.g., reflectance values).

    Returns
    -------
    float
        The Katz fractal dimension (typically between 1 and 2).
        Returns 1.0 for a constant or degenerate signal.
    """
    signal = signal[np.isfinite(signal)]
    n = len(signal)

    if n < 3:
        return 1.0

    # Distances between consecutive points (scaled by index to make the
    # curve a 2D trajectory in (index, value) space)
    diffs = np.abs(np.diff(signal))
    step_distances = np.sqrt(1.0 + diffs**2)  # Euclidean distance per step

    # Total length of the curve
    total_length = np.sum(step_distances)

    # Average step
    average_step = total_length / (n - 1)

    # Maximum distance from the first point to any other point
    # (Euclidean distance in (index, value) space)
    d = np.max(np.sqrt(np.arange(1, n) ** 2 + (signal[1:] - signal[0]) ** 2))

    if d <= 0 or average_step <= 0:
        return 1.0

    # Katz fractal dimension
    fd = np.log10(n) / (np.log10(d) + np.log10(n / average_step))

    # Clamp to physically meaningful range [1, 2]
    return float(np.clip(fd, 1.0, 2.0))


def calculate_fractal_features(reflectance: np.ndarray) -> Dict[str, float]:
    """Calculate fractal dimension features of the spectrum.

    Fractal dimensions quantify the self-similarity / irregularity of the
    spectral curve. A higher fractal dimension indicates a more complex,
    rougher spectrum, which in mineral spectroscopy correlates with the
    presence of many overlapping absorption features (e.g., in minerals
    with low symmetry or disordered crystal structures).

    References
    ----------
    Higuchi, T. (1988). Physica D, 31(2), 277-283.
    Katz, M. J. (1988). Computers in Biology and Medicine, 18(3), 145-156.

    Parameters
    ----------
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        Features:
            - higuchi_fractal_dimension
            - katz_fractal_dimension
    """
    features: Dict[str, float] = {}

    features[FEATURE_HIGUCHI_FD] = higuchi_fractal_dimension(reflectance)
    features[FEATURE_KATZ_FD] = katz_fractal_dimension(reflectance)

    return features


# ---------------------------------------------------------------------------
# Group G: Signal Complexity
# ---------------------------------------------------------------------------
def calculate_signal_features(
    wavelength: np.ndarray, reflectance: np.ndarray, derivative: np.ndarray
) -> Dict[str, float]:
    """Calculate signal-complexity features.

    These features quantify the oscillatory behavior of the spectrum:
        - zero crossings of the first derivative (local extrema)
        - turning points (where the second derivative changes sign)
        - oscillation rate (zero crossings per 1000 nm)

    A spectrum with many zero crossings / turning points is spectrally
    complex, indicating many overlapping absorption and reflection features.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength values (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance (or intensity) values.
    derivative : np.ndarray
        First derivative array (from calculate_derivative_features).

    Returns
    -------
    Dict[str, float]
        Features:
            - spectral_zero_crossings : number of sign changes in derivative
            - turning_points : number of sign changes in second derivative
            - oscillation_rate : zero crossings per 1000 nm
    """
    features: Dict[str, float] = {}

    deriv_finite = derivative[np.isfinite(derivative)]
    wvl_finite = wavelength[: len(deriv_finite)]

    if len(deriv_finite) < 2:
        features[FEATURE_ZERO_CROSSINGS] = 0.0
        features[FEATURE_TURNING_POINTS] = 0.0
        features[FEATURE_OSCILLATION_RATE] = 0.0
        return features

    # Zero crossings of the first derivative: sign changes
    # Exclude exact zeros (they don't represent a crossing)
    sign = np.sign(deriv_finite)
    sign = sign[sign != 0]  # Remove exact zeros
    zero_crossings = int(np.sum(np.diff(sign) != 0)) if len(sign) > 1 else 0

    # Turning points: sign changes in the second derivative
    second_deriv = np.gradient(deriv_finite, wvl_finite)
    second_deriv_finite = second_deriv[np.isfinite(second_deriv)]
    if len(second_deriv_finite) > 1:
        sign2 = np.sign(second_deriv_finite)
        sign2 = sign2[sign2 != 0]
        turning_points = int(np.sum(np.diff(sign2) != 0)) if len(sign2) > 1 else 0
    else:
        turning_points = 0

    features[FEATURE_ZERO_CROSSINGS] = float(zero_crossings)
    features[FEATURE_TURNING_POINTS] = float(turning_points)

    # Oscillation rate: zero crossings per 1000 nm
    spectral_range_nm = float(np.max(wvl_finite) - np.min(wvl_finite))
    if spectral_range_nm > 0:
        features[FEATURE_OSCILLATION_RATE] = float(
            zero_crossings / spectral_range_nm * 1000.0
        )
    else:
        features[FEATURE_OSCILLATION_RATE] = 0.0

    return features


# ---------------------------------------------------------------------------
# Group H: Frequency Domain (FFT)
# ---------------------------------------------------------------------------
def calculate_fft_features(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> Dict[str, float]:
    """Calculate frequency-domain (FFT) spectral complexity features.

    The Fourier transform decomposes the reflectance spectrum into its
    frequency components. Slow-varying trends (low frequency) correspond to
    broad spectral features, while high frequencies correspond to narrow
    absorption bands and noise.

    Features:
        - spectral_centroid : weighted mean frequency (where the "center of
          mass" of the spectrum lies in frequency space)
        - dominant_frequency : the frequency with the maximum magnitude
        - spectral_bandwidth : spread of frequencies around the centroid
        - spectral_flatness : ratio of geometric mean to arithmetic mean of
          the magnitude spectrum (1 = flat/white noise, 0 = tonal)
        - spectral_rolloff : frequency below which 85% of the cumulative
          spectral energy is contained

    References
    ----------
    Peeters, G. (2004). A large set of audio features for sound description
    (similarity and classification) in the CUIDADO project.
    IRCAM Technical Report.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength values (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        FFT-based spectral complexity features.
    """
    features: Dict[str, float] = {}

    refl = reflectance[np.isfinite(reflectance)]
    n = len(refl)

    if n < 4:
        features[FEATURE_SPECTRAL_CENTROID] = 0.0
        features[FEATURE_DOMINANT_FREQUENCY] = 0.0
        features[FEATURE_SPECTRAL_BANDWIDTH] = 0.0
        features[FEATURE_SPECTRAL_FLATNESS] = 0.0
        features[FEATURE_SPECTRAL_ROLLOFF] = 0.0
        return features

    # Remove DC offset (mean) to focus on oscillatory components
    signal = refl - np.mean(refl)

    # FFT magnitude spectrum (positive frequencies only)
    fft_vals = np.fft.rfft(signal)
    magnitude = np.abs(fft_vals)

    # Frequency axis: cycles per sample (normalized frequency 0..0.5)
    freqs = np.fft.rfftfreq(n)

    # Ignore DC component (frequency 0) for these descriptors
    # (it contains no oscillatory information)
    if n >= 4:
        magnitude = magnitude[1:]
        freqs = freqs[1:]

    if len(magnitude) == 0 or np.sum(magnitude) == 0:
        features[FEATURE_SPECTRAL_CENTROID] = 0.0
        features[FEATURE_DOMINANT_FREQUENCY] = 0.0
        features[FEATURE_SPECTRAL_BANDWIDTH] = 0.0
        features[FEATURE_SPECTRAL_FLATNESS] = 0.0
        features[FEATURE_SPECTRAL_ROLLOFF] = 0.0
        return features

    # Relative magnitude (power) distribution
    power = magnitude**2
    total_power = np.sum(power)

    # Spectral centroid: weighted mean of frequencies by power
    centroid = np.sum(freqs * power) / total_power

    # Dominant frequency: frequency with max magnitude
    dominant_idx = np.argmax(magnitude)
    dominant_freq = freqs[dominant_idx]

    # Spectral bandwidth: sqrt of weighted variance of frequencies
    bandwidth = np.sqrt(np.sum(power * (freqs - centroid) ** 2) / total_power)

    # Spectral flatness: geometric mean / arithmetic mean of magnitude
    # (add small epsilon to avoid log(0))
    eps = 1e-12
    geo_mean = np.exp(np.mean(np.log(magnitude + eps)))
    arith_mean = np.mean(magnitude)
    flatness = geo_mean / arith_mean if arith_mean > 0 else 0.0

    # Spectral rolloff: frequency below which 85% of cumulative energy lies
    cumulative = np.cumsum(power)
    rolloff_threshold = 0.85 * total_power
    rolloff_idx = np.searchsorted(cumulative, rolloff_threshold)
    rolloff_idx = min(rolloff_idx, len(freqs) - 1)
    rolloff_freq = freqs[rolloff_idx]

    features[FEATURE_SPECTRAL_CENTROID] = float(centroid)
    features[FEATURE_DOMINANT_FREQUENCY] = float(dominant_freq)
    features[FEATURE_SPECTRAL_BANDWIDTH] = float(bandwidth)
    features[FEATURE_SPECTRAL_FLATNESS] = float(flatness)
    features[FEATURE_SPECTRAL_ROLLOFF] = float(rolloff_freq)

    return features


# ---------------------------------------------------------------------------
# Group I: Multi-Scale Complexity (Wavelets)
# ---------------------------------------------------------------------------
def calculate_wavelet_features(reflectance: np.ndarray) -> Dict[str, float]:
    """Calculate wavelet-based multi-scale complexity features.

    The discrete wavelet transform (DWT) decomposes the spectrum into
    approximation (low-frequency) and detail (high-frequency) coefficients
    at multiple scales. The energy of detail coefficients at each scale
    captures the amount of spectral variability at that scale.

    Wavelet entropy measures the degree of order/disorder in the wavelet
    energy distribution across scales. A high wavelet entropy indicates a
    spectrally complex signal with energy spread across many scales.

    References
    ----------
    Rosso, O. A., et al. (2001). Wavelet entropy: a new tool for analysis of
    short duration brain electrical signals. Journal of Neuroscience Methods,
    105(1), 65-75.
    Mallat, S. (1989). A theory for multiresolution signal decomposition:
    the wavelet representation. IEEE Transactions on Pattern Analysis and
    Machine Intelligence, 11(7), 674-693.

    Parameters
    ----------
    reflectance : np.ndarray
        Reflectance (or intensity) values.

    Returns
    -------
    Dict[str, float]
        Features:
            - wavelet_energy_level_1/2/3 : normalized detail energy at
              decomposition levels 1, 2, 3
            - wavelet_entropy : Shannon entropy of the normalized wavelet
              energy distribution across all scales
    """
    features: Dict[str, float] = {}

    refl = reflectance[np.isfinite(reflectance)]
    n = len(refl)

    # Defaults for degenerate cases
    features[FEATURE_WAVELET_ENERGY_1] = 0.0
    features[FEATURE_WAVELET_ENERGY_2] = 0.0
    features[FEATURE_WAVELET_ENERGY_3] = 0.0
    features[FEATURE_WAVELET_ENTROPY] = 0.0

    if not _HAS_PYWT or n < 8:
        return features

    # Use Daubechies-4 wavelet, 3 levels of decomposition
    try:
        coeffs = pywt.wavedec(refl, "db4", level=3)
    except Exception:  # pragma: no cover - defensive
        logger.warning("Wavelet decomposition failed for spectrum")
        return features

    # coeffs[0] = approximation (low-frequency), coeffs[1:] = details
    # normalize signal to have unit energy for scale-invariant comparison
    signal_energy = np.sum(refl**2)
    if signal_energy <= 0:
        return features

    # Detail energies at levels 1, 2, 3 (normalized by total signal energy)
    detail_coeffs = coeffs[1:]  # [cD1, cD2, cD3]
    energies = []
    for level_idx, detail in enumerate(detail_coeffs[:3], start=1):
        energy = np.sum(detail**2) / signal_energy
        energies.append(energy)
        features[f"wavelet_energy_level_{level_idx}"] = float(energy)

    # Include approximation energy for the entropy calculation
    approx_energy = np.sum(coeffs[0] ** 2) / signal_energy

    # Wavelet energy distribution across all components
    # (approximation + 3 detail levels)
    energy_distribution = np.array([approx_energy] + energies)

    # Normalize to a probability distribution
    total_energy = np.sum(energy_distribution)
    if total_energy <= 0:
        features[FEATURE_WAVELET_ENTROPY] = 0.0
        return features

    prob = energy_distribution / total_energy
    prob = prob[prob > 0]

    # Shannon entropy of the wavelet energy distribution
    wavelet_entropy = -np.sum(prob * np.log2(prob))
    features[FEATURE_WAVELET_ENTROPY] = float(wavelet_entropy)

    return features


# ---------------------------------------------------------------------------
# Quality Control
# ---------------------------------------------------------------------------
def quality_check(
    wavelength: np.ndarray, reflectance: np.ndarray, features: Dict[str, float]
) -> Tuple[str, List[str]]:
    """Run quality control on a spectrum and its computed features.

    Checks:
        - number of wavelength points
        - missing values (NaN) in reflectance
        - infinite values in reflectance
        - invalid entropy (must be >= 0)
        - invalid fractal dimensions (must be in [1, 2])

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array.
    reflectance : np.ndarray
        Reflectance array.
    features : Dict[str, float]
        Computed feature dictionary.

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

    # Feature-level checks
    entropy = features.get(FEATURE_SPECTRAL_ENTROPY, 0.0)
    if entropy < 0:
        issues.append(f"Invalid spectral_entropy: {entropy} (must be >= 0)")

    hfd = features.get(FEATURE_HIGUCHI_FD, 1.0)
    if not (1.0 <= hfd <= 2.0):
        issues.append(f"Invalid higuchi_fractal_dimension: {hfd} (must be in [1, 2])")

    kfd = features.get(FEATURE_KATZ_FD, 1.0)
    if not (1.0 <= kfd <= 2.0):
        issues.append(f"Invalid katz_fractal_dimension: {kfd} (must be in [1, 2])")

    # Check for NaN/Inf in any feature
    nan_features = [k for k, v in features.items() if not np.isfinite(v)]
    if nan_features:
        issues.append(f"Non-finite values in features: {', '.join(nan_features[:5])}")

    # Decide flag
    if n_nan > 0 or n_inf > 0 or nan_features:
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
# Visual validation (debug mode)
# ---------------------------------------------------------------------------
def _save_validation_figures(
    wavelength: np.ndarray,
    reflectance: np.ndarray,
    derivative: np.ndarray,
    curvature: np.ndarray,
    spectrum_id: str,
    output_dir: Path,
) -> None:
    """Save a multi-panel validation figure for a single spectrum.

    Panels:
        1. Original spectrum
        2. First derivative
        3. Second derivative
        4. FFT spectrum (magnitude, positive frequencies)
        5. Wavelet decomposition (detail coefficients)

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array (nm).
    reflectance : np.ndarray
        Reflectance array.
    derivative : np.ndarray
        First derivative array.
    curvature : np.ndarray
        Second derivative array.
    spectrum_id : str
        Spectrum identifier used in the filename.
    output_dir : Path
        Directory to save the figure in.
    """
    if not _HAS_MATPLOTLIB:
        logger.warning("matplotlib not available; skipping validation figures")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Sanitize filename (remove characters invalid on Windows)
    safe_id = "".join(c for c in spectrum_id if c.isalnum() or c in " ()-_.\u00b0").strip()
    fig_path = output_dir / f"{safe_id}.png"

    fig, axes = plt.subplots(5, 1, figsize=(10, 16))

    # 1. Original spectrum
    axes[0].plot(wavelength, reflectance, "-", color="tab:blue", linewidth=0.8)
    axes[0].set_title(f"Original spectrum: {spectrum_id}")
    axes[0].set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Reflectance")
    axes[0].grid(True, alpha=0.3)

    # 2. First derivative
    axes[1].plot(wavelength, derivative, "-", color="tab:green", linewidth=0.8)
    axes[1].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[1].set_title("First derivative")
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("dR/dλ")
    axes[1].grid(True, alpha=0.3)

    # 3. Second derivative
    axes[2].plot(wavelength, curvature, "-", color="tab:red", linewidth=0.8)
    axes[2].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[2].set_title("Second derivative (curvature)")
    axes[2].set_xlabel("Wavelength (nm)")
    axes[2].set_ylabel("d²R/dλ²")
    axes[2].grid(True, alpha=0.3)

    # 4. FFT spectrum
    refl = reflectance[np.isfinite(reflectance)]
    n = len(refl)
    if n >= 4:
        signal = refl - np.mean(refl)
        fft_vals = np.fft.rfft(signal)
        magnitude = np.abs(fft_vals)
        freqs = np.fft.rfftfreq(n)
        # Skip DC
        axes[3].plot(freqs[1:], magnitude[1:], color="tab:purple", linewidth=0.8)
    axes[3].set_title("FFT magnitude spectrum (positive frequencies)")
    axes[3].set_xlabel("Normalized frequency (cycles/sample)")
    axes[3].set_ylabel("Magnitude")
    axes[3].grid(True, alpha=0.3)

    # 5. Wavelet decomposition
    if _HAS_PYWT and len(refl) >= 8:
        try:
            coeffs = pywt.wavedec(refl, "db4", level=3)
            detail1, detail2, detail3 = coeffs[1], coeffs[2], coeffs[3]
            # Downsample wavelength to match detail coefficient lengths
            n1, n2, n3 = len(detail1), len(detail2), len(detail3)
            axes[4].plot(np.linspace(wavelength[0], wavelength[-1], n1), detail1,
                         label="Level 1 (high freq)", linewidth=0.8)
            axes[4].plot(np.linspace(wavelength[0], wavelength[-1], n2), detail2,
                         label="Level 2", linewidth=0.8)
            axes[4].plot(np.linspace(wavelength[0], wavelength[-1], n3), detail3,
                         label="Level 3 (low freq)", linewidth=0.8)
            axes[4].legend(loc="upper right", fontsize=8)
        except Exception:  # pragma: no cover - defensive
            axes[4].text(
                0.5, 0.5, "Wavelet decomposition failed",
                ha="center", va="center", transform=axes[4].transAxes,
            )
    axes[4].set_title("Wavelet detail coefficients (db4, 3 levels)")
    axes[4].set_xlabel("Wavelength (nm)")
    axes[4].set_ylabel("Coefficient")
    axes[4].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=100)
    plt.close(fig)
    logger.info("Saved validation figure to %s", fig_path)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def process_all_spectra(
    standardized_dir: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    debug_mode: bool = False,
) -> pd.DataFrame:
    """Process all spectra and build the complete complexity feature table.

    Parameters
    ----------
    standardized_dir : Path, optional
        Path to the standardized spectra directory.
    metadata_path : Path, optional
        Path to the metadata CSV.
    debug_mode : bool, optional
        If True, save validation figures to ``reports/complexity_validation/``.

    Returns
    -------
    pd.DataFrame
        Feature table with first columns ``spectrum_id``, ``mineral_name``,
        ``source_library``, followed by all complexity feature columns and
        ``complexity_quality_flag``.
    """
    metadata = load_metadata(metadata_path)
    spectrum_files = find_spectrum_files(standardized_dir)

    rows: List[Dict] = []
    unmatched_files: List[str] = []

    for idx, spectrum_path in enumerate(spectrum_files, start=1):
        try:
            wavelength, reflectance, spectrum_id = load_spectrum(spectrum_path)
        except Exception as exc:  # noqa: BLE001 - log and continue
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
            mineral_name = str(
                metadata_row.get(MINERAL_NAME_COLUMN, mineral_hint or "unknown")
            )
            source_library = str(metadata_row.get(SOURCE_LIBRARY_COLUMN, "unknown"))

        # Compute all feature groups
        features: Dict[str, float] = {}

        # Group A: Information Content
        features.update(calculate_entropy_features(reflectance))

        # Group B: Roughness
        features.update(calculate_variation_features(reflectance))

        # Group C: Derivative Complexity
        derivative_features, derivative = calculate_derivative_features(
            wavelength, reflectance
        )
        features.update(derivative_features)

        # Group D: Curvature
        curvature_features, curvature = calculate_curvature_features(
            wavelength, reflectance
        )
        features.update(curvature_features)

        # Group E: Peak Density
        features.update(calculate_peak_features(wavelength, reflectance))

        # Group F: Fractal
        features.update(calculate_fractal_features(reflectance))

        # Group G: Signal Complexity
        features.update(
            calculate_signal_features(wavelength, reflectance, derivative)
        )

        # Group H: Frequency Domain
        features.update(calculate_fft_features(wavelength, reflectance))

        # Group I: Multi-Scale Complexity
        features.update(calculate_wavelet_features(reflectance))

        # Quality control
        flag, issues = quality_check(wavelength, reflectance, features)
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

        # Optional debug figures
        if debug_mode:
            _save_validation_figures(
                wavelength,
                reflectance,
                derivative,
                curvature,
                spectrum_id,
                Path("reports") / "complexity_validation",
            )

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
    """Save the complexity feature table to a CSV file.

    Parameters
    ----------
    feature_table : pd.DataFrame
        The feature table to save.
    output_path : Path, optional
        Output CSV path. If None, uses ``features/processed_feature_table_complexity.csv``.

    Returns
    -------
    Path
        The path where the CSV was written.
    """
    if output_path is None:
        output_path = OUTPUT_CSV

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(output_path, index=False)
    logger.info("Feature table saved to %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the full complexity feature extraction pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract spectral complexity features from standardized spectra."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save validation figures to reports/complexity_validation",
    )
    args = parser.parse_args()

    feature_table = process_all_spectra(debug_mode=args.debug)
    save_feature_table(feature_table)


if __name__ == "__main__":
    main()
