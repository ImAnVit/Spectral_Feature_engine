"""
Absorption Band Feature Extraction
===================================

Purpose
-------
Extract physically meaningful absorption-band features from continuum-removed
reflectance spectra (400-2500 nm, 1 nm resolution).

This module is Phase 2 of the feature engineering pipeline. It focuses ONLY on
absorption band analysis. The previous module (spectral_statistics_features.py)
already extracted global statistical descriptors.

The output is a feature table (CSV) that will later be merged with other
feature tables (statistics, derivative, complexity, chemistry) to build a
comprehensive ML-ready feature matrix for mineral identification.

Pipeline position
-----------------
    Raw spectra -> cleaned -> standardized -> continuum_removed
                                                        |
                                                        v
                                    Absorption band features  <-- THIS MODULE
                                                        |
                                                        v
                                    Feature table for machine learning

IMPORTANT
---------
This module ONLY extracts absorption-band features. It does NOT:
  - normalize features
  - scale features
  - remove outliers
  - classify minerals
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
    from scipy.signal import find_peaks
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - scipy is required
    _HAS_SCIPY = False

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
logger = logging.getLogger("spectral_absorption_features")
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

# Quality control column
FEATURE_QUALITY_FLAG = "absorption_quality_flag"

# Global absorption feature columns
FEATURE_TOTAL_BANDS = "total_absorption_bands"
FEATURE_DEEPEST_BAND_CENTER = "deepest_band_center"
FEATURE_DEEPEST_BAND_DEPTH = "deepest_band_depth"
FEATURE_LARGEST_BAND_AREA = "largest_band_area"
FEATURE_MEAN_BAND_DEPTH = "mean_band_depth"
FEATURE_MEAN_BAND_WIDTH = "mean_band_width"
FEATURE_MEAN_BAND_AREA = "mean_band_area"
FEATURE_TOTAL_ABSORPTION_AREA = "total_absorption_area"
FEATURE_BAND_DENSITY = "band_density"
FEATURE_ABSORPTION_DEPTH_STD = "absorption_depth_std"
FEATURE_ABSORPTION_WIDTH_STD = "absorption_width_std"

# Per-band suffix constants
BAND_CENTER_SUFFIX = "center_nm"
BAND_DEPTH_SUFFIX = "depth"
BAND_WIDTH_SUFFIX = "width_nm"
BAND_AREA_SUFFIX = "area"
BAND_LEFT_EDGE_SUFFIX = "left_edge"
BAND_RIGHT_EDGE_SUFFIX = "right_edge"
BAND_ASYMMETRY_SUFFIX = "asymmetry"
BAND_PROMINENCE_SUFFIX = "prominence"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Detection parameters (configurable)
MINIMUM_PROMINENCE = 0.01   # minimum prominence of an absorption band (fraction of continuum)
MINIMUM_WIDTH = 5           # minimum width of an absorption band (nm)
MINIMUM_DISTANCE = 10       # minimum distance between adjacent band centers (nm)

# Maximum number of bands to store (ranked by prominence)
MAX_BANDS = 10

# Debug / visual validation mode
DEBUG_MODE = False
VALIDATION_DIR = Path("reports") / "absorption_validation"

# Data locations
CONTINUUM_REMOVED_DIR = Path("data") / "continuum_removed"
METADATA_PATH = Path("metadata") / "metadata_database.csv"
OUTPUT_CSV = Path("features") / "processed_feature_table_absorption.csv"


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_metadata(metadata_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the metadata database CSV.

    Parameters
    ----------
    metadata_path : Path, optional
        Path to the metadata CSV. If None, uses ``metadata/metadata_database.csv``.

    Returns
    -------
    pd.DataFrame
        Metadata DataFrame with columns such as ``spectrum_id``,
        ``mineral_name``, ``original_filename``, etc.
    """
    if metadata_path is None:
        metadata_path = METADATA_PATH

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    logger.info("Loaded metadata: %d rows from %s", len(metadata), metadata_path)
    return metadata


def find_spectrum_files(continuum_removed_dir: Optional[Path] = None) -> List[Path]:
    """Locate all parquet spectrum files in the continuum-removed directory.

    Parameters
    ----------
    continuum_removed_dir : Path, optional
        Path to the ``data/continuum_removed`` directory. If None, uses the
        configured default.

    Returns
    -------
    List[Path]
        Sorted list of parquet file paths.
    """
    if continuum_removed_dir is None:
        continuum_removed_dir = CONTINUUM_REMOVED_DIR

    if not continuum_removed_dir.is_dir():
        raise FileNotFoundError(
            f"Continuum-removed directory not found: {continuum_removed_dir}"
        )

    spectrum_files = sorted(continuum_removed_dir.glob("*.parquet"))
    logger.info(
        "Found %d spectrum files in %s", len(spectrum_files), continuum_removed_dir
    )
    return spectrum_files


def load_spectrum(spectrum_path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load a single continuum-removed spectrum parquet file.

    Tries the pyarrow engine first; falls back to fastparquet if pyarrow
    has a compatibility issue (known ArrowKeyError with some pandas/pyarrow
    versions).

    Parameters
    ----------
    spectrum_path : Path
        Path to the parquet file.

    Returns
    -------
    wavelength : np.ndarray
        Wavelength array (nm), sorted ascending.
    reflectance : np.ndarray
        Continuum-removed reflectance array.
    spectrum_id : str
        A spectrum identifier derived from the file stem.

    Raises
    ------
    ValueError
        If the parquet file does not contain wavelength/reflectance columns.
    """
    # Try pyarrow engine first, then fall back to fastparquet
    try:
        df = pd.read_parquet(spectrum_path, engine="pyarrow")
    except Exception:  # noqa: BLE001 - fall back to fastparquet on any pyarrow error
        try:
            df = pd.read_parquet(spectrum_path, engine="fastparquet")
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Could not read parquet file {spectrum_path.name}: {exc}"
            ) from exc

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

    # Sort by wavelength to guarantee monotonic increasing order for integration
    sort_idx = np.argsort(wavelength)
    wavelength = wavelength[sort_idx]
    reflectance = reflectance[sort_idx]

    spectrum_id = spectrum_path.stem  # e.g. "Albite (1)"
    return wavelength, reflectance, spectrum_id


def _parse_mineral_name(file_stem: str) -> Optional[str]:
    """Parse the mineral name from a file stem like ``Albite (1)``.

    Returns the leading alphabetic part before any digit or parenthesis.
    """
    import re

    match = re.match(r"^([A-Za-z]+)", file_stem)
    return match.group(1) if match else None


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


# ---------------------------------------------------------------------------
# Data preprocessing helper
# ---------------------------------------------------------------------------
def _interpolate_nan(
    wavelength: np.ndarray, reflectance: np.ndarray
) -> np.ndarray:
    """Interpolate NaN/Inf values in the reflectance array.

    Continuum-removed spectra may contain gaps (NaN) from the preprocessing
    pipeline. This function linearly interpolates those gaps so that
    peak-detection algorithms can operate on a continuous signal.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array (nm), sorted ascending.
    reflectance : np.ndarray
        Reflectance array that may contain NaN/Inf values.

    Returns
    -------
    np.ndarray
        A copy of the reflectance array with NaN/Inf values replaced
        by linear interpolation.
    """
    refl = np.array(reflectance, dtype=float)

    # Replace inf with nan so they get interpolated too
    refl[~np.isfinite(refl)] = np.nan

    n_nan = int(np.isnan(refl).sum())
    if n_nan == 0:
        return refl

    finite_mask = np.isfinite(refl)
    if finite_mask.sum() == 0:
        # Entire spectrum is non-finite; return zeros to avoid crashing
        logger.warning("Entire spectrum is non-finite; replacing with zeros")
        return np.zeros_like(refl)

    # Linear interpolation over the wavelength axis
    refl = np.interp(wavelength, wavelength[finite_mask], refl[finite_mask])

    logger.debug("Interpolated %d non-finite reflectance values", n_nan)
    return refl


# ---------------------------------------------------------------------------
# Continuum level estimation
# ---------------------------------------------------------------------------
def _estimate_continuum_level(reflectance: np.ndarray) -> float:
    """Estimate the continuum (non-absorption) reflectance level for a spectrum.

    Continuum-removed reflectance spectra are, in principle, normalized so that
    the non-absorption baseline sits at 1.0 and absorption bands dip below it.
    In practice, however, residual artifacts (noise spikes, imperfect continuum
    removal, or normalization drift) can push values well above 1.0. Using the
    absolute maximum as the continuum baseline would make band depths
    physically implausible (e.g. > 1) and sensitive to a single outlier.

    A robust estimate is the high percentile (default 95th) of the finite
    reflectance values. This represents the typical "background" level that
    real absorption features dip below, while ignoring extreme outliers.

    Parameters
    ----------
    reflectance : np.ndarray
        Continuum-removed reflectance array (may contain NaN/Inf gaps).

    Returns
    -------
    float
        Estimated continuum reflectance level.
    """
    finite = reflectance[np.isfinite(reflectance)]
    if finite.size == 0:
        return 1.0

    # 95th percentile is robust to outliers and represents the typical
    # non-absorption background level.
    return float(np.percentile(finite, 95))


def _normalize_to_continuum(reflectance: np.ndarray) -> np.ndarray:
    """Normalize a continuum-removed spectrum so the continuum baseline sits at ~1.0.

    The ``data/continuum_removed`` parquet files are NOT reliably normalized to
    0-1. Reflectance values can reach into the thousands (e.g. 6304), which makes
    band depths physically meaningless and band detection inconsistent across
    spectra (a fixed prominence threshold like 0.01 is in absolute units).

    This function divides the reflectance by a robust continuum estimate (the
    95th percentile of finite values), so the non-absorption baseline sits at
    ~1.0. This makes:
      - ``depth`` values physically plausible (0-1 range)
      - ``prominence`` thresholds meaningful (fraction of continuum)
      - band detection consistent across spectra of different brightness

    NaN/Inf gaps are preserved (they are handled downstream by the detection
    and feature-calculation routines). If the spectrum is entirely non-finite,
    it is returned unchanged.

    Parameters
    ----------
    reflectance : np.ndarray
        Continuum-removed reflectance array (may contain NaN/Inf gaps).

    Returns
    -------
    np.ndarray
        A copy of the reflectance array normalized so the continuum ≈ 1.0.
    """
    refl = np.array(reflectance, dtype=float)
    continuum_level = _estimate_continuum_level(refl)

    if continuum_level <= 0 or not np.isfinite(continuum_level):
        # Cannot meaningfully normalize; return as-is to avoid corrupting data
        return refl

    # Divide by the continuum level to bring the baseline to ~1.0.
    # Preserve NaN/Inf gaps (they remain NaN/Inf after division).
    normalized = refl / continuum_level
    return normalized


def _is_spiky(reflectance: np.ndarray, ratio_thresh: float = 5.0) -> bool:
    """Detect whether a spectrum contains extreme spikes relative to its baseline.

    Some continuum-removed spectra contain isolated spikes with values far
    above the bulk of the data (e.g. max >> 95th percentile). These spikes
    distort the global continuum estimate and, when the signal is inverted for
    peak detection, can suppress genuine absorption minima that would otherwise
    be detected.

    This ratio is scale-invariant (dividing by a constant does not change
    ``max / p95``), so it can be computed on either raw or normalized data.

    Parameters
    ----------
    reflectance : np.ndarray
        Reflectance array (may contain NaN/Inf gaps).
    ratio_thresh : float, optional
        Ratio of ``max`` to ``p95`` above which the spectrum is considered spiky.

    Returns
    -------
    bool
        True if the spectrum has extreme spikes.
    """
    finite = reflectance[np.isfinite(reflectance)]
    if finite.size == 0:
        return False
    p95 = np.percentile(finite, 95)
    mx = float(np.nanmax(finite))
    if p95 <= 0 or not np.isfinite(p95):
        return False
    return mx > ratio_thresh * p95


def _median_clip_normalize(reflectance: np.ndarray, clip_mult: float = 3.0) -> np.ndarray:
    """Normalize a spiky spectrum using a median baseline and hard clipping.

    When a spectrum has extreme spikes (``max >> p95``), the 95th-percentile
    continuum estimate used by ``_normalize_to_continuum`` is itself inflated
    by the spikes, pushing the true baseline far below 1.0 and suppressing
    genuine absorption minima in the inverted signal.

    This fallback:
      1. divides by the median (robust to spikes) to bring the bulk baseline
         near 1.0, and
      2. clips values above ``clip_mult`` (default 3.0) so the spikes no longer
         dominate the inverted signal.

    NaN/Inf gaps are preserved.

    Parameters
    ----------
    reflectance : np.ndarray
        Raw reflectance array (may contain NaN/Inf gaps).
    clip_mult : float, optional
        Multiple of the median at which to clip the upper tail.

    Returns
    -------
    np.ndarray
        Spike-robust, normalized reflectance array.
    """
    refl = np.array(reflectance, dtype=float)
    finite = refl[np.isfinite(refl)]
    if finite.size == 0:
        return refl
    med = np.percentile(finite, 50)
    if med <= 0 or not np.isfinite(med):
        return refl
    refl = refl / med
    refl = np.clip(refl, 0.0, clip_mult)
    return refl


# ---------------------------------------------------------------------------
# Absorption band detection
# ---------------------------------------------------------------------------
def detect_absorption_bands(
    wavelength: np.ndarray,
    reflectance: np.ndarray,
    min_prominence: float = MINIMUM_PROMINENCE,
    min_width: float = MINIMUM_WIDTH,
    min_distance: float = MINIMUM_DISTANCE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect absorption bands in a continuum-removed spectrum.

    Absorption bands appear as dips below the continuum (non-absorption)
    baseline. To detect absorption minima, we invert the signal relative to
    the estimated continuum level: ``inverted = continuum - R``. Absorption
    minima become peaks in the inverted signal, which allows us to use
    ``scipy.signal.find_peaks`` directly.

    IMPORTANT: The detection operates ONLY on contiguous finite segments of the
    spectrum. Continuum-removed spectra frequently contain NaN gaps (regions
    where the instrument recorded no data or the continuum removal produced
    undefined values). Linear interpolation across these gaps would invent
    artificial features that do not correspond to real mineral absorption.
    Instead, we split the spectrum into contiguous finite runs and run
    ``find_peaks`` within each run independently. This guarantees that every
    detected band corresponds to genuinely measured reflectance values.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array (nm), sorted ascending.
    reflectance : np.ndarray
        Continuum-removed reflectance array (may contain NaN/Inf gaps).
    min_prominence : float, optional
        Minimum prominence of a detected band (fraction of continuum, 0-1).
    min_width : float, optional
        Minimum width of a detected band (nm).
    min_distance : float, optional
        Minimum distance between adjacent band centers (nm).

    Returns
    -------
    peak_indices : np.ndarray
        Indices of detected absorption band centers (into the full array).
    prominences : np.ndarray
        Prominence of each detected band (computed by scipy).
    widths : np.ndarray
        Width of each detected band (nm, half-height widths from scipy).
    """
    if not _HAS_SCIPY:
        raise ImportError("scipy.signal.find_peaks is required for absorption detection")

    # Do NOT interpolate across gaps. Instead, work on contiguous finite
    # segments so no artificial bands are invented for missing data.
    refl = np.array(reflectance, dtype=float)
    finite_mask = np.isfinite(refl)

    # Convert min_width from nm to number of samples (1 nm sampling assumed)
    # We use the median wavelength spacing to be robust to variable sampling
    dw = np.median(np.diff(wavelength)) if len(wavelength) > 1 else 1.0
    width_samples = max(1, int(round(min_width / dw))) if dw > 0 else 1

    # Convert min_distance from nm to number of samples
    distance_samples = max(1, int(round(min_distance / dw))) if dw > 0 else 1

    # Estimate the continuum (non-absorption) baseline level robustly.
    # This is the level absorption bands dip below.
    continuum_level = _estimate_continuum_level(refl)

    # Invert the continuum-removed reflectance so absorption minima become peaks
    inverted = continuum_level - refl

    all_peaks: List[int] = []
    all_prominences: List[float] = []
    all_widths: List[float] = []

    # Find contiguous finite segments (runs of True in finite_mask)
    n = len(refl)
    segment_start = None
    for i in range(n + 1):
        is_finite = i < n and finite_mask[i]
        if is_finite and segment_start is None:
            segment_start = i
        elif (not is_finite or i == n) and segment_start is not None:
            segment_end = i  # exclusive
            seg_len = segment_end - segment_start
            # Only consider segments long enough to contain a band
            if seg_len >= width_samples:
                seg_inverted = inverted[segment_start:segment_end]
                seg_peaks, props = find_peaks(
                    seg_inverted,
                    prominence=min_prominence,
                    width=width_samples,
                    distance=distance_samples,
                )
                # Convert local indices back to global indices
                global_peaks = seg_peaks + segment_start
                all_peaks.extend(global_peaks.tolist())
                all_prominences.extend(props.get("prominences", []).tolist())
                # scipy widths are in samples; convert to nm
                all_widths.extend(
                    (props.get("widths", []) * dw).tolist()
                )
            segment_start = None

    peak_indices = np.asarray(all_peaks, dtype=int)
    prominences = np.asarray(all_prominences, dtype=float)
    widths_nm = np.asarray(all_widths, dtype=float)

    logger.debug(
        "Detected %d absorption bands (prominence>=%.3f, width>=%.1f nm, distance>=%.1f nm)",
        len(peak_indices),
        min_prominence,
        min_width,
        min_distance,
    )
    return peak_indices, prominences, widths_nm


# ---------------------------------------------------------------------------
# Band feature calculation
# ---------------------------------------------------------------------------
def _find_half_max_bounds(
    wavelength: np.ndarray,
    reflectance: np.ndarray,
    peak_idx: int,
    half_level: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Find the left and right half-maximum crossing wavelengths for a band.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array.
    reflectance : np.ndarray
        Continuum-removed reflectance array.
    peak_idx : int
        Index of the band center (minimum reflectance).
    half_level : float
        The reflectance level at half-maximum (continuum level + half depth).

    Returns
    -------
    left_edge : Optional[float]
        Wavelength at the left half-maximum crossing (or None if not found).
    right_edge : Optional[float]
        Wavelength at the right half-maximum crossing (or None if not found).
    """
    n = len(wavelength)
    left_edge: Optional[float] = None
    right_edge: Optional[float] = None

    # Search left of the peak for the first crossing of half_level
    for i in range(peak_idx - 1, 0, -1):
        if reflectance[i] >= half_level and reflectance[i - 1] < half_level:
            # Linear interpolation for sub-wavelength precision
            t = (half_level - reflectance[i - 1]) / (
                reflectance[i] - reflectance[i - 1]
            )
            left_edge = wavelength[i - 1] + t * (wavelength[i] - wavelength[i - 1])
            break
        if i == 0:
            break

    # Search right of the peak for the first crossing of half_level
    for i in range(peak_idx + 1, n - 1):
        if reflectance[i] >= half_level and reflectance[i + 1] < half_level:
            t = (half_level - reflectance[i]) / (
                reflectance[i + 1] - reflectance[i]
            )
            right_edge = wavelength[i] + t * (wavelength[i + 1] - wavelength[i])
            break
        if i == n - 1:
            break

    # Fall back to the contiguous finite-segment boundary when a half-max
    # crossing is not found on a side. This commonly happens when a band sits
    # at the edge of a measured segment (e.g. adjacent to a NaN gap). Using the
    # segment boundary keeps the edge feature physically bounded instead of NaN.
    if left_edge is None:
        # Find the start of the contiguous finite segment containing the peak
        seg_start = int(peak_idx)
        while seg_start > 0 and np.isfinite(reflectance[seg_start - 1]):
            seg_start -= 1
        left_edge = float(wavelength[seg_start])

    if right_edge is None:
        # Find the end of the contiguous finite segment containing the peak
        seg_end = int(peak_idx)
        while seg_end < n - 1 and np.isfinite(reflectance[seg_end + 1]):
            seg_end += 1
        right_edge = float(wavelength[seg_end])

    return left_edge, right_edge


def _local_continuum_level(
    wavelength: np.ndarray,
    reflectance: np.ndarray,
    peak_idx: int,
) -> float:
    """Estimate a local continuum (baseline) level for a band around its center.

    The continuum-removed spectrum may contain NaN gaps. This function finds
    the contiguous finite segment that contains the band center and uses the
    maximum finite reflectance within that segment as the local baseline.

    Because every detected band is a local minimum in reflectance, the local
    baseline (segment maximum) is guaranteed to be >= the band-minimum value,
    which yields a non-negative band depth. For a genuine absorption feature
    (a strict local minimum), the depth is strictly positive.

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array (nm).
    reflectance : np.ndarray
        Continuum-removed reflectance array (may contain NaN/Inf gaps).
    peak_idx : int
        Index of the band center (minimum reflectance).

    Returns
    -------
    float
        Local continuum (baseline) reflectance level.
    """
    n = len(reflectance)

    # Expand left to the start of the contiguous finite segment
    left = int(peak_idx)
    while left > 0 and np.isfinite(reflectance[left - 1]):
        left -= 1

    # Expand right to the end of the contiguous finite segment
    right = int(peak_idx)
    while right < n - 1 and np.isfinite(reflectance[right + 1]):
        right += 1

    segment = reflectance[left : right + 1]
    finite = segment[np.isfinite(segment)]
    if finite.size == 0:
        return 1.0

    return float(np.max(finite))


def calculate_band_features(
    wavelength: np.ndarray,
    reflectance: np.ndarray,
    peak_indices: np.ndarray,
    prominences: np.ndarray,
    widths_nm: np.ndarray,
) -> List[Dict[str, float]]:
    """Calculate absorption-band features for each detected band.

    For each band, computes:
        - center_nm     : wavelength at minimum reflectance
        - depth         : depth of absorption relative to continuum
        - width_nm      : Full Width at Half Maximum (FWHM)
        - area          : numerical integral of the absorption feature
        - left_edge     : left shoulder wavelength (half-max)
        - right_edge    : right shoulder wavelength (half-max)
        - asymmetry     : (left width) / (right width)
        - prominence    : prominence from scipy

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array (nm).
    reflectance : np.ndarray
        Continuum-removed reflectance array.
    peak_indices : np.ndarray
        Indices of detected band centers.
    prominences : np.ndarray
        Prominence of each band (from scipy).
    widths_nm : np.ndarray
        Width of each band in nm (from scipy).

    Returns
    -------
    List[Dict[str, float]]
        List of feature dictionaries, one per detected band.
    """
    band_features: List[Dict[str, float]] = []

    # NOTE: The continuum level is computed PER BAND using the local finite
    # segment that contains the band center (``_local_continuum_level``).
    #
    # Continuum-removed spectra are NOT guaranteed to be normalized to 1.0 in
    # this dataset. Reflectance can exceed 1.0 (residual artifacts) or sit well
    # below 1.0 (heavy absorption). A global continuum (e.g. a fixed 1.0 or a
    # 95th-percentile) can fall BELOW a band's local baseline when the spectrum
    # contains NaN gaps, producing zero/negative depths. Using the local segment
    # maximum guarantees a positive depth for every genuine absorption minimum.

    for peak_idx, prominence, width_nm in zip(peak_indices, prominences, widths_nm):
        center_nm = float(wavelength[peak_idx])
        band_min = float(reflectance[peak_idx])

        # Local continuum level for this band (max reflectance in the
        # contiguous finite segment containing the band center).
        continuum_level = _local_continuum_level(wavelength, reflectance, peak_idx)

        # Depth: continuum level minus band minimum
        depth = continuum_level - band_min
        if depth < 0:
            depth = 0.0  # guard against numerical artifacts

        # Half-maximum level (continuum level minus half the depth)
        half_level = continuum_level - 0.5 * depth

        # Find left/right half-maximum edges
        left_edge, right_edge = _find_half_max_bounds(
            wavelength, reflectance, peak_idx, half_level
        )

        # FWHM: use scipy width if available, else compute from edges
        if width_nm > 0 and np.isfinite(width_nm):
            fwhm = float(width_nm)
        elif left_edge is not None and right_edge is not None:
            fwhm = float(right_edge - left_edge)
        else:
            fwhm = float("nan")

        # Area: numerical integral of the absorption feature between edges.
        # The absorption feature is (continuum_level - reflectance).
        # Integrate over the band region (between left/right edges if found,
        # otherwise over a symmetric window around the peak).
        absorption = continuum_level - reflectance
        absorption = np.clip(absorption, 0.0, None)

        if left_edge is not None and right_edge is not None:
            # Restrict to the [left_edge, right_edge] wavelength range
            mask = (wavelength >= left_edge) & (wavelength <= right_edge)
            if np.any(mask):
                area = float(np.trapezoid(absorption[mask], wavelength[mask]))
            else:
                area = float("nan")
        else:
            # Fallback: integrate over a window bounded by the peak's
            # prominence base (use full width at base if available)
            # Use a symmetric window of width = 2 * fwhm if fwhm is valid
            if np.isfinite(fwhm) and fwhm > 0:
                half_window = fwhm
                mask = (wavelength >= center_nm - half_window) & (
                    wavelength <= center_nm + half_window
                )
                if np.any(mask):
                    area = float(np.trapezoid(absorption[mask], wavelength[mask]))
                else:
                    area = float("nan")
            else:
                area = float("nan")

        # Asymmetry: (left width) / (right width)
        if (
            left_edge is not None
            and right_edge is not None
            and center_nm > left_edge
            and right_edge > center_nm
        ):
            left_width = center_nm - left_edge
            right_width = right_edge - center_nm
            asymmetry = float(left_width / right_width) if right_width > 0 else float("nan")
        else:
            asymmetry = float("nan")

        band_features.append(
            {
                "center_nm": center_nm,
                "depth": float(depth),
                "width_nm": fwhm,
                "area": area,
                "left_edge": float(left_edge) if left_edge is not None else float("nan"),
                "right_edge": float(right_edge) if right_edge is not None else float("nan"),
                "asymmetry": asymmetry,
                "prominence": float(prominence),
            }
        )

    return band_features


def calculate_global_absorption_features(
    band_features: List[Dict[str, float]],
    spectral_range: float,
) -> Dict[str, float]:
    """Calculate global absorption features across all detected bands.

    Parameters
    ----------
    band_features : List[Dict[str, float]]
        List of per-band feature dictionaries.
    spectral_range : float
        Total wavelength range of the spectrum (max - min), used for band density.

    Returns
    -------
    Dict[str, float]
        Global absorption feature dictionary.
    """
    n_bands = len(band_features)

    if n_bands == 0:
        return {
            FEATURE_TOTAL_BANDS: 0.0,
            FEATURE_DEEPEST_BAND_CENTER: float("nan"),
            FEATURE_DEEPEST_BAND_DEPTH: float("nan"),
            FEATURE_LARGEST_BAND_AREA: float("nan"),
            FEATURE_MEAN_BAND_DEPTH: float("nan"),
            FEATURE_MEAN_BAND_WIDTH: float("nan"),
            FEATURE_MEAN_BAND_AREA: float("nan"),
            FEATURE_TOTAL_ABSORPTION_AREA: 0.0,
            FEATURE_BAND_DENSITY: 0.0,
            FEATURE_ABSORPTION_DEPTH_STD: float("nan"),
            FEATURE_ABSORPTION_WIDTH_STD: float("nan"),
        }

    depths = np.array([b["depth"] for b in band_features], dtype=float)
    widths = np.array([b["width_nm"] for b in band_features], dtype=float)
    areas = np.array([b["area"] for b in band_features], dtype=float)
    centers = np.array([b["center_nm"] for b in band_features], dtype=float)

    # Deepest band
    deepest_idx = int(np.nanargmax(depths)) if np.any(np.isfinite(depths)) else 0
    deepest_band_center = float(centers[deepest_idx])
    deepest_band_depth = float(depths[deepest_idx])

    # Largest area band
    largest_idx = int(np.nanargmax(areas)) if np.any(np.isfinite(areas)) else 0
    largest_band_area = float(areas[largest_idx])

    # Means (ignore NaN)
    mean_depth = float(np.nanmean(depths)) if np.any(np.isfinite(depths)) else float("nan")
    mean_width = float(np.nanmean(widths)) if np.any(np.isfinite(widths)) else float("nan")
    mean_area = float(np.nanmean(areas)) if np.any(np.isfinite(areas)) else float("nan")

    # Total absorption area
    total_area = float(np.nansum(areas))

    # Band density: number of bands per nm of spectral range
    band_density = float(n_bands / spectral_range) if spectral_range > 0 else 0.0

    # Standard deviations
    depth_std = float(np.nanstd(depths)) if np.any(np.isfinite(depths)) else float("nan")
    width_std = float(np.nanstd(widths)) if np.any(np.isfinite(widths)) else float("nan")

    return {
        FEATURE_TOTAL_BANDS: float(n_bands),
        FEATURE_DEEPEST_BAND_CENTER: deepest_band_center,
        FEATURE_DEEPEST_BAND_DEPTH: deepest_band_depth,
        FEATURE_LARGEST_BAND_AREA: largest_band_area,
        FEATURE_MEAN_BAND_DEPTH: mean_depth,
        FEATURE_MEAN_BAND_WIDTH: mean_width,
        FEATURE_MEAN_BAND_AREA: mean_area,
        FEATURE_TOTAL_ABSORPTION_AREA: total_area,
        FEATURE_BAND_DENSITY: band_density,
        FEATURE_ABSORPTION_DEPTH_STD: depth_std,
        FEATURE_ABSORPTION_WIDTH_STD: width_std,
    }


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------
def _quality_check_absorption(
    band_features: List[Dict[str, float]],
    wavelength: np.ndarray,
) -> Tuple[str, List[str]]:
    """Run quality control on the detected absorption bands.

    Checks:
        - missing values / NaN in band features
        - duplicated peaks (same center)
        - impossible widths (<= 0 or > spectral range)
        - negative band depths
        - zero-width bands

    Parameters
    ----------
    band_features : List[Dict[str, float]]
        List of per-band feature dictionaries.
    wavelength : np.ndarray
        Wavelength array.

    Returns
    -------
    flag : str
        One of ``GOOD``, ``WARNING``, ``FAILED``.
    issues : List[str]
        Human-readable list of detected issues.
    """
    issues: List[str] = []

    # A spectrum with no detected absorption bands is a valid measurement
    # (e.g. a featureless or single-hump spectrum). It is NOT a data-quality
    # failure, so it is classified as GOOD rather than WARNING. The remaining
    # WARNING/FAILED flags are reserved for spectra that DO have bands but
    # exhibit data-quality problems (non-finite depths, negative depths, etc.).
    if len(band_features) == 0:
        return "GOOD", ["No absorption bands detected"]

    spectral_range = float(np.max(wavelength) - np.min(wavelength)) if len(wavelength) > 1 else 0.0

    centers = [b["center_nm"] for b in band_features]
    depths = [b["depth"] for b in band_features]
    widths = [b["width_nm"] for b in band_features]

    # Core band features that, if non-finite, indicate genuine data corruption.
    # Missing left/right edges, asymmetry, or area are NOT fatal: they commonly
    # occur when a band sits at the edge of a measured segment (adjacent to a
    # NaN gap) and are treated as WARNING instead of FAILED.
    core_non_finite = sum(
        1
        for b in band_features
        if not np.isfinite(b["center_nm"]) or not np.isfinite(b["depth"])
    )
    if core_non_finite > 0:
        issues.append(f"{core_non_finite} bands have non-finite center/depth")

    # Count bands with non-finite edge/asymmetry/area (non-fatal, downgrade to WARNING)
    n_incomplete = sum(
        1
        for b in band_features
        if not (
            np.isfinite(b["left_edge"])
            and np.isfinite(b["right_edge"])
            and np.isfinite(b["asymmetry"])
            and np.isfinite(b["area"])
        )
    )
    if n_incomplete > 0:
        issues.append(f"{n_incomplete} bands have incomplete edge/asymmetry/area values")

    # Check for duplicated peaks
    if len(set(centers)) != len(centers):
        issues.append("Duplicated absorption band centers detected")

    # Check for impossible widths
    for w in widths:
        if np.isfinite(w) and (w <= 0 or w > spectral_range):
            issues.append(f"Impossible band width: {w:.2f} nm")
            break

    # Check for negative band depths
    for d in depths:
        if d < 0:
            issues.append(f"Negative band depth: {d:.4f}")
            break

    # Check for zero-width bands
    for w in widths:
        if np.isfinite(w) and w == 0:
            issues.append("Zero-width band detected")
            break

    # Determine flag
    if core_non_finite > 0 or any(d < 0 for d in depths):
        flag = "FAILED"
    elif issues:
        flag = "WARNING"
    else:
        flag = "GOOD"

    return flag, issues


# ---------------------------------------------------------------------------
# Visual validation
# ---------------------------------------------------------------------------
def _plot_validation(
    wavelength: np.ndarray,
    reflectance: np.ndarray,
    band_features: List[Dict[str, float]],
    spectrum_id: str,
    output_dir: Path = VALIDATION_DIR,
) -> Optional[Path]:
    """Save a validation figure for a single spectrum (debug mode).

    The figure shows:
        - the original continuum-removed spectrum
        - detected band centers
        - band widths (FWHM)
        - peak labels

    Parameters
    ----------
    wavelength : np.ndarray
        Wavelength array (nm).
    reflectance : np.ndarray
        Continuum-removed reflectance array.
    band_features : List[Dict[str, float]]
        List of per-band feature dictionaries.
    spectrum_id : str
        Spectrum identifier for the title / filename.
    output_dir : Path, optional
        Directory to save the figure.

    Returns
    -------
    Optional[Path]
        Path to the saved figure, or None if plotting failed.
    """
    if not _HAS_MATPLOTLIB:
        logger.warning("matplotlib not available; skipping validation plot")
        return None

    try:
        output_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(wavelength, reflectance, "k-", lw=0.8, label="Continuum-removed spectrum")

        for i, bf in enumerate(band_features, start=1):
            center = bf["center_nm"]
            depth = bf["depth"]
            width = bf["width_nm"]
            left_edge = bf["left_edge"]
            right_edge = bf["right_edge"]

            # Band center marker
            center_y = reflectance[
                int(np.argmin(np.abs(wavelength - center)))
            ]
            ax.plot(center, center_y, "ro", markersize=5)

            # Width span (FWHM)
            if np.isfinite(width) and width > 0:
                ax.axvspan(
                    center - 0.5 * width,
                    center + 0.5 * width,
                    color="red",
                    alpha=0.15,
                    lw=0,
                )

            # Left/right edges
            if np.isfinite(left_edge):
                ax.axvline(left_edge, color="blue", lw=0.5, ls="--", alpha=0.6)
            if np.isfinite(right_edge):
                ax.axvline(right_edge, color="blue", lw=0.5, ls="--", alpha=0.6)

            # Label
            ax.annotate(
                f"B{i}\n{center:.0f}nm",
                xy=(center, center_y),
                xytext=(center, center_y + 0.02),
                ha="center",
                fontsize=7,
                color="red",
            )

        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Continuum-removed reflectance")
        ax.set_title(f"Absorption band validation - {spectrum_id}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Sanitize filename
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in spectrum_id)
        out_path = output_dir / f"{safe_name}_absorption.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Validation figure saved to %s", out_path)
        return out_path
    except Exception as exc:  # noqa: BLE001 - plotting is optional
        logger.warning("Failed to create validation plot for %s: %s", spectrum_id, exc)
        return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def process_all_spectra(
    continuum_removed_dir: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    debug_mode: bool = DEBUG_MODE,
) -> pd.DataFrame:
    """Process all continuum-removed spectra and build the absorption feature table.

    Parameters
    ----------
    continuum_removed_dir : Path, optional
        Path to the continuum-removed spectra directory.
    metadata_path : Path, optional
        Path to the metadata CSV.
    debug_mode : bool, optional
        If True, save validation figures to ``reports/absorption_validation``.

    Returns
    -------
    pd.DataFrame
        Feature table with columns:
        ``spectrum_id``, ``mineral_name``, ``source_library``,
        global absorption features, per-band features (up to 10 bands),
        and ``absorption_quality_flag``.
    """
    metadata = load_metadata(metadata_path)
    spectrum_files = find_spectrum_files(continuum_removed_dir)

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

        # Normalize the continuum-removed reflectance so the continuum baseline
        # sits at ~1.0. The raw ``data/continuum_removed`` parquet files are NOT
        # reliably normalized (values can reach into the thousands), which makes
        # band depths physically meaningless and a fixed prominence threshold
        # (0.01) inconsistent across spectra. Dividing by a robust continuum
        # estimate (95th percentile) makes depths comparable and detection
        # consistent. NaN/Inf gaps are preserved and handled downstream.
        reflectance = _normalize_to_continuum(reflectance)

        # Detect absorption bands.
        #
        # NOTE: We intentionally do NOT interpolate across NaN gaps here.
        # Continuum-removed spectra frequently contain NaN regions where the
        # instrument recorded no data or the continuum removal produced
        # undefined values. Linear interpolation across these gaps would
        # invent artificial absorption features that do not correspond to
        # real mineral absorptions. ``detect_absorption_bands`` and
        # ``calculate_band_features`` both operate on contiguous finite
        # segments and handle NaN gaps correctly.
        peak_indices, prominences, widths_nm = detect_absorption_bands(
            wavelength, reflectance
        )

        # Spike-robust fallback: If the standard normalization detects no bands
        # but the spectrum contains extreme spikes (max >> 95th percentile),
        # those spikes are inflating the 95th-percentile continuum estimate,
        # pushing the true baseline far below 1.0 and suppressing genuine
        # absorption minima in the inverted signal. Re-normalize using a median
        # baseline with hard clipping so the spikes no longer dominate, then
        # re-detect. This only triggers when the standard path found nothing,
        # so well-behaved spectra are completely unaffected.
        fallback_used = False
        if len(peak_indices) == 0 and _is_spiky(reflectance):
            reflectance_fb = _median_clip_normalize(reflectance)
            peak_indices, prominences, widths_nm = detect_absorption_bands(
                wavelength, reflectance_fb
            )
            if len(peak_indices) > 0:
                fallback_used = True
                # Use the spike-robust normalized reflectance for feature
                # calculation so depths are physically plausible.
                reflectance = reflectance_fb
                logger.debug(
                    "Spike-robust fallback recovered %d bands for %s",
                    len(peak_indices),
                    spectrum_id,
                )

        # Calculate per-band features
        band_features = calculate_band_features(
            wavelength, reflectance, peak_indices, prominences, widths_nm
        )

        # Rank bands by prominence (strongest first) and keep top MAX_BANDS
        if band_features:
            band_features.sort(key=lambda b: b["prominence"], reverse=True)
            band_features = band_features[:MAX_BANDS]

        # Quality control
        flag, issues = _quality_check_absorption(band_features, wavelength)
        if issues:
            logger.warning("QC issues for %s: %s", spectrum_id, "; ".join(issues))

        # Build row
        row: Dict = {
            SPECTRUM_ID_COLUMN: spectrum_id,
            MINERAL_NAME_COLUMN: mineral_name,
            SOURCE_LIBRARY_COLUMN: source_library,
        }

        # Global features
        spectral_range = (
            float(np.max(wavelength) - np.min(wavelength))
            if len(wavelength) > 1
            else 0.0
        )
        global_features = calculate_global_absorption_features(
            band_features, spectral_range
        )
        row.update(global_features)

        # Per-band features (up to 10, NaN-padded)
        for band_idx in range(1, MAX_BANDS + 1):
            if band_idx <= len(band_features):
                bf = band_features[band_idx - 1]
                row[f"band_{band_idx:02d}_{BAND_CENTER_SUFFIX}"] = bf["center_nm"]
                row[f"band_{band_idx:02d}_{BAND_DEPTH_SUFFIX}"] = bf["depth"]
                row[f"band_{band_idx:02d}_{BAND_WIDTH_SUFFIX}"] = bf["width_nm"]
                row[f"band_{band_idx:02d}_{BAND_AREA_SUFFIX}"] = bf["area"]
                row[f"band_{band_idx:02d}_{BAND_LEFT_EDGE_SUFFIX}"] = bf["left_edge"]
                row[f"band_{band_idx:02d}_{BAND_RIGHT_EDGE_SUFFIX}"] = bf["right_edge"]
                row[f"band_{band_idx:02d}_{BAND_ASYMMETRY_SUFFIX}"] = bf["asymmetry"]
                row[f"band_{band_idx:02d}_{BAND_PROMINENCE_SUFFIX}"] = bf["prominence"]
            else:
                row[f"band_{band_idx:02d}_{BAND_CENTER_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_DEPTH_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_WIDTH_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_AREA_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_LEFT_EDGE_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_RIGHT_EDGE_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_ASYMMETRY_SUFFIX}"] = float("nan")
                row[f"band_{band_idx:02d}_{BAND_PROMINENCE_SUFFIX}"] = float("nan")

        row[FEATURE_QUALITY_FLAG] = flag
        rows.append(row)

        # Optional debug visualization
        if debug_mode:
            _plot_validation(wavelength, reflectance, band_features, spectrum_id)

        if idx % 50 == 0 or idx == len(spectrum_files):
            logger.info("Processed %d/%d spectra", idx, len(spectrum_files))

    if unmatched_files:
        logger.warning(
            "Could not match %d spectra to metadata: %s",
            len(unmatched_files),
            ", ".join(unmatched_files[:10])
            + ("..." if len(unmatched_files) > 10 else ""),
        )

    feature_table = pd.DataFrame(rows)

    # Ensure consistent column ordering
    first_columns = [SPECTRUM_ID_COLUMN, MINERAL_NAME_COLUMN, SOURCE_LIBRARY_COLUMN]
    global_columns = [
        FEATURE_TOTAL_BANDS,
        FEATURE_DEEPEST_BAND_CENTER,
        FEATURE_DEEPEST_BAND_DEPTH,
        FEATURE_LARGEST_BAND_AREA,
        FEATURE_MEAN_BAND_DEPTH,
        FEATURE_MEAN_BAND_WIDTH,
        FEATURE_MEAN_BAND_AREA,
        FEATURE_TOTAL_ABSORPTION_AREA,
        FEATURE_BAND_DENSITY,
        FEATURE_ABSORPTION_DEPTH_STD,
        FEATURE_ABSORPTION_WIDTH_STD,
    ]
    band_columns: List[str] = []
    for band_idx in range(1, MAX_BANDS + 1):
        band_columns.extend(
            [
                f"band_{band_idx:02d}_{BAND_CENTER_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_DEPTH_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_WIDTH_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_AREA_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_LEFT_EDGE_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_RIGHT_EDGE_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_ASYMMETRY_SUFFIX}",
                f"band_{band_idx:02d}_{BAND_PROMINENCE_SUFFIX}",
            ]
        )

    ordered_columns = (
        first_columns + global_columns + band_columns + [FEATURE_QUALITY_FLAG]
    )
    feature_table = feature_table.reindex(columns=ordered_columns)

    logger.info(
        "Feature table created: %d rows x %d columns", *feature_table.shape
    )
    return feature_table


def save_feature_table(
    feature_table: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Save the absorption feature table to a CSV file.

    Parameters
    ----------
    feature_table : pd.DataFrame
        The feature table to save.
    output_path : Path, optional
        Output CSV path. If None, uses ``features/processed_feature_table_absorption.csv``.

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
    """Run the full absorption feature extraction pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract absorption-band features from continuum-removed spectra."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save validation figures to reports/absorption_validation",
    )
    args = parser.parse_args()

    feature_table = process_all_spectra(debug_mode=args.debug)
    save_feature_table(feature_table)


if __name__ == "__main__":
    main()
