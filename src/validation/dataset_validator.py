"""Dataset Validator - Final Quality Assurance (QA) stage before machine learning.

This module validates the complete machine learning dataset for mineral spectroscopy
before any feature selection or model training. It inspects, validates, summarizes,
and reports on the dataset without ever modifying the original processed feature table.

Why this module matters:
The processed feature table is the single accepted input for machine learning workflows.
Before training any model, researchers must verify that the dataset is structurally sound,
free of critical defects, and well-characterized. This validator provides a comprehensive,
reproducible audit of dataset quality so that downstream modeling decisions are made on
trustworthy data.

What this module does NOT do:
- It does NOT normalize or scale features.
- It does NOT perform PCA or any dimensionality reduction.
- It does NOT perform feature selection.
- It does NOT train machine learning models.
- It does NOT modify the original processed_feature_table.csv.
- It does NOT overwrite any existing files.

How to use:
    python -m src.validation.dataset_validator
    python -m src.validation.dataset_validator --export-clean
    python -m src.validation.dataset_validator --variance-threshold 1e-6 --correlation-threshold 0.9

Outputs (all written to reports/):
    - dataset_validation_report.md   : Human-readable markdown report
    - feature_statistics.csv         : Per-feature descriptive statistics
    - missing_values.csv             : Missing value counts and percentages per feature
    - correlated_features.csv        : Highly correlated feature pairs
    - constant_features.csv          : Features with only one unique value
    - low_variance_features.csv      : Features below the variance threshold
    - outlier_summary.csv            : Outlier counts per feature (Z-score and IQR)
    - dataset_summary.json           : Machine-readable summary of all validation results
    - validation/*.png               : Visual reports (matplotlib only)

Optional export (--export-clean):
    - features/validated_feature_table.csv : Cleaned copy with only critical-failure rows removed.
      Feature values are NEVER modified. Only rows with missing spectrum_id, duplicate
      spectrum_id, or completely empty rows are removed. All removals are logged.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless report generation
import matplotlib.pyplot as plt
from scipy import stats

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PRIMARY_KEY = "spectrum_id"
TARGET_COLUMN = "mineral_name"
DEFAULT_VARIANCE_THRESHOLD = 1e-8
DEFAULT_CORRELATION_THRESHOLD = 0.95
ZSCORE_THRESHOLD = 3.0
IQR_MULTIPLIER = 1.5

# Quality score weights (must sum to 1.0)
QUALITY_WEIGHTS = {
    "missing_values": 0.25,
    "duplicated_rows": 0.20,
    "duplicated_features": 0.20,
    "constant_features": 0.15,
    "invalid_data_types": 0.10,
    "outlier_rate": 0.10,
}


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------


def load_dataset(
    base_dir: Path | str = Path.cwd(),
    input_file: Path | str | None = None,
) -> pd.DataFrame:
    """Load the processed feature table from disk.

    Why this matters:
    The processed feature table is the canonical input for all downstream machine
    learning. Loading it correctly (with spectrum_id as a string) ensures that
    primary key validation is meaningful and that no accidental type coercion
    occurs during import.

    Args:
        base_dir: Project root directory.
        input_file: Optional explicit path to the input CSV. If None, uses
            features/processed_feature_table.csv under base_dir.

    Returns:
        The loaded DataFrame with spectrum_id read as string.

    Raises:
        FileNotFoundError: If the input file does not exist.
    """
    base_dir = Path(base_dir)
    if input_file is None:
        input_file = base_dir / "features" / "processed_feature_table.csv"
    input_path = Path(input_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Processed feature table not found: {input_path}")

    logger.info("Loading dataset from %s", input_path)
    df = pd.read_csv(input_path, dtype={PRIMARY_KEY: str})
    logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Validation Check 1: Primary Key
# ---------------------------------------------------------------------------


def validate_primary_key(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate the primary key (spectrum_id) integrity.

    Why this matters:
    spectrum_id is the canonical identifier for each measured spectrum. A valid
    primary key guarantees that every row represents a unique, identifiable
    spectrum. Duplicate or missing IDs would cause silent data corruption in
    downstream operations (merges, joins, train/test splits).

    What constitutes failure:
    - spectrum_id column is missing entirely.
    - Any spectrum_id is NaN/empty.
    - Any spectrum_id appears more than once.

    How to interpret:
    Any failure here is critical and must be resolved before modeling. The
    validated_feature_table.csv export (with --export-clean) removes rows with
    missing or duplicate spectrum_ids.
    """
    result: Dict[str, Any] = {
        "column_exists": PRIMARY_KEY in df.columns,
        "total_rows": len(df),
        "unique_ids": 0,
        "missing_ids": 0,
        "duplicate_ids": 0,
        "duplicate_id_list": [],
        "missing_id_list": [],
        "passed": False,
    }

    if not result["column_exists"]:
        logger.error("Primary key column '%s' is missing from the dataset.", PRIMARY_KEY)
        return result

    ids = df[PRIMARY_KEY].astype(str).str.strip()

    # Missing IDs (NaN, empty string, or "nan")
    missing_mask = ids.isna() | (ids == "") | (ids.str.lower() == "nan")
    result["missing_ids"] = int(missing_mask.sum())
    result["missing_id_list"] = df.loc[missing_mask, PRIMARY_KEY].astype(str).tolist()[:20]

    # Duplicate IDs
    duplicate_mask = ids.duplicated(keep=False) & ~missing_mask
    result["duplicate_ids"] = int(duplicate_mask.sum())
    result["duplicate_id_list"] = sorted(ids[duplicate_mask].unique().tolist())[:20]

    result["unique_ids"] = int(ids[~missing_mask].nunique())

    result["passed"] = result["missing_ids"] == 0 and result["duplicate_ids"] == 0

    if result["passed"]:
        logger.info("Primary key validation passed: %d unique spectrum_ids.", result["unique_ids"])
    else:
        logger.warning(
            "Primary key validation FAILED: %d missing IDs, %d duplicate IDs.",
            result["missing_ids"],
            result["duplicate_ids"],
        )

    return result


# ---------------------------------------------------------------------------
# Validation Check 2: Missing Values
# ---------------------------------------------------------------------------


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze missing values per feature.

    Why this matters:
    Missing values can bias statistical summaries, break certain algorithms,
    and reduce effective sample size. Understanding the pattern of missingness
    (which features, how much) is essential before deciding on imputation
    strategies or algorithm selection.

    What constitutes failure:
    There is no absolute failure threshold; instead, this report provides the
    information needed to make informed decisions. Features with very high
    missing percentages (e.g., >50%) may be candidates for exclusion in the
    feature selection stage.

    How to interpret:
    The output table lists each feature with its missing count and percentage.
    Researchers should look for:
    - Features with high missing percentages (potential exclusion candidates).
    - Systematic missingness patterns (e.g., all band_XX features missing for
      spectra with few absorption bands - this is expected and informative).
    """
    missing_count = df.isna().sum()
    missing_percent = (missing_count / len(df) * 100).round(4)

    result = pd.DataFrame(
        {
            "feature": missing_count.index,
            "missing_count": missing_count.values,
            "missing_percent": missing_percent.values,
        }
    )
    result = result[result["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation Check 3: Data Types
# ---------------------------------------------------------------------------


def analyze_data_types(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze and verify data types of all columns.

    Why this matters:
    Correct data types are essential for meaningful statistical analysis and
    model training. Numeric features must be numeric; categorical features must
    be categorical. Incorrect types (e.g., numbers stored as strings) would
    silently break computations or produce incorrect results.

    What constitutes failure:
    - A column expected to be numeric is stored as object/string.
    - Unexpected object columns that should be numeric.
    - Boolean columns stored as integers or objects.

    How to interpret:
    The report lists each column's detected type and flags any unexpected
    object columns. Researchers should verify that flagged columns are
    genuinely categorical and not mis-typed numeric data.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()

    # Detect unexpected object columns that look numeric
    unexpected_object_cols = []
    for col in categorical_cols:
        sample = df[col].dropna().astype(str).str.strip()
        sample = sample[sample != ""]
        if len(sample) > 0:
            # Check if the column looks numeric (e.g., "123.45")
            try:
                pd.to_numeric(sample)
                unexpected_object_cols.append(col)
            except (ValueError, TypeError):
                pass

    type_summary = {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "boolean_columns": bool_cols,
        "unexpected_object_columns": unexpected_object_cols,
        "column_type_map": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "passed": len(unexpected_object_cols) == 0,
    }

    if unexpected_object_cols:
        logger.warning(
            "Unexpected object columns that appear numeric: %s",
            unexpected_object_cols,
        )

    return type_summary


# ---------------------------------------------------------------------------
# Validation Check 4: Infinite Values
# ---------------------------------------------------------------------------


def detect_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
    """Detect infinite (+inf, -inf) and NaN values.

    Why this matters:
    Infinite values are almost always the result of division by zero or
    overflow in feature computation. They can crash algorithms or produce
    meaningless results. NaN values indicate missing data.

    What constitutes failure:
    Any +inf or -inf value in a numeric column is a critical defect that
    must be investigated. NaN values are handled separately in the missing
    values analysis.

    How to interpret:
    The output table lists each numeric column with counts of +inf, -inf,
    and NaN values. Columns with infinite values should be investigated at
    the source (feature computation) before modeling.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    result_rows = []

    for col in numeric_df.columns:
        series = numeric_df[col]
        pos_inf = int((series == np.inf).sum())
        neg_inf = int((series == -np.inf).sum())
        nan_count = int(series.isna().sum())
        if pos_inf > 0 or neg_inf > 0 or nan_count > 0:
            result_rows.append(
                {
                    "feature": col,
                    "positive_inf_count": pos_inf,
                    "negative_inf_count": neg_inf,
                    "nan_count": nan_count,
                    "total_invalid": pos_inf + neg_inf + nan_count,
                }
            )

    result = pd.DataFrame(result_rows)
    if result.empty:
        result = pd.DataFrame(
            columns=["feature", "positive_inf_count", "negative_inf_count", "nan_count", "total_invalid"]
        )
    return result


# ---------------------------------------------------------------------------
# Validation Check 5: Duplicated Features
# ---------------------------------------------------------------------------


def detect_duplicate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Detect columns that are identical (duplicated features).

    Why this matters:
    Identical columns provide redundant information. They inflate the feature
    space, increase computational cost, and can cause numerical instability in
    models (e.g., perfect multicollinearity in linear models). Identifying them
    allows researchers to make informed decisions during feature selection.

    What constitutes failure:
    Two or more columns with exactly the same values across all rows.

    How to interpret:
    The output table lists pairs of identical features. Researchers should
    decide which of each pair to retain during feature selection. This module
    does NOT remove them - it only reports.
    """
    duplicate_pairs = []
    columns = df.columns.tolist()

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            col_a, col_b = columns[i], columns[j]
            if df[col_a].equals(df[col_b]):
                duplicate_pairs.append(
                    {
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "identical": True,
                    }
                )

    result = pd.DataFrame(duplicate_pairs)
    if result.empty:
        result = pd.DataFrame(columns=["feature_a", "feature_b", "identical"])
    return result


# ---------------------------------------------------------------------------
# Validation Check 6: Constant Features
# ---------------------------------------------------------------------------


def detect_constant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Find columns containing only one unique value.

    Why this matters:
    Constant features provide zero information for machine learning - they
    cannot help discriminate between classes because every sample has the
    same value. They add noise and computational overhead.

    What constitutes failure:
    A column with only one unique non-NaN value.

    How to interpret:
    The output table lists all constant features. These are prime candidates
    for removal during feature selection. This module does NOT remove them -
    it only reports.
    """
    constant_cols = []
    for col in df.columns:
        unique_values = df[col].dropna().unique()
        if len(unique_values) <= 1:
            constant_cols.append(
                {
                    "feature": col,
                    "unique_value": (
                        str(unique_values[0]) if len(unique_values) == 1 else "all NaN"
                    ),
                    "nunique": len(unique_values),
                }
            )

    result = pd.DataFrame(constant_cols)
    if result.empty:
        result = pd.DataFrame(columns=["feature", "unique_value", "nunique"])
    return result


# ---------------------------------------------------------------------------
# Validation Check 7: Low Variance Features
# ---------------------------------------------------------------------------


def detect_low_variance_features(
    df: pd.DataFrame, threshold: float = DEFAULT_VARIANCE_THRESHOLD
) -> pd.DataFrame:
    """Flag features with variance below a configurable threshold.

    Why this matters:
    Low-variance features carry very little information. A feature that barely
    varies across samples cannot help distinguish between classes. The default
    threshold of 1e-8 catches features that are effectively constant (within
    floating-point precision).

    What constitutes failure:
    Variance < threshold. The default threshold (1e-8) is extremely permissive
    and only flags features that are essentially constant.

    How to interpret:
    The output table lists each low-variance feature with its variance value.
    Researchers may want to use a more aggressive threshold (e.g., 1e-4) during
    feature selection. This module does NOT remove these features - it only reports.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    variances = numeric_df.var(numeric_only=True, skipna=True)

    low_variance = variances[variances < threshold].reset_index()
    low_variance.columns = ["feature", "variance"]
    low_variance["below_threshold"] = True
    low_variance["threshold"] = threshold

    return low_variance


# ---------------------------------------------------------------------------
# Validation Check 8: Feature Distributions
# ---------------------------------------------------------------------------


def compute_feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for every numerical feature.

    Why this matters:
    Understanding the distribution of each feature is fundamental to data
    quality assessment. Skewness and kurtosis reveal non-normality that may
    affect model assumptions. Min/max/range reveal potential data entry errors
    or extreme values.

    What constitutes failure:
    No absolute failure - this is a descriptive report. However, extreme values
    or unexpected ranges may indicate data quality issues that warrant
    investigation.

    How to interpret:
    The output table provides min, max, mean, median, std, 25th/75th percentiles,
    skewness, and kurtosis for each numeric feature. Researchers should look for:
    - Features with extreme skewness (|skew| > 3) that may need transformation.
    - Features with min/max values outside physically plausible ranges.
    - Features with zero standard deviation (constant features).
    """
    numeric_df = df.select_dtypes(include=[np.number])

    stats_rows = []
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if len(series) == 0:
            stats_rows.append(
                {
                    "feature": col,
                    "count": 0,
                    "min": np.nan,
                    "max": np.nan,
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "skewness": np.nan,
                    "kurtosis": np.nan,
                }
            )
            continue

        stats_rows.append(
            {
                "feature": col,
                "count": len(series),
                "min": series.min(),
                "max": series.max(),
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(),
                "q25": series.quantile(0.25),
                "q75": series.quantile(0.75),
                "skewness": series.skew(),
                "kurtosis": series.kurtosis(),
            }
        )

    return pd.DataFrame(stats_rows)


# ---------------------------------------------------------------------------
# Validation Check 9: Correlation Analysis
# ---------------------------------------------------------------------------


def compute_correlations(
    df: pd.DataFrame, threshold: float = DEFAULT_CORRELATION_THRESHOLD
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson correlation matrix and find highly correlated pairs.

    Why this matters:
    Highly correlated features (|r| > 0.95) provide redundant information.
    They can cause multicollinearity issues in regression models and inflate
    the importance of certain feature groups. Identifying them helps
    researchers make informed feature selection decisions.

    What constitutes failure:
    Pairs with |correlation| > threshold (default 0.95). This is a strong
    indication of redundancy.

    How to interpret:
    The output table lists each highly correlated pair with its correlation
    coefficient. Researchers should consider retaining only one feature from
    each pair during feature selection. This module does NOT remove either
    feature - it only reports.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr(method="pearson")

    # Find pairs above threshold
    pairs = []
    columns = corr_matrix.columns.tolist()
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            col_a, col_b = columns[i], columns[j]
            corr_value = corr_matrix.iloc[i, j]
            if not np.isnan(corr_value) and abs(corr_value) > threshold:
                pairs.append(
                    {
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "correlation": round(corr_value, 6),
                        "abs_correlation": round(abs(corr_value), 6),
                    }
                )

    pairs_df = pd.DataFrame(pairs)
    if pairs_df.empty:
        pairs_df = pd.DataFrame(columns=["feature_a", "feature_b", "correlation", "abs_correlation"])
    else:
        pairs_df = pairs_df.sort_values("abs_correlation", ascending=False).reset_index(drop=True)

    return corr_matrix, pairs_df


# ---------------------------------------------------------------------------
# Validation Check 10: Outlier Detection
# ---------------------------------------------------------------------------


def detect_outliers(
    df: pd.DataFrame,
    zscore_threshold: float = ZSCORE_THRESHOLD,
    iqr_multiplier: float = IQR_MULTIPLIER,
) -> pd.DataFrame:
    """Detect outliers using Z-score and IQR methods.

    Why this matters:
    Outliers can disproportionately influence model training, especially for
    distance-based and variance-based algorithms. Detecting them allows
    researchers to understand data quality and decide on appropriate handling
    strategies (e.g., robust scaling, winsorization, or exclusion).

    What constitutes failure:
    No absolute failure - this is a descriptive report. However, features with
    very high outlier percentages (>5%) may warrant investigation.

    How to interpret:
    The output table lists each numeric feature with outlier counts and
    percentages from both methods. The two methods may disagree - Z-score
    assumes normality while IQR is distribution-free. Researchers should
    consider both when assessing data quality.

    Note: This module NEVER removes rows. It only reports.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    result_rows = []

    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if len(series) < 4:  # Too few samples for meaningful outlier detection
            continue

        # Method 1: Z-score
        z_scores = np.abs(stats.zscore(series))
        zscore_outliers = int((z_scores > zscore_threshold).sum())

        # Method 2: IQR
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - iqr_multiplier * iqr
        upper_bound = q3 + iqr_multiplier * iqr
        iqr_outliers = int(((series < lower_bound) | (series > upper_bound)).sum())

        total = len(series)
        result_rows.append(
            {
                "feature": col,
                "total_samples": total,
                "zscore_outliers": zscore_outliers,
                "zscore_outlier_percent": round(zscore_outliers / total * 100, 4),
                "iqr_outliers": iqr_outliers,
                "iqr_outlier_percent": round(iqr_outliers / total * 100, 4),
                "max_outlier_percent": round(
                    max(zscore_outliers, iqr_outliers) / total * 100, 4
                ),
            }
        )

    result = pd.DataFrame(result_rows)
    if result.empty:
        result = pd.DataFrame(
            columns=[
                "feature",
                "total_samples",
                "zscore_outliers",
                "zscore_outlier_percent",
                "iqr_outliers",
                "iqr_outlier_percent",
                "max_outlier_percent",
            ]
        )
    return result


# ---------------------------------------------------------------------------
# Validation Check 11: Class Balance
# ---------------------------------------------------------------------------


def analyze_class_distribution(df: pd.DataFrame, target: str = TARGET_COLUMN) -> pd.DataFrame:
    """Analyze the distribution of samples across target classes.

    Why this matters:
    Class imbalance is a critical issue in classification. If one mineral class
    has hundreds of samples while another has only a few, the model will be
    biased toward the majority class. Understanding the class distribution is
    essential for choosing appropriate modeling strategies (e.g., class weights,
    resampling, or evaluation metrics).

    What constitutes failure:
    No absolute failure threshold, but severe imbalance (e.g., a class with
    <5% of samples) should be noted and addressed in the modeling stage.

    How to interpret:
    The output table lists each mineral class with its sample count and
    percentage. Researchers should look for:
    - Classes with very few samples (potential difficulty in training).
    - Highly imbalanced distributions that may require special handling.
    """
    if target not in df.columns:
        logger.warning("Target column '%s' not found in dataset.", target)
        return pd.DataFrame(columns=["class", "count", "percentage"])

    counts = df[target].value_counts()
    percentages = (counts / len(df) * 100).round(4)

    result = pd.DataFrame(
        {
            "class": counts.index,
            "count": counts.values,
            "percentage": percentages.values,
        }
    )
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation Check 12: Quality Score
# ---------------------------------------------------------------------------

# Quality Score Formula Documentation:
#
# The dataset quality score is a weighted composite measure between 0 and 100,
# where 100 represents a perfect dataset. Each component contributes a penalty
# based on the proportion of issues detected. The formula is:
#
#   quality_score = 100 * (1 - weighted_penalty)
#
# where:
#   weighted_penalty = sum(weight_i * penalty_i) for each component i
#
# Components and their weights:
#   1. Missing values (25%): penalty = mean(missing_percent / 100) across all features
#   2. Duplicated rows (20%): penalty = duplicate_rows / total_rows
#   3. Duplicated features (20%): penalty = duplicate_pairs / total_feature_pairs
#   4. Constant features (15%): penalty = constant_features / total_features
#   5. Invalid data types (10%): penalty = unexpected_object_columns / total_columns
#   6. Outlier rate (10%): penalty = mean(max_outlier_percent / 100) across features
#
# Each penalty is normalized to [0, 1] and weighted. The final score is
# clamped to [0, 100].


def calculate_dataset_quality_score(
    df: pd.DataFrame,
    missing_values: pd.DataFrame,
    duplicate_features: pd.DataFrame,
    constant_features: pd.DataFrame,
    data_types: Dict[str, Any],
    outlier_summary: pd.DataFrame,
) -> Dict[str, Any]:
    """Calculate an overall dataset quality score between 0 and 100.

    Why this matters:
    A single, interpretable quality score provides a quick summary of dataset
    health. It allows researchers to track data quality over time and compare
    different versions of the dataset.

    What constitutes failure:
    Scores below 70 indicate significant data quality issues that should be
    addressed before modeling. Scores above 90 indicate a healthy dataset.

    How to interpret:
    The score is a weighted composite. The breakdown of each component's
    penalty is provided so researchers can see which areas are most
    problematic.

    Formula (documented above in module docstring):
    quality_score = 100 * (1 - sum(weight_i * penalty_i))
    """
    total_rows = len(df)
    total_columns = df.shape[1]

    # Component 1: Missing values penalty (25%)
    if len(missing_values) > 0:
        missing_penalty = float(missing_values["missing_percent"].mean() / 100.0)
    else:
        missing_penalty = 0.0

    # Component 2: Duplicated rows penalty (20%)
    duplicate_rows = int(df.duplicated().sum())
    duplicated_rows_penalty = duplicate_rows / total_rows if total_rows > 0 else 0.0

    # Component 3: Duplicated features penalty (20%)
    total_feature_pairs = total_columns * (total_columns - 1) / 2
    if total_feature_pairs > 0:
        duplicated_features_penalty = len(duplicate_features) / total_feature_pairs
    else:
        duplicated_features_penalty = 0.0

    # Component 4: Constant features penalty (15%)
    constant_features_penalty = (
        len(constant_features) / total_columns if total_columns > 0 else 0.0
    )

    # Component 5: Invalid data types penalty (10%)
    unexpected_cols = data_types.get("unexpected_object_columns", [])
    invalid_types_penalty = (
        len(unexpected_cols) / total_columns if total_columns > 0 else 0.0
    )

    # Component 6: Outlier rate penalty (10%)
    if len(outlier_summary) > 0:
        outlier_penalty = float(outlier_summary["max_outlier_percent"].mean() / 100.0)
    else:
        outlier_penalty = 0.0

    # Weighted penalty
    weighted_penalty = (
        QUALITY_WEIGHTS["missing_values"] * missing_penalty
        + QUALITY_WEIGHTS["duplicated_rows"] * duplicated_rows_penalty
        + QUALITY_WEIGHTS["duplicated_features"] * duplicated_features_penalty
        + QUALITY_WEIGHTS["constant_features"] * constant_features_penalty
        + QUALITY_WEIGHTS["invalid_data_types"] * invalid_types_penalty
        + QUALITY_WEIGHTS["outlier_rate"] * outlier_penalty
    )

    quality_score = max(0.0, min(100.0, 100.0 * (1.0 - weighted_penalty)))

    result = {
        "dataset_quality_score": round(quality_score, 2),
        "weighted_penalty": round(weighted_penalty, 6),
        "components": {
            "missing_values": {
                "weight": QUALITY_WEIGHTS["missing_values"],
                "penalty": round(missing_penalty, 6),
                "weighted_penalty": round(
                    QUALITY_WEIGHTS["missing_values"] * missing_penalty, 6
                ),
            },
            "duplicated_rows": {
                "weight": QUALITY_WEIGHTS["duplicated_rows"],
                "penalty": round(duplicated_rows_penalty, 6),
                "weighted_penalty": round(
                    QUALITY_WEIGHTS["duplicated_rows"] * duplicated_rows_penalty, 6
                ),
                "duplicate_row_count": duplicate_rows,
            },
            "duplicated_features": {
                "weight": QUALITY_WEIGHTS["duplicated_features"],
                "penalty": round(duplicated_features_penalty, 6),
                "weighted_penalty": round(
                    QUALITY_WEIGHTS["duplicated_features"] * duplicated_features_penalty, 6
                ),
                "duplicate_pair_count": len(duplicate_features),
            },
            "constant_features": {
                "weight": QUALITY_WEIGHTS["constant_features"],
                "penalty": round(constant_features_penalty, 6),
                "weighted_penalty": round(
                    QUALITY_WEIGHTS["constant_features"] * constant_features_penalty, 6
                ),
                "constant_feature_count": len(constant_features),
            },
            "invalid_data_types": {
                "weight": QUALITY_WEIGHTS["invalid_data_types"],
                "penalty": round(invalid_types_penalty, 6),
                "weighted_penalty": round(
                    QUALITY_WEIGHTS["invalid_data_types"] * invalid_types_penalty, 6
                ),
                "unexpected_object_count": len(unexpected_cols),
            },
            "outlier_rate": {
                "weight": QUALITY_WEIGHTS["outlier_rate"],
                "penalty": round(outlier_penalty, 6),
                "weighted_penalty": round(
                    QUALITY_WEIGHTS["outlier_rate"] * outlier_penalty, 6
                ),
            },
        },
        "formula": (
            "quality_score = 100 * (1 - sum(weight_i * penalty_i)) where "
            "weights are: missing_values=0.25, duplicated_rows=0.20, "
            "duplicated_features=0.20, constant_features=0.15, "
            "invalid_data_types=0.10, outlier_rate=0.10"
        ),
    }

    logger.info("Dataset quality score: %.2f / 100", quality_score)
    return result


# ---------------------------------------------------------------------------
# Validation Check 13: Memory Analysis
# ---------------------------------------------------------------------------


def analyze_memory_usage(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute memory usage of the dataset.

    Why this matters:
    Understanding memory usage helps researchers plan for model training
    resource requirements. Large datasets may require chunked processing or
    memory-efficient data types.

    What constitutes failure:
    No absolute failure - this is an informational report. However, datasets
    that exceed available RAM will cause crashes during model training.

    How to interpret:
    The report provides total memory usage, per-column memory usage, and the
    largest columns by memory footprint. Researchers can use this to plan
    resource allocation for training.
    """
    memory_usage = df.memory_usage(deep=True)
    total_bytes = int(memory_usage.sum())
    total_mb = total_bytes / (1024 * 1024)

    # Per-column memory
    column_memory = pd.DataFrame(
        {
            "column": memory_usage.index,
            "memory_bytes": memory_usage.values,
            "memory_mb": (memory_usage.values / (1024 * 1024)).round(6),
        }
    ).sort_values("memory_bytes", ascending=False)

    largest_columns = column_memory.head(10).to_dict("records")

    return {
        "total_memory_bytes": total_bytes,
        "total_memory_mb": round(total_mb, 2),
        "largest_columns": largest_columns,
        "estimated_memory_after_loading_mb": round(total_mb, 2),
    }


# ---------------------------------------------------------------------------
# Visual Reports
# ---------------------------------------------------------------------------


def generate_visual_reports(
    df: pd.DataFrame,
    missing_values: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    feature_stats: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    class_distribution: pd.DataFrame,
    data_types: Dict[str, Any],
    report_dir: Path | str,
) -> List[Path]:
    """Generate visual reports as PNG images using matplotlib only.

    Why this matters:
    Visual reports provide an intuitive, at-a-glance understanding of dataset
    quality that complements the numeric reports. Heatmaps reveal patterns in
    missingness and correlation that are difficult to grasp from tables alone.

    Reports generated:
    - missing_value_heatmap.png: Heatmap of missing values by feature.
    - correlation_heatmap.png: Pearson correlation matrix heatmap.
    - feature_variance_histogram.png: Histogram of feature variances.
    - outlier_count_histogram.png: Histogram of outlier counts per feature.
    - class_distribution.png: Bar chart of samples per mineral class.
    - feature_type_chart.png: Bar chart of column data types.

    Args:
        df: The dataset.
        missing_values: Missing values summary DataFrame.
        corr_matrix: Pearson correlation matrix.
        feature_stats: Feature statistics DataFrame.
        outlier_summary: Outlier summary DataFrame.
        class_distribution: Class distribution DataFrame.
        data_types: Data type analysis result.
        report_dir: Directory to save the plots.

    Returns:
        List of paths to the generated plot files.
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    generated_files: List[Path] = []

    # 1. Missing value heatmap
    try:
        fig, ax = plt.subplots(figsize=(12, max(4, len(missing_values) * 0.3)))
        if len(missing_values) > 0:
            heatmap_data = df[missing_values["feature"].tolist()].isna().astype(int)
            ax.imshow(heatmap_data.T, aspect="auto", cmap="Reds", interpolation="nearest")
            ax.set_yticks(range(len(heatmap_data.columns)))
            ax.set_yticklabels(heatmap_data.columns, fontsize=6)
            ax.set_xlabel("Sample Index")
            ax.set_title("Missing Value Heatmap (red = missing)")
            ax.grid(False)
        else:
            ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=14)
            ax.set_title("Missing Value Heatmap")
        fig.tight_layout()
        path = report_dir / "missing_value_heatmap.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to generate missing value heatmap: %s", exc)

    # 2. Correlation heatmap
    try:
        fig, ax = plt.subplots(figsize=(14, 12))
        im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr_matrix.columns)))
        ax.set_xticklabels(corr_matrix.columns, rotation=90, fontsize=4)
        ax.set_yticks(range(len(corr_matrix.columns)))
        ax.set_yticklabels(corr_matrix.columns, fontsize=4)
        plt.colorbar(im, ax=ax, label="Pearson Correlation")
        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()
        path = report_dir / "correlation_heatmap.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to generate correlation heatmap: %s", exc)

    # 3. Feature variance histogram
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        if len(feature_stats) > 0 and "std" in feature_stats.columns:
            std_values = feature_stats["std"].dropna()
            if len(std_values) > 0:
                ax.hist(std_values, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
                ax.set_xlabel("Standard Deviation")
                ax.set_ylabel("Number of Features")
                ax.set_title("Distribution of Feature Standard Deviations")
                ax.axvline(x=0, color="red", linestyle="--", label="Zero variance (constant)")
                ax.legend()
            else:
                ax.text(0.5, 0.5, "No numeric features", ha="center", va="center")
        else:
            ax.text(0.5, 0.5, "No feature statistics available", ha="center", va="center")
        fig.tight_layout()
        path = report_dir / "feature_variance_histogram.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to generate feature variance histogram: %s", exc)

    # 4. Outlier count histogram
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        if len(outlier_summary) > 0:
            ax.hist(
                outlier_summary["max_outlier_percent"],
                bins=30,
                color="coral",
                edgecolor="black",
                alpha=0.7,
            )
            ax.set_xlabel("Max Outlier Percentage (Z-score vs IQR)")
            ax.set_ylabel("Number of Features")
            ax.set_title("Distribution of Outlier Percentages Across Features")
        else:
            ax.text(0.5, 0.5, "No outlier data", ha="center", va="center")
        fig.tight_layout()
        path = report_dir / "outlier_count_histogram.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to generate outlier histogram: %s", exc)

    # 5. Class distribution chart
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        if len(class_distribution) > 0:
            ax.bar(
                class_distribution["class"].astype(str),
                class_distribution["count"],
                color="mediumseagreen",
                edgecolor="black",
            )
            ax.set_xlabel("Mineral Class")
            ax.set_ylabel("Number of Samples")
            ax.set_title("Class Distribution by Mineral Name")
            ax.tick_params(axis="x", rotation=90, labelsize=8)
        else:
            ax.text(0.5, 0.5, "No class distribution available", ha="center", va="center")
        fig.tight_layout()
        path = report_dir / "class_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to generate class distribution chart: %s", exc)

    # 6. Feature type chart
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        type_counts = df.dtypes.astype(str).value_counts()
        ax.bar(
            [str(t) for t in type_counts.index],
            type_counts.values,
            color="mediumpurple",
            edgecolor="black",
        )
        ax.set_xlabel("Data Type")
        ax.set_ylabel("Number of Columns")
        ax.set_title("Feature Data Types")
        fig.tight_layout()
        path = report_dir / "feature_type_chart.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to generate feature type chart: %s", exc)

    logger.info("Generated %d visual reports in %s", len(generated_files), report_dir)
    return generated_files


# ---------------------------------------------------------------------------
# Validation Report
# ---------------------------------------------------------------------------


def generate_validation_report(
    df: pd.DataFrame,
    primary_key_result: Dict[str, Any],
    missing_values: pd.DataFrame,
    infinite_values: pd.DataFrame,
    data_types: Dict[str, Any],
    duplicate_features: pd.DataFrame,
    constant_features: pd.DataFrame,
    low_variance_features: pd.DataFrame,
    correlated_features: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    class_distribution: pd.DataFrame,
    feature_statistics: pd.DataFrame,
    quality_score: Dict[str, Any],
    memory_usage: Dict[str, Any],
    report_path: Path | str,
) -> str:
    """Generate a comprehensive human-readable markdown validation report.

    Why this matters:
    The markdown report is the primary deliverable for researchers. It
    consolidates all validation results into a single, interpretable document
    that can be shared with collaborators and included in publications.

    How to interpret:
    Each section of the report corresponds to one validation check. Sections
    include a summary of findings, interpretation guidance, and any flags
    that require attention.

    Args:
        df: The dataset.
        primary_key_result: Primary key validation result.
        missing_values: Missing values summary.
        infinite_values: Infinite values summary.
        data_types: Data type analysis.
        duplicate_features: Duplicate features summary.
        constant_features: Constant features summary.
        low_variance_features: Low variance features summary.
        correlated_features: Correlated features summary.
        outlier_summary: Outlier summary.
        class_distribution: Class distribution summary.
        quality_score: Quality score result.
        memory_usage: Memory usage result.
        report_path: Path to save the report.

    Returns:
        The markdown report as a string.
    """
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("# Dataset Validation Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().isoformat()}")
    lines.append(f"**Python version:** {platform.python_version()}")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- Total rows: {df.shape[0]}")
    lines.append(f"- Total columns: {df.shape[1]}")
    lines.append(f"- Target column: `{TARGET_COLUMN}`")
    lines.append("")
    lines.append("## Dataset Quality Score")
    lines.append("")
    lines.append(f"**Quality Score: {quality_score['dataset_quality_score']} / 100**")
    lines.append("")
    lines.append("### Score Components")
    lines.append("")
    lines.append("| Component | Weight | Penalty | Weighted Penalty |")
    lines.append("|-----------|--------|---------|------------------|")
    for comp, details in quality_score["components"].items():
        lines.append(
            f"| {comp} | {details['weight']} | {details['penalty']} | {details['weighted_penalty']} |"
        )
    lines.append("")
    lines.append(f"**Formula:** {quality_score['formula']}")
    lines.append("")

    # 1. Primary key
    lines.append("## 1. Primary Key Validation")
    lines.append("")
    lines.append(f"- Column `{PRIMARY_KEY}` exists: {primary_key_result['column_exists']}")
    lines.append(f"- Total rows: {primary_key_result['total_rows']}")
    lines.append(f"- Unique IDs: {primary_key_result['unique_ids']}")
    lines.append(f"- Missing IDs: {primary_key_result['missing_ids']}")
    lines.append(f"- Duplicate IDs: {primary_key_result['duplicate_ids']}")
    lines.append(f"- **Passed:** {primary_key_result['passed']}")
    if primary_key_result["duplicate_id_list"]:
        lines.append(f"- Duplicate ID examples: {primary_key_result['duplicate_id_list']}")
    if primary_key_result["missing_id_list"]:
        lines.append(f"- Missing ID examples: {primary_key_result['missing_id_list']}")
    lines.append("")

    # 2. Missing values
    lines.append("## 2. Missing Values")
    lines.append("")
    if len(missing_values) > 0:
        lines.append(
            f"- {len(missing_values)} features have missing values "
            f"(total {int(missing_values['missing_count'].sum())} missing cells)."
        )
        lines.append("")
        lines.append("| Feature | Missing Count | Missing Percent |")
        lines.append("|---------|--------------|-----------------|")
        for _, row in missing_values.iterrows():
            lines.append(f"| {row['feature']} | {row['missing_count']} | {row['missing_percent']}% |")
    else:
        lines.append("- No missing values detected.")
    lines.append("")

    # 3. Data types
    lines.append("## 3. Data Types")
    lines.append("")
    lines.append(f"- Numeric columns: {len(data_types['numeric_columns'])}")
    lines.append(f"- Categorical columns: {len(data_types['categorical_columns'])}")
    lines.append(f"- Boolean columns: {len(data_types['boolean_columns'])}")
    lines.append(f"- Unexpected object columns: {len(data_types['unexpected_object_columns'])}")
    if data_types["unexpected_object_columns"]:
        lines.append(f"  - **FLAG:** {data_types['unexpected_object_columns']}")
    lines.append("")

    # 4. Infinite values
    lines.append("## 4. Infinite Values")
    lines.append("")
    if len(infinite_values) > 0:
        lines.append(f"- {len(infinite_values)} columns contain invalid values.")
        for _, row in infinite_values.iterrows():
            lines.append(
                f"  - {row['feature']}: +inf={row['positive_inf_count']}, "
                f"-inf={row['negative_inf_count']}, NaN={row['nan_count']}"
            )
    else:
        lines.append("- No infinite or NaN values detected in numeric columns.")
    lines.append("")

    # 5. Duplicated features
    lines.append("## 5. Duplicated Features")
    lines.append("")
    if len(duplicate_features) > 0:
        lines.append(f"- {len(duplicate_features)} pairs of identical features detected.")
        lines.append("")
        lines.append("| Feature A | Feature B |")
        lines.append("|-----------|-----------|")
        for _, row in duplicate_features.iterrows():
            lines.append(f"| {row['feature_a']} | {row['feature_b']} |")
    else:
        lines.append("- No duplicated features detected.")
    lines.append("")

    # 6. Constant features
    lines.append("## 6. Constant Features")
    lines.append("")
    if len(constant_features) > 0:
        lines.append(f"- {len(constant_features)} constant features detected.")
        lines.append("")
        lines.append("| Feature | Unique Value |")
        lines.append("|---------|--------------|")
        for _, row in constant_features.iterrows():
            lines.append(f"| {row['feature']} | {row['unique_value']} |")
    else:
        lines.append("- No constant features detected.")
    lines.append("")

    # 7. Low variance features
    lines.append("## 7. Low Variance Features")
    lines.append("")
    if len(low_variance_features) > 0:
        threshold = low_variance_features["threshold"].iloc[0] if len(low_variance_features) > 0 else "N/A"
        lines.append(f"- {len(low_variance_features)} features below variance threshold ({threshold}).")
        lines.append("")
        lines.append("| Feature | Variance |")
        lines.append("|---------|----------|")
        for _, row in low_variance_features.iterrows():
            lines.append(f"| {row['feature']} | {row['variance']:.6e} |")
    else:
        lines.append("- No low variance features detected.")
    lines.append("")

    # 8. Feature statistics summary
    lines.append("## 8. Feature Statistics Summary")
    lines.append("")
    lines.append(
        f"- Full statistics for {len(feature_statistics)} numeric features written to "
        f"`reports/feature_statistics.csv`."
    )
    if len(feature_statistics) > 0:
        lines.append("")
        lines.append("| Feature | Mean | Std | Min | Max | Skewness |")
        lines.append("|---------|------|-----|-----|-----|----------|")
        for _, row in feature_statistics.head(10).iterrows():
            lines.append(
                f"| {row['feature']} | {row['mean']:.4f} | {row['std']:.4f} | "
                f"{row['min']:.4f} | {row['max']:.4f} | {row['skewness']:.4f} |"
            )
        if len(feature_statistics) > 10:
            lines.append(f"  ... and {len(feature_statistics) - 10} more features (see CSV).")
    lines.append("")

    # 9. Correlated features
    lines.append("## 9. Correlated Features")
    lines.append("")
    if len(correlated_features) > 0:
        lines.append(
            f"- {len(correlated_features)} feature pairs with |correlation| > "
            f"{DEFAULT_CORRELATION_THRESHOLD}."
        )
        lines.append("")
        lines.append("| Feature A | Feature B | Correlation |")
        lines.append("|-----------|-----------|-------------|")
        for _, row in correlated_features.head(20).iterrows():
            lines.append(
                f"| {row['feature_a']} | {row['feature_b']} | {row['correlation']:.4f} |"
            )
        if len(correlated_features) > 20:
            lines.append(f"  ... and {len(correlated_features) - 20} more pairs (see CSV).")
    else:
        lines.append("- No highly correlated feature pairs detected.")
    lines.append("")

    # 10. Outliers
    lines.append("## 10. Outlier Detection")
    lines.append("")
    if len(outlier_summary) > 0:
        lines.append(
            f"- Outliers analyzed for {len(outlier_summary)} numeric features using "
            f"Z-score (threshold={ZSCORE_THRESHOLD}) and IQR (multiplier={IQR_MULTIPLIER})."
        )
        lines.append("")
        lines.append("| Feature | Z-score Outliers | IQR Outliers | Max % |")
        lines.append("|---------|-----------------|--------------|-------|")
        for _, row in outlier_summary.head(15).iterrows():
            lines.append(
                f"| {row['feature']} | {row['zscore_outliers']} ({row['zscore_outlier_percent']}%) | "
                f"{row['iqr_outliers']} ({row['iqr_outlier_percent']}%) | "
                f"{row['max_outlier_percent']}% |"
            )
        if len(outlier_summary) > 15:
            lines.append(f"  ... and {len(outlier_summary) - 15} more features (see CSV).")
    else:
        lines.append("- No outlier data available.")
    lines.append("")

    # 11. Class balance
    lines.append("## 11. Class Balance")
    lines.append("")
    if len(class_distribution) > 0:
        lines.append(f"- {len(class_distribution)} mineral classes detected.")
        lines.append("")
        lines.append("| Class | Count | Percentage |")
        lines.append("|-------|-------|------------|")
        for _, row in class_distribution.iterrows():
            lines.append(f"| {row['class']} | {row['count']} | {row['percentage']}% |")
    else:
        lines.append("- No class distribution available.")
    lines.append("")

    # 12. Quality score
    lines.append("## 12. Quality Score")
    lines.append("")
    lines.append(f"**Dataset quality score: {quality_score['dataset_quality_score']} / 100**")
    lines.append("")
    lines.append("### Interpretation")
    lines.append("")
    lines.append("- **90-100:** Excellent - dataset is ready for modeling.")
    lines.append("- **70-89:** Good - minor issues that may require attention.")
    lines.append("- **50-69:** Fair - significant issues that should be addressed.")
    lines.append("- **<50:** Poor - dataset needs substantial remediation.")
    lines.append("")

    # 13. Memory analysis
    lines.append("## 13. Memory Analysis")
    lines.append("")
    lines.append(f"- Total memory usage: {memory_usage['total_memory_mb']} MB")
    lines.append(f"- Estimated memory after loading: {memory_usage['estimated_memory_after_loading_mb']} MB")
    lines.append("")
    lines.append("### Largest Columns (top 10)")
    lines.append("")
    lines.append("| Column | Memory (MB) |")
    lines.append("|--------|-------------|")
    for col in memory_usage["largest_columns"]:
        lines.append(f"| {col['column']} | {col['memory_mb']} |")
    lines.append("")

    lines.append("## Visual Reports")
    lines.append("")
    lines.append("Visual reports are available in `reports/validation/`.")
    lines.append("")

    lines.append("## Interpretation Guide")
    lines.append("")
    lines.append("### Why each validation matters")
    lines.append("")
    lines.append("1. **Primary key**: Guarantees each row is a unique, identifiable spectrum.")
    lines.append("2. **Missing values**: Determines imputation needs and algorithm compatibility.")
    lines.append("3. **Data types**: Ensures correct computation and model input.")
    lines.append("4. **Infinite values**: Catches computation errors (division by zero, overflow).")
    lines.append("5. **Duplicated features**: Identifies redundant information and multicollinearity risk.")
    lines.append("6. **Constant features**: Finds features that provide no discriminative information.")
    lines.append("7. **Low variance**: Flags features with minimal information content.")
    lines.append("8. **Feature distributions**: Reveals scale, skewness, and potential data errors.")
    lines.append("9. **Correlations**: Identifies highly redundant feature pairs for feature selection.")
    lines.append("10. **Outliers**: Reveals extreme values that may skew model training.")
    lines.append("11. **Class balance**: Determines if class-imbalance handling is needed.")
    lines.append("12. **Quality score**: Provides a single composite measure of dataset health.")
    lines.append("13. **Memory**: Ensures the dataset fits in available memory for training.")
    lines.append("")

    output_text = "\n".join(lines)
    report_path.write_text(output_text, encoding="utf-8")
    logger.info("Saved validation report to %s", report_path)
    return output_text


# ---------------------------------------------------------------------------
# Export Validated Dataset
# ---------------------------------------------------------------------------


def export_validated_dataset(
    df: pd.DataFrame,
    primary_key_result: Dict[str, Any],
    output_path: Path | str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Export a validated copy of the dataset, removing only critical-failure rows.

    Why this matters:
    The validated copy serves as the clean input for feature selection and model
    training. It removes only rows that fail critical validation checks, without
    modifying any feature values.

    Rules:
    - Do NOT modify feature values.
    - Only remove rows that fail critical validation:
        1. Missing spectrum_id.
        2. Duplicate spectrum_id.
        3. Completely empty row (all feature values NaN).
    - All removals are logged.

    Args:
        df: The dataset.
        primary_key_result: Primary key validation result.
        output_path: Path to save the validated dataset.

    Returns:
        Tuple of (validated DataFrame, removal summary dict).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    validated = df.copy()
    removal_log: Dict[str, Any] = {
        "missing_spectrum_id_removed": 0,
        "duplicate_spectrum_id_removed": 0,
        "completely_empty_rows_removed": 0,
        "total_rows_removed": 0,
        "removed_ids": [],
    }

    # 1. Remove rows with missing spectrum_id
    if PRIMARY_KEY in validated.columns:
        ids = validated[PRIMARY_KEY].astype(str).str.strip()
        missing_mask = ids.isna() | (ids == "") | (ids.str.lower() == "nan")
        if missing_mask.any():
            removed_ids = validated.loc[missing_mask, PRIMARY_KEY].astype(str).tolist()
            removal_log["missing_spectrum_id_removed"] = int(missing_mask.sum())
            removal_log["removed_ids"].extend(removed_ids)
            validated = validated[~missing_mask]

        # 2. Remove duplicate spectrum_ids (keep first occurrence)
        ids = validated[PRIMARY_KEY].astype(str).str.strip()
        duplicate_mask = ids.duplicated(keep="first")
        if duplicate_mask.any():
            removed_ids = validated.loc[duplicate_mask, PRIMARY_KEY].astype(str).tolist()
            removal_log["duplicate_spectrum_id_removed"] = int(duplicate_mask.sum())
            removal_log["removed_ids"].extend(removed_ids)
            validated = validated[~duplicate_mask]

    # 3. Remove completely empty rows (all feature values NaN)
    feature_cols = [col for col in validated.columns if col != PRIMARY_KEY]
    if feature_cols:
        empty_mask = validated[feature_cols].isna().all(axis=1)
        if empty_mask.any():
            removed_ids = validated.loc[empty_mask, PRIMARY_KEY].astype(str).tolist()
            removal_log["completely_empty_rows_removed"] = int(empty_mask.sum())
            removal_log["removed_ids"].extend(removed_ids)
            validated = validated[~empty_mask]

    removal_log["total_rows_removed"] = len(df) - len(validated)

    # Save
    validated.to_csv(output_path, index=False)
    logger.info(
        "Saved validated dataset to %s (%d rows, %d removed)",
        output_path,
        len(validated),
        removal_log["total_rows_removed"],
    )
    if removal_log["total_rows_removed"] > 0:
        logger.warning("Removed %d rows failing critical validation.", removal_log["total_rows_removed"])

    return validated, removal_log


# ---------------------------------------------------------------------------
# Main Validation Orchestrator
# ---------------------------------------------------------------------------


def run_validation(
    base_dir: Path | str = Path.cwd(),
    input_file: Path | str | None = None,
    output_dir: Path | str | None = None,
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    export_clean: bool = False,
) -> Dict[str, Any]:
    """Run the complete dataset validation pipeline.

    This is the main entry point for the validation module. It loads the dataset,
    performs all 13 validation checks, generates all reports, and optionally
    exports a validated copy.

    Args:
        base_dir: Project root directory.
        input_file: Optional explicit path to the input CSV.
        output_dir: Optional output directory for reports (default: base_dir/reports).
        variance_threshold: Variance threshold for low variance detection.
        correlation_threshold: Correlation threshold for highly correlated pairs.
        export_clean: If True, export a validated copy to features/validated_feature_table.csv.

    Returns:
        Dictionary containing all validation results and output paths.
    """
    base_dir = Path(base_dir)
    if output_dir is None:
        output_dir = base_dir / "reports"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_dir = output_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    df = load_dataset(base_dir, input_file)
    logger.info("Dataset shape: %d rows x %d columns", df.shape[0], df.shape[1])

    # 1. Primary key
    primary_key_result = validate_primary_key(df)

    # 2. Missing values
    missing_values = analyze_missing_values(df)

    # 3. Data types
    data_types = analyze_data_types(df)

    # 4. Infinite values
    infinite_values = detect_infinite_values(df)

    # 5. Duplicated features
    duplicate_features = detect_duplicate_features(df)

    # 6. Constant features
    constant_features = detect_constant_features(df)

    # 7. Low variance features
    low_variance_features = detect_low_variance_features(df, variance_threshold)

    # 8. Feature statistics
    feature_statistics = compute_feature_statistics(df)

    # 9. Correlations
    corr_matrix, correlated_features = compute_correlations(df, correlation_threshold)

    # 10. Outliers
    outlier_summary = detect_outliers(df)

    # 11. Class balance
    class_distribution = analyze_class_distribution(df)

    # 12. Quality score
    quality_score = calculate_dataset_quality_score(
        df=df,
        missing_values=missing_values,
        duplicate_features=duplicate_features,
        constant_features=constant_features,
        data_types=data_types,
        outlier_summary=outlier_summary,
    )

    # 13. Memory analysis
    memory_usage = analyze_memory_usage(df)

    # Visual reports
    visual_reports = generate_visual_reports(
        df=df,
        missing_values=missing_values,
        corr_matrix=corr_matrix,
        feature_stats=feature_statistics,
        outlier_summary=outlier_summary,
        class_distribution=class_distribution,
        data_types=data_types,
        report_dir=validation_dir,
    )

    # Save CSV outputs
    feature_statistics.to_csv(output_dir / "feature_statistics.csv", index=False)
    missing_values.to_csv(output_dir / "missing_values.csv", index=False)
    correlated_features.to_csv(output_dir / "correlated_features.csv", index=False)
    constant_features.to_csv(output_dir / "constant_features.csv", index=False)
    low_variance_features.to_csv(output_dir / "low_variance_features.csv", index=False)
    outlier_summary.to_csv(output_dir / "outlier_summary.csv", index=False)

    # Save markdown report
    report_path = output_dir / "dataset_validation_report.md"
    generate_validation_report(
        df=df,
        primary_key_result=primary_key_result,
        missing_values=missing_values,
        infinite_values=infinite_values,
        data_types=data_types,
        duplicate_features=duplicate_features,
        constant_features=constant_features,
        low_variance_features=low_variance_features,
        correlated_features=correlated_features,
        outlier_summary=outlier_summary,
        class_distribution=class_distribution,
        feature_statistics=feature_statistics,
        quality_score=quality_score,
        memory_usage=memory_usage,
        report_path=report_path,
    )

    # Save dataset summary JSON
    dataset_summary = {
        "dataset_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "primary_key": primary_key_result,
        "missing_values": {
            "features_with_missing": int(len(missing_values)),
            "total_missing_cells": int(missing_values["missing_count"].sum()) if len(missing_values) > 0 else 0,
        },
        "data_types": {
            "numeric": len(data_types["numeric_columns"]),
            "categorical": len(data_types["categorical_columns"]),
            "boolean": len(data_types["boolean_columns"]),
            "unexpected_object": len(data_types["unexpected_object_columns"]),
        },
        "infinite_values": {
            "columns_with_invalid": int(len(infinite_values)),
        },
        "duplicate_features": {"pairs": int(len(duplicate_features))},
        "constant_features": {"count": int(len(constant_features))},
        "low_variance_features": {"count": int(len(low_variance_features))},
        "correlated_features": {"pairs": int(len(correlated_features))},
        "outliers": {"features_analyzed": int(len(outlier_summary))},
        "class_distribution": class_distribution.to_dict("records"),
        "quality_score": quality_score,
        "memory_usage": {
            "total_memory_mb": memory_usage["total_memory_mb"],
            "estimated_after_loading_mb": memory_usage["estimated_memory_after_loading_mb"],
        },
        "visual_reports": [str(p) for p in visual_reports],
        "generated_at": datetime.now().isoformat(),
        "python_version": platform.python_version(),
    }

    summary_path = output_dir / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2, default=str)
    logger.info("Saved dataset summary to %s", summary_path)

    # Optional: export validated dataset
    validated_df = None
    removal_log = None
    if export_clean:
        validated_path = base_dir / "features" / "validated_feature_table.csv"
        validated_df, removal_log = export_validated_dataset(
            df=df,
            primary_key_result=primary_key_result,
            output_path=validated_path,
        )

    return {
        "dataset": df,
        "primary_key": primary_key_result,
        "missing_values": missing_values,
        "data_types": data_types,
        "infinite_values": infinite_values,
        "duplicate_features": duplicate_features,
        "constant_features": constant_features,
        "low_variance_features": low_variance_features,
        "feature_statistics": feature_statistics,
        "correlation_matrix": corr_matrix,
        "correlated_features": correlated_features,
        "outlier_summary": outlier_summary,
        "class_distribution": class_distribution,
        "quality_score": quality_score,
        "memory_usage": memory_usage,
        "visual_reports": visual_reports,
        "report_path": report_path,
        "summary_path": summary_path,
        "validated_dataset": validated_df,
        "removal_log": removal_log,
    }


# ---------------------------------------------------------------------------
# Command Line Interface
# ---------------------------------------------------------------------------


def main() -> None:
    """Command-line entry point for the dataset validator."""
    parser = argparse.ArgumentParser(
        description="Validate the processed feature table for machine learning readiness."
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=str(Path.cwd()),
        help="Project root directory (default: current working directory).",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Explicit path to the input CSV (default: features/processed_feature_table.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for reports (default: <base_dir>/reports).",
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=DEFAULT_VARIANCE_THRESHOLD,
        help=f"Variance threshold for low variance detection (default: {DEFAULT_VARIANCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=DEFAULT_CORRELATION_THRESHOLD,
        help=f"Correlation threshold for highly correlated pairs (default: {DEFAULT_CORRELATION_THRESHOLD}).",
    )
    parser.add_argument(
        "--export-clean",
        action="store_true",
        help="Export a validated copy to features/validated_feature_table.csv.",
    )

    args = parser.parse_args()

    result = run_validation(
        base_dir=args.base_dir,
        input_file=args.input_file,
        output_dir=args.output_dir,
        variance_threshold=args.variance_threshold,
        correlation_threshold=args.correlation_threshold,
        export_clean=args.export_clean,
    )

    base_dir = Path(args.base_dir)
    logger.info("=" * 60)
    logger.info("Dataset validation completed successfully.")
    logger.info("Quality score: %.2f / 100", result["quality_score"]["dataset_quality_score"])
    logger.info("Report: %s", result["report_path"])
    logger.info("Summary: %s", result["summary_path"])
    logger.info("Visual reports: %s", result["visual_reports"])
    if args.export_clean and result["validated_dataset"] is not None:
        logger.info("Validated dataset: %s", base_dir / "features" / "validated_feature_table.csv")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

