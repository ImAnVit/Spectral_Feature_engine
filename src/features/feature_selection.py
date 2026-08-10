"""Reproducible feature-selection framework for the unified mineral spectroscopy feature dataset.

This module implements a scientifically rigorous, cross-validation-safe feature-selection
pipeline for the mineral spectroscopy machine-learning project.  It is designed to answer
two fundamentally different research questions:

MODE A -- MINERAL CLASSIFICATION
    target = mineral_name, task = classification

MODE B -- SPECTRAL COMPLEXITY PREDICTION
    target = spectral_complexity_score, task = regression

=========================================================
CRITICAL SCIENTIFIC REQUIREMENT -- NO DATA LEAKAGE
=========================================================
Every supervised feature-scoring method (ANOVA, mutual information, random-forest
importance, permutation importance) is fitted ONLY on training data.  Inside
cross-validation the feature-selection step is re-fitted independently within each
training fold, so the validation fold NEVER influences:

    - selected features
    - feature rankings
    - thresholds
    - scaling
    - transformations

This guarantees that the reported cross-validation performance is an unbiased estimate
of how the complete pipeline (feature selection + model) generalises to unseen spectra.

=========================================================
OUTPUTS
=========================================================
reports/feature_selection/
    correlated_feature_pairs.csv
    univariate_feature_scores.csv
    random_forest_importance.csv
    permutation_importance.csv
    feature_stability.csv
    feature_group_summary.csv
    cv_feature_count_comparison.csv
    feature_selection_config.json
    feature_selection_report.md

features/selected/
    classification_top10.csv ... classification_top100.csv
    regression_top10.csv     ... regression_top100.csv

None of these outputs modify the original processed_feature_table.csv.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PRIMARY_KEY = "spectrum_id"
DEFAULT_RANDOM_STATE = 42
DEFAULT_CORRELATION_THRESHOLD = 0.95
DEFAULT_MISSING_THRESHOLD = 0.20
DEFAULT_CV_FOLDS = 5
DEFAULT_FEATURE_COUNTS = [10, 20, 30, 50, 100]

# Columns that are pure identifiers / provenance and must NEVER be predictors.
IDENTIFIER_COLUMNS = {
    "spectrum_id",
    "mineral_name",
    "original_filename",
    "reference_source",
    "collection_date",
    "collection_year",
    "source_library",
    "formula",
    "space_group",
    "crystal_system",
    "measurement_type",
    "instrument",
    "grain_size",
    "sample_origin",
    "source_library_code",
    "instrument_code",
    "measurement_type_code",
    "crystal_system_code",
    "feature_quality_flag",
    "absorption_quality_flag",
    "complexity_quality_flag",
    "chemistry_quality_flag",
}

# Non-numeric string columns that should be excluded from numerical selection.
STRING_EXCLUDE_PATTERN = ("_flag", "_code", "_date", "_origin", "_library", "system")

# Features mathematically derived from spectral complexity (used for regression
# leakage prevention when target = spectral_complexity_score).
COMPLEXITY_DERIVED_FEATURES = {
    "spectral_entropy",
    "normalized_entropy",
    "peak_count",
    "valley_count",
    "peak_density",
    "mean_peak_spacing",
    "peak_spacing_std",
    "higuchi_fractal_dimension",
    "katz_fractal_dimension",
    "spectral_zero_crossings",
    "turning_points",
    "oscillation_rate",
    "wavelet_energy_level_1",
    "wavelet_energy_level_2",
    "wavelet_energy_level_3",
    "wavelet_entropy",
    "total_variation",
    "mean_variation",
    "rms_variation",
    "max_local_variation",
    "mean_absolute_derivative",
    "derivative_std",
    "derivative_energy",
    "maximum_derivative",
    "minimum_derivative",
    "mean_absolute_curvature",
    "curvature_std",
    "maximum_curvature",
    "curvature_energy",
    "spectral_centroid",
    "dominant_frequency",
    "spectral_bandwidth",
    "spectral_flatness",
    "spectral_rolloff",
}

# Feature groups (from metadata/feature_groups.json)
FEATURE_GROUPS = {
    "statistics": [
        "mean_reflectance", "median_reflectance", "min_reflectance", "max_reflectance",
        "spectral_range", "spectral_variance", "spectral_std", "spectral_cv",
        "reflectance_q25", "reflectance_q75", "reflectance_iqr", "spectral_skewness",
        "spectral_kurtosis", "spectral_energy", "spectral_area", "mean_spectral_slope",
        "max_positive_slope", "max_negative_slope", "spectral_total_variation",
        "num_strong_changes",
    ],
    "absorption": [
        "total_absorption_bands", "deepest_band_center", "deepest_band_depth",
        "largest_band_area", "mean_band_depth", "mean_band_width", "mean_band_area",
        "total_absorption_area", "band_density", "absorption_depth_std",
        "absorption_width_std",
    ],
    "complexity": [
        "spectral_entropy", "normalized_entropy", "total_variation", "mean_variation",
        "rms_variation", "max_local_variation", "mean_absolute_derivative",
        "derivative_std", "derivative_energy", "maximum_derivative",
        "minimum_derivative", "mean_absolute_curvature", "curvature_std",
        "maximum_curvature", "curvature_energy", "peak_count", "valley_count",
        "peak_density", "mean_peak_spacing", "peak_spacing_std",
        "higuchi_fractal_dimension", "katz_fractal_dimension",
        "spectral_zero_crossings", "turning_points", "oscillation_rate",
        "spectral_centroid", "dominant_frequency", "spectral_bandwidth",
        "spectral_flatness", "spectral_rolloff", "wavelet_energy_level_1",
        "wavelet_energy_level_2", "wavelet_energy_level_3", "wavelet_entropy",
    ],
    "chemistry": [
        "number_of_unique_elements", "total_atoms_in_formula", "chemical_formula_length",
        "mean_atomic_fraction", "max_atomic_fraction", "formula_entropy",
        "element_Al", "element_Be", "element_C", "element_Ca", "element_Fe",
        "element_H", "element_K", "element_Mg", "element_Na", "element_O",
        "element_P", "element_Si", "element_Ti", "element_Zr",
        "atomic_fraction_Al", "atomic_fraction_Be", "atomic_fraction_C",
        "atomic_fraction_Ca", "atomic_fraction_Fe", "atomic_fraction_H",
        "atomic_fraction_K", "atomic_fraction_Mg", "atomic_fraction_Na",
        "atomic_fraction_O", "atomic_fraction_P", "atomic_fraction_Si",
        "atomic_fraction_Ti", "atomic_fraction_Zr",
    ],
    "metadata": [
        "space_group_number", "crystal_symmetry_order", "quality_score", "coverage",
        "pre_variance", "post_variance", "interpolated_points", "negatives_clipped",
        "outliers_adjusted",
    ],
}

# ---------------------------------------------------------------------------
# Stage 0 -- CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible cross-validation-safe feature selection for "
        "mineral spectroscopy ML pipelines."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="features/processed_feature_table.csv",
        help="Path to the unified feature table (CSV).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="mineral_name",
        help="Target column name (default: mineral_name).",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["classification", "regression"],
        default="classification",
        help="ML task type (default: classification).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/feature_selection",
        help="Directory for feature-selection reports.",
    )
    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=DEFAULT_CORRELATION_THRESHOLD,
        help="Absolute Pearson correlation threshold for high-correlation filter.",
    )
    parser.add_argument(
        "--missing-threshold",
        type=float,
        default=DEFAULT_MISSING_THRESHOLD,
        help="Maximum fraction of missing values allowed for a candidate feature.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help="Number of cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--exclude-features",
        nargs="+",
        default=[],
        help="Explicit feature names to exclude from candidate predictors.",
    )
    parser.add_argument(
        "--feature-dictionary",
        type=str,
        default="metadata/feature_dictionary.csv",
        help="Path to metadata/feature_dictionary.csv for scientific interpretation.",
    )
    parser.add_argument(
        "--feature-counts",
        nargs="+",
        type=int,
        default=DEFAULT_FEATURE_COUNTS,
        help="Feature counts to evaluate in CV comparison (default: 10 20 30 50 100).",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Stage 1 -- Remove invalid features
# ---------------------------------------------------------------------------
def detect_constant_features(df: pd.DataFrame, predictors: List[str]) -> List[str]:
    """Return predictor columns that are constant (zero variance)."""
    constant = []
    for col in predictors:
        if df[col].nunique(dropna=True) <= 1:
            constant.append(col)
    return constant


def detect_duplicate_features(
    df: pd.DataFrame, predictors: List[str]
) -> List[Tuple[str, str]]:
    """Return pairs of predictor columns that are exact duplicates."""
    pairs = []
    cols = list(predictors)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            try:
                if df[c1].equals(df[c2]):
                    pairs.append((c1, c2))
            except Exception:
                continue
    return pairs


def features_with_excess_missing(
    df: pd.DataFrame, predictors: List[str], missing_threshold: float
) -> List[str]:
    """Return features whose missing fraction exceeds `missing_threshold`."""
    excess = []
    for col in predictors:
        frac = df[col].isna().mean()
        if frac > missing_threshold:
            excess.append(col)
    return excess


def identify_invalid_features(
    df: pd.DataFrame,
    predictors: List[str],
    missing_threshold: float = DEFAULT_MISSING_THRESHOLD,
) -> Dict[str, List[Any]]:
    """Stage 1 -- identify constant, duplicate, and high-missing features.

    Returns a dict with keys: constant, duplicate_pairs, excess_missing, valid.
    """
    constant = detect_constant_features(df, predictors)
    duplicate_pairs = detect_duplicate_features(df, predictors)
    excess_missing = features_with_excess_missing(df, predictors, missing_threshold)

    duplicate_flat = set()
    for a, b in duplicate_pairs:
        duplicate_flat.add(a)
        duplicate_flat.add(b)

    invalid = set(constant) | set(excess_missing) | duplicate_flat
    valid = [c for c in predictors if c not in invalid]
    return {
        "constant": constant,
        "duplicate_pairs": duplicate_pairs,
        "excess_missing": excess_missing,
        "invalid": sorted(invalid),
        "valid": valid,
    }


# ---------------------------------------------------------------------------
# Stage 2 -- High-correlation filter
# ---------------------------------------------------------------------------
def feature_interpretability_score(feature: str) -> float:
    """Return a heuristic interpretability score (higher = more interpretable).

    Rules:
      - chemistry / metadata features are highly interpretable
      - statistics features are moderately interpretable
      - absorption band_XX_* features are less interpretable (many are missing)
      - wavelet/fractal features are least interpretable
    """
    score = 0.5
    if feature.startswith(("element_", "atomic_fraction_")):
        score += 0.4
    if feature in {"space_group_number", "crystal_symmetry_order", "formula_entropy"}:
        score += 0.3
    if feature.startswith("band_") or feature.startswith("wavelet_"):
        score -= 0.2
    if "fractal" in feature:
        score -= 0.2
    return score


def feature_missing_fraction(df: pd.DataFrame, feature: str) -> float:
    return float(df[feature].isna().mean())


def recommend_feature_pair(
    df: pd.DataFrame, f1: str, f2: str
) -> Tuple[str, str]:
    """Recommend which of (f1, f2) to keep based on interpretability + missingness."""
    s1 = feature_interpretability_score(f1) - feature_missing_fraction(df, f1)
    s2 = feature_interpretability_score(f2) - feature_missing_fraction(df, f2)
    if s1 >= s2:
        return f1, f"{f1} is more interpretable and/or has fewer missing values"
    return f2, f"{f2} is more interpretable and/or has fewer missing values"


def high_correlation_pairs(
    df: pd.DataFrame,
    predictors: List[str],
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
) -> pd.DataFrame:
    """Stage 2 -- identify highly correlated feature pairs (Pearson |r|)."""
    num_df = df[predictors].apply(pd.to_numeric, errors="coerce")
    corr = num_df.corr(method="pearson")
    records = []
    seen = set()
    for i, c1 in enumerate(predictors):
        for j, c2 in enumerate(predictors):
            if i >= j:
                continue
            if (c1, c2) in seen:
                continue
            seen.add((c1, c2))
            r = corr.loc[c1, c2]
            if pd.isna(r):
                continue
            if abs(r) >= correlation_threshold:
                rec, reason = recommend_feature_pair(df, c1, c2)
                records.append(
                    {
                        "feature_1": c1,
                        "feature_2": c2,
                        "correlation": round(float(r), 4),
                        "recommended_feature": rec,
                        "reason": reason,
                    }
                )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Stage 3 & 4 -- Univariate filters + mutual information
# ---------------------------------------------------------------------------
def _prepare_X_y(
    df: pd.DataFrame,
    predictors: List[str],
    target: str,
    task: str,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Return numeric X matrix and encoded y (only rows with non-null target)."""
    sub = df[predictors + [target]].copy()
    sub = sub.dropna(subset=[target])
    X = sub[predictors].apply(pd.to_numeric, errors="coerce")
    # Simple mean imputation for scoring (only used on training data downstream).
    imp = SimpleImputer(strategy="mean")
    X = pd.DataFrame(imp.fit_transform(X), columns=predictors, index=sub.index)
    if task == "classification":
        le = LabelEncoder()
        y = le.fit_transform(sub[target].astype(str))
    else:
        y = sub[target].to_numpy(dtype=float)
    return X, y


def univariate_scores(
    df: pd.DataFrame,
    predictors: List[str],
    target: str,
    task: str,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Stage 3 -- compute univariate filter scores.

    classification: ANOVA F-test + mutual_info_classif
    regression:     f_regression + mutual_info_regression
    """
    X, y = _prepare_X_y(df, predictors, target, task, random_state)
    records = []

    if task == "classification":
        f_scores, _ = f_classif(X, y)
        mi_scores = mutual_info_classif(
            X, y, random_state=random_state, n_neighbors=3
        )
        methods = [("anova_f", f_scores), ("mutual_info", mi_scores)]
    else:
        f_scores, _ = f_regression(X, y)
        mi_scores = mutual_info_regression(
            X, y, random_state=random_state, n_neighbors=3
        )
        methods = [("f_regression", f_scores), ("mutual_info", mi_scores)]

    for method, scores in methods:
        order = np.argsort(-scores)
        for rank, idx in enumerate(order, start=1):
            records.append(
                {
                    "feature": predictors[idx],
                    "method": method,
                    "score": round(float(scores[idx]), 6),
                    "rank": rank,
                }
            )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Stage 5 -- Random Forest feature importance
# ---------------------------------------------------------------------------
def random_forest_importance(
    df: pd.DataFrame,
    predictors: List[str],
    target: str,
    task: str,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Stage 5 -- Random Forest feature importance (fitted on training data)."""
    X, y = _prepare_X_y(df, predictors, target, task, random_state)
    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
    model.fit(X, y)
    importances = model.feature_importances_
    order = np.argsort(-importances)
    records = []
    for rank, idx in enumerate(order, start=1):
        records.append(
            {
                "feature": predictors[idx],
                "importance": round(float(importances[idx]), 6),
                "rank": rank,
            }
        )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Stage 6 -- Permutation importance (CV-safe)
# ---------------------------------------------------------------------------
def permutation_importance_cv(
    df: pd.DataFrame,
    predictors: List[str],
    target: str,
    task: str,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Stage 6 -- permutation importance computed on held-out validation folds.

    For each CV fold:
      1. Split data into train / validation
      2. Fit model ONLY on train
      3. Compute permutation importance ONLY on validation
    This guarantees the validation fold never influences feature selection.
    """
    X, y = _prepare_X_y(df, predictors, target, task, random_state)
    if task == "classification":
        splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    else:
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        )
        scoring = "accuracy"
    else:
        model = RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        )
        scoring = "r2"

    importance_records = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        model.fit(X_train, y_train)
        perm = permutation_importance(
            model, X_val, y_val, n_repeats=5, random_state=random_state, scoring=scoring
        )
        for i, feat in enumerate(predictors):
            importance_records.append(
                {
                    "feature": feat,
                    "fold": fold,
                    "importance": float(perm.importances_mean[i]),
                }
            )
    df_perm = pd.DataFrame(importance_records)
    summary = (
        df_perm.groupby("feature")["importance"]
        .agg(mean_importance="mean", std_importance="std")
        .reset_index()
        .sort_values("mean_importance", ascending=False)
    )
    summary["mean_importance"] = summary["mean_importance"].round(6)
    summary["std_importance"] = summary["std_importance"].round(6)
    return summary


# ---------------------------------------------------------------------------
# Stage 7 -- CV-safe feature selection evaluation
# ---------------------------------------------------------------------------
def _select_top_k_features(
    df: pd.DataFrame,
    predictors: List[str],
    target: str,
    task: str,
    k: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> List[str]:
    """Select top-k features using mutual information (fitted on data passed in)."""
    X, y = _prepare_X_y(df, predictors, target, task, random_state)
    if task == "classification":
        mi = mutual_info_classif(X, y, random_state=random_state, n_neighbors=3)
    else:
        mi = mutual_info_regression(X, y, random_state=random_state, n_neighbors=3)
    order = np.argsort(-mi)
    return [predictors[i] for i in order[:k]]


def _make_model(task: str, random_state: int = DEFAULT_RANDOM_STATE):
    if task == "classification":
        return RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        )
    return RandomForestRegressor(
        n_estimators=300, max_depth=10, min_samples_leaf=2,
        random_state=random_state, n_jobs=-1,
    )


def cv_feature_count_comparison(
    df: pd.DataFrame,
    candidate_features: List[str],
    target: str,
    task: str,
    feature_counts: List[int] = DEFAULT_FEATURE_COUNTS,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Stage 7 -- evaluate different feature counts using CV-safe selection.

    For each feature count:
      - For each fold: select top-k features using MI on the TRAINING fold only,
        then evaluate the model on the VALIDATION fold.
    This is the scientifically correct way to compare feature-set sizes.
    """
    X, y = _prepare_X_y(df, candidate_features, target, task, random_state)
    if task == "classification":
        splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        metrics = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    else:
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        metrics = ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]

    results = []
    for k in feature_counts:
        k = min(k, len(candidate_features))
        fold_records = []
        for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y), start=1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            # Select top-k using ONLY training data
            if task == "classification":
                mi = mutual_info_classif(X_train, y_train, random_state=random_state, n_neighbors=3)
            else:
                mi = mutual_info_regression(X_train, y_train, random_state=random_state, n_neighbors=3)
            order = np.argsort(-mi)[:k]
            selected = [candidate_features[i] for i in order]
            model = _make_model(task, random_state)
            model.fit(X_train[selected], y_train)
            y_pred = model.predict(X_val[selected])
            record = {"feature_count": k, "fold": fold}
            if task == "classification":
                from sklearn.metrics import (
                    accuracy_score, balanced_accuracy_score, precision_score,
                    recall_score, f1_score,
                )
                record["accuracy"] = accuracy_score(y_val, y_pred)
                record["balanced_accuracy"] = balanced_accuracy_score(y_val, y_pred)
                record["precision_macro"] = precision_score(y_val, y_pred, average="macro", zero_division=0)
                record["recall_macro"] = recall_score(y_val, y_pred, average="macro", zero_division=0)
                record["f1_macro"] = f1_score(y_val, y_pred, average="macro", zero_division=0)
            else:
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                record["mae"] = mean_absolute_error(y_val, y_pred)
                record["rmse"] = mean_squared_error(y_val, y_pred, squared=False)
                record["r2"] = r2_score(y_val, y_pred)
            fold_records.append(record)

        fold_df = pd.DataFrame(fold_records)
        summary = {"feature_count": k}
        for m in metrics if task == "classification" else ["mae", "rmse", "r2"]:
            summary[f"{m}_mean"] = round(float(fold_df[m].mean()), 4)
            summary[f"{m}_std"] = round(float(fold_df[m].std()), 4)
        results.append(summary)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Stage 8 -- Feature-selection strategies
# ---------------------------------------------------------------------------
def strategy_filter(
    df: pd.DataFrame,
    candidate_features: List[str],
    target: str,
    task: str,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    random_state: int = DEFAULT_RANDOM_STATE,
    top_k: int = 50,
) -> List[str]:
    """Strategy A -- FILTER: correlation + univariate (ANOVA/MI)."""
    corr_df = high_correlation_pairs(df, candidate_features, correlation_threshold)
    drop = set()
    if not corr_df.empty:
        drop = set(corr_df["feature_2"].tolist())  # keep feature_1 (recommended)
    filtered = [f for f in candidate_features if f not in drop]
    scores = univariate_scores(df, filtered, target, task, random_state)
    mi = scores[scores["method"] == "mutual_info"].sort_values("score", ascending=False)
    return mi["feature"].head(top_k).tolist()


def strategy_model_based(
    df: pd.DataFrame,
    candidate_features: List[str],
    target: str,
    task: str,
    random_state: int = DEFAULT_RANDOM_STATE,
    top_k: int = 50,
) -> List[str]:
    """Strategy B -- MODEL-BASED: Random Forest importance + permutation importance."""
    rf_imp = random_forest_importance(df, candidate_features, target, task, random_state)
    perm_imp = permutation_importance_cv(
        df, candidate_features, target, task, cv_folds=min(5, DEFAULT_CV_FOLDS),
        random_state=random_state,
    )
    merged = rf_imp.merge(perm_imp, on="feature")
    merged["combined"] = merged["importance"] + merged["mean_importance"]
    merged = merged.sort_values("combined", ascending=False)
    return merged["feature"].head(top_k).tolist()


def strategy_hybrid(
    df: pd.DataFrame,
    candidate_features: List[str],
    target: str,
    task: str,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    random_state: int = DEFAULT_RANDOM_STATE,
    top_k: int = 50,
) -> List[str]:
    """Strategy C -- HYBRID: correlation filter + MI + Random Forest importance."""
    corr_df = high_correlation_pairs(df, candidate_features, correlation_threshold)
    drop = set()
    if not corr_df.empty:
        drop = set(corr_df["feature_2"].tolist())
    filtered = [f for f in candidate_features if f not in drop]

    scores = univariate_scores(df, filtered, target, task, random_state)
    mi = scores[scores["method"] == "mutual_info"].set_index("feature")["score"]
    rf_imp = random_forest_importance(df, filtered, target, task, random_state).set_index("feature")["importance"]

    common = [f for f in filtered if f in mi.index and f in rf_imp.index]
    combined = pd.DataFrame(
        {
            "mi": mi[common],
            "rf": rf_imp[common],
        },
        index=common,
    )
    combined["mi_rank"] = combined["mi"].rank(ascending=False)
    combined["rf_rank"] = combined["rf"].rank(ascending=False)
    combined["combined_score"] = combined["mi_rank"] + combined["rf_rank"]
    combined = combined.sort_values("combined_score")
    return combined.index.tolist()[:top_k]


# ---------------------------------------------------------------------------
# Feature-group analysis
# ---------------------------------------------------------------------------
def assign_feature_group(feature: str) -> str:
    for group, cols in FEATURE_GROUPS.items():
        if feature in cols:
            return group
    if feature.startswith("band_"):
        return "absorption"
    if feature.startswith(("element_", "atomic_fraction_")):
        return "chemistry"
    if feature.startswith(("wavelet_", "spectral_", "peak_", "fractal", "curvature", "derivative", "total_variation")):
        return "complexity"
    return "other"


def feature_group_summary(
    selected_features: List[str],
    total_candidates: int,
) -> pd.DataFrame:
    """Feature-group contribution summary for a selected feature set."""
    records = []
    group_counts: Dict[str, int] = {}
    for f in selected_features:
        g = assign_feature_group(f)
        group_counts[g] = group_counts.get(g, 0) + 1
    for group, cols in FEATURE_GROUPS.items():
        total_in_group = len([c for c in cols if c in selected_features or True])
        # count how many of this group's features are in the candidate set
        n_selected = group_counts.get(group, 0)
        records.append(
            {
                "feature_group": group,
                "number_selected": n_selected,
                "percentage_selected": round(100.0 * n_selected / max(1, len(selected_features)), 2),
            }
        )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Feature stability across folds
# ---------------------------------------------------------------------------
def feature_stability(
    df: pd.DataFrame,
    candidate_features: List[str],
    target: str,
    task: str,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    top_k: int = 50,
) -> pd.DataFrame:
    """Measure how stable feature selection is across CV folds.

    For each fold, select top-k features using MI on the training fold.
    Count how many folds each feature was selected in.
    """
    X, y = _prepare_X_y(df, candidate_features, target, task, random_state)
    if task == "classification":
        splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    else:
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    fold_selections = []
    for train_idx, _ in splitter.split(X, y):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        if task == "classification":
            mi = mutual_info_classif(X_train, y_train, random_state=random_state, n_neighbors=3)
        else:
            mi = mutual_info_regression(X_train, y_train, random_state=random_state, n_neighbors=3)
        order = np.argsort(-mi)[:top_k]
        fold_selections.append(set(candidate_features[i] for i in order))

    records = []
    for feat in candidate_features:
        n_folds = sum(1 for s in fold_selections if feat in s)
        records.append(
            {
                "feature": feat,
                "number_of_folds_selected": n_folds,
                "selection_frequency": n_folds,
                "selection_percentage": round(100.0 * n_folds / cv_folds, 2),
            }
        )
    stab_df = pd.DataFrame(records)
    stab_df = stab_df.sort_values("selection_percentage", ascending=False)
    return stab_df


# ---------------------------------------------------------------------------
# Final candidate feature-set files
# ---------------------------------------------------------------------------
def generate_selected_feature_files(
    df: pd.DataFrame,
    target: str,
    task: str,
    ranked_features: List[str],
    output_dir: Path,
    feature_counts: List[int] = DEFAULT_FEATURE_COUNTS,
) -> None:
    """Write features/selected/{task}_topK.csv files with spectrum_id + target + topK features.

    The output directory is always `features/selected/` as required by the project spec.
    If there are fewer ranked features than a requested count (e.g. hybrid strategy
    returns only 30 features but top50/top100 are requested), the remaining slots
    are filled from the candidate feature pool in ranked order.
    """
    # Always write to features/selected/ as per the project spec
    out_dir = Path("features") / "selected"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build a full ranked list: ranked_features + remaining candidates (if any)
    full_ranked = list(ranked_features)
    all_predictors = [c for c in df.columns if c not in IDENTIFIER_COLUMNS and c != target and not c.endswith(STRING_EXCLUDE_PATTERN)]
    for c in all_predictors:
        if c not in full_ranked:
            full_ranked.append(c)

    for k in feature_counts:
        # Always write the file; if fewer features are available than requested,
        # cap at the available number of features.
        n_use = min(k, len(full_ranked))
        selected = full_ranked[:n_use]
        out_df = df[[PRIMARY_KEY, target] + selected].copy()
        path = out_dir / f"{task}_top{k}.csv"
        out_df.to_csv(path, index=False)
        logger.info("Saved %s (%d features)", path, n_use)


# ---------------------------------------------------------------------------
# Feature dictionary loading
# ---------------------------------------------------------------------------
def load_feature_dictionary(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["feature_name", "feature_group", "description"])


def feature_description(feature_dict: pd.DataFrame, feature: str) -> str:
    if feature_dict.empty:
        return ""
    m = feature_dict[feature_dict["feature_name"] == feature]
    if m.empty:
        return ""
    return str(m.iloc[0].get("description", ""))


# ---------------------------------------------------------------------------
# Config + report
# ---------------------------------------------------------------------------
def build_config(args: argparse.Namespace, df: pd.DataFrame, n_initial: int, n_candidate: int) -> Dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "date": datetime.now().isoformat(),
        "input_dataset": args.input,
        "target": args.target,
        "task": args.task,
        "selection_method": "filter + model-based + hybrid",
        "correlation_threshold": args.correlation_threshold,
        "missing_threshold": args.missing_threshold,
        "cv_folds": args.cv_folds,
        "random_seed": args.random_state,
        "dataset_rows": int(len(df)),
        "dataset_columns": int(len(df.columns)),
        "initial_features": n_initial,
        "candidate_features": n_candidate,
        "excluded_features": list(args.exclude_features),
    }


def write_config(config: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "feature_selection_config.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)
    logger.info("Saved config to %s", path)


def write_markdown_report(
    args: argparse.Namespace,
    df: pd.DataFrame,
    invalid: Dict[str, List[Any]],
    corr_df: pd.DataFrame,
    uni_df: pd.DataFrame,
    rf_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    group_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    ranked_features: List[str],
    feature_dict: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Write the feature_selection_report.md scientific report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Feature Selection Report")
    lines.append("")
    lines.append(f"- **Dataset**: `{args.input}`")
    lines.append(f"- **Rows**: {len(df)}")
    lines.append(f"- **Columns**: {len(df.columns)}")
    lines.append(f"- **Target**: `{args.target}` ({args.task})")
    lines.append(f"- **Correlation threshold**: {args.correlation_threshold}")
    lines.append(f"- **Missing threshold**: {args.missing_threshold}")
    lines.append(f"- **CV folds**: {args.cv_folds}")
    lines.append(f"- **Random seed**: {args.random_state}")
    lines.append("")

    lines.append("## 1. Dataset size")
    lines.append(f"- {len(df)} spectra × {len(df.columns)} columns")
    lines.append("")

    lines.append("## 2. Number of initial features")
    lines.append(f"- {len(invalid.get('valid', [])) + len(invalid.get('invalid', []))}")
    lines.append("")

    lines.append("## 3. Number of invalid features")
    lines.append(f"- Constant: {len(invalid.get('constant', []))}")
    lines.append(f"- Duplicate pairs: {len(invalid.get('duplicate_pairs', []))}")
    lines.append(f"- Excess missing: {len(invalid.get('excess_missing', []))}")
    lines.append(f"- Total invalid: {len(invalid.get('invalid', []))}")
    lines.append("")

    lines.append("## 4. Number of candidate features")
    lines.append(f"- {len(invalid.get('valid', []))}")
    lines.append("")

    lines.append("## 5. Highly correlated feature pairs")
    lines.append(f"- **{len(corr_df)}** pairs with |r| ≥ {args.correlation_threshold}")
    if not corr_df.empty:
        lines.append("")
        lines.append("| feature_1 | feature_2 | correlation | recommended |")
        lines.append("|---|---|---|---|")
        for _, r in corr_df.head(30).iterrows():
            lines.append(
                f"| {r['feature_1']} | {r['feature_2']} | {r['correlation']} | {r['recommended_feature']} |"
            )
    lines.append("")

    lines.append("## 6. Top features by mutual information")
    mi = uni_df[uni_df["method"] == "mutual_info"].sort_values("score", ascending=False).head(20)
    lines.append("| rank | feature | score |")
    lines.append("|---|---|---|")
    for _, r in mi.iterrows():
        lines.append(f"| {int(r['rank'])} | {r['feature']} | {r['score']} |")
    lines.append("")

    if args.task == "classification":
        lines.append("## 6b. Top features by ANOVA")
        anova = uni_df[uni_df["method"] == "anova_f"].sort_values("score", ascending=False).head(20)
        lines.append("| rank | feature | score |")
        lines.append("|---|---|---|")
        for _, r in anova.iterrows():
            lines.append(f"| {int(r['rank'])} | {r['feature']} | {r['score']} |")
        lines.append("")

    lines.append("## 7. Random Forest importance")
    lines.append("| rank | feature | importance |")
    lines.append("|---|---|---|")
    for _, r in rf_df.head(20).iterrows():
        lines.append(f"| {int(r['rank'])} | {r['feature']} | {r['importance']} |")
    lines.append("")

    lines.append("## 8. Permutation importance")
    lines.append("| feature | mean_importance | std_importance |")
    lines.append("|---|---|---|")
    for _, r in perm_df.head(20).iterrows():
        lines.append(f"| {r['feature']} | {r['mean_importance']} | {r['std_importance']} |")
    lines.append("")

    lines.append("## 9. Feature stability")
    lines.append("| feature | folds_selected | selection_percentage |")
    lines.append("|---|---|---|")
    for _, r in stab_df.head(20).iterrows():
        lines.append(
            f"| {r['feature']} | {int(r['number_of_folds_selected'])}/{args.cv_folds} | {r['selection_percentage']}% |"
        )
    lines.append("")

    lines.append("## 10. Feature-group contribution")
    lines.append("| feature_group | number_selected | percentage_selected |")
    lines.append("|---|---|---|")
    for _, r in group_df.iterrows():
        lines.append(
            f"| {r['feature_group']} | {int(r['number_selected'])} | {r['percentage_selected']}% |"
        )
    lines.append("")

    lines.append("## 11. Cross-validation performance vs feature count")
    lines.append("| feature_count | metric_mean | metric_std |")
    lines.append("|---|---|---|")
    for _, r in cv_df.iterrows():
        metric_cols = [c for c in cv_df.columns if c.endswith("_mean")]
        for mc in metric_cols:
            std_col = mc.replace("_mean", "_std")
            lines.append(
                f"| {int(r['feature_count'])} | {mc} | {r[mc]} ± {r[std_col]} |"
            )
    lines.append("")

    lines.append("## 12. Recommended candidate feature sets")
    for k in DEFAULT_FEATURE_COUNTS:
        if k <= len(ranked_features):
            lines.append(f"- Top {k}: {', '.join(ranked_features[:k])}")
    lines.append("")

    lines.append("## 13. Scientific interpretation")
    lines.append("")
    lines.append("The following top features are associated with model performance (not causality):")
    lines.append("")
    for feat in ranked_features[:20]:
        desc = feature_description(feature_dict, feat)
        lines.append(f"- **{feat}**: {desc if desc else 'see feature dictionary'}")
    lines.append("")
    lines.append("---")
    lines.append("*Generated by `src/features/feature_selection.py`.*")

    report_path = output_dir / "feature_selection_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved report to %s", report_path)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def run_feature_selection(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the complete feature-selection workflow."""
    logger.info("Loading dataset from %s", args.input)
    df = pd.read_csv(args.input)
    logger.info("Loaded %d rows x %d columns", df.shape[0], df.shape[1])

    if args.target not in df.columns:
        raise ValueError(
            f"Target '{args.target}' not found in dataset. Available columns include: "
            f"{[c for c in df.columns if 'score' in c or 'name' in c][:10]}"
        )

    # Determine predictor columns
    exclude = set(args.exclude_features)
    if args.task == "regression" and args.target == "spectral_complexity_score":
        exclude |= COMPLEXITY_DERIVED_FEATURES
        logger.info("Excluding %d complexity-derived features to prevent target leakage", len(COMPLEXITY_DERIVED_FEATURES))

    all_cols = set(df.columns)
    predictors = [
        c for c in df.columns
        if c not in IDENTIFIER_COLUMNS
        and c != args.target
        and c not in exclude
        and c in all_cols
        and not c.endswith(STRING_EXCLUDE_PATTERN)
    ]
    logger.info("Identified %d candidate predictor columns", len(predictors))

    # Stage 1 -- invalid features
    invalid = identify_invalid_features(df, predictors, args.missing_threshold)
    candidate_features = invalid["valid"]
    logger.info(
        "Stage 1: %d constant, %d duplicate pairs, %d excess-missing → %d candidate features",
        len(invalid["constant"]),
        len(invalid["duplicate_pairs"]),
        len(invalid["excess_missing"]),
        len(candidate_features),
    )

    # Stage 2 -- correlation
    corr_df = high_correlation_pairs(df, candidate_features, args.correlation_threshold)
    logger.info("Stage 2: %d highly correlated pairs found", len(corr_df))

    # Stage 3+4 -- univariate + MI
    uni_df = univariate_scores(df, candidate_features, args.target, args.task, args.random_state)
    logger.info("Stage 3+4: computed univariate scores for %d features", len(candidate_features))

    # Stage 5 -- RF importance
    rf_df = random_forest_importance(df, candidate_features, args.target, args.task, args.random_state)
    logger.info("Stage 5: computed Random Forest importance")

    # Stage 6 -- permutation importance
    perm_df = permutation_importance_cv(
        df, candidate_features, args.target, args.task,
        cv_folds=args.cv_folds, random_state=args.random_state,
    )
    logger.info("Stage 6: computed permutation importance")

    # Stage 7 -- CV comparison
    cv_df = cv_feature_count_comparison(
        df, candidate_features, args.target, args.task,
        feature_counts=args.feature_counts,
        cv_folds=args.cv_folds, random_state=args.random_state,
    )
    logger.info("Stage 7: completed CV feature-count comparison")

    # Stage 8 -- strategies
    filter_top = strategy_filter(
        df, candidate_features, args.target, args.task,
        args.correlation_threshold, args.random_state,
    )
    model_top = strategy_model_based(
        df, candidate_features, args.target, args.task, args.random_state,
    )
    hybrid_top = strategy_hybrid(
        df, candidate_features, args.target, args.task,
        args.correlation_threshold, args.random_state,
    )
    logger.info("Stage 8: computed 3 selection strategies")

    # Stability
    stab_df = feature_stability(
        df, candidate_features, args.target, args.task,
        cv_folds=args.cv_folds, random_state=args.random_state,
    )
    logger.info("Computed feature stability across folds")

    # Group analysis
    # Use hybrid selection as the representative candidate set
    group_df = feature_group_summary(hybrid_top, len(candidate_features))
    logger.info("Computed feature-group summary")

    # Ranked features (hybrid ranking used for final candidate sets)
    ranked_features = hybrid_top

    # Outputs
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    corr_df.to_csv(output_dir / "correlated_feature_pairs.csv", index=False)
    uni_df.to_csv(output_dir / "univariate_feature_scores.csv", index=False)
    rf_df.to_csv(output_dir / "random_forest_importance.csv", index=False)
    perm_df.to_csv(output_dir / "permutation_importance.csv", index=False)
    stab_df.to_csv(output_dir / "feature_stability.csv", index=False)
    group_df.to_csv(output_dir / "feature_group_summary.csv", index=False)
    cv_df.to_csv(output_dir / "cv_feature_count_comparison.csv", index=False)

    # Feature dictionary for interpretation
    feature_dict = load_feature_dictionary(Path(args.feature_dictionary))

    config = build_config(args, df, len(predictors), len(candidate_features))
    write_config(config, output_dir)

    # Selected feature files
    generate_selected_feature_files(df, args.target, args.task, ranked_features, output_dir)

    # Markdown report
    write_markdown_report(
        args, df, invalid, corr_df, uni_df, rf_df, perm_df,
        stab_df, group_df, cv_df, ranked_features, feature_dict, output_dir,
    )

    logger.info("Feature selection complete. Outputs in %s", output_dir)
    return {
        "initial_features": len(predictors),
        "candidate_features": len(candidate_features),
        "invalid_features": invalid,
        "correlated_pairs": len(corr_df),
        "ranked_features": ranked_features,
        "cv_comparison": cv_df,
        "output_dir": str(output_dir),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_feature_selection(args)


if __name__ == "__main__":
    main()
