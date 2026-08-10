"""Tests for the cross-validation-safe feature-selection module.

These tests verify that the feature-selection framework:
  - loads input correctly
  - excludes identifier columns
  - handles the target correctly
  - detects constant / duplicate / high-missing features
  - computes correlation, mutual information, and feature importance
  - runs cross-validation without target leakage
  - produces selected feature tables with expected columns
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.feature_selection import (
    DEFAULT_CORRELATION_THRESHOLD,
    DEFAULT_MISSING_THRESHOLD,
    IDENTIFIER_COLUMNS,
    PRIMARY_KEY,
    cv_feature_count_comparison,
    detect_constant_features,
    detect_duplicate_features,
    feature_stability,
    features_with_excess_missing,
    generate_selected_feature_files,
    high_correlation_pairs,
    identify_invalid_features,
    permutation_importance_cv,
    random_forest_importance,
    run_feature_selection,
    strategy_filter,
    strategy_hybrid,
    strategy_model_based,
    univariate_scores,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_dataset(n_rows: int = 100, n_classes: int = 3) -> pd.DataFrame:
    """Create a small synthetic dataset mimicking the mineral spectroscopy table."""
    rng = np.random.default_rng(42)
    classes = [f"Mineral_{i}" for i in range(n_classes)]
    data = {
        PRIMARY_KEY: [f"spec_{i}" for i in range(n_rows)],
        "mineral_name": [classes[i % n_classes] for i in range(n_rows)],
        "source_library": ["relab"] * n_rows,
        "formula": ["NaAlSi3O8"] * n_rows,
        "crystal_system": ["triclinic"] * n_rows,
        "space_group": ["C-1"] * n_rows,
        "space_group_number": rng.integers(1, 20, n_rows).astype(float),
        "mean_reflectance": rng.uniform(0.1, 0.9, n_rows),
        "median_reflectance": rng.uniform(0.1, 0.9, n_rows),
        "spectral_entropy": rng.uniform(0.5, 2.0, n_rows),
        "peak_count": rng.integers(1, 10, n_rows).astype(float),
        "total_absorption_bands": rng.integers(1, 8, n_rows).astype(float),
        "band_01_center_nm": rng.uniform(400, 2500, n_rows),
        "band_02_center_nm": rng.uniform(400, 2500, n_rows),
        "atomic_fraction_Fe": rng.uniform(0.0, 0.5, n_rows),
        "atomic_fraction_Si": rng.uniform(0.0, 0.5, n_rows),
        "element_Fe": rng.integers(0, 2, n_rows).astype(float),
        "element_Si": rng.integers(0, 2, n_rows).astype(float),
        "spectral_complexity_score": rng.uniform(0.0, 1.0, n_rows),
        "feature_quality_flag": ["GOOD"] * n_rows,
        "absorption_quality_flag": ["GOOD"] * n_rows,
        "complexity_quality_flag": ["GOOD"] * n_rows,
        "chemistry_quality_flag": ["GOOD"] * n_rows,
    }
    df = pd.DataFrame(data)
    # Add a constant feature
    df["constant_feature"] = 1.0
    # Add a duplicate feature
    df["duplicate_of_mean"] = df["mean_reflectance"]
    # Add a high-missing feature
    df["high_missing"] = np.nan
    df.loc[:5, "high_missing"] = 1.0
    return df


def _predictors(df: pd.DataFrame, target: str = "mineral_name") -> list[str]:
    """Return candidate predictor columns (excluding identifiers and target)."""
    return [
        c for c in df.columns
        if c not in IDENTIFIER_COLUMNS
        and c != target
        and not c.endswith(("_flag", "_code", "_date", "_origin", "_library", "system"))
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestInputLoading:
    def test_input_loads_correctly(self, tmp_path: Path) -> None:
        df = _make_dataset()
        path = tmp_path / "features.csv"
        df.to_csv(path, index=False)
        loaded = pd.read_csv(path)
        assert loaded.shape == df.shape
        assert PRIMARY_KEY in loaded.columns
        assert "mineral_name" in loaded.columns


class TestIdentifierExclusion:
    def test_identifier_columns_excluded(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        for col in IDENTIFIER_COLUMNS:
            assert col not in predictors, f"{col} should be excluded"
        assert "mean_reflectance" in predictors
        assert "spectral_entropy" in predictors
        assert "space_group_number" in predictors


class TestTargetHandling:
    def test_target_not_in_predictors(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df, target="mineral_name")
        assert "mineral_name" not in predictors

    def test_regression_target_handled(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df, target="spectral_complexity_score")
        assert "spectral_complexity_score" not in predictors


class TestConstantFeatures:
    def test_constant_feature_detected(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        constant = detect_constant_features(df, predictors)
        assert "constant_feature" in constant


class TestDuplicateFeatures:
    def test_duplicate_feature_detected(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        pairs = detect_duplicate_features(df, predictors)
        pair_set = {tuple(sorted(p)) for p in pairs}
        assert ("duplicate_of_mean", "mean_reflectance") in pair_set


class TestExcessMissing:
    def test_high_missing_feature_detected(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        excess = features_with_excess_missing(df, predictors, DEFAULT_MISSING_THRESHOLD)
        assert "high_missing" in excess


class TestInvalidFeatureIdentification:
    def test_identify_invalid_features(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        result = identify_invalid_features(df, predictors, DEFAULT_MISSING_THRESHOLD)
        assert "constant_feature" in result["constant"]
        assert "high_missing" in result["excess_missing"]
        # mean_reflectance is removed because duplicate_of_mean is its duplicate
        assert "mean_reflectance" not in result["valid"]
        assert "median_reflectance" in result["valid"]
        assert "constant_feature" not in result["valid"]


class TestCorrelationFilter:
    def test_correlation_filter_works(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        corr_df = high_correlation_pairs(df, predictors, DEFAULT_CORRELATION_THRESHOLD)
        # duplicate_of_mean and mean_reflectance should be perfectly correlated
        assert not corr_df.empty
        pair_set = {
            tuple(sorted([r["feature_1"], r["feature_2"]]))
            for _, r in corr_df.iterrows()
        }
        assert ("duplicate_of_mean", "mean_reflectance") in pair_set


class TestUnivariateScores:
    def test_classification_univariate(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        scores = univariate_scores(df, predictors, "mineral_name", "classification")
        assert "anova_f" in scores["method"].values
        assert "mutual_info" in scores["method"].values
        assert "feature" in scores.columns
        assert "score" in scores.columns
        assert "rank" in scores.columns

    def test_regression_univariate(self) -> None:
        df = _make_dataset()
        # Must exclude the target from predictors to avoid duplicate columns
        predictors = _predictors(df, target="spectral_complexity_score")
        scores = univariate_scores(df, predictors, "spectral_complexity_score", "regression")
        assert "f_regression" in scores["method"].values
        assert "mutual_info" in scores["method"].values


class TestFeatureImportance:
    def test_random_forest_importance(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        imp = random_forest_importance(df, predictors, "mineral_name", "classification")
        assert "feature" in imp.columns
        assert "importance" in imp.columns
        assert "rank" in imp.columns
        assert len(imp) == len(predictors)
        # Ranks should be 1..N
        assert imp["rank"].tolist() == list(range(1, len(predictors) + 1))


class TestPermutationImportance:
    def test_permutation_importance_cv(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        perm = permutation_importance_cv(
            df, predictors, "mineral_name", "classification",
            cv_folds=3, random_state=42,
        )
        assert "feature" in perm.columns
        assert "mean_importance" in perm.columns
        assert "std_importance" in perm.columns
        assert len(perm) == len(predictors)


class TestCrossValidation:
    def test_cv_feature_count_comparison(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        cv = cv_feature_count_comparison(
            df, predictors, "mineral_name", "classification",
            feature_counts=[5, 10], cv_folds=3, random_state=42,
        )
        assert "feature_count" in cv.columns
        assert "accuracy_mean" in cv.columns
        assert "accuracy_std" in cv.columns
        assert len(cv) == 2  # one row per feature count


class TestNoTargetLeakage:
    def test_target_not_used_as_predictor(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df, target="mineral_name")
        assert "mineral_name" not in predictors

    def test_complexity_derived_features_excluded_for_regression(self) -> None:
        """When target is spectral_complexity_score, complexity-derived features
        must be excluded to prevent target leakage."""
        from src.features.feature_selection import COMPLEXITY_DERIVED_FEATURES

        df = _make_dataset()
        # Simulate the exclusion logic used in run_feature_selection
        exclude = set(COMPLEXITY_DERIVED_FEATURES)
        predictors = [
            c for c in df.columns
            if c not in IDENTIFIER_COLUMNS
            and c != "spectral_complexity_score"
            and c not in exclude
            and not c.endswith(("_flag", "_code", "_date", "_origin", "_library", "system"))
        ]
        assert "spectral_entropy" not in predictors
        assert "peak_count" not in predictors


class TestSelectedFeatureTables:
    def test_selected_feature_tables_contain_expected_columns(self, tmp_path: Path) -> None:
        df = _make_dataset()
        ranked = ["mean_reflectance", "spectral_entropy", "atomic_fraction_Fe"]
        out_dir = tmp_path / "reports" / "feature_selection"
        generate_selected_feature_files(df, "mineral_name", "classification", ranked, out_dir)

        # Output should be in features/selected/ as per project spec
        # All top-K files are generated (padded with remaining candidates if needed)
        for k in [10, 20, 30, 50, 100]:
            path = Path("features") / "selected" / f"classification_top{k}.csv"
            assert path.exists(), f"{path} should exist"
            sel = pd.read_csv(path)
            assert PRIMARY_KEY in sel.columns
            assert "mineral_name" in sel.columns
            # The ranked features should be present (they are always in the top of the list)
            for feat in ranked[:min(k, len(ranked))]:
                assert feat in sel.columns
            # Should have at most k feature columns + spectrum_id + target
            # (if dataset has fewer features than requested, it is capped)
            assert len(sel.columns) <= k + 2
            assert len(sel.columns) >= 2  # at least spectrum_id + target


class TestStrategies:
    def test_strategy_filter(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        selected = strategy_filter(
            df, predictors, "mineral_name", "classification",
            top_k=10, random_state=42,
        )
        assert len(selected) <= 10
        assert len(selected) > 0

    def test_strategy_model_based(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        selected = strategy_model_based(
            df, predictors, "mineral_name", "classification",
            top_k=10, random_state=42,
        )
        assert len(selected) <= 10
        assert len(selected) > 0

    def test_strategy_hybrid(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        selected = strategy_hybrid(
            df, predictors, "mineral_name", "classification",
            top_k=10, random_state=42,
        )
        assert len(selected) <= 10
        assert len(selected) > 0


class TestFeatureStability:
    def test_feature_stability(self) -> None:
        df = _make_dataset()
        predictors = _predictors(df)
        stab = feature_stability(
            df, predictors, "mineral_name", "classification",
            cv_folds=3, random_state=42, top_k=10,
        )
        assert "feature" in stab.columns
        assert "number_of_folds_selected" in stab.columns
        assert "selection_percentage" in stab.columns
        assert len(stab) == len(predictors)
        # Percentages should be between 0 and 100
        assert stab["selection_percentage"].between(0, 100).all()


class TestEndToEnd:
    def test_run_feature_selection_classification(self, tmp_path: Path) -> None:
        df = _make_dataset(n_rows=60)
        input_path = tmp_path / "features.csv"
        df.to_csv(input_path, index=False)

        from src.features.feature_selection import parse_args

        args = parse_args(
            [
                "--input", str(input_path),
                "--target", "mineral_name",
                "--task", "classification",
                "--output-dir", str(tmp_path / "reports" / "feature_selection"),
                "--cv-folds", "3",
                "--random-state", "42",
                "--feature-counts", "5", "10",
            ]
        )
        result = run_feature_selection(args)
        assert result["candidate_features"] > 0
        assert len(result["ranked_features"]) > 0

        # Verify report files exist
        out_dir = tmp_path / "reports" / "feature_selection"
        for fname in [
            "correlated_feature_pairs.csv",
            "univariate_feature_scores.csv",
            "random_forest_importance.csv",
            "permutation_importance.csv",
            "feature_stability.csv",
            "feature_group_summary.csv",
            "cv_feature_count_comparison.csv",
            "feature_selection_config.json",
            "feature_selection_report.md",
        ]:
            assert (out_dir / fname).exists(), f"{fname} should exist"

    def test_run_feature_selection_regression_missing_target(self, tmp_path: Path) -> None:
        """Regression mode should raise a clear error if the target doesn't exist."""
        df = _make_dataset(n_rows=60)
        input_path = tmp_path / "features.csv"
        df.to_csv(input_path, index=False)

        from src.features.feature_selection import parse_args

        args = parse_args(
            [
                "--input", str(input_path),
                "--target", "nonexistent_target",
                "--task", "regression",
                "--output-dir", str(tmp_path / "reports" / "feature_selection"),
                "--cv-folds", "3",
            ]
        )
        with pytest.raises(ValueError, match="not found in dataset"):
            run_feature_selection(args)
