"""Test the dataset validator module.

These tests verify that:
- the dataset loads correctly,
- validation completes without crashing,
- reports are generated,
- a quality score is produced,
- the pipeline does not crash on missing values,
- the optional clean export only removes critical-failure rows.
"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.dataset_validator import (
    analyze_class_distribution,
    analyze_data_types,
    analyze_missing_values,
    calculate_dataset_quality_score,
    compute_correlations,
    compute_feature_statistics,
    detect_constant_features,
    detect_duplicate_features,
    detect_infinite_values,
    detect_low_variance_features,
    detect_outliers,
    export_validated_dataset,
    load_dataset,
    run_validation,
    validate_primary_key,
)


def _make_dataset(n: int = 50) -> pd.DataFrame:
    """Build a realistic small mineral spectroscopy feature table."""
    rng = np.random.default_rng(42)
    minerals = ["Albite", "Augite", "Diopside", "Enstatite", "Forsterite"]
    return pd.DataFrame(
        {
            "spectrum_id": [f"spec_{i}" for i in range(n)],
            "mineral_name": [rng.choice(minerals) for _ in range(n)],
            "mean_reflectance": rng.normal(0.5, 0.1, n),
            "spectral_std": rng.normal(0.05, 0.01, n),
            "spectral_entropy": rng.uniform(0.1, 1.0, n),
            "total_absorption_bands": rng.integers(1, 10, n),
            "band_01_center_nm": rng.uniform(400, 2500, n),
            "band_01_depth": rng.uniform(0.0, 0.9, n),
        }
    )


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_load_dataset() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        df = _make_dataset()
        _write_csv(base_dir / "features" / "processed_feature_table.csv", df)
        loaded = load_dataset(base_dir)
        assert isinstance(loaded, pd.DataFrame)
        assert loaded.shape[0] == 50
        # spectrum_id must be read as a string-like dtype (object or pandas StringDtype)
        assert loaded["spectrum_id"].dtype == object or str(loaded["spectrum_id"].dtype) in (
            "string",
            "str",
            "str.dtype",
        )


def test_validate_primary_key_passes() -> None:
    df = _make_dataset()
    result = validate_primary_key(df)
    assert result["passed"] is True
    assert result["unique_ids"] == 50
    assert result["missing_ids"] == 0
    assert result["duplicate_ids"] == 0


def test_validate_primary_key_detects_duplicates() -> None:
    df = _make_dataset(10)
    df.loc[1, "spectrum_id"] = df.loc[0, "spectrum_id"]
    result = validate_primary_key(df)
    assert result["passed"] is False
    assert result["duplicate_ids"] == 2


def test_analyze_missing_values() -> None:
    df = _make_dataset(10)
    df.loc[0:4, "band_01_depth"] = np.nan
    result = analyze_missing_values(df)
    assert "band_01_depth" in result["feature"].values
    row = result[result["feature"] == "band_01_depth"].iloc[0]
    assert row["missing_count"] == 5
    assert row["missing_percent"] == 50.0


def test_analyze_data_types() -> None:
    df = _make_dataset(10)
    types = analyze_data_types(df)
    assert len(types["numeric_columns"]) >= 5
    assert "mineral_name" in types["categorical_columns"]
    assert "spectrum_id" in types["categorical_columns"]


def test_detect_infinite_values() -> None:
    df = _make_dataset(10)
    df.loc[0, "spectral_std"] = np.inf
    df.loc[1, "spectral_entropy"] = -np.inf
    result = detect_infinite_values(df)
    inf_std = result[result["feature"] == "spectral_std"]
    assert len(inf_std) == 1
    assert inf_std.iloc[0]["positive_inf_count"] == 1


def test_detect_duplicate_features() -> None:
    df = _make_dataset(10)
    df["mean_reflectance_copy"] = df["mean_reflectance"]
    result = detect_duplicate_features(df)
    pairs = result[["feature_a", "feature_b"]].apply(sorted, axis=1)
    match = pairs.apply(
        lambda p: p[0] == "mean_reflectance" and p[1] == "mean_reflectance_copy"
    )
    assert match.any()


def test_detect_constant_features() -> None:
    df = _make_dataset(10)
    df["constant_col"] = 42
    result = detect_constant_features(df)
    assert "constant_col" in result["feature"].values


def test_detect_low_variance_features() -> None:
    df = _make_dataset(10)
    df["tiny_var"] = np.linspace(1e-12, 2e-12, len(df))
    result = detect_low_variance_features(df, threshold=1e-8)
    assert "tiny_var" in result["feature"].values


def test_compute_feature_statistics() -> None:
    df = _make_dataset(10)
    stats = compute_feature_statistics(df)
    assert "mean_reflectance" in stats["feature"].values
    row = stats[stats["feature"] == "mean_reflectance"].iloc[0]
    assert set(["min", "max", "mean", "median", "std", "q25", "q75", "skewness", "kurtosis"]).issubset(
        row.index
    )


def test_compute_correlations() -> None:
    df = _make_dataset(20)
    corr, pairs = compute_correlations(df, threshold=0.95)
    assert corr is not None
    assert isinstance(pairs, pd.DataFrame)


def test_detect_outliers() -> None:
    df = _make_dataset(20)
    df.loc[0, "mean_reflectance"] = 50.0  # extreme outlier
    result = detect_outliers(df)
    row = result[result["feature"] == "mean_reflectance"]
    assert len(row) == 1
    assert row.iloc[0]["zscore_outliers"] >= 1 or row.iloc[0]["iqr_outliers"] >= 1


def test_analyze_class_distribution() -> None:
    df = _make_dataset(20)
    dist = analyze_class_distribution(df)
    assert list(dist.columns) == ["class", "count", "percentage"]
    assert dist["count"].sum() == 20


def test_calculate_quality_score() -> None:
    df = _make_dataset(20)
    score = calculate_dataset_quality_score(
        df=df,
        missing_values=pd.DataFrame(),
        duplicate_features=pd.DataFrame(),
        constant_features=pd.DataFrame(),
        data_types={"unexpected_object_columns": []},
        outlier_summary=pd.DataFrame(),
    )
    assert 0.0 <= score["dataset_quality_score"] <= 100.0


def test_export_validated_dataset_removes_critical_rows() -> None:
    df = _make_dataset(10)
    # Duplicate ID
    df.loc[1, "spectrum_id"] = df.loc[0, "spectrum_id"]
    # Empty row (all feature values NaN)
    df.loc[2, [c for c in df.columns if c != "spectrum_id"]] = np.nan
    pk = validate_primary_key(df)

    with TemporaryDirectory() as temp_dir:
        out = Path(temp_dir) / "features" / "validated_feature_table.csv"
        validated, log = export_validated_dataset(df, pk, output_path=out)
        assert out.exists()
        assert log["total_rows_removed"] >= 2
        assert validated["spectrum_id"].is_unique
        assert len(validated) == len(df) - log["total_rows_removed"]


def test_run_validation_generates_reports() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        df = _make_dataset(20)
        # Introduce some missing values
        df.loc[0:3, "band_01_depth"] = np.nan
        _write_csv(base_dir / "features" / "processed_feature_table.csv", df)

        result = run_validation(base_dir=base_dir)

        assert "quality_score" in result
        assert 0.0 <= result["quality_score"]["dataset_quality_score"] <= 100.0

        reports = base_dir / "reports"
        assert (reports / "dataset_validation_report.md").exists()
        assert (reports / "dataset_summary.json").exists()
        assert (reports / "feature_statistics.csv").exists()
        assert (reports / "missing_values.csv").exists()
        assert (reports / "correlated_features.csv").exists()
        assert (reports / "constant_features.csv").exists()
        assert (reports / "low_variance_features.csv").exists()
        assert (reports / "outlier_summary.csv").exists()

        validation_dir = reports / "validation"
        assert (validation_dir / "missing_value_heatmap.png").exists()
        assert (validation_dir / "correlation_heatmap.png").exists()
        assert (validation_dir / "feature_variance_histogram.png").exists()
        assert (validation_dir / "outlier_count_histogram.png").exists()
        assert (validation_dir / "class_distribution.png").exists()
        assert (validation_dir / "feature_type_chart.png").exists()


def test_original_file_not_modified() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        df = _make_dataset(20)
        _write_csv(base_dir / "features" / "processed_feature_table.csv", df)
        original_hash = (base_dir / "features" / "processed_feature_table.csv").read_bytes()

        run_validation(base_dir=base_dir, export_clean=True)

        assert (base_dir / "features" / "processed_feature_table.csv").read_bytes() == original_hash

