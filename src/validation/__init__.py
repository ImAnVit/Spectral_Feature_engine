"""Validation package for the spectral feature engine.

This package contains the final Quality Assurance (QA) stage before machine learning.
The dataset validator inspects, validates, summarizes, and reports on the complete
machine learning dataset without ever modifying the original processed feature table.
"""

from src.validation.dataset_validator import (
    analyze_class_distribution,
    analyze_data_types,
    analyze_memory_usage,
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
    generate_validation_report,
    generate_visual_reports,
    load_dataset,
    run_validation,
    validate_primary_key,
)

__all__ = [
    "analyze_class_distribution",
    "analyze_data_types",
    "analyze_memory_usage",
    "analyze_missing_values",
    "calculate_dataset_quality_score",
    "compute_correlations",
    "compute_feature_statistics",
    "detect_constant_features",
    "detect_duplicate_features",
    "detect_infinite_values",
    "detect_low_variance_features",
    "detect_outliers",
    "export_validated_dataset",
    "generate_validation_report",
    "generate_visual_reports",
    "load_dataset",
    "run_validation",
    "validate_primary_key",
]

