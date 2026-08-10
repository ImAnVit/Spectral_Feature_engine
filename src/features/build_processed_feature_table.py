"""Build a reproducible merged feature table for mineral spectroscopy experiments.

This module loads independent feature tables and metadata, validates source tables and primary key
consistency, merges every feature family with an INNER JOIN on spectrum_id, and generates
metadata artifacts and a dataset report.

Why INNER JOIN?
The merged feature table is the single accepted input for future machine learning workflows.
An INNER JOIN enforces that every retained spectrum contains all required feature families.
If any feature family is missing for a spectrum, that spectrum is excluded and the workflow
reports the exact missing spectrum_ids.

Why spectrum_id?
Spectrum_id is the canonical primary key across all source tables. It identifies each measured
spectrum uniquely and guarantees stable row alignment across statistics, absorption,
complexity, chemistry, and metadata sources.

How feature groups are organized:
- statistics: broadband spectral summary features
- absorption: band and absorption-specific descriptors
- complexity: entropy, wavelet, and fractal features
- chemistry: elemental and formula-derived compositional features

How to use processed_feature_table.csv:
Future modules and model-building pipelines should consume this single unified CSV directly.
It is already validated, merged, and annotated with feature dictionary and group metadata.
Do not recompute or re-merge separate feature tables in downstream experiments.
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

PRIMARY_KEY = "spectrum_id"
FEATURE_TABLE_FILES = {
    "statistics": "processed_feature_table_statistics.csv",
    "absorption": "processed_feature_table_absorption.csv",
    "complexity": "processed_feature_table_complexity.csv",
    "chemistry": "processed_feature_table_chemistry.csv",
}
METADATA_FILE = "metadata_database.csv"
OUTPUT_FEATURE_TABLE = "processed_feature_table.csv"
FEATURE_DICTIONARY_FILE = "feature_dictionary.csv"
FEATURE_GROUPS_FILE = "feature_groups.json"
REPORT_FILE = "processed_feature_table_report.md"

SOURCE_MODULES = {
    "statistics": "spectral_statistics_features.py",
    "absorption": "absorption_features.py",
    "complexity": "complexity_features.py",
    "chemistry": "chemistry_features.py",
    "metadata": "metadata_database.csv",
    "identifiers": "processed_feature_table.csv",
}

IDENTIFIER_COLUMNS = ["spectrum_id", "mineral_name", "source_library"]
METADATA_COLUMNS = ["formula", "crystal_system", "space_group", "space_group_number"]
FEATURE_GROUPS = ["statistics", "absorption", "complexity", "chemistry"]


def normalize_primary_key(series: pd.Series | str | object) -> pd.Series | str:
    if isinstance(series, pd.Series):
        return series.astype(str).str.strip()
    return str(series).strip()


def normalize_mapping_key(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def build_spectrum_id_crosswalk(metadata: pd.DataFrame) -> dict[str, str]:
    if "original_filename" not in metadata.columns or "mineral_name" not in metadata.columns:
        return {}

    metadata = metadata.copy()
    metadata["original_filename_normalized"] = (
        metadata["original_filename"].fillna("").astype(str).str.strip()
    )
    metadata = metadata.sort_values(
        ["mineral_name", "original_filename_normalized", PRIMARY_KEY],
        key=lambda col: col.astype(str).str.lower(),
        ignore_index=True,
    )
    metadata["sequence_index"] = metadata.groupby("mineral_name").cumcount() + 1
    metadata["cleaned_spectrum_id"] = (
        metadata["mineral_name"].astype(str)
        + " ("
        + metadata["sequence_index"].astype(str)
        + ")"
    )

    crosswalk: dict[str, str] = {}
    for _, row in metadata.iterrows():
        canonical_id = normalize_primary_key(row[PRIMARY_KEY])
        cleaned_id = normalize_mapping_key(row["cleaned_spectrum_id"])
        crosswalk[cleaned_id] = canonical_id

        filename = row["original_filename_normalized"]
        if filename:
            path = Path(filename).name
            candidates = {
                normalize_mapping_key(path),
                normalize_mapping_key(Path(path).stem),
                normalize_mapping_key(f"{Path(path).stem}.tab"),
                normalize_mapping_key(f"{Path(path).stem}.parquet"),
            }
            for candidate in candidates:
                if candidate:
                    crosswalk[candidate] = canonical_id

    return crosswalk


def canonicalize_table_primary_key(
    df: pd.DataFrame,
    crosswalk: dict[str, str],
    metadata_id_lookup: dict[str, str],
    table_name: str,
) -> pd.DataFrame:
    if PRIMARY_KEY not in df.columns:
        raise ValueError(f"The primary key '{PRIMARY_KEY}' is missing from the {table_name} table.")

    df = df.copy()
    mapped_values: list[str] = []
    missing_values: set[str] = set()

    for raw_value in df[PRIMARY_KEY].astype(str):
        normalized_value = normalize_mapping_key(raw_value)
        if normalized_value in metadata_id_lookup:
            mapped_values.append(metadata_id_lookup[normalized_value])
            continue
        if normalized_value in crosswalk:
            mapped_values.append(crosswalk[normalized_value])
            continue
        missing_values.add(raw_value)
        mapped_values.append("")

    if missing_values:
        raise ValueError(
            f"Unable to canonicalize spectrum_id values for {table_name}. "
            f"Missing mapping for spectrum_ids: {sorted(list(missing_values))[:20]}"
        )

    df[PRIMARY_KEY] = pd.Series(mapped_values, index=df.index)
    duplicates = df[df[PRIMARY_KEY].duplicated(keep=False)][PRIMARY_KEY].unique().tolist()
    if duplicates:
        raise ValueError(
            f"Duplicate {PRIMARY_KEY} values found in {table_name} after canonical mapping: {sorted(duplicates)}"
        )

    return df


def load_feature_tables(base_dir: Path | str = Path.cwd()) -> Dict[str, pd.DataFrame]:
    base_dir = Path(base_dir)
    features_dir = base_dir / "features"
    metadata_dir = base_dir / "metadata"

    tables: Dict[str, pd.DataFrame] = {}
    for group, filename in FEATURE_TABLE_FILES.items():
        path = features_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing feature table: {path}")
        df = pd.read_csv(path, dtype={PRIMARY_KEY: str})
        if group != "metadata":
            drop_cols = [
                col for col in df.columns
                if col in IDENTIFIER_COLUMNS + METADATA_COLUMNS and col != PRIMARY_KEY
            ]
            if drop_cols:
                logger.info("Dropping repeated metadata columns from %s table: %s", group, drop_cols)
                df = df.drop(columns=drop_cols)
        tables[group] = df

    metadata_path = metadata_dir / METADATA_FILE
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
    df_meta_full = pd.read_csv(metadata_path, dtype={PRIMARY_KEY: str})
    df_meta_full[PRIMARY_KEY] = normalize_primary_key(df_meta_full[PRIMARY_KEY])

    keep_cols = [PRIMARY_KEY] + [
        col for col in IDENTIFIER_COLUMNS + METADATA_COLUMNS if col in df_meta_full.columns and col != PRIMARY_KEY
    ]
    keep_cols = list(dict.fromkeys(keep_cols))
    tables["metadata"] = df_meta_full.loc[:, keep_cols].copy()

    crosswalk = build_spectrum_id_crosswalk(df_meta_full)
    metadata_id_lookup = {
        normalize_mapping_key(value): normalize_primary_key(value)
        for value in df_meta_full[PRIMARY_KEY].astype(str)
    }

    for name, df in list(tables.items()):
        if PRIMARY_KEY not in df.columns:
            raise ValueError(f"The primary key '{PRIMARY_KEY}' is missing from the {name} table.")
        df[PRIMARY_KEY] = normalize_primary_key(df[PRIMARY_KEY])
        if name in FEATURE_GROUPS:
            df = canonicalize_table_primary_key(df, crosswalk, metadata_id_lookup, name)
        tables[name] = df

    return tables


def validate_primary_keys(tables: Dict[str, pd.DataFrame]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for name, df in tables.items():
        if df[PRIMARY_KEY].isna().any():
            missing = df[df[PRIMARY_KEY].isna()].index.tolist()
            raise ValueError(
                f"Missing {PRIMARY_KEY} values found in {name} table at rows: {missing}."
            )
        duplicates = df[df[PRIMARY_KEY].duplicated(keep=False)][PRIMARY_KEY].unique()
        if len(duplicates) > 0:
            raise ValueError(
                f"Duplicate {PRIMARY_KEY} values found in {name} table: {sorted(duplicates.tolist())}."
            )
        counts[name] = len(df)

    unique_counts = sorted(set(counts.values()))
    if len(unique_counts) > 1:
        detail = ", ".join(f"{name}={count}" for name, count in counts.items())
        raise ValueError(
            "Feature tables do not contain identical spectrum counts before merge. "
            f"Counts by table: {detail}."
        )

    logger.info("Primary key validation passed for all tables. Identical spectrum count = %d.", unique_counts[0])
    return counts


def validate_tables(tables: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    results: Dict[str, dict] = {}
    acceptable_types = {"int64", "float64", "object", "bool", "category", "string", "str"}

    for name, df in tables.items():
        result: dict = {
            "duplicate_columns": [],
            "constant_columns": [],
            "missing_primary_key": PRIMARY_KEY not in df.columns,
            "unexpected_types": [],
        }

        if df.columns.duplicated().any():
            result["duplicate_columns"] = [
                c for c, dup in zip(df.columns, df.columns.duplicated()) if dup
            ]
        result["constant_columns"] = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]

        for col in df.columns:
            dtype_name = str(df[col].dtype)
            if dtype_name not in acceptable_types:
                result["unexpected_types"].append({col: dtype_name})

        if result["duplicate_columns"]:
            raise ValueError(
                f"Duplicate column names found in the {name} table: {result['duplicate_columns']}"
            )

        if result["missing_primary_key"]:
            raise ValueError(
                f"Missing primary key {PRIMARY_KEY} in {name} table during table validation."
            )

        if result["constant_columns"]:
            logger.warning(
                "Constant columns found in %s table: %s",
                name,
                result["constant_columns"],
            )

        if result["unexpected_types"]:
            logger.warning(
                "Unexpected column types found in %s table: %s",
                name,
                result["unexpected_types"],
            )

        results[name] = result
    return results


def _resolve_merge_duplicates(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    overlap = set(existing.columns).intersection(set(incoming.columns)) - {PRIMARY_KEY}
    if not overlap:
        return incoming

    identifier_overlap = overlap.intersection(set(IDENTIFIER_COLUMNS + METADATA_COLUMNS))
    feature_overlap = overlap - identifier_overlap

    if feature_overlap:
        raise ValueError(
            "Unexpected duplicate feature columns during merge: "
            f"{sorted(feature_overlap)}. Ensure each feature table exports unique column names."
        )

    columns_to_drop = []
    for col in sorted(overlap):
        existing_series = existing[[PRIMARY_KEY, col]].astype(str).set_index(PRIMARY_KEY)[col]
        incoming_series = incoming[[PRIMARY_KEY, col]].astype(str).set_index(PRIMARY_KEY)[col]
        common_index = existing_series.index.intersection(incoming_series.index)
        comparison = pd.DataFrame(
            {
                "existing": existing_series.loc[common_index].fillna(""),
                "incoming": incoming_series.loc[common_index].fillna(""),
            }
        )
        if comparison["existing"].equals(comparison["incoming"]):
            columns_to_drop.append(col)
            continue

        if col in IDENTIFIER_COLUMNS + METADATA_COLUMNS:
            mismatched = comparison[comparison["existing"] != comparison["incoming"]]
            raise ValueError(
                f"Conflicting values for shared identifier/metadata column '{col}' during merge for spectrum_ids: "
                f"{mismatched.index.tolist()[:10]}. Please resolve source inconsistencies before building the processed table."
            )

        raise ValueError(
            f"Unexpected duplicate feature column '{col}' with differing values during merge: "
            f"{col}. Ensure each feature table exports unique column names or consistent duplicate columns."
        )

    return incoming.drop(columns=columns_to_drop)


def merge_feature_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    ordered_keys = ["metadata", "statistics", "absorption", "complexity", "chemistry"]
    merged: pd.DataFrame | None = None
    for key in ordered_keys:
        if merged is None:
            merged = tables[key].copy()
        else:
            incoming = _resolve_merge_duplicates(merged, tables[key])
            merged = merged.merge(incoming, on=PRIMARY_KEY, how="inner", validate="one_to_one")

    if merged is None:
        raise ValueError("No tables available to merge.")

    expected_count = len(next(iter(tables.values())))
    actual_count = len(merged)
    if actual_count < expected_count:
        logger.warning(
            "Row loss detected during inner merge: expected %d spectra, received %d spectra.",
            expected_count,
            actual_count,
        )
        merged_ids = set(merged[PRIMARY_KEY].astype(str).tolist())
        missing_report = {}
        for name, df in tables.items():
            source_ids = set(df[PRIMARY_KEY].astype(str).tolist())
            missing = sorted(source_ids - merged_ids)
            if missing:
                missing_report[name] = {
                    "count": len(missing),
                    "example_missing_ids": missing[:10],
                }
                logger.warning(
                    "Missing spectrum_ids from merged table for %s: %s",
                    name,
                    missing[:10],
                )

        raise ValueError(
            "Row loss detected during inner merge. "
            f"Expected {expected_count} spectra, received {actual_count}. "
            f"Missing ids summary: {missing_report}"
        )

    merged = organize_columns(merged)
    return merged


def organize_columns(df: pd.DataFrame) -> pd.DataFrame:
    available_identifiers = [c for c in IDENTIFIER_COLUMNS if c in df.columns]
    available_metadata = [c for c in METADATA_COLUMNS if c in df.columns]
    ordered = available_identifiers + available_metadata

    remaining = [col for col in df.columns if col not in ordered]
    ordered += remaining

    return df.loc[:, ordered]


def validate_final_dataset(df: pd.DataFrame) -> dict:
    report: dict = {
        "total_spectra": len(df),
        "total_features": df.shape[1] - 1,
        "nan_values": df.isna().sum().to_dict(),
        "inf_values": np.isinf(df.select_dtypes(include=[np.number])).sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_values": {},
        "empty_strings": {},
    }

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_columns:
        negatives = int((df[col] < 0).sum())
        if negatives > 0:
            report["negative_values"][col] = negatives

    string_columns = df.select_dtypes(include=[object, "string"]).columns.tolist()
    for col in string_columns:
        empties = int((df[col].astype(str).str.strip() == "").sum())
        if empties > 0:
            report["empty_strings"][col] = empties

    if report["duplicate_rows"] > 0:
        logger.warning("Detected duplicate rows in the merged dataset: %d", report["duplicate_rows"])
    if any(report["nan_values"].values()):
        logger.warning("Missing values detected in merged dataset.")
    if any(report["inf_values"].values()):
        logger.warning("Infinite values detected in merged dataset.")
    if report["negative_values"]:
        logger.warning(
            "Negative values found where non-negative values are expected: %s",
            report["negative_values"],
        )
    if report["empty_strings"]:
        logger.warning(
            "Empty string values detected in merged dataset: %s",
            report["empty_strings"],
        )

    return report


def infer_feature_group(column: str) -> str:
    if column.startswith("band_") or "absorption" in column:
        return "absorption"
    if "entropy" in column or "fractal" in column or "wavelet" in column:
        return "complexity"
    if column.startswith("element_") or column.startswith("atomic_fraction_") or "formula_entropy" in column:
        return "chemistry"
    if any(column.startswith(prefix) for prefix in ["mean_", "total_", "spectral_"]):
        return "statistics"
    return "statistics"


def infer_description(column: str, group: str) -> str:
    if column == "spectrum_id":
        return "Unique spectrum identifier for each measured spectrum."
    if column == "mineral_name":
        return "Assigned mineral name for the spectrum."
    if column == "source_library":
        return "Source library or repository that produced the spectrum."
    if column == "formula":
        return "Mineral chemical formula from metadata."
    if column == "crystal_system":
        return "Crystal system assigned to the mineral."
    if column == "space_group":
        return "International space group symbol for the mineral."
    if column == "space_group_number":
        return "International space group number for the mineral."
    if group == "statistics":
        return f"Statistical descriptor from the standardized spectrum: {column}."
    if group == "absorption":
        return f"Absorption feature computed from the spectral curve: {column}."
    if group == "complexity":
        return f"Complexity-based feature describing spectral structure: {column}."
    if group == "chemistry":
        return f"Chemistry-derived feature describing elemental composition or formula properties: {column}."
    return f"Feature in group {group}: {column}."


def infer_units(column: str) -> str:
    column_lower = column.lower()
    if column_lower.endswith("_nm") or "center" in column_lower or "wavelength" in column_lower:
        return "nm"
    if "reflectance" in column_lower or "absorption" in column_lower:
        return "reflectance"
    if "fraction" in column_lower:
        return "fraction"
    if "entropy" in column_lower:
        return "nats"
    if "number" in column_lower or "count" in column_lower:
        return "count"
    return ""


def infer_expected_range(column: str, group: str) -> str:
    column_lower = column.lower()
    if "reflectance" in column_lower:
        return "0-1"
    if "entropy" in column_lower:
        return "0-inf"
    if "fraction" in column_lower or "atomic_fraction" in column_lower:
        return "0-1"
    if column_lower.endswith("_nm") or "center" in column_lower:
        return "0-inf"
    if "number" in column_lower or "count" in column_lower or "total" in column_lower:
        return "0-inf"
    if column_lower == "space_group_number":
        return "1-inf"
    return "unknown"


def feature_data_type(series: pd.Series) -> str:
    dtype = series.dtype
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return "string"


def generate_feature_dictionary(
    df: pd.DataFrame,
    group_columns: Dict[str, list[str]],
    base_dir: Path | str = Path.cwd(),
) -> pd.DataFrame:
    feature_rows = []
    for column in df.columns:
        group = determine_feature_group(column, group_columns)
        source_module = SOURCE_MODULES.get(group, "processed_feature_table.csv")
        data_type = feature_data_type(df[column])
        feature_rows.append(
            {
                "feature_name": column,
                "feature_group": group,
                "description": infer_description(column, group),
                "source_module": source_module,
                "data_type": data_type,
                "units": infer_units(column),
                "expected_range": infer_expected_range(column, group),
            }
        )

    dictionary = pd.DataFrame(feature_rows)
    metadata_dir = Path(base_dir) / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    dictionary_path = metadata_dir / FEATURE_DICTIONARY_FILE
    dictionary.to_csv(dictionary_path, index=False)
    logger.info("Saved feature dictionary to %s", dictionary_path)
    return dictionary


def generate_feature_groups(
    df: pd.DataFrame,
    group_columns: Dict[str, list[str]],
    base_dir: Path | str = Path.cwd(),
) -> dict:
    groups: dict[str, list[str]] = {group: [] for group in FEATURE_GROUPS}
    for column in df.columns:
        group = determine_feature_group(column, group_columns)
        if group in groups:
            groups[group].append(column)
    output_path = Path(base_dir) / "metadata" / FEATURE_GROUPS_FILE
    Path(base_dir).joinpath("metadata").mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(groups, handle, indent=2)
    logger.info("Saved feature groups to %s", output_path)
    return groups


def generate_dataset_report(
    df: pd.DataFrame,
    validation_report: dict,
    feature_groups: dict[str, list[str]],
    base_dir: Path | str = Path.cwd(),
) -> str:
    base_dir = Path(base_dir)
    report_dir = base_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / REPORT_FILE

    total_spectra = len(df)
    total_features = df.shape[1] - 1
    numerical_features = df.select_dtypes(include=[np.number]).shape[1]
    categorical_features = df.select_dtypes(exclude=[np.number]).shape[1]
    creation_date = datetime.now().isoformat()
    software_version = platform.python_version()

    lines = [
        "# Processed Feature Table Report",
        "",
        f"**Creation date:** {creation_date}",
        f"**Software version:** Python {software_version}",
        "",
        f"- Total spectra: {total_spectra}",
        f"- Total features: {total_features}",
        f"- Numerical features: {numerical_features}",
        f"- Categorical features: {categorical_features}",
        "",
        "## Features per category",
        "",
    ]
    for group, columns in feature_groups.items():
        lines.append(f"- **{group}**: {len(columns)} features")
    lines += ["", "## Validation summary", ""]

    if validation_report:
        lines.append(f"- Duplicate rows: {validation_report['duplicate_rows']}")
        lines.append(
            f"- Missing values: {sum(v > 0 for v in validation_report['nan_values'].values())} columns with missing values"
        )
        lines.append(
            f"- Infinite values: {sum(v > 0 for v in validation_report['inf_values'].values())} columns with infinite values"
        )
        lines.append(f"- Negative values: {len(validation_report['negative_values'])}")
        lines.append(f"- Empty string columns: {len(validation_report['empty_strings'])}")
    else:
        lines.append("- No validation issues detected.")

    lines += ["", "## Missing values summary", ""]
    for column, value in validation_report["nan_values"].items():
        if value > 0:
            lines.append(f"- {column}: {value}")
    lines += ["", "## Data types summary", ""]
    dtype_counts = df.dtypes.astype(str).value_counts()
    for dtype, count in dtype_counts.items():
        lines.append(f"- {dtype}: {count} columns")

    output_text = "\n".join(lines)
    report_path.write_text(output_text, encoding="utf-8")
    logger.info("Saved dataset report to %s", report_path)
    return output_text


def save_processed_feature_table(df: pd.DataFrame, base_dir: Path | str = Path.cwd()) -> Path:
    output_path = Path(base_dir) / "features" / OUTPUT_FEATURE_TABLE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved processed feature table to %s", output_path)
    return output_path


def collect_feature_group_columns(tables: Dict[str, pd.DataFrame]) -> Dict[str, list[str]]:
    groups: Dict[str, list[str]] = {group: [] for group in FEATURE_GROUPS}
    for group, df in tables.items():
        if group in FEATURE_GROUPS:
            groups[group] = [col for col in df.columns if col != PRIMARY_KEY]
    return groups


def determine_feature_group(column: str, group_columns: Dict[str, list[str]]) -> str:
    if column in IDENTIFIER_COLUMNS:
        return "identifiers"
    if column in METADATA_COLUMNS:
        return "metadata"
    for group, columns in group_columns.items():
        if column in columns:
            return group
    return infer_feature_group(column)


def build_processed_feature_table(base_dir: Path | str = Path.cwd()) -> dict:
    base_dir = Path(base_dir)
    tables = load_feature_tables(base_dir)
    validate_primary_keys(tables)
    validate_tables(tables)
    merged = merge_feature_tables(tables)
    validation_report = validate_final_dataset(merged)
    group_columns = collect_feature_group_columns(tables)
    feature_groups = generate_feature_groups(merged, group_columns, base_dir)
    generate_feature_dictionary(merged, group_columns, base_dir)
    generate_dataset_report(merged, validation_report, feature_groups, base_dir)
    output_path = save_processed_feature_table(merged, base_dir)
    return {
        "processed_feature_table": merged,
        "feature_groups": feature_groups,
        "validation_report": validation_report,
        "output_path": output_path,
    }


def main() -> None:
    result = build_processed_feature_table()
    logger.info("Processed feature table build completed: %s", result["output_path"])


if __name__ == "__main__":
    main()
