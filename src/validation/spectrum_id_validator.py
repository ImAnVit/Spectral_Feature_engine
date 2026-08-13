"""Spectrum ID Validator - Verify and correct spectrum_id consistency across feature tables.

This module validates that all feature tables use consistent, correct spectrum_id values
before they can be merged for machine learning. It uses metadata/metadata_database.csv as
the authoritative reference for valid spectrum_id values.

Key responsibilities:
1. Load all available feature tables and the metadata reference.
2. Verify every table contains a spectrum_id column.
3. Check for missing, duplicated, or invalid spectrum_id values.
4. Compare feature table IDs against the metadata reference.
5. Identify missing, extra, duplicated, and inconsistent IDs.
6. Safely standardize formatting inconsistencies (whitespace, case, derived ID formats).
7. Never invent, rename, or generate new IDs.
8. Save corrected versions without overwriting originals.
9. Generate a comprehensive validation report.

The derived ID format (e.g., "Albite (1)") is a sequence-based label generated from the
canonical spectrum_id. The crosswalk logic (identical to build_processed_feature_table.py)
maps these derived labels back to their canonical spectrum_id values. This is a safe,
reversible standardization - no new IDs are created.

Outputs:
- reports/validation/spectrum_id_validation_report.md : Human-readable validation report
- reports/validation/spectrum_id_validation_summary.json : Machine-readable summary
- features/validated/ : Corrected feature tables (originals never overwritten)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
OUTPUT_DIR = "features/validated"
REPORT_DIR = "reports/validation"
REPORT_FILE = "spectrum_id_validation_report.md"
SUMMARY_FILE = "spectrum_id_validation_summary.json"


def normalize_primary_key(series: pd.Series | str | object) -> pd.Series | str:
    """Strip whitespace from spectrum_id values."""
    if isinstance(series, pd.Series):
        return series.astype(str).str.strip()
    return str(series).strip()


def normalize_mapping_key(value: object) -> str:
    """Normalize a value for use as a mapping key (lowercase, stripped)."""
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def build_spectrum_id_crosswalk(metadata: pd.DataFrame) -> dict[str, str]:
    """Build a crosswalk mapping derived IDs and filenames to canonical spectrum_ids.

    This replicates the logic in build_processed_feature_table.py. The derived
    format "Mineral (N)" is a sequence-based label generated from the canonical
    spectrum_id. Mapping it back to the canonical ID is a safe, reversible
    standardization - no new IDs are created.
    """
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


def load_all_tables(base_dir: Path | str = Path.cwd()) -> Dict[str, pd.DataFrame]:
    """Load all feature tables and the metadata reference."""
    base_dir = Path(base_dir)
    features_dir = base_dir / "features"
    metadata_dir = base_dir / "metadata"

    tables: Dict[str, pd.DataFrame] = {}
    for name, filename in FEATURE_TABLE_FILES.items():
        path = features_dir / filename
        if not path.exists():
            logger.warning("Feature table not found, skipping: %s", path)
            continue
        df = pd.read_csv(path, dtype={PRIMARY_KEY: str})
        tables[name] = df
        logger.info("Loaded %s table: %d rows, %d columns", name, len(df), len(df.columns))

    metadata_path = metadata_dir / METADATA_FILE
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    df_meta = pd.read_csv(metadata_path, dtype={PRIMARY_KEY: str})
    df_meta[PRIMARY_KEY] = normalize_primary_key(df_meta[PRIMARY_KEY])
    tables["metadata"] = df_meta
    logger.info("Loaded metadata table: %d rows, %d columns", len(df_meta), len(df_meta.columns))

    return tables


def check_spectrum_id_column(df: pd.DataFrame, table_name: str) -> bool:
    """Check that the table contains a spectrum_id column."""
    if PRIMARY_KEY not in df.columns:
        logger.error("Table '%s' is missing the '%s' column.", table_name, PRIMARY_KEY)
        return False
    return True


def analyze_ids(df: pd.DataFrame, table_name: str) -> Dict[str, Any]:
    """Analyze spectrum_id values for missing, duplicated, and invalid entries."""
    result: Dict[str, Any] = {
        "table": table_name,
        "total_rows": len(df),
        "has_spectrum_id_column": PRIMARY_KEY in df.columns,
        "missing_ids": [],
        "duplicate_ids": [],
        "empty_ids": [],
        "invalid_ids": [],
        "unique_id_count": 0,
    }

    if not result["has_spectrum_id_column"]:
        return result

    ids = df[PRIMARY_KEY].astype(str).str.strip()

    # Missing / empty IDs
    missing_mask = ids.isna() | (ids == "") | (ids.str.lower() == "nan")
    result["missing_ids"] = df.loc[missing_mask, PRIMARY_KEY].astype(str).tolist()

    # Duplicate IDs (excluding missing)
    valid_ids = ids[~missing_mask]
    dup_mask = valid_ids.duplicated(keep=False)
    result["duplicate_ids"] = sorted(valid_ids[dup_mask].unique().tolist())

    # Empty string IDs
    empty_mask = ids == ""
    result["empty_ids"] = df.loc[empty_mask, PRIMARY_KEY].astype(str).tolist()

    result["unique_id_count"] = int(valid_ids.nunique())

    return result


def compare_with_metadata(
    df: pd.DataFrame,
    metadata_ids: set[str],
    crosswalk: dict[str, str],
    metadata_id_lookup: dict[str, str],
    table_name: str,
) -> Dict[str, Any]:
    """Compare feature table IDs against the metadata reference.

    Returns:
        Dict with:
        - direct_matches: IDs that match metadata exactly
        - mapped_matches: IDs that map to metadata via crosswalk (derived format)
        - missing_ids: metadata IDs not present in this table
        - extra_ids: IDs in this table not found in metadata (unmappable)
        - unmapped_ids: IDs that could not be mapped to any canonical ID
    """
    result: Dict[str, Any] = {
        "table": table_name,
        "direct_matches": [],
        "mapped_matches": [],
        "missing_ids": [],
        "extra_ids": [],
        "unmapped_ids": [],
        "canonical_id_map": {},
    }

    if PRIMARY_KEY not in df.columns:
        return result

    ids = df[PRIMARY_KEY].astype(str).str.strip()
    valid_ids = ids[ids != ""].dropna().unique().tolist()

    table_canonical_ids: set[str] = set()
    for raw_id in valid_ids:
        normalized = normalize_mapping_key(raw_id)
        if normalized in metadata_id_lookup:
            canonical = metadata_id_lookup[normalized]
            result["direct_matches"].append(raw_id)
            result["canonical_id_map"][raw_id] = canonical
            table_canonical_ids.add(canonical)
        elif normalized in crosswalk:
            canonical = crosswalk[normalized]
            result["mapped_matches"].append(raw_id)
            result["canonical_id_map"][raw_id] = canonical
            table_canonical_ids.add(canonical)
        else:
            result["unmapped_ids"].append(raw_id)

    result["extra_ids"] = sorted(set(valid_ids) - set(result["direct_matches"]) - set(result["mapped_matches"]))
    result["missing_ids"] = sorted(metadata_ids - table_canonical_ids)

    return result


def standardize_spectrum_ids(
    df: pd.DataFrame,
    crosswalk: dict[str, str],
    metadata_id_lookup: dict[str, str],
    table_name: str,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Standardize spectrum_id values to canonical form.

    Only safe, reversible mappings are applied:
    - Whitespace stripping (always safe)
    - Direct metadata ID match (always safe)
    - Crosswalk mapping from derived format (safe, reversible)

    Returns:
        (corrected_df, corrections_list)
    """
    if PRIMARY_KEY not in df.columns:
        return df, []

    df = df.copy()
    corrections: List[Dict[str, str]] = []

    for idx, raw_value in df[PRIMARY_KEY].items():
        original = str(raw_value).strip()
        normalized = normalize_mapping_key(original)

        if normalized in metadata_id_lookup:
            canonical = metadata_id_lookup[normalized]
        elif normalized in crosswalk:
            canonical = crosswalk[normalized]
        else:
            # Cannot map - leave as-is and report
            continue

        if original != canonical:
            corrections.append(
                {
                    "table": table_name,
                    "row_index": int(idx),
                    "original_id": original,
                    "canonical_id": canonical,
                }
            )
            df.at[idx, PRIMARY_KEY] = canonical

    return df, corrections


def validate_no_duplicates_after_correction(
    df: pd.DataFrame, table_name: str
) -> List[str]:
    """Check for duplicate spectrum_ids after correction."""
    if PRIMARY_KEY not in df.columns:
        return []
    ids = df[PRIMARY_KEY].astype(str).str.strip()
    valid = ids[ids != ""]
    duplicates = valid[valid.duplicated(keep=False)].unique().tolist()
    if duplicates:
        logger.warning(
            "Duplicate spectrum_ids in %s after correction: %s",
            table_name,
            sorted(duplicates)[:20],
        )
    return sorted(duplicates)


def generate_report(
    results: Dict[str, Any],
    base_dir: Path | str = Path.cwd(),
) -> str:
    """Generate a human-readable validation report."""
    base_dir = Path(base_dir)
    report_dir = base_dir / REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / REPORT_FILE

    lines = [
        "# Spectrum ID Validation Report",
        "",
        f"**Generated:** {datetime.now().isoformat()}",
        "",
        "## Summary",
        "",
        f"- Metadata reference IDs: {results['metadata_total_ids']}",
        f"- Feature tables analyzed: {len(results['tables'])}",
        "",
        "## Per-Table Analysis",
        "",
    ]

    for table_name, table_result in results["tables"].items():
        lines.append(f"### {table_name}")
        lines.append("")
        lines.append(f"- Total rows: {table_result['analysis']['total_rows']}")
        lines.append(f"- Has spectrum_id column: {table_result['analysis']['has_spectrum_id_column']}")
        lines.append(f"- Unique IDs: {table_result['analysis']['unique_id_count']}")
        lines.append(f"- Missing IDs: {len(table_result['analysis']['missing_ids'])}")
        lines.append(f"- Duplicate IDs: {len(table_result['analysis']['duplicate_ids'])}")
        lines.append(f"- Empty IDs: {len(table_result['analysis']['empty_ids'])}")
        lines.append("")

        comparison = table_result["comparison"]
        lines.append(f"- Direct metadata matches: {len(comparison['direct_matches'])}")
        lines.append(f"- Mapped via crosswalk (derived format): {len(comparison['mapped_matches'])}")
        lines.append(f"- Missing from metadata: {len(comparison['missing_ids'])}")
        lines.append(f"- Extra/unmappable IDs: {len(comparison['extra_ids'])}")
        lines.append(f"- Unmapped IDs: {len(comparison['unmapped_ids'])}")
        lines.append("")

        if comparison["missing_ids"]:
            lines.append(f"  **Missing IDs (in metadata but not in table):** {len(comparison['missing_ids'])}")
            lines.append("")
            for sid in comparison["missing_ids"][:20]:
                lines.append(f"  - `{sid}`")
            if len(comparison["missing_ids"]) > 20:
                lines.append(f"  - ... and {len(comparison['missing_ids']) - 20} more")
            lines.append("")

        if comparison["extra_ids"]:
            lines.append(f"  **Extra IDs (in table but not in metadata):** {len(comparison['extra_ids'])}")
            lines.append("")
            for sid in comparison["extra_ids"][:20]:
                lines.append(f"  - `{sid}`")
            if len(comparison["extra_ids"]) > 20:
                lines.append(f"  - ... and {len(comparison['extra_ids']) - 20} more")
            lines.append("")

        if comparison["unmapped_ids"]:
            lines.append(f"  **Unmapped IDs (could not be resolved):** {len(comparison['unmapped_ids'])}")
            lines.append("")
            for sid in comparison["unmapped_ids"][:20]:
                lines.append(f"  - `{sid}`")
            if len(comparison["unmapped_ids"]) > 20:
                lines.append(f"  - ... and {len(comparison['unmapped_ids']) - 20} more")
            lines.append("")

        corrections = table_result["corrections"]
        lines.append(f"- Corrections applied: {len(corrections)}")
        if corrections:
            lines.append("")
            lines.append("  **Sample of corrections applied:**")
            lines.append("")
            lines.append("  | Row | Original ID | Canonical ID |")
            lines.append("  |-----|-------------|--------------|")
            for corr in corrections[:20]:
                lines.append(
                    f"  | {corr['row_index']} | `{corr['original_id']}` | `{corr['canonical_id']}` |"
                )
            if len(corrections) > 20:
                lines.append(f"  | ... | ... | ... ({len(corrections) - 20} more) |")
        lines.append("")

        duplicates_after = table_result["duplicates_after_correction"]
        lines.append(f"- Duplicates after correction: {len(duplicates_after)}")
        if duplicates_after:
            lines.append("")
            for sid in duplicates_after[:20]:
                lines.append(f"  - `{sid}`")
            lines.append("")

        lines.append("---")
        lines.append("")

    # Final matching summary
    lines.append("## Final Valid Matching IDs")
    lines.append("")
    lines.append("| Table | Total IDs | Valid Matching IDs | Match Rate |")
    lines.append("|-------|-----------|-------------------|-------------|")
    for table_name, table_result in results["tables"].items():
        total = table_result["analysis"]["total_rows"]
        valid = table_result["final_valid_matching_ids"]
        rate = (valid / total * 100) if total > 0 else 0
        lines.append(f"| {table_name} | {total} | {valid} | {rate:.1f}% |")
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- `metadata_database.csv` is the authoritative reference for valid spectrum_id values.")
    lines.append("- Derived IDs (e.g., `Albite (1)`) are sequence-based labels generated from canonical spectrum_ids.")
    lines.append("- The crosswalk maps derived IDs back to their canonical spectrum_id values - no new IDs are created.")
    lines.append("- Corrected tables are saved to `features/validated/` - originals are never overwritten.")
    lines.append("- Feature values are never modified; only spectrum_id formatting is standardized.")

    output_text = "\n".join(lines)
    report_path.write_text(output_text, encoding="utf-8")
    logger.info("Saved validation report to %s", report_path)
    return output_text


def save_corrected_tables(
    corrected_tables: Dict[str, pd.DataFrame],
    base_dir: Path | str = Path.cwd(),
) -> List[Path]:
    """Save corrected feature tables to features/validated/ without overwriting originals."""
    base_dir = Path(base_dir)
    output_dir = base_dir / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    for name, df in corrected_tables.items():
        if name == "metadata":
            continue
        original_filename = FEATURE_TABLE_FILES.get(name)
        if original_filename is None:
            continue
        output_path = output_dir / original_filename
        df.to_csv(output_path, index=False)
        saved_paths.append(output_path)
        logger.info("Saved corrected %s table to %s", name, output_path)

    return saved_paths


def validate_spectrum_ids(base_dir: Path | str = Path.cwd()) -> Dict[str, Any]:
    """Main entry point: validate spectrum_id consistency across all feature tables."""
    base_dir = Path(base_dir)
    tables = load_all_tables(base_dir)

    # Build crosswalk and metadata lookup
    metadata = tables["metadata"]
    metadata_ids = set(metadata[PRIMARY_KEY].astype(str).str.strip().tolist())
    metadata_id_lookup = {
        normalize_mapping_key(value): normalize_primary_key(value)
        for value in metadata[PRIMARY_KEY].astype(str)
    }
    crosswalk = build_spectrum_id_crosswalk(metadata)

    results: Dict[str, Any] = {
        "metadata_total_ids": len(metadata_ids),
        "tables": {},
    }

    corrected_tables: Dict[str, pd.DataFrame] = {}

    for table_name, df in tables.items():
        if table_name == "metadata":
            continue

        logger.info("=" * 60)
        logger.info("Validating table: %s", table_name)
        logger.info("=" * 60)

        # 1. Check spectrum_id column
        has_column = check_spectrum_id_column(df, table_name)
        if not has_column:
            results["tables"][table_name] = {
                "analysis": {
                    "total_rows": len(df),
                    "has_spectrum_id_column": False,
                    "missing_ids": [],
                    "duplicate_ids": [],
                    "empty_ids": [],
                    "invalid_ids": [],
                    "unique_id_count": 0,
                },
                "comparison": {
                    "direct_matches": [],
                    "mapped_matches": [],
                    "missing_ids": [],
                    "extra_ids": [],
                    "unmapped_ids": [],
                    "canonical_id_map": {},
                },
                "corrections": [],
                "duplicates_after_correction": [],
                "final_valid_matching_ids": 0,
            }
            continue

        # 2. Analyze IDs
        analysis = analyze_ids(df, table_name)
        logger.info("  Total rows: %d", analysis["total_rows"])
        logger.info("  Unique IDs: %d", analysis["unique_id_count"])
        logger.info("  Missing IDs: %d", len(analysis["missing_ids"]))
        logger.info("  Duplicate IDs: %d", len(analysis["duplicate_ids"]))

        # 3. Compare with metadata
        comparison = compare_with_metadata(
            df, metadata_ids, crosswalk, metadata_id_lookup, table_name
        )
        logger.info("  Direct metadata matches: %d", len(comparison["direct_matches"]))
        logger.info("  Mapped via crosswalk: %d", len(comparison["mapped_matches"]))
        logger.info("  Missing from metadata: %d", len(comparison["missing_ids"]))
        logger.info("  Extra/unmappable IDs: %d", len(comparison["extra_ids"]))
        logger.info("  Unmapped IDs: %d", len(comparison["unmapped_ids"]))

        # 4. Standardize IDs
        corrected_df, corrections = standardize_spectrum_ids(
            df, crosswalk, metadata_id_lookup, table_name
        )
        logger.info("  Corrections applied: %d", len(corrections))

        # 5. Check duplicates after correction
        duplicates_after = validate_no_duplicates_after_correction(corrected_df, table_name)

        # 6. Count final valid matching IDs
        final_ids = set(
            corrected_df[PRIMARY_KEY].astype(str).str.strip().tolist()
        ) - {""}
        final_valid = len(final_ids.intersection(metadata_ids))
        logger.info("  Final valid matching IDs: %d", final_valid)

        results["tables"][table_name] = {
            "analysis": analysis,
            "comparison": comparison,
            "corrections": corrections,
            "duplicates_after_correction": duplicates_after,
            "final_valid_matching_ids": final_valid,
        }

        corrected_tables[table_name] = corrected_df

    # Save corrected tables
    saved_paths = save_corrected_tables(corrected_tables, base_dir)
    results["saved_corrected_tables"] = [str(p) for p in saved_paths]

    # Generate report
    report_text = generate_report(results, base_dir)

    # Save machine-readable summary
    summary_path = Path(base_dir) / REPORT_DIR / SUMMARY_FILE
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Saved validation summary to %s", summary_path)

    return results


def main() -> None:
    results = validate_spectrum_ids()
    logger.info("Spectrum ID validation completed.")


if __name__ == "__main__":
    main()