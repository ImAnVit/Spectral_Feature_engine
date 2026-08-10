"""Test the processed feature table build module."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_processed_feature_table import (
    build_processed_feature_table,
    load_feature_tables,
    validate_primary_keys,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_load_feature_tables() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        (base_dir / "features").mkdir(parents=True, exist_ok=True)
        (base_dir / "metadata").mkdir(parents=True, exist_ok=True)

        write_csv(
            base_dir / "features" / "processed_feature_table_statistics.csv",
            [
                {"spectrum_id": "s1", "mean_reflectance": 0.1, "spectral_variance": 0.01},
                {"spectrum_id": "s2", "mean_reflectance": 0.2, "spectral_variance": 0.02},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_absorption.csv",
            [
                {"spectrum_id": "s1", "total_absorption_bands": 2, "band_01_center_nm": 850},
                {"spectrum_id": "s2", "total_absorption_bands": 1, "band_01_center_nm": 920},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_complexity.csv",
            [
                {"spectrum_id": "s1", "spectral_entropy": 1.1, "fractal_dimension": 2.0},
                {"spectrum_id": "s2", "spectral_entropy": 1.2, "fractal_dimension": 2.1},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_chemistry.csv",
            [
                {"spectrum_id": "s1", "element_Fe": 5.0, "atomic_fraction_Fe": 0.17, "formula_entropy": 0.5},
                {"spectrum_id": "s2", "element_Fe": 6.0, "atomic_fraction_Fe": 0.18, "formula_entropy": 0.55},
            ],
        )
        write_csv(
            base_dir / "metadata" / "metadata_database.csv",
            [
                {
                    "spectrum_id": "s1",
                    "mineral_name": "Quartz",
                    "source_library": "LibraryA",
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "space_group_number": 152,
                },
                {
                    "spectrum_id": "s2",
                    "mineral_name": "Feldspar",
                    "source_library": "LibraryB",
                    "formula": "KAlSi3O8",
                    "crystal_system": "triclinic",
                    "space_group": "P1",
                    "space_group_number": 1,
                },
            ],
        )

        tables = load_feature_tables(base_dir)
        assert set(tables.keys()) == {"statistics", "absorption", "complexity", "chemistry", "metadata"}
        assert len(tables["statistics"]) == 2


def test_validate_primary_keys() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        (base_dir / "features").mkdir(parents=True, exist_ok=True)
        (base_dir / "metadata").mkdir(parents=True, exist_ok=True)

        write_csv(
            base_dir / "features" / "processed_feature_table_statistics.csv",
            [
                {"spectrum_id": "s1", "mean_reflectance": 0.1, "spectral_variance": 0.01},
                {"spectrum_id": "s2", "mean_reflectance": 0.2, "spectral_variance": 0.02},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_absorption.csv",
            [
                {"spectrum_id": "s1", "total_absorption_bands": 2, "band_01_center_nm": 850},
                {"spectrum_id": "s2", "total_absorption_bands": 1, "band_01_center_nm": 920},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_complexity.csv",
            [
                {"spectrum_id": "s1", "spectral_entropy": 1.1, "fractal_dimension": 2.0},
                {"spectrum_id": "s2", "spectral_entropy": 1.2, "fractal_dimension": 2.1},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_chemistry.csv",
            [
                {"spectrum_id": "s1", "element_Fe": 5.0, "atomic_fraction_Fe": 0.17, "formula_entropy": 0.5},
                {"spectrum_id": "s2", "element_Fe": 6.0, "atomic_fraction_Fe": 0.18, "formula_entropy": 0.55},
            ],
        )
        write_csv(
            base_dir / "metadata" / "metadata_database.csv",
            [
                {
                    "spectrum_id": "s1",
                    "mineral_name": "Quartz",
                    "source_library": "LibraryA",
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "space_group_number": 152,
                },
                {
                    "spectrum_id": "s2",
                    "mineral_name": "Feldspar",
                    "source_library": "LibraryB",
                    "formula": "KAlSi3O8",
                    "crystal_system": "triclinic",
                    "space_group": "P1",
                    "space_group_number": 1,
                },
            ],
        )

        tables = load_feature_tables(base_dir)
        counts = validate_primary_keys(tables)
        assert set(counts.values()) == {2}


def test_build_processed_feature_table_canonicalizes_cleaned_spectrum_ids() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        (base_dir / "features").mkdir(parents=True, exist_ok=True)
        (base_dir / "metadata").mkdir(parents=True, exist_ok=True)

        write_csv(
            base_dir / "features" / "processed_feature_table_statistics.csv",
            [
                {"spectrum_id": "Quartz (1)", "mean_reflectance": 0.1, "spectral_variance": 0.01},
                {"spectrum_id": "Quartz (2)", "mean_reflectance": 0.2, "spectral_variance": 0.02},
                {"spectrum_id": "Feldspar (1)", "mean_reflectance": 0.15, "spectral_variance": 0.015},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_absorption.csv",
            [
                {"spectrum_id": "Quartz (1)", "total_absorption_bands": 2, "band_01_center_nm": 850},
                {"spectrum_id": "Quartz (2)", "total_absorption_bands": 1, "band_01_center_nm": 920},
                {"spectrum_id": "Feldspar (1)", "total_absorption_bands": 3, "band_01_center_nm": 760},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_complexity.csv",
            [
                {"spectrum_id": "Quartz (1)", "spectral_entropy": 1.1, "fractal_dimension": 2.0},
                {"spectrum_id": "Quartz (2)", "spectral_entropy": 1.2, "fractal_dimension": 2.1},
                {"spectrum_id": "Feldspar (1)", "spectral_entropy": 0.9, "fractal_dimension": 1.8},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_chemistry.csv",
            [
                {"spectrum_id": "quartz_meta_1", "element_Fe": 5.0, "atomic_fraction_Fe": 0.17, "formula_entropy": 0.5},
                {"spectrum_id": "quartz_meta_2", "element_Fe": 6.0, "atomic_fraction_Fe": 0.18, "formula_entropy": 0.55},
                {"spectrum_id": "feldspar_meta_1", "element_Fe": 4.0, "atomic_fraction_Fe": 0.12, "formula_entropy": 0.45},
            ],
        )
        write_csv(
            base_dir / "metadata" / "metadata_database.csv",
            [
                {
                    "spectrum_id": "quartz_meta_1",
                    "mineral_name": "Quartz",
                    "source_library": "LibraryA",
                    "original_filename": "quartz_a.tab",
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "space_group_number": 152,
                },
                {
                    "spectrum_id": "quartz_meta_2",
                    "mineral_name": "Quartz",
                    "source_library": "LibraryA",
                    "original_filename": "quartz_b.tab",
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "space_group_number": 152,
                },
                {
                    "spectrum_id": "feldspar_meta_1",
                    "mineral_name": "Feldspar",
                    "source_library": "LibraryB",
                    "original_filename": "feld1.tab",
                    "formula": "KAlSi3O8",
                    "crystal_system": "triclinic",
                    "space_group": "P1",
                    "space_group_number": 1,
                },
            ],
        )

        result = build_processed_feature_table(base_dir)
        merged = result["processed_feature_table"]
        assert set(merged["spectrum_id"]) == {
            "quartz_meta_1",
            "quartz_meta_2",
            "feldspar_meta_1",
        }
        assert len(merged) == 3
        assert not merged.columns.duplicated().any()
        assert Path(result["output_path"]).exists()


def test_build_processed_feature_table_outputs_merged_table() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        (base_dir / "features").mkdir(parents=True, exist_ok=True)
        (base_dir / "metadata").mkdir(parents=True, exist_ok=True)

        write_csv(
            base_dir / "features" / "processed_feature_table_statistics.csv",
            [
                {"spectrum_id": "s1", "mean_reflectance": 0.1, "spectral_variance": 0.01},
                {"spectrum_id": "s2", "mean_reflectance": 0.2, "spectral_variance": 0.02},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_absorption.csv",
            [
                {"spectrum_id": "s1", "total_absorption_bands": 2, "band_01_center_nm": 850},
                {"spectrum_id": "s2", "total_absorption_bands": 1, "band_01_center_nm": 920},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_complexity.csv",
            [
                {"spectrum_id": "s1", "spectral_entropy": 1.1, "fractal_dimension": 2.0},
                {"spectrum_id": "s2", "spectral_entropy": 1.2, "fractal_dimension": 2.1},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_chemistry.csv",
            [
                {"spectrum_id": "s1", "element_Fe": 5.0, "atomic_fraction_Fe": 0.17, "formula_entropy": 0.5},
                {"spectrum_id": "s2", "element_Fe": 6.0, "atomic_fraction_Fe": 0.18, "formula_entropy": 0.55},
            ],
        )
        write_csv(
            base_dir / "metadata" / "metadata_database.csv",
            [
                {
                    "spectrum_id": "s1",
                    "mineral_name": "Quartz",
                    "source_library": "LibraryA",
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "space_group_number": 152,
                },
                {
                    "spectrum_id": "s2",
                    "mineral_name": "Feldspar",
                    "source_library": "LibraryB",
                    "formula": "KAlSi3O8",
                    "crystal_system": "triclinic",
                    "space_group": "P1",
                    "space_group_number": 1,
                },
            ],
        )

        result = build_processed_feature_table(base_dir)
        merged = result["processed_feature_table"]
        assert len(merged) == 2
        assert not merged.columns.duplicated().any()
        assert merged.loc[merged["spectrum_id"] == "s2", "mineral_name"].iloc[0] == "Feldspar"
        assert Path(result["output_path"]).exists()


def test_build_processed_feature_table_feature_count() -> None:
    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir)
        (base_dir / "features").mkdir(parents=True, exist_ok=True)
        (base_dir / "metadata").mkdir(parents=True, exist_ok=True)

        write_csv(
            base_dir / "features" / "processed_feature_table_statistics.csv",
            [
                {"spectrum_id": "s1", "mean_reflectance": 0.1, "spectral_variance": 0.01},
                {"spectrum_id": "s2", "mean_reflectance": 0.2, "spectral_variance": 0.02},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_absorption.csv",
            [
                {"spectrum_id": "s1", "total_absorption_bands": 2, "band_01_center_nm": 850},
                {"spectrum_id": "s2", "total_absorption_bands": 1, "band_01_center_nm": 920},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_complexity.csv",
            [
                {"spectrum_id": "s1", "spectral_entropy": 1.1, "fractal_dimension": 2.0},
                {"spectrum_id": "s2", "spectral_entropy": 1.2, "fractal_dimension": 2.1},
            ],
        )
        write_csv(
            base_dir / "features" / "processed_feature_table_chemistry.csv",
            [
                {"spectrum_id": "s1", "element_Fe": 5.0, "atomic_fraction_Fe": 0.17, "formula_entropy": 0.5},
                {"spectrum_id": "s2", "element_Fe": 6.0, "atomic_fraction_Fe": 0.18, "formula_entropy": 0.55},
            ],
        )
        write_csv(
            base_dir / "metadata" / "metadata_database.csv",
            [
                {
                    "spectrum_id": "s1",
                    "mineral_name": "Quartz",
                    "source_library": "LibraryA",
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "space_group_number": 152,
                },
                {
                    "spectrum_id": "s2",
                    "mineral_name": "Feldspar",
                    "source_library": "LibraryB",
                    "formula": "KAlSi3O8",
                    "crystal_system": "triclinic",
                    "space_group": "P1",
                    "space_group_number": 1,
                },
            ],
        )

        result = build_processed_feature_table(base_dir)
        merged = result["processed_feature_table"]
        assert merged.shape[1] == 16
