"""
Test script for the chemistry feature extraction module.

Verifies the formula parser, elemental extraction, atomic fraction normalization,
entropy calculation, categorical encoding, and final output structure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.chemistry_features import (
    calculate_atomic_fractions,
    calculate_formula_entropy,
    encode_categorical_metadata,
    encode_crystal_system,
    extract_elements,
    load_metadata,
    parse_formula,
    process_all_metadata,
    validate_metadata,
)


def test_parse_formula_examples() -> None:
    expected = {
        "SiO2": {"Si": 1.0, "O": 2.0},
        "CaCO3": {"Ca": 1.0, "C": 1.0, "O": 3.0},
        "CaSO4·2H2O": {"Ca": 1.0, "S": 1.0, "O": 5.0, "H": 4.0},
        "(Mg,Fe)2SiO4": {"Mg": 1.0, "Fe": 1.0, "Si": 1.0, "O": 4.0},
        "Fe0.5Mg0.5SiO4": {"Fe": 0.5, "Mg": 0.5, "Si": 1.0, "O": 4.0},
    }

    for formula, expected_counts in expected.items():
        parsed = parse_formula(formula)
        assert parsed == expected_counts


def test_extract_elements() -> None:
    metadata = pd.DataFrame(
        {
            "formula": ["SiO2", "CaCO3", "(Mg,Fe)2SiO4", ""],
        }
    )
    elements = extract_elements(metadata)
    assert elements == ["C", "Ca", "Fe", "Mg", "O", "Si"]


def test_atomic_fraction_normalization() -> None:
    counts = parse_formula("CaCO3")
    fractions = calculate_atomic_fractions(counts)
    assert np.isclose(sum(fractions.values()), 1.0)
    assert fractions["Ca"] == fractions["C"]
    assert fractions["O"] == 3.0 / 5.0


def test_formula_entropy() -> None:
    fractions = {"A": 0.5, "B": 0.5}
    entropy = calculate_formula_entropy(fractions)
    assert np.isclose(entropy, 1.0)


def test_encode_categorical_metadata(tmp_path: Path) -> None:
    metadata = pd.DataFrame(
        {
            "measurement_type": ["reflectance", "emission", "reflectance"],
            "instrument": ["FTIR", "UV-VIS", "FTIR"],
            "source_library": ["relab", "usgs", "relab"],
        }
    )
    encoding_path = tmp_path / "feature_encodings.json"
    encoded, encodings = encode_categorical_metadata(
        metadata,
        ["measurement_type", "instrument", "source_library"],
        encoding_path=encoding_path,
    )

    assert "measurement_type_code" in encoded.columns
    assert "instrument_code" in encoded.columns
    assert "source_library_code" in encoded.columns
    assert set(encodings["measurement_type"]) == {"emission", "reflectance"}
    assert set(encodings["instrument"]) == {"FTIR", "UV-VIS"}
    assert set(encodings["source_library"]) == {"relab", "usgs"}

    with encoding_path.open("r", encoding="utf-8") as fp:
        loaded = json.load(fp)
    assert loaded == encodings


def test_validate_metadata_flag() -> None:
    row = pd.Series(
        {
            "formula": "SiO2",
            "crystal_system": "trigonal",
            "space_group": "P3_1",
            "measurement_type": "reflectance",
            "source_library": "relab",
            "quality_score": 95,
            "coverage": 1.0,
        }
    )
    flag, issues = validate_metadata(row, formula_counts=parse_formula("SiO2"))
    assert flag == "GOOD"
    assert issues == []


def test_validate_metadata_warning_for_missing_metadata() -> None:
    row = pd.Series(
        {
            "formula": "",
            "crystal_system": "unknown",
            "space_group": "",
            "measurement_type": "reflectance",
            "source_library": "relab",
            "quality_score": 95,
            "coverage": 1.0,
        }
    )
    flag, issues = validate_metadata(row, formula_counts={})
    assert flag == "WARNING"
    assert "missing formula" in issues
    assert "missing crystal_system" in issues
    assert "missing space_group" in issues


def test_process_all_metadata_output_columns() -> None:
    feature_table = process_all_metadata()
    assert not feature_table.empty
    required_columns = [
        "spectrum_id",
        "mineral_name",
        "formula",
        "space_group_number",
        "crystal_system_code",
        "number_of_unique_elements",
        "formula_entropy",
        "quality_score",
        "chemistry_quality_flag",
    ]
    missing = [col for col in required_columns if col not in feature_table.columns]
    assert not missing, f"Missing output columns: {missing}"

    assert (Path("metadata") / "feature_encodings.json").exists()

    # At least one row should include the quality flag column
    assert feature_table["chemistry_quality_flag"].isin({"GOOD", "WARNING", "FAILED"}).all()


if __name__ == "__main__":
    test_parse_formula_examples()
    test_extract_elements()
    test_atomic_fraction_normalization()
    test_formula_entropy()
    test_encode_categorical_metadata(Path("tmp"))
    test_validate_metadata_flag()
    test_process_all_metadata_output_columns()
    print("All chemistry feature tests passed.")
