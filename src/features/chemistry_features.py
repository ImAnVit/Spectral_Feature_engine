"""
Chemical and Crystallographic Feature Extraction
================================================

Purpose
-------
Convert mineral chemistry and crystallographic metadata into reproducible
machine-learning descriptors. This module works only with metadata and does
not read or process spectral data.

This feature engineering module produces:
- Elemental stoichiometry and normalized atomic fractions
- Chemical complexity descriptors such as formula entropy
- Crystal system encoding and symmetry order
- Measurement metadata encodings and provenance fields
- Quality control flags for metadata completeness and formula validity

Elemental composition is important because mineral spectra are driven by the
atoms that make up the crystal lattice. Normalized atomic fractions and per-
element stoichiometry capture the chemical fingerprint of a mineral without
processing the spectral signal.

Crystal symmetry is important because the crystal system and space group can
influence absorption band positions, intensities, and the number of allowed
vibrational modes. Higher symmetry systems tend to produce more constrained
spectral behavior, while lower symmetry systems can exhibit greater structural
complexity.

Formula entropy is included as a chemical complexity descriptor. When a
formula contains many elements with similar atomic fractions, entropy is higher
and the mineral may present more complex or overlapping spectral features.

Categorical encoding schemes are persisted in ``metadata/feature_encodings.json``
so the same integer mapping can be reused every time the metadata is processed.
This preserves reproducibility across feature engineering runs.

The output is saved as ``features/processed_feature_table_chemistry.csv`` and
can be merged later with the feature tables produced by the spectral, absorption,
and complexity modules using ``spectrum_id`` as the unique key.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger = logging.getLogger("chemistry_features")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(_handler)

# ---------------------------------------------------------------------------
# Data locations
# ---------------------------------------------------------------------------
METADATA_PATH = Path("metadata") / "metadata_database.csv"
OUTPUT_CSV = Path("features") / "processed_feature_table_chemistry.csv"
ENCODING_JSON = Path("metadata") / "feature_encodings.json"

# ---------------------------------------------------------------------------
# Crystal system encoding
# ---------------------------------------------------------------------------
CRYSTAL_SYSTEM_ENCODING: Dict[str, int] = {
    "triclinic": 1,
    "monoclinic": 2,
    "orthorhombic": 3,
    "tetragonal": 4,
    "trigonal": 5,
    "hexagonal": 6,
    "cubic": 7,
}

CRYSTAL_SYMMETRY_ORDER: Dict[str, int] = {
    "triclinic": 1,
    "monoclinic": 2,
    "orthorhombic": 3,
    "tetragonal": 4,
    "trigonal": 5,
    "hexagonal": 6,
    "cubic": 7,
}

CRYSTAL_SYSTEM_UNKNOWN = 0

TOKEN_PATTERN = re.compile(r"([A-Z][a-z]?|[0-9]+(?:\.[0-9]+)?|[()\[\]{}]|[.,·])")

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
        Metadata DataFrame.
    """
    if metadata_path is None:
        metadata_path = METADATA_PATH

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    logger.info("Loaded metadata: %d rows from %s", len(metadata), metadata_path)
    return metadata


def _clean_string(value: Optional[object]) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _is_missing_value(value: Optional[object]) -> bool:
    cleaned = _clean_string(value).lower()
    return cleaned == "" or cleaned in {"unknown", "n/a", "na", "none", "nan"}


def _tokenize_formula(formula: str) -> List[str]:
    formula = formula.strip()
    if not formula:
        return []
    tokens = TOKEN_PATTERN.findall(formula.replace(" ", ""))
    if not tokens:
        raise ValueError(f"Unable to tokenize formula: '{formula}'")
    return tokens


def _parse_multiplier(tokens: List[str], pos: int) -> Tuple[float, int]:
    if pos < len(tokens) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", tokens[pos]):
        return float(tokens[pos]), pos + 1
    return 1.0, pos


def _normalize_mixed_occupancy(counts: Counter[str]) -> Counter[str]:
    if len(counts) <= 1:
        return counts
    if all(value == 1 for value in counts.values()):
        factor = 1.0 / len(counts)
        return Counter({element: amount * factor for element, amount in counts.items()})
    return counts


def _parse_formula_segment(tokens: List[str], pos: int, end_token: Optional[str] = None) -> Tuple[Counter[str], int, bool]:
    counts: Counter[str] = Counter()
    comma_group = False

    while pos < len(tokens):
        token = tokens[pos]

        if end_token is not None and token == end_token:
            break

        if token == ",":
            comma_group = True
            pos += 1
            continue

        if token in "([{":
            close_token = {"(": ")", "[": "]", "{": "}"}[token]
            pos += 1
            inner_counts, pos, inner_comma_group = _parse_formula_segment(tokens, pos, end_token=close_token)
            if pos >= len(tokens) or tokens[pos] != close_token:
                raise ValueError(f"Unmatched group delimiter in formula at token '{token}'")
            pos += 1
            multiplier, pos = _parse_multiplier(tokens, pos)
            if inner_comma_group:
                inner_counts = _normalize_mixed_occupancy(inner_counts)
            for element, amount in inner_counts.items():
                counts[element] += amount * multiplier
            comma_group = comma_group or inner_comma_group
            continue

        if token in ")]}":
            break

        if token in ".·":
            pos += 1
            continue

        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token):
            multiplier = float(token)
            pos += 1
            if pos >= len(tokens):
                raise ValueError("Trailing multiplier without element or group in formula")
            next_token = tokens[pos]
            if next_token in "([{":
                close_token = {"(": ")", "[": "]", "{": "}"}[next_token]
                pos += 1
                inner_counts, pos, inner_comma_group = _parse_formula_segment(tokens, pos, end_token=close_token)
                if pos >= len(tokens) or tokens[pos] != close_token:
                    raise ValueError("Malformed formula after leading multiplier")
                pos += 1
                additional_multiplier, pos = _parse_multiplier(tokens, pos)
                if inner_comma_group:
                    inner_counts = _normalize_mixed_occupancy(inner_counts)
                for element, amount in inner_counts.items():
                    counts[element] += amount * multiplier * additional_multiplier
                comma_group = comma_group or inner_comma_group
                continue
            if re.fullmatch(r"[A-Z][a-z]?", next_token):
                element = next_token
                pos += 1
                number, pos = _parse_multiplier(tokens, pos)
                counts[element] += multiplier * number
                continue
            raise ValueError(f"Unexpected token after numeric prefix: '{next_token}'")

        if re.fullmatch(r"[A-Z][a-z]?", token):
            element = token
            pos += 1
            number, pos = _parse_multiplier(tokens, pos)
            counts[element] += number
            continue

        raise ValueError(f"Invalid formula token: '{token}'")

    return counts, pos, comma_group


def parse_formula(formula: str) -> Dict[str, float]:
    """Parse a mineral chemical formula into elemental stoichiometry.

    Supports:
    - parentheses and nested groups
    - hydrates separated by ``·`` or ``.``
    - decimal coefficients
    - mixed occupancies like ``(Mg,Fe)2``
    - fractional occupancies

    Parameters
    ----------
    formula : str
        Chemical formula string.

    Returns
    -------
    Dict[str, float]
        Stoichiometric amounts keyed by element symbol.

    Raises
    ------
    ValueError
        If the formula cannot be parsed.
    """
    if not isinstance(formula, str):
        raise ValueError("Formula must be a string")

    normalized = formula.replace(" ", "").strip()
    if not normalized:
        raise ValueError("Formula is empty")

    tokens = _tokenize_formula(normalized)
    total_counts: Counter[str] = Counter()
    counts, pos, _ = _parse_formula_segment(tokens, 0, end_token=None)
    if pos != len(tokens):
        raise ValueError(f"Could not parse entire formula: '{formula}'")
    total_counts.update(counts)

    if not total_counts:
        raise ValueError(f"No elements parsed from formula: '{formula}'")

    return {element: float(amount) for element, amount in total_counts.items()}


def extract_elements(metadata: pd.DataFrame, formula_column: str = "formula") -> List[str]:
    """Determine every unique element present in the metadata formulas."""
    elements: set[str] = set()
    for formula in metadata.get(formula_column, pd.Series(dtype=str)):
        if not isinstance(formula, str) or not formula.strip():
            continue
        try:
            counts = parse_formula(formula)
        except ValueError:
            continue
        elements.update(counts.keys())
    return sorted(elements)


def calculate_atomic_fractions(elemental_counts: Dict[str, float]) -> Dict[str, float]:
    """Normalize elemental stoichiometry into atomic fractions."""
    total_atoms = sum(elemental_counts.values())
    if total_atoms <= 0:
        return {element: 0.0 for element in elemental_counts}
    return {element: amount / total_atoms for element, amount in elemental_counts.items()}


def calculate_formula_entropy(atomic_fractions: Dict[str, float]) -> float:
    """Compute Shannon entropy from atomic fractions."""
    if not atomic_fractions:
        return 0.0
    fractions = np.array([value for value in atomic_fractions.values() if value > 0.0], dtype=float)
    if fractions.size == 0:
        return 0.0
    entropy = -np.sum(fractions * np.log2(fractions))
    return float(entropy)


def encode_crystal_system(crystal_system: Optional[str]) -> Tuple[int, int]:
    """Encode a crystal system string into an integer code and symmetry order."""
    if not isinstance(crystal_system, str) or not crystal_system.strip():
        return CRYSTAL_SYSTEM_UNKNOWN, CRYSTAL_SYSTEM_UNKNOWN
    normalized = crystal_system.strip().lower()
    code = CRYSTAL_SYSTEM_ENCODING.get(normalized, CRYSTAL_SYSTEM_UNKNOWN)
    order = CRYSTAL_SYMMETRY_ORDER.get(normalized, CRYSTAL_SYSTEM_UNKNOWN)
    return code, order


def encode_categorical_metadata(
    metadata: pd.DataFrame,
    categorical_columns: List[str],
    encoding_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """Encode categorical metadata columns with consistent integer mapping."""
    metadata = metadata.copy()
    encodings: Dict[str, Dict[str, int]] = {}

    for column in categorical_columns:
        raw_values = metadata.get(column, pd.Series(dtype=str)).fillna("").astype(str).str.strip()
        categories = sorted({value for value in raw_values if value != ""})
        mapping = {category: idx + 1 for idx, category in enumerate(categories)}
        metadata[f"{column}_code"] = raw_values.map(lambda value: mapping.get(value, 0)).astype(int)
        encodings[column] = mapping
        logger.info("Encoded %d categories for %s", len(mapping), column)

    if encoding_path is None:
        encoding_path = ENCODING_JSON
    encoding_path.parent.mkdir(parents=True, exist_ok=True)
    with encoding_path.open("w", encoding="utf-8") as fp:
        json.dump(encodings, fp, indent=2)
    logger.info("Saved categorical encodings to %s", encoding_path)

    return metadata, encodings


def validate_metadata(row: pd.Series, formula_counts: Optional[Dict[str, float]] = None) -> Tuple[str, List[str]]:
    """Validate metadata and return a quality flag plus issue list."""
    issues: List[str] = []
    formula = _clean_string(row.get("formula", ""))

    formula_invalid = False
    if _is_missing_value(formula):
        issues.append("missing formula")
    elif formula_counts is None:
        try:
            parse_formula(formula)
        except ValueError as exc:
            issues.append(f"invalid formula: {exc}")
            formula_invalid = True
    elif not formula_counts:
        issues.append("invalid formula")
        formula_invalid = True

    if _is_missing_value(row.get("crystal_system", "")):
        issues.append("missing crystal_system")

    if _is_missing_value(row.get("space_group", "")):
        issues.append("missing space_group")

    for required in ["measurement_type", "source_library", "quality_score", "coverage"]:
        if _is_missing_value(row.get(required)):
            issues.append(f"missing {required}")

    if formula_invalid:
        flag = "FAILED"
    elif issues:
        flag = "WARNING"
    else:
        flag = "GOOD"

    return flag, issues


def process_all_metadata(
    metadata_path: Optional[Path] = None,
    encoding_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load metadata, engineer chemistry features, and save the output table."""
    metadata = load_metadata(metadata_path)
    metadata = metadata.copy()

    categorical_columns = ["measurement_type", "instrument", "source_library"]
    metadata, encodings = encode_categorical_metadata(metadata, categorical_columns, encoding_path)

    metadata["grain_size"] = pd.to_numeric(metadata.get("grain_size", pd.Series(dtype=str)), errors="coerce")
    metadata["collection_date"] = metadata.get("collection_date", pd.Series(dtype=str)).astype(str).replace({"nan": ""})
    metadata["collection_year"] = pd.to_datetime(metadata["collection_date"], errors="coerce").dt.year

    element_names = extract_elements(metadata, formula_column="formula")
    element_columns = [f"element_{element}" for element in element_names]
    atomic_fraction_columns = [f"atomic_fraction_{element}" for element in element_names]

    element_counts_list: List[Dict[str, float]] = []
    quality_flags: List[str] = []
    formula_entropies: List[float] = []
    unique_element_counts: List[int] = []
    total_atoms: List[float] = []
    formula_lengths: List[int] = []
    mean_atomic_fractions: List[float] = []
    max_atomic_fractions: List[float] = []
    crystal_system_codes: List[int] = []
    crystal_symmetry_orders: List[int] = []

    for _, row in metadata.iterrows():
        formula = _clean_string(row.get("formula", ""))
        formula_lengths.append(len(formula))
        try:
            counts = parse_formula(formula) if formula else {}
        except ValueError:
            counts = {}
        element_counts_list.append(counts)

        fractions = calculate_atomic_fractions(counts)
        formula_entropies.append(calculate_formula_entropy(fractions))
        unique_element_counts.append(len(counts))
        total_atoms.append(sum(counts.values()))
        mean_atomic_fractions.append(float(np.mean(list(fractions.values()))) if fractions else 0.0)
        max_atomic_fractions.append(float(np.max(list(fractions.values()))) if fractions else 0.0)

        code, order = encode_crystal_system(_clean_string(row.get("crystal_system", "")))
        crystal_system_codes.append(code)
        crystal_symmetry_orders.append(order)

        flag, _ = validate_metadata(row, formula_counts=counts)
        quality_flags.append(flag)

    feature_table = pd.DataFrame(
        {
            "spectrum_id": metadata.get("spectrum_id"),
            "mineral_name": metadata.get("mineral_name"),
            "formula": metadata.get("formula"),
            "crystal_system": metadata.get("crystal_system"),
            "space_group": metadata.get("space_group"),
            "space_group_number": pd.to_numeric(metadata.get("space_group_number", pd.Series(dtype=float)), errors="coerce"),
            "crystal_system_code": crystal_system_codes,
            "crystal_symmetry_order": crystal_symmetry_orders,
            "measurement_type": metadata.get("measurement_type"),
            "measurement_type_code": metadata.get("measurement_type_code"),
            "instrument": metadata.get("instrument"),
            "instrument_code": metadata.get("instrument_code"),
            "grain_size": metadata.get("grain_size"),
            "source_library": metadata.get("source_library"),
            "source_library_code": metadata.get("source_library_code"),
            "quality_score": pd.to_numeric(metadata.get("quality_score", pd.Series(dtype=float)), errors="coerce"),
            "coverage": pd.to_numeric(metadata.get("coverage", pd.Series(dtype=float)), errors="coerce"),
            "pre_variance": pd.to_numeric(metadata.get("pre_variance", pd.Series(dtype=float)), errors="coerce"),
            "post_variance": pd.to_numeric(metadata.get("post_variance", pd.Series(dtype=float)), errors="coerce"),
            "interpolated_points": pd.to_numeric(metadata.get("interpolated_points", pd.Series(dtype=float)), errors="coerce"),
            "negatives_clipped": pd.to_numeric(metadata.get("negatives_clipped", pd.Series(dtype=float)), errors="coerce"),
            "outliers_adjusted": pd.to_numeric(metadata.get("outliers_adjusted", pd.Series(dtype=float)), errors="coerce"),
            "reference_source": metadata.get("reference_source"),
            "collection_date": metadata.get("collection_date"),
            "collection_year": metadata.get("collection_year"),
            "number_of_unique_elements": unique_element_counts,
            "total_atoms_in_formula": total_atoms,
            "chemical_formula_length": formula_lengths,
            "mean_atomic_fraction": mean_atomic_fractions,
            "max_atomic_fraction": max_atomic_fractions,
            "formula_entropy": formula_entropies,
            "chemistry_quality_flag": quality_flags,
        }
    )

    for element in element_names:
        feature_table[f"element_{element}"] = [counts.get(element, 0.0) for counts in element_counts_list]
        feature_table[f"atomic_fraction_{element}"] = [calculate_atomic_fractions(counts).get(element, 0.0) for counts in element_counts_list]

    output_columns = [
        "spectrum_id",
        "mineral_name",
        "formula",
        "crystal_system",
        "space_group",
        "space_group_number",
        "crystal_system_code",
        "crystal_symmetry_order",
        "measurement_type",
        "measurement_type_code",
        "instrument",
        "instrument_code",
        "grain_size",
        "source_library",
        "source_library_code",
        "quality_score",
        "coverage",
        "pre_variance",
        "post_variance",
        "interpolated_points",
        "negatives_clipped",
        "outliers_adjusted",
        "reference_source",
        "collection_date",
        "collection_year",
        "number_of_unique_elements",
        "total_atoms_in_formula",
        "chemical_formula_length",
        "mean_atomic_fraction",
        "max_atomic_fraction",
        "formula_entropy",
        *element_columns,
        *atomic_fraction_columns,
        "chemistry_quality_flag",
    ]
    feature_table = feature_table.loc[:, [col for col in output_columns if col in feature_table.columns]]

    if output_path is None:
        output_path = OUTPUT_CSV
    save_feature_table(feature_table, output_path)
    return feature_table


def save_feature_table(feature_table: pd.DataFrame, output_path: Optional[Path] = None) -> Path:
    """Save the chemistry feature table to CSV."""
    if output_path is None:
        output_path = OUTPUT_CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(output_path, index=False)
    logger.info("Saved chemistry feature table to %s", output_path)
    return output_path
