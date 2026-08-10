# Reproducibility Guide

This document describes the reproducibility measures implemented throughout the spectral feature-engineering pipeline and provides guidance for reproducing all results.

---

## Reproducibility Principles

The pipeline is designed around four core reproducibility principles:

1. **Deterministic processing** — all stochastic operations use fixed seeds
2. **Persisted configurations** — encodings and selection configurations are saved as machine-readable artifacts
3. **Comprehensive reporting** — every stage produces human-readable and machine-readable reports
4. **No data leakage** — feature selection and preprocessing are strictly confined to training folds

---

## Environment

### Software Versions

All results were generated with:

| Component | Version |
|-----------|---------|
| Python | 3.12.10 |
| NumPy | 2.4.6 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| SciPy | ≥1.11.0 |
| PyWavelets | ≥1.4.0 |
| pyarrow | ≥15.0.0 |
| matplotlib | ≥3.8.0 |
| fastparquet | ≥2024.2.0 |

### Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

---

## Deterministic Processing

### Random Seeds

| Component | Seed |
|-----------|------|
| Feature selection (all stages) | 42 |
| Cross-validation split | 42 |
| Random Forest models | `random_state=42` |

### Categorical Encodings

Categorical features (crystal system, instrument, measurement type, source library) are encoded using integer mappings **persisted to `metadata/feature_encodings.json`**. The same mapping is reused across every processing run, ensuring that repeated feature engineering produces identical output.

---

## Pipeline Reproducibility

### Stage 1: Feature Engineering

Each feature-engineering module is deterministic:

- **Statistics** — pure numerical computations with no stochastic elements
- **Absorption** — peak detection with fixed threshold parameters (`MINIMUM_PROMINENCE = 0.01`, etc.)
- **Complexity** — deterministic entropy, fractal, and wavelet computations
- **Chemistry** — deterministic parsing of chemical formulas and crystallographic metadata

### Stage 2: Feature Table Integration

`build_processed_feature_table.py`:

- Asserts primary key consistency (`spectrum_id`)
- Uses INNER JOIN semantics — every retained spectrum has all feature families
- Generates a processing report with creation timestamp and software version
- Does not modify any source feature tables

### Stage 3: Dataset Validation

`dataset_validator.py`:

- Reads the unchanged `features/processed_feature_table.csv`
- Produces deterministic validation reports
- Quality score components use fixed weights (documented in the validator and report)
- Optional `--export-clean` flag creates `validated_feature_table.csv` without modifying the original

### Stage 4: Feature Selection

`feature_selection.py`:

- **Cross-validation safety:** every supervised feature-scoring method is fitted only on training data. Within cross-validation, the feature-selection step is re-fitted independently within each training fold:
  - selected features
  - feature rankings
  - thresholds
  - scaling
  - transformations

  The validation fold NEVER influences selection, guaranteeing unbiased generalization estimates.

- **Configuration persistence:** `reports/feature_selection/feature_selection_config.json` records:
  - Python and library versions
  - Input dataset path and target column
  - Task type (classification/regression)
  - Correlation and missing-value thresholds
  - Number of CV folds
  - Random seed
  - Dataset dimensions
  - Feature counts (initial, candidate, excluded)

---

## Reproducing Results

### Option A: Reproduce Reports from Existing Artifacts

If the feature tables already exist, reproduce the validation and selection reports:

```bash
# Validate the feature table
python -m src.validation.dataset_validator

# Run feature selection (classification)
python -m src.features.feature_selection --target mineral_name --task classification
```

### Option B: Full Pipeline from Processed Spectra

Reproduce all feature tables from the standardized spectra:

```bash
# 1. Statistics features
python -m src.features.spectral_statistics_features

# 2. Absorption features
python -m src.features.absorption_features

# 3. Complexity features
python -m src.features.complexity_features

# 4. Chemistry features
python -m src.features.chemistry_features

# 5. Merge into unified feature table
python -m src.features.build_processed_feature_table

# 6. Validate
python -m src.validation.dataset_validator

# 7. Feature selection
python -m src.features.feature_selection --target mineral_name --task classification
```

### Option C: Test Suite

Verify the pipeline behaves correctly:

```bash
python -m pytest tests/ -v
```

All **81 tests** pass.

---

## Verification Checklist

Use the following checklist to verify a reproduction run:

| Artifact | Verifiable Property |
|----------|-------------------|
| `processed_feature_table.csv` | 1,803 rows × 208 columns |
| `dataset_summary.json` | Quality score 81.45 |
| `dataset_validation_report.md` | 20 mineral classes, 0 duplicate rows |
| `feature_selection_config.json` | Seed 42, 5 CV folds, thresholds recorded |
| `features/selected/classification_top20.csv` | 20 features |
| Test suite | 81 passed |

---

## Known Limitations

1. **Raw data licensing** — Raw spectra from RELAB, USGS, and RRUFF are subject to the respective libraries' terms. Reproduction of the full pipeline from raw data requires access to those libraries.
2. **Time-sensitive reports** — Reports include generation timestamps for provenance tracking. Values are deterministic; timestamps naturally differ between runs.
3. **Matplotlib version** — Visual reports in `reports/validation/` may differ slightly across matplotlib versions due to rendering differences, though the underlying data is unchanged.