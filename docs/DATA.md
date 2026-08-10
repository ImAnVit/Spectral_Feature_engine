# Dataset Documentation

This document provides a detailed description of the spectral dataset, its provenance, quality control, and the data artifacts stored in this repository.

---

## Overview

The dataset is an **integrated mineral reflectance spectral database** assembled from three independent spectral libraries. All spectra have been quality-controlled, cleaned, and standardized to a common format suitable for feature engineering and machine learning.

### Key Statistics

| Property | Value |
|----------|-------|
| Total spectra | **1,803** |
| Mineral classes | **20** |
| Source libraries | **3** (RELAB, USGS, RRUFF) |
| Wavelength range | **400–2500 nm** |
| Wavelength resolution | **1 nm** |
| Points per spectrum | **2,101** |
| File format | Apache Parquet (`.parquet`) |
| Feature table size | 1,803 rows × 208 columns |
| Quality score | **81.45 / 100** |

---

## Source Libraries

### RELAB — Reflectance Experiment Laboratory

- **Institution:** Brown University
- **Spectra contributed:** 1,001
- **Description:** A comprehensive laboratory reflectance database used extensively in planetary science and remote sensing.

### USGS — United States Geological Survey Spectral Library

- **Institution:** United States Geological Survey
- **Spectra contributed:** 614
- **Description:** A well-established spectral library for mineral identification and remote sensing applications.

### RRUFF — RRUFF Project

- **Institution:** University of Arizona
- **Spectra contributed:** 188
- **Description:** A database of Raman spectroscopy, X-ray diffraction, and chemistry data for minerals, including reflectance spectra.

---

## Mineral Classes

The dataset contains **20 mineral classes**:

| Mineral | Spectra | Percentage |
|---------|---------|------------|
| Albite | 100 | 5.55% |
| Andradite | 100 | 5.55% |
| Augite | 100 | 5.55% |
| Dolomite | 100 | 5.55% |
| Grossular | 100 | 5.55% |
| Hypersthene | 100 | 5.55% |
| Microcline | 100 | 5.55% |
| Muscovite | 100 | 5.55% |
| Olivine | 100 | 5.55% |
| Quartz | 100 | 5.55% |
| Calcite | 99 | 5.49% |
| Enstatite | 98 | 5.44% |
| Rutile | 95 | 5.27% |
| Spinel | 95 | 5.27% |
| Diopside | 93 | 5.16% |
| Beryl | 92 | 5.10% |
| Orthoclase | 89 | 4.94% |
| Zircon | 68 | 3.77% |
| Apatite | 58 | 3.22% |
| Pyrope | 16 | 0.89% |
| **Total** | **1,803** | **100%** |

---

## Quality Control

### Quality Control Procedures

Each raw spectrum was subjected to rigorous quality control before entering the processed dataset:

1. **Spectral similarity assessment** — comparison of spectra within the same mineral class to detect outliers
2. **Spectral Angle Mapper (SAM)** — angular similarity between spectra
3. **Cosine similarity** — normalized vector similarity
4. **Correlation analysis** — pairwise Pearson correlation
5. **Pre/post-processing distortion tracking** — quantification of signal changes introduced by processing
6. **Variance preservation monitoring** — ensuring variance structure is retained
7. **Wavelength coverage validation** — verification that the full 400–2500 nm range is covered
8. **Library-specific processing rules** — per-library handling of instrument-specific artifacts

### Acceptance Rate

Approximately **97.5%** of raw spectra pass quality control and are retained in the processed dataset (1,803 of ~1,850).

---

## Data Artifacts

### `data/raw/`

Raw spectra organized by source library:

```
data/raw/
├── RELAB/    # 1,017 files across 20 minerals
├── USGS/     # 645 files across 10 minerals
└── RRUFF/    # 188 files across 12 minerals
```

**Note:** Raw files are retained for provenance and may be subject to the original libraries' terms of use. The primary processed artifacts are in `data/cleaned/` and `data/standardized/`.

### `data/cleaned/`

Quality-controlled spectra after cleaning (1,803 Parquet files). File naming convention: `"MineralName (N).parquet"`.

### `data/standardized/`

Standardized spectra resampled to the common grid (1,803 Parquet files):

- Wavelength: 400–2500 nm, 1 nm step (2,101 points)
- Reflectance: min-max normalized to [0, 1]
- Columns: `wavelength`, `reflectance`

### `data/continuum_removed/`

Continuum-removed spectra (1,803 Parquet files). Used as input to absorption-band feature extraction.

### `data/derivatives/`

First and second derivative spectra (3,606 Parquet files). Used as input to complexity feature extraction.

---

## Metadata

### `metadata/metadata_database.csv`

Per-spectrum metadata with the following columns:

| Column | Description |
|--------|-------------|
| `spectrum_id` | Canonical unique identifier (primary key) |
| `mineral_name` | Assigned mineral class |
| `source_library` | Source library (relab, usgs, rruff) |
| `original_filename` | Original file name in the source library |
| `measurement_type` | Type of measurement (e.g., reflectance) |
| `instrument` | Instrument used |
| `collection_date` | Collection date (often unknown) |
| `grain_size` | Sample grain size (often unknown) |
| `sample_origin` | Sample origin (often unknown) |
| `reference_source` | Reference source for the spectrum |
| `crystal_system` | Crystal system (e.g., triclinic, cubic) |
| `formula` | Mineral chemical formula |
| `space_group` | International space group symbol |
| `space_group_number` | International space group number |
| `wavelength_min` | Minimum wavelength of the original spectrum |
| `wavelength_max` | Maximum wavelength of the original spectrum |
| `num_points` | Number of wavelength points in the original spectrum |
| `processing_steps` | Comma-separated list of applied processing steps |
| `smoothing_window` | Smoothing window size |
| `smoothing_polynomial_order` | Smoothing polynomial order |
| `interpolation_method` | Interpolation method used |
| `normalization_method` | Normalization method used |
| `quality_flag` | Per-spectrum quality control flag |
| `coverage` | Fraction of wavelength range covered |
| `interpolated_points` | Number of interpolated points |
| `pre_variance` | Spectral variance before processing |
| `post_variance` | Spectral variance after processing |
| `negatives_clipped` | Number of negative values clipped |
| `outliers_adjusted` | Number of outliers adjusted |
| `quality_score` | Composite quality score (0–100) |

### `metadata/feature_dictionary.csv`

Description of every feature in the processed feature table:

| Column | Description |
|--------|-------------|
| `feature_name` | Feature column name |
| `feature_group` | Family (statistics, absorption, complexity, chemistry, identifiers, metadata) |
| `description` | Scientific description of the feature |
| `source_module` | Generating module or source file |
| `data_type` | Data type (float, string, int) |
| `units` | Measurement units |
| `expected_range` | Expected value range |

### `metadata/feature_groups.json`

JSON mapping of feature names to their groups. Used by validation and feature-selection modules.

### `metadata/feature_encodings.json`

Persisted categorical encodings (e.g., crystal system → integer). Ensures reproducible encoding across runs.

---

## Feature Tables

| File | Description |
|------|-------------|
| `features/processed_feature_table_statistics.csv` | Statistics features (21 columns) |
| `features/processed_feature_table_absorption.csv` | Absorption features (92 columns) |
| `features/processed_feature_table_complexity.csv` | Complexity features (35 columns) |
| `features/processed_feature_table_chemistry.csv` | Chemistry features (53 columns) |
| `features/processed_feature_table.csv` | **Unified feature table** (201 grouped feature columns + 7 identifier/metadata columns) |
| `features/validated_feature_table.csv` | Cleaned copy with only critical-failure rows removed |
| `features/selected/*.csv` | Selected feature subsets (top 10/20/30/50/100) |

---

## Reports

| File | Description |
|------|-------------|
| `reports/dataset_validation_report.md` | Comprehensive quality audit |
| `reports/dataset_summary.json` | Machine-readable validation summary |
| `reports/feature_statistics.csv` | Per-feature descriptive statistics |
| `reports/missing_values.csv` | Missing value counts per feature |
| `reports/correlated_features.csv` | Highly correlated feature pairs |
| `reports/constant_features.csv` | Constant features |
| `reports/low_variance_features.csv` | Low-variance features |
| `reports/outlier_summary.csv` | Outlier counts per feature |
| `reports/processed_feature_table_report.md` | Feature table merge report |
| `reports/validation/*.png` | Visual reports (matplotlib) |
| `reports/feature_selection/` | Feature selection reports and metrics |

---

## Data Limitations

1. **Missing metadata** — `grain_size`, `collection_date`, `collection_year`, and `sample_origin` are largely unavailable and are constant/missing in the feature table.
2. **Absorption band sparsity** — Bands 5–10 are only detected in a subset of spectra, resulting in missing values for these features.
3. **Class imbalance** — Pyrope (16 spectra) and Apatite (58 spectra) are underrepresented relative to the 100-spectrum classes.
4. **Cross-library heterogeneity** — Different instruments and protocols introduce systematic differences that must be handled by the feature-engineering and validation pipeline.

---

## Data License

Raw spectral data from RELAB, USGS, and RRUFF are subject to the respective libraries' terms of use:

- **RELAB:** Brown University Reflectance Experiment Laboratory
- **USGS:** United States Geological Survey Spectral Library
- **RRUFF:** RRUFF Project

Processed feature tables and code in this repository are provided under the [MIT License](../LICENSE).