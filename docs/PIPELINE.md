# Scientific Pipeline Architecture

This document describes the complete data-processing and feature-engineering pipeline implemented in this repository.

---

## Pipeline Overview

```
Spectral database (RELAB · USGS · RRUFF)
        ↓
Quality control
        ↓
Spectral preprocessing
        ↓
Standardized spectra (400–2500 nm, 1 nm)
        ↓
Feature engineering (4 families)
        ↓
Feature validation
        ↓
Feature selection
        ↓
Machine learning / symbolic regression
```

---

## Stage 1: Spectral Database

The pipeline begins with an integrated mineral spectral database assembled from three independent spectral libraries:

| Library | Full Name | Spectra |
|---------|-----------|---------|
| **RELAB** | Reflectance Experiment Laboratory, Brown University | 1,001 |
| **USGS** | United States Geological Survey Spectral Library | 614 |
| **RRUFF** | RRUFF Project, University of Arizona | 188 |
| **Total** | | **1,803** |

Each library contributes spectra across **20 mineral classes**:

Albite, Andradite, Apatite, Augite, Beryl, Calcite, Diopside, Dolomite, Enstatite, Grossular, Hypersthene, Microcline, Muscovite, Olivine, Orthoclase, Pyrope, Quartz, Rutile, Spinel, Zircon.

---

## Stage 2: Quality Control

Raw spectra from heterogeneous sources undergo rigorous quality control to ensure scientific validity:

### Spectral Similarity Assessment
- **Spectral Angle Mapper (SAM)** — measures the angle between spectral vectors; a small angle indicates high spectral similarity
- **Cosine similarity** — normalized dot product between spectral vectors
- **Correlation analysis** — Pearson correlation between spectra

### Distortion Tracking
- **Pre/post-processing distortion tracking** — quantifies how much each processing step alters the original signal
- **Variance preservation monitoring** — ensures the variance structure of the original data is retained through processing

### Validation Rules
- **Wavelength coverage validation** — rejects or repairs spectra with insufficient wavelength coverage
- **Library-specific processing rules** — each source library has unique instrument characteristics and processing requirements

### Acceptance Rate
Approximately **97.5%** of raw spectra pass quality control and enter the processed dataset (1,803 of ~1,850).

---

## Stage 3: Spectral Preprocessing

Quality-controlled spectra are processed through a standardized pipeline:

1. **Cleaning** — removal of invalid values (NaN, infinite), negative reflectance clipping
2. **Interpolation** — resampling to a uniform 1 nm grid (400–2500 nm, 2,101 points)
3. **Normalization** — min-max normalization to the [0, 1] range
4. **Continuum removal** — removal of the background continuum to isolate absorption features
5. **Derivative computation** — first and second derivatives for edge and curvature analysis

### Standardized Output

| Property | Value |
|----------|-------|
| Wavelength range | 400–2500 nm |
| Resolution | 1 nm |
| Points per spectrum | 2,101 |
| File format | Parquet |
| Storage locations | `data/standardized/`, `data/continuum_removed/`, `data/derivatives/` |

---

## Stage 4: Feature Engineering

Feature engineering is organized into four complementary feature families, each capturing a distinct scientific aspect of the spectral data.

```
Standardized spectra                          Metadata
     |  |  |                                     |
     |  |  +--→ complexity_features.py           |
     |  +----→ absorption_features.py            |
     +------→ spectral_statistics_features.py    |
                                                 |
                    chemistry_features.py ←──────+
```

### 4.1 Statistics Features — `spectral_statistics_features.py`

Global statistical descriptors of each standardized reflectance spectrum:

| Feature Group | Features |
|---------------|----------|
| Basic statistics | Mean, median, min, max, range, variance, std, coefficient of variation |
| Distribution | Quartiles (Q25, Q75), IQR, skewness, kurtosis |
| Shape | Spectral energy, spectral area, mean slope, max positive/negative slope |
| Variability | Total variation, number of strong changes |

**Output:** `features/processed_feature_table_statistics.csv` (21 features)

### 4.2 Absorption Features — `absorption_features.py`

Physically meaningful absorption-band descriptors extracted from **continuum-removed** spectra:

- **Global descriptors** — total absorption bands, deepest band center/depth, largest band area, mean band depth/width/area, band density
- **Per-band descriptors** (up to 10 bands) — center wavelength, depth, width, area, left/right edges, asymmetry, prominence

**Output:** `features/processed_feature_table_absorption.csv` (92 features)

### 4.3 Complexity Features — `complexity_features.py`

Quantitative descriptors of spectral complexity from standardized spectra and derivatives:

| Feature Group | Features |
|---------------|----------|
| Information content | Shannon entropy, normalized entropy |
| Roughness | Total, mean, RMS, max local variation |
| Derivative complexity | Mean absolute derivative, derivative std/energy, max/min derivative |
| Curvature | Mean absolute curvature, curvature std/energy, max curvature |
| Peak density | Peak count, valley count, peak density, mean peak spacing |
| Fractal features | Higuchi & Katz fractal dimensions |
| Signal complexity | Zero crossings, turning points, oscillation rate |
| Frequency domain | Spectral centroid, dominant frequency, bandwidth, flatness, rolloff |
| Multi-scale | Wavelet energy (3 levels), wavelet entropy |

**Output:** `features/processed_feature_table_complexity.csv` (35 features)

### 4.4 Chemistry Features — `chemistry_features.py`

Chemical and crystallographic descriptors derived from mineral metadata (no spectral data required):

| Feature Group | Features |
|---------------|----------|
| Elemental composition | Per-element presence (14 elements) and normalized atomic fractions |
| Formula properties | Number of unique elements, total atoms, formula length, mean/max atomic fraction |
| Chemical complexity | Formula entropy (Shannon entropy of atomic fractions) |
| Crystallography | Crystal system encoding (1–7), symmetry order, space group number |
| Measurement metadata | Instrument, measurement type, source library encodings |

**Output:** `features/processed_feature_table_chemistry.csv` (53 features)

### 4.5 Feature Table Integration — `build_processed_feature_table.py`

Merges all four feature families into a single unified feature table:

- INNER JOIN on `spectrum_id` — every retained spectrum contains all feature families
- Primary key validation and crosswalk between cleaned and canonical spectrum IDs
- Feature dictionary and feature groups metadata generation
- Processing report with per-group feature counts

**Output:** `features/processed_feature_table.csv` (1,803 rows × 208 columns — 201 grouped features + 7 identifier/metadata columns)

---

## Stage 5: Feature Validation — `dataset_validator.py`

Comprehensive quality audit of the merged feature table:

| Check | Description |
|-------|-------------|
| Primary key | Uniqueness and completeness of `spectrum_id` |
| Missing values | Per-feature missing counts and percentages |
| Data types | Numeric/categorical distribution, unexpected objects |
| Infinite values | NaN/+inf/−inf detection |
| Duplicated features | Identical feature pairs |
| Constant features | Features with a single unique value |
| Low variance | Features below variance threshold |
| Correlations | Feature pairs with \|r\| > 0.95 |
| Outliers | Z-score and IQR outlier detection |
| Class balance | Per-class spectrum counts |
| Quality score | Composite 0–100 score with weighted components |
| Memory | Total dataset memory footprint |

**Current quality score:** **81.45 / 100**

**Outputs:** `reports/dataset_validation_report.md`, `reports/dataset_summary.json`, `reports/validation/*.png`

---

## Stage 6: Feature Selection — `feature_selection.py`

A cross-validation-safe feature-selection framework designed to prevent data leakage:

### Strategies
1. **FILTER** — univariate statistical filters (ANOVA F-test, mutual information)
2. **MODEL-BASED** — random forest importance, permutation importance
3. **HYBRID** — combined filter + model-based approach

### Stages
1. Invalid feature detection (constant, duplicate, >20% missing)
2. High-correlation filter with interpretability recommendations
3. Univariate filtering (ANOVA F-test, correlation with target)
4. Mutual information (classification & regression)
5. Random Forest feature importance
6. Permutation importance (CV-safe, held-out folds only)
7. CV-safe pipeline evaluation (Top 10/20/30/50/100/All)
8. Feature stability across folds
9. Group contribution analysis
10. Final candidate feature set generation

### Classification Performance (5-fold CV)

| Feature Count | Accuracy | F1 (macro) |
|---------------|----------|------------|
| Top 10 | 0.975 ± 0.020 | 0.961 ± 0.025 |
| Top 20 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Top 30 | 0.999 ± 0.001 | 0.999 ± 0.001 |
| Top 50 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| All 84 | 1.000 ± 0.000 | 1.000 ± 0.000 |

**Outputs:** `reports/feature_selection/`, `features/selected/`

---

## Stage 7: Machine Learning / Symbolic Regression

The validated and selected feature sets are designed to support downstream modeling:

- **Classification** — mineral identification from spectral and chemical features
- **Spectral complexity prediction** — regression on complexity descriptors
- **Symbolic regression (future)** — PySR-based discovery of interpretable equations linking spectral features to material properties

The integration of chemically meaningful features (atomic fractions, formula entropy, crystal symmetry) with spectral features (absorption bands, complexity metrics) is specifically designed to support scientific interpretation of model behavior.