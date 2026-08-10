# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-09

### Added

#### Feature Engineering Modules
- `src/features/spectral_statistics_features.py` — Global statistical descriptors of standardized reflectance spectra (mean, median, variance, skewness, kurtosis, spectral energy, area, slopes, total variation)
- `src/features/absorption_features.py` — Absorption-band feature extraction from continuum-removed spectra (band center, depth, width, area, asymmetry, prominence; up to 10 bands per spectrum)
- `src/features/complexity_features.py` — Spectral complexity descriptors (Shannon entropy, Higuchi & Katz fractal dimensions, wavelet energy/entropy, peak/valley density, curvature, FFT-based descriptors)
- `src/features/chemistry_features.py` — Chemical and crystallographic descriptors from metadata (elemental stoichiometry, atomic fractions, formula entropy, crystal system encoding, symmetry order)
- `src/features/build_processed_feature_table.py` — Reproducible merging of all feature families into a unified, validated feature table
- `src/features/feature_selection.py` — Cross-validation-safe feature selection framework (filter, model-based, hybrid strategies; classification and regression modes)

#### Validation
- `src/validation/dataset_validator.py` — Comprehensive dataset quality audit (quality score, missing values, correlations, outliers, class balance, memory analysis)

#### Tests
- 81 unit tests across 7 test modules covering all feature-engineering modules, the feature-table builder, the dataset validator, and the feature-selection framework

#### Dataset
- Integrated spectral database: **1,803 spectra**, **20 minerals**, **3 libraries** (RELAB: 1,001, USGS: 614, RRUFF: 188)
- Standardized spectra: 400–2500 nm at 1 nm resolution (2,101 points)
- Continuum-removed spectra: 1,803 Parquet files
- Derivative spectra: 3,606 Parquet files (first and second derivatives)
- Unified feature table: 1,803 rows × 208 columns (201 grouped features + 7 identifier/metadata columns)

#### Reports
- Dataset validation report with quality score (**81.45/100**), visualizations, and machine-readable summary
- Feature selection report with cross-validated performance, feature stability, and group contribution analysis
- Selected feature subsets (top 10/20/30/50/100) for classification

### Repository
- Initial public repository documentation: README, LICENSE (MIT), CONTRIBUTING, CITATION.cff