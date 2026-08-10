# Creating AI Models for the Automated Spectroscopic Characterization of Materials

A reproducible feature-engineering and data-quality framework for mineral spectroscopy machine learning. This repository transforms a quality-controlled, multi-library mineral spectral database into a validated, machine-learning-ready feature dataset — supporting automated mineral characterization, spectral complexity analysis, and future symbolic regression research.

---

## Overview

### The Problem

Mineral identification and characterization traditionally rely on expert interpretation of reflectance spectra. Automating this process with machine learning requires more than raw spectral data — it requires a carefully engineered feature representation that captures the physical and chemical information encoded in each spectrum.

### Why Integrated Spectral Databases Need Careful Preprocessing

This project integrates spectra from **three independent spectral libraries** (RELAB, USGS, and RRUFF). Each library uses different instruments, measurement protocols, and data formats. Without rigorous quality control and standardization, these differences introduce systematic biases that dominate the machine-learning signal. The pipeline therefore applies:

- **Spectral similarity assessment** (Spectral Angle Mapper, cosine similarity, correlation analysis)
- **Pre/post-processing distortion tracking** and variance preservation monitoring
- **Wavelength coverage validation** and library-specific processing rules
- **Standardization** to a common 400–2500 nm range at 1 nm resolution

### Why Feature Engineering Is Necessary

Raw spectra are high-dimensional (2,101 wavelength channels) and dominated by correlated, redundant information. Feature engineering compresses each spectrum into a compact set of physically meaningful descriptors that:

1. **Connect spectroscopy to machine learning** — transforming raw reflectance curves into interpretable statistical, absorption-band, complexity, and chemical features that standard ML algorithms can consume.
2. **Support scientific interpretation** — features such as absorption band depth, center position, fractal dimension, and formula entropy retain physical meaning, enabling researchers to interpret *why* a model makes a prediction.
3. **Enable spectral complexity analysis** — the framework explicitly computes descriptors of spectral complexity (entropy, fractal dimension, wavelet energy) that can be used to predict spectral complexity itself.

### Research Applications

This framework is designed to support:

1. **Automated mineral/material spectroscopic characterization**
2. **Machine-learning classification** of minerals from reflectance spectra
3. **Spectral complexity analysis** and quantification
4. **Prediction of spectral complexity** from spectral and chemical descriptors
5. **Investigation of relationships** between spectral characteristics, chemistry, and crystallographic structure
6. **Future symbolic regression** using PySR to discover interpretable equations linking spectral features to material properties

---

## Dataset

| Property | Value |
|----------|-------|
| Total spectra | **1,803** |
| Mineral classes | **20** |
| Integrated libraries | **3** (RELAB, USGS, RRUFF) |
| Wavelength range | **400–2500 nm** |
| Wavelength resolution | **1 nm** (2,101 points per spectrum) |
| Spectrum acceptance rate | **~97.5%** (1,803 of ~1,850 raw spectra) |

### Library Composition

| Library | Spectra |
|---------|---------|
| RELAB | 1,001 |
| USGS | 614 |
| RRUFF | 188 |

### Minerals

Albite, Andradite, Apatite, Augite, Beryl, Calcite, Diopside, Dolomite, Enstatite, Grossular, Hypersthene, Microcline, Muscovite, Olivine, Orthoclase, Pyrope, Quartz, Rutile, Spinel, Zircon.

### Data Availability

The repository contains **processed spectral data** (cleaned, standardized, continuum-removed, and derivative spectra as Parquet files) and the **complete feature tables**. Raw spectral files from the three source libraries are organized under `data/raw/` but may be subject to the original libraries' licensing terms. Refer to each source library for usage restrictions.

### Metadata

The `metadata/` directory provides:

- **`metadata_database.csv`** — Per-spectrum provenance, measurement conditions, processing history, and quality flags
- **`feature_dictionary.csv`** — Description, source module, data type, units, and expected range for every feature
- **`feature_groups.json`** — Feature-to-group mapping (statistics, absorption, complexity, chemistry)
- **`feature_encodings.json`** — Persisted categorical encodings for reproducibility

---

## Scientific Pipeline

```mermaid
flowchart TD
    A[Spectral Libraries<br/>RELAB · USGS · RRUFF] --> B[Quality Control<br/>SAM · Cosine · Correlation]
    B --> C[Preprocessing<br/>Cleaning · Interpolation · Normalization]
    C --> D[Standardized Spectra<br/>400–2500 nm · 1 nm]
    D --> E[Statistical Features<br/>spectral_statistics_features.py]
    D --> F[Absorption Features<br/>absorption_features.py]
    D --> G[Complexity Features<br/>complexity_features.py]
    H[Mineral Metadata<br/>Chemistry · Crystallography] --> I[Chemistry Features<br/>chemistry_features.py]
    E --> J[Unified Feature Table<br/>build_processed_feature_table.py]
    F --> J
    G --> J
    I --> J
    J --> K[Dataset Validation<br/>dataset_validator.py]
    K --> L[Feature Selection<br/>feature_selection.py]
    L --> M[Machine Learning<br/>Classification]
    L --> N[Symbolic Regression<br/>PySR · Future Work]
```

### Pipeline Stages

1. **Spectral database** — Raw spectra from RELAB, USGS, and RRUFF
2. **Quality control** — Spectral similarity, SAM, cosine similarity, correlation analysis, distortion tracking, variance preservation, wavelength coverage validation
3. **Spectral preprocessing** — Cleaning, interpolation, normalization, continuum removal, derivative computation
4. **Standardized spectra** — 400–2500 nm at 1 nm resolution (2,101 points)
5. **Feature engineering** — Four complementary feature families (see below)
6. **Feature validation** — Comprehensive dataset quality audit (quality score, missing values, correlations, outliers, class balance)
7. **Feature selection** — Cross-validation-safe selection with no data leakage
8. **Machine learning / symbolic regression** — Downstream modeling on the validated, selected feature set

---

## Feature Engineering Modules

| Module | Feature Family | Description |
|--------|---------------|-------------|
| `spectral_statistics_features.py` | Statistics (21 features) | Mean, median, variance, skewness, kurtosis, spectral energy, area, slopes, total variation |
| `absorption_features.py` | Absorption (92 features) | Absorption band detection (center, depth, width, area, asymmetry, prominence) for up to 10 bands per spectrum |
| `complexity_features.py` | Complexity (35 features) | Shannon entropy, fractal dimensions (Higuchi, Katz), wavelet energy/entropy, peak density, curvature, FFT descriptors |
| `chemistry_features.py` | Chemistry (53 features) | Elemental stoichiometry, atomic fractions, formula entropy, crystal system encoding, symmetry order |
| `build_processed_feature_table.py` | Integration | Merges all feature families into a single validated `processed_feature_table.csv` |
| `dataset_validator.py` | Validation | Comprehensive dataset quality audit with quality score, reports, and visualizations |
| `feature_selection.py` | Selection | Cross-validation-safe feature selection (filter, model-based, hybrid strategies) |

### Feature Table Summary

| Feature Group | Number of Features |
|---------------|-------------------|
| Statistics | 21 |
| Absorption | 92 |
| Complexity | 35 |
| Chemistry | 53 |
| **Total (feature groups)** | **201** |
| **Total columns (with identifiers & metadata)** | **208** |

---

## Repository Structure

```
spectral_feature_engine/
├── data/                       # The full dataset is not stored in this GitHub
│   ├── raw/                    # Raw spectra by library (RELAB, RRUFF, USGS)
│   ├── cleaned/                # Quality-controlled spectra (Parquet)
│   ├── standardized/           # 400–2500 nm, 1 nm resolution (Parquet)
│   ├── continuum_removed/      # Continuum-removed spectra (Parquet)
│   └── derivatives/            # First/second derivative spectra (Parquet)
│
├── metadata/
│   ├── metadata_database.csv   # Per-spectrum provenance and processing metadata
│   ├── feature_dictionary.csv  # Description of every feature
│   ├── feature_encodings.json  # Persisted categorical encodings
│   └── feature_groups.json     # Feature-to-group mapping
│
├── features/
│   ├── processed_feature_table_statistics.csv
│   ├── processed_feature_table_absorption.csv
│   ├── processed_feature_table_complexity.csv
│   ├── processed_feature_table_chemistry.csv
│   ├── processed_feature_table.csv        # Unified ML-ready feature table
│   ├── validated_feature_table.csv        # Cleaned copy (optional export)
│   └── selected/                          # Selected feature subsets (top 10–100)
│
├── src/
│   ├── features/
│   │   ├── spectral_statistics_features.py
│   │   ├── absorption_features.py
│   │   ├── complexity_features.py
│   │   ├── chemistry_features.py
│   │   ├── build_processed_feature_table.py
│   │   └── feature_selection.py
│   └── validation/
│       └── dataset_validator.py
│
├── tests/                      # 81 unit tests (7 test modules)
├── reports/                    # Validation and feature-selection reports
├── requirements.txt
└── README.md
```

---

## Installation

### Requirements

- Python **3.12+**
- See `requirements.txt` for full dependency list

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/spectral_feature_engine.git
cd spectral_feature_engine

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Build the unified feature table

```bash
python -m src.features.build_processed_feature_table
```

Merges all four feature families into `features/processed_feature_table.csv`.

### 2. Validate the dataset

```bash
python -m src.validation.dataset_validator
```

Generates a comprehensive quality report in `reports/dataset_validation_report.md` and visualizations in `reports/validation/`.

### 3. Run feature selection

```bash
python -m src.features.feature_selection --target mineral_name --task classification
```

Produces selected feature subsets in `features/selected/` and a full report in `reports/feature_selection/`.

### 4. Run the test suite

```bash
python -m pytest tests/ -v
```

All **81 tests** pass.

---

## Reproducibility

- **Fixed random seeds** (default: 42) for all stochastic operations
- **Persisted encodings** in `metadata/feature_encodings.json` for categorical features
- **Configuration JSON** in `reports/feature_selection/feature_selection_config.json` records the exact environment and parameters
- **Cross-validation-safe feature selection** — no data leakage between training and validation folds
- **Comprehensive reports** in `reports/` document every stage of the pipeline

---

## Results

### Dataset Quality Score: **81.45 / 100**

The dataset validator produces a composite quality score based on missing values, duplicated rows/features, constant features, invalid data types, and outlier rate.

### Feature Selection Performance

Cross-validation (5-fold, stratified) on the mineral classification task:

| Feature Count | Accuracy | F1 (macro) |
|---------------|----------|------------|
| Top 10 | 0.975 ± 0.020 | 0.961 ± 0.025 |
| Top 20 | **1.000 ± 0.000** | **1.000 ± 0.000** |
| Top 30 | 0.999 ± 0.001 | 0.999 ± 0.001 |
| Top 50 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| All 84 | 1.000 ± 0.000 | 1.000 ± 0.000 |

---

## License

This project is licensed under the [MIT License](LICENSE).

**Note on data:** Raw spectral data from RELAB, USGS, and RRUFF are subject to the respective libraries' terms of use. Processed feature tables generated by this pipeline are provided under the project license.

---

## Citation

If you use this repository in your research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

---

## Contributing

Contributions are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines on reporting issues, submitting pull requests, and maintaining code quality.

---

## Acknowledgments

- **RELAB** — Reflectance Experiment Laboratory, Brown University
- **USGS** — United States Geological Survey Spectral Library
- **RRUFF** — RRUFF Project, University of Arizona