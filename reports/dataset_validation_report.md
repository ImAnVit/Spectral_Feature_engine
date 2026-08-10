# Dataset Validation Report

**Generated:** 2026-08-08T16:16:07.499291
**Python version:** 3.12.10

## Overview

- Total rows: 1803
- Total columns: 208
- Target column: `mineral_name`

## Dataset Quality Score

**Quality Score: 81.45 / 100**

### Score Components

| Component | Weight | Penalty | Weighted Penalty |
|-----------|--------|---------|------------------|
| missing_values | 0.25 | 0.657947 | 0.164487 |
| duplicated_rows | 0.2 | 0.0 | 0.0 |
| duplicated_features | 0.2 | 0.001022 | 0.000204 |
| constant_features | 0.15 | 0.091346 | 0.013702 |
| invalid_data_types | 0.1 | 0.0 | 0.0 |
| outlier_rate | 0.1 | 0.070618 | 0.007062 |

**Formula:** quality_score = 100 * (1 - sum(weight_i * penalty_i)) where weights are: missing_values=0.25, duplicated_rows=0.20, duplicated_features=0.20, constant_features=0.15, invalid_data_types=0.10, outlier_rate=0.10

## 1. Primary Key Validation

- Column `spectrum_id` exists: True
- Total rows: 1803
- Unique IDs: 1803
- Missing IDs: 0
- Duplicate IDs: 0
- **Passed:** True

## 2. Missing Values

- 90 features have missing values (total 106765 missing cells).

| Feature | Missing Count | Missing Percent |
|---------|--------------|-----------------|
| grain_size | 1803 | 100.0% |
| collection_year | 1803 | 100.0% |
| band_10_area | 1563 | 86.6889% |
| band_10_center_nm | 1544 | 85.6351% |
| band_10_depth | 1544 | 85.6351% |
| band_10_right_edge | 1544 | 85.6351% |
| band_10_width_nm | 1544 | 85.6351% |
| band_10_left_edge | 1544 | 85.6351% |
| band_10_asymmetry | 1544 | 85.6351% |
| band_10_prominence | 1544 | 85.6351% |
| band_09_area | 1502 | 83.3056% |
| band_09_asymmetry | 1480 | 82.0854% |
| band_09_prominence | 1480 | 82.0854% |
| band_09_depth | 1480 | 82.0854% |
| band_09_width_nm | 1480 | 82.0854% |
| band_09_center_nm | 1480 | 82.0854% |
| band_09_left_edge | 1480 | 82.0854% |
| band_09_right_edge | 1480 | 82.0854% |
| band_08_area | 1434 | 79.5341% |
| band_08_center_nm | 1413 | 78.3694% |
| band_08_depth | 1413 | 78.3694% |
| band_08_right_edge | 1413 | 78.3694% |
| band_08_width_nm | 1413 | 78.3694% |
| band_08_left_edge | 1413 | 78.3694% |
| band_08_asymmetry | 1413 | 78.3694% |
| band_08_prominence | 1413 | 78.3694% |
| band_07_area | 1357 | 75.2634% |
| band_07_width_nm | 1327 | 73.5996% |
| band_07_prominence | 1327 | 73.5996% |
| band_07_center_nm | 1327 | 73.5996% |
| band_07_right_edge | 1327 | 73.5996% |
| band_07_depth | 1327 | 73.5996% |
| band_07_left_edge | 1327 | 73.5996% |
| band_07_asymmetry | 1327 | 73.5996% |
| band_06_area | 1266 | 70.2163% |
| band_06_asymmetry | 1229 | 68.1642% |
| band_06_prominence | 1229 | 68.1642% |
| band_06_width_nm | 1229 | 68.1642% |
| band_06_right_edge | 1229 | 68.1642% |
| band_06_depth | 1229 | 68.1642% |
| band_06_left_edge | 1229 | 68.1642% |
| band_06_center_nm | 1229 | 68.1642% |
| band_05_area | 1157 | 64.1708% |
| band_05_left_edge | 1120 | 62.1187% |
| band_05_right_edge | 1120 | 62.1187% |
| band_05_width_nm | 1120 | 62.1187% |
| band_05_depth | 1120 | 62.1187% |
| band_05_prominence | 1120 | 62.1187% |
| band_05_center_nm | 1120 | 62.1187% |
| band_05_asymmetry | 1120 | 62.1187% |
| band_04_area | 1085 | 60.1775% |
| band_04_asymmetry | 1043 | 57.848% |
| band_04_prominence | 1043 | 57.848% |
| band_04_width_nm | 1043 | 57.848% |
| band_04_right_edge | 1043 | 57.848% |
| band_04_depth | 1043 | 57.848% |
| band_04_left_edge | 1043 | 57.848% |
| band_04_center_nm | 1043 | 57.848% |
| band_02_area | 1042 | 57.7926% |
| band_03_area | 1035 | 57.4043% |
| band_01_area | 1004 | 55.685% |
| band_03_width_nm | 988 | 54.7976% |
| band_03_right_edge | 988 | 54.7976% |
| band_03_prominence | 988 | 54.7976% |
| band_03_depth | 988 | 54.7976% |
| band_03_center_nm | 988 | 54.7976% |
| band_03_left_edge | 988 | 54.7976% |
| band_03_asymmetry | 988 | 54.7976% |
| band_02_prominence | 941 | 52.1908% |
| band_02_left_edge | 941 | 52.1908% |
| band_02_width_nm | 941 | 52.1908% |
| band_02_depth | 941 | 52.1908% |
| band_02_center_nm | 941 | 52.1908% |
| band_02_right_edge | 941 | 52.1908% |
| band_02_asymmetry | 941 | 52.1908% |
| mean_band_area | 898 | 49.8059% |
| largest_band_area | 898 | 49.8059% |
| band_01_right_edge | 871 | 48.3084% |
| band_01_asymmetry | 871 | 48.3084% |
| band_01_left_edge | 871 | 48.3084% |
| band_01_prominence | 871 | 48.3084% |
| band_01_width_nm | 871 | 48.3084% |
| deepest_band_depth | 871 | 48.3084% |
| deepest_band_center | 871 | 48.3084% |
| mean_band_depth | 871 | 48.3084% |
| mean_band_width | 871 | 48.3084% |
| absorption_depth_std | 871 | 48.3084% |
| absorption_width_std | 871 | 48.3084% |
| band_01_center_nm | 871 | 48.3084% |
| band_01_depth | 871 | 48.3084% |

## 3. Data Types

- Numeric columns: 194
- Categorical columns: 14
- Boolean columns: 0
- Unexpected object columns: 0

## 4. Infinite Values

- 90 columns contain invalid values.
  - deepest_band_center: +inf=0, -inf=0, NaN=871
  - deepest_band_depth: +inf=0, -inf=0, NaN=871
  - largest_band_area: +inf=0, -inf=0, NaN=898
  - mean_band_depth: +inf=0, -inf=0, NaN=871
  - mean_band_width: +inf=0, -inf=0, NaN=871
  - mean_band_area: +inf=0, -inf=0, NaN=898
  - absorption_depth_std: +inf=0, -inf=0, NaN=871
  - absorption_width_std: +inf=0, -inf=0, NaN=871
  - band_01_center_nm: +inf=0, -inf=0, NaN=871
  - band_01_depth: +inf=0, -inf=0, NaN=871
  - band_01_width_nm: +inf=0, -inf=0, NaN=871
  - band_01_area: +inf=0, -inf=0, NaN=1004
  - band_01_left_edge: +inf=0, -inf=0, NaN=871
  - band_01_right_edge: +inf=0, -inf=0, NaN=871
  - band_01_asymmetry: +inf=0, -inf=0, NaN=871
  - band_01_prominence: +inf=0, -inf=0, NaN=871
  - band_02_center_nm: +inf=0, -inf=0, NaN=941
  - band_02_depth: +inf=0, -inf=0, NaN=941
  - band_02_width_nm: +inf=0, -inf=0, NaN=941
  - band_02_area: +inf=0, -inf=0, NaN=1042
  - band_02_left_edge: +inf=0, -inf=0, NaN=941
  - band_02_right_edge: +inf=0, -inf=0, NaN=941
  - band_02_asymmetry: +inf=0, -inf=0, NaN=941
  - band_02_prominence: +inf=0, -inf=0, NaN=941
  - band_03_center_nm: +inf=0, -inf=0, NaN=988
  - band_03_depth: +inf=0, -inf=0, NaN=988
  - band_03_width_nm: +inf=0, -inf=0, NaN=988
  - band_03_area: +inf=0, -inf=0, NaN=1035
  - band_03_left_edge: +inf=0, -inf=0, NaN=988
  - band_03_right_edge: +inf=0, -inf=0, NaN=988
  - band_03_asymmetry: +inf=0, -inf=0, NaN=988
  - band_03_prominence: +inf=0, -inf=0, NaN=988
  - band_04_center_nm: +inf=0, -inf=0, NaN=1043
  - band_04_depth: +inf=0, -inf=0, NaN=1043
  - band_04_width_nm: +inf=0, -inf=0, NaN=1043
  - band_04_area: +inf=0, -inf=0, NaN=1085
  - band_04_left_edge: +inf=0, -inf=0, NaN=1043
  - band_04_right_edge: +inf=0, -inf=0, NaN=1043
  - band_04_asymmetry: +inf=0, -inf=0, NaN=1043
  - band_04_prominence: +inf=0, -inf=0, NaN=1043
  - band_05_center_nm: +inf=0, -inf=0, NaN=1120
  - band_05_depth: +inf=0, -inf=0, NaN=1120
  - band_05_width_nm: +inf=0, -inf=0, NaN=1120
  - band_05_area: +inf=0, -inf=0, NaN=1157
  - band_05_left_edge: +inf=0, -inf=0, NaN=1120
  - band_05_right_edge: +inf=0, -inf=0, NaN=1120
  - band_05_asymmetry: +inf=0, -inf=0, NaN=1120
  - band_05_prominence: +inf=0, -inf=0, NaN=1120
  - band_06_center_nm: +inf=0, -inf=0, NaN=1229
  - band_06_depth: +inf=0, -inf=0, NaN=1229
  - band_06_width_nm: +inf=0, -inf=0, NaN=1229
  - band_06_area: +inf=0, -inf=0, NaN=1266
  - band_06_left_edge: +inf=0, -inf=0, NaN=1229
  - band_06_right_edge: +inf=0, -inf=0, NaN=1229
  - band_06_asymmetry: +inf=0, -inf=0, NaN=1229
  - band_06_prominence: +inf=0, -inf=0, NaN=1229
  - band_07_center_nm: +inf=0, -inf=0, NaN=1327
  - band_07_depth: +inf=0, -inf=0, NaN=1327
  - band_07_width_nm: +inf=0, -inf=0, NaN=1327
  - band_07_area: +inf=0, -inf=0, NaN=1357
  - band_07_left_edge: +inf=0, -inf=0, NaN=1327
  - band_07_right_edge: +inf=0, -inf=0, NaN=1327
  - band_07_asymmetry: +inf=0, -inf=0, NaN=1327
  - band_07_prominence: +inf=0, -inf=0, NaN=1327
  - band_08_center_nm: +inf=0, -inf=0, NaN=1413
  - band_08_depth: +inf=0, -inf=0, NaN=1413
  - band_08_width_nm: +inf=0, -inf=0, NaN=1413
  - band_08_area: +inf=0, -inf=0, NaN=1434
  - band_08_left_edge: +inf=0, -inf=0, NaN=1413
  - band_08_right_edge: +inf=0, -inf=0, NaN=1413
  - band_08_asymmetry: +inf=0, -inf=0, NaN=1413
  - band_08_prominence: +inf=0, -inf=0, NaN=1413
  - band_09_center_nm: +inf=0, -inf=0, NaN=1480
  - band_09_depth: +inf=0, -inf=0, NaN=1480
  - band_09_width_nm: +inf=0, -inf=0, NaN=1480
  - band_09_area: +inf=0, -inf=0, NaN=1502
  - band_09_left_edge: +inf=0, -inf=0, NaN=1480
  - band_09_right_edge: +inf=0, -inf=0, NaN=1480
  - band_09_asymmetry: +inf=0, -inf=0, NaN=1480
  - band_09_prominence: +inf=0, -inf=0, NaN=1480
  - band_10_center_nm: +inf=0, -inf=0, NaN=1544
  - band_10_depth: +inf=0, -inf=0, NaN=1544
  - band_10_width_nm: +inf=0, -inf=0, NaN=1544
  - band_10_area: +inf=0, -inf=0, NaN=1563
  - band_10_left_edge: +inf=0, -inf=0, NaN=1544
  - band_10_right_edge: +inf=0, -inf=0, NaN=1544
  - band_10_asymmetry: +inf=0, -inf=0, NaN=1544
  - band_10_prominence: +inf=0, -inf=0, NaN=1544
  - grain_size: +inf=0, -inf=0, NaN=1803
  - collection_year: +inf=0, -inf=0, NaN=1803

## 5. Duplicated Features

- 22 pairs of identical features detected.

| Feature A | Feature B |
|-----------|-----------|
| min_reflectance | wavelet_energy_level_1 |
| min_reflectance | wavelet_energy_level_2 |
| min_reflectance | wavelet_energy_level_3 |
| min_reflectance | wavelet_entropy |
| max_reflectance | spectral_range |
| spectral_total_variation | total_variation |
| feature_quality_flag | complexity_quality_flag |
| feature_quality_flag | chemistry_quality_flag |
| higuchi_fractal_dimension | katz_fractal_dimension |
| higuchi_fractal_dimension | coverage |
| katz_fractal_dimension | coverage |
| wavelet_energy_level_1 | wavelet_energy_level_2 |
| wavelet_energy_level_1 | wavelet_energy_level_3 |
| wavelet_energy_level_1 | wavelet_entropy |
| wavelet_energy_level_2 | wavelet_energy_level_3 |
| wavelet_energy_level_2 | wavelet_entropy |
| wavelet_energy_level_3 | wavelet_entropy |
| complexity_quality_flag | chemistry_quality_flag |
| crystal_system_code | crystal_symmetry_order |
| instrument_code | source_library_code |
| grain_size | collection_year |
| max_atomic_fraction | atomic_fraction_O |

## 6. Constant Features

- 19 constant features detected.

| Feature | Unique Value |
|---------|--------------|
| min_reflectance | 0.0 |
| feature_quality_flag | GOOD |
| higuchi_fractal_dimension | 1.0 |
| katz_fractal_dimension | 1.0 |
| wavelet_energy_level_1 | 0.0 |
| wavelet_energy_level_2 | 0.0 |
| wavelet_energy_level_3 | 0.0 |
| wavelet_entropy | 0.0 |
| complexity_quality_flag | GOOD |
| measurement_type | reflectance |
| measurement_type_code | 1 |
| grain_size | all NaN |
| quality_score | 100.0 |
| coverage | 1.0 |
| interpolated_points | 2101 |
| reference_source | Wikipedia |
| collection_date | unknown |
| collection_year | all NaN |
| chemistry_quality_flag | GOOD |

## 7. Low Variance Features

- 13 features below variance threshold (1e-08).

| Feature | Variance |
|---------|----------|
| min_reflectance | 0.000000e+00 |
| max_reflectance | 1.105368e-32 |
| spectral_range | 1.105368e-32 |
| higuchi_fractal_dimension | 0.000000e+00 |
| katz_fractal_dimension | 0.000000e+00 |
| wavelet_energy_level_1 | 0.000000e+00 |
| wavelet_energy_level_2 | 0.000000e+00 |
| wavelet_energy_level_3 | 0.000000e+00 |
| wavelet_entropy | 0.000000e+00 |
| measurement_type_code | 0.000000e+00 |
| quality_score | 0.000000e+00 |
| coverage | 0.000000e+00 |
| interpolated_points | 0.000000e+00 |

## 8. Feature Statistics Summary

- Full statistics for 194 numeric features written to `reports/feature_statistics.csv`.

| Feature | Mean | Std | Min | Max | Skewness |
|---------|------|-----|-----|-----|----------|
| space_group_number | 106.4886 | 83.7107 | 2.0000 | 230.0000 | 0.1242 |
| mean_reflectance | 0.3705 | 0.2830 | 0.0043 | 0.9680 | 0.4405 |
| median_reflectance | 0.3646 | 0.3331 | 0.0000 | 1.0000 | 0.5718 |
| min_reflectance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| max_reflectance | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| spectral_range | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| spectral_variance | 0.0423 | 0.0462 | 0.0004 | 0.2342 | 0.9894 |
| spectral_std | 0.1623 | 0.1263 | 0.0205 | 0.4839 | 0.2206 |
| spectral_cv | 0.8047 | 1.2246 | 0.0674 | 10.0755 | 2.7148 |
| reflectance_q25 | 0.2811 | 0.2734 | 0.0000 | 1.0000 | 1.1119 |
  ... and 184 more features (see CSV).

## 9. Correlated Features

- 98 feature pairs with |correlation| > 0.95.

| Feature A | Feature B | Correlation |
|-----------|-----------|-------------|
| max_reflectance | spectral_range | 1.0000 |
| mean_reflectance | spectral_area | 1.0000 |
| total_absorption_bands | band_density | 1.0000 |
| spectral_total_variation | total_variation | 1.0000 |
| spectral_total_variation | mean_variation | 1.0000 |
| element_Na | atomic_fraction_Na | 1.0000 |
| peak_count | peak_density | 1.0000 |
| spectral_zero_crossings | oscillation_rate | 1.0000 |
| element_P | atomic_fraction_P | 1.0000 |
| element_Zr | atomic_fraction_Zr | 1.0000 |
| max_atomic_fraction | atomic_fraction_O | 1.0000 |
| element_Be | atomic_fraction_Be | 1.0000 |
| instrument_code | source_library_code | 1.0000 |
| total_variation | mean_variation | 1.0000 |
| element_Ti | atomic_fraction_Ti | 1.0000 |
| pre_variance | post_variance | 1.0000 |
| crystal_system_code | crystal_symmetry_order | 1.0000 |
| valley_count | peak_density | 1.0000 |
| peak_count | valley_count | 1.0000 |
| element_H | atomic_fraction_H | 0.9999 |
  ... and 78 more pairs (see CSV).

## 10. Outlier Detection

- Outliers analyzed for 192 numeric features using Z-score (threshold=3.0) and IQR (multiplier=1.5).

| Feature | Z-score Outliers | IQR Outliers | Max % |
|---------|-----------------|--------------|-------|
| space_group_number | 0 (0.0%) | 0 (0.0%) | 0.0% |
| mean_reflectance | 0 (0.0%) | 0 (0.0%) | 0.0% |
| median_reflectance | 0 (0.0%) | 0 (0.0%) | 0.0% |
| min_reflectance | 0 (0.0%) | 0 (0.0%) | 0.0% |
| max_reflectance | 0 (0.0%) | 203 (11.259%) | 11.259% |
| spectral_range | 0 (0.0%) | 203 (11.259%) | 11.259% |
| spectral_variance | 11 (0.6101%) | 11 (0.6101%) | 0.6101% |
| spectral_std | 0 (0.0%) | 0 (0.0%) | 0.0% |
| spectral_cv | 58 (3.2169%) | 299 (16.5835%) | 16.5835% |
| reflectance_q25 | 0 (0.0%) | 62 (3.4387%) | 3.4387% |
| reflectance_q75 | 0 (0.0%) | 0 (0.0%) | 0.0% |
| reflectance_iqr | 19 (1.0538%) | 27 (1.4975%) | 1.4975% |
| spectral_skewness | 0 (0.0%) | 0 (0.0%) | 0.0% |
| spectral_kurtosis | 0 (0.0%) | 0 (0.0%) | 0.0% |
| spectral_energy | 0 (0.0%) | 0 (0.0%) | 0.0% |
  ... and 177 more features (see CSV).

## 11. Class Balance

- 20 mineral classes detected.

| Class | Count | Percentage |
|-------|-------|------------|
| Albite | 100 | 5.5463% |
| Andradite | 100 | 5.5463% |
| Augite | 100 | 5.5463% |
| Dolomite | 100 | 5.5463% |
| Grossular | 100 | 5.5463% |
| Hypersthene | 100 | 5.5463% |
| Microcline | 100 | 5.5463% |
| Muscovite | 100 | 5.5463% |
| Olivine | 100 | 5.5463% |
| Quartz | 100 | 5.5463% |
| Calcite | 99 | 5.4908% |
| Enstatite | 98 | 5.4354% |
| Rutile | 95 | 5.269% |
| Spinel | 95 | 5.269% |
| Diopside | 93 | 5.1581% |
| Beryl | 92 | 5.1026% |
| Orthoclase | 89 | 4.9362% |
| Zircon | 68 | 3.7715% |
| Apatite | 58 | 3.2169% |
| Pyrope | 16 | 0.8874% |

## 12. Quality Score

**Dataset quality score: 81.45 / 100**

### Interpretation

- **90-100:** Excellent - dataset is ready for modeling.
- **70-89:** Good - minor issues that may require attention.
- **50-69:** Fair - significant issues that should be addressed.
- **<50:** Poor - dataset needs substantial remediation.

## 13. Memory Analysis

- Total memory usage: 3.11 MB
- Estimated memory after loading: 3.11 MB

### Largest Columns (top 10)

| Column | Memory (MB) |
|--------|-------------|
| spectrum_id | 0.098543 |
| instrument | 0.044121 |
| measurement_type | 0.03267 |
| formula | 0.030398 |
| reference_source | 0.029231 |
| crystal_system | 0.029132 |
| mineral_name | 0.026935 |
| collection_date | 0.025792 |
| source_library | 0.021768 |
| space_group | 0.021437 |

## Visual Reports

Visual reports are available in `reports/validation/`.

## Interpretation Guide

### Why each validation matters

1. **Primary key**: Guarantees each row is a unique, identifiable spectrum.
2. **Missing values**: Determines imputation needs and algorithm compatibility.
3. **Data types**: Ensures correct computation and model input.
4. **Infinite values**: Catches computation errors (division by zero, overflow).
5. **Duplicated features**: Identifies redundant information and multicollinearity risk.
6. **Constant features**: Finds features that provide no discriminative information.
7. **Low variance**: Flags features with minimal information content.
8. **Feature distributions**: Reveals scale, skewness, and potential data errors.
9. **Correlations**: Identifies highly redundant feature pairs for feature selection.
10. **Outliers**: Reveals extreme values that may skew model training.
11. **Class balance**: Determines if class-imbalance handling is needed.
12. **Quality score**: Provides a single composite measure of dataset health.
13. **Memory**: Ensures the dataset fits in available memory for training.
