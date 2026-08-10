# Feature Selection Report

- **Dataset**: `features/processed_feature_table.csv`
- **Rows**: 1803
- **Columns**: 208
- **Target**: `mineral_name` (classification)
- **Correlation threshold**: 0.95
- **Missing threshold**: 0.2
- **CV folds**: 5
- **Random seed**: 42

## 1. Dataset size
- 1803 spectra × 208 columns

## 2. Number of initial features
- 188

## 3. Number of invalid features
- Constant: 10
- Duplicate pairs: 16
- Excess missing: 88
- Total invalid: 104

## 4. Number of candidate features
- 84

## 5. Highly correlated feature pairs
- **54** pairs with |r| ≥ 0.95

| feature_1 | feature_2 | correlation | recommended |
|---|---|---|---|
| space_group_number | crystal_symmetry_order | 0.9873 | space_group_number |
| mean_reflectance | median_reflectance | 0.9668 | mean_reflectance |
| mean_reflectance | reflectance_q75 | 0.9624 | mean_reflectance |
| mean_reflectance | spectral_energy | 0.9836 | mean_reflectance |
| mean_reflectance | spectral_area | 1.0 | mean_reflectance |
| median_reflectance | spectral_energy | 0.9504 | median_reflectance |
| median_reflectance | spectral_area | 0.9668 | median_reflectance |
| spectral_variance | spectral_std | 0.9639 | spectral_variance |
| spectral_cv | spectral_entropy | -0.9766 | spectral_cv |
| spectral_cv | normalized_entropy | -0.9534 | spectral_cv |
| reflectance_q75 | spectral_area | 0.9624 | reflectance_q75 |
| spectral_skewness | spectral_kurtosis | 0.9899 | spectral_skewness |
| spectral_skewness | spectral_centroid | 0.9855 | spectral_skewness |
| spectral_skewness | dominant_frequency | 0.9589 | spectral_skewness |
| spectral_skewness | spectral_bandwidth | 0.9524 | spectral_skewness |
| spectral_skewness | spectral_rolloff | 0.9822 | spectral_skewness |
| spectral_kurtosis | spectral_centroid | 0.9942 | spectral_kurtosis |
| spectral_kurtosis | dominant_frequency | 0.9758 | spectral_kurtosis |
| spectral_kurtosis | spectral_bandwidth | 0.9634 | spectral_kurtosis |
| spectral_kurtosis | spectral_rolloff | 0.9894 | spectral_kurtosis |
| spectral_energy | spectral_area | 0.9836 | spectral_energy |
| max_positive_slope | maximum_derivative | 0.9807 | max_positive_slope |
| total_absorption_bands | band_density | 1.0 | total_absorption_bands |
| spectral_entropy | normalized_entropy | 0.9791 | spectral_entropy |
| mean_variation | mean_absolute_derivative | 0.9955 | mean_variation |
| rms_variation | curvature_std | 0.9648 | rms_variation |
| max_local_variation | maximum_curvature | 0.9629 | max_local_variation |
| derivative_std | derivative_energy | 0.9508 | derivative_std |
| peak_count | valley_count | 1.0 | peak_count |
| peak_count | peak_density | 1.0 | peak_count |

## 6. Top features by mutual information
| rank | feature | score |
|---|---|---|
| 1 | space_group_number | 2.57471 |
| 2 | chemical_formula_length | 2.416658 |
| 3 | formula_entropy | 2.35661 |
| 4 | total_atoms_in_formula | 2.159699 |
| 5 | element_O | 1.983988 |
| 6 | atomic_fraction_Si | 1.913335 |
| 7 | crystal_symmetry_order | 1.873033 |
| 8 | element_Si | 1.47723 |
| 9 | spectral_area | 1.268316 |
| 10 | mean_reflectance | 1.264533 |
| 11 | spectral_energy | 1.263235 |
| 12 | spectral_skewness | 1.254327 |
| 13 | atomic_fraction_Al | 1.236571 |
| 14 | spectral_cv | 1.234374 |
| 15 | spectral_kurtosis | 1.216429 |
| 16 | max_negative_slope | 1.213956 |
| 17 | spectral_entropy | 1.212105 |
| 18 | atomic_fraction_Mg | 1.19388 |
| 19 | minimum_derivative | 1.18933 |
| 20 | mean_spectral_slope | 1.189251 |

## 6b. Top features by ANOVA
| rank | feature | score |
|---|---|---|
| 1 | space_group_number | inf |
| 2 | element_Fe | inf |
| 3 | number_of_unique_elements | inf |
| 4 | element_H | inf |
| 5 | element_Ca | inf |
| 6 | chemical_formula_length | inf |
| 7 | total_atoms_in_formula | inf |
| 8 | element_Al | inf |
| 9 | element_K | inf |
| 10 | element_C | inf |
| 11 | element_Be | inf |
| 12 | crystal_symmetry_order | inf |
| 13 | element_P | inf |
| 14 | element_O | inf |
| 15 | element_Na | inf |
| 16 | element_Mg | inf |
| 17 | element_Ti | inf |
| 18 | element_Zr | inf |
| 19 | element_Si | inf |
| 20 | atomic_fraction_Ti | 1.0565030639988507e+17 |

## 7. Random Forest importance
| rank | feature | importance |
|---|---|---|
| 1 | space_group_number | 0.057258 |
| 2 | formula_entropy | 0.054558 |
| 3 | crystal_symmetry_order | 0.053771 |
| 4 | chemical_formula_length | 0.052166 |
| 5 | atomic_fraction_Si | 0.049153 |
| 6 | atomic_fraction_Fe | 0.046219 |
| 7 | atomic_fraction_Mg | 0.046082 |
| 8 | element_Fe | 0.042306 |
| 9 | total_atoms_in_formula | 0.040723 |
| 10 | atomic_fraction_Al | 0.036494 |
| 11 | element_O | 0.035414 |
| 12 | element_Si | 0.035292 |
| 13 | element_C | 0.032984 |
| 14 | mean_atomic_fraction | 0.031595 |
| 15 | number_of_unique_elements | 0.030521 |
| 16 | element_Al | 0.030299 |
| 17 | atomic_fraction_Ca | 0.028558 |
| 18 | element_Mg | 0.027794 |
| 19 | atomic_fraction_C | 0.024421 |
| 20 | atomic_fraction_K | 0.021331 |

## 8. Permutation importance
| feature | mean_importance | std_importance |
|---|---|---|
| crystal_symmetry_order | 0.00699 | 0.00316 |
| space_group_number | 0.005102 | 0.001895 |
| atomic_fraction_C | 0.0 | 0.0 |
| atomic_fraction_Al | 0.0 | 0.0 |
| atomic_fraction_Ca | 0.0 | 0.0 |
| atomic_fraction_Fe | 0.0 | 0.0 |
| atomic_fraction_K | 0.0 | 0.0 |
| atomic_fraction_H | 0.0 | 0.0 |
| atomic_fraction_Na | 0.0 | 0.0 |
| atomic_fraction_P | 0.0 | 0.0 |
| atomic_fraction_Si | 0.0 | 0.0 |
| atomic_fraction_Mg | 0.0 | 0.0 |
| atomic_fraction_Ti | 0.0 | 0.0 |
| atomic_fraction_Zr | 0.0 | 0.0 |
| band_density | 0.0 | 0.0 |
| chemical_formula_length | 0.0 | 0.0 |
| curvature_energy | 0.0 | 0.0 |
| curvature_std | 0.0 | 0.0 |
| derivative_energy | 0.0 | 0.0 |
| atomic_fraction_Be | 0.0 | 0.0 |

## 9. Feature stability
| feature | folds_selected | selection_percentage |
|---|---|---|
| space_group_number | 5/5 | 100.0% |
| mean_reflectance | 5/5 | 100.0% |
| median_reflectance | 5/5 | 100.0% |
| spectral_variance | 5/5 | 100.0% |
| spectral_std | 5/5 | 100.0% |
| spectral_cv | 5/5 | 100.0% |
| reflectance_q25 | 5/5 | 100.0% |
| reflectance_q75 | 5/5 | 100.0% |
| spectral_skewness | 5/5 | 100.0% |
| spectral_kurtosis | 5/5 | 100.0% |
| spectral_energy | 5/5 | 100.0% |
| spectral_area | 5/5 | 100.0% |
| max_positive_slope | 5/5 | 100.0% |
| mean_spectral_slope | 5/5 | 100.0% |
| max_negative_slope | 5/5 | 100.0% |
| max_local_variation | 5/5 | 100.0% |
| rms_variation | 5/5 | 100.0% |
| mean_variation | 5/5 | 100.0% |
| normalized_entropy | 5/5 | 100.0% |
| spectral_entropy | 5/5 | 100.0% |

## 10. Feature-group contribution
| feature_group | number_selected | percentage_selected |
|---|---|---|
| statistics | 10 | 20.41% |
| absorption | 2 | 4.08% |
| complexity | 11 | 22.45% |
| chemistry | 22 | 44.9% |
| metadata | 4 | 8.16% |

## 11. Cross-validation performance vs feature count
| feature_count | metric_mean | metric_std |
|---|---|---|
| 10 | accuracy_mean | 0.975 ± 0.0203 |
| 10 | balanced_accuracy_mean | 0.9593 ± 0.024 |
| 10 | precision_macro_mean | 0.9686 ± 0.0238 |
| 10 | recall_macro_mean | 0.9593 ± 0.024 |
| 10 | f1_macro_mean | 0.961 ± 0.025 |
| 20 | accuracy_mean | 1.0 ± 0.0 |
| 20 | balanced_accuracy_mean | 1.0 ± 0.0 |
| 20 | precision_macro_mean | 1.0 ± 0.0 |
| 20 | recall_macro_mean | 1.0 ± 0.0 |
| 20 | f1_macro_mean | 1.0 ± 0.0 |
| 30 | accuracy_mean | 0.9994 ± 0.0012 |
| 30 | balanced_accuracy_mean | 0.9995 ± 0.0011 |
| 30 | precision_macro_mean | 0.9995 ± 0.0011 |
| 30 | recall_macro_mean | 0.9995 ± 0.0011 |
| 30 | f1_macro_mean | 0.9995 ± 0.0011 |
| 50 | accuracy_mean | 1.0 ± 0.0 |
| 50 | balanced_accuracy_mean | 1.0 ± 0.0 |
| 50 | precision_macro_mean | 1.0 ± 0.0 |
| 50 | recall_macro_mean | 1.0 ± 0.0 |
| 50 | f1_macro_mean | 1.0 ± 0.0 |
| 84 | accuracy_mean | 1.0 ± 0.0 |
| 84 | balanced_accuracy_mean | 1.0 ± 0.0 |
| 84 | precision_macro_mean | 1.0 ± 0.0 |
| 84 | recall_macro_mean | 1.0 ± 0.0 |
| 84 | f1_macro_mean | 1.0 ± 0.0 |

## 12. Recommended candidate feature sets
- Top 10: space_group_number, chemical_formula_length, total_atoms_in_formula, atomic_fraction_Si, atomic_fraction_Al, element_Si, atomic_fraction_Mg, number_of_unique_elements, spectral_skewness, mean_reflectance
- Top 20: space_group_number, chemical_formula_length, total_atoms_in_formula, atomic_fraction_Si, atomic_fraction_Al, element_Si, atomic_fraction_Mg, number_of_unique_elements, spectral_skewness, mean_reflectance, atomic_fraction_Ca, spectral_cv, element_Al, atomic_fraction_Fe, element_Fe, element_Mg, spectral_variance, element_Ca, reflectance_q25, max_negative_slope
- Top 30: space_group_number, chemical_formula_length, total_atoms_in_formula, atomic_fraction_Si, atomic_fraction_Al, element_Si, atomic_fraction_Mg, number_of_unique_elements, spectral_skewness, mean_reflectance, atomic_fraction_Ca, spectral_cv, element_Al, atomic_fraction_Fe, element_Fe, element_Mg, spectral_variance, element_Ca, reflectance_q25, max_negative_slope, minimum_derivative, max_positive_slope, element_C, element_K, turning_points, mean_spectral_slope, atomic_fraction_C, curvature_energy, max_local_variation, peak_spacing_std

## 13. Scientific interpretation

The following top features are associated with model performance (not causality):

- **space_group_number**: International space group number for the mineral.
- **chemical_formula_length**: Chemistry-derived feature describing elemental composition or formula properties: chemical_formula_length.
- **total_atoms_in_formula**: Chemistry-derived feature describing elemental composition or formula properties: total_atoms_in_formula.
- **atomic_fraction_Si**: Chemistry-derived feature describing elemental composition or formula properties: atomic_fraction_Si.
- **atomic_fraction_Al**: Chemistry-derived feature describing elemental composition or formula properties: atomic_fraction_Al.
- **element_Si**: Chemistry-derived feature describing elemental composition or formula properties: element_Si.
- **atomic_fraction_Mg**: Chemistry-derived feature describing elemental composition or formula properties: atomic_fraction_Mg.
- **number_of_unique_elements**: Chemistry-derived feature describing elemental composition or formula properties: number_of_unique_elements.
- **spectral_skewness**: Statistical descriptor from the standardized spectrum: spectral_skewness.
- **mean_reflectance**: Statistical descriptor from the standardized spectrum: mean_reflectance.
- **atomic_fraction_Ca**: Chemistry-derived feature describing elemental composition or formula properties: atomic_fraction_Ca.
- **spectral_cv**: Statistical descriptor from the standardized spectrum: spectral_cv.
- **element_Al**: Chemistry-derived feature describing elemental composition or formula properties: element_Al.
- **atomic_fraction_Fe**: Chemistry-derived feature describing elemental composition or formula properties: atomic_fraction_Fe.
- **element_Fe**: Chemistry-derived feature describing elemental composition or formula properties: element_Fe.
- **element_Mg**: Chemistry-derived feature describing elemental composition or formula properties: element_Mg.
- **spectral_variance**: Statistical descriptor from the standardized spectrum: spectral_variance.
- **element_Ca**: Chemistry-derived feature describing elemental composition or formula properties: element_Ca.
- **reflectance_q25**: Statistical descriptor from the standardized spectrum: reflectance_q25.
- **max_negative_slope**: Statistical descriptor from the standardized spectrum: max_negative_slope.

---
*Generated by `src/features/feature_selection.py`.*