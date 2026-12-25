# Phase 4 | Training-only optimization and validation

**XGBoost** leads the optimized configurations on validation macro F1 (0.67209). These are selected validation scores, not an independent estimate of generalization.

## Design

The original Phase 2 split and 31 predictors are unchanged. Each of 41,580 training records is scored once per profile. StratifiedGroupKFold uses seed 42 and the Phase 2 group key to keep repeated descriptions together. Each scoring fold contains 13,860 observations with 1,008, 1,007 and 1,007 repair cases respectively. Each fitting fold contains 27,720 observations. Three joint profiles per family yield 45 scored fits. Pairing profiles on identical folds reduces comparison noise and constrains CPU cost. Effects of individual settings cannot be isolated.

The search fits a fresh Phase 2 transformer on each fitting fold and reuses it only within that fold. Class weights are N / (3 × class count) within the fitting sample. The forest subsample option recalculates weights for each bootstrap. XGBoost receives explicit training-only sample weights. There is no resampling of minority observations. The highest mean fold macro F1 wins within each family. Full training refits use the original fitted Phase 2 transformers. Validation rows never enter fitting. All seeds are 42.

## Search and timing

| Family | Winning profile (0-based) | Mean CV F1 | Search s | Fit s | Predict s | Model MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 1 | 0.54987 | 31.36 | 4.742 | 0.00237 | 0.009 |
| Decision Tree | 2 | 0.60618 | 25.08 | 7.134 | 0.00346 | 0.423 |
| Random Forest | 2 | 0.65830 | 150.49 | 32.928 | 0.10163 | 26.390 |
| Extra Trees | 2 | 0.65063 | 217.26 | 43.782 | 0.10023 | 43.801 |
| XGBoost | 2 | 0.64895 | 106.05 | 16.981 | 0.33089 | 11.740 |

Search times include fold preprocessing and profile scoring after fold assignment. Fit times cover the full training refit. Prediction times cover one validation probability batch including column alignment, excluding input transformation, calibration and thresholding. Timings are single runs on a shared Windows machine. CSR was used for all searches, including XGBoost. Format selection and probability checks are separate from search time.

## Baseline versus selected validation rules

| Model | Base F1 (macro) | New F1 (macro) | Δ pp | Base accuracy | New accuracy | Base repair F1 | New repair F1 | Repair recall Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.54939 | 0.58836 | 3.897 | 0.6114 | 0.6806 | 0.3162 | 0.3540 | -28.395 |
| Decision Tree | 0.59733 | 0.61448 | 1.715 | 0.6768 | 0.7162 | 0.3528 | 0.3642 | -21.296 |
| Random Forest | 0.65963 | 0.66109 | 0.146 | 0.7447 | 0.7613 | 0.4277 | 0.4173 | -15.586 |
| Extra Trees | 0.63706 | 0.66069 | 2.363 | 0.7126 | 0.7572 | 0.4016 | 0.4205 | -24.074 |
| XGBoost | 0.60033 | 0.67209 | 7.177 | 0.6701 | 0.7591 | 0.3638 | 0.4502 | -20.525 |

Positive deltas favor the new rule. These differences combine hyperparameter, representation and decision changes. The baseline was a reference, not a guarantee of improvement. Small changes may reflect sampling variability.

[Macro F1](figures/optimization/macro_f1.png) · [Accuracy](figures/optimization/accuracy.png) · [Repair F1](figures/optimization/repair_f1.png) · [Repair recall](figures/optimization/repair_recall.png)

Macro F1 increased for all five selected rules, but the Random Forest gain was only 0.146 percentage points and its repair F1 fell. All five lost repair recall versus Phase 3. The threshold policy prioritizes precision and macro F1. It should not be interpreted as a recall-maximizing policy.

## Validation metrics on the same 8,910 observations

| model | Accuracy | Bal. acc. | Macro F1 | Repair P | Repair R | Repair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.68058 | 0.60037 | 0.58836 | 0.31669 | 0.40123 | 0.35398 |
| Decision Tree | 0.71616 | 0.61558 | 0.61448 | 0.35821 | 0.37037 | 0.36419 |
| Random Forest | 0.76128 | 0.65782 | 0.66109 | 0.42424 | 0.41049 | 0.41725 |
| Extra Trees | 0.75724 | 0.66408 | 0.66069 | 0.40544 | 0.43673 | 0.42051 |
| XGBoost | 0.75915 | 0.68298 | 0.67209 | 0.41260 | 0.49537 | 0.45021 |

| Model | Macro P | Macro R | Weighted P | Weighted R | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.58010 | 0.60037 | 0.68989 | 0.68058 | 0.68454 |
| Decision Tree | 0.61346 | 0.61558 | 0.71693 | 0.71616 | 0.71652 |
| Random Forest | 0.66500 | 0.65782 | 0.76016 | 0.76128 | 0.76033 |
| Extra Trees | 0.65773 | 0.66408 | 0.75919 | 0.75724 | 0.75814 |
| XGBoost | 0.66379 | 0.68298 | 0.76466 | 0.75915 | 0.76158 |

| Model | Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | functional | 0.75475 | 0.71482 | 0.73424 |
| Logistic Regression | functional needs repair | 0.31669 | 0.40123 | 0.35398 |
| Logistic Regression | non functional | 0.66885 | 0.68507 | 0.67687 |
| Decision Tree | functional | 0.76429 | 0.76793 | 0.76611 |
| Decision Tree | functional needs repair | 0.35821 | 0.37037 | 0.36419 |
| Decision Tree | non functional | 0.71788 | 0.70844 | 0.71313 |
| Random Forest | functional | 0.79190 | 0.82414 | 0.80770 |
| Random Forest | functional needs repair | 0.42424 | 0.41049 | 0.41725 |
| Random Forest | non functional | 0.77887 | 0.73883 | 0.75832 |
| Extra Trees | functional | 0.80173 | 0.80471 | 0.80322 |
| Extra Trees | functional needs repair | 0.40544 | 0.43673 | 0.42051 |
| Extra Trees | non functional | 0.76602 | 0.75080 | 0.75834 |
| XGBoost | functional | 0.80625 | 0.79459 | 0.80037 |
| XGBoost | functional needs repair | 0.41260 | 0.49537 | 0.45021 |
| XGBoost | non functional | 0.77252 | 0.75898 | 0.76569 |

| Model and confusion matrix | Correct repairs | Missed | False alerts |
| --- | ---: | ---: | ---: |
| [Logistic Regression](figures/optimization/cm_logistic.png) | 260 | 388 | 561 |
| [Decision Tree](figures/optimization/cm_decision_tree.png) | 240 | 408 | 430 |
| [Random Forest](figures/optimization/cm_random_forest.png) | 266 | 382 | 361 |
| [Extra Trees](figures/optimization/cm_extra_trees.png) | 283 | 365 | 415 |
| [XGBoost](figures/optimization/cm_xgboost.png) | 321 | 327 | 457 |

The matrix rows are actual conditions. The columns are predictions in order functional, functional needs repair, non functional. Macro scores give equal class weight. Weighted averages use validation support of 4,839, 648 and 3,423.

## Calibration and threshold experiment

For each winning profile a scalar temperature T minimizes unweighted multiclass log loss on training out-of-fold predictions within [0.4, 4]. We clip probabilities below 1e-12, raise them to 1/T and renormalize. T = 1 retains the original probabilities. This procedure preserves the winning class before thresholding. When dense XGBoost is selected its calibration folds are rerun in dense form. Profile selection shares the folds, so these are not nested estimates. Keep scaling only if both validation log loss and multiclass Brier score (sum of squared class errors averaged over records) decrease. The trial is never fitted to validation outcomes.

| Model | Trial T | Used T | Raw loss | Trial loss | Raw Brier | Trial Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 1.11114 | 1.11114 | 0.82489 | 0.82323 | 0.49295 | 0.49161 |
| Decision Tree | 3.99999 | 3.99999 | 7.80129 | 1.95537 | 0.56742 | 0.56511 |
| Random Forest | 1.31889 | 1.00000 | 0.65642 | 0.63592 | 0.32872 | 0.33311 |
| Extra Trees | 1.73526 | 1.00000 | 0.67835 | 0.63779 | 0.34965 | 0.35275 |
| XGBoost | 1.04289 | 1.00000 | 0.60717 | 0.60738 | 0.35794 | 0.35771 |

[Repair reliability curves](figures/optimization/calibration.png) use eight uniform bins, omitting empty bins. Sparse bins are noisy. Improvement in overall probability quality does not guarantee accurate individual repair risks.

The default is argmax. For each cutoff from 0.15 to 0.70 in 0.05 steps, predict repair at or above the cutoff and otherwise choose the stronger alternative. Require strict improvement in both macro F1 and repair F1 with at most 10% more false alerts than default. This is a predeclared tolerance, not an empirical maintenance budget. Rank eligible alternatives by macro F1, repair F1, recall, precision and balanced accuracy.

| Model | Cutoff | Default macro F1 | Chosen macro F1 | Repair F1 before → after | Recall before → after | False alerts before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6 | 0.5518 | 0.5884 | 0.3178 → 0.3540 | 0.6852 → 0.4012 | 1702 → 561 |
| Decision Tree | 0.55 | 0.6136 | 0.6145 | 0.3627 → 0.3642 | 0.3719 → 0.3704 | 440 → 430 |
| Random Forest | 0.45 | 0.6565 | 0.6611 | 0.4036 → 0.4173 | 0.4105 → 0.4105 | 404 → 361 |
| Extra Trees | 0.55 | 0.6571 | 0.6607 | 0.4190 → 0.4205 | 0.5031 → 0.4367 | 582 → 415 |
| XGBoost | 0.6 | 0.6599 | 0.6721 | 0.4300 → 0.4502 | 0.6373 → 0.4954 | 860 → 457 |

[Threshold curves](figures/optimization/thresholds.png) · [All threshold trials](thresholds.csv) · [Calibration metrics](calibration.csv) · [Optimized scores](optimization_metrics.csv)

## Exact search space

The following profiles are alternatives, not Cartesian products. All other parameters use installed library defaults. The fixed parameters are shared within each family. Complete fold scores and training OOF arrays are stored under models/optimized.

### Logistic Regression

Fixed arguments  
`{"tol":0.0001,"random_state":42,"class_weight":"balanced"}`

| Profile | C | solver | max_iter |
| --- | ---: | ---: | ---: |
| 0 | 0.08 | lbfgs | 2000 |
| 1 (chosen) | 0.5 | lbfgs | 2000 |
| 2 | 4 | lbfgs | 2000 |

### Decision Tree

Fixed arguments  
`{"random_state":42,"class_weight":"balanced"}`

| Profile | max_depth | min_samples_split | min_samples_leaf | criterion |
| --- | ---: | ---: | ---: | ---: |
| 0 | 14 | 16 | 6 | entropy |
| 1 | 24 | 6 | 2 | gini |
| 2 (chosen) | null | 2 | 1 | entropy |

### Random Forest

Fixed arguments  
`{"bootstrap":true,"n_jobs":-1,"random_state":42}`

| Profile | n_estimators | max_depth | min_samples_split | min_samples_leaf | max_features | class_weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 48 | 24 | 6 | 2 | log2 | balanced |
| 1 | 72 | null | 2 | 1 | sqrt | balanced |
| 2 (chosen) | 64 | 38 | 4 | 1 | sqrt | balanced_subsample |

### Extra Trees

Fixed arguments  
`{"bootstrap":false,"n_jobs":-1,"random_state":42}`

| Profile | n_estimators | max_depth | min_samples_split | min_samples_leaf | max_features | class_weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 48 | 24 | 6 | 2 | log2 | balanced |
| 1 | 72 | null | 2 | 1 | sqrt | balanced |
| 2 (chosen) | 64 | 38 | 4 | 1 | sqrt | balanced |

### XGBoost

Fixed arguments  
`{"tree_method":"hist","objective":"multi:softprob","num_class":3,"eval_metric":"mlogloss","n_jobs":4,"random_state":42}`

| Profile | n_estimators | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | reg_alpha | reg_lambda |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 180 | 0.1 | 6 | 3 | 0.85 | 0.8 | 0.1 | 2 |
| 1 | 240 | 0.08 | 9 | 1 | 0.9 | 0.9 | 0 | 1 |
| 2 (chosen) | 260 | 0.07 | 12 | 2 | 0.85 | 0.75 | 0.2 | 1.5 |

L-BFGS and a 2,000-iteration ceiling stay fixed to isolate regularization. The single tree compares pruning by depth and minimum node sizes against unrestricted growth. Both forests trade sampling diversity and capacity against runtime. The boosted profiles trade depth and update size against child support, row and feature sampling and regularization. The search is deliberately limited and does not establish global optimality.
