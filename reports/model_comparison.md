# PumpWatch AI | Phase 3 validation results

**Random Forest is the provisional candidate.** Its macro F1 of 0.65963 leads Extra Trees by 0.02257. Random Forest detects 367 of 648 repair cases, misses 281 and raises 701 false repair alerts. XGBoost detects 454 of 648 repair cases, misses 194 and raises 1394 false repair alerts.

**What changes with the priority?** XGBoost catches 87 additional repairs, at the cost of 693 more false alerts. Extra Trees has the highest balanced accuracy (0.70260) and detects 439 repairs, but raises 1,099 false alerts. Random Forest has the best repair precision (0.34363) and repair F1 (0.42774) despite the lowest repair recall. Even this candidate misses 281 cases and fewer than half of its alerts are correct. Those limitations matter for maintenance planning.

Logistic Regression was fastest at prediction and converged in 274 iterations. The single tree reached depth 20 with 4,213 leaves. Random Forest uses 200 trees and a 46.6 MB compressed file compared with 57.6 MB for Extra Trees and 2.8 MB for native XGBoost. File sizes are storage measurements, not in-memory footprints.

## Evaluation design

All five baselines used the same 41,580 training rows and 8,910 validation rows. Validation support is 4,839 functional, 648 functional needs repair and 3,423 non functional. The existing group-aware partitions and saved training-fitted transformers were reused without changes. Only 31 approved predictors entered preprocessing, producing 382 sparse columns. ID, status and both quantity fields are excluded. No held-out rows were read from the test partition for this experiment.

Macro F1 gives each condition equal influence. The comparison prioritizes that score, then repair recall and repair F1, balanced accuracy, and finally speed and complexity. Weighted measures reflect class frequency. Balanced accuracy equals macro recall here. The difference between two point estimates does not establish statistical superiority.

## Validation scores

| Classifier | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.61145 | 0.63390 | 0.56042 | 0.63390 | 0.54939 |
| Decision Tree | 0.67677 | 0.65132 | 0.58997 | 0.65132 | 0.59733 |
| Random Forest | 0.74467 | 0.69211 | 0.64615 | 0.69211 | 0.65963 |
| Extra Trees | 0.71257 | 0.70260 | 0.62792 | 0.70260 | 0.63706 |
| XGBoost | 0.67015 | 0.67849 | 0.60086 | 0.67849 | 0.60033 |

| Classifier | Weighted precision | Weighted recall | Weighted F1 | Fit (s) | Predict (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.70462 | 0.61145 | 0.64133 | 4.35491 | 0.00154 |
| Decision Tree | 0.72658 | 0.67677 | 0.69448 | 5.24718 | 0.00421 |
| Random Forest | 0.76601 | 0.74467 | 0.75282 | 62.45052 | 0.22616 |
| Extra Trees | 0.76443 | 0.71257 | 0.73034 | 70.96704 | 0.28477 |
| XGBoost | 0.74262 | 0.67015 | 0.69421 | 10.40187 | 0.16719 |

Times cover classifier fitting and one full validation prediction batch on this machine. They exclude preprocessing, label conversion and file operations. Single measurements depend on system load.

### functional needs repair

| Classifier | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.20556 | 0.68519 | 0.31624 |
| Decision Tree | 0.25284 | 0.58333 | 0.35278 |
| Random Forest | 0.34363 | 0.56636 | 0.42774 |
| Extra Trees | 0.28544 | 0.67747 | 0.40165 |
| XGBoost | 0.24567 | 0.70062 | 0.36378 |

### functional

| Classifier | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.77234 | 0.59310 | 0.67095 |
| Decision Tree | 0.78894 | 0.67824 | 0.72941 |
| Random Forest | 0.80744 | 0.77640 | 0.79161 |
| Extra Trees | 0.81568 | 0.71606 | 0.76263 |
| XGBoost | 0.79680 | 0.66935 | 0.72754 |

### non functional

| Classifier | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.70336 | 0.62343 | 0.66099 |
| Decision Tree | 0.72811 | 0.69238 | 0.70979 |
| Random Forest | 0.78739 | 0.73357 | 0.75953 |
| Extra Trees | 0.78265 | 0.71429 | 0.74691 |
| XGBoost | 0.76009 | 0.66550 | 0.70966 |

## Repair alerts and confusion matrices

| Model | Correct repair alerts | Missed repairs | False repair alerts |
| --- | ---: | ---: | ---: |
| [Logistic Regression](figures/model_comparison/cm_logistic.png) | 444 | 204 | 1716 |
| [Decision Tree](figures/model_comparison/cm_decision_tree.png) | 378 | 270 | 1117 |
| [Random Forest](figures/model_comparison/cm_random_forest.png) | 367 | 281 | 701 |
| [Extra Trees](figures/model_comparison/cm_extra_trees.png) | 439 | 209 | 1099 |
| [XGBoost](figures/model_comparison/cm_xgboost.png) | 454 | 194 | 1394 |

Select a model name to see the full confusion matrix. Rows denote actual labels and columns denote predictions. The percentages normalize each row. Missed repair cases may delay maintenance. False alerts can divert inspectors.

[Accuracy](figures/model_comparison/accuracy.png) · [Macro F1](figures/model_comparison/macro_f1.png) · [Repair recall](figures/model_comparison/repair_recall.png) · [Repair F1](figures/model_comparison/repair_f1.png)

## Baseline settings

L-BFGS supports these sparse inputs with a generous iteration ceiling. The single tree limits depth to reduce very specific rules. Both forests require at least two samples per leaf and sample a square-root subset of features. Random Forest bootstraps observations while Extra Trees uses random thresholds on the full training set. XGBoost uses 300 rounds with modest update size and histogram splits. Its metric is multiclass log loss. These are fixed starting points without a search.

Seed 42 throughout. Explicit arguments are listed below. Other parameters use the installed library defaults. The linear branch scales continuous features for Logistic Regression. The other four use the saved tree transformer.

- **Logistic Regression** — solver=lbfgs, C=1, max_iter=2000, tol=0.0001, random_state=42, class_weight=balanced

- **Decision Tree** — criterion=gini, max_depth=20, min_samples_leaf=2, random_state=42, class_weight=balanced

- **Random Forest** — n_estimators=200, max_features=sqrt, min_samples_leaf=2, bootstrap=true, n_jobs=-1, random_state=42, class_weight=balanced

- **Extra Trees** — n_estimators=200, max_features=sqrt, min_samples_leaf=2, bootstrap=false, n_jobs=-1, random_state=42, class_weight=balanced

- **XGBoost** — n_estimators=300, learning_rate=0.05, max_depth=6, tree_method=hist, objective=multi:softprob, num_class=3, eval_metric=mlogloss, n_jobs=4, random_state=42

Training weights equal 41,580 divided by three times the training class count. Each class contributes a total weight of 13,860. The scikit-learn estimators use balanced class weights. XGBoost receives the same weights per row via sample_weight. No synthetic rows were added.

| Label | XGBoost code | Weight |
| --- | ---: | ---: |
| functional | 0 | 0.61379 |
| functional needs repair | 1 | 4.58637 |
| non functional | 2 | 0.86750 |

Predictions are decoded before scoring. The XGBoost wrapper accepts the Phase 2 CSR matrix. It handles absent sparse entries as missing, so inference must keep the sparse representation. Weighted scores are not calibrated probabilities.

## Scope and reproducibility

Inspection records describe current condition. They cannot establish a future failure date. Prior exploratory analysis used all labels, and nearby sites may share context. These validation results do not establish geographic generalization. Later tuning should preserve repeated groups, fit preprocessing within each training fold and reserve the common held-out evaluation for the end.

Versions used — numpy 2.4.6, scipy 1.17.1, scikit-learn 1.8.0, xgboost 3.2.0, joblib 1.5.3, pandas 3.0.3.

Estimator warnings — none recorded.

See the [executed notebook](../notebooks/03_model_training_and_comparison.ipynb), [complete metrics](model_metrics.csv) and [local artifact manifest](../models/candidates/config.json). The manifest records the input hashes, class order, estimator files and full confusion counts. No final model was selected.
