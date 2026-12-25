# XGBoost | Sparse and dense validation experiment

**Decision: CSR** for XGBoost. With the same settings and weights, dense minus CSR macro F1 was -0.2730 percentage points. The chosen format follows the validation priority of macro F1, repair F1, recall, precision and balanced accuracy. Results here use default highest-probability decisions before temperature or threshold choices.

## Matched inputs

The saved tree transformer produced 41,580 × 382 training and 8,910 × 382 validation matrices. The originals remained sparse. Before creating copies, Windows GlobalMemoryStatusEx reported 6989.43 MiB available. Two float32 dense copies require 73.57 MiB combined, excluding model and library overhead. The check required six times that estimate. Both representations ran successfully on this machine.

Both fits used float32, identical row order, the same 42 seed, class codes 0, 1 and 2 for functional, functional needs repair and non functional, and training-only balanced weights. No validation row entered fitting. CSR was used to select hyperparameters during CV. This experiment isolates format for one fixed profile, not the best possible settings in each format.

`{"n_estimators":260,"learning_rate":0.07,"max_depth":12,"tree_method":"hist","objective":"multi:softprob","num_class":3,"eval_metric":"mlogloss","n_jobs":4,"random_state":42,"min_child_weight":2,"subsample":0.85,"colsample_bytree":0.75,"reg_alpha":0.2,"reg_lambda":1.5}`

| representation | Accuracy | Bal. acc. | Macro F1 | Repair P | Repair R | Repair F1 | fit_s | predict_s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| csr | 0.73939 | 0.70979 | 0.65995 | 0.32443 | 0.63735 | 0.42998 | 16.98080 | 0.33089 |
| dense | 0.73670 | 0.70914 | 0.65722 | 0.31752 | 0.64043 | 0.42455 | 43.76569 | 0.32791 |

| Format | Detected | Missed | False alerts |
| --- | ---: | ---: | ---: |
| csr | 413 | 235 | 860 |
| dense | 415 | 233 | 892 |

Fit and validation probability times exclude representation conversion. One timed run per format is insufficient for a speed benchmark.

Dense detected two additional repair cases but raised 32 additional false alerts. CSR had slightly higher macro and repair F1 with a shorter fit time. Both were practical. The small difference is evidence for this configuration only.

## Why the distinction matters

A zero in a one-hot block normally means that a level is absent. CSR often omits these entries. XGBoost may follow a learned missing-value direction there, while an explicit dense zero participates in ordinary threshold comparisons. Continuous zeros can also carry meaning. A tree can sometimes reproduce the same split using its default branch. The observed difference is specific to this sample and configuration, and does not identify individual causal features.

[Paired comparison figure](figures/optimization/sparse_dense.png) · [Complete matched metrics](xgboost_pair.csv)
