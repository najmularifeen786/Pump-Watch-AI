# Validation decision | XGBoost

**Select XGBoost for the frozen bundle.** Macro F1 is 0.67209, ahead of Random Forest by 0.01100. The strongest Phase 3 reference was Random Forest at 0.65963. These are point estimates on the same 8,910 validation rows. No test scores entered this decision.

| model | Accuracy | Bal. acc. | Macro F1 | Repair P | Repair R | Repair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.75915 | 0.68298 | 0.67209 | 0.41260 | 0.49537 | 0.45021 |
| Random Forest | 0.76128 | 0.65782 | 0.66109 | 0.42424 | 0.41049 | 0.41725 |
| Extra Trees | 0.75724 | 0.66408 | 0.66069 | 0.40544 | 0.43673 | 0.42051 |
| Decision Tree | 0.71616 | 0.61558 | 0.61448 | 0.35821 | 0.37037 | 0.36419 |
| Logistic Regression | 0.68058 | 0.60037 | 0.58836 | 0.31669 | 0.40123 | 0.35398 |

| Candidate | Detected | Missed | False alerts | Batch seconds | Model MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 321 | 327 | 457 | 0.33089 | 11.740 |
| Random Forest | 266 | 382 | 361 | 0.10163 | 26.390 |
| Extra Trees | 283 | 365 | 415 | 0.10023 | 43.801 |
| Decision Tree | 240 | 408 | 430 | 0.00346 | 0.423 |
| Logistic Regression | 260 | 388 | 561 | 0.00237 | 0.009 |

## Decision logic

The primary criterion is unrounded macro F1 so a rare class carries equal influence. Ties favor repair F1, recall, precision, balanced accuracy, fewer false alerts and misses, then prediction speed, size and simplicity. The default decision stays in place unless the prespecified threshold conditions hold. Candidate comparisons include validation-selected settings and may be optimistic.

The selected model correctly flags 321 of 648 repair cases, misses 327 and raises 457 false alerts. It also has the highest repair recall. A cost-based deployment decision would require credible staffing and missed-repair costs.

## Why this configuration

Boosted trees can combine region, equipment, pump age and missingness through successive nonlinear splits. The evidence for choosing this setup is its leading macro F1 and repair F1. Random Forest has slightly higher accuracy and repair precision but misses 55 more repairs. Extra Trees is close to the forest on macro F1. Logistic Regression predicts fastest and the single tree is smaller, but both trail on macro F1. XGBoost uses about 11.74 MB on disk and takes about 0.33 s per validation batch, slower than the other candidates.

**Recall limitation.** The default XGBoost rule detects 413 cases with 860 false alerts. A 0.60 repair cutoff catches 321 with 457 false alerts. It gives up 92 true detections to avoid 403 false alerts. Repair F1 rises from 0.42998 to 0.45021 and macro F1 from 0.65995 to 0.67209. Balanced accuracy drops from 0.70979 to 0.68298. The Phase 3 Random Forest detected 367 cases with 701 false alerts. A recall-first maintenance program might make a different decision.

The temperature trial lowered Brier score slightly but worsened log loss. Keep unscaled probabilities and interpret 0.60 as a decision cutoff on weighted model scores, not a validated real-world probability of needing repair.

## Frozen contract

Training uses only the original 41,580 rows. The selected estimator is copied without a train-plus-validation refit, keeping the fitted probability mapping and threshold consistent. The original Phase 2 tree transformer produces 382 columns. Input representation is csr. Label order is 0 functional, 1 functional needs repair, 2 non functional.

Parameters: `{"n_estimators":260,"learning_rate":0.07,"max_depth":12,"tree_method":"hist","objective":"multi:softprob","num_class":3,"eval_metric":"mlogloss","n_jobs":4,"random_state":42,"min_child_weight":2,"subsample":0.85,"colsample_bytree":0.75,"reg_alpha":0.2,"reg_lambda":1.5}`

Temperature = 1. A value of 1 leaves probabilities unchanged. Predict repair at probability ≥ 0.6 and otherwise choose the stronger alternative. Use the frozen inference function so these settings travel with the model.

The model describes observed inspection condition. Regional survey differences, correlated nearby sites, the measurement timing of water quality and minority precision limit transfer. Selection is restricted to the five optimized candidates. No post-test changes are permitted.
