# Final held-out evaluation | XGBoost

**One frozen evaluation on 8,910 distinct records.** The model was frozen at 2026-12-24T19:56:57.627294+00:00 and the single-use lock was created at 2026-12-24T19:57:30.019516+00:00 (UTC). The original Phase 2 test SHA-256 was checked from the same bytes used to load the split. A single probability pass produced all predictions. No test row contributed to fitting, calibration, tuning, threshold choice or model selection.

## Performance

| model | Accuracy | Bal. acc. | Macro F1 | Repair P | Repair R | Repair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.76510 | 0.68703 | 0.68152 | 0.45225 | 0.49768 | 0.47388 |

| Model | Macro P | Macro R | Weighted P | Weighted R | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.67679 | 0.68703 | 0.76742 | 0.76510 | 0.76615 |

| Model | Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | functional | 0.80682 | 0.80698 | 0.80690 |
| XGBoost | functional needs repair | 0.45225 | 0.49768 | 0.47388 |
| XGBoost | non functional | 0.77129 | 0.75643 | 0.76379 |

Repair cases detected: **322** of 647. Missed: **325**. False repair alerts: **390**. Total repair predictions: 712. These alerts describe inspection status and do not date a future failure.

![Final confusion matrix](figures/final_evaluation/confusion.png)

Rows show actual condition, columns show predictions. Read the repair row for missed cases and the repair column for unnecessary alerts.

## Validation versus held-out results

| Metric | Validation | Test | Test minus validation (pp) |
| --- | ---: | ---: | ---: |
| Accuracy | 0.75915 | 0.76510 | 0.595 |
| Bal. acc. | 0.68298 | 0.68703 | 0.405 |
| Macro F1 | 0.67209 | 0.68152 | 0.943 |
| Repair P | 0.41260 | 0.45225 | 3.965 |
| Repair R | 0.49537 | 0.49768 | 0.231 |
| Repair F1 | 0.45021 | 0.47388 | 2.367 |

The observed macro F1 change is 0.943 percentage points. Different case mix and selection on validation can contribute to gaps. These measurements cannot determine the cause. The repair estimates rely on far fewer observations than the overall accuracy, making them more sensitive to individual cases. Neither partition establishes performance on a new geography or future survey.

Transforming the full batch took 0.23420 s. Classifier inference, probability scaling and decision logic took 0.40300 s. Total timed batch work was 0.63720 s excluding file and model loading. Fit time in the CSV is the earlier training-only fit, with no retraining during evaluation.

The model and its decision rule remain frozen. The notebook verifies the recorded decisions rather than scoring the test file again. See the [metrics](final_test_metrics.csv) and [pre-test decision](final_model_selection.md).
