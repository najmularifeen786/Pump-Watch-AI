# Pump Watch AI
## Inspection-time classification of Tanzanian waterpoints

### 1. Abstract

A waterpoint can still supply water while requiring repair. That intermediate condition accounts for only 7.27% of the 59,400 records in the supplied survey. A classifier could therefore achieve high aggregate accuracy while overlooking many maintenance needs. This project compared five weighted classifiers using class-balanced evaluation, then integrated the selected XGBoost model into a local inspection application. The selected configuration achieved validation macro F1 of 0.67209 and repair F1 of 0.45021. The single final evaluation previously documented in Phase 4 recorded macro F1 of 0.68152. The application reports original probabilities, the final decision, reasons for review and signed feature contributions. A validation exercise illustrates the central trade-off. A confidence screen raised accuracy among retained decisions to 86.31% while referring 318 of 648 actual repair cases for review. These findings support a teaching demonstration of classification and decision support. Operational benefit depends on the cost and effectiveness of follow-up inspection.

### 2. Introduction

Waterpoint records combine geographical, engineering and management information. The same technology may occur in different regions, serve different populations and operate under different maintenance arrangements. A useful analysis must consider both this variation and the way the survey was collected. In particular, a field recorded while checking whether a pump works may already reveal its condition.

Pump Watch AI brings three questions together. Which status best fits the inspection record? How much evidence supports that choice relative to the alternatives? Which aspects of the input deserve further examination? The last two questions matter because a label alone conceals ambiguity and unusual data.

### 3. Problem statement

Let an inspection supply a vector of observed attributes. The task is to assign one of three mutually exclusive recorded statuses. The middle class distinguishes a working waterpoint needing attention from one recorded as functional without that qualification. A false repair alert may consume inspection time. A missed repair may leave an existing maintenance need unnoticed. The dataset supplies neither costs for these outcomes nor subsequent failure times. It cannot define a time-to-failure target.

### 4. Objectives

1. Establish a reproducible link between survey attributes and recorded condition.
2. Reduce leakage from contemporaneous measurements and repeated descriptions.
3. Compare five algorithms under common partitions and assess repair performance explicitly.
4. Present the distinction between class scores, a threshold-based action and human review.
5. Verify that the user interface preserves the model's output and explanation across repeated assessments and recoverable errors.

### 5. Scope and assumptions

The unit of analysis is one surveyed waterpoint in Tanzania. The intended audience includes students, instructors and analysts exploring inspection records. The system assumes the survey inputs are available when classifying condition. An earlier use would require evidence about when each field becomes available. The application provides no maintenance schedule, intervention recommendation, dispatch decision or failure date. The study separates model comparison, diagnostic analysis and software verification.

### 6. Dataset description

The supplied Taarifa files comprise a 59,400 × 40 attribute table and a 59,400 × 2 status table. Each contains a complete, unique `id`. A one-to-one outer join identified no unmatched IDs. The joined table contains 39 candidate attributes, one identifier and the target `status_group`. Retaining the identifier for checks while excluding it from learning prevents a model from treating record identity as an explanatory measurement [1].

| Code | Recorded condition | Waterpoints | Share |
|---:|---|---:|---:|
| 0 | functional | 32,259 | 54.31% |
| 1 | functional needs repair | 4,317 | 7.27% |
| 2 | non functional | 22,824 | 38.42% |

The code order is a software convention. It imposes no numerical distance between classes. The project uses the two supplied CSVs as its primary data source. The available material does not establish a later condition for each observation.

### 7. Exploratory data analysis

The repair group is roughly one in fourteen inspections. Figure 1 shows why an overall count of correct classifications provides an incomplete account of performance. Each class receives equal weight in macro F1, and separate repair precision and recall expose the burden of false alerts and missed cases.

![Counts of waterpoints by observed class](figures/eda/01_status.png)

*Figure 1. Recorded condition across the two matched survey files. Reproduced from Phase 1 [1].*

The survey contains 46,094 blank cells and 649 literal None entries. Scheme name alone is missing for 48.50% of inspections. A further 20,709 records give zero as the construction year. The near-origin coordinate pair shared by 1,812 records would create an artificial spatial cluster if plotted as a genuine location. These patterns motivated explicit missingness indicators and field-specific validity checks [1].

Exploration also revealed a potential shortcut. Among waterpoints described as dry, 96.89% were non-functional. The files do not establish whether the quantity reading preceded the operational check. Both quantity fields were therefore excluded. Water quality still warrants scrutiny because an inability to collect water could affect what an inspector records. These associations cannot establish causal mechanisms [1, 2].

### 8. Data preprocessing

**Record-level cleaning.** The cleaner trims text, recognizes blank and missing markers, converts numerical fields and checks coordinate pairs. It marks negative amounts and populations as missing. It preserves zero amounts, elevations and populations with separate flags because their interpretation varies by field. A year later than the inspection creates a conflict flag and an unavailable age. This approach retains observations that would otherwise disappear under complete-case filtering.

**Partition integrity.** Thirty-five groups contained exact repetitions of the original attributes. A more conservative grouping rule ignored four fields susceptible to pooling (ward, local government area, installer and funder). It grouped 1,592 observations in 237 repeated groups. The allocation kept each group intact, then used shuffled singleton records to fill class quotas with seed 42. The resulting training, validation and reserved partitions contained 41,580, 8,910 and 8,910 records respectively. This protects against matching descriptions crossing partitions. It cannot establish independence between nearby waterpoints [2].

**Fitted transformations.** Numerical medians were learned within the fitting sample. Population and amount received a log(1 + x) transformation to compress long right tails while preserving zero. The linear pipeline standardized continuous variables so scale would not dominate regularization. The tree pipeline retained the transformed numerical scale. Text normalization, an explicit missing category and sparse one-hot encoding limited dependence on case and spelling format. Categories below ten training examples were pooled, with at most 64 encoded categories per field. An unseen level uses an infrequent group when one exists. All learned steps were confined to the appropriate training sample [2].

### 9. Feature engineering

The recording year and a valid construction year define pump age in years. Unknown age receives its own indicator. This lets the model distinguish an imputed median from a survey that genuinely reports a middle-aged installation. For month m from January through December, the pipeline uses the sine and cosine of 2π(m − 1)/12. The two coordinates put December close to January. The model can represent seasonal variation without a false discontinuity at the calendar boundary.

The final feature set comprises nine continuous fields, seven indicators and fifteen categorical fields. The 23 raw API keys feed these 31 logical predictors. For example, the date contributes the recording year, seasonal coordinates and the age calculation. The fitted transformer expands the predictors into 382 columns. The selected XGBoost pipeline preserves sparse CSR float32 representation because replacing absent entries with explicit zeros can alter tree routing [2, 4].

### 10. Model development and comparison

Logistic Regression provided a linear reference. A Decision Tree represented nonlinear splits in one model. Random Forest and Extra Trees allowed comparison of different sources of tree diversity. XGBoost added sequential boosting. All five used the same training and validation partitions. Balanced weighting gave underrepresented observations greater influence during fitting. The resulting scores require independent calibration scrutiny [3, 4].

For each class, precision measures the share of predicted positives that are correct, and recall measures the share of actual positives detected. F1 is their harmonic mean. Macro F1 averages the three class scores equally. Table 1 distinguishes initial validation performance from performance after the profile and decision experiments.

*Table 1. Common validation set of 8,910 records. Values are transcribed from the approved comparison and selection reports [3, 4].*

| Family | Baseline macro F1 | Selected macro F1 | Selected accuracy | Selected repair F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.54939 | 0.58836 | 0.68058 | 0.35398 |
| Decision Tree | 0.59733 | 0.61448 | 0.71616 | 0.36419 |
| Random Forest | 0.65963 | 0.66109 | 0.76128 | 0.41725 |
| Extra Trees | 0.63706 | 0.66069 | 0.75724 | 0.42051 |
| XGBoost | 0.60033 | 0.67209 | 0.75915 | 0.45021 |

Random Forest led the initial comparison. It also achieved the highest selected accuracy. XGBoost led on the prespecified macro F1 criterion and on repair F1. Choosing a different primary metric could therefore have produced a different model.

### 11. Hyperparameter optimization

Three joint profiles per family were compared using three stratified group folds within training, giving 45 scored fits. Each fold fitted preprocessing on 27,720 observations and scored 13,860. Profile selection used mean fold macro F1. A full training refit for each family then supplied validation scores. The joint search bounded computation and allowed paired comparisons across identical folds. It cannot isolate the effect of any one parameter [4].

The selected XGBoost profile used 260 boosting rounds, maximum depth 12, learning rate 0.07, row sampling 0.85 and column sampling 0.75. A training out-of-fold temperature trial slightly lowered validation Brier score but increased log loss from 0.607172 to 0.607375. The project retained temperature 1.0. The frozen rule selects repair when its score reaches 0.60 and otherwise selects the stronger of the other two classes. Changes between Table 1 columns include both model and decision changes.

![Completed model selection workflow](../docs/figures/workflow-2.png)

*Figure 2. Training, validation and the one-time final evaluation. The reserved partition has no path back to model selection.*

### 12. Final model evaluation

After selection, the training-fitted classifier, transformer, class order and settings were frozen together. There was no refit on combined training and validation data. The project performed a single final evaluation. The approved Phase 4 summary recorded **macro F1 of 0.68152** [4]. This report carries forward that aggregate. It does not reconstruct metrics from archived labels or repeat the evaluation.

For interpretation, the selected model's **validation** accuracy was 0.75915, balanced accuracy 0.68298 and macro F1 0.67209. Validation repair precision was 0.41260 and recall 0.49537. Of 648 actual repairs, 321 were identified and 327 missed. There were 457 false repair alerts. These counts belong to the model-selection sample. The single final aggregate and the validation diagnostics answer different questions.

### 13. Explainable AI using SHAP

Interventional TreeSHAP compares each transformed feature's contribution with a background of 200 stratified training observations. Phase 5 explained 400 stratified validation observations with seed 42. A positive contribution raises one class's raw margin and a negative contribution lowers it. The softmax step compares all three margins, so a contribution has no direct probability-percentage interpretation [5].

For class k the reconstructed margin equals the empirical mean background margin plus the sum of all 382 contributions. SHAP 0.51.0 uses a scalar intercept in this multiclass XGBoost setting. The project reports the library base and substitutes the empirical reference for reconstruction, leaving the contributions intact. The explainer view represents absent sparse entries as missing. The service checks reconstructed margins within 0.00005 and probabilities within 0.00001. This verifies numerical agreement for the request. It cannot establish causal validity.

![Grouped magnitudes of SHAP contributions](figures/shap/grouped_overall.png)

*Figure 3. Phase 5 global importance [5]. The analysis sums mean absolute contributions across each predictor's encoded columns. Opposing contributions can cancel within an individual prediction.*

Extraction type led the grouped ranking. The ranking describes how the fitted classifier used its inputs. It cannot show that changing extraction equipment would improve a particular site. The local display also distinguishes the model's raw score from the subsequent repair gate.

### 14. Prediction reliability

Three diagnostics describe ambiguity. Maximum probability records the leading score, entropy measures the spread across classes, and the top-two margin measures separation. In Phase 6, incorrect validation decisions had mean entropy 0.7812 nats compared with 0.5463 for correct decisions. The overlap between outcomes prevents a guarantee for any one case [6].

The frozen model's validation log loss was 0.607172 and multiclass Brier score was 0.357936. Ten-bin top-label expected calibration error was 0.015360. The repair-specific error was 0.093206. Top-label calibration compares the leading score against argmax correctness before the gate. Class calibration compares each score against actual class membership. The small overall gap can therefore obscure class-specific problems.

![Class-specific score calibration on validation](figures/reliability/02_classes.png)

*Figure 4. Observed membership versus predicted class score in occupied bins [6]. Marker size reflects support. Binning and small groups affect the estimates.*

An experimental class-offset mapping fitted solely to training out-of-fold scores lowered validation log loss to 0.542531. It remains outside inference because adjusted class odds could change the decision rule's operating characteristics. No probability guarantee follows from this exploratory result.

The OOD screen uses training-derived numerical bounds, category novelty, geographic combinations and input-quality checks. It flagged 831 of 8,910 validation observations. The flagged error rate was 27.56% against 23.73% among unflagged observations. Yet 602 flagged decisions were correct. The association may reflect different class composition. The trigger count records the number of warnings, without assigning a safety level.

### 15. System architecture

![Local application architecture](../docs/figures/workflow-1.png)

*Figure 5. The frontend collects survey data. The backend owns every learned transformation, score, threshold decision and explanation.*

Vite proxies browser requests to the loopback FastAPI application. A shared service converts raw input into the original engineered fields and calls frozen inference. Training records supply both the reference distributions and the SHAP background. The application loads these resources once per lifespan and publishes readiness only after initialization succeeds. The [four workflow diagrams](../docs/workflows.md) also show the user journey and response branches.

### 16. Backend implementation

Pydantic validates the 23 required survey keys, including explicit nulls. Unknown categories can reach the novelty detector, while invalid numeric types or client attempts to change thresholds receive validation errors. The two GET endpoints report health and model metadata. The three POST endpoints share one survey schema and return prediction, reliability or explanation data [7].

The service protects its shared explainer with a nonblocking lock. A simultaneous explanation may receive HTTP 503 and retry guidance. The prediction route remains available. Returned errors omit stack traces and raw request details. Hash verification protects against accidental bundle changes, but loading a serialized transformer still requires a trusted source.

### 17. Frontend implementation

The React interface separates the dashboard, survey, results and model guide. It presents class scores beside the final decision and an explicit indication of any threshold reversal. A chart distinguishes positive and negative raw-margin contributions. Unknown controls preserve JSON nulls separately from the named category unknown. The latest submission stays separate from an editable draft. Both remain in memory and clear on refresh [7].

### 18. Integration and validation

Phase 9 recorded 14 backend tests, five cross-endpoint integration tests, 23 selected regression checks and 15 Chrome browser tests, all passing [8]. A separate Uvicorn smoke check covered the five routes. The browser probe stopped the backend, retained the draft in the same tab, restarted the service and retrieved a fresh assessment. Concurrent explanation requests produced one successful response and one busy response followed by a successful retry.

The checks exposed two connection-display defects. A refresh during metadata loading could leave the header checking indefinitely until the next scheduled update. A successful retry could retain the offline indicator. The frontend now guards redundant refresh attempts and checks health again after a successful offline retry. These changes affected status reporting only. Phase 10 repeated a focused startup check and a live synthetic walkthrough, without rerunning model experiments.

### 19. Results and discussion

The strongest argument for selecting XGBoost is the distribution of errors. On validation it detected 321 repair cases compared with 266 for the selected Random Forest. Its 457 false alerts also exceeded Random Forest's 361. The higher macro F1 reflects an explicit preference for class-balanced performance. The comparison cannot establish the economic value of the extra inspections.

*Table 2. Consequences of selective prediction on the same validation set [6].*

| Illustrative acceptance rule | Coverage | Accuracy among accepted | Automatically detected repairs out of 648 |
|---|---:|---:|---:|
| Accept all | 100.00% | 75.91% | 321 |
| Maximum score ≥ 0.70 | 58.95% | 86.31% | 246 |
| Maximum score ≥ 0.90 | 27.14% | 95.00% | 105 |

At 0.70, 3,658 records move to review, including 318 actual repairs. Among accepted observations, the system detects 246 of 330 repair cases. Relative to every repair case, automatic detection is only 246 of 648. The former denominator describes performance within the retained group. The latter describes what the automatic system delivers before a person intervenes. The survey contains no outcomes for the proposed review process. A higher retained accuracy cannot establish that the overall workflow improves service.

### 20. Limitations

- Exploration covered the original survey before partitioning. Repeated descriptions were controlled, but spatial proximity and survey practice may still connect records across partitions.
- The timing of several inputs remains uncertain. Geography, recording year and construction cohort can be associated with differences in coverage and equipment.
- Model selection and diagnostic analysis share validation data. Calibration estimates depend on grouping, and the OOD checks cover only selected deviations. Neither constitutes independent operational assurance.
- The attribution baseline depends on the background sample. Encoded columns can contribute through absence. Associations do not identify intervention effects.
- The interface is a local academic demonstration with no authentication or database-backed history. Chrome viewport emulation does not establish Firefox, WebKit, physical-device or screen-reader compatibility. Sustained load and field-use effectiveness remain unverified.

### 21. Conclusion

The project demonstrates an auditable path from an inspection to a three-class decision. The comparison favored XGBoost on macro F1, while the repair counts show that substantial uncertainty remains. The most useful output for an instructor is the distinction between a leading score, the reported action and a recommendation for further review. Each is visible and can be checked against the same API response.

### 22. Future work

Collect prospective inspections in new regions and periods with documented measurement order. Record staff capacity, inspection delays, false-alert costs and the outcomes of deferred cases. Evaluate any calibration adjustment and decision policy on fresh observations before adoption. A separate forecasting study would require longitudinal records, well-defined event dates, a prediction horizon and treatment of observations with unknown follow-up. Broader browser and accessibility testing would also be necessary for wider use.

### 23. References

These references identify the project's supplied data, approved internal studies and implementation records. Paths refer to the full project workspace. The demonstration archive contains selected material only.

1. Pump Watch AI. *Dataset understanding and exploratory analysis*. [Phase 1 summary](eda_summary.md). Primary inputs supplied as `Taarifa Main Dataset.csv` and `Taarifa Status Dataset.csv`.
2. Pump Watch AI. *Data quality and partition audit* and *Predictor decisions*. Phase 2, `reports/data_quality.md` and `reports/feature_decisions.md`.
3. Pump Watch AI. *Five weighted baselines*. Phase 3, `reports/model_comparison.md` and `reports/model_metrics.csv`.
4. Pump Watch AI. *Training-only optimization and validation* and *Validation decision*. Phase 4, `reports/optimization_results.md`, `reports/final_model_selection.md` and the [project README](../README.md). The README preserves the previously approved one-time macro F1 result.
5. Pump Watch AI. *Explaining the frozen XGBoost classifier*. Phase 5, `reports/shap_explainability.md` and `reports/shap_checks.json`.
6. Pump Watch AI. *Prediction reliability*. Phase 6, `reports/prediction_reliability.md`, `reports/calibration_metrics.csv` and `reports/abstention_analysis.csv`.
7. Pump Watch AI. [Local inspection API](../backend/README.md), [frontend guide](../frontend/README.md) and [example messages](../backend/app/examples.json). Phases 7 and 8.
8. Pump Watch AI. [System validation](phase9_validation.md). Phase 9 browser, API, concurrency and regression evidence.
9. Pump Watch AI. [Final demonstration](../notebooks/10_final_project_demonstration.ipynb) and [submission checks](submission_readiness.md). Phase 10.
