# PumpWatch AI | Explaining the frozen XGBoost classifier

**The inspection score and the decision rule can disagree.** Waterpoint 32595 had a repair score of 0.51127, higher than either alternative. The fixed 0.60 cutoff returned functional. This happened because of the operational rule. The model itself gave repair the highest margin. Across 400 sampled validation cases the rule changed 24 maximum-score decisions.

[Academic notebook](../notebooks/05_shap_explainability.ipynb) · [Verification results](shap_checks.json) · [Local examples](shap_local_examples.csv)

## Scope and method

Seed 42 stratified the training background (200 of 41,580) and separately selected 400 of 8,910 validation records. Validation support in class order was 217, 29 and 154. These samples estimate how the frozen model behaves. They do not provide a new evaluation of its accuracy. No test records, fitting, tuning or threshold changes were used.

The signed contributions come from interventional shap.TreeExplainer with raw margins and an Independent masker retaining all 200 training records. The reference is the average score across those records. A Shapley value averages the marginal contribution of a transformed column over coalitions of other features. Positive contributions raise that class margin and negative ones lower it. Because softmax compares all three margins, a margin shift does not translate directly into a probability change. The model is class-weighted and the frozen temperature is 1. Its scores are not validated maintenance-risk estimates.

The project transformer returns float32 CSR. XGBoost can route absent entries as missing. The explainer-only dense view marks absent entries with NaN and copies stored entries exactly. All 600 rows had exactly equal raw predictions under both representations. The operators used for deployed predictions were unchanged. SHAP returned a NumPy array with axes 400 records × 382 features × 3 classes, or 458,400 contributions.

## Additivity and compatibility

The three reported expected values did not all match the empirical mean of the background margins. The offsets correspond closely to using the first XGBoost intercept for each class instead of its class-specific intercept. We therefore use the independently measured background mean for each class, keeping every SHAP contribution unchanged. No model or probability adjustment was made. We check all 1,200 margins explicitly instead of relying on the built-in additivity check.

| Class (output order) | SHAP expected | Background mean | Max error before | Max error after |
| --- | ---: | ---: | ---: | ---: |
| 0 · functional | 0.264396026 | 0.264396021 | 0.000001615 | 0.000001620 |
| 1 · functional needs repair | -1.430485008 | -1.430809317 | 0.000325628 | 0.000002262 |
| 2 · non functional | 0.134462798 | 0.134078140 | 0.000386122 | 0.000002382 |

Maximum error after reconstruction was 0.0000023821 against an absolute tolerance of 0.00005. Applying softmax gave a maximum probability error of 0.0000003759 against 0.00001. These checks establish numerical consistency for this model and sample. They do not establish causality or calibration.

## Global findings

For each transformed feature and output, take the mean absolute contribution over all 400 waterpoints. Overall importance averages these three values equally. A feature can be influential even when mean signed contributions cancel.

| Rank | Transformed column | Mean absolute SHAP |
| --- | ---: | ---: |
| 1 | `categories__extraction_type_gravity` | 0.15334 |
| 2 | `numeric__pump_age` | 0.15267 |
| 3 | `categories__waterpoint_type_other` | 0.11167 |
| 4 | `skewed__amount_tsh` | 0.10380 |
| 5 | `numeric__latitude` | 0.10295 |
| 6 | `skewed__population` | 0.10123 |
| 7 | `numeric__gps_height` | 0.09261 |
| 8 | `numeric__longitude` | 0.09073 |
| 9 | `categories__extraction_type_other` | 0.08910 |
| 10 | `categories__region_iringa` | 0.05600 |
| 11 | `categories__payment_type_never pay` | 0.05547 |
| 12 | `categories__payment_type_unknown` | 0.04353 |
| 13 | `categories__waterpoint_type_communal standpipe` | 0.03887 |
| 14 | `categories__waterpoint_type_communal standpipe multiple` | 0.03851 |
| 15 | `categories__water_quality_unknown` | 0.03755 |
| 16 | `categories__waterpoint_type_hand pump` | 0.03467 |
| 17 | `categories__lga_infrequent_sklearn` | 0.03297 |
| 18 | `numeric__month_sin` | 0.03244 |
| 19 | `categories__source_spring` | 0.03219 |
| 20 | `categories__region_tanga` | 0.03131 |

[Overall transformed plot](figures/shap/transformed_overall.png) · [All 382 columns](shap_global_importance.csv) · [All class scores](shap_class_importance.csv)

### functional

The largest individual contribution magnitude belongs to pump age. Among 71 known ages of 1–5 years, age added +0.421 on average to the functional margin. Among 62 ages above 25, the mean was −0.314. The waterpoint type group leads after aggregation.

| Rank | Transformed column | Mean absolute SHAP |
| --- | ---: | ---: |
| 1 | `numeric__pump_age` | 0.20531 |
| 2 | `categories__waterpoint_type_other` | 0.19256 |
| 3 | `skewed__amount_tsh` | 0.12289 |
| 4 | `numeric__latitude` | 0.10434 |
| 5 | `skewed__population` | 0.10203 |
| 6 | `numeric__gps_height` | 0.08975 |
| 7 | `numeric__longitude` | 0.08371 |
| 8 | `categories__waterpoint_type_communal standpipe multiple` | 0.07789 |
| 9 | `categories__payment_type_never pay` | 0.05871 |
| 10 | `categories__extraction_type_other` | 0.05784 |
| 11 | `categories__waterpoint_type_hand pump` | 0.04349 |
| 12 | `categories__waterpoint_type_communal standpipe` | 0.03781 |
| 13 | `categories__extraction_type_nira/tanira` | 0.03392 |
| 14 | `numeric__month_sin` | 0.03371 |
| 15 | `categories__region_iringa` | 0.03161 |
| 16 | `categories__management_vwc` | 0.03075 |
| 17 | `numeric__month_cos` | 0.03067 |
| 18 | `categories__payment_type_per bucket` | 0.02766 |
| 19 | `categories__funder_infrequent_sklearn` | 0.02631 |
| 20 | `categories__ward_infrequent_sklearn` | 0.02443 |

[Top 20](figures/shap/transformed_functional.png) · [Grouped](figures/shap/grouped_functional.png) · [Beeswarm](figures/shap/summary_functional.png)

### functional needs repair

Gravity extraction leads at the column level. The region and local government groups rank second and third behind extraction. Strong geographic effects can reflect local maintenance, survey practices or correlated equipment. The data cannot distinguish these explanations.

| Rank | Transformed column | Mean absolute SHAP |
| --- | ---: | ---: |
| 1 | `categories__extraction_type_gravity` | 0.25747 |
| 2 | `categories__region_iringa` | 0.13321 |
| 3 | `numeric__pump_age` | 0.11108 |
| 4 | `numeric__longitude` | 0.10503 |
| 5 | `numeric__latitude` | 0.10299 |
| 6 | `numeric__gps_height` | 0.09320 |
| 7 | `skewed__amount_tsh` | 0.08530 |
| 8 | `categories__region_tanga` | 0.07876 |
| 9 | `categories__extraction_type_india mark ii` | 0.07554 |
| 10 | `skewed__population` | 0.06949 |
| 11 | `categories__payment_type_unknown` | 0.06506 |
| 12 | `categories__lga_infrequent_sklearn` | 0.06178 |
| 13 | `flags__scheme_name_missing` | 0.05093 |
| 14 | `categories__waterpoint_type_communal standpipe` | 0.04521 |
| 15 | `categories__extraction_type_other` | 0.04418 |
| 16 | `categories__region_pwani` | 0.04197 |
| 17 | `categories__lga_kahama` | 0.03942 |
| 18 | `categories__source_lake` | 0.03768 |
| 19 | `numeric__month_sin` | 0.03438 |
| 20 | `categories__basin_rufiji` | 0.03033 |

[Top 20](figures/shap/transformed_repair.png) · [Grouped](figures/shap/grouped_repair.png) · [Beeswarm](figures/shap/summary_repair.png)

### non functional

Gravity, the extraction category “other” and age are the leading columns. Among waterpoints above 25 years the mean age contribution was +0.363. For the 41 observations with extraction “other”, the extraction group averaged +0.845. The term “other” does not identify a particular mechanism.

| Rank | Transformed column | Mean absolute SHAP |
| --- | ---: | ---: |
| 1 | `categories__extraction_type_gravity` | 0.19071 |
| 2 | `categories__extraction_type_other` | 0.16528 |
| 3 | `numeric__pump_age` | 0.14163 |
| 4 | `skewed__population` | 0.13218 |
| 5 | `categories__waterpoint_type_other` | 0.12380 |
| 6 | `skewed__amount_tsh` | 0.10320 |
| 7 | `numeric__latitude` | 0.10150 |
| 8 | `numeric__gps_height` | 0.09489 |
| 9 | `numeric__longitude` | 0.08346 |
| 10 | `categories__water_quality_unknown` | 0.08196 |
| 11 | `categories__payment_type_never pay` | 0.08070 |
| 12 | `categories__payment_type_monthly` | 0.06902 |
| 13 | `categories__source_spring` | 0.05802 |
| 14 | `categories__payment_type_unknown` | 0.04970 |
| 15 | `categories__management_vwc` | 0.04253 |
| 16 | `categories__scheme_management_vwc` | 0.04003 |
| 17 | `categories__source_machine dbh` | 0.03854 |
| 18 | `categories__extraction_type_nira/tanira` | 0.03634 |
| 19 | `categories__waterpoint_type_hand pump` | 0.03619 |
| 20 | `categories__waterpoint_type_communal standpipe` | 0.03358 |

[Top 20](figures/shap/transformed_non_functional.png) · [Grouped](figures/shap/grouped_non_functional.png) · [Beeswarm](figures/shap/summary_non_functional.png)

## Logical predictors

The fitted ColumnTransformer defines output slices. Numerical branches and flags retain one owner per column. For the one-hot encoder, each input owns its fitted level count minus pooled levels plus one pooled bucket where applicable. No level is dropped. Generated names and slice lengths are verified against the saved pipeline. All 382 outputs map to exactly 31 predictors. No string-prefix guessing is used.

For each predictor, sum its columns’ mean absolute attributions. This preserves total magnitude and avoids cancellation but can favor larger groups. It differs from the absolute value of the net signed effect and from rerunning SHAP with a whole predictor as one player.

| Predictor | Columns | Overall | Functional | Repair | Non functional |
| --- | ---: | ---: | ---: | ---: | ---: |
| `extraction_type` | 18 | 0.33408 | 0.13711 | 0.42310 | 0.44202 |
| `waterpoint_type` | 7 | 0.24050 | 0.37294 | 0.10308 | 0.24547 |
| `lga` | 64 | 0.20826 | 0.12078 | 0.33683 | 0.16715 |
| `payment_type` | 7 | 0.17008 | 0.12361 | 0.12485 | 0.26178 |
| `region` | 21 | 0.16415 | 0.08773 | 0.34683 | 0.05789 |
| `pump_age` | 1 | 0.15267 | 0.20531 | 0.11108 | 0.14163 |
| `funder` | 64 | 0.12788 | 0.11310 | 0.16287 | 0.10768 |
| `installer` | 64 | 0.12351 | 0.08162 | 0.18367 | 0.10524 |
| `source` | 10 | 0.11494 | 0.05890 | 0.14031 | 0.14561 |
| `amount_tsh` | 1 | 0.10380 | 0.12289 | 0.08530 | 0.10320 |
| `latitude` | 1 | 0.10295 | 0.10434 | 0.10299 | 0.10150 |
| `population` | 1 | 0.10123 | 0.10203 | 0.06949 | 0.13218 |
| `gps_height` | 1 | 0.09261 | 0.08975 | 0.09320 | 0.09489 |
| `longitude` | 1 | 0.09073 | 0.08371 | 0.10503 | 0.08346 |
| `basin` | 9 | 0.07481 | 0.07210 | 0.11967 | 0.03266 |
| `water_quality` | 8 | 0.05962 | 0.03471 | 0.04286 | 0.10129 |
| `management` | 12 | 0.05427 | 0.06877 | 0.02602 | 0.06802 |
| `scheme_management` | 12 | 0.04952 | 0.03452 | 0.05600 | 0.05805 |
| `ward` | 64 | 0.03349 | 0.04691 | 0.02055 | 0.03302 |
| `month_sin` | 1 | 0.03244 | 0.03371 | 0.03438 | 0.02923 |
| `scheme_name_missing` | 1 | 0.03118 | 0.01021 | 0.05093 | 0.03239 |
| `permit` | 3 | 0.02617 | 0.02152 | 0.01973 | 0.03725 |
| `public_meeting` | 3 | 0.02411 | 0.02982 | 0.02221 | 0.02032 |
| `month_cos` | 1 | 0.02232 | 0.03067 | 0.02211 | 0.01418 |
| `recorded_year` | 1 | 0.01605 | 0.02118 | 0.01618 | 0.01080 |
| `amount_zero` | 1 | 0.01114 | 0.01036 | 0.00123 | 0.02183 |
| `age_unknown` | 1 | 0.00427 | 0.00409 | 0.00532 | 0.00340 |
| `gps_height_zero` | 1 | 0.00342 | 0.00144 | 0.00283 | 0.00599 |
| `coordinates_valid` | 1 | 0.00233 | 0.00064 | 0.00212 | 0.00424 |
| `population_zero` | 1 | 0.00123 | 0.00159 | 0.00047 | 0.00163 |
| `year_conflict` | 1 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

[Grouped chart](figures/shap/grouped_overall.png) · [Grouped CSV](shap_grouped_importance.csv) · [Verified ownership](shap_feature_map.csv)

## Which values point toward repair?

For the following comparisons we first sum the signed contributions of sibling columns within each waterpoint. This measures net direction. Each row is an observed category or age band. The final column counts the share with a positive net repair contribution.

| Predictor | Observed value | Rows | Functional | Repair | Non functional | Repair positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pump_age | (0.999, 5.0] | 71 | 0.421 | -0.203 | -0.199 | 0.0% |
| pump_age | (13.0, 25.0] | 59 | -0.132 | 0.085 | 0.132 | 96.6% |
| pump_age | (25.0, 51.0] | 62 | -0.314 | 0.012 | 0.363 | 53.2% |
| pump_age | (5.0, 13.0] | 59 | -0.035 | 0.048 | -0.098 | 79.7% |
| pump_age | unknown | 143 | -0.085 | 0.079 | -0.017 | 100.0% |
| region | arusha | 17 | 0.052 | 0.122 | -0.046 | 100.0% |
| region | iringa | 36 | 0.169 | -0.705 | -0.001 | 0.0% |
| region | kagera | 29 | -0.039 | 0.153 | 0.004 | 100.0% |
| region | kigoma | 22 | -0.050 | 0.168 | -0.009 | 100.0% |
| region | kilimanjaro | 28 | -0.015 | 0.153 | -0.035 | 100.0% |
| region | manyara | 15 | -0.025 | 0.153 | 0.003 | 100.0% |
| region | mbeya | 30 | -0.033 | 0.192 | -0.009 | 100.0% |
| region | morogoro | 28 | 0.031 | 0.212 | -0.033 | 100.0% |
| region | mwanza | 24 | -0.047 | 0.065 | -0.037 | 87.5% |
| region | pwani | 17 | -0.026 | -0.451 | 0.070 | 0.0% |
| region | ruvuma | 24 | -0.021 | 0.158 | 0.011 | 100.0% |
| region | shinyanga | 35 | -0.070 | 0.217 | -0.057 | 100.0% |
| region | tanga | 20 | 0.101 | -0.615 | -0.031 | 0.0% |
| extraction_type | afridev | 15 | 0.107 | -0.198 | 0.018 | 20.0% |
| extraction_type | gravity | 199 | 0.008 | 0.366 | -0.286 | 100.0% |
| extraction_type | india mark ii | 19 | 0.105 | -0.865 | 0.085 | 0.0% |
| extraction_type | mono | 15 | -0.056 | -0.101 | 0.163 | 13.3% |
| extraction_type | nira/tanira | 36 | 0.199 | -0.133 | -0.168 | 16.7% |
| extraction_type | other | 41 | -0.287 | -0.414 | 0.845 | 0.0% |
| extraction_type | submersible | 32 | 0.032 | -0.138 | 0.079 | 6.3% |
| extraction_type | swn 80 | 28 | 0.003 | -0.161 | 0.160 | 14.3% |
| water_quality | salty | 25 | 0.012 | -0.030 | -0.073 | 36.0% |
| water_quality | soft | 345 | -0.009 | 0.017 | -0.022 | 99.7% |
| water_quality | unknown | 15 | -0.206 | -0.460 | 1.524 | 0.0% |

In all 199 sampled gravity records the extraction group contributed positively toward repair. It contributed negatively for all 19 India Mark II records and all 41 “other” records. Region contributed negatively in all 36 Iringa and 20 Tanga examples. These findings describe learned associations. Equipment differences are plausible context for maintenance decisions, but the model does not diagnose faults.

Important cautions include the positive age contribution to repair for 143 unknown ages, which are median-filled, and the strong non-functional contribution for 15 records of unknown water quality. Missingness can reveal recording conditions. The age indicator and imputed age must be interpreted together. See [directional slices](shap_directions.csv).

## Dependence and summary plots

Beeswarms show one dot per waterpoint, positioned by the signed margin contribution. Color shows the transformed value. Binary red means the level is present, blue means absent. Zeros in the display are the pipeline values before missing-branch handling. Plot labels omit the branch prefix. Dependence panels use observed transformed inputs horizontally and contributions vertically. Vertical spread can arise from interactions. Amount and population use log(1+x), coordinates and ages include median fills, and survey years are discrete.

[pump_age](figures/shap/dependence_pump_age.png) · [amount_tsh](figures/shap/dependence_amount_tsh.png) · [population](figures/shap/dependence_population.png) · [gps_height](figures/shap/dependence_gps_height.png) · [recorded_year](figures/shap/dependence_recorded_year.png) · [longitude](figures/shap/dependence_longitude.png) · [latitude](figures/shap/dependence_latitude.png)

## Five local explanations

For each case type we select an observation near the median score for its reported class. To illustrate the cutoff, a changed decision is preferred for the missed repair. The examples are explanatory choices, not a random estimate of error rates. Probabilities are displayed in frozen output order.

| ID | Actual | Reported | Functional | Repair | Non functional | Argmax | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 | functional | functional | 0.78592 | 0.01368 | 0.20040 | functional | No |
| 46745 | non functional | non functional | 0.10419 | 0.00783 | 0.88797 | non functional | No |
| 17800 | functional needs repair | functional needs repair | 0.05551 | 0.90404 | 0.04045 | functional needs repair | No |
| 32595 | functional needs repair | functional | 0.40835 | 0.51127 | 0.08037 | functional needs repair | Yes |
| 21433 | functional | functional needs repair | 0.18729 | 0.73246 | 0.08025 | functional needs repair | No |

Read each waterfall from E[f(X)], the empirical background margin, to f(x), the row’s margin. Red arrows add, blue arrows subtract and remaining columns form a signed remainder. An indicator can contribute even when absent. The numbers below are signed raw-margin changes. A separate repair plot is provided when the reported class differs.

### 44 · functional → functional

The score for repair is well below the cutoff. The amount column supports the functional margin and Tanga is strong opposing evidence for repair.

[Reported-class waterfall](figures/shap/waterfall_44_functional.png) · [Repair waterfall](figures/shap/waterfall_44_repair.png)

**Positive for reported class**  
skewed__amount_tsh (+0.39806), categories__region_tanga (+0.17633), skewed__population (+0.17131), categories__waterpoint_type_other (+0.13671), categories__payment_type_per bucket (+0.07654)

**Negative for reported class**  
numeric__pump_age (-0.10385), numeric__gps_height (-0.09411), categories__waterpoint_type_hand pump (-0.04615), categories__management_vwc (-0.02999), categories__source_river (-0.02748)

### 46745 · non functional → non functional

The extraction “other” column supports the non-functional score despite opposing evidence from population.

[Reported-class waterfall](figures/shap/waterfall_46745_non_functional.png) · [Repair waterfall](figures/shap/waterfall_46745_repair.png)

**Positive for reported class**  
categories__extraction_type_other (+0.91905), numeric__gps_height (+0.22753), categories__extraction_type_gravity (+0.19334), categories__source_spring (+0.18294), categories__lga_kilombero (+0.16719)

**Negative for reported class**  
skewed__population (-0.32291), categories__scheme_management_vwc (-0.12178), categories__waterpoint_type_other (-0.04273), categories__scheme_management___missing__ (-0.02758), categories__waterpoint_type_hand pump (-0.02702)

### 17800 · functional needs repair → functional needs repair

Gravity strongly supports repair, and the repair score clears the threshold.

[Reported-class waterfall](figures/shap/waterfall_17800_repair.png)

**Positive for reported class**  
categories__extraction_type_gravity (+0.52568), flags__scheme_name_missing (+0.20104), categories__installer_government (+0.19532), categories__payment_type_never pay (+0.16013), numeric__latitude (+0.14361)

**Negative for reported class**  
categories__lga_infrequent_sklearn (-0.06954), numeric__recorded_year (-0.02149), categories__payment_type_annually (-0.00635), categories__lga_bariadi (-0.00353), categories__basin_ruvuma / southern coast (-0.00334)

### 32595 · functional needs repair → functional

Amount and latitude raise the repair margin. The model assigns the highest probability to repair, yet 0.51127 falls short of 0.60. Functional beats non functional among the two remaining scores.

[Reported-class waterfall](figures/shap/waterfall_32595_functional.png) · [Repair waterfall](figures/shap/waterfall_32595_repair.png)

**Positive for reported class**  
categories__waterpoint_type_other (+0.14603), categories__waterpoint_type_hand pump (+0.07804), categories__payment_type_annually (+0.06646), categories__extraction_type_other (+0.06084), categories__installer_unicef (+0.05824)

**Negative for reported class**  
skewed__population (-0.22708), numeric__pump_age (-0.15712), numeric__gps_height (-0.15624), skewed__amount_tsh (-0.09622), numeric__month_cos (-0.03866)

### 21433 · functional → functional needs repair

Gravity and longitude push the repair margin up for this false alert. Similar positive contributions also occur for a correct repair. They do not guarantee a true diagnosis.

[Reported-class waterfall](figures/shap/waterfall_21433_repair.png)

**Positive for reported class**  
categories__extraction_type_gravity (+0.47964), numeric__longitude (+0.32715), skewed__population (+0.25869), numeric__latitude (+0.14175), numeric__gps_height (+0.11121)

**Negative for reported class**  
categories__installer_norad (-0.10795), categories__lga_kasulu (-0.05955), skewed__amount_tsh (-0.05285), categories__basin_lake tanganyika (-0.04367), categories__funder_norad (-0.04253)

## Reproducibility and limits

Python 3.11.9 · shap 0.51.0 · numpy 2.4.6 · scipy 1.17.1 · scikit-learn 1.8.0 · xgboost 3.2.0 · pandas 3.0.3 · joblib 1.5.3 · matplotlib 3.10.9 · numba 0.68.1 · llvmlite 0.50.0

The recorded [array](shap_values.npz) contains sample IDs, column names, class margins, both reference values and the full contribution tensor. The notebook reruns two live examples by default and checks the full stored tensor. Use FULL_LIVE for all rows. See the [project README](../README.md) for regeneration commands.

Rankings can vary with background and validation sampling. TreeSHAP masking may mix mutually exclusive levels or correlated attributes into unrealistic combinations. The explanations concern inspection-time classification, not physical causes, future failure dates or the external threshold policy.
