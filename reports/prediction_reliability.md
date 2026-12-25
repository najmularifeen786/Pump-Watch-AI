# PumpWatch AI · Phase 6 · Prediction reliability

**The main operational trade-off is repair coverage.** Accepting only predictions with maximum probability at least 0.70 raises accuracy from 75.91% to 86.31% on the accepted subset. It sends 3,658 inspections to review, including 318 actual repairs. Automatic detections fall from 321 to 246. The ultimate outcome of deferred cases is unknown.

## Evidence and scope

These are inspection-time diagnoses on 8,910 validation waterpoints. Validation influenced the winning model, temperature and decision rule. All estimates here are descriptive and cannot establish performance on new populations. The analysis uses all validation rows, without sampling or classifier fitting. Phase 4 used seed 42. Run the commands in the [README](../README.md) before the [notebook](../notebooks/06_prediction_reliability.ipynb).

The frozen classifier takes 31 engineered predictors transformed to 382 CSR float32 columns. Probabilities follow functional, functional needs repair, non functional (0, 1, 2). Temperature 1 preserves the model output. The decision is repair when its score is at least 0.60 and otherwise the stronger alternative. This gate changes 495 argmax decisions. Accuracy counts correct final decisions. Calibration measures agreement between scores and frequencies. Operational confidence is a reason to accept or defer a decision. None guarantees a particular outcome.

**Access audit.** The held-out split remained closed. During the initial artifact inventory, a broad SHA-256 command read archived evaluation files as bytes. This violated the requested archive access restriction. Only digests were returned. No archived records were parsed or used in analysis, training, evaluation or policy design. Subsequent integrity checks named frozen files explicitly. The selected regression run blocked evaluation paths and the test CSV. The original source files were hashed for integrity.

## Probability quality

| Validation measure | Frozen | Experimental offsets |
|---|---:|---:|
| Log loss | 0.607172 | 0.542531 |
| Multiclass Brier | 0.357936 | 0.316000 |
| Top-label ECE | 0.015360 | 0.005833 |
| Functional Brier / ECE | 0.157925 / 0.089404 | 0.140792 / 0.018013 |
| Repair Brier / ECE | 0.075175 / 0.093206 | 0.052450 / 0.017333 |
| Non functional Brier / ECE | 0.124837 / 0.010074 | 0.122757 / 0.004423 |

Log loss averages the negative natural log of the true-class probability, clipped below at 1e-12. A few confident errors can dominate. Brier sums the three mean squared one-vs-rest errors, range 0–2. Class frequency affects each component. Both scores include discrimination as well as calibration.

ECE weights absolute bin gaps by record share. Ten equal-width intervals include their left endpoints and the final interval includes 1. Empty bins contribute zero. Top ECE compares maximum probability with argmax correctness before the gate. Class ECE compares each score with its own binary outcome. Top ECE can hide substantial class gaps. Results vary with binning and rare high-score bins can be noisy. See [bin counts](reliability_bins.csv) and [class diagrams](figures/reliability/02_classes.png).

### Why try a separate mapping?

Phase 4 fitted a shared temperature of 1.042889 on training out-of-fold (OOF) predictions. Validation log loss rose to 0.607375 while Brier fell slightly to 0.357706. We reused that result. Class weighting and the unequal class gaps motivate a limited check of relative class bias.

Phase 4 search fitted a fresh transformer and classifier inside each grouped training fold, storing predictions in the original held-back row positions. XGBoost.npy contains the selected profile 2 scores for 41,580 training rows. The analysis checks dimensions, probability validity, profile and ordered IDs in folds.csv. The array has no embedded IDs, so provenance also relies on the Phase 4 writer. The three folds informed profile selection and each fold model saw fewer rows than the frozen classifier.

We minimized training OOF log loss for q = softmax(log p + b) with functional fixed to zero for identifiability. The fitted offsets were [0, −1.397788, −0.273997]. The mapping reduces relative repair odds and improves all listed validation diagnostics. It remains a research candidate. It can change rankings and repair decisions, so it requires fresh prospective evidence and a separate decision-policy study. No mapped probabilities feed the classifier, review logic or exported record predictions.

## Uncertainty and review

| Frozen mean | All | Correct | Wrong |
|---|---:|---:|---:|
| Maximum probability | .7460 | .7790 | .6419 |
| Entropy in nats | .6029 | .5463 | .7812 |
| Top-two margin | .5546 | .6116 | .3747 |
| Score of final class | .7375 | .7732 | .6251 |

Entropy sums −p log p with zero terms defined as zero. Equal probabilities maximize it at log 3. Margin subtracts the runner-up score from the largest. Low margin indicates competition and high entropy indicates diffuse scores. These describe ambiguity in one output vector. They cannot separate uncertainty about parameters from noisy input data or overlapping labels and provide no Bayesian uncertainty intervals.

| Acceptance rule | Accepted | Coverage | Accuracy | Macro F1 | Automatically detected repairs / 648 |
|---|---:|---:|---:|---:|---:|
| All | 8,910 | 100% | .7591 | .6721 | 321 |
| Maximum ≥ .50 | 8,017 | 89.98% | .7805 | .6971 | 321 |
| Maximum ≥ .70 | 5,252 | 58.95% | .8631 | .7873 | 246 |
| Maximum ≥ .90 | 2,418 | 27.14% | .9500 | .9014 | 105 |
| Entropy ≤ .5493061443 | 3,641 | 40.86% | .9157 | .8572 | 170 |
| Margin ≥ .50 | 5,034 | 56.50% | .8709 | .7950 | 242 |
| No combined review flags | 4,717 | 52.94% | .8677 | .7774 | 173 |

[Full sweep](abstention_analysis.csv) includes 101 cutoffs per signal, accepted class recalls and risk (one minus selective accuracy). Compare rules at similar coverage. Undefined recalls and empty-set metrics are blank. Macro F1 gives each class equal weight and scores undefined class F1 as zero when the accepted set is nonempty. At .70, accepted recalls are 87.30%, 74.55%, 86.85%. Repair recall among accepted cases is 246/330 while detection among all repairs is 246/648 (37.96%). Higher selective accuracy can coexist with fewer automatic detections. There is no validated optimal cutoff.

## Input novelty and quality

Training-only checks operate before category pooling. Six numerical features (amount, population, elevation, longitude, latitude and age) use inclusive 0.5th–99.5th percentile bounds. The central 99% is an illustrative screen for tails. Calendar fields use observed extrema. Categorical fields and binary indicators use observed sets. Previously unseen region–district pairs flag geographic inconsistencies. Missing values in previously complete fields, unavailable coordinates and construction after recording warrant review. Expected missingness is listed separately. These checks use engineered data and cannot recover all original invalid entries.

The OOD score counts triggered checks. Any positive count flags a row. Correlated checks may fire together and the count has no probability or severity interpretation. The most frequent triggers were invalid coordinates (261), unfamiliar funders (167), installers (163), longitude (91) and latitude (82). Novel names may map to familiar pooled categories.

| Input group | Rows | Errors | Error rate | Functional | Repair | Non functional |
|---|---:|---:|---:|---:|---:|---:|
| Flagged | 831 (9.33%) | 229 | 27.56% | 421 | 117 | 293 |
| Unflagged | 8,079 | 1,917 | 23.73% | 4,418 | 531 | 3,130 |

602 flagged decisions were correct. Most errors escaped the screen. Differences in class mix could partly explain the gap. The detector can miss joint shifts, changing relationships and gradual changes within bounds. These flags request inspection and imply no safety judgment.

## Reusable output and next evidence

Call pumpwatch.reliability.training_reference() once and pass its result with the loaded bundle and a Phase 2 engineered frame to assess(bundle, frame, ref). Output follows input order. [Row-level evidence](reliability_predictions.csv) adds validation ID, actual label and error to the three scores, final prediction, repair gate, argmax, disagreement, uncertainty measures, abstention, OOD count, features, reasons, missing fields and review status. Review is the union of abstention, input flags and disagreement. At .70 disagreement is already covered by abstention. No scalar combines these signals.

Before adopting any policy, collect fresh inspections across regions and seasons, measure reviewer capacity and delay, quantify missed-repair costs, and evaluate class calibration and review rates by subgroup. Keep the experimental mapping separate until those checks support adoption.
