# Phase 2 | Data quality and partition audit

Both Phase 0 SHA-256 fingerprints matched before and after preparation. The one-to-one outer join matched 59,400 unique IDs from each file with no unmatched IDs. All records and all three original labels were retained. The [predictor decisions](feature_decisions.md) explain each input and exclusion.

## Fixed partitions

| Partition | Total | Functional | Functional needs repair | Non functional |
| --- | ---: | ---: | ---: | ---: |
| Training | 41,580 | 22,581 (54.31%) | 3,022 (7.27%) | 15,977 (38.42%) |
| Validation | 8,910 | 4,839 (54.31%) | 648 (7.27%) | 3,423 (38.42%) |
| Held-out test | 8,910 | 4,839 (54.31%) | 647 (7.26%) | 3,424 (38.43%) |

Seed 42 controls the assignment. The 35 exact raw groups comprise 33 pairs and two triples. The conflict between IDs 498 and 58343 stays intact in training. Comparison on deterministic predictor values ignores four potentially pooled categories (ward, lga, installer and funder) to reduce overlap after encoding. This broader rule grouped 1,592 records in 237 repeated groups, including the original repeats. It can keep distinct sites together and cannot establish true physical identity.

Each repeated group was allocated whole with probabilities 70%, 15%, 15%. Within each class, shuffled singleton records filled the remaining quotas. Largest remainders at cumulative 70% and 85% boundaries reconcile fractional counts. Allocation stops if groups exceed a quota. Every class count is within one row of its proportional target. Tests found no shared IDs, raw repeat groups, broader groups or identical transformed rows between partitions. This does not guarantee separation of nearby sites or locations over time.

Use validation for model selection. Keep test data for the final common evaluation only. Phase 2 touched test data for allocation and structural checks, never to fit preprocessing or estimate predictive performance.

## Cleaning and transformations

- The audit CSV retains all source columns with cleaned values. The split CSVs hold the ID, 31 logical predictors and original status. Missing values remain visible until transformation to avoid embedding fitted statistics in the source tables.
- There were 46,094 blanks and 649 literal None entries. After whitespace cleanup, missing categorical predictors use a dedicated token. Scheme name has 28,810 missing values. Its missing flag remains. No raw numeric fields were blank.
- All dates parsed in month/day/two-digit-year order. Zero construction years (20,709) and years after recording (9) leave 20,718 unknown ages. The nine conflicts carry a separate flag. The 38,682 observed ages range from 0 to 53 calendar years.
- The 1,812 pairs at longitude zero and latitude −0.00000002 are unavailable. The screen also checks nulls and global bounds. Remaining coordinates are plausible under that screen, without exact country boundary verification.
- Keep all 41,639 zero amounts, 21,381 zero populations, 20,438 zero heights and 1,496 negative heights. Their semantics cannot be resolved from the CSVs. Preserve finite positive extremes. Training skewness falls from 62.17 to 1.35 for amount and from 13.95 to 0.15 for population after log1p. This is a distributional change only.
- Training medians fill continuous gaps. Only the logistic regression pipeline standardizes continuous values. Both families preserve seven binary flags. Categories are trimmed and case-normalized. Unseen levels use the infrequent bucket where present and otherwise produce an all-zero block for that field. No target encoding or resampling is used.
- Both training-fitted transformers return 382 sparse numeric columns in the same order. All six partition transformations produced finite values. For any new cross-validation fold, fit a fresh transformer on that fold's training rows.

No classifier was fitted. Candidate compatibility is based on a common numeric sparse interface. Actual model fitting, including any XGBoost target mapping, remains for an approved later phase.
