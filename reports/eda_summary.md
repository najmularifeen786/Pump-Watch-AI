# PumpWatch AI | Phase 1 findings

The [executed notebook](../notebooks/01_dataset_understanding_and_eda.ipynb) compares observed conditions across 59,400 waterpoints. The strongest contrast is water availability. Among dry points, 96.89% were non-functional. Before using quantity for prediction, check whether it is available independently of the condition assessment.

## Coverage and class balance

The 59,400 × 40 input file and 59,400 × 2 label file joined one-to-one on unique, complete IDs. The outer join found zero unmatched records. The 41 columns include the audit ID, status and 39 possible inputs (nine numeric including codes, 29 categorical and one date). Both original file hashes remained unchanged.

| Recorded condition | Records | Share |
| --- | ---: | ---: |
| functional | 32,259 | 54.31% |
| functional needs repair | 4,317 | 7.27% |
| non functional | 22,824 | 38.42% |

## Reading the ten figures

Condition percentages use each group's own record count. Small groups can show extreme rates by chance. These comparisons describe the survey and cannot establish causes or forecast failure dates.

| Figure | What stands out |
| --- | --- |
| [1. Status](figures/eda/01_status.png) | Only about one in fourteen records needs repair while functional. Assess repair precision and recall separately in future experiments. |
| [2. Missing values](figures/eda/02_missing.png) | Scheme name is missing in 48.50%. The non-functional share is 41.22% when missing versus 35.79% when present. |
| [3. Construction year](figures/eda/03_construction_year.png) | 38,691 positive years peak in 2010 with 2,645 records. Another 20,709 report zero. |
| [4. Construction cohorts](figures/eda/04_cohort_status.png) | Non-functional shares decline across successive dated cohorts from 63.20% in the 1960s (538) to 22.22% in 2010–13 (5,161). Zero years have 40.39% non-functional and 8.64% needing repair. |
| [5. Extraction](figures/eda/05_extraction.png) | Mono has 57.73% non-functional versus 25.66% for nira/tanira. Gravity has 10.09% needing repair. |
| [6. Waterpoint type](figures/eda/06_waterpoint.png) | Multiple communal standpipes have a higher repair share than single communal standpipes (10.62% versus 7.92%). |
| [7. Quantity](figures/eda/07_quantity.png) | Dry and enough differ by 69.35 percentage points in non-functional share. Seasonal supply has 10.27% needing repair. |
| [8. Region](figures/eda/08_region.png) | Lindi has 64.23% non-functional versus 19.46% in Iringa. Kigoma has 21.41% needing repair. |
| [9. Locations](figures/eda/09_locations.png) | 57,588 points are plotted. The other 1,812 share (0, −0.00000002) in Mwanza and Shinyanga. They account for 386 repair cases. |
| [10. Numeric distributions](figures/eda/10_numeric.png) | Amount and population are strongly right-skewed. Their medians are 0 and 25 while their maxima reach 350,000 and 30,500. |

## Checks before preprocessing

- **Repeated attributes.** There are no duplicate full rows. Exact comparisons of 39 raw fields found 33 pairs and two triples. All 72 report zero construction year and 70 have unusable coordinates. Separate outlets may share descriptions. Two Kagera entries share a measured location. IDs 58343 and 498 disagree on status. Verify site identity if possible and check potential overlap across future partitions. Keep every row for now.
- **Missing information.** There are 46,094 blanks and 649 literal None values across eight fields. Together they affect 32,229 rows under pandas defaults. Labels are complete. The near-origin pairs pass global coordinate bounds but fall far outside the other observations. Their repair rate is 21.30% versus 6.83% among plotted sites. Preserve this distinction.
- **Dates and zeros.** Nine construction years exceed the observation year. All nine are surveys dated 2004. Review those dates before deriving age. Geography, technology and survey timing may explain part of the cohort gradient. Investigate 41,639 zero amounts, 21,381 zero populations, 20,438 zero heights and 1,496 negative heights individually by field.
- **Overlapping fields.** Quantity and quantity group match exactly. Payment and payment type correspond one-to-one. Extraction, waterpoint, source, quality and management have coarser groupings. Region codes do not map uniquely to names. The recorder is constant and 58,643 private counts are zero.
- **Sparse categories.** Waterpoint name has 37,399 distinct observed values, including 32,928 singletons. Subvillage, scheme name, installer, ward and funder also exceed 1,000 categories. Review potential memorization and unseen categories before choosing any transformation.
- **Other associations.** Water boards show 73.99% functional versus 50.42% for vwc. Monthly payments and river sources have repair shares of 11.17% and 12.70%. Unknown water quality has 84.06% non-functional. Confirm when these attributes are collected.

All analysis used the original labels. No processed data, feature selection, training or split was produced. Phase 2 awaits approval.
