# Phase 2 | Predictor decisions

The task is to classify status at observation time from other available attributes. The two CSVs contain no failure horizon, separate measurement timestamps or evidence of collection order. These choices apply to all five candidates. They do not establish feature importance.

## Water quantity and leakage

| Reported quantity | Functional | Needs repair | Non functional | Non functional share |
| --- | ---: | ---: | ---: | ---: |
| Dry | 157 | 37 | 6,052 | 96.89% |
| Enough | 21,648 | 2,400 | 9,138 | 27.54% |
| Insufficient | 7,916 | 1,450 | 5,763 | 38.09% |
| Seasonal | 2,325 | 416 | 1,309 | 32.32% |
| Unknown | 213 | 14 | 562 | 71.23% |

Dry status is highly informative but does not uniquely determine the label. A prior independent supply assessment could carry useful context. A reading taken while testing whether the pump works could instead reveal the answer. The files cannot distinguish these scenarios. Including it would require the same measurement at inference and could overstate performance for earlier use. Excluding both quantity and its exact copy sacrifices this information and avoids relying on it. No accuracy comparison has been run.

Water quality, payment and management fields are assumed available for **inspection-time classification**. Unknown quality in particular may reflect an inability to draw water. Check their provenance before using the pipeline in an earlier workflow. Prior EDA covered all labels. The held-out partition is reserved for evaluation, but it is not a new external survey.

## Retained or converted inputs

| Original field(s) | Use |
| --- | --- |
| amount_tsh, population | Keep zeros, add zero flags and apply log1p to reduce long right tails. Negative inputs become missing. |
| gps_height | Keep finite elevations including negative values. Separate zero flag because the large spike may represent missing readings. |
| longitude, latitude | Keep usable pairs and a validity flag. Median placeholders for invalid pairs do not represent physical locations. |
| date_recorded | Replace the raw date string with year and cyclic month sine/cosine so December and January are adjacent. Month number remains in the audit data. |
| construction_year | Replace with calendar-year age, age-unknown and year-conflict flags. Age and recording year already imply a known construction year. |
| funder, installer, ward | Keep frequent provider and local context, pooling rare levels. |
| basin, region, lga | Keep regional and administrative context as categories. |
| public_meeting, permit, scheme_management, management | Keep governance fields. Missing responses remain distinct from false. |
| extraction_type, waterpoint_type, source | Keep detailed equipment and supply classifications. |
| water_quality, payment_type | Keep observed quality and payment context subject to the timing limitation above. |
| scheme_name | Keep only a missing flag. Missingness is common and associated with status in EDA. Names are sparse and may identify specific schemes. |

## Fields excluded from predictors

| Field(s) | Reason |
| --- | --- |
| id, status_group | Traceability key and original outcome respectively. Neither enters a transformer. |
| quantity, quantity_group | Measurement timing is unresolved. The two fields match exactly. |
| recorded_by | One value across all rows. |
| num_private | Zero on 58,643 rows, with extreme positive values up to 1,776 and unclear operational meaning. Defer until defined. |
| wpt_name | Site-like name with 32,928 singleton values and high memorization risk. |
| subvillage | 19,287 distinct strings, many singletons and names reused across places. Retain ward, lga and location instead. |
| region_code, district_code | Codes have no numeric distance meaning. Region codes are inconsistent with names and district numbers lack standalone context. Keep named administrative areas. |
| payment | Maps one-to-one to payment_type. |
| extraction_type_group, extraction_type_class | Coarser mappings of extraction_type. |
| management_group | Coarser mapping of management. |
| quality_group | Coarser mapping of water_quality. |
| source_type, source_class | Coarser mappings of source. |
| waterpoint_type_group | Coarser mapping of waterpoint_type. |

## Cardinality audit

Counts below use the original spelling and the Phase 1 missing-value convention. These descriptive counts do not determine the fitted vocabulary.

| Field | Distinct | Occurring once |
| --- | ---: | ---: |
| wpt_name | 37,399 | 32,928 |
| subvillage | 19,287 | 9,424 |
| scheme_name | 2,695 | 712 |
| installer | 2,145 | 1,098 |
| funder | 1,896 | 974 |
| ward | 2,092 | 30 |

The fixed cap of 64 output levels per categorical field limits memory and identity-like distinctions. Categories seen fewer than ten times in training are pooled, and the cap can pool additional levels. This trades local detail for bounded width. Neither threshold was tuned. See the [data quality report](data_quality.md) for the resulting dimensions.
