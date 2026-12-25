"""Deterministic definitions shared by every candidate."""
import numpy as np

CONTINUOUS = ["amount_tsh", "population", "gps_height", "longitude", "latitude",
              "pump_age", "recorded_year", "month_sin", "month_cos"]
FLAGS = ["year_conflict", "age_unknown", "coordinates_valid", "scheme_name_missing",
         "population_zero", "gps_height_zero", "amount_zero"]
CATEGORICAL = ["funder", "installer", "basin", "region", "lga", "ward",
               "public_meeting", "scheme_management", "permit", "extraction_type",
               "management", "payment_type", "water_quality", "source", "waterpoint_type"]
FEATURES = CONTINUOUS + FLAGS + CATEGORICAL


def engineer(cleaned):
    frame = cleaned.copy()
    date = frame.date_recorded.dt
    frame["recorded_year"] = date.year
    frame["recorded_month"] = date.month
    angle = 2 * np.pi * (date.month - 1) / 12
    frame["month_sin"], frame["month_cos"] = np.sin(angle), np.cos(angle)
    frame["pump_age"] = (date.year - frame.construction_year).clip(lower=0)
    frame["age_unknown"] = frame.pump_age.isna().astype(int)
    frame["coordinates_valid"] = frame.longitude.notna().astype(int)
    frame["scheme_name_missing"] = frame.scheme_name.isna().astype(int)
    for field, flag in [("amount_tsh", "amount_zero"), ("population", "population_zero"),
                        ("gps_height", "gps_height_zero")]:
        frame[flag] = frame[field].eq(0).astype(int)
    for col in CATEGORICAL:
        frame[col] = frame[col].str.casefold()
    return frame
