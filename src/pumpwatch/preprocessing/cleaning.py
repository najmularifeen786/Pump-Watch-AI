"""Read and validate the original snapshot. Cleaning here is strictly row-wise."""
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TARGET = "status_group"
LABELS = ["functional", "functional needs repair", "non functional"]
HASHES = {
    "Taarifa Main Dataset.csv": "b547ca3f5d4cbdab0eea594957e7673b4bb15ad57767c4609fc19d6db2601ef3",
    "Taarifa Status Dataset.csv": "fc6dda1196e04fb0b3ee870de47917375fba96246c1f151f73a1015f496e265f",
}


def check_sources():
    for file, expected in HASHES.items():
        if sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source differs from Phase 0 snapshot: {file}")


def load_data():
    check_sources()
    main, labels = (pd.read_csv(ROOT / f, dtype=str, keep_default_na=False) for f in HASHES)
    for frame in (main, labels):
        if len(frame) != 59400 or not frame.id.is_unique or frame.id.str.strip().eq("").any():
            raise ValueError("Expected 59,400 complete unique IDs in each file")
    data = main.merge(labels, on="id", how="outer", validate="one_to_one", indicator=True)
    if not data._merge.eq("both").all() or set(data[TARGET]) != set(LABELS):
        raise ValueError("Unmatched IDs or incorrect statuses")
    return data.drop(columns="_merge").reset_index(drop=True)


def clean(raw):
    frame = raw.copy()
    for col in frame.columns.difference(["id", TARGET]):
        text = frame[col].astype("string").str.strip()
        frame[col] = text.mask(text.isin(["", "None"]))
    for col in ["amount_tsh", "population", "gps_height", "longitude", "latitude",
                "construction_year", "num_private"]:
        values = pd.to_numeric(frame[col], errors="coerce").astype(float)
        frame[col] = values.where(np.isfinite(values))
    for col in ["population", "amount_tsh", "num_private"]:
        frame[col] = frame[col].where(frame[col] >= 0)

    lon, lat = frame.longitude, frame.latitude
    near_origin = lon.eq(0) & lat.abs().lt(1e-5)
    valid = lon.between(-180, 180) & lat.between(-90, 90) & ~near_origin
    frame.loc[~valid, ["longitude", "latitude"]] = np.nan
    date = pd.to_datetime(frame.date_recorded, format="%m/%d/%y", errors="coerce")
    frame["date_recorded"] = date
    year = frame.construction_year
    frame["year_conflict"] = year.gt(date.dt.year).astype(int)
    frame["construction_year"] = year.where(
        year.between(1000, 9999) & year.mod(1).eq(0) & frame.year_conflict.eq(0)
    )
    return frame
