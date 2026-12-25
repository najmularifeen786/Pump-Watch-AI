"""Build local artifacts with python -m pumpwatch.preprocessing.prepare."""
import json
import joblib
import numpy as np
import pandas as pd

from .cleaning import ROOT, TARGET, LABELS, HASHES, load_data, check_sources, clean
from .feature_engineering import FEATURES, CATEGORICAL, CONTINUOUS, FLAGS, engineer
from .partition import PARTS, SEED, KEYS, partition
from .pipeline import build_pipeline, LOG, MIN_COUNT, LIMIT

OUT = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"


def read_split(part):
    if part not in PARTS:
        raise ValueError(part)
    return pd.read_csv(SPLITS / f"{part}.csv", dtype={k: "string" for k in CATEGORICAL + ["id"]},
                       keep_default_na=False, na_values=[""], float_precision="round_trip")


def main():
    raw = load_data()
    data = engineer(clean(raw))
    parts, groups = partition(data)
    exact = raw.groupby(raw.columns.difference(["id", TARGET]).tolist(), sort=False).ngroup()
    if parts.groupby(exact).nunique().max() != 1:
        raise ValueError("Original repeats cross partitions")
    for key in [exact, groups]:
        repeated = key.duplicated(False)
        print("Repeated groups / rows:", key[repeated].nunique(), repeated.sum())
    print(pd.crosstab(parts, data[TARGET]).loc[PARTS, LABELS])
    print(pd.crosstab(raw.quantity, raw[TARGET]))
    print("Age, coordinates missing:", data[["pump_age", "longitude"]].isna().sum())
    print("Age range", data.pump_age.min(), data.pump_age.max())
    print("Training skewness", data.loc[parts=="train", LOG].skew(),
          np.log1p(data.loc[parts=="train", LOG]).skew())
    for field in ["wpt_name", "subvillage", "scheme_name", "installer", "funder", "ward"]:
        counts = raw[field].replace(["", "None"], np.nan).value_counts()
        print(field, len(counts), "singletons", counts.eq(1).sum())

    OUT.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT / "cleaned.csv", index=False)
    for part in PARTS:
        data.loc[parts.eq(part), ["id", *FEATURES, TARGET]].to_csv(
            SPLITS / f"{part}.csv", index=False)
    config = dict(seed=SEED, proportions=[.70,.15,.15], group_keys=KEYS, partitions=PARTS,
                  source_sha256=HASHES, continuous=CONTINUOUS, flags=FLAGS, categories=CATEGORICAL,
                  target=TARGET, labels=LABELS, log1p=LOG, imputation="training median",
                  missing_category="__missing__", min_frequency=MIN_COUNT, max_categories=LIMIT,
                  handle_unknown="infrequent_if_exist", scale_continuous=["linear"],
                  families={"linear":["Logistic Regression"], "tree":["Decision Tree",
                            "Random Forest", "Extra Trees", "XGBoost"]})
    train = read_split("train")[FEATURES]
    for kind in config["families"]:
        transformer = build_pipeline(kind).fit(train)
        names = transformer.get_feature_names_out().tolist()
        if kind == "linear":
            config["output_names"] = names
        elif names != config["output_names"]:
            raise ValueError("Feature mismatch between pipelines")
        for part in PARTS:
            matrix = transformer.transform(read_split(part)[FEATURES])
            if not np.isfinite(matrix.data).all() or matrix.shape[1] != len(names):
                raise ValueError(f"Invalid output for {kind} {part}")
            print(kind, part, matrix.shape)
        joblib.dump(transformer, OUT / f"{kind}.joblib")
    (OUT / "preprocessing.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    check_sources()


if __name__ == "__main__":
    main()
