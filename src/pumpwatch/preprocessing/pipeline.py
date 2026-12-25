"""Fit only on the training frame, or on the fitting fold during cross-validation."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .feature_engineering import CONTINUOUS, CATEGORICAL, FLAGS

LOG = ["amount_tsh", "population"]
LIMIT = 64
MIN_COUNT = 10


def numeric(scale, log=False):
    steps = [("median", SimpleImputer(strategy="median", keep_empty_features=True))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def normalize_categories(frame):
    return frame.astype("string").apply(
        lambda col: col.str.strip().str.casefold().replace("", pd.NA)
    ).fillna("__missing__").astype(object)


def build_pipeline(kind):
    if kind not in ("linear", "tree"):
        raise ValueError("Choose linear or tree")
    scale = kind == "linear"
    categories = Pipeline([
        ("normalize", FunctionTransformer(normalize_categories, feature_names_out="one-to-one")),
        ("encode", OneHotEncoder(min_frequency=MIN_COUNT, max_categories=LIMIT,
                                handle_unknown="infrequent_if_exist", sparse_output=True))
    ])
    return ColumnTransformer([
        ("skewed", numeric(scale, log=True), LOG),
        ("numeric", numeric(scale), [key for key in CONTINUOUS if key not in LOG]),
        ("flags", "passthrough", FLAGS),
        ("categories", categories, CATEGORICAL)
    ], remainder="drop", sparse_threshold=1.0)
