"""Reserve intact repeat groups, then fill exact stratified quotas from singletons."""
import numpy as np
import pandas as pd

from .cleaning import LABELS, TARGET
from .feature_engineering import FEATURES

SEED = 42
PARTS = ["train", "validation", "test"]
# Group conservatively even when sparse location/provider categories differ.
KEYS = [c for c in FEATURES if c not in {"funder", "installer", "ward", "lga"}]


def partition(frame):
    rng = np.random.default_rng(SEED)
    groups = frame.groupby(KEYS, dropna=False, sort=False).ngroup()
    repeated = groups.duplicated(keep=False)
    result = pd.Series(index=frame.index, dtype="string", name="partition")
    for key, block in frame[repeated].groupby(groups[repeated], sort=False):
        result.loc[block.index] = rng.choice(PARTS, p=[.70, .15, .15])

    # Largest remainders reconcile rounding across classes at each boundary.
    totals = frame[TARGET].value_counts().reindex(LABELS).to_numpy()
    boundaries = []
    for fraction in (.70, .85):
        exact = totals * fraction
        quotas = np.floor(exact).astype(int)
        extra = round(len(frame)*fraction) - quotas.sum()
        quotas[np.argsort(-(exact-quotas), kind="stable")[:extra]] += 1
        boundaries.append(quotas)
    for label, a, b in zip(LABELS, *boundaries):
        mask = frame[TARGET].eq(label)
        n = int(mask.sum())
        desired = np.array([a, b-a, n-b])
        used = result[mask].value_counts().reindex(PARTS, fill_value=0).to_numpy(dtype=int)
        if (used > desired).any():
            raise ValueError(f"Groups exceed quota for {label}: {used} vs {desired}")
        single = rng.permutation(frame.index[mask & ~repeated])
        result.loc[single] = np.repeat(PARTS, desired-used)
    if result.isna().any() or result.groupby(groups).nunique().max() != 1:
        raise ValueError("Incomplete allocation or group overlap")
    return result, groups
