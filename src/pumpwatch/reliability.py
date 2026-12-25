"""Diagnostics on Phase 2 engineered frames. Never fit or change the classifier."""
import numpy as np
import pandas as pd
from scipy.special import entr
from .inference import LABELS, transform, predict_matrix
from .preprocessing.feature_engineering import CONTINUOUS, FLAGS, CATEGORICAL, FEATURES
from .preprocessing.prepare import read_split

PAIR = ["region", "lga"]
TAILS = ["amount_tsh", "population", "gps_height", "longitude", "latitude", "pump_age"]


def probabilities(p):
    p = np.asarray(p, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or
            not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or
            not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Expected finite three-class probabilities summing to one")
    return p


def uncertainty(p):
    p = probabilities(p)
    ordered = np.sort(p, axis=1)
    return pd.DataFrame(dict(confidence=ordered[:, -1], entropy=entr(p).sum(1),
                             margin=ordered[:, -1] - ordered[:, -2],
                             argmax_label=np.asarray(LABELS)[p.argmax(1)]))


def training_reference():
    """Only the training partition can supply the reference. No labels used."""
    train = read_split("train")[FEATURES]
    bounds = {}
    for col in CONTINUOUS:
        q = [.005, .995] if col in TAILS else [0, 1]
        bounds[col] = tuple(train[col].quantile(q))
    levels = {c: set(train[c].dropna()) for c in CATEGORICAL + FLAGS}
    pairs = set(train[PAIR].dropna().itertuples(index=False, name=None))
    return dict(bounds=bounds, levels=levels, pairs=pairs,
                nullable=set(train.columns[train.isna().any()]), n=len(train))


def detect(frame, ref):
    x = frame[FEATURES].reset_index(drop=True)
    events = [[] for _ in range(len(x))]

    def mark(mask, field, reason):
        for i in np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool)):
            events[i].append((field, reason))

    for c in FEATURES:
        if c not in ref["nullable"]:
            mark(x[c].isna(), c, "missing, complete in training")
    for c, (lo, hi) in ref["bounds"].items():
        mark(x[c].lt(lo) | x[c].gt(hi), c, f"outside [{lo:.7g}, {hi:.7g}]")
    for c, levels in ref["levels"].items():
        mark(x[c].notna() & ~x[c].isin(levels), c, "unseen value")
    # Common missing ages are documented separately. Invalid geography merits review.
    mark(x.coordinates_valid.eq(0) | x[["longitude", "latitude"]].isna().any(axis=1),
         "coordinates_valid", "invalid or absent coordinates")
    mark(x.year_conflict.eq(1), "year_conflict", "construction after recording")
    pairs = pd.MultiIndex.from_frame(x[PAIR])
    mark(x[PAIR].notna().all(axis=1) & ~pairs.isin(list(ref["pairs"])),
         "region+lga", "unseen geographic pair")
    count = np.array([len(row) for row in events])
    return pd.DataFrame(dict(ood_score=count, ood_flag=count > 0,
        ood_features=["|".join(k for k, _ in row) for row in events],
        ood_reasons=[" | ".join(f"{k}: {v}" for k, v in row) for row in events],
        missing_fields=x.isna().apply(lambda row: "|".join(row.index[row]), axis=1)))


def assess(bundle, frame, ref, cutoff=.70):
    """Illustrative maximum-probability policy. Output rows follow input order."""
    if not 0 <= cutoff <= 1:
        raise ValueError("Invalid cutoff")
    predictions = predict_matrix(bundle, transform(bundle, frame))
    p = predictions[LABELS].to_numpy()
    out = pd.concat([predictions, uncertainty(p), detect(frame, ref)], axis=1)
    out["repair_pass"] = p[:, 1] >= bundle[0]["threshold"]
    out["decision_probability"] = [row[LABELS.index(label)]
                                   for row, label in zip(p, out.prediction)]
    out["override"] = out.argmax_label.ne(out.prediction)
    out["confidence_cutoff"] = cutoff
    out["abstain"] = out.confidence.lt(cutoff)
    out["review"] = out.abstain | out.ood_flag | out.override
    return out
