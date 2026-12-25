"""Paired, training-only cross-validation of predeclared baseline variants."""
import ctypes
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from .baselines import NAMES, LABELS, PARAMS, FILES, candidates, encode
from .preprocessing.prepare import ROOT, FEATURES, TARGET, OUT, read_split
from .preprocessing.partition import SEED, KEYS
from .preprocessing.pipeline import build_pipeline

OPT = ROOT / "models/optimized"
REPORT = ROOT / "reports"
BOOST = NAMES[-1]
# Each tuple is a complete profile, not a Cartesian product.
PROFILES = {
    NAMES[0]: [dict(C=c, solver="lbfgs", max_iter=2000) for c in (.08, .5, 4)],
    NAMES[1]: [dict(max_depth=d, min_samples_split=s, min_samples_leaf=l, criterion=g)
               for d,s,l,g in [(14,16,6,"entropy"),(24,6,2,"gini"),(None,2,1,"entropy")]],
    BOOST: [dict(n_estimators=n, learning_rate=r, max_depth=d, min_child_weight=w,
                 subsample=s, colsample_bytree=b, reg_alpha=a, reg_lambda=l)
            for n,r,d,w,s,b,a,l in [(180,.10,6,3,.85,.8,.1,2),
                                    (240,.08,9,1,.9,.9,0,1),
                                    (260,.07,12,2,.85,.75,.2,1.5)]]
}
for name in NAMES[2:4]:
    PROFILES[name] = [dict(n_estimators=n, max_depth=d, min_samples_split=s,
                           min_samples_leaf=l, max_features=f, class_weight=c)
                         for n,d,s,l,f,c in [
                             (48,24,6,2,"log2","balanced"),
                             (72,None,2,1,"sqrt","balanced"),
                             (64,38,4,1,"sqrt","balanced_subsample" if name==NAMES[2] else "balanced")]]


def family(name):
    return "linear" if name == NAMES[0] else "tree"


def free_memory():
    # Windows GlobalMemoryStatusEx reports available physical bytes.
    class Status(ctypes.Structure):
        _fields_ = [("length",ctypes.c_uint32),("load",ctypes.c_uint32)] + [
            (k, ctypes.c_uint64) for k in ("total","available","page","freepage","virtual","vfree","ext")]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot check available RAM")
    return status.available


def folds(train):
    groups = train.groupby(KEYS, sort=False, dropna=False).ngroup()
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    pairs = list(cv.split(train, train[TARGET], groups))
    for a,b in pairs:
        assert set(groups.iloc[a]).isdisjoint(groups.iloc[b])
        assert set(train[TARGET].iloc[b]) == set(LABELS)
    return pairs


def fit_candidate(name, profile, x, labels):
    model = candidates()[name].set_params(**profile)
    if name == BOOST:
        weights = compute_sample_weight("balanced", labels)
        model.fit(x, encode(labels), sample_weight=weights)
    else:
        model.fit(x, labels)
    return model


def probabilities(model, x):
    # Reorder predict_proba columns into the Phase 2 label order.
    classes = list(model.classes_)
    order = LABELS if isinstance(classes[0], str) else list(range(len(LABELS)))
    return model.predict_proba(x)[:, [classes.index(k) for k in order]].astype(float)


def search(name, train, pairs):
    start = perf_counter()
    results = []
    oof = np.full((len(PROFILES[name]),len(train),3), np.nan)
    labels = train[TARGET].to_numpy(dtype=str)
    for fold,(a,b) in enumerate(pairs):
        # Reuse a fold's transformer across settings, never across folds.
        pipe = build_pipeline(family(name))
        x = pipe.fit_transform(train.iloc[a][FEATURES])
        z = pipe.transform(train.iloc[b][FEATURES])
        for j, profile in enumerate(PROFILES[name]):
            t = perf_counter()
            model = fit_candidate(name, profile, x, labels[a])
            p = probabilities(model,z)
            oof[j,b] = p
            score = f1_score(labels[b], np.asarray(LABELS)[p.argmax(axis=1)], average="macro")
            results.append(dict(model=name, fold=fold, profile=j, macro_f1=score,
                                fit_score_s=perf_counter()-t, fit_rows=len(a), score_rows=len(b)))
            print(name,fold,j,round(score,5),flush=True)
            del model
    assert np.isfinite(oof).all()
    table = pd.DataFrame(results)
    means = table.groupby("profile").macro_f1.mean()
    winner = int(means.idxmax())
    summary = {"profile":winner,"cv_f1":means.max(),"search_s":perf_counter()-start,
               "parameters":{**PARAMS[name], **PROFILES[name][winner]}}
    return table, summary, oof[winner]


def run_searches():
    train = read_split("train")
    assert len(train)==41580 and train.id.is_unique
    OPT.mkdir(exist_ok=False)
    pairs = folds(train)
    fold_ids = np.empty(len(train), dtype=int)
    for k,(_,b) in enumerate(pairs):
        fold_ids[b] = k
    pd.DataFrame({"id":train.id,"fold":fold_ids}).to_csv(OPT/"folds.csv",index=False)
    (OPT/"profiles.json").write_text(json.dumps(PROFILES,indent=2))
    for name in NAMES:
        table, summary, oof = search(name,train,pairs)
        table.to_csv(OPT/(name+".csv"),index=False)
        np.save(OPT/(name+".npy"),oof)
        (OPT/(name+".json")).write_text(json.dumps(summary,indent=2))
        print(summary,flush=True)


if __name__ == "__main__":
    run_searches()
