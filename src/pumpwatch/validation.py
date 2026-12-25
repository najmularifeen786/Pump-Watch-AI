"""Validation-only comparisons. No access to any held-out records."""
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd

from .baselines import NAMES, FILES, REPAIR, evaluate
from .optimization import (OPT, REPORT, BOOST, family, free_memory, fit_candidate,
                           probabilities, read_split, FEATURES, TARGET, OUT, build_pipeline)
from .decisions import R, THRESHOLDS, decide, quality, rescale, temperature_fit

RF1, RR, RP = [REPAIR+"_"+key for key in ("f1","recall","precision")]
ORDER = ["macro_f1", RF1, RR, RP, "balanced_accuracy","false_alerts","missed","predict_s","bytes"]


def assess(y,p,threshold=None):
    result,cm = evaluate(y,decide(p,threshold))
    result.update(correct=int(cm[R,R]),missed=int(cm[R].sum()-cm[R,R]),
                  false_alerts=int(cm[:,R].sum()-cm[R,R]))
    return result,cm


def threshold_trials(y,p):
    base,_ = assess(y,p)
    rows = [dict(threshold="default",eligible=True,**base)]
    for threshold in THRESHOLDS:
        score,_ = assess(y,p,threshold)
        # Require simultaneous gains and at most 10% additional false alerts.
        allowed = (score["macro_f1"]>base["macro_f1"] and score[RF1]>base[RF1]
                   and score["false_alerts"]<=1.10*base["false_alerts"])
        rows.append(dict(threshold=threshold,eligible=bool(allowed),**score))
    best = max((r for r in rows if r["eligible"]),key=lambda r:tuple(r[k] for k in ORDER[:5]))
    return rows, None if best is rows[0] else best["threshold"]


def dense_oof(train, params):
    folds = pd.read_csv(OPT/"folds.csv",dtype={"id":str})
    assert folds.id.tolist()==train.id.tolist()
    out = np.zeros((len(train),3))
    for fold in range(3):
        a = folds.fold.ne(fold)
        pipe = build_pipeline("tree")
        x = pipe.fit_transform(train.loc[a,FEATURES]).astype("float32").toarray()
        z = pipe.transform(train.loc[~a,FEATURES]).astype("float32").toarray()
        model = fit_candidate(BOOST,params,x,train.loc[a,TARGET].to_numpy(dtype=str))
        out[~a] = probabilities(model,z)
    return out


def fit_pair(name,params,train_y,valid_y,matrices):
    rows, trained = [], {}
    memory = free_memory()
    needed = sum(np.prod(x.shape)*4 for x in matrices)
    if name==BOOST and memory < 6*needed:
        raise MemoryError("Insufficient headroom for matched dense experiment")
    for representation in (["csr","dense"] if name==BOOST else ["csr"]):
        x,z = matrices
        if name==BOOST:
            x,z = x.astype("float32"), z.astype("float32")
            if representation=="dense":
                x,z = x.toarray(),z.toarray()
        start = perf_counter()
        model = fit_candidate(name,params,x,train_y)
        fit_s = perf_counter()-start
        start = perf_counter()
        p = probabilities(model,z)
        predict_s = perf_counter()-start
        result,_ = assess(valid_y,p)
        rows.append(dict(representation=representation,available_bytes=memory,dense_bytes=needed,
                         fit_s=fit_s,predict_s=predict_s,**result))
        trained[representation]=(model,p)
        print(name,representation,result["macro_f1"],flush=True)
    best = max(rows,key=lambda r:tuple(r[k] for k in ORDER[:5]))
    if name==BOOST:
        pd.DataFrame(rows).to_csv(REPORT/"xgboost_pair.csv",index=False)
    return best,*trained[best["representation"]]


def compare():
    train,valid = read_split("train"),read_split("validation")
    assert train.id.is_unique and valid.id.is_unique and set(train.id).isdisjoint(valid.id)
    y,v = (frame[TARGET].to_numpy(dtype=str) for frame in (train,valid))
    matrices = {}
    for k in ["linear","tree"]:
        pipe = joblib.load(OUT/f"{k}.joblib")
        matrices[k] = tuple(pipe.transform(frame[FEATURES]).tocsr() for frame in [train,valid])
    results, calibration, trials, configs, matrices_out = [], [], [], {}, {}
    for name in NAMES:
        info = json.loads((OPT/(name+".json")).read_text())
        params = info["parameters"]
        best,model,p = fit_pair(name,params,y,v,matrices[family(name)])
        path = OPT/FILES[name]
        if path.exists():
            raise FileExistsError(path)
        if name==BOOST:
            model.save_model(path)
        else:
            joblib.dump(model,path,compress=2)
        rep = best["representation"]
        oof = dense_oof(train,params) if rep=="dense" else np.load(OPT/(name+".npy"))
        trial_t = temperature_fit(y,oof)
        calibrated = rescale(p,trial_t)
        initial, adjusted = quality(v,p),quality(v,calibrated)
        use = all(adjusted[k]<initial[k] for k in initial)
        temperature = trial_t if use else 1.
        calibration.append(dict(model=name,trial_temperature=trial_t,chosen_temperature=temperature,
                                **initial,**{"trial_"+k:val for k,val in adjusted.items()}))
        final_p = rescale(p,temperature)
        rows, threshold = threshold_trials(v,final_p)
        trials.extend(dict(model=name,**row) for row in rows)
        score,cm = assess(v,final_p,threshold)
        matrices_out[name] = cm.tolist()
        np.savez(OPT/(name+"_validation.npz"),original=p,trial=calibrated,chosen=final_p)
        results.append(dict(model=name,representation=rep,cv_f1=info["cv_f1"],
                            search_s=info["search_s"],fit_s=best["fit_s"],predict_s=best["predict_s"],
                            bytes=path.stat().st_size,**score))
        configs[name]=dict(**info,temperature=temperature,threshold=threshold,representation=rep,
                           pipeline=family(name),file=path.name)
        del model
    pd.DataFrame(results).to_csv(REPORT/"optimization_metrics.csv",index=False)
    pd.DataFrame(calibration).to_csv(REPORT/"calibration.csv",index=False)
    pd.DataFrame(trials).to_csv(REPORT/"thresholds.csv",index=False)
    (OPT/"config.json").write_text(json.dumps(configs,indent=2))
    (OPT/"confusion.json").write_text(json.dumps(matrices_out,indent=2))


def ranking():
    df = pd.read_csv(REPORT/"optimization_metrics.csv").set_index("model")
    return df.sort_values(ORDER,ascending=[False]*5+[True]*4)


if __name__=="__main__":
    compare()
