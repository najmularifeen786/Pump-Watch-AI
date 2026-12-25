"""Separate validation-only freeze and single-use held-out evaluation commands."""
import json
from datetime import datetime,timezone
from importlib.metadata import version
import platform
import shutil
import io
import hashlib
from time import perf_counter
import numpy as np
import pandas as pd
from .baselines import CODES, LABELS, evaluate, NAMES, load_candidate
from .preprocessing.prepare import OUT, SPLITS, FEATURES, TARGET, read_split, CATEGORICAL
from .optimization import OPT, REPORT, probabilities
from .validation import ranking, ORDER
from .decisions import R, rescale
from .inference import FINAL, load_bundle, predict_matrix, predict_raw, transform, digest

# Prior Phase 2 fingerprint, recorded before model optimization.
EXPECTED = "2c760c11388746901fd7ec64af746c7fb55608ba34a97fc445a5827dce48f7b4"


def freeze():
    leader = ranking().index[0]
    choices = json.loads((OPT/"config.json").read_text())
    valid = read_split("validation")
    import joblib
    for n in NAMES:
        c = choices[n]
        model = load_candidate(OPT,n)
        pipe = joblib.load(OUT/(c["pipeline"]+".joblib"))
        x = transform(({"model":n,**c},pipe,model),valid)
        p = rescale(probabilities(model,x),c["temperature"])
        np.testing.assert_allclose(p,np.load(OPT/(n+"_validation.npz"))["chosen"],atol=1e-7)
    chosen = choices[leader]
    FINAL.mkdir(exist_ok=False)
    shutil.copyfile(OPT/chosen["file"],FINAL/chosen["file"])
    shutil.copyfile(OUT/(chosen["pipeline"]+".joblib"),FINAL/"preprocessor.joblib")
    manifest = dict(model=leader,**chosen,labels=CODES,features=FEATURES,ranking=ORDER,
                    fitted_rows=41580,seed=42,python=platform.python_version(),
                    calibration="OOF temperature scaling; 1 means identity",
                    decision="null means argmax, otherwise repair if p >= threshold else best other",
                    frozen_utc=datetime.now(timezone.utc).isoformat(),
                    validation_sha256=digest(REPORT/"optimization_metrics.csv"),
                    versions={k:version(k) for k in ["numpy","pandas","scipy","joblib","scikit-learn","xgboost"]},
                    hashes={p.name:digest(p) for p in FINAL.iterdir()})
    (FINAL/"config.json").write_text(json.dumps(manifest,indent=2))
    (FINAL/"config.sha256").write_text(digest(FINAL/"config.json"))
    bundle = load_bundle()
    result = predict_matrix(bundle,transform(bundle,valid))
    result.insert(0,"id",valid.id)
    result.to_csv(OPT/"frozen_validation.csv",index=False)
    print("Frozen",leader,manifest["frozen_utc"],digest(FINAL/"config.json"))


def evaluate_once():
    bundle = load_bundle()
    cfg = bundle[0]
    if digest(REPORT/"optimization_metrics.csv")!=cfg["validation_sha256"]:
        raise ValueError("Validation evidence changed since freeze")
    # Exclusive creation prevents a notebook replay or retry from using the holdout.
    with (FINAL/"evaluation.lock").open("x") as lock:
        lock.write(datetime.now(timezone.utc).isoformat()+" "+digest(FINAL/"config.json"))
    content = (SPLITS/"test.csv").read_bytes()
    if hashlib.sha256(content).hexdigest()!=EXPECTED:
        raise ValueError("Partition differs from Phase 2")
    held = pd.read_csv(io.BytesIO(content),dtype={k:"string" for k in CATEGORICAL+["id"]},
                       keep_default_na=False,na_values=[""],float_precision="round_trip")
    assert len(held)==8910 and held.id.is_unique
    start = perf_counter()
    matrix = transform(bundle,held)
    middle = perf_counter()
    result = predict_matrix(bundle,matrix)
    end = perf_counter()
    result.insert(0,"id",held.id)
    result.insert(1,"actual",held[TARGET])
    result.to_csv(FINAL/"evaluation.csv",index=False)
    metrics,cm = evaluate(result.actual,result.prediction)
    metrics.update(correct=int(cm[R,R]), missed=int(cm[R].sum()-cm[R,R]),
                   false_alerts=int(cm[:,R].sum()-cm[R,R]),predict_s=end-middle,
                   transform_s=middle-start, total_s=end-start,fit_s=ranking().loc[cfg["model"],"fit_s"])
    pd.DataFrame([dict(model=cfg["model"],**metrics)]).to_csv(REPORT/"final_test_metrics.csv",index=False)
    (FINAL/"evaluation.json").write_text(json.dumps(dict(confusion=cm.tolist(),
        input_sha256=EXPECTED,predictions_sha256=digest(FINAL/"evaluation.csv"),
        metrics_sha256=digest(REPORT/"final_test_metrics.csv")),indent=2))
    print(metrics,cm)
