"""Load the frozen artefacts and classify raw Phase 2 survey fields."""
import hashlib
import json
import joblib
import pandas as pd
import numpy as np
from .baselines import LABELS, load_candidate
from .preprocessing.cleaning import ROOT, clean
from .preprocessing.feature_engineering import engineer, FEATURES, CATEGORICAL
from .optimization import probabilities
from .decisions import decide, rescale

FINAL = ROOT/"models/final"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(directory=FINAL):
    config = json.loads((directory/"config.json").read_text())
    if digest(directory/"config.json") != (directory/"config.sha256").read_text().strip():
        raise ValueError("Modified frozen configuration")
    for file,expected in config["hashes"].items():
        if digest(directory/file)!=expected:
            raise ValueError(f"Modified frozen artifact: {file}")
    return config,joblib.load(directory/"preprocessor.joblib"),load_candidate(directory,config["model"])


def transform(bundle,frame):
    cfg,pipe,_ = bundle
    x = pipe.transform(frame[FEATURES]).tocsr()
    if cfg["model"]=="XGBoost":
        x = x.astype("float32")
    return x.toarray() if cfg["representation"]=="dense" else x


def predict_matrix(bundle,x):
    cfg,_,model = bundle
    p = rescale(probabilities(model,x),cfg["temperature"])
    result = pd.DataFrame(p,columns=LABELS)
    result.insert(0,"prediction",decide(p,cfg["threshold"]))
    return result


def prepare_raw(records):
    """Shared survey contract for prediction, reliability and local explanations."""
    frame = pd.DataFrame([records] if isinstance(records,dict) else records)
    required = CATEGORICAL+["date_recorded","longitude","latitude","amount_tsh","gps_height",
                            "population","construction_year","scheme_name"]
    missing = set(required)-set(frame.columns)
    if missing:
        raise ValueError(f"Missing survey fields: {sorted(missing)}")
    # The original cleaner parses this unused audit column. Never ask users for it.
    frame = frame[required].assign(num_private=pd.NA)
    return engineer(clean(frame))


def predict_raw(records,bundle=None):
    """Accept a raw survey dict or DataFrame. Dates use the source M/D/YY format."""
    features = prepare_raw(records)
    bundle = bundle if bundle is not None else load_bundle()
    return predict_matrix(bundle,transform(bundle,features))
