"""Explanations of the frozen inspection-time classifier. Only train and validation."""
from importlib.metadata import version
import json
import sys

import numpy as np
import pandas as pd
import shap
from scipy.special import softmax
from sklearn.model_selection import train_test_split

from .inference import FINAL, LABELS, ROOT, digest, load_bundle, predict_matrix, transform
from .preprocessing.prepare import FEATURES, TARGET, read_split

REPORT = ROOT/"reports"
FIGURES = REPORT/"figures/shap"
SEED = 42
REPAIR = LABELS.index("functional needs repair")
CONFIG_HASH = "f6bfc4a5453b446a35d1b793a404007f1505ed24067c182b307fa920995c7c0f"


def verified_bundle():
    bundle = load_bundle()
    cfg,pipe,model = bundle
    assert digest(FINAL/"config.json")==CONFIG_HASH
    assert cfg["threshold"]==.60 and cfg["temperature"]==1 and cfg["representation"]=="csr"
    assert cfg["labels"] == dict(zip(LABELS,range(3)))
    np.testing.assert_array_equal(model.classes_,np.arange(3))
    assert list(pipe.feature_names_in_)==FEATURES==cfg["features"]
    assert model.n_features_in_==len(pipe.get_feature_names_out())==382
    return bundle


def sample(part,n):
    if part not in ("train","validation"):
        raise ValueError("Only training and validation records are allowed")
    frame = read_split(part)
    selected,_ = train_test_split(frame,train_size=n,random_state=SEED,stratify=frame[TARGET])
    return selected.reset_index(drop=True)


def feature_map(pipe):
    """Use fitted output slices and encoder metadata, including pooled categories."""
    names = pipe.get_feature_names_out()
    owners = np.full(len(names),None,dtype=object)
    for branch,step,inputs in pipe.transformers_:
        sl = pipe.output_indices_[branch]
        if sl.start==sl.stop:
            continue
        own = list(inputs)
        if branch=="categories":
            enc = step["encode"]
            assert enc.drop_idx_ is None
            widths = [len(levels) if rare is None else len(levels)-len(rare)+1
                      for levels,rare in zip(enc.categories_,enc.infrequent_categories_)]
            own = np.repeat(inputs,widths).tolist()
            expected = enc.get_feature_names_out(inputs)
        else:
            expected = step.get_feature_names_out(inputs)
            assert list(expected)==own
        assert list(names[sl])==[branch+"__"+s for s in expected]
        assert len(own)==sl.stop-sl.start
        owners[sl] = own
    assert set(owners)==set(FEATURES) and len(set(names))==len(names)
    return pd.DataFrame({"column":np.arange(len(names)), "feature":names,"predictor":owners})

def importance(values,mapping):
    """Absolute values first, then sum across sibling columns for each logical field."""
    table = mapping.copy()
    table[LABELS] = np.abs(values).mean(axis=0)
    table["overall"] = table[LABELS].mean(axis=1)
    grouped = table.groupby("predictor",sort=False)[["overall",*LABELS]].sum()
    grouped.insert(0,"columns",table.predictor.value_counts())
    return table.sort_values("overall",ascending=False),grouped.sort_values("overall",ascending=False)


def local_indices(valid,predictions):
    """Take a median-confidence example for each case, preferring a threshold reversal on a miss."""
    actual = valid[TARGET]
    final = predictions.prediction
    original = predictions[LABELS].idxmax(axis=1)
    functional,repair,down = LABELS
    pairs = [(functional,functional),(down,down),(repair,repair),(repair,functional),(functional,repair)]
    selected = []
    for a,b in pairs:
        mask = actual.eq(a) & final.eq(b)
        changed = mask & original.ne(final)
        choices = predictions.loc[changed if a==repair and a!=b and changed.any() else mask,b]
        if choices.empty:
            raise ValueError(f"No sampled case for {a} to {b}")
        selected.append((choices-choices.median()).abs().idxmin())
    return selected


def strongest(vector,names,positive=True,n=5):
    order = np.argsort(-vector if positive else vector)
    order = [j for j in order if (vector[j]>0 if positive else vector[j]<0)]
    return " | ".join(f"{names[j]} ({vector[j]:+.5f})" for j in order[:n])


def local_table(valid,pred,values,mapping):
    rows = []
    for i in local_indices(valid,pred):
        scores = pred.loc[i,LABELS].astype(float)
        chosen = pred.prediction.iloc[i]
        # Explain the reported class and, separately, the repair margin.
        record = dict(row=int(i),id=valid.id.iloc[i],actual=valid[TARGET].iloc[i],
                      prediction=chosen,argmax=scores.idxmax(),changed=chosen!=scores.idxmax(),
                      **scores.to_dict())
        for prefix,class_id in [("predicted",LABELS.index(chosen)),("repair",REPAIR)]:
            for side in ("positive","negative"):
                record[prefix+"_"+side] = strongest(values[i,:,class_id],mapping.feature,side=="positive")
        rows.append(record)
    return pd.DataFrame(rows)

def missing_view(x):
    """Match XGBoost sparse semantics: preserve stored entries, mark absences as missing."""
    a = np.full(x.shape,np.nan,dtype=np.float32)
    coo = x.tocoo()
    a[coo.row,coo.col] = coo.data
    return a


def explainer(model,background):
    masker = shap.maskers.Independent(background,max_samples=len(background))
    return shap.TreeExplainer(model,data=masker,feature_perturbation="interventional",
                              model_output="raw")


def explain_chunk(data):
    background,points = data
    model = verified_bundle()[2]
    tree = explainer(model,background)
    # Check reconstruction explicitly below using the model's multiclass intercept.
    phi = tree.shap_values(points,check_additivity=False)
    return np.asarray(tree.expected_value),phi


def verify(phi,base,margins,probs):
    if phi.shape != (len(margins),382,3) or not np.isfinite(phi).all():
        raise ValueError("Unexpected SHAP array")
    reconstructed = base + phi.astype(float).sum(axis=1)
    np.testing.assert_allclose(reconstructed,margins,atol=5e-5,rtol=0)
    np.testing.assert_allclose(softmax(reconstructed,axis=1),probs,atol=1e-5,rtol=0)
    return np.abs(reconstructed-margins).max(axis=0)


def calculate(workers=3):
    from concurrent.futures import ProcessPoolExecutor
    bundle = verified_bundle()
    train = sample("train",200)
    valid = sample("validation",400)
    x_bg,x = transform(bundle,train),transform(bundle,valid)
    model = bundle[2]
    bg,points = missing_view(x_bg),missing_view(x)
    for csr,view in [(x_bg,bg),(x,points)]:
        np.testing.assert_array_equal(model.predict(csr,output_margin=True),
                                      model.predict(view,output_margin=True))
    base = model.predict(x_bg,output_margin=True).astype(float).mean(axis=0)
    margins = model.predict(x,output_margin=True)
    pred = predict_matrix(bundle,x)
    print("Training reference:",base,flush=True)
    # Each worker sees the entire same background. Only validation rows are divided.
    if workers==1:
        results = [explain_chunk((bg,points))]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(explain_chunk,[(bg,part) for part in np.array_split(points,workers)]))
    original = results[0][0]
    phi = np.concatenate([r[1] for r in results])
    errors = verify(phi,base,margins,pred[LABELS].to_numpy())
    print("Shape:",phi.shape,"SHAP base:",original,"max margin errors:",errors)
    np.savez_compressed(REPORT/"shap_values.npz",values=phi,base=base,original=original,
                        train_ids=train.id.to_numpy(dtype=str),valid_ids=valid.id.to_numpy(dtype=str),
                        margins=margins,names=np.asarray(bundle[1].get_feature_names_out(),dtype=str),
                        config=CONFIG_HASH,shap_version=shap.__version__)


if __name__=="__main__":
    calculate()
