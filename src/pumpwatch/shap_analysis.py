"""Reconstruct and summarize the measured validation explanations."""
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.special import softmax

from .explain import (REPORT, LABELS, TARGET, FEATURES, REPAIR, CONFIG_HASH, feature_map,
                      importance, local_table, sample, verified_bundle, transform, predict_matrix, verify)


def load_evidence():
    bundle = verified_bundle()
    train,valid = sample("train",200),sample("validation",400)
    bg,x = transform(bundle,train),transform(bundle,valid)
    pred = predict_matrix(bundle,x)
    mapping = feature_map(bundle[1])
    a = dict(np.load(REPORT/"shap_values.npz",allow_pickle=False))
    assert a["config"].item()==CONFIG_HASH
    np.testing.assert_array_equal(train.id,a["train_ids"])
    np.testing.assert_array_equal(valid.id,a["valid_ids"])
    np.testing.assert_array_equal(mapping.feature,a["names"])
    np.testing.assert_array_equal(bundle[2].predict(x,output_margin=True),a["margins"])
    np.testing.assert_allclose(bundle[2].predict(bg,output_margin=True).astype(float).mean(0),a["base"])
    verify(a["values"],a["base"],a["margins"],pred[LABELS].to_numpy())
    return bundle,train,valid,x,pred,mapping,a


def directions(valid,x,mapping,phi):
    # Descriptive slices of the explanatory sample, not new model inputs.
    rows = []
    for field in ["pump_age","population","amount_tsh","gps_height","recorded_year",
                  "region","extraction_type","source","water_quality","waterpoint_type",
                  "management","payment_type","basin","coordinates_valid"]:
        indices = mapping.index[mapping.predictor==field]
        signed = phi[:,indices,:].sum(axis=1)
        if field in ["pump_age","population","amount_tsh","gps_height"]:
            # Separate missing age and zero spikes before quantile binning.
            values = valid[field]
            separate = values.isna() | values.eq(0)
            levels = pd.Series("unknown",index=valid.index)
            levels.loc[values.eq(0)] = "zero"
            levels.loc[~separate] = pd.qcut(values.loc[~separate],4,duplicates="drop").astype(str)
        else:
            levels = valid[field].astype("string").fillna("missing")
        for key,indices_in_group in levels.groupby(levels).groups.items():
            scores = signed[indices_in_group]
            rows.append(dict(predictor=field,level=str(key),n=len(scores),
                             **{l:float(scores[:,i].mean()) for i,l in enumerate(LABELS)},
                             repair_positive_share=float((scores[:,REPAIR]>0).mean())))
    return pd.DataFrame(rows)


def export():
    bundle,train,valid,x,pred,mapping,a = load_evidence()
    phi = a["values"]
    table,grouped = importance(phi,mapping)
    local = local_table(valid,pred,phi,mapping)
    mapping.to_csv(REPORT/"shap_feature_map.csv",index=False)
    table[["column","feature","predictor","overall"]].assign(rank=range(1,len(table)+1)).to_csv(
        REPORT/"shap_global_importance.csv",index=False)
    parts = []
    for label in LABELS:
        part = table[["column","feature","predictor",label]].sort_values(label,ascending=False)
        part = part.rename(columns={label:"mean_abs_shap"})
        parts.append(part.assign(label=label,rank=range(1,len(part)+1)))
    pd.concat(parts).to_csv(REPORT/"shap_class_importance.csv",index=False)
    grouped.to_csv(REPORT/"shap_grouped_importance.csv")
    local.to_csv(REPORT/"shap_local_examples.csv",index=False)
    directions(valid,x,mapping,phi).to_csv(REPORT/"shap_directions.csv",index=False)
    reconstructed = phi.sum(axis=1)+a["base"]
    metadata = dict(versions={k:version(k) for k in ["shap","numpy","scipy","scikit-learn","xgboost",
                     "pandas","joblib","matplotlib","numba","llvmlite"]},python=sys.version.split()[0],
                    baseline=a["base"].tolist(),original=a["original"].tolist(),
                    before=np.abs(phi.sum(axis=1)+a["original"]-a["margins"]).max(0).tolist(),
                    after=np.abs(reconstructed-a["margins"]).max(0).tolist(),
                    prob_error=float(abs(softmax(reconstructed,axis=1)-pred[LABELS].to_numpy()).max()),
                    changes=int(pred.prediction.ne(pred[LABELS].idxmax(axis=1)).sum()),
                    config=CONFIG_HASH)
    (REPORT/"shap_checks.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))
    print(table.head(10).to_string(index=False))
    print(grouped.head(10).to_string())


if __name__=="__main__":
    export()
