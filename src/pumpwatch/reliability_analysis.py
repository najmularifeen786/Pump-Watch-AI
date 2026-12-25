"""Run with python -m pumpwatch.reliability_analysis from the project environment."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import confusion_matrix
from .baselines import encode, LABELS
from .decisions import quality
from .inference import load_bundle
from .preprocessing.prepare import ROOT, TARGET, read_split
from .reliability import assess, probabilities, training_reference

REPORT = ROOT / "reports"
OPT = ROOT / "models/optimized"
SIGNALS = ["confidence", "entropy", "margin", "decision_probability"]


def calibration(y, p, bins=10):
    """Top-label calibration uses argmax correctness, independent of repair gating."""
    p = probabilities(p)
    codes = encode(y)
    summary = quality(y, p)
    rows = []
    for j, label in enumerate(["top"] + LABELS):
        if j == 0:
            score, event = p.max(1), p.argmax(1) == codes
        else:
            score, event = p[:, j-1], codes == j-1
            summary["brier_" + label] = np.mean((score - event)**2)
        # Left-closed bins with 1 included in the last bin.
        group = np.minimum((score * bins).astype(int), bins - 1)
        ece = 0.
        for k in np.unique(group):
            mask = group == k
            mean, observed = score[mask].mean(), event[mask].mean()
            ece += mask.mean() * abs(mean - observed)
            rows.append(dict(series=label, left=k/bins, right=(k+1)/bins,
                             n=mask.sum(), score=mean, observed=observed))
        summary["ece_" + label] = ece
    return summary, pd.DataFrame(rows)


def offsets():
    """Fit only two log-probability intercepts. Functional is fixed for identifiability."""
    train = read_split("train")
    folds = pd.read_csv(OPT/"folds.csv", dtype={"id": str})
    p = probabilities(np.load(OPT/"XGBoost.npy"))
    if (len(p) != len(train) or folds.id.tolist() != train.id.tolist()
            or set(folds.fold) != {0, 1, 2} or folds.fold.isna().any()
            or json.loads((OPT/"XGBoost.json").read_text())["profile"] != 2):
        raise ValueError("Unexpected OOF provenance")
    logs = np.log(p.clip(1e-12))
    target = np.eye(3)[encode(train[TARGET])]

    def objective(b):
        q = softmax(logs + np.r_[0., b], axis=1)
        loss = -(target * np.log(q.clip(1e-12))).sum(1).mean()
        return loss, (q - target).mean(0)[1:]

    result = minimize(objective, np.zeros(2), jac=True, options={"gtol": 1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    return np.r_[0., result.x]


def selective(d, keep):
    keep = np.asarray(keep, dtype=bool)
    a = d.loc[keep]
    cm = confusion_matrix(a.actual, a.prediction, labels=LABELS) if len(a) else np.zeros((3,3))
    support = cm.sum(1)
    with np.errstate(invalid="ignore"):
        recall = cm.diagonal() / support
        f1 = 2 * cm.diagonal() / (support + cm.sum(0))
        accuracy = cm.trace() / cm.sum()
        detection = cm[1,1] / d.actual.eq(LABELS[1]).sum()
    return dict(total=len(d), accepted=len(a), abstained=len(d)-len(a), coverage=keep.mean(),
                accuracy=accuracy, risk=1-accuracy,
                macro_f1=np.nan_to_num(f1).mean() if len(a) else np.nan,
                **{"recall_"+label:r for label,r in zip(LABELS,recall)},
                repairs_accepted=support[1], repairs_detected=cm[1,1],
                repair_detection=detection)


def sweep(d):
    rows = []
    for signal in SIGNALS[:3]:
        low = signal == "entropy"
        grid = np.linspace(0, np.log(3) if low else 1., 101).round(10)
        for cutoff in grid[::-1] if low else grid:
            keep = d[signal].le(cutoff) if low else d[signal].ge(cutoff)
            rows.append(dict(signal=signal, cutoff=cutoff, **selective(d, keep)))
    return pd.DataFrame(rows)


def diagnostics():
    bundle = load_bundle()
    ref = training_reference()
    b = offsets()
    valid = read_split("validation")
    d = assess(bundle, valid, ref)
    d.insert(0, "id", valid.id)
    d["actual"] = valid[TARGET]
    d["error"] = d.prediction.ne(d.actual)
    p = d[LABELS].to_numpy()
    frozen, curves = calibration(d.actual, p)
    trial, _ = calibration(d.actual, softmax(np.log(p.clip(1e-12)) + b, axis=1))
    metrics = pd.DataFrame([frozen, trial], index=["frozen", "OOF offsets"]).rename_axis("variant")
    return d, metrics, curves, b


def triggers(d):
    return d.loc[d.ood_flag, "ood_features"].str.split("|", regex=False).explode().value_counts()


def main():
    d, metrics, curves, b = diagnostics()
    decisions = sweep(d)
    summary = []
    for flag, group in d.groupby("ood_flag"):
        summary.append(dict(flagged=flag, n=len(group), fraction=len(group)/len(d),
                            errors=group.error.sum(), error_rate=group.error.mean(),
                            **group.actual.value_counts().to_dict()))
    u = pd.concat([g[SIGNALS].describe().T.assign(group=k)
                   for k,g in [("all",d), ("correct",d[~d.error]), ("wrong",d[d.error])]])
    tables = dict(reliability_predictions=d, calibration_metrics=metrics.reset_index(),
                  reliability_bins=curves, abstention_analysis=decisions,
                  uncertainty_analysis=u.rename_axis("signal").reset_index(),
                  ood_detection_summary=pd.DataFrame(summary),
                  ood_triggers=triggers(d).rename_axis("trigger").reset_index(name="records"),
                  reliability_metrics=pd.DataFrame([
                      dict(policy=name, **selective(d, mask)) for name,mask in
                      [("all", d.id.notna()), ("confidence >= 0.70", ~d.abstain),
                       ("no review flags", ~d.review)]]))
    for name, table in tables.items():
        table.to_csv(REPORT/(name+".csv"), index=False)
    print("OOF log offsets", b)
    print(metrics.T, tables["reliability_metrics"].T, tables["ood_detection_summary"].T,
          triggers(d), u["mean"], d.override.sum(), sep="\n")


if __name__ == "__main__":
    main()
