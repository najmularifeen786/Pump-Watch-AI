"""Probability and decision rules shared by validation and frozen inference."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from .baselines import LABELS, REPAIR, encode

R = LABELS.index(REPAIR)
THRESHOLDS = (.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70)


def rescale(p, temperature):
    if temperature == 1:
        return p
    return softmax(np.log(np.clip(p,1e-12,1))/temperature,axis=1)


def quality(y,p):
    codes = encode(y)
    loss = -np.log(np.clip(p[np.arange(len(y)),codes],1e-12,1)).mean()
    brier = np.square(p-np.eye(3)[codes]).sum(axis=1).mean()
    return {"log_loss":float(loss),"brier":float(brier)}


def temperature_fit(y,oof):
    result = minimize_scalar(lambda t:quality(y,rescale(oof,t))["log_loss"],
                             bounds=(.4,4.), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x)


def decide(p, threshold=None):
    if threshold is None:
        codes = p.argmax(axis=1)
    else:
        # Only the repair class is gated. Otherwise take the stronger alternative.
        alternatives = p.copy()
        alternatives[:,R] = -1
        codes = np.where(p[:,R]>=threshold,R,alternatives.argmax(axis=1))
    return np.asarray(LABELS)[codes]
