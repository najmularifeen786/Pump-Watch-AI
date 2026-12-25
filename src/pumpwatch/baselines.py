"""Phase 3 baseline definitions, label contract and validation metrics."""
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .preprocessing.cleaning import LABELS
from .preprocessing.partition import SEED

REPAIR = "functional needs repair"
CODES = {label: i for i, label in enumerate(LABELS)}
NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees", "XGBoost"]
FILES = dict(zip(NAMES, ["logistic.joblib", "decision_tree.joblib", "random_forest.joblib",
                         "extra_trees.joblib", "xgboost.ubj"]))
PARAMS = {
    NAMES[0]: dict(solver="lbfgs", C=1.0, max_iter=2000, tol=1e-4),
    NAMES[1]: dict(criterion="gini", max_depth=20, min_samples_leaf=2),
    NAMES[2]: dict(n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                   bootstrap=True, n_jobs=-1),
    NAMES[3]: dict(n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                   bootstrap=False, n_jobs=-1),
    NAMES[4]: dict(n_estimators=300, learning_rate=0.05, max_depth=6, tree_method="hist",
                   objective="multi:softprob", num_class=3, eval_metric="mlogloss", n_jobs=4)
}
for name in NAMES:
    PARAMS[name]["random_state"] = SEED
    if name != "XGBoost":
        PARAMS[name]["class_weight"] = "balanced"


def candidates():
    classes = [LogisticRegression, DecisionTreeClassifier, RandomForestClassifier,
               ExtraTreesClassifier, XGBClassifier]
    return {name: cls(**PARAMS[name]) for name, cls in zip(NAMES, classes)}


def encode(labels):
    return np.array([CODES[label] for label in labels], dtype=np.int32)


def decode(values):
    values = np.asarray(values)
    if not np.isin(values, list(CODES.values())).all():
        raise ValueError("Unexpected XGBoost class index")
    return np.asarray(LABELS)[values.astype(int)]


def run(model, X_train, y_train, X_valid, weights=None):
    """Only the estimator sees the fitting labels. Time one full validation batch."""
    boosted = isinstance(model, XGBClassifier)
    if boosted != (weights is not None):
        raise ValueError("Pass sample weights only for XGBoost")
    target = encode(y_train) if boosted else np.asarray(y_train, dtype=str)
    options = {"sample_weight": weights} if boosted else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = perf_counter()
        model.fit(X_train, target, **options)
        fitted = perf_counter()
        predictions = model.predict(X_valid)
        end = perf_counter()
    messages = [f"{w.category.__name__}: {w.message}" for w in caught]
    for message in messages:
        print(message)
    return dict(pred=decode(predictions) if boosted else predictions,
                fit_s=fitted-start, predict_s=end-fitted, warnings=messages)


def evaluate(actual, predicted):
    if not set(predicted) <= set(LABELS) or set(actual) != set(LABELS):
        raise ValueError("Unexpected label set")
    scores = dict(accuracy=accuracy_score(actual, predicted),
                  balanced_accuracy=balanced_accuracy_score(actual, predicted))
    for average in ("macro", "weighted", None):
        p, r, f, support = precision_recall_fscore_support(
            actual, predicted, labels=LABELS, average=average, zero_division=0)
        for key, value in zip(["precision", "recall", "f1"], [p, r, f]):
            if average:
                scores[f"{average}_{key}"] = value
            else:
                for label, number in zip(LABELS, value):
                    scores[f"{label}_{key}"] = number
    matrix = confusion_matrix(actual, predicted, labels=LABELS)
    return scores, matrix


def load_candidate(directory, name):
    path = Path(directory) / FILES[name]
    if name == "XGBoost":
        model = XGBClassifier()
        model.load_model(path)
        return model
    return joblib.load(path)
