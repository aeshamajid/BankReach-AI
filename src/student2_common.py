"""Shared Student 2 evaluation utilities. Development loads training data only."""
from pathlib import Path
from functools import partial
import hashlib
import json
import platform

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             make_scorer)
from sklearn.model_selection import cross_validate
from config import get_cv
from preprocessing.pipeline import FEATURES

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SCORING = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0),
           "recall": "recall", "f1": "f1", "roc_auc": "roc_auc",
           "average_precision": "average_precision"}


def training_data():
    data = pd.read_csv(ROOT / "data/processed/train.csv")
    if len(data) != 3616 or data.y.value_counts().to_dict() != {0: 3199, 1: 417}:
        raise ValueError("Training data differs from the fixed methodology")
    return data[FEATURES], data.y


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(name, value):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def scores(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


def metrics(y, prediction, score):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "f1": f1_score(y, prediction, zero_division=0),
            "roc_auc": roc_auc_score(y, score),
            "average_precision": average_precision_score(y, score),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def evaluate_cv(model, name, X=None, y=None):
    if X is None:
        X, y = training_data()
    result = cross_validate(model, X, y, cv=get_cv(), scoring=SCORING,
                            return_train_score=True, error_score="raise", n_jobs=1)
    rows = []
    for metric in SCORING:
        rows.append({"model": name, "metric": metric,
                     "train_mean": result[f"train_{metric}"].mean(),
                     "train_std": result[f"train_{metric}"].std(),
                     "validation_mean": result[f"test_{metric}"].mean(),
                     "validation_std": result[f"test_{metric}"].std()})
    return pd.DataFrame(rows)


def run_initial(model, name, filename):
    result = evaluate_cv(model, name)
    TABLES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / filename, index=False)
    print(result.to_string(index=False), flush=True)
    return result


def oof(model, X, y):
    pred = np.zeros(len(y), dtype=int)
    score = np.zeros(len(y))
    fold = np.zeros(len(y), dtype=int)
    for number, (tr, va) in enumerate(get_cv().split(X, y), 1):
        estimator = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred[va], score[va], fold[va] = estimator.predict(X.iloc[va]), scores(estimator, X.iloc[va]), number
    return pred, score, fold
