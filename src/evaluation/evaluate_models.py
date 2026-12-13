
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import get_cv, RANDOM_STATE
from preprocessing.pipeline import (
    build_preprocessor,
    FEATURES
)

# Load training data only
train = pd.read_csv(
    ROOT / "data/processed/train.csv"
)

X = train[FEATURES]
y = train["y"].to_numpy()

tables = ROOT / "results/tables"
figures = ROOT / "results/figures"

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

# Load tuned hyperparameters
with open(
    tables / "best_hyperparameters.json",
    encoding="utf-8"
) as file:

    best_params = json.load(file)

# Model configurations
models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "KNN Initial": Pipeline([
        ("preprocessor", build_preprocessor(scale=True)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="uniform"
        ))
    ]),

    "KNN Tuned": Pipeline([
        ("preprocessor", build_preprocessor(scale=True)),
        ("classifier", KNeighborsClassifier())
    ]).set_params(**best_params["KNN"]),

    "Naive Bayes Initial": Pipeline([
        ("preprocessor", build_preprocessor(scale=False)),
        ("classifier", GaussianNB())
    ]),

    "Naive Bayes Tuned": Pipeline([
        ("preprocessor", build_preprocessor(scale=False)),
        ("classifier", GaussianNB())
    ]).set_params(**best_params["Naive Bayes"]),

    "Decision Tree Initial": Pipeline([
        ("preprocessor", build_preprocessor(scale=False)),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ))
    ]),

    "Decision Tree Tuned": Pipeline([
        ("preprocessor", build_preprocessor(scale=False)),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ))
    ]).set_params(**best_params["Decision Tree"])
}

results = []
predictions = []
model_outputs = {}

# Fixed cross-validation folds
folds = list(get_cv().split(X, y))

for name, model in models.items():

    print(f"\n===== {name.upper()} =====")

    oof_pred = np.zeros(len(y), dtype=int)
    oof_scores = np.zeros(len(y), dtype=float)
    fold_numbers = np.zeros(len(y), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):

        estimator = clone(model)

        estimator.fit(
            X.iloc[train_idx],
            y[train_idx]
        )

        oof_pred[val_idx] = estimator.predict(
            X.iloc[val_idx]
        )

        oof_scores[val_idx] = estimator.predict_proba(
            X.iloc[val_idx]
        )[:, 1]

        fold_numbers[val_idx] = fold

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y, oof_pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y, oof_pred),
        "precision": precision_score(
            y, oof_pred, zero_division=0
        ),
        "recall": recall_score(
            y, oof_pred, zero_division=0
        ),
        "f1": f1_score(
            y, oof_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, oof_scores),
        "average_precision": average_precision_score(
            y, oof_scores
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    results.append(metrics)

    for metric, value in metrics.items():

        if metric != "model":
            print(f"{metric}: {value:.4f}")

    # Store out-of-fold predictions
    for i in range(len(y)):

        predictions.append({
            "model": name,
            "row_index": i,
            "fold": fold_numbers[i],
            "actual": y[i],
            "predicted": oof_pred[i],
            "positive_score": oof_scores[i]
        })

    model_outputs[name] = {
        "predictions": oof_pred,
        "scores": oof_scores
    }

    # Confusion matrix visualization
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y,
        oof_pred,
        labels=[0, 1],
        display_labels=["No", "Yes"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title(f"{name}: Confusion Matrix")

    plt.tight_layout()

    filename = (
        name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(figures / filename, dpi=300)
    plt.close(fig)

# Save evaluation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    tables / "aesha_model_evaluation.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    tables / "aesha_oof_predictions.csv",
    index=False
)

# ROC curves
fig, ax = plt.subplots(figsize=(10, 7))

for name, output in model_outputs.items():

    RocCurveDisplay.from_predictions(
        y,
        output["scores"],
        name=name,
        ax=ax
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

ax.set_title("ROC Curves: Out-of-Fold Evaluation")

plt.tight_layout()

plt.savefig(
    figures / "aesha_roc_curves.png",
    dpi=300
)

plt.close(fig)

# Precision-Recall curves
fig, ax = plt.subplots(figsize=(10, 7))

for name, output in model_outputs.items():

    PrecisionRecallDisplay.from_predictions(
        y,
        output["scores"],
        name=name,
        ax=ax
    )

ax.axhline(
    y.mean(),
    linestyle="--",
    color="gray",
    label="Positive Class Prevalence"
)

ax.legend()
ax.set_title("Precision-Recall Curves")

plt.tight_layout()

plt.savefig(
    figures / "aesha_precision_recall_curves.png",
    dpi=300
)

plt.close(fig)

# Overall comparison
comparison = results_df.set_index("model")[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
]

ax = comparison.plot(
    kind="bar",
    figsize=(14, 7),
    rot=25
)

ax.set_title("Initial and Tuned Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    figures / "aesha_model_comparison.png",
    dpi=300
)

plt.close()

print("\n===== OVERALL MODEL COMPARISON =====")

print(
    results_df.round(4).to_string(index=False)
)

print("\nModel evaluation completed successfully.")
