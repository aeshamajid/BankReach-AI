
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import get_cv
from preprocessing.pipeline import (
    build_preprocessor,
    FEATURES
)
from knn_scratch import KNNFromScratch

# Load training data only
train = pd.read_csv(
    ROOT / "data/processed/train.csv"
)

X = train[FEATURES]
y = train["y"].to_numpy()

results = []

# Use the same cross-validation folds
for fold, (train_idx, val_idx) in enumerate(
    get_cv().split(X, y), start=1
):

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]

    # Fit preprocessing on training fold only
    preprocessor = build_preprocessor(scale=True)

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_val_processed = preprocessor.transform(
        X_val
    )

    # Our implementation
    scratch = KNNFromScratch(k=5)
    scratch.fit(X_train_processed, y_train)

    scratch_pred = scratch.predict(X_val_processed)
    scratch_scores = scratch.predict_proba(
        X_val_processed
    )[:, 1]

    # Scikit-learn implementation
    sklearn_model = KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean",
        weights="uniform",
        algorithm="brute"
    )

    sklearn_model.fit(
        X_train_processed, y_train
    )

    sklearn_pred = sklearn_model.predict(
        X_val_processed
    )

    sklearn_scores = sklearn_model.predict_proba(
        X_val_processed
    )[:, 1]

    # Compare predictions
    agreement = np.mean(
        scratch_pred == sklearn_pred
    )

    score_agreement = np.mean(
        np.isclose(scratch_scores, sklearn_scores)
    )

    mismatches = np.sum(
        scratch_pred != sklearn_pred
    )

    print(f"\n===== FOLD {fold} =====")
    print(f"Prediction agreement: {agreement:.2%}")
    print(f"Score agreement: {score_agreement:.2%}")
    print(f"Mismatched predictions: {mismatches}")

    # Evaluate both implementations
    for name, pred, scores in [
        ("KNN From Scratch", scratch_pred, scratch_scores),
        ("Scikit-learn KNN", sklearn_pred, sklearn_scores)
    ]:

        results.append({
            "fold": fold,
            "model": name,
            "accuracy": accuracy_score(y_val, pred),
            "precision": precision_score(
                y_val, pred, zero_division=0
            ),
            "recall": recall_score(y_val, pred),
            "f1": f1_score(y_val, pred),
            "roc_auc": roc_auc_score(y_val, scores),
            "prediction_agreement": agreement,
            "score_agreement": score_agreement,
            "mismatches": mismatches
        })

# Collect results
results_df = pd.DataFrame(results)

print("\n===== AVERAGE PERFORMANCE =====")

summary = results_df.groupby("model")[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].mean()

print(summary.to_string())

# Save results
output = ROOT / "results" / "tables"
output.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output / "knn_scratch_verification.csv",
    index=False
)

summary.to_csv(
    output / "knn_scratch_summary.csv"
)

print("\nVerification completed successfully.")
