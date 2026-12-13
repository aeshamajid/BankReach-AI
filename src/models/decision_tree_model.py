
from pathlib import Path
import sys

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import get_cv, SCORING, RANDOM_STATE
from preprocessing.pipeline import (
    build_preprocessor,
    FEATURES
)

# Load training data only
train = pd.read_csv(
    ROOT / "data/processed/train.csv"
)

X = train[FEATURES]
y = train["y"]

# Build Decision Tree pipeline
model = Pipeline([
    ("preprocessor", build_preprocessor(scale=False)),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        random_state=RANDOM_STATE
    ))
])

# Evaluation metrics
scoring = SCORING.copy()

scoring["precision"] = make_scorer(
    precision_score,
    zero_division=0
)

# Cross-validation
scores = cross_validate(
    model,
    X,
    y,
    cv=get_cv(),
    scoring=scoring,
    return_train_score=True
)

results = []

print("===== DECISION TREE MODEL RESULTS =====")
print("Criterion: Gini")
print("Maximum depth: Unlimited")
print("Scaling: Disabled")

for metric in scoring:
    train_mean = scores[f"train_{metric}"].mean()
    val_mean = scores[f"test_{metric}"].mean()
    val_std = scores[f"test_{metric}"].std()

    results.append({
        "model": "Decision Tree",
        "metric": metric,
        "train_mean": train_mean,
        "validation_mean": val_mean,
        "validation_std": val_std
    })

    print(
        f"{metric}: "
        f"Train={train_mean:.4f}, "
        f"Validation={val_mean:.4f}"
    )

# Save results
output = ROOT / "results" / "tables"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output / "decision_tree_results.csv",
    index=False
)

print("\nDecision Tree results saved successfully.")
