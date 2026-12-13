
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import get_cv, SCORING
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

scoring = SCORING.copy()

scoring["precision"] = make_scorer(
    precision_score,
    zero_division=0
)

results = []

# Controlled experiment
for scale in [False, True]:

    experiment_name = (
        "Scaled" if scale else "Unscaled"
    )

    model = Pipeline([
        (
            "preprocessor",
            build_preprocessor(scale=scale)
        ),
        (
            "classifier",
            KNeighborsClassifier(
                n_neighbors=5,
                metric="euclidean",
                weights="uniform"
            )
        )
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=get_cv(),
        scoring=scoring,
        return_train_score=True
    )

    print(f"\n===== {experiment_name.upper()} KNN =====")

    for metric in scoring:

        train_mean = scores[f"train_{metric}"].mean()
        val_mean = scores[f"test_{metric}"].mean()
        val_std = scores[f"test_{metric}"].std()

        results.append({
            "experiment": experiment_name,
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
results_df = pd.DataFrame(results)

tables = ROOT / "results/tables"
figures = ROOT / "results/figures"

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    tables / "scaling_experiment.csv",
    index=False
)

# Comparison table
comparison = results_df.pivot(
    index="metric",
    columns="experiment",
    values="validation_mean"
)

comparison["difference"] = (
    comparison["Scaled"] -
    comparison["Unscaled"]
)

print("\n===== SCALING COMPARISON =====")
print(comparison.to_string())

comparison.to_csv(
    tables / "scaling_comparison.csv"
)

# Visualization
ax = comparison[
    ["Unscaled", "Scaled"]
].plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

ax.set_title("KNN: Scaled vs Unscaled Features")
ax.set_ylabel("Validation Score")
ax.set_ylim(0, 1)
ax.legend(title="Experiment")

plt.tight_layout()

plt.savefig(
    figures / "scaling_experiment.png",
    dpi=300
)

plt.close()

print("\nScaling experiment completed successfully.")
