
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import make_scorer, precision_score

ROOT = Path(__file__).resolve().parents[1]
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

# Output directories
tables = ROOT / "results/tables"
figures = ROOT / "results/figures"

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

# Evaluation metrics
scoring = SCORING.copy()

scoring["precision"] = make_scorer(
    precision_score,
    zero_division=0
)

results = []


def evaluate_model(
    model_name,
    parameter_name,
    parameter_value,
    classifier,
    scale
):

    model = Pipeline([
        (
            "preprocessor",
            build_preprocessor(scale=scale)
        ),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=get_cv(),
        scoring=scoring,
        return_train_score=True
    )

    print(
        f"\n{model_name} | "
        f"{parameter_name}={parameter_value}"
    )

    for metric in scoring:

        train_mean = scores[
            f"train_{metric}"
        ].mean()

        val_mean = scores[
            f"test_{metric}"
        ].mean()

        val_std = scores[
            f"test_{metric}"
        ].std()

        results.append({
            "model": model_name,
            "parameter": parameter_name,
            "value": str(parameter_value),
            "metric": metric,
            "train_mean": train_mean,
            "validation_mean": val_mean,
            "validation_std": val_std,
            "generalization_gap": train_mean - val_mean
        })

        if metric == "f1":

            print(f"Training F1: {train_mean:.4f}")
            print(f"Validation F1: {val_mean:.4f}")

            print(
                f"Generalization Gap: "
                f"{train_mean - val_mean:.4f}"
            )


# Experiment A: KNN complexity
print("\n===== KNN COMPLEXITY EXPERIMENT =====")

k_values = [
    1, 3, 5, 7, 11, 15, 21,
    31, 51, 101, 201
]

for k in k_values:

    evaluate_model(
        model_name="KNN",
        parameter_name="n_neighbors",
        parameter_value=k,
        classifier=KNeighborsClassifier(
            n_neighbors=k,
            metric="manhattan",
            weights="uniform"
        ),
        scale=True
    )


# Experiment B: Decision Tree complexity
print("\n===== DECISION TREE COMPLEXITY EXPERIMENT =====")

depth_values = [
    1, 2, 3, 5, 7, 10, 15, 20, None
]

for depth in depth_values:

    evaluate_model(
        model_name="Decision Tree",
        parameter_name="max_depth",
        parameter_value=depth,
        classifier=DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        scale=False
    )


# Save all results
results_df = pd.DataFrame(results)

results_df.to_csv(
    tables / "model_complexity_results.csv",
    index=False
)

# Extract F1 results
f1_results = results_df[
    results_df["metric"] == "f1"
].copy()

f1_results.to_csv(
    tables / "model_complexity_f1.csv",
    index=False
)

# Generate separate plots
for model_name in ["KNN", "Decision Tree"]:

    model_results = f1_results[
        f1_results["model"] == model_name
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        model_results["value"],
        model_results["train_mean"],
        marker="o",
        label="Training F1"
    )

    plt.plot(
        model_results["value"],
        model_results["validation_mean"],
        marker="s",
        label="Validation F1"
    )

    plt.title(
        f"{model_name}: Model Complexity Analysis"
    )

    plt.xlabel(
        "Number of Neighbors"
        if model_name == "KNN"
        else "Maximum Tree Depth"
    )

    plt.ylabel("F1 Score")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_complexity.png"
    )

    plt.savefig(
        figures / filename,
        dpi=300
    )

    plt.close()


# Print summary
print("\n===== COMPLEXITY EXPERIMENT SUMMARY =====")

print(
    f1_results[
        [
            "model",
            "value",
            "train_mean",
            "validation_mean",
            "generalization_gap"
        ]
    ].to_string(index=False)
)

print("\nModel complexity experiment completed successfully.")
