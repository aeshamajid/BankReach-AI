
from pathlib import Path
import sys
import json

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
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

# Models and hyperparameter grids
models = {
    "KNN": {
        "classifier": KNeighborsClassifier(),
        "scale": True,
        "params": {
            "classifier__n_neighbors": [
                1, 3, 5, 7, 11, 15, 21, 31
            ],
            "classifier__weights": [
                "uniform", "distance"
            ],
            "classifier__metric": [
                "euclidean", "manhattan"
            ]
        }
    },

    "Naive Bayes": {
        "classifier": GaussianNB(),
        "scale": False,
        "params": {
            "classifier__var_smoothing": [
                1e-12,
                1e-11,
                1e-10,
                1e-9,
                1e-8,
                1e-7,
                1e-6,
                1e-5,
                1e-4,
                1e-3
            ]
        }
    },

    "Decision Tree": {
        "classifier": DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ),
        "scale": False,
        "params": {
            "classifier__max_depth": [
                2, 3, 5, 7, 10, 15, None
            ],
            "classifier__min_samples_leaf": [
                1, 5, 10, 20
            ],
            "classifier__class_weight": [
                None, "balanced"
            ]
        }
    }
}

best_results = []
all_trials = []
best_parameters = {}

for name, settings in models.items():

    print(f"\n===== TUNING {name.upper()} =====")

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                scale=settings["scale"]
            )
        ),
        (
            "classifier",
            settings["classifier"]
        )
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=settings["params"],
        scoring=scoring,
        refit="f1",
        cv=get_cv(),
        return_train_score=True,
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    search.fit(X, y)

    best_index = search.best_index_

    print("\nBest parameters:")

    for param, value in search.best_params_.items():
        print(f"{param}: {value}")

    best_parameters[name] = search.best_params_

    print(f"\nBest F1: {search.best_score_:.4f}")

    for metric in scoring:

        train_mean = search.cv_results_[
            f"mean_train_{metric}"
        ][best_index]

        val_mean = search.cv_results_[
            f"mean_test_{metric}"
        ][best_index]

        val_std = search.cv_results_[
            f"std_test_{metric}"
        ][best_index]

        best_results.append({
            "model": name,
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

    # Save every tested configuration
    trials = pd.DataFrame(search.cv_results_)
    trials.insert(0, "model", name)

    all_trials.append(trials)

# Save best configurations
with open(
    tables / "best_hyperparameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_parameters,
        file,
        indent=4
    )

# Save best model results
best_df = pd.DataFrame(best_results)

best_df.to_csv(
    tables / "tuned_model_results.csv",
    index=False
)

# Save successful and unsuccessful trials
pd.concat(
    all_trials,
    ignore_index=True
).to_csv(
    tables / "hyperparameter_trials.csv",
    index=False
)

# Compare initial and tuned performance
baseline_files = {
    "KNN": "knn_results.csv",
    "Naive Bayes": "naive_bayes_results.csv",
    "Decision Tree": "decision_tree_results.csv"
}

comparison = []

for name, filename in baseline_files.items():

    initial = pd.read_csv(tables / filename)

    initial_f1 = initial.loc[
        initial["metric"] == "f1",
        "validation_mean"
    ].iloc[0]

    tuned_f1 = best_df.loc[
        (best_df["model"] == name) &
        (best_df["metric"] == "f1"),
        "validation_mean"
    ].iloc[0]

    comparison.append({
        "model": name,
        "initial_f1": initial_f1,
        "tuned_f1": tuned_f1,
        "improvement": tuned_f1 - initial_f1
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    tables / "tuning_comparison.csv",
    index=False
)

print("\n===== TUNING COMPARISON =====")
print(comparison_df.to_string(index=False))

# Visualization
ax = comparison_df.set_index("model")[
    ["initial_f1", "tuned_f1"]
].plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

ax.set_title("Model Performance Before and After Tuning")
ax.set_ylabel("Cross-Validation F1 Score")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    figures / "hyperparameter_tuning.png",
    dpi=300
)

plt.close()

print("\nHyperparameter tuning completed successfully.")
