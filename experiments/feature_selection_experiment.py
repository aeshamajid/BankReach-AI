
from pathlib import Path
import sys
from functools import partial

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate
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

K_BEST = 12

# Model configurations
models = {
    "KNN": (
        KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="uniform"
        ),
        True
    ),
    "Naive Bayes": (
        GaussianNB(),
        False
    ),
    "Decision Tree": (
        DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ),
        False
    )
}

# Evaluation metrics
scoring = SCORING.copy()

scoring["precision"] = make_scorer(
    precision_score,
    zero_division=0
)

# Reproducible feature selection
mi_score = partial(
    mutual_info_classif,
    random_state=RANDOM_STATE
)

results = []
selected_features = []

for model_name, (classifier, scale) in models.items():

    for selection in ["All Features", "Selected Features"]:

        steps = [
            (
                "preprocessor",
                build_preprocessor(scale=scale)
            )
        ]

        if selection == "Selected Features":

            steps.append((
                "selector",
                SelectKBest(
                    score_func=mi_score,
                    k=K_BEST
                )
            ))

        steps.append(
            ("classifier", classifier)
        )

        model = Pipeline(steps)

        scores = cross_validate(
            model,
            X,
            y,
            cv=get_cv(),
            scoring=scoring,
            return_train_score=True,
            return_estimator=True
        )

        print(
            f"\n===== {model_name} | "
            f"{selection} ====="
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
                "experiment": selection,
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

        # Record selected features in each fold
        if selection == "Selected Features":

            for fold, estimator in enumerate(
                scores["estimator"], start=1
            ):

                names = estimator.named_steps[
                    "preprocessor"
                ].get_feature_names_out()

                mask = estimator.named_steps[
                    "selector"
                ].get_support()

                for feature in names[mask]:

                    selected_features.append({
                        "model": model_name,
                        "fold": fold,
                        "feature": feature
                    })

# Output directories
tables = ROOT / "results/tables"
figures = ROOT / "results/figures"

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    tables / "feature_selection_experiment.csv",
    index=False
)

pd.DataFrame(selected_features).to_csv(
    tables / "selected_features.csv",
    index=False
)

# Comparison table
comparison = results_df.pivot(
    index=["model", "metric"],
    columns="experiment",
    values="validation_mean"
)

comparison["difference"] = (
    comparison["Selected Features"] -
    comparison["All Features"]
)

comparison.to_csv(
    tables / "feature_selection_comparison.csv"
)

print("\n===== FEATURE SELECTION COMPARISON =====")
print(comparison.to_string())

# F1 comparison visualization
f1_results = results_df[
    results_df["metric"] == "f1"
]

chart = f1_results.pivot(
    index="model",
    columns="experiment",
    values="validation_mean"
)

ax = chart.plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

ax.set_title("Feature Selection Impact on F1 Score")
ax.set_ylabel("Validation F1 Score")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    figures / "feature_selection_experiment.png",
    dpi=300
)

plt.close()

print("\nFeature selection experiment completed successfully.")
