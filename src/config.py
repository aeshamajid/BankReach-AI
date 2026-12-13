from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


def get_cv():
    return StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


if __name__ == "__main__":
    print("Random state:", RANDOM_STATE)
    print("Test size:", TEST_SIZE)
    print("CV folds:", CV_FOLDS)
    print("Scoring metrics:", list(SCORING.keys()))
    print("Cross-validation:", get_cv())