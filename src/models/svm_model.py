"""Scaled SVC with decision margins, not purported probabilities."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from config import RANDOM_STATE
from preprocessing.pipeline import build_preprocessor
from student2_common import run_initial


def build_model(scale=True, **parameters):
    # Leave deprecated probability unset; SVC defaults to decision margins.
    defaults = dict(kernel="rbf", random_state=RANDOM_STATE)
    defaults.update(parameters)
    return Pipeline([("preprocessor", build_preprocessor(scale=scale)),
                     ("classifier", SVC(**defaults))])


if __name__ == "__main__":
    run_initial(build_model(), "SVM", "student2_svm_results.csv")
