"""Random Forest on the original training split and shared preprocessing."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from config import RANDOM_STATE
from preprocessing.pipeline import build_preprocessor
from student2_common import run_initial


def build_model(**parameters):
    defaults = dict(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1)
    defaults.update(parameters)
    return Pipeline([("preprocessor", build_preprocessor(scale=False)),
                     ("classifier", RandomForestClassifier(**defaults))])


if __name__ == "__main__":
    run_initial(build_model(), "Random Forest", "student2_random_forest_results.csv")
