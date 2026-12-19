"""Scaled Logistic Regression; convergence warnings are never suppressed."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from config import RANDOM_STATE
from preprocessing.pipeline import build_preprocessor
from student2_common import run_initial


def build_model(scale=True, **parameters):
    # sklearn 1.10 deprecates C: alpha=1/C preserves the course's convention.
    if 'C' in parameters:
        parameters['alpha'] = 1.0 / parameters.pop('C')
    defaults = dict(max_iter=3000, solver="lbfgs", random_state=RANDOM_STATE)
    defaults.update(parameters)
    return Pipeline([("preprocessor", build_preprocessor(scale=scale)),
                     ("classifier", LogisticRegression(**defaults))])


if __name__ == "__main__":
    run_initial(build_model(), "Logistic Regression", "student2_logistic_regression_results.csv")
