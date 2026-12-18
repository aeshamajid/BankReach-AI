from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.logistic_regression_model import build_model
from student2_common import training_data, scores


def test_lr_convergence_shape_and_probabilities():
    X, y = training_data()
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = build_model().fit(X.iloc[:600], y.iloc[:600])
    prediction = model.predict(X.iloc[600:620])
    score = scores(model, X.iloc[600:620])
    assert prediction.shape == score.shape == (20,)
    assert np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
    assert 'scaler' in model['preprocessor'].named_transformers_['numeric'].named_steps
