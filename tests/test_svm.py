from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.svm_model import build_model
from student2_common import training_data, scores


def test_svm_margin_default_threshold_matches_predictions():
    X, y = training_data()
    model = build_model().fit(X.iloc[:400], y.iloc[:400])
    score = scores(model, X.iloc[400:420])
    assert score.shape == (20,) and np.isfinite(score).all()
    assert np.array_equal((score >= 0).astype(int), model.predict(X.iloc[400:420]))
    assert not hasattr(model, 'predict_proba')
