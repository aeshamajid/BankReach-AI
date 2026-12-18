from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.random_forest_model import build_model
from student2_common import training_data, scores


def test_rf_reproducible_predictions_and_scores():
    X, y = training_data()
    a = build_model(n_estimators=12, max_depth=3).fit(X.iloc[:300], y.iloc[:300])
    b = clone(a).fit(X.iloc[:300], y.iloc[:300])
    assert np.array_equal(a.predict(X.iloc[300:320]), b.predict(X.iloc[300:320]))
    value = scores(a, X.iloc[300:320])
    assert value.shape == (20,) and np.isfinite(value).all()
    assert ((value >= 0) & (value <= 1)).all()


def test_rf_missing_and_unknown_do_not_refit_preprocessing():
    X, y = training_data()
    model = build_model(n_estimators=8).fit(X.iloc[:200], y.iloc[:200])
    sample = X.iloc[[250]].copy()
    sample['balance'] = np.nan
    sample['job'] = 'unseen'
    before = model['preprocessor'].transformers_[0][1]['imputer'].statistics_.copy()
    assert model.predict(sample).shape == (1,)
    assert np.array_equal(before, model['preprocessor'].transformers_[0][1]['imputer'].statistics_)
    assert 'scaler' not in model['preprocessor'].transformers_[0][1].named_steps
