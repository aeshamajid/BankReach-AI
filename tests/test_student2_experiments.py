from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from functools import partial
from config import get_cv
from student2_common import training_data, metrics
from models.random_forest_model import build_model
from student2_experiments import search_for


def test_feature_selection_fold_fit_and_shape():
    X, y = training_data()
    tr, va = next(get_cv().split(X, y))
    model = build_model(n_estimators=8)
    model.steps.insert(1, ('selector', SelectKBest(partial(mutual_info_classif, random_state=42), k=12)))
    model.fit(X.iloc[tr], y.iloc[tr])
    assert model['selector'].get_support().sum() == 12
    before = model['selector'].scores_.copy()
    assert model.predict(X.iloc[va[:3]]).shape == (3,)
    assert np.array_equal(model['selector'].scores_, before)


def test_search_keeps_preprocessing_inside_and_uses_five_folds():
    for name in ('Random Forest', 'Logistic Regression', 'SVM'):
        search = search_for(name)
        assert search.cv.get_n_splits() == 5
        assert 'preprocessor' in search.estimator.named_steps
        assert search.refit == 'f1'
        assert search.error_score == 'raise'


def test_confusion_matrix_includes_every_record():
    result = metrics([0, 0, 1, 1], [0, 1, 0, 1], [.1, .6, .3, .9])
    assert [result[k] for k in ('TN', 'FP', 'FN', 'TP')] == [1, 1, 1, 1]
