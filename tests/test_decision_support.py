from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from decision_support import classify, error_cost, validate_customers, predict_customers
from student2_common import ROOT, training_data
from models.random_forest_model import build_model


@pytest.fixture
def customers():
    return pd.read_csv(ROOT / 'examples/student2_customers.csv')


def test_threshold_boundary_and_cost():
    assert classify([.1, .3, .6], .3).tolist() == [0, 1, 1]
    assert error_cost(4, 2, 1, 3) == 10


@pytest.mark.parametrize('score,threshold', [([np.nan], .5), ([np.inf], .5), ([.2], np.nan)])
def test_invalid_threshold_scores(score, threshold):
    with pytest.raises(ValueError):
        classify(score, threshold)


@pytest.mark.parametrize('values', [(-1, 2, 1, 3), (1, 1, -2, 3), (1, np.nan, 1, 3)])
def test_invalid_costs(values):
    with pytest.raises(ValueError):
        error_cost(*values)


def test_negative_balance_sentinel_missing_unknown(customers):
    customers.loc[0, 'balance'] = -500
    customers.loc[1, 'age'] = np.nan
    customers.loc[2, 'job'] = 'previously_unseen'
    valid = validate_customers(customers)
    assert valid.loc[0, 'balance'] == -500 and valid.loc[0, 'pdays'] == -1
    assert pd.isna(valid.loc[1, 'age']) and valid.loc[2, 'job'] == 'previously_unseen'


@pytest.mark.parametrize('column,value', [('age', 17), ('age', 130), ('age', 30.5),
                                         ('pdays', -2), ('previous', -1), ('balance', np.inf),
                                         ('balance', 'invalid'), ('loan', 9)])
def test_invalid_inputs(customers, column, value):
    customers[column] = customers[column].astype(object)
    customers.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_customers(customers)


def test_missing_extra_and_empty_columns(customers):
    for invalid in (customers.drop(columns=['job']), customers.assign(duration=5), customers.iloc[:0]):
        with pytest.raises(ValueError):
            validate_customers(invalid)


def test_serialization_batch_ranking_and_missing(customers, tmp_path):
    import joblib
    X, y = training_data()
    model = build_model(n_estimators=10, max_depth=4).fit(X.iloc[:300], y.iloc[:300])
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    loaded = joblib.load(path)
    customers['balance'] = np.nan
    a = predict_customers(model, {'threshold': .2}, customers)
    b = predict_customers(loaded, {'threshold': .2}, customers)
    pd.testing.assert_frame_equal(a, b)
    assert a.priority_rank.tolist() == [1, 2, 3]
    assert a.model_score.is_monotonic_decreasing
    assert set(a.customer_row) == {1, 2, 3}


def test_training_loader_never_reads_holdout(monkeypatch):
    original = pd.read_csv
    def guarded(path, *args, **kwargs):
        assert Path(path).name != 'test.csv'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_csv', guarded)
    X, y = training_data()
    assert len(X) == len(y) == 3616


def test_synthetic_examples_are_not_training_records(customers):
    X, _ = training_data()
    assert customers.merge(X, how='inner', on=list(X.columns)).empty


def test_robustness_preserves_sentinel_and_original(customers):
    sys.path.insert(0, str(ROOT / 'experiments'))
    from robustness_experiment import corrupt
    before = customers.copy(deep=True)
    changed = corrupt(customers, customers, 'noise', .2, 42)
    pd.testing.assert_frame_equal(customers, before)
    assert (changed.loc[before.pdays == -1, 'pdays'] == -1).all()
    assert (changed.previous >= 0).all()
