
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import RANDOM_STATE, TEST_SIZE, CV_FOLDS, get_cv

from preprocessing.pipeline import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor
)

from models.knn_scratch import KNNFromScratch


@pytest.fixture
def training_data():
    return pd.read_csv(
        ROOT / "data" / "processed" / "train.csv"
    )


# =====================================
# Configuration Tests
# =====================================

def test_random_state():
    assert RANDOM_STATE == 42


def test_holdout_ratio():
    assert TEST_SIZE == 0.20


def test_cv_folds():
    assert CV_FOLDS == 5
    assert get_cv().get_n_splits() == 5


# =====================================
# Dataset Tests
# =====================================

def test_training_size(training_data):
    assert len(training_data) == 3616


def test_target_encoding(training_data):
    assert set(training_data["y"].unique()) == {0, 1}


def test_class_distribution(training_data):
    counts = training_data["y"].value_counts()

    assert counts[0] == 3199
    assert counts[1] == 417


def test_no_duplicate_training_records(training_data):
    assert training_data.duplicated().sum() == 0


def test_stratified_split_configuration():
    X = np.arange(1000).reshape(-1, 1)
    y = np.array([0] * 900 + [1] * 100)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    assert len(X_train) == 800
    assert len(X_test) == 200

    assert np.isclose(y_train.mean(), 0.10)
    assert np.isclose(y_test.mean(), 0.10)

    assert not set(X_train.ravel()).intersection(
        X_test.ravel()
    )


# =====================================
# Leakage Prevention Tests
# =====================================

def test_excluded_features():
    excluded = {
        "duration",
        "campaign",
        "contact",
        "day",
        "month",
        "y"
    }

    assert excluded.isdisjoint(FEATURES)


def test_duration_removed(training_data):
    assert "duration" not in training_data.columns


def test_feature_count():
    assert len(FEATURES) == 11
    assert len(set(FEATURES)) == 11
    assert len(NUMERIC_FEATURES) == 4
    assert len(CATEGORICAL_FEATURES) == 7


# =====================================
# Preprocessing Tests
# =====================================

def test_preprocessing_output(training_data):
    X = training_data[FEATURES]

    preprocessor = build_preprocessor(scale=True)
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape == (3616, 33)
    assert np.isfinite(transformed).all()


def test_scaled_numeric_features(training_data):
    X = training_data[FEATURES]

    preprocessor = build_preprocessor(scale=True)
    transformed = preprocessor.fit_transform(X)

    numeric_output = transformed[:, :4]

    assert np.allclose(
        numeric_output.mean(axis=0),
        0,
        atol=1e-7
    )

    assert np.allclose(
        numeric_output.std(axis=0),
        1,
        atol=1e-7
    )


def test_unscaled_numeric_features(training_data):
    X = training_data[FEATURES]

    preprocessor = build_preprocessor(scale=False)
    transformed = preprocessor.fit_transform(X)

    assert np.allclose(
        transformed[:, :4],
        X[NUMERIC_FEATURES].to_numpy()
    )


def test_missing_numeric_value(training_data):
    X = training_data[FEATURES]

    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    sample = X.iloc[[0]].copy()
    sample["balance"] = np.nan

    transformed = preprocessor.transform(sample)

    assert np.isfinite(transformed).all()


def test_missing_categorical_value(training_data):
    X = training_data[FEATURES]

    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    sample = X.iloc[[0]].copy()
    sample["job"] = np.nan

    transformed = preprocessor.transform(sample)

    assert np.isfinite(transformed).all()


def test_unseen_category(training_data):
    X = training_data[FEATURES]

    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    sample = X.iloc[[0]].copy()
    sample["job"] = "new_unseen_job"

    transformed = preprocessor.transform(sample)

    assert transformed.shape == (1, 33)
    assert np.isfinite(transformed).all()


def test_preprocessor_uses_training_statistics(training_data):
    X = training_data[FEATURES]

    fit_data = X.iloc[:100].copy()
    validation_data = X.iloc[100:110].copy()

    preprocessor = build_preprocessor()
    preprocessor.fit(fit_data)

    scaler = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    original_mean = scaler.mean_.copy()

    validation_data["balance"] = 1000000

    preprocessor.transform(validation_data)

    assert np.allclose(
        scaler.mean_,
        original_mean
    )

    assert np.allclose(
        scaler.mean_,
        fit_data[NUMERIC_FEATURES].mean().to_numpy()
    )


# =====================================
# KNN From Scratch Tests
# =====================================

def test_euclidean_distance():
    model = KNNFromScratch(k=1)

    model.fit(
        [[0, 0], [3, 4]],
        [0, 1]
    )

    distances = model.euclidean_distance(
        np.array([0, 0])
    )

    assert np.allclose(distances, [0, 5])


def test_knn_predictions():
    X = [[1, 2], [2, 3], [3, 4],
         [8, 8], [9, 9], [10, 10]]

    y = [0, 0, 0, 1, 1, 1]

    model = KNNFromScratch(k=3)
    model.fit(X, y)

    predictions = model.predict(
        [[2, 2], [9, 8]]
    )

    assert np.array_equal(predictions, [0, 1])


def test_knn_class_scores():
    model = KNNFromScratch(k=3)

    model.fit(
        [[0], [1], [2]],
        [0, 1, 1]
    )

    scores = model.predict_proba([[1]])

    assert np.allclose(scores, [[1/3, 2/3]])
    assert np.allclose(scores.sum(axis=1), 1)


@pytest.mark.parametrize("k", [0, -1, 10])
def test_invalid_k(k):
    model = KNNFromScratch(k=k)

    with pytest.raises(ValueError):
        model.fit([[1], [2]], [0, 1])


def test_sklearn_agreement():
    rng = np.random.default_rng(42)

    X = rng.random((100, 4))
    y = rng.integers(0, 2, size=100)

    X_new = rng.random((20, 4))

    scratch = KNNFromScratch(k=5)
    scratch.fit(X, y)

    library = KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean",
        weights="uniform",
        algorithm="brute"
    )

    library.fit(X, y)

    assert np.array_equal(
        scratch.predict(X_new),
        library.predict(X_new)
    )

    assert np.allclose(
        scratch.predict_proba(X_new),
        library.predict_proba(X_new)
    )


# =====================================
# Cross-Validation Tests
# =====================================

def test_cv_no_overlap(training_data):
    X = training_data[FEATURES]
    y = training_data["y"]

    validation_indices = []

    for train_idx, val_idx in get_cv().split(X, y):

        assert len(
            np.intersect1d(train_idx, val_idx)
        ) == 0

        validation_indices.extend(val_idx)

    assert sorted(validation_indices) == list(
        range(len(X))
    )


def test_cv_stratification(training_data):
    X = training_data[FEATURES]
    y = training_data["y"]

    original_ratio = y.mean()

    for train_idx, val_idx in get_cv().split(X, y):

        train_ratio = y.iloc[train_idx].mean()
        val_ratio = y.iloc[val_idx].mean()

        assert abs(train_ratio - original_ratio) < 0.005
        assert abs(val_ratio - original_ratio) < 0.005


def test_cv_reproducibility(training_data):
    X = training_data[FEATURES]
    y = training_data["y"]

    first = list(get_cv().split(X, y))
    second = list(get_cv().split(X, y))

    for (train1, val1), (train2, val2) in zip(
        first, second
    ):
        assert np.array_equal(train1, train2)
        assert np.array_equal(val1, val2)
