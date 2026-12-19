"""Pure decision functions shared by experiments and the application."""
import numpy as np
import pandas as pd
from preprocessing.pipeline import FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES

CATEGORIES = {
    'job': ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
            'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'],
    'marital': ['divorced', 'married', 'single', 'unknown'],
    'education': ['primary', 'secondary', 'tertiary', 'unknown'],
    'default': ['no', 'yes', 'unknown'], 'housing': ['no', 'yes', 'unknown'],
    'loan': ['no', 'yes', 'unknown'], 'poutcome': ['failure', 'other', 'success', 'unknown']}


def classify(score, threshold):
    values = np.asarray(score, dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(threshold):
        raise ValueError('Scores and threshold must be finite.')
    return (values >= threshold).astype(int)


def error_cost(fp, fn, cost_fp=1, cost_fn=3):
    values = np.asarray([fp, fn, cost_fp, cost_fn], float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Error counts and costs must be finite and non-negative.')
    return float(fp * cost_fp + fn * cost_fn)


def validate_customers(frame):
    if frame.empty:
        raise ValueError('Provide at least one customer.')
    if frame.columns.duplicated().any():
        raise ValueError('Duplicate column names are not supported.')
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(missing))
    unexpected = sorted(set(frame.columns) - set(FEATURES))
    if unexpected:
        raise ValueError('Unexpected columns (including target/leakage fields): ' + ', '.join(unexpected))
    data = frame[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        original = data[column].replace(r'^\s*$', np.nan, regex=True)
        numeric = pd.to_numeric(original, errors='coerce')
        if (original.notna() & numeric.isna()).any() or np.isinf(numeric.dropna()).any():
            raise ValueError(f'{column}: use finite numbers or missing values.')
        if column in ('age', 'pdays', 'previous') and (numeric.dropna() % 1 != 0).any():
            raise ValueError(f'{column}: use whole numbers.')
        if column == 'age' and ((numeric.dropna() < 18) | (numeric.dropna() > 120)).any():
            raise ValueError('age: expected 18 to 120 years.')
        if column == 'previous' and (numeric.dropna() < 0).any():
            raise ValueError('previous: must be non-negative.')
        if column == 'pdays' and ((numeric.dropna() < 0) & (numeric.dropna() != -1)).any():
            raise ValueError('pdays: use -1 for no previous contact, or a non-negative number.')
        data[column] = numeric.astype(float)
    for column in CATEGORICAL_FEATURES:
        values = data[column]
        if values.dropna().map(lambda value: not isinstance(value, str)).any():
            raise ValueError(f'{column}: use text categories or missing values.')
        data[column] = values.astype(object).map(
            lambda value: np.nan if pd.isna(value) or not str(value).strip() else str(value).strip().lower())
    return data


def predict_customers(model, metadata, frame):
    from student2_common import scores
    data = validate_customers(frame)
    score = scores(model, data)
    predicted = classify(score, metadata['threshold'])
    result = pd.DataFrame({'customer_row': np.arange(1, len(data) + 1), 'model_score': score,
                           'predicted_class': predicted, 'decision_threshold': metadata['threshold'],
                           'recommendation': np.where(predicted == 1, 'Prioritize contact', 'Lower priority')})
    result['priority_rank'] = result.model_score.rank(method='first', ascending=False).astype(int)
    return result.sort_values('priority_rank').reset_index(drop=True)
