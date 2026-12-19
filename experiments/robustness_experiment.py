from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from config import get_cv, RANDOM_STATE
from preprocessing.pipeline import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from student2_common import TABLES, FIGURES, training_data, scores, metrics
from student2_registry import model_for
from decision_support import classify, error_cost


def corrupt(frame, train, scenario, level, seed):
    rng = np.random.default_rng(seed)
    result = frame.copy(deep=True)
    if scenario == 'missing':
        for column in result:
            mask = rng.random(len(result)) < level
            result[column] = result[column].mask(mask)
    elif scenario == 'unknown':
        for column in CATEGORICAL_FEATURES:
            result[column] = result[column].mask(rng.random(len(result)) < level, 'unseen_category')
    elif scenario in ('noise', 'shift'):
        for column in NUMERIC_FEATURES:
            before = result[column].copy()
            change = (rng.normal(0, level, len(result)) if scenario == 'noise' else level) * train[column].std()
            result[column] = before.astype(float) + change
            if column == 'age':
                result[column] = result[column].round().clip(18, 120)
            elif column in ('pdays', 'previous'):
                result[column] = result[column].round().clip(lower=0)
                if column == 'pdays':
                    result.loc[before == -1, column] = -1
    return result


def main():
    decision = json.loads((TABLES / 'student2_candidate_decision.json').read_text())
    traces = json.loads((TABLES / 'student2_nested_parameters.json').read_text())
    X, y = training_data()
    scenarios = [('clean', 0), *[('missing', x) for x in (.05, .1, .2)],
                 *[('noise', x) for x in (.05, .1, .2)], ('unknown', .1), ('unknown', .3),
                 ('shift', .5), ('shift', 1.0)]
    scores_by_scenario = {key: np.zeros(len(y)) for key in scenarios}
    for fold, (tr, va) in enumerate(get_cv().split(X, y), 1):
        params = next(t['parameters'] for t in traces if t['model'] == decision['model'] and t['outer_fold'] == fold)
        fitted = model_for(decision['model'], params).fit(X.iloc[tr], y.iloc[tr])
        for scenario, level in scenarios:
            corrupted = corrupt(X.iloc[va], X.iloc[tr], scenario, level, RANDOM_STATE + fold)
            scores_by_scenario[(scenario, level)][va] = scores(fitted, corrupted)
    results = []
    for (scenario, level), score in scores_by_scenario.items():
        result = metrics(y, classify(score, decision['threshold']), score)
        result.update(scenario=scenario, level=level, total_cost=error_cost(result['FP'], result['FN']))
        results.append(result)
    data = pd.DataFrame(results)
    data['f1_change'] = data.f1 - data.iloc[0].f1
    data.to_csv(TABLES / 'student2_robustness.csv', index=False)
    clean_score = scores_by_scenario[('clean', 0)]
    pred = classify(clean_score, decision['threshold'])
    failures = pd.DataFrame({'training_row_index': np.arange(len(y)), 'actual': y,
                             'predicted': pred, 'model_score': clean_score,
                             'distance_to_threshold': np.abs(clean_score - decision['threshold'])})
    failures['case_type'] = np.where((pred == 1) & (y == 0), 'FP',
                                    np.where((pred == 0) & (y == 1), 'FN', 'correct'))
    failures.sort_values('distance_to_threshold').to_csv(TABLES / 'student2_failure_cases.csv', index=False)
    subgroup = []
    for label, mask in [('age_under_40', X.age < 40), ('age_40_plus', X.age >= 40),
                         ('no_previous_contact', X.pdays == -1), ('previous_contact', X.pdays != -1)]:
        subgroup.append({'subgroup': label, 'records': int(mask.sum()),
                         **metrics(y[mask], pred[mask], clean_score[mask])})
    pd.DataFrame(subgroup).to_csv(TABLES / 'student2_subgroups.csv', index=False)
    data.assign(condition=data.scenario + ' ' + data.level.astype(str)).plot.bar(
        x='condition', y=['f1', 'recall', 'precision'], figsize=(12, 5), ylim=(0, 1))
    plt.tight_layout()
    plt.savefig(FIGURES / 'student2_robustness.png', dpi=150)
    plt.close()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    selected = [('clean', 0), ('missing', .2), ('noise', .2), ('unknown', .3), ('shift', 1.0)]
    for ax, condition in zip(axes.ravel(), selected):
        ConfusionMatrixDisplay.from_predictions(y, classify(scores_by_scenario[condition], decision['threshold']),
                                                ax=ax, colorbar=False)
        ax.set_title(f'{condition[0]} {condition[1]}')
    axes.ravel()[-1].axis('off')
    fig.tight_layout()
    fig.savefig(FIGURES / 'student2_robustness_confusions.png', dpi=150)
    plt.close(fig)
    print(data.to_string(index=False))


if __name__ == '__main__':
    main()
