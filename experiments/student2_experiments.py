"""Controlled training-only experiments; each entry point writes separate outputs."""
from pathlib import Path
from functools import partial
import sys
import time
import warnings
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, ParameterGrid
from models.random_forest_model import build_model as forest
from models.logistic_regression_model import build_model as logistic
from models.svm_model import build_model as svm
from student2_common import (TABLES, FIGURES, SCORING, training_data,
                             evaluate_cv, save_json)
from config import get_cv, RANDOM_STATE

BUILDERS = {"Random Forest": forest, "Logistic Regression": logistic, "SVM": svm}
SPACES = {
    "Random Forest": {"classifier__n_estimators": [100, 200],
                      "classifier__max_depth": [3, 8, None],
                      "classifier__min_samples_split": [2, 10],
                      "classifier__min_samples_leaf": [1, 5],
                      "classifier__max_features": ["sqrt", 0.7],
                      "classifier__class_weight": [None, "balanced"]},
    "Logistic Regression": [
        {"classifier__alpha": [10.0, 1.0, 0.1], "classifier__l1_ratio": [0.0],
         "classifier__solver": ["lbfgs"], "classifier__class_weight": [None, "balanced"]},
        {"classifier__alpha": [10.0, 1.0, 0.1], "classifier__l1_ratio": [1.0],
         "classifier__solver": ["newton-cd-gram"], "classifier__class_weight": [None, "balanced"]}],
    "SVM": [{"classifier__C": [0.1, 1.0, 10.0], "classifier__kernel": ["rbf"],
             "classifier__gamma": ["scale", "auto"],
             "classifier__class_weight": [None, "balanced"]},
            {"classifier__C": [0.1, 1.0, 10.0], "classifier__kernel": ["linear"],
             "classifier__class_weight": [None, "balanced"]}],
}


def search_for(name, cv=None):
    options = dict(estimator=BUILDERS[name](), scoring=SCORING, refit="f1",
                   cv=get_cv() if cv is None else cv, return_train_score=True,
                   n_jobs=1, error_score="raise")
    if name == "Random Forest":
        return RandomizedSearchCV(param_distributions=SPACES[name], n_iter=12,
                                  random_state=RANDOM_STATE, **options)
    return GridSearchCV(param_grid=SPACES[name], **options)


def plot_comparison(frame, group, filename, title):
    FIGURES.mkdir(parents=True, exist_ok=True)
    wide = frame[frame.metric == 'f1'].pivot(index='model', columns=group, values='validation_mean')
    ax = wide.plot.bar(rot=0, figsize=(9, 5), ylim=(0, 1), title=title)
    ax.set_ylabel('Mean validation F1 (5 folds)')
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=160)
    plt.close()


def save_controlled_comparison(frame, group, name):
    comparison = frame.pivot(index=['model', 'metric'], columns=group, values='validation_mean')
    comparison.to_csv(TABLES / name)


def scaling():
    rows, warning_rows = [], []
    for name in ("Logistic Regression", "SVM"):
        for scale in (False, True):
            print(name, 'scale=', scale, flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                result = evaluate_cv(BUILDERS[name](scale=scale), name)
            for warning in caught:
                warning_rows.append({'model': name, 'scaled': scale,
                                     'category': warning.category.__name__, 'message': str(warning.message)})
                print(warning.category.__name__, str(warning.message), flush=True)
            result['scaling'] = 'Scaled' if scale else 'Unscaled'
            rows.append(result)
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(TABLES / 'student2_scaling_experiment.csv', index=False)
    save_controlled_comparison(data, 'scaling', 'student2_scaling_comparison.csv')
    save_json('student2_scaling_warnings.json', warning_rows)
    plot_comparison(data, 'scaling', 'student2_scaling.png', 'Controlled numerical scaling')


def selection():
    X, y = training_data()
    from sklearn.model_selection import cross_validate
    rows, features = [], []
    for name, builder in BUILDERS.items():
        for selected in (False, True):
            model = builder()
            if selected:
                model.steps.insert(1, ('selector', SelectKBest(
                    partial(mutual_info_classif, random_state=RANDOM_STATE), k=12)))
            print(name, 'selection=', selected, flush=True)
            result = evaluate_cv(model, name, X, y)
            result['selection'] = 'MI k=12' if selected else 'All features'
            rows.append(result)
            if selected:
                # Retrieve fitted selectors without ever fitting on validation rows.
                for fold, (tr, va) in enumerate(get_cv().split(X, y), 1):
                    fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
                    names = fitted['preprocessor'].get_feature_names_out()
                    features.extend({'model': name, 'fold': fold, 'feature': feature}
                                    for feature in names[fitted['selector'].get_support()])
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(TABLES / 'student2_feature_selection_experiment.csv', index=False)
    save_controlled_comparison(data, 'selection', 'student2_feature_selection_comparison.csv')
    pd.DataFrame(features).to_csv(TABLES / 'student2_selected_features.csv', index=False)
    plot_comparison(data, 'selection', 'student2_feature_selection.png', 'Mutual information selection inside folds')


def tuning():
    X, y = training_data()
    trials, best, summaries, counts = [], {}, [], []
    for name in BUILDERS:
        print('Tuning', name, flush=True)
        start = time.perf_counter()
        search = search_for(name).fit(X, y)
        elapsed = time.perf_counter() - start
        best[name] = search.best_params_
        trial = pd.DataFrame(search.cv_results_)
        trial.insert(0, 'model', name)
        trials.append(trial)
        for metric in SCORING:
            i = search.best_index_
            summaries.append({'model': name, 'metric': metric,
                              'train_mean': search.cv_results_[f'mean_train_{metric}'][i],
                              'train_std': search.cv_results_[f'std_train_{metric}'][i],
                              'validation_mean': search.cv_results_[f'mean_test_{metric}'][i],
                              'validation_std': search.cv_results_[f'std_test_{metric}'][i]})
        counts.append({'model': name, 'configurations': len(trial),
                       'search_space_size': len(ParameterGrid(SPACES[name])),
                       'cv_fits': len(trial) * 5, 'refit_fits': 1, 'seconds': elapsed,
                       'best_f1': search.best_score_})
        print(counts[-1], best[name], flush=True)
    pd.concat(trials, ignore_index=True).to_csv(TABLES / 'student2_hyperparameter_trials.csv', index=False)
    save_json('student2_best_hyperparameters.json', best)
    save_json('student2_search_summary.json', counts)
    tuned = pd.DataFrame(summaries)
    tuned.to_csv(TABLES / 'student2_tuned_model_results.csv', index=False)
    initial = pd.concat([pd.read_csv(TABLES / f'student2_{stem}_results.csv') for stem in
                         ('random_forest', 'logistic_regression', 'svm')], ignore_index=True)
    initial['version'], tuned['version'] = 'Initial', 'Tuned'
    comparison = pd.concat([initial, tuned], ignore_index=True)
    comparison.to_csv(TABLES / 'student2_tuning_comparison.csv', index=False)
    plot_comparison(comparison, 'version', 'student2_tuning.png', 'Initial versus tuned (selection folds; optimistic)')


def complexity():
    settings = {'Random Forest': ('max_depth', [1, 2, 3, 5, 8, 15, None]),
                'Logistic Regression': ('C', [0.001, 0.01, 0.1, 1, 10, 100]),
                'SVM': ('C', [0.001, 0.01, 0.1, 1, 10, 100])}
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, (parameter, values)) in zip(axes, settings.items()):
        train, val = [], []
        for value in values:
            print('Complexity', name, parameter, value, flush=True)
            result = evaluate_cv(BUILDERS[name](**{parameter: value}), name)
            result['parameter'], result['value'] = parameter, str(value)
            rows.append(result)
            f1 = result[result.metric == 'f1'].iloc[0]
            train.append(f1.train_mean)
            val.append(f1.validation_mean)
        ax.plot(range(len(values)), train, 'o-', label='Training F1')
        ax.plot(range(len(values)), val, 'o-', label='Validation F1')
        ax.set(xticks=range(len(values)), xticklabels=[str(v) for v in values],
               title=name, xlabel=parameter, ylabel='F1', ylim=(0, 1))
        ax.legend()
    pd.concat(rows, ignore_index=True).to_csv(TABLES / 'student2_model_complexity.csv', index=False)
    plt.tight_layout()
    plt.savefig(FIGURES / 'student2_model_complexity.png', dpi=160)
    plt.close()
