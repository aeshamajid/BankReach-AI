"""Integrated descriptive OOF comparison and independent inner-search outer CV."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from config import get_cv, RANDOM_STATE
from student2_common import TABLES, FIGURES, SCORING, training_data, scores, metrics, save_json
from student2_registry import model_for, OTHER_SPACES
from student2_experiments import search_for


def nested_search(name, inner):
    if name in ('Random Forest', 'Logistic Regression', 'SVM'):
        return search_for(name, cv=inner)
    return GridSearchCV(model_for(name), OTHER_SPACES[name], cv=inner, scoring=SCORING,
                        refit='f1', n_jobs=1, error_score='raise')


def plots(evaluation, predictions, prefix):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, data in predictions.groupby('model', sort=False):
        RocCurveDisplay.from_predictions(data.actual, data.positive_score, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(data.actual, data.positive_score, name=name, ax=axes[1])
        fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(data.actual, data.predicted, ax=ax_cm, colorbar=False)
        ax_cm.set_title(name)
        fig_cm.tight_layout()
        slug = name.lower().replace(' ', '_')
        fig_cm.savefig(FIGURES / f'{prefix}_{slug}_confusion.png', dpi=140)
        plt.close(fig_cm)
    axes[1].axhline(417/3616, color='gray', linestyle='--', label='Class prevalence')
    fig.tight_layout()
    fig.savefig(FIGURES / f'{prefix}_curves.png', dpi=150)
    plt.close(fig)
    ax = evaluation.set_index('model')[list(SCORING)].plot.bar(figsize=(15, 6), rot=35, ylim=(0, 1))
    ax.set_ylabel('Pooled validation metric')
    plt.tight_layout()
    plt.savefig(FIGURES / f'{prefix}_comparison.png', dpi=150)
    plt.close()


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    if '--nested-only' not in sys.argv:
        descriptive = pd.concat([pd.read_csv(TABLES / 'aesha_model_evaluation.csv'),
                                 pd.read_csv(TABLES / 'student2_model_evaluation.csv')], ignore_index=True)
        predictions = pd.concat([pd.read_csv(TABLES / 'aesha_oof_predictions.csv'),
                                 pd.read_csv(TABLES / 'student2_oof_predictions.csv')], ignore_index=True)
        descriptive.to_csv(TABLES / 'student2_all_model_comparison.csv', index=False)
        plots(descriptive, predictions, 'student2_all_models')
    if '--descriptive-only' in sys.argv:
        return
    X, y = training_data()
    results, outer_predictions, traces = [], [], []
    for name in ('Baseline', 'KNN', 'Naive Bayes', 'Decision Tree', 'Random Forest', 'Logistic Regression', 'SVM'):
        pred, score, folds = np.zeros(len(y), int), np.zeros(len(y)), np.zeros(len(y), int)
        for fold, (tr, va) in enumerate(get_cv().split(X, y), 1):
            print('Nested CV', name, 'outer fold', fold, flush=True)
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
            if name == 'Baseline':
                model, params = model_for(name).fit(X.iloc[tr], y.iloc[tr]), {}
            else:
                search = nested_search(name, inner).fit(X.iloc[tr], y.iloc[tr])
                model, params = search.best_estimator_, search.best_params_
            pred[va] = model.predict(X.iloc[va])
            score[va], folds[va] = scores(model, X.iloc[va]), fold
            traces.append({'model': name, 'outer_fold': fold, 'parameters': params,
                           'outer_train_rows': len(tr), 'outer_validation_rows': len(va)})
        results.append({'model': name, **metrics(y, pred, score)})
        outer_predictions.append(pd.DataFrame({'model': name, 'row_index': range(len(y)),
                                 'fold': folds, 'actual': y, 'predicted': pred,
                                 'positive_score': score,
                                 'score_type': 'decision_margin' if name == 'SVM' else 'uncalibrated_score'}))
        print(results[-1], flush=True)
    summary, outputs = pd.DataFrame(results), pd.concat(outer_predictions, ignore_index=True)
    summary.to_csv(TABLES / 'student2_nested_comparison.csv', index=False)
    outputs.to_csv(TABLES / 'student2_nested_predictions.csv', index=False)
    save_json('student2_nested_parameters.json', traces)
    plots(summary, outputs, 'student2_nested')


if __name__ == '__main__':
    main()
