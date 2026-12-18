from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss
from decision_support import classify, error_cost
from student2_common import TABLES, FIGURES, metrics, save_json


def main():
    data = pd.read_csv(TABLES / 'student2_nested_predictions.csv')
    rows, choices, calibration = [], [], []
    for name, frame in data.groupby('model', sort=False):
        score = frame.positive_score.to_numpy()
        default = 0.0 if name == 'SVM' else 0.5
        thresholds = np.unique(np.r_[np.quantile(score, np.linspace(0, 1, 201)), default,
                                      np.nextafter(score.max(), np.inf)])
        for threshold in thresholds:
            result = metrics(frame.actual, classify(score, threshold), score)
            for cost_fn in (1, 3, 5):
                rows.append({'model': name, 'threshold': float(threshold), 'cost_fn': cost_fn,
                             'total_cost': error_cost(result['FP'], result['FN'], 1, cost_fn), **result})
        model_rows = pd.DataFrame(rows)
        for cost_fn in (1, 3, 5):
            candidates = model_rows[(model_rows.model == name) & (model_rows.cost_fn == cost_fn)]
            best = candidates.sort_values(['total_cost', 'f1', 'threshold'], ascending=[True, False, False]).iloc[0]
            choices.append({**best.to_dict(), 'default_threshold': default,
                            'score_type': frame.score_type.iloc[0]})
        if name != 'SVM':
            calibration.append({'model': name, 'brier_score': brier_score_loss(frame.actual, score),
                                'status': 'uncalibrated; descriptive OOF diagnostic, not calibrated probability'})
    results = pd.DataFrame(rows)
    results.to_csv(TABLES / 'student2_threshold_trials.csv', index=False)
    pd.DataFrame(choices).to_csv(TABLES / 'student2_threshold_choices.csv', index=False)
    save_json('student2_calibration_diagnostics.json', calibration)
    # Fixed model-selection rule: highest nested default-threshold pooled F1.
    comparison = pd.read_csv(TABLES / 'student2_nested_comparison.csv')
    name = comparison.sort_values(['f1', 'average_precision', 'model'], ascending=[False, False, True]).iloc[0].model
    chosen = next(row for row in choices if row['model'] == name and row['cost_fn'] == 3)
    save_json('student2_candidate_decision.json', {
        'model': name, 'threshold': chosen['threshold'], 'score_type': chosen['score_type'],
        'cost_fp': 1, 'cost_fn': 3,
        'model_rule': 'Highest nested outer pooled F1 at model default; AP breaks ties',
        'threshold_rule': 'Lowest FP+3FN cost among 201 score-quantile grid thresholds plus default/endpoints; F1 then higher threshold break ties',
        'limitations': 'Model/threshold selection across outer predictions remains adaptive. '
                        'Outer CV evaluates inner tuning, not the entire model-and-threshold selection. '
                        'Final independent holdout is reserved for the frozen decision.'})
    selected = results[(results.model == name) & (results.cost_fn == 3)].sort_values('threshold')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for metric in ('precision', 'recall', 'f1'):
        axes[0].plot(selected.threshold, selected[metric], label=metric)
    axes[0].legend()
    axes[0].set(xlabel='Decision threshold', ylabel='Validation metric', title=name)
    axes[1].plot(selected.threshold, selected.total_cost)
    axes[1].set(xlabel='Decision threshold', ylabel='Hypothetical FP + 3 FN cost')
    for ax in axes:
        ax.axvline(chosen['threshold'], linestyle='--', color='gray')
    fig.tight_layout()
    fig.savefig(FIGURES / 'student2_thresholds.png', dpi=160)
    plt.close(fig)
    ax = pd.read_csv(TABLES / 'student2_error_costs.csv').pivot(index='model', columns='cost_fn', values='average_cost').plot.bar(figsize=(10, 5))
    ax.set_ylabel('Average hypothetical cost per customer')
    plt.tight_layout()
    plt.savefig(FIGURES / 'student2_error_costs.png', dpi=150)
    plt.close()
    print(chosen)


if __name__ == '__main__':
    main()
