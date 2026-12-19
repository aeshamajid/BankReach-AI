"""Freeze training-derived selection. Commit and push outputs before final evaluation."""
import json
import platform
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from student2_common import ROOT, TABLES, training_data, save_json, sha256
from student2_registry import model_for
from preprocessing.pipeline import FEATURES
from config import RANDOM_STATE


def main():
    import sys
    sys.path.insert(0, str(ROOT / 'src/evaluation'))
    from compare_all_models import nested_search
    decision = json.loads((TABLES / 'student2_candidate_decision.json').read_text())
    if (TABLES / 'student2_final_test_metrics.json').exists():
        raise RuntimeError('Final test already evaluated; selection cannot be changed.')
    name = decision['model']
    if name in ('Random Forest', 'Logistic Regression', 'SVM'):
        parameters = json.loads((TABLES / 'student2_best_hyperparameters.json').read_text())[name]
    elif name == 'Baseline':
        parameters = {}
    else:
        from config import get_cv
        X, y = training_data()
        parameters = nested_search(name, get_cv()).fit(X, y).best_params_
    configuration = {**decision, 'parameters': parameters, 'input_features': FEATURES,
                     'random_state': RANDOM_STATE, 'python': platform.python_version(),
                     'training_sha256': sha256(ROOT / 'data/processed/train.csv'),
                     'preprocessing': 'Original shared pipeline, fold-specific fitting; all 11 original features',
                     'calibration': 'None. Outputs are explicitly labelled model scores, not calibrated probabilities.',
                     'selection_evidence': ['student2_nested_comparison.csv', 'student2_threshold_choices.csv',
                                            'student2_robustness.csv'],
                     'freeze_status': 'Must be committed and pushed before final evaluation'}
    comparison = pd.read_csv(TABLES / 'student2_nested_comparison.csv')
    costs = pd.read_csv(TABLES / 'student2_threshold_choices.csv')
    scenario = costs[costs.cost_fn == 3].sort_values(['total_cost', 'model'])
    selected_cost = scenario[scenario.model == name].iloc[0]
    configuration['selection_tradeoff'] = {
        'best_cost_model_under_1_to_3': str(scenario.iloc[0].model),
        'best_validation_cost': float(scenario.iloc[0].total_cost),
        'selected_model_validation_cost': float(selected_cost.total_cost),
        'reason': 'Model family follows the predeclared nested default-F1 rule; costs set its threshold. '
                  'This is not a claim that the selected family minimizes every hypothetical cost. '
                  'Small validation differences are not statistical proof of superiority.'}
    save_json('student2_frozen_selection.json', configuration)
    text = '# Frozen final model selection\n\n'
    text += 'Selected using training-derived validation only. No final test metrics were used.\n\n'
    text += '```json\n' + json.dumps(configuration, indent=2) + '\n```\n\n'
    text += ('Rule: highest nested default-threshold pooled F1 (AP tie-break). '
             'The hypothetical FP=1, FN=3 cost expresses a preference to avoid missed subscribers. '
             'The threshold minimizes this validation cost. Robustness results are stress tests, '
             'not evidence of future production performance. The nested score protects against '
             'inner hyperparameter leakage; selecting a model and threshold on these outer scores '
             'still introduces selection optimism. Only the frozen holdout evaluation is independent.\n')
    text += '\nActual nested evidence:\n\n```text\n' + comparison.to_string(index=False) + '\n```\n\n'
    text += 'The cost comparison and selection tradeoff are explicitly recorded in the JSON above. '
    text += 'No claim is made that one family wins all metrics or all cost scenarios.\n'
    (ROOT / 'docs/final_model_selection.md').write_text(text, encoding='utf8')
    print(json.dumps(configuration, indent=2))


if __name__ == '__main__':
    main()
