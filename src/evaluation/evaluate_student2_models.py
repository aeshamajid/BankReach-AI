from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from student2_common import TABLES, training_data, oof, metrics
from student2_registry import model_for


def main():
    X, y = training_data()
    best = json.loads((TABLES / 'student2_best_hyperparameters.json').read_text())
    results, predictions = [], []
    for name in ('Random Forest', 'Logistic Regression', 'SVM'):
        for version in ('Initial', 'Tuned'):
            label = f'{name} {version}'
            model = model_for(name, best[name] if version == 'Tuned' else None)
            pred, score, fold = oof(model, X, y)
            result = {'model': label, **metrics(y, pred, score)}
            assert sum(result[key] for key in ('TN', 'FP', 'FN', 'TP')) == 3616
            results.append(result)
            predictions.append(pd.DataFrame({'model': label, 'row_index': range(len(y)),
                                'fold': fold, 'actual': y, 'predicted': pred,
                                'positive_score': score,
                                'score_type': 'decision_margin' if name == 'SVM' else 'uncalibrated_score'}))
            print(result, flush=True)
    pd.DataFrame(results).to_csv(TABLES / 'student2_model_evaluation.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(TABLES / 'student2_oof_predictions.csv', index=False)


if __name__ == '__main__':
    main()
