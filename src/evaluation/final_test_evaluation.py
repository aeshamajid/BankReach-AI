"""One final evaluation, guarded by committed, remotely pushed frozen decisions."""
from pathlib import Path
import json
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from student2_common import ROOT, TABLES, FIGURES, scores, metrics, save_json, sha256
from decision_support import classify, error_cost
from train_final_model import train


def require_frozen_commit():
    def git(*arguments):
        return subprocess.check_output(['git', *arguments], cwd=ROOT)
    path = 'results/tables/student2_frozen_selection.json'
    committed = git('show', 'HEAD:' + path)
    if committed.replace(b'\r\n', b'\n') != (ROOT / path).read_bytes().replace(b'\r\n', b'\n'):
        raise RuntimeError('Frozen configuration differs from committed version.')
    doc = 'docs/final_model_selection.md'
    if git('show', 'HEAD:' + doc).replace(b'\r\n', b'\n') != (ROOT / doc).read_bytes().replace(b'\r\n', b'\n'):
        raise RuntimeError('Selection justification is not committed.')
    branch = git('branch', '--show-current').decode().strip()
    if branch != 'feature/student2-models-evaluation-app':
        raise RuntimeError('Final evaluation requires the authorized feature branch.')
    head = git('rev-parse', 'HEAD').decode().strip()
    remote = git('ls-remote', 'origin', 'refs/heads/' + branch).decode().split()[0]
    if head != remote:
        raise RuntimeError('Push frozen decisions to GitHub before evaluating test data.')
    return head


def main():
    output = TABLES / 'student2_final_test_metrics.json'
    if output.exists():
        raise FileExistsError('Final test evidence already exists; do not rerun or tune against it.')
    frozen_commit = require_frozen_commit()
    model, metadata = train()
    test_path = ROOT / 'data/processed/test.csv'
    before = sha256(test_path)
    data = pd.read_csv(test_path)
    assert len(data) == 905 and data.y.value_counts().to_dict() == {0: 801, 1: 104}
    score = scores(model, data[metadata['input_features']])
    prediction = classify(score, metadata['threshold'])
    result = metrics(data.y, prediction, score)
    assert sum(result[k] for k in ('TN', 'FP', 'FN', 'TP')) == 905
    result.update(model=metadata['model'], threshold=metadata['threshold'],
                  frozen_commit=frozen_commit, test_sha256=before,
                  cost_fp=metadata['cost_fp'], cost_fn=metadata['cost_fn'],
                  total_cost=error_cost(result['FP'], result['FN'], metadata['cost_fp'], metadata['cost_fn']))
    costs = [{'cost_fp': 1, 'cost_fn': fn_cost,
              'total_cost': error_cost(result['FP'], result['FN'], 1, fn_cost),
              'average_cost': error_cost(result['FP'], result['FN'], 1, fn_cost)/905}
             for fn_cost in (1, 3, 5)]
    pd.DataFrame(costs).to_csv(TABLES / 'student2_final_test_costs.csv', index=False)
    assert sha256(test_path) == before
    save_json('student2_final_test_metrics.json', result)
    pd.DataFrame({'test_row_index': range(len(data)), 'actual': data.y,
                  'predicted': prediction, 'model_score': score}).to_csv(TABLES / 'student2_final_test_predictions.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay.from_predictions(data.y, prediction, ax=axes[0], colorbar=False)
    RocCurveDisplay.from_predictions(data.y, score, ax=axes[1])
    PrecisionRecallDisplay.from_predictions(data.y, score, ax=axes[2])
    fig.tight_layout()
    fig.savefig(FIGURES / 'student2_final_test.png', dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
