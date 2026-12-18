"""Verify clean copied source with an independently installed Python environment."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    workspace = ROOT / 'artifacts/student2_independent'
    interpreter = ROOT / 'artifacts/independent_venv/Scripts/python.exe'
    if workspace.exists():
        raise FileExistsError('Independent evidence workspace already exists; preserve it.')
    files = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    files += ['data/raw/bank.csv', 'data/processed/train.csv', 'data/processed/test.csv']
    for name in files:
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1', OMP_NUM_THREADS='1')
    commands = [['-m', 'pip', 'check'], ['src/train_final_model.py'],
                ['-m', 'pytest', 'tests', '-q'], ['src/models/random_forest_model.py'],
                ['src/models/logistic_regression_model.py'], ['src/models/svm_model.py']]
    runs = []
    for arguments in commands:
        print('Independent:', arguments, flush=True)
        result = subprocess.run([str(interpreter), *arguments], cwd=workspace, env=env,
                                 capture_output=True, text=True)
        runs.append({'arguments': arguments, 'exit_code': result.returncode,
                     'stdout': result.stdout, 'stderr': result.stderr})
        if result.returncode:
            break
    matches = []
    for name in ('random_forest', 'logistic_regression', 'svm'):
        relative = f'results/tables/student2_{name}_results.csv'
        try:
            pd.testing.assert_frame_equal(pd.read_csv(ROOT / relative), pd.read_csv(workspace / relative),
                                           check_dtype=False, rtol=1e-6, atol=1e-8)
            matches.append({'model': name, 'match': True})
        except AssertionError as error:
            matches.append({'model': name, 'match': False, 'difference': str(error)})
    report = {'independent_environment': str(interpreter.relative_to(ROOT)),
              'copied_tracked_files': len(files)-3, 'runs': runs, 'comparisons': matches,
              'heldout_evaluation_repeated': False, 'atol': 1e-8, 'rtol': 1e-6}
    output = ROOT / 'results/tables/student2_independent_verification.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf8')
    assert all(row['exit_code'] == 0 for row in runs) and len(runs) == len(commands)
    assert all(row['match'] for row in matches)
    print('Independent environment, all tests, artifact regeneration and model CV verified.')


if __name__ == '__main__':
    main()
