"""Re-run original scripts in an isolated ignored workspace, never in-place."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "8d4c93b"


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE], cwd=ROOT, text=True
    ).splitlines()
    original = {name: fingerprint(ROOT / name) for name in files}
    data = {name: fingerprint(ROOT / name) for name in (
        "data/raw/bank.csv", "data/processed/train.csv", "data/processed/test.csv"
    )}
    workspace = ROOT / "artifacts" / "student1_reproduction"
    compare_only = '--compare-only' in sys.argv
    if workspace.exists() and not compare_only:
        raise FileExistsError(f"Use a fresh workspace; existing evidence: {workspace}")
    for name in ([] if compare_only else files + list(data)):
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    scripts = [
        "src/data_split.py", "src/eda.py", "src/check_preprocessing.py",
        "src/baseline.py", "src/models/knn_model.py",
        "src/models/naive_bayes_model.py", "src/models/decision_tree_model.py",
        "src/models/verify_knn_scratch.py", "experiments/scaling_experiment.py",
        "experiments/feature_selection_experiment.py",
        "experiments/hyperparameter_tuning.py",
        "experiments/model_complexity_experiment.py", "src/evaluation/evaluate_models.py",
    ]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", OMP_NUM_THREADS="1")
    for script in ([] if compare_only else scripts):
        print(f"Reproducing {script}", flush=True)
        with (workspace / (Path(script).stem + ".log")).open("w", encoding="utf8") as log:
            subprocess.run([sys.executable, script], cwd=workspace, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    comparisons = []
    for path in sorted((ROOT / "results/tables").glob("*.csv")):
        if path.relative_to(ROOT).as_posix() not in original:
            continue
        a, b = pd.read_csv(path), pd.read_csv(workspace / path.relative_to(ROOT))
        ignored = [c for c in a if "time" in c]
        a, b = a.drop(columns=ignored), b.drop(columns=ignored)
        try:
            pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-8, rtol=1e-6)
            match, reason = True, None
        except AssertionError as error:
            match, reason = False, str(error)[:2000]
        numeric = a.select_dtypes(include='number').columns
        delta = {column: float(np.nanmax(np.abs(a[column].to_numpy() - b[column].to_numpy())))
                 for column in numeric if not np.allclose(a[column], b[column], atol=1e-8, rtol=1e-6, equal_nan=True)}
        comparisons.append({"file": path.name, "match": match, "max_absolute_differences": delta,
                            "ignored_columns": ignored, "difference": reason})
    unchanged = all(fingerprint(ROOT / n) == h for n, h in {**original, **data}.items())
    split_match = all(fingerprint(workspace / n) == h for n, h in data.items())
    a = pd.read_csv(ROOT / 'results/tables/aesha_oof_predictions.csv')
    b = pd.read_csv(workspace / 'results/tables/aesha_oof_predictions.csv')
    classification_mismatches = int((a.predicted != b.predicted).sum())
    different = a[~np.isclose(a.positive_score, b.positive_score)]
    sys.path.insert(0, str(ROOT / 'src'))
    from config import get_cv
    from preprocessing.pipeline import FEATURES, build_preprocessor
    from sklearn.metrics import pairwise_distances
    train = pd.read_csv(ROOT / 'data/processed/train.csv')
    ties = []
    for tr, va in get_cv().split(train[FEATURES], train.y):
        pre = build_preprocessor()
        xt, xv = pre.fit_transform(train.iloc[tr][FEATURES]), pre.transform(train.iloc[va][FEATURES])
        for row in different.itertuples():
            if row.row_index not in va:
                continue
            distances = np.sort(pairwise_distances(xv[[list(va).index(row.row_index)]], xt).ravel())
            ties.append({'model': row.model, 'row_index': int(row.row_index), 'fold': int(row.fold),
                         'distance_5': float(distances[4]), 'distance_6': float(distances[5]),
                         'tied_at_boundary': bool(np.isclose(distances[4], distances[5], atol=1e-12)),
                         'original_score': float(row.positive_score),
                         'reproduced_score': float(b.loc[row.Index, 'positive_score'])})
    # Strict matches remain explicitly recorded as false. The separate scientific
    # assessment allows only small aggregate metric variation, not changed labels.
    acceptable = classification_mismatches == 0 and len(ties) == len(different) and all(t['tied_at_boundary'] for t in ties)
    for item in comparisons:
        if item['file'] == 'aesha_oof_predictions.csv':
            continue
        if any(value > .003 for value in item['max_absolute_differences'].values()):
            acceptable = False
    report = {"python": sys.version, "base_commit": BASE,
              "atol": 1e-8, "rtol": 1e-6, "original_files_unchanged": unchanged,
              "dataset_hashes_identical": split_match, "comparisons": comparisons,
              "original_file_sha256": original, "data_sha256": data,
              'classification_mismatches': classification_mismatches, 'knn_tie_diagnostics': ties,
              'scientific_assessment': 'small documented KNN boundary-tie variation' if acceptable else 'unresolved differences',
              'aggregate_metric_absolute_tolerance': .003, 'scientific_assessment_passed': acceptable}
    output = ROOT / "results/tables/student1_reproducibility.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if 'sha256' not in k}, indent=2))
    assert unchanged and split_match
    assert acceptable, "Numerical differences exceed documented tie-variation bounds"


if __name__ == "__main__":
    main()
