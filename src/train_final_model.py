"""Regenerate local ignored model artifact from a frozen configuration; training only."""
import json
import platform
import joblib
import sklearn
import pandas as pd
import numpy as np
from student2_common import ROOT, TABLES, training_data, sha256
from student2_registry import model_for


def train():
    path = TABLES / 'student2_frozen_selection.json'
    metadata = json.loads(path.read_text())
    if sha256(ROOT / 'data/processed/train.csv') != metadata['training_sha256']:
        raise ValueError('Training fingerprint does not match frozen configuration.')
    X, y = training_data()
    model = model_for(metadata['model'], metadata['parameters']).fit(X, y)
    metadata.update(configuration_sha256=sha256(path), training_records=len(y),
                    library_versions={'scikit-learn': sklearn.__version__, 'numpy': np.__version__,
                                      'pandas': pd.__version__, 'joblib': joblib.__version__},
                    runtime_python=platform.python_version())
    target = ROOT / 'artifacts'
    target.mkdir(exist_ok=True)
    joblib.dump(model, target / 'final_model.joblib')
    restored = joblib.load(target / 'final_model.joblib')
    np.testing.assert_array_equal(model.predict(X.iloc[:50]), restored.predict(X.iloc[:50]))
    (target / 'model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    (TABLES / 'student2_model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    print('Saved and verified artifacts/final_model.joblib; no test data read.')
    return model, metadata


if __name__ == '__main__':
    train()
