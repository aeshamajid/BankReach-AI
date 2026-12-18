from pathlib import Path
import sys
import json
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from student2_common import ROOT, TABLES
from train_final_model import train
from decision_support import predict_customers
from streamlit.testing.v1 import AppTest


def prepare():
    # Training only; regenerates ignored artifacts in a clean test environment.
    if not (ROOT / 'artifacts/final_model.joblib').exists():
        train()


def test_app_starts_and_predicts_unseen_customer():
    prepare()
    app = AppTest.from_file(str(ROOT / 'app/streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    app.sidebar.radio[0].set_value('Single Customer').run()
    assert not app.exception
    app.number_input[0].set_value(43)
    app.button(key='predict_single').click().run()
    assert not app.exception
    assert len(app.success) == 1
    assert app.success[0].value in ('Prioritize contact', 'Lower priority')


def test_app_insights_and_about():
    prepare()
    app = AppTest.from_file(str(ROOT / 'app/streamlit_app.py'), default_timeout=60).run()
    for page in ('Model Insights', 'About & Methodology', 'Batch Prediction'):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception


def test_actual_artifact_batch_predictions_and_score_contract():
    prepare()
    import joblib
    model = joblib.load(ROOT / 'artifacts/final_model.joblib')
    metadata = json.loads((ROOT / 'artifacts/model_metadata.json').read_text())
    customers = pd.read_csv(ROOT / 'examples/student2_customers.csv')
    customers.loc[0, 'age'] = 46
    customers.loc[0, 'balance'] = -123.0
    customers.loc[1, 'job'] = 'new_category'
    customers.loc[2, 'balance'] = float('nan')
    result = predict_customers(model, metadata, customers)
    assert len(result) == 3
    assert result.model_score.is_monotonic_decreasing
    assert result.priority_rank.tolist() == [1, 2, 3]
