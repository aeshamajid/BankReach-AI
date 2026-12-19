"""Local banking decision support. Actual artifacts and generated evaluation evidence."""
from pathlib import Path
import io
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import joblib
import pandas as pd
import streamlit as st
from decision_support import CATEGORIES, predict_customers
from preprocessing.pipeline import FEATURES
from student2_common import ROOT, TABLES, FIGURES, sha256

st.set_page_config(page_title='BankReach AI', page_icon='🏦', layout='wide')
st.markdown('''<style>
.stApp {background:#f3f6fa;color:#13283f;}
[data-testid="stSidebar"] {background:#10273e;}
[data-testid="stSidebar"] * {color:#f3f8fc;}
[data-testid="stSidebar"] [data-testid="stAlert"] * {color:#13283f;}
h1,h2,h3 {color:#10273e;letter-spacing:-0.025em;}
[data-testid="stMetric"] {background:white;border:1px solid #dce6ed;border-top:4px solid #008c82;
padding:18px;border-radius:12px;}
[data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button {background:#007e76;color:white;border-radius:8px;}
.brand {font-size:13px;letter-spacing:0.18em;color:#008c82;font-weight:700;}
</style>''', unsafe_allow_html=True)
st.sidebar.title('BankReach AI')
st.sidebar.caption('Intelligent Bank Marketing\nDecision Support')
page = st.sidebar.radio('Workspace', ['Dashboard', 'Single Customer', 'Batch Prediction', 'Model Insights', 'About & Methodology'])
st.sidebar.info('Local processing. Customer inputs are not sent to external services.')
st.markdown('<div class="brand">BANKREACH / CUSTOMER INTELLIGENCE</div>', unsafe_allow_html=True)


@st.cache_resource
def load_artifacts(model_mtime, metadata_mtime):
    model = joblib.load(ROOT / 'artifacts/final_model.joblib')
    metadata = json.loads((ROOT / 'artifacts/model_metadata.json').read_text())
    if metadata['configuration_sha256'] != sha256(TABLES / 'student2_frozen_selection.json'):
        raise ValueError('Model metadata does not match frozen configuration. Regenerate the artifact.')
    return model, metadata


def evidence_csv(name):
    path = TABLES / name
    if path.exists():
        return pd.read_csv(path)
    st.info(f'Evidence not generated yet: {name}')
    return pd.DataFrame()


def figure(name, caption):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, width='stretch')


artifact = ROOT / 'artifacts/final_model.joblib'
meta_path = ROOT / 'artifacts/model_metadata.json'
if not artifact.exists() or not meta_path.exists():
    st.title('Prepare the verified model')
    st.info('Generate the local model from the committed frozen selection. No customer data is needed.')
    st.code(r'.\.venv312\Scripts\python.exe src/train_final_model.py', language='powershell')
    st.stop()
try:
    model, metadata = load_artifacts(artifact.stat().st_mtime_ns, meta_path.stat().st_mtime_ns)
except (ValueError, OSError, ImportError) as error:
    st.error(str(error))
    st.stop()

if page == 'Dashboard':
    st.title('Better informed outreach')
    st.write('Prioritize customers for term-deposit marketing using a reproducible machine learning model.')
    st.caption(f"Selected model: {metadata['model']} · Score: {metadata['score_type']} · Threshold: {metadata['threshold']:.4f}")
    path = TABLES / 'student2_final_test_metrics.json'
    if path.exists():
        result = json.loads(path.read_text())
        cols = st.columns(4)
        for col, key, label in zip(cols, ['precision', 'recall', 'f1', 'roc_auc'], ['Precision', 'Recall', 'F1 score', 'ROC-AUC']):
            col.metric(label, f'{result[key]:.3f}')
        st.caption('Independent held-out evaluation. Model and threshold were frozen before this evaluation.')
    else:
        st.info('Final evaluation has not been run. No final metrics are presented.')
    left, right = st.columns([1, 1])
    with left:
        st.subheader('Decision context')
        st.write('An unnecessary contact is a false positive. A missed potential subscriber is a false negative.')
        st.write(f"Experimental cost assumptions: FP={metadata['cost_fp']}, FN={metadata['cost_fn']}. These are hypothetical units, not bank financial estimates.")
    with right:
        st.subheader('UCI Bank Marketing')
        st.write('4,521 historical records · 3,616 training · 905 held-out test · 11 eligible features')
        st.bar_chart(pd.DataFrame({'Customers': [4000, 521]}, index=['No subscription', 'Subscription']))
    st.warning('Historical patterns may not generalize. Scores are uncalibrated and do not guarantee subscription. Human judgment remains necessary.')

elif page == 'Single Customer':
    st.title('Customer outreach recommendation')
    st.write('Use information available before marketing contact. Negative balances and pdays = -1 are supported.')
    with st.form('customer_form'):
        left, middle, right = st.columns(3)
        with left:
            age = st.number_input('Age', min_value=18, max_value=120, value=35)
            job = st.selectbox('Job', CATEGORIES['job'], index=4)
            marital = st.selectbox('Marital status', CATEGORIES['marital'], index=1)
            education = st.selectbox('Education', CATEGORIES['education'], index=2)
        with middle:
            default = st.selectbox('Credit default', CATEGORIES['default'])
            balance = st.number_input('Account balance', value=1500.0)
            housing = st.selectbox('Housing loan', CATEGORIES['housing'])
            loan = st.selectbox('Personal loan', CATEGORIES['loan'])
        with right:
            pdays = st.number_input('Days since previous contact (-1 = never)', min_value=-1, value=-1)
            previous = st.number_input('Previous contacts', min_value=0, value=0)
            poutcome = st.selectbox('Previous campaign outcome', CATEGORIES['poutcome'], index=3)
        submitted = st.form_submit_button('Generate recommendation', key='predict_single')
    if submitted:
        frame = pd.DataFrame([dict(age=age, job=job, marital=marital, education=education,
                                  default=default, balance=balance, housing=housing, loan=loan,
                                  pdays=pdays, previous=previous, poutcome=poutcome)])
        try:
            result = predict_customers(model, metadata, frame).iloc[0]
            st.success(result.recommendation)
            c1, c2, c3 = st.columns(3)
            c1.metric('Model score', f'{result.model_score:.4f}')
            c2.metric('Decision threshold', f"{metadata['threshold']:.4f}")
            c3.metric('Predicted class', str(int(result.predicted_class)))
            st.write('Priority is assigned when the model score reaches the frozen threshold.')
            st.warning('The score is not a calibrated subscription probability. This recommendation supports a human decision.')
        except ValueError as error:
            st.error(str(error))

elif page == 'Batch Prediction':
    st.title('Prioritize a customer list')
    st.write('Upload exactly the 11 eligible columns. Blank values are imputed by the trained pipeline. Unseen text categories are handled safely but may reduce reliability.')
    template = (ROOT / 'examples/student2_customers.csv').read_bytes()
    st.download_button('Download synthetic CSV template', template, 'customer_template.csv', 'text/csv')
    upload = st.file_uploader('Customer CSV', type=['csv'])
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            if len(frame) > 10000:
                raise ValueError('Upload up to 10,000 customers per batch.')
            prediction = predict_customers(model, metadata, frame)
            st.success(f'{len(prediction)} customers scored; {int(prediction.predicted_class.sum())} prioritized.')
            st.dataframe(prediction, hide_index=True, width='stretch')
            st.download_button('Download ranked recommendations', prediction.to_csv(index=False).encode(),
                               'bankreach_recommendations.csv', 'text/csv')
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f'Please check your CSV: {error}')
    st.caption('Customer data stays in this local session. Uploaded data is never used to retrain the model.')

elif page == 'Model Insights':
    st.title('Evidence behind the recommendation')
    st.subheader('Nested cross-validation comparison')
    st.write('Each outer validation fold was excluded from inner hyperparameter selection. Model and threshold selection across these results still introduces selection optimism.')
    st.dataframe(evidence_csv('student2_nested_comparison.csv'), hide_index=True)
    figure('student2_nested_curves.png', 'Training-derived nested ROC and precision-recall curves')
    st.subheader('Initial versus tuned')
    figure('student2_tuning.png', 'Same-fold tuning estimates are descriptive and may be optimistic')
    st.subheader('Threshold and hypothetical error cost')
    figure('student2_thresholds.png', 'Threshold chosen using training-derived validation only')
    figure('student2_error_costs.png', 'Cost scenarios are hypothetical, not actual money')
    st.subheader('Robustness stress tests')
    st.dataframe(evidence_csv('student2_robustness.csv'), hide_index=True)
    figure('student2_robustness.png', 'Synthetic corruptions on independent copies of outer validation inputs')
    st.subheader('Failure cases')
    failures = evidence_csv('student2_failure_cases.csv')
    if not failures.empty:
        st.dataframe(failures[failures.case_type != 'correct'].head(20), hide_index=True)
    figure('student2_final_test.png', 'Frozen-model held-out confusion matrix, ROC and precision-recall')
    st.info('Unknown categories, historical bias, synthetic shift and limited positive cases constrain reliability. Scores and feature associations do not establish causality.')

else:
    st.title('Transparent, reproducible decisions')
    st.markdown('''**Team:** Aesha Odeh and Haya Abdat · An-Najah National University, Computer Engineering.

**Dataset:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), bank.csv only.

**Method:** Fixed stratified 80/20 split, random seed 42, five-fold stratified validation.
Median numerical imputation, categorical imputation and one-hot encoding are fitted inside training folds.
Scaling is used for Logistic Regression, SVM and KNN. The 11 eligible features exclude duration,
campaign, contact, day and month to support pre-contact use.

**Algorithms:** Baseline, KNN, Gaussian Naive Bayes, Decision Tree, Random Forest, Logistic Regression,
SVM, and NumPy KNN from scratch verified by Student 1.

**Contributions:** Aesha implemented data preparation, shared preprocessing, initial models, NumPy KNN
and experiments. Haya's contribution adds the remaining classifiers, controlled experiments,
nested comparison, costs, thresholds, robustness, frozen evaluation and application.

**AI assistance:** ChatGPT/Codex assisted implementation, debugging, testing and interpretation.
Both students are responsible for understanding, reproducing and defending submitted work.

**Limitations:** This historical dataset does not establish future marketing effectiveness,
causal impact, calibrated individual probabilities, fairness or actual financial value.
''')
    with st.expander('Frozen model metadata'):
        st.json(metadata)
