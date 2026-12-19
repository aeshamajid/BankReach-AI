# BankReach AI application and reproduction guide

Use Python 3.12.10 for reproduction. The original Python 3.14 `.venv` is preserved.
Create a new environment at a path of your choice; exclude it locally from Git.
The current verified environment is `.venv312`.

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe src/download_dataset.py
```

For a fresh checkout ONLY, reproduce the original split with `src/data_split.py`.
Do not regenerate or alter an existing held-out split during model development.
The Student 2 scripts read only the existing training file. In order:

```powershell
.\.venv312\Scripts\python.exe src/models/random_forest_model.py
.\.venv312\Scripts\python.exe src/models/logistic_regression_model.py
.\.venv312\Scripts\python.exe src/models/svm_model.py
.\.venv312\Scripts\python.exe experiments/student2_scaling_experiment.py
.\.venv312\Scripts\python.exe experiments/student2_feature_selection_experiment.py
.\.venv312\Scripts\python.exe experiments/student2_hyperparameter_tuning.py
.\.venv312\Scripts\python.exe experiments/student2_model_complexity_experiment.py
.\.venv312\Scripts\python.exe src/evaluation/evaluate_student2_models.py
.\.venv312\Scripts\python.exe src/evaluation/compare_all_models.py
.\.venv312\Scripts\python.exe experiments/error_cost_analysis.py
.\.venv312\Scripts\python.exe experiments/threshold_optimization.py
.\.venv312\Scripts\python.exe experiments/robustness_experiment.py
```

These are development reproductions; they do not access the final test set.
Do not overwrite committed evidence merely because durations change. Each
experimental result uses Student 2 filenames, preserving Student 1's work.

The committed frozen selection is the deployment contract. Regenerate the actual
model artifact without evaluating test data:

```powershell
.\.venv312\Scripts\python.exe src/train_final_model.py
.\.venv312\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. The app provides Dashboard, Single
Customer, Batch Prediction, Model Insights and About & Methodology. It reads actual
CSV/JSON results and a trained Joblib pipeline, never mock predictions. Missing
artifacts produce a regeneration instruction. Only load trusted local Joblib
artifacts; pickle-based files can execute code.

CSV uploads must contain exactly the 11 eligible features. A synthetic template is
provided in `examples/student2_customers.csv`. Empty cells are imputed. Unseen
categorical text is handled by the original OneHotEncoder. Invalid numeric values,
infinity, negative contact counts and leakage/target columns are rejected. Negative
balances and pdays=-1 are valid. An integer customer_row identifier preserves
original input order after ranking; priority_rank=1 has the highest score.

No customer inputs are sent to external services or used for retraining. Scores are
explicitly uncalibrated model scores (or SVM margins), not reliable individual
probabilities. Recommendations support a human marketing decision and use
hypothetical FP/FN costs, not real banking economics. Do not make automated adverse
financial decisions from these predictions.

The final test evaluation has a one-run evidence guard and requires committed,
pushed selection documents. Do not rerun it for development or practical exercises.
Use the committed final metrics and predictions for inspection instead.

Tests for the current integrated checkout:

```powershell
.\.venv312\Scripts\python.exe -m pytest tests -v
```

The strict original-file hash verifier (`src/verify_student2_integrity.py`) was designed for the pre-finalization Student 2 snapshot. The README, shared contribution statement and documentation layout were intentionally updated after that verification, so running the original hash verifier on the final branch will detect those approved edits (and Windows line endings can also affect the byte hashes). The previous quality-assurance JSON is historical evidence, not a check to overwrite. Use the final test suite and Git diff for current verification. To reproduce the original strict integrity check, use the separate historical checkout at commit `29e846a` with its matching environment and data.

Model artifacts, data, temporary environments and authoring dependencies remain
ignored. The application can regenerate the model from source; a binary model
upload is not needed. The [final joint report](BankReach_AI_Technical_Report.pdf) and [shared contribution statement](individual_contributions.md) are the current delivery documentation.
