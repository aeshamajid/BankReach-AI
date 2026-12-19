
# BankReach AI

### Machine Learning Decision Support System for Bank Marketing

## Project Overview

BankReach AI is a machine learning decision support
system designed to assist bank marketing teams in
identifying customers who may subscribe to a term
deposit.

The system aims to support customer prioritization
before marketing contact, reduce unnecessary calls,
and minimize missed marketing opportunities.

## Problem Definition

- Task: Binary Classification
- Positive Class: Customer subscribes
- Negative Class: Customer does not subscribe
- Intended User: Bank marketing staff

### Decision Errors

- False Positive: An unnecessary marketing contact.
- False Negative: A potentially missed subscription
  opportunity.

Actual financial error costs are not provided by
the dataset.

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Bank Marketing
- File: bank.csv
- Records: 4,521
- Original Features: 16
- Eligible Modeling Features: 11
- Target: y

Dataset source:

https://archive.ics.uci.edu/dataset/222/bank+marketing

## Technologies

- Python 3.12
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Streamlit
- Joblib
- Git and GitHub

## Machine Learning Models

| Model | Status |
|---|---|
| Majority-Class Baseline | Completed |
| K-Nearest Neighbors | Completed |
| Gaussian Naive Bayes | Completed |
| Decision Tree | Completed |
| KNN From Scratch | Completed |
| Random Forest | Completed |
| Logistic Regression | Completed |
| Support Vector Machine | Completed |

## Experimental Methodology

- Stratified 80/20 train-test split
- Five-fold stratified cross-validation
- Random seed: 42
- Leakage-aware feature exclusion
- Fold-specific preprocessing
- Feature scaling comparison
- Mutual information feature selection
- Hyperparameter optimization
- Model complexity analysis
- Out-of-fold evaluation
- Nested cross-validation (five outer and three inner folds)
- Validation-derived error costs and threshold selection
- Robustness analysis and frozen held-out test evaluation

The fixed held-out test set was reserved until the final model and threshold were frozen.

## Installation

Clone the repository:

```bash
git clone https://github.com/aeshamajid/BankReach-AI.git
cd BankReach-AI
```

Use Python 3.12.10 for the verified environment. The integrated project is on the final delivery branch during review; after the pull requests are merged, use the default branch.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Reproducing Experiments

Download the original dataset:

```bash
python src/download_dataset.py
```

Inspect and split the dataset (fresh checkout only; preserve an existing held-out split):

```bash
python src/data_analysis.py
python src/data_split.py
python src/eda.py
python src/check_preprocessing.py
```

Train the initial classifiers:

```bash
python src/baseline.py
python src/models/knn_model.py
python src/models/naive_bayes_model.py
python src/models/decision_tree_model.py
```

Verify the custom KNN implementation:

```bash
python src/models/knn_scratch.py
python src/models/verify_knn_scratch.py
```

Run the controlled experiments:

```bash
python experiments/scaling_experiment.py
python experiments/feature_selection_experiment.py
python experiments/hyperparameter_tuning.py
python experiments/model_complexity_experiment.py
```

Generate preliminary evaluation results:

```bash
python src/evaluation/evaluate_models.py
```

For the additional three classifiers, nested validation, threshold and robustness experiments, follow the [application and reproduction guide](docs/application_guide.md). Do not rerun the frozen final-test evaluator for experimentation.

## Preliminary Results (Aesha)

Pooled out-of-fold evaluation:

| Model | F1 | ROC-AUC |
|---|---:|---:|
| Baseline | 0.0000 | 0.5000 |
| KNN Initial | 0.2353 | 0.6279 |
| KNN Tuned | 0.2596 | 0.5810 |
| Naive Bayes | 0.3146 | 0.6694 |
| Decision Tree Initial | 0.2268 | 0.5622 |
| Decision Tree Tuned | 0.2769 | 0.5959 |

These are preliminary validation results,
not final held-out test results.

## Integrated Model Comparison

Pooled nested outer-validation results (initial decision rules):

| Model | F1 | ROC-AUC |
|---|---:|---:|
| Baseline | 0.0000 | 0.5000 |
| KNN | 0.2444 | 0.5890 |
| Naive Bayes | 0.3146 | 0.6694 |
| Decision Tree | 0.2616 | 0.5949 |
| Random Forest | 0.3205 | 0.6782 |
| Logistic Regression | 0.2996 | 0.6773 |
| SVM | 0.2988 | 0.6649 |

Random Forest was selected by the declared highest nested F1 criterion, with average precision as a tie-breaker. The validation-derived decision threshold of 0.6300493286864146 was frozen before the independent test evaluation.

## Final Held-Out Evaluation

| Metric | Value |
|---|---:|
| Accuracy | 0.8630 |
| Precision | 0.3718 |
| Recall | 0.2788 |
| F1 | 0.3187 |
| ROC-AUC | 0.6924 |
| Average precision | 0.3085 |

The test set contains 905 records (TN = 752, FP = 49, FN = 75, TP = 29). Metrics are historical predictive performance, not guaranteed subscriptions or evidence of causal marketing benefit. The score is uncalibrated.

## Run the Application

After dependency installation and, for a fresh checkout, data download and the original split:

```powershell
python src/train_final_model.py
python -m streamlit run app/streamlit_app.py
```

The interface supports dashboards, single-customer predictions, batch CSV ranking and export, model insights, and methodology. The local model is regenerated from the frozen configuration; no held-out data is used for training.

## Project Structure

    BankReach-AI/
    |-- app/
    |-- artifacts/
    |-- data/
    |   |-- raw/
    |   |-- processed/
    |-- docs/
    |-- experiments/
    |-- notebooks/
    |-- results/
    |   |-- figures/
    |   |-- tables/
    |-- src/
    |   |-- models/
    |   |-- preprocessing/
    |   |-- evaluation/
    |-- tests/
    |-- requirements.txt
    |-- README.md

## Documentation

- [Aesha detailed contributions](docs/aesha/contributions.md)
- [Historical documentation](docs/archive/historical_notes.md)

- [Data Dictionary](docs/data_dictionary.md)
- [Final joint technical report (PDF)](docs/BankReach_AI_Technical_Report.pdf)
- [Aesha's experiment log](docs/aesha/experiment_log.md)
- [Haya's experiment log](docs/haya/experiment_log.md)
- [Frozen final model selection](docs/final_model_selection.md)
- [Application and reproduction guide](docs/application_guide.md)
- [Instructor requirements and evidence](docs/compliance_matrix.md)
- [Individual contributions](docs/individual_contributions.md)
- [Haya's detailed contributions](docs/haya/contributions.md)

## Limitations

- Imbalanced target classes.
- Historical data may not generalize to future campaigns.
- Limited information available before customer contact.
- Potential demographic fairness concerns.
- Uncalibrated classification scores.
- Preliminary tuning results may be optimistic.

## Project Status

Technical implementation, controlled experiments, frozen held-out evaluation, application and the final joint report are completed. Repository integration, submission approval and individual defense remain team responsibilities.

## AI Assistance

Aesha Odeh used ChatGPT; Haya Abdat used Codex. AI assisted implementation, debugging, experiments, testing, documentation and interpretation. Both students must independently understand, reproduce, explain and modify their work.

## Automated Testing

Run the full automated test suite using:

```bash
python -m pytest tests -v
```

Recorded results: 62/62 tests passed, including Aesha's 28 original tests and Haya's 34 additional tests. The suite covers data preparation, leakage prevention, model correctness, cross-validation, deployment and application behavior.

## Reproducibility Verification

Aesha’s original implementation was verified using an independent repository copy and a newly created Python virtual environment.

Verification results:

- All required dependencies installed successfully.
- No broken dependencies detected.
- Dataset downloaded and split successfully.
- Training and testing dataset hashes matched the original datasets.
- All 28 automated tests passed.
- Model evaluation results were reproduced successfully.
- Hyperparameter trial results matched within numerical tolerance, excluding execution-time measurements.
- No differences were detected in tracked result figures.

Haya subsequently extended the verification to the integrated system. See [Student 2 reproducibility](docs/haya/reproducibility.md) for the independently recorded comparison, including the small KNN score differences at distance ties. No original numerical result was overwritten.

The original strict integrity report documents the pre-finalization snapshot (commit `29e846a`). The README, contribution statement and documentation paths are intentionally updated for the final submission; the historical hashes remain unchanged as evidence and are not expected to match these approved documentation edits. On the final branch, use the full test suite and inspect the documented Git changes.

## Individual Contributions

### Aesha Odeh — Student 1

- Project initialization, dataset acquisition, data analysis and preprocessing.
- Baseline, KNN, Gaussian Naive Bayes and Decision Tree.
- KNN implementation from scratch and verification.
- Controlled experiments, hyperparameter tuning and model evaluation.
- 28 automated tests and independent reproducibility verification.
- Final joint technical report preparation and integration.
- Review and integration of both students' implementations.
- Final documentation organization and submission preparation.

### Haya Abdat — Student 2

- Random Forest, Logistic Regression and SVM.
- Controlled experiments and integrated model comparison.
- Error cost, threshold optimization and robustness analysis.
- Final model evaluation and Streamlit application.
- 34 additional automated tests.
- Initial technical report draft and supporting documentation.

See the detailed [Individual Contributions](docs/individual_contributions.md).
