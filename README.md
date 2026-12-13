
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
- Streamlit (planned application)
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
| Random Forest | Pending |
| Logistic Regression | Pending |
| Support Vector Machine | Pending |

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

The held-out test set is reserved for final evaluation.

## Installation

Clone the repository:

```bash
git clone https://github.com/aeshamajid/BankReach-AI.git
cd BankReach-AI
```

Switch to the current development branch:

```bash
git switch feature/aesha-data-and-models
```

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

Inspect and split the dataset:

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

## Preliminary Results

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

- [Data Dictionary](docs/data_dictionary.md)
- [Experiment Log](docs/experiment_log.md)

## Limitations

- Imbalanced target classes.
- Historical data may not generalize to future campaigns.
- Limited information available before customer contact.
- Potential demographic fairness concerns.
- Uncalibrated classification scores.
- Preliminary tuning results may be optimistic.

## Project Status

Development in progress.

Remaining work includes additional classifiers,
threshold optimization, cost-sensitive evaluation,
robustness testing, final held-out evaluation,
and the decision support application.

## AI Assistance

ChatGPT was used to assist with implementation,
debugging, experiment design, interpretation,
and documentation. Team members are responsible
for executing, verifying, understanding, and
explaining the submitted work.

## Automated Testing

Run the automated test suite using:

```bash
python -m pytest tests/test_core.py -v
```

The project currently includes 28 automated tests covering data splitting, preprocessing, KNN correctness, leakage prevention, and cross-validation.

**Test result:** 28/28 passed.

## Reproducibility Verification

The implementation was verified using an independent repository copy and a newly created Python virtual environment.

Verification results:

- All required dependencies installed successfully.
- No broken dependencies detected.
- Dataset downloaded and split successfully.
- Training and testing dataset hashes matched the original datasets.
- All 28 automated tests passed.
- Model evaluation results were reproduced successfully.
- Hyperparameter trial results matched within numerical tolerance, excluding execution-time measurements.
- No differences were detected in tracked result figures.

The held-out test set remains reserved for final model evaluation.

## Individual Contributions

Individual responsibilities and completed tasks are documented in [Individual Contributions](docs/individual_contributions.md).