# Individual Contributions — BankReach AI

## Student 1 — Aesha Odeh

### Project Setup and Data Preparation
- Initialized the GitHub repository and project structure.
- Configured the Python environment and project dependencies.
- Defined the classification problem and decision-support objective.
- Selected and documented the UCI Bank Marketing dataset.
- Implemented automated dataset downloading.
- Investigated missing values, unknown categories, duplicates, outliers, and class imbalance.
- Implemented stratified training and testing splits.
- Identified potential data leakage and excluded unsuitable features.
- Developed reusable preprocessing pipelines.

### Machine Learning Models
- Implemented the majority-class baseline.
- Implemented K-Nearest Neighbors (KNN).
- Implemented Gaussian Naive Bayes.
- Implemented a Gini-based Decision Tree.
- Implemented KNN from scratch using NumPy.
- Verified the custom KNN implementation against scikit-learn using five-fold stratified cross-validation.

### Controlled Experiments
- Investigated the impact of feature scaling.
- Evaluated feature selection using mutual information.
- Optimized hyperparameters using GridSearchCV.
- Investigated overfitting and underfitting through model complexity experiments.

### Model Evaluation
- Generated out-of-fold predictions.
- Evaluated accuracy, precision, recall, F1-score, and ROC-AUC.
- Generated confusion matrices, ROC curves, and precision-recall curves.
- Compared initial and tuned classifier performance.
- Documented experimental findings and unsuccessful trials.

### Testing and Reproducibility
- Implemented 28 automated tests.
- Successfully executed all 28 tests in the original environment and an independent verification environment.
- Verified dependency consistency.
- Confirmed identical training and testing dataset hashes.
- Reproduced model evaluation results.
- Confirmed matching hyperparameter trial results within numerical tolerance, excluding execution-time measurements.
- Confirmed no changes in tracked result figures.

### Documentation and Version Control
- Prepared the project README.
- Created the dataset dictionary.
- Maintained the experiment log.
- Recorded implementation progress through incremental Git commits.

### AI Assistance Disclosure
ChatGPT was used to assist with implementation guidance, debugging, testing, documentation, and interpretation of experimental results.

## Student 2 — Haya Abdat

### Machine Learning Models and Controlled Experiments
- Implemented Random Forest, Logistic Regression and SVM using the shared preprocessing and fixed split.
- Conducted controlled scaling and feature selection studies, hyperparameter optimization (42 candidates), and model complexity analysis.
- Integrated initial/tuned out-of-fold results and compared all six classifiers using nested cross-validation.

### Decision Support and Final Evaluation
- Analyzed hypothetical FP/FN costs and selected a validation-derived decision threshold.
- Conducted robustness, failure and subgroup analysis.
- Froze and pushed model selection before the independent held-out evaluation.
- Trained and serialized the final model and developed the Streamlit application with single and batch predictions.

### Verification and Documentation
- Added 34 automated tests to Aesha's 28, with a recorded total of 62 passing tests.
- Documented reproducibility, experimental findings, final model selection, deployment and practical-defense guidance.

### AI Assistance Disclosure
Haya used Codex to assist with her project contributions. Both students remain responsible for understanding, reproducing, explaining and modifying their work independently.

See [Haya's detailed contribution statement](student2_contributions.md).

## Shared Project Deliverables

The six-model comparison, frozen final model evaluation, decision-support application, and [final joint technical report](BankReach_AI_Technical_Report.pdf) are completed. Aesha integrated the final report and updated shared documentation on a separate branch. The original draft and historical verification are preserved in the Git history. Final review, submission and individual defense are shared responsibilities.
