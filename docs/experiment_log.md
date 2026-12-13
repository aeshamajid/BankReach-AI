
# BankReach AI - Experiment Log

## 1. Experimental Configuration

- Dataset: UCI Bank Marketing (bank.csv)
- Total records: 4,521
- Training records: 3,616
- Held-out test records: 905
- Random seed: 42
- Cross-validation: Stratified 5-Fold
- Eligible input features: 11
- Positive class: Customer subscription
- Primary tuning metric: F1-score

All experiments were conducted using the training
subset. The held-out test set was reserved for
final evaluation.

## 2. Baseline Experiment

Objective:
Establish a minimum performance reference.

Method:
DummyClassifier with most_frequent strategy.

Results:

| Metric | Score |
|---|---:|
| Accuracy | 0.8847 |
| Precision | 0.0000 |
| Recall | 0.0000 |
| F1 | 0.0000 |
| ROC-AUC | 0.5000 |

Conclusion:
High accuracy does not indicate useful classification
performance on an imbalanced dataset.

## 3. Initial Model Training

Models:

- K-Nearest Neighbors
- Gaussian Naive Bayes
- Gini Decision Tree

Mean cross-validation results:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| KNN | 0.8850 | 0.5389 | 0.1536 | 0.2356 | 0.6282 |
| Naive Bayes | 0.8144 | 0.2744 | 0.3693 | 0.3146 | 0.6716 |
| Decision Tree | 0.8133 | 0.2178 | 0.2375 | 0.2270 | 0.5622 |

Conclusion:
Naive Bayes achieved the highest initial F1-score,
recall and ROC-AUC among these three classifiers.

## 4. KNN Implementation From Scratch

Objective:
Implement KNN using NumPy without relying on
a library classification algorithm.

Implemented components:

- Euclidean distance
- Nearest-neighbor selection
- Majority voting
- Class score calculation
- Prediction generation

Verification:

- Five stratified folds
- Identical preprocessed inputs
- K = 5
- Uniform voting

Results:

- Prediction agreement: 100%
- Prediction mismatches: 0
- One class-score mismatch in fold 4

The exact cause of the score mismatch was not
confirmed. Distance ties or numerical differences
are possible explanations.

Conclusion:
The custom implementation reproduced the library
classification predictions across all five folds.

## 5. Controlled Experiment: Feature Scaling

Objective:
Investigate the effect of scaling on KNN.

Independent variable:
StandardScaler enabled or disabled.

Controlled variables:

- Dataset
- Cross-validation folds
- K = 5
- Euclidean distance
- Uniform voting

Results:

| Metric | Unscaled | Scaled |
|---|---:|---:|
| Accuracy | 0.8792 | 0.8850 |
| Precision | 0.3236 | 0.5389 |
| Recall | 0.0456 | 0.1536 |
| F1 | 0.0797 | 0.2356 |
| ROC-AUC | 0.5701 | 0.6282 |

Conclusion:
Scaling substantially improved KNN performance
by reducing the dominance of large-scale numerical
features in distance calculations.

## 6. Controlled Experiment: Feature Selection

Objective:
Investigate whether reducing the number of encoded
features improves model performance.

Method:

- SelectKBest
- Mutual information
- 12 selected encoded features
- Selection fitted inside training folds

Results:

| Model | All Features F1 | Selected Features F1 |
|---|---:|---:|
| KNN | 0.2356 | 0.2121 |
| Naive Bayes | 0.3146 | 0.2754 |
| Decision Tree | 0.2270 | 0.2333 |

Observations:

- KNN performance decreased.
- Naive Bayes accuracy increased but recall and F1 decreased.
- Decision Tree F1 improved slightly.
- Decision Tree recall and ROC-AUC decreased.
- Decision Tree showed a smaller generalization gap.

Conclusion:
Feature selection did not consistently improve
classification performance.

Limitations:
The selected feature count was fixed at 12.
The mutual information estimator used its default
feature-type handling on dense transformed data.

## 7. Controlled Experiment: Hyperparameter Tuning

Method:

- GridSearchCV
- Stratified five-fold cross-validation
- F1-score optimization
- All 11 eligible input features before encoding

Search configurations:

| Model | Candidates | CV Fits |
|---|---:|---:|
| KNN | 32 | 160 |
| Naive Bayes | 10 | 50 |
| Decision Tree | 56 | 280 |
| Total | 98 | 490 |

Best configurations:

### KNN

- n_neighbors: 1
- metric: manhattan
- weights: uniform

### Naive Bayes

- var_smoothing: 1e-9

### Decision Tree

- max_depth: 2
- min_samples_leaf: 1
- class_weight: balanced

Results:

| Model | Initial F1 | Tuned F1 | Improvement |
|---|---:|---:|---:|
| KNN | 0.2356 | 0.2602 | 0.0246 |
| Naive Bayes | 0.3146 | 0.3146 | 0.0000 |
| Decision Tree | 0.2270 | 0.2915 | 0.0645 |

Conclusion:
Decision Tree achieved the largest improvement.
Naive Bayes retained its original configuration.
The tuned KNN exhibited severe overfitting despite
its improved validation F1-score.

All tested configurations are preserved in
results/tables/hyperparameter_trials.csv.

## 8. Model Complexity Experiment

Objective:
Investigate overfitting and underfitting.

### KNN

| K | Training F1 | Validation F1 |
|---:|---:|---:|
| 1 | 0.9958 | 0.2602 |
| 3 | 0.4965 | 0.2483 |
| 5 | 0.3549 | 0.2369 |
| 7 | 0.3010 | 0.2268 |
| 11 | 0.2300 | 0.1878 |
| 15 | 0.1681 | 0.1564 |
| 21 | 0.1232 | 0.0926 |
| 31 | 0.0693 | 0.0769 |
| 51 | 0.0118 | 0.0000 |
| 101 | 0.0000 | 0.0000 |
| 201 | 0.0000 | 0.0000 |

Observations:

- K=1 produced severe overfitting.
- Increasing K reduced model complexity.
- Very large K values failed to identify the
  positive class effectively.

### Decision Tree

| Maximum Depth | Training F1 | Validation F1 |
|---|---:|---:|
| 1 | 0.2519 | 0.2506 |
| 2 | 0.3072 | 0.2915 |
| 3 | 0.2882 | 0.2679 |
| 5 | 0.3382 | 0.2591 |
| 7 | 0.3811 | 0.2461 |
| 10 | 0.4648 | 0.2440 |
| 15 | 0.6787 | 0.2503 |
| 20 | 0.8345 | 0.2285 |
| Unlimited | 0.9949 | 0.2165 |

Conclusion:
Increasing tree depth improved training performance
but generally reduced validation performance.
A maximum depth of two achieved the highest
validation F1-score in this experiment.

## 9. Out-of-Fold Model Evaluation

Objective:
Compare initial and tuned models using predictions
generated across validation folds.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.8847 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| KNN Initial | 0.8850 | 0.5039 | 0.1535 | 0.2353 | 0.6279 |
| KNN Tuned | 0.8343 | 0.2679 | 0.2518 | 0.2596 | 0.5810 |
| Naive Bayes Initial | 0.8144 | 0.2740 | 0.3693 | 0.3146 | 0.6694 |
| Naive Bayes Tuned | 0.8144 | 0.2740 | 0.3693 | 0.3146 | 0.6694 |
| Decision Tree Initial | 0.8133 | 0.2171 | 0.2374 | 0.2268 | 0.5622 |
| Decision Tree Tuned | 0.8252 | 0.2648 | 0.2902 | 0.2769 | 0.5959 |

Confusion matrix results:

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Baseline | 3199 | 0 | 417 | 0 |
| KNN Initial | 3136 | 63 | 353 | 64 |
| KNN Tuned | 2912 | 287 | 312 | 105 |
| Naive Bayes Initial | 2791 | 408 | 263 | 154 |
| Naive Bayes Tuned | 2791 | 408 | 263 | 154 |
| Decision Tree Initial | 2842 | 357 | 318 | 99 |
| Decision Tree Tuned | 2863 | 336 | 296 | 121 |

Conclusion:
Naive Bayes is the strongest preliminary candidate
among the three evaluated classifiers based on F1,
recall and ROC-AUC.

However, final model selection requires comparison
with the remaining classifiers.

## 10. Unsuccessful or Suboptimal Trials

| Trial | Observed Problem |
|---|---|
| Majority-class baseline | Failed to identify any positive cases |
| Unscaled KNN | Very low recall and F1 |
| KNN feature selection | Reduced validation performance |
| Naive Bayes feature selection | Reduced recall and F1 |
| Unrestricted Decision Tree | Severe overfitting |
| KNN with K=1 | Large generalization gap |
| KNN with K=101 or 201 | Zero training and validation F1 |
| Naive Bayes tuning | No improvement over initial settings |

These trials are retained as evidence of the
experimental process.

## 11. Methodological Limitations

- The dataset is imbalanced.
- Historical observations may not represent future campaigns.
- Pre-contact feature exclusions reduce available information.
- Tuned configurations were selected using the same
  cross-validation folds used in the preliminary comparison.
- Consequently, tuned validation results may be optimistic.
- Pooled out-of-fold metrics differ from mean fold metrics.
- Model scores are not necessarily calibrated probabilities.
- A small generalization gap alone does not establish
  good predictive performance.

## 12. Remaining Shared Project Experiments

- Random Forest
- Logistic Regression
- Support Vector Machine
- Remaining classifier tuning
- Additional scaling and feature selection comparisons
- Overall model comparison
- Decision threshold optimization
- Cost-sensitive error analysis
- Robustness testing
- Final held-out test evaluation
- Decision support application

These tasks remain pending at the time of this log.
