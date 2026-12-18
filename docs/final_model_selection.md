# Frozen final model selection

Selected using training-derived validation only. No final test metrics were used.

```json
{
  "model": "Random Forest",
  "threshold": 0.6300493286864146,
  "score_type": "uncalibrated_score",
  "cost_fp": 1,
  "cost_fn": 3,
  "model_rule": "Highest nested outer pooled F1 at model default; AP breaks ties",
  "threshold_rule": "Lowest FP+3FN cost among 201 score-quantile grid thresholds plus default/endpoints; F1 then higher threshold break ties",
  "limitations": "Model/threshold selection across outer predictions remains adaptive. Outer CV evaluates inner tuning, not the entire model-and-threshold selection. Final independent holdout is reserved for the frozen decision.",
  "parameters": {
    "classifier__n_estimators": 200,
    "classifier__min_samples_split": 2,
    "classifier__min_samples_leaf": 5,
    "classifier__max_features": 0.7,
    "classifier__max_depth": 8,
    "classifier__class_weight": "balanced"
  },
  "input_features": [
    "age",
    "balance",
    "pdays",
    "previous",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "poutcome"
  ],
  "random_state": 42,
  "python": "3.12.10",
  "training_sha256": "6372fea9d0152152ad9a51867ed3a2120e08da0e325429de28914f3001ddd40c",
  "preprocessing": "Original shared pipeline, fold-specific fitting; all 11 original features",
  "calibration": "None. Outputs are explicitly labelled model scores, not calibrated probabilities.",
  "selection_evidence": [
    "student2_nested_comparison.csv",
    "student2_threshold_choices.csv",
    "student2_robustness.csv"
  ],
  "freeze_status": "Must be committed and pushed before final evaluation",
  "selection_tradeoff": {
    "best_cost_model_under_1_to_3": "Random Forest",
    "best_validation_cost": 1054.0,
    "selected_model_validation_cost": 1054.0,
    "reason": "Model family follows the predeclared nested default-F1 rule; costs set its threshold. This is not a claim that the selected family minimizes every hypothetical cost. Small validation differences are not statistical proof of superiority."
  }
}
```

Rule: highest nested default-threshold pooled F1 (AP tie-break). The hypothetical FP=1, FN=3 cost expresses a preference to avoid missed subscribers. The threshold minimizes this validation cost. Robustness results are stress tests, not evidence of future production performance. The nested score protects against inner hyperparameter leakage; selecting a model and threshold on these outer scores still introduces selection optimism. Only the frozen holdout evaluation is independent.

Actual nested evidence:

```text
              model  accuracy  precision   recall       f1  roc_auc  average_precision   TN  FP  FN  TP
           Baseline  0.884679   0.000000 0.000000 0.000000 0.500000           0.115321 3199   0 417   0
                KNN  0.842644   0.273810 0.220624 0.244356 0.588983           0.160296 2955 244 325  92
        Naive Bayes  0.814436   0.274021 0.369305 0.314607 0.669352           0.274892 2791 408 263 154
      Decision Tree  0.770465   0.207921 0.352518 0.261566 0.594925           0.241394 2639 560 270 147
      Random Forest  0.790100   0.255714 0.429257 0.320501 0.678215           0.324493 2678 521 238 179
Logistic Regression  0.712942   0.208451 0.532374 0.299595 0.677261           0.291165 2356 843 195 222
                SVM  0.745575   0.218994 0.470024 0.298780 0.664937           0.265028 2500 699 221 196
```

The cost comparison and selection tradeoff are explicitly recorded in the JSON above. No claim is made that one family wins all metrics or all cost scenarios.
