# Integrated technical report DRAFT (eight planned pages)

## Page 1: BankReach AI - Machine Learning Decision Support System

Joint technical report DRAFT for Aesha Odeh and Haya Abdat review. An-Najah National University, Computer Engineering. Data Mining & Machine Learning semester project.

Abstract. BankReach AI prioritizes customers for term-deposit marketing using a reproducible binary-classification workflow. Six classifiers and a majority baseline were studied. Random Forest was selected using training-derived nested evidence, then a cost-sensitive threshold was frozen before independent test evaluation. Final F1=0.3187, recall=0.2788, ROC-AUC=0.6924. These are historical predictive results, not proof of marketing impact.

Problem and decision. Bank staff prioritize outreach. A false positive consumes contact resources; a false negative misses a potential subscriber. The application supports human judgment, not guaranteed subscription or automatic financial decisions.

Dataset. UCI Bank Marketing bank.csv has 4,521 records and 16 original predictors. We retain 11 pre-contact predictors. The original stratified seed-42 split contains 3,616 training and 905 test records.

| Subset | Records | No | Yes |
| --- | --- | --- | --- |
| All | 4521.0000 | 4000.0000 | 521.0000 |
| Training | 3616.0000 | 3199.0000 | 417.0000 |
| Test | 905.0000 | 801.0000 | 104.0000 |

## Page 2: Data quality, preprocessing and reproducibility

Aesha investigated missing values, duplicates, unknown categories, outliers and imbalance. Original bank.csv contains zero NaN values and duplicate rows. Unknown text categories remain meaningful categories. Extreme numeric values were investigated with IQR and plots, not arbitrarily removed.

Leakage prevention. Call duration is unavailable before contact. Duration, campaign, contact, day and month are excluded. Numerical features are age, balance, pdays and previous. Categorical features are job, marital, education, default, housing, loan and poutcome. Negative balances are valid; pdays=-1 means no earlier contact.

Shared preprocessing uses training-fitted median imputation, categorical constant imputation, one-hot encoding and optional StandardScaler. Full-training fitting produces 33 columns. All learned transforms and MI selection are inside each CV pipeline.

Both Python environments are preserved. The separate official signed Python 3.12.10 environment matches all 125 pins. Original 28 tests passed. Dataset split hashes are byte-identical. Original source, figures and tables remain unchanged.

Reproduction limitation. All 25,312 original OOF classifications match. Two KNN scores differ at tied fifth/sixth neighbor distances; pooled initial KNN ROC-AUC differs by 0.0005401. Strict mismatch flags are retained; no original result is replaced. The 98 original tuning trials reproduce within strict numeric tolerance excluding time columns.

![Executed experimental evidence](../../results/figures/class_distribution.png)

## Page 3: Models and controlled experiments

Aesha implemented KNN, Gaussian Naive Bayes, Gini Decision Tree, the majority baseline and NumPy KNN. The original custom implementation is retained and verified against sklearn on matched inputs; minor score differences are disclosed.

Haya adds Random Forest (bootstrap trees and randomized split features), scaled Logistic Regression (sigmoid linear log-odds with regularization), and scaled SVM (maximum-margin RBF/linear kernels). sklearn 1.10 alpha=1/C and l1_ratio preserve compatible LR regularization; SVC margins are never called probabilities.

Scaling is controlled with fixed data, features, folds and parameters. Unscaled SVM F1=0 versus scaled 0.1815. Unscaled LR did not converge in five folds at 3000 iterations; these results are explicitly qualified. MI k=12 slightly improves F1 but reduces initial ROC-AUC across all three models; dense auto MI treatment matches Aesha and is a limitation.

Tuning uses F1: RF samples 12 of 96 seeded configurations, LR searches 12 and SVM 18, totaling 210 CV fits plus 3 refits. Every trial is saved. Depth/C curves show actual generalization gaps; RF initial training F1=0.9955 versus validation 0.2348 illustrates overfitting. High SVM C improves training much more than validation.

| model | train_mean | validation_mean | validation_std |
| --- | --- | --- | --- |
| Random Forest | 0.5352 | 0.3249 | 0.0444 |
| Logistic Regression | 0.3150 | 0.2996 | 0.0166 |
| SVM | 0.3639 | 0.3101 | 0.0284 |

![Executed experimental evidence](../../results/figures/student2_model_complexity.png)

## Page 4: Nested evaluation and comprehensive model comparison

Initial/tuned pooled OOF comparisons preserve Student 1 results and use the same training order and outer folds. Pooled metrics differ from mean-fold metrics. Reusing tuning folds gives optimistic selection estimates.

A separate nested comparison uses the original five outer folds and three inner stratified folds. Hyperparameters are chosen without the corresponding outer-validation samples. Old-model nested grids are deliberately limited and documented; they are not replacements for Aesha's experiments.

The final candidate rule uses highest nested default-threshold pooled F1, then Average Precision. Comparing model families and selecting a threshold on these outer predictions remains adaptive; only the final frozen-model test provides independent final evidence. Accuracy alone is misleading: the majority baseline attains 0.8847 while recalling zero subscribers.

| model | precision | recall | f1 | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1153 |
| KNN | 0.2738 | 0.2206 | 0.2444 | 0.5890 | 0.1603 |
| Naive Bayes | 0.2740 | 0.3693 | 0.3146 | 0.6694 | 0.2749 |
| Decision Tree | 0.2079 | 0.3525 | 0.2616 | 0.5949 | 0.2414 |
| Random Forest | 0.2557 | 0.4293 | 0.3205 | 0.6782 | 0.3245 |
| Logistic Regression | 0.2085 | 0.5324 | 0.2996 | 0.6773 | 0.2912 |
| SVM | 0.2190 | 0.4700 | 0.2988 | 0.6649 | 0.2650 |

![Executed experimental evidence](../../results/figures/student2_nested_curves.png)

## Page 5: Error costs, threshold selection and score interpretation

Total cost = FP x Cost_FP + FN x Cost_FN. Experiments use hypothetical (1,1), (1,3) and (1,5) units. No actual bank financial error costs are supplied.

Selected model: Random Forest. The FP=1, FN=3 scenario expresses greater concern about missed subscribers. The threshold 0.630049 minimizes empirical validation cost, breaking ties by F1 then higher threshold. At this threshold, nested-derived F1=0.3313, recall=0.2590, cost=1054.

Threshold curves show the precision-recall-cost tradeoff; moving a threshold changes decisions, not the underlying ranking scores. The selected threshold is applied unchanged at final evaluation. Pooled thresholds may transfer imperfectly between separately fitted models, especially uncalibrated SVM margins.

Probability-based outputs are explicitly uncalibrated model scores. Brier diagnostics are saved for probabilistic classifiers; they do not constitute calibration. No calibrated individual-probability claim is made. Threshold/model selection bias is acknowledged.

| cost_fn | threshold | precision | recall | f1 | total_cost |
| --- | --- | --- | --- | --- | --- |
| 1.0000 | 0.7760 | 0.6484 | 0.1415 | 0.2323 | 390.0000 |
| 3.0000 | 0.6300 | 0.4596 | 0.2590 | 0.3313 | 1054.0000 |
| 5.0000 | 0.5798 | 0.3674 | 0.3189 | 0.3415 | 1649.0000 |

![Executed experimental evidence](../../results/figures/student2_thresholds.png)

## Page 6: Robustness, subgroup observations and failures

Each stress-test model fits only outer-training rows using inner-selected hyperparameters. Independent copies of outer-validation inputs receive 5/10/20% missing cells, numerical Gaussian noise relative to outer-training SD, unseen categories and synthetic distribution shifts. Models are not retrained on corrupted inputs.

Sentinel pdays=-1 and valid feature ranges are preserved. Negative balances remain allowed. Original data files never change. These synthetic shifts do not simulate all future populations or certify real-world robustness.

Failure analysis stores training-row IDs, actual/predicted classes, scores and distance to the threshold. FP cases waste hypothetical contacts; FN cases miss potential subscribers. Age/contact-history subgroup results are observational, with limited positive samples; they are not causal or a fairness certification.

| scenario | level | precision | recall | f1 | roc_auc | total_cost |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 0.0000 | 0.4596 | 0.2590 | 0.3313 | 0.6782 | 1054.0000 |
| missing | 0.0500 | 0.4700 | 0.2446 | 0.3218 | 0.6848 | 1060.0000 |
| missing | 0.1000 | 0.4721 | 0.2230 | 0.3029 | 0.6760 | 1076.0000 |
| missing | 0.2000 | 0.4684 | 0.1775 | 0.2574 | 0.6639 | 1113.0000 |
| noise | 0.0500 | 0.4592 | 0.2566 | 0.3292 | 0.6747 | 1056.0000 |
| noise | 0.1000 | 0.4526 | 0.2518 | 0.3236 | 0.6750 | 1063.0000 |
| noise | 0.2000 | 0.4095 | 0.2278 | 0.2928 | 0.6783 | 1103.0000 |
| unknown | 0.1000 | 0.4813 | 0.2470 | 0.3265 | 0.6747 | 1053.0000 |
| unknown | 0.3000 | 0.4278 | 0.1847 | 0.2580 | 0.6560 | 1123.0000 |
| shift | 0.5000 | 0.2750 | 0.2902 | 0.2824 | 0.6560 | 1207.0000 |
| shift | 1.0000 | 0.2108 | 0.3094 | 0.2507 | 0.6357 | 1347.0000 |

![Executed experimental evidence](../../results/figures/student2_robustness.png)

## Page 7: Frozen final evaluation and decision-support application

Model, features, preprocessing, parameters, score type, costs and threshold were committed and pushed before final evaluation. Freeze commit: cdf87fbdf073c33ef9686c5baba9b82079d1eb8d. The final script checks committed configuration, remote branch synchronization and existing evidence before reading test.csv.

The pipeline was fitted on all 3,616 training records, then evaluated once on 905 held-out records. Confusion matrix [[752, 49], [75, 29]] sums to 905. Hypothetical FP+3FN cost=274. Results were not used to retune the decision.

The local Streamlit application supplies Dashboard, single-customer prediction, batch scoring/ranking/download, Model Insights and methodology pages. It loads the actual Joblib pipeline and matching frozen metadata. Exact 11-column validation permits negative balances and pdays=-1, imputes blanks and rejects invalid numbers or leakage fields.

Actual score, threshold, class and a cautious outreach recommendation are displayed. Uploaded customer data is processed locally, not used for retraining. Uncalibrated outputs and historical-data limits are visible. The model artifact is regenerated from source and stays ignored in Git.

| Metric | Final value |
| --- | --- |
| accuracy | 0.8630 |
| precision | 0.3718 |
| recall | 0.2788 |
| f1 | 0.3187 |
| roc_auc | 0.6924 |
| average_precision | 0.3085 |

![Executed experimental evidence](../../results/figures/student2_final_test.png)

## Page 8: Verification, contributions, limitations and references

QA confirms 62 passing tests including the original 28; pip check and compilation passed. All 76 original tracked files and data hashes remain unchanged. Independent environment verification is recorded separately; its report gives exact checks and results. Model save/load and unseen single/batch inference are tested. Final test evaluation is not repeated for reproduction.

Contributions. Aesha Odeh: dataset, shared preprocessing/configuration, baseline/KNN/NB/DT, NumPy KNN, initial experiments and documentation. Haya Abdat: additional classifiers, controlled studies, nested comparison, costs, thresholds, robustness, frozen final evaluation, serialization, application and extended QA/documentation. Separate commits preserve authorship history.

Limitations. Historical single-dataset performance does not establish prospective or causal benefit. Minority-positive counts are limited. Dense MI assumptions, finite search budgets, nested model/threshold selection adaptation, uncalibrated scores and synthetic corruption constrain interpretation. No actual bank costs or demographic fairness certification is available.

AI assistance. ChatGPT/Codex assisted implementation, debugging, test design, experiment execution and interpretation. Both students are responsible for understanding, reproducing and defending their submitted work. This report is a joint-review draft, not a claim of independent unaided authorship.

References: UCI Bank Marketing (Moro et al.), https://archive.ics.uci.edu/dataset/222/bank+marketing ; original university project specification supplied by the instructor; sklearn 1.10 documentation for RandomForestClassifier, LogisticRegression, SVC and nested cross-validation; python.org release 3.12.10. Detailed URLs and reproducible commands appear in student2_model_documentation.md and application_guide.md.

Practical assessment. Predict the effect of depth, regularization, kernel, feature or threshold changes before running training-derived validation exercises. Never alter the frozen final decision or reuse the held-out test for practice. See the Arabic ../haya/defense_guide.md.

![Executed experimental evidence](../../results/figures/student2_app_dashboard.jpg)

