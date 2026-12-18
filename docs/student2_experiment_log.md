# Student 2 experiment log - Haya Abdat

All results below are executed evidence, not targets. Python 3.12.10; 125 unchanged pins. Original source, results and split fingerprints are preserved. See student2_reproducibility.md for strict KNN score differences despite identical classifications.

## Initial 5-fold F1

| model | train_mean | validation_mean | validation_std |
| --- | --- | --- | --- |
| Random Forest | 0.9955 | 0.2348 | 0.0679 |
| Logistic Regression | 0.2327 | 0.2183 | 0.0412 |
| SVM | 0.2627 | 0.1815 | 0.0669 |

## Controlled scaling

| model | metric | Scaled | Unscaled |
| --- | --- | --- | --- |
| Logistic Regression | f1 | 0.2183 | 0.2188 |
| Logistic Regression | roc_auc | 0.6787 | 0.6789 |
| SVM | f1 | 0.1815 | 0.0000 |
| SVM | roc_auc | 0.6373 | 0.5511 |

## MI selection

| model | metric | All features | MI k=12 |
| --- | --- | --- | --- |
| Logistic Regression | f1 | 0.2183 | 0.2247 |
| Logistic Regression | roc_auc | 0.6787 | 0.6761 |
| Random Forest | f1 | 0.2348 | 0.2528 |
| Random Forest | roc_auc | 0.6762 | 0.6255 |
| SVM | f1 | 0.1815 | 0.2086 |
| SVM | roc_auc | 0.6373 | 0.5744 |

## Tuned 5-fold F1 (selection estimates)

| model | train_mean | validation_mean | validation_std |
| --- | --- | --- | --- |
| Random Forest | 0.5352 | 0.3249 | 0.0444 |
| Logistic Regression | 0.3150 | 0.2996 | 0.0166 |
| SVM | 0.3639 | 0.3101 | 0.0284 |

## Nested pooled OOF comparison (5 outer, 3 inner folds)

| model | accuracy | precision | recall | f1 | roc_auc | average_precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.8847 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1153 | 3199.0000 | 0.0000 | 417.0000 | 0.0000 |
| KNN | 0.8426 | 0.2738 | 0.2206 | 0.2444 | 0.5890 | 0.1603 | 2955.0000 | 244.0000 | 325.0000 | 92.0000 |
| Naive Bayes | 0.8144 | 0.2740 | 0.3693 | 0.3146 | 0.6694 | 0.2749 | 2791.0000 | 408.0000 | 263.0000 | 154.0000 |
| Decision Tree | 0.7705 | 0.2079 | 0.3525 | 0.2616 | 0.5949 | 0.2414 | 2639.0000 | 560.0000 | 270.0000 | 147.0000 |
| Random Forest | 0.7901 | 0.2557 | 0.4293 | 0.3205 | 0.6782 | 0.3245 | 2678.0000 | 521.0000 | 238.0000 | 179.0000 |
| Logistic Regression | 0.7129 | 0.2085 | 0.5324 | 0.2996 | 0.6773 | 0.2912 | 2356.0000 | 843.0000 | 195.0000 | 222.0000 |
| SVM | 0.7456 | 0.2190 | 0.4700 | 0.2988 | 0.6649 | 0.2650 | 2500.0000 | 699.0000 | 221.0000 | 196.0000 |

## Error costs at model default thresholds

| model | cost_fn | total_cost | average_cost |
| --- | --- | --- | --- |
| Baseline | 1.0000 | 417.0000 | 0.1153 |
| Baseline | 3.0000 | 1251.0000 | 0.3460 |
| Baseline | 5.0000 | 2085.0000 | 0.5766 |
| KNN | 1.0000 | 569.0000 | 0.1574 |
| KNN | 3.0000 | 1219.0000 | 0.3371 |
| KNN | 5.0000 | 1869.0000 | 0.5169 |
| Naive Bayes | 1.0000 | 671.0000 | 0.1856 |
| Naive Bayes | 3.0000 | 1197.0000 | 0.3310 |
| Naive Bayes | 5.0000 | 1723.0000 | 0.4765 |
| Decision Tree | 1.0000 | 830.0000 | 0.2295 |
| Decision Tree | 3.0000 | 1370.0000 | 0.3789 |
| Decision Tree | 5.0000 | 1910.0000 | 0.5282 |
| Random Forest | 1.0000 | 759.0000 | 0.2099 |
| Random Forest | 3.0000 | 1235.0000 | 0.3415 |
| Random Forest | 5.0000 | 1711.0000 | 0.4732 |
| Logistic Regression | 1.0000 | 1038.0000 | 0.2871 |
| Logistic Regression | 3.0000 | 1428.0000 | 0.3949 |
| Logistic Regression | 5.0000 | 1818.0000 | 0.5028 |
| SVM | 1.0000 | 920.0000 | 0.2544 |
| SVM | 3.0000 | 1362.0000 | 0.3767 |
| SVM | 5.0000 | 1804.0000 | 0.4989 |

## Selected thresholds by hypothetical cost

| model | cost_fn | threshold | f1 | recall | total_cost |
| --- | --- | --- | --- | --- | --- |
| Baseline | 1.0000 | 0.5000 | 0.0000 | 0.0000 | 417.0000 |
| Baseline | 3.0000 | 0.5000 | 0.0000 | 0.0000 | 1251.0000 |
| Baseline | 5.0000 | 0.5000 | 0.0000 | 0.0000 | 2085.0000 |
| KNN | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 417.0000 |
| KNN | 3.0000 | 0.4000 | 0.2713 | 0.2638 | 1205.0000 |
| KNN | 5.0000 | 0.4000 | 0.2713 | 0.2638 | 1819.0000 |
| Naive Bayes | 1.0000 | 1.0000 | 0.2471 | 0.1559 | 396.0000 |
| Naive Bayes | 3.0000 | 1.0000 | 0.2610 | 0.1703 | 1094.0000 |
| Naive Bayes | 5.0000 | 0.8903 | 0.3288 | 0.3213 | 1679.0000 |
| Decision Tree | 1.0000 | 0.8919 | 0.2126 | 0.1295 | 400.0000 |
| Decision Tree | 3.0000 | 0.8065 | 0.2500 | 0.1631 | 1106.0000 |
| Decision Tree | 5.0000 | 0.8065 | 0.2500 | 0.1631 | 1804.0000 |
| Random Forest | 1.0000 | 0.7760 | 0.2323 | 0.1415 | 390.0000 |
| Random Forest | 3.0000 | 0.6300 | 0.3313 | 0.2590 | 1054.0000 |
| Random Forest | 5.0000 | 0.5798 | 0.3415 | 0.3189 | 1649.0000 |
| Logistic Regression | 1.0000 | 0.8290 | 0.2323 | 0.1415 | 390.0000 |
| Logistic Regression | 3.0000 | 0.6703 | 0.2955 | 0.2182 | 1086.0000 |
| Logistic Regression | 5.0000 | 0.5850 | 0.3201 | 0.3477 | 1704.0000 |
| SVM | 1.0000 | 1.3852 | 0.1314 | 0.0743 | 410.0000 |
| SVM | 3.0000 | 0.8126 | 0.2903 | 0.2398 | 1123.0000 |
| SVM | 5.0000 | 0.7265 | 0.2961 | 0.2638 | 1751.0000 |

## Complexity curves: actual training/validation F1

| model | parameter | value | train_mean | validation_mean |
| --- | --- | --- | --- | --- |
| Random Forest | max_depth | 1.0000 | 0.0000 | 0.0000 |
| Random Forest | max_depth | 2.0000 | 0.0000 | 0.0000 |
| Random Forest | max_depth | 3.0000 | 0.0071 | 0.0000 |
| Random Forest | max_depth | 5.0000 | 0.2364 | 0.1752 |
| Random Forest | max_depth | 8.0000 | 0.3384 | 0.2067 |
| Random Forest | max_depth | 15.0000 | 0.7079 | 0.2258 |
| Random Forest | max_depth | nan | 0.9955 | 0.2348 |
| Logistic Regression | C | 0.0010 | 0.0000 | 0.0000 |
| Logistic Regression | C | 0.0100 | 0.0012 | 0.0000 |
| Logistic Regression | C | 0.1000 | 0.1603 | 0.1448 |
| Logistic Regression | C | 1.0000 | 0.2327 | 0.2183 |
| Logistic Regression | C | 10.0000 | 0.2385 | 0.2213 |
| Logistic Regression | C | 100.0000 | 0.2384 | 0.2213 |
| SVM | C | 0.0010 | 0.0000 | 0.0000 |
| SVM | C | 0.0100 | 0.0000 | 0.0000 |
| SVM | C | 0.1000 | 0.0000 | 0.0000 |
| SVM | C | 1.0000 | 0.2627 | 0.1815 |
| SVM | C | 10.0000 | 0.4938 | 0.2307 |
| SVM | C | 100.0000 | 0.6573 | 0.2529 |

## Synthetic robustness (selected threshold)

| accuracy | precision | recall | f1 | roc_auc | average_precision | TN | FP | FN | TP | scenario | level | total_cost | f1_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8794 | 0.4596 | 0.2590 | 0.3313 | 0.6782 | 0.3245 | 3072.0000 | 127.0000 | 309.0000 | 108.0000 | clean | 0.0000 | 1054.0000 | 0.0000 |
| 0.8811 | 0.4700 | 0.2446 | 0.3218 | 0.6848 | 0.3174 | 3084.0000 | 115.0000 | 315.0000 | 102.0000 | missing | 0.0500 | 1060.0000 | -0.0095 |
| 0.8816 | 0.4721 | 0.2230 | 0.3029 | 0.6760 | 0.3049 | 3095.0000 | 104.0000 | 324.0000 | 93.0000 | missing | 0.1000 | 1076.0000 | -0.0284 |
| 0.8819 | 0.4684 | 0.1775 | 0.2574 | 0.6639 | 0.2919 | 3115.0000 | 84.0000 | 343.0000 | 74.0000 | missing | 0.2000 | 1113.0000 | -0.0739 |
| 0.8794 | 0.4592 | 0.2566 | 0.3292 | 0.6747 | 0.3183 | 3073.0000 | 126.0000 | 310.0000 | 107.0000 | noise | 0.0500 | 1056.0000 | -0.0021 |
| 0.8786 | 0.4526 | 0.2518 | 0.3236 | 0.6750 | 0.3161 | 3072.0000 | 127.0000 | 312.0000 | 105.0000 | noise | 0.1000 | 1063.0000 | -0.0077 |
| 0.8731 | 0.4095 | 0.2278 | 0.2928 | 0.6783 | 0.3032 | 3062.0000 | 137.0000 | 322.0000 | 95.0000 | noise | 0.2000 | 1103.0000 | -0.0385 |
| 0.8825 | 0.4813 | 0.2470 | 0.3265 | 0.6747 | 0.3137 | 3088.0000 | 111.0000 | 314.0000 | 103.0000 | unknown | 0.1000 | 1053.0000 | -0.0048 |
| 0.8775 | 0.4278 | 0.1847 | 0.2580 | 0.6560 | 0.2770 | 3096.0000 | 103.0000 | 340.0000 | 77.0000 | unknown | 0.3000 | 1123.0000 | -0.0733 |
| 0.8299 | 0.2750 | 0.2902 | 0.2824 | 0.6560 | 0.2686 | 2880.0000 | 319.0000 | 296.0000 | 121.0000 | shift | 0.5000 | 1207.0000 | -0.0489 |
| 0.7868 | 0.2108 | 0.3094 | 0.2507 | 0.6357 | 0.2667 | 2716.0000 | 483.0000 | 288.0000 | 129.0000 | shift | 1.0000 | 1347.0000 | -0.0806 |

## Search accounting

| model | configurations | search_space_size | cv_fits | refit_fits | seconds | best_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 12.0000 | 96.0000 | 60.0000 | 1.0000 | 133.8064 | 0.3249 |
| Logistic Regression | 12.0000 | 12.0000 | 60.0000 | 1.0000 | 12.6927 | 0.2996 |
| SVM | 18.0000 | 18.0000 | 90.0000 | 1.0000 | 224.0755 | 0.3101 |

RF randomized 12/96 with seed 42; LR 12 compatible L1/L2 configurations; SVM 18. Total 42 candidates, 210 CV fits and 3 full-training refits. Nested CV repeats search inside outer training folds; it is a separate computational experiment.

## Negative findings and interpretation

Unscaled SVM predicted no positive customers (F1=0). Scaling improved its ranking and detection. Unscaled LR generated five ConvergenceWarnings at max_iter=3000; its scores are recorded but are not evidence of a fully optimized solution. Scaled LR converged in the initial test. MI improved default-threshold F1 slightly but reduced ROC-AUC in all three initial models; it does not establish universally better predictive information. Dense auto MI treats encoded features using the same configuration as Student 1, a documented estimator limitation.

RF depth=1 has limited capacity, while unrestricted depth strongly fits training. Use the saved train/validation curves to distinguish observed patterns rather than assuming complexity must help. LR regularization changes may have only small effects; SVM high C increases training fit without a comparable validation gain. The wide RF initial F1 gap is evidence of overfitting.

Initial/tuned descriptive OOF results share tuning folds and are optimistic. Nested outer predictions exclude each sample from inner parameter selection, but choosing a model and threshold using these results still introduces adaptive selection bias. The independent final test was used only after a pushed freeze commit.

Final frozen candidate: Random Forest; threshold=0.630049; hypothetical FP=1, FN=3. Final held-out F1=0.318681, recall=0.278846, ROC-AUC=0.692428. Confusion matrix [[752, 49], [75, 29]] sums to 905. Frozen commit: cdf87fbdf073c33ef9686c5baba9b82079d1eb8d. Final metrics did not trigger any retuning.

Robustness corrupts only outer validation copies using outer-training statistics; no retraining on corrupted evaluation data occurs. Synthetic shift does not demonstrate real future performance. Error IDs and threshold-near cases are in student2_failure_cases.csv; subgroup results are descriptive and do not certify fairness. No calibration claim is made.

QA: 62 tests passed; all original file and dataset hashes unchanged.
