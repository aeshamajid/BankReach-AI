# Instructor requirements and verification evidence

Status vocabulary: **Verified** = executed and inspected; **Implemented** = source
exists but not yet verified; **Blocked** = cannot complete; **Optional** = additional
feature. Final environment verification is recorded separately and must pass before
delivery. Original university brief: two-page supplied PDF. This matrix maps its
requirements and the user's more detailed Student 2 instructions to evidence.

| Requirement / rubric | Status | Implementation and actual evidence |
|---|---|---|
| Real problem, decision, errors and intended user (10 marks) | Verified | `README.md`, `docs/data_dictionary.md`, `docs/haya/model_documentation.md`; application explains outreach priority, FP and FN |
| Maximum two students | Verified | Aesha Odeh and Haya Abdat, `docs/haya/contributions.md`; attribution preserved |
| Documented >=2,000 records and >=10 meaningful features | Verified | UCI bank.csv, 4,521 records, 11 eligible inputs; original download script and reproducibility hashes |
| Missing values, unknowns, duplicates, imbalance, outliers | Verified | Original EDA and IQR tables reproduced in isolated workspace; zero NaN/duplicates; classes 4000/521; original source unchanged |
| Fixed stratified holdout | Verified | 3616/905, seed 42, class counts 3199/417 and 801/104; hashes unchanged in `student1_reproducibility.json` and `student2_quality_assurance.json` |
| Leakage prevention and fold-specific preprocessing (10 marks) | Verified | Original `src/preprocessing/pipeline.py`; excluded post-contact fields; new training-only loader and leakage guard tests |
| At least five classifiers plus baseline (20 marks) | Verified | Six classifiers plus baseline; factories in `src/models/`, `student2_nested_comparison.csv`; all train-only initial/CV runs executed |
| NumPy algorithm and library verification | Verified, score limitation disclosed | Aesha's NumPy KNN preserved; classifications agree; original and reproduced score differences at neighbor ties are explicitly recorded |
| Controlled scaling (20 marks experiments) | Verified | `student2_scaling_experiment.csv`; unscaled SVM F1=0, scaled=0.1815; five unscaled LR convergence warnings retained |
| Fold-specific feature selection | Verified | MI k=12 in pipeline; 180 selected feature records; comparison CSV and figure; dense MI assumptions disclosed |
| Hyperparameter optimization | Verified | 42 configurations / 210 CV fits / 3 refits; 12 RF samples from 96, 12 LR, 18 SVM; all trials and best parameters saved |
| Overfitting and underfitting | Verified | `student2_model_complexity.csv` and figure; RF depth and LR/SVM C varied one at a time; no invented patterns |
| Precision, Recall, F1, ROC-AUC and confusion matrices | Verified | Initial/tuned OOF and nested results for all models; confusion matrices sum to 3616; AP included |
| Hyperparameter selection bias | Verified | Five outer folds with three inner folds; separate from descriptive same-fold tuning estimates; remaining family/threshold selection adaptation disclosed |
| Error costs (10 marks interpretation) | Verified | Hypothetical FP:FN = 1:1, 1:3, 1:5; total and average costs saved; not actual bank money |
| Validation-derived threshold | Verified | 201 score quantiles plus endpoints/default; RF threshold 0.6300493287; cost 1235 -> 1054 at 1:3; no heldout tuning |
| Calibration / confidence honesty | Verified | Brier diagnostics; app labels uncalibrated scores, SVM margins; no calibrated-probability claim |
| Robustness to missing, noise and shift | Verified | 11 conditions on outer-validation copies; pdays=-1 preserved; original data unchanged; corruption confusion matrices saved |
| Failure and subgroup analysis | Verified | `student2_failure_cases.csv`, `student2_subgroups.csv`; no raw customer feature dataset uploaded; no causal/fairness certification claimed |
| Frozen final model choice | Verified | `docs/final_model_selection.md`, frozen JSON; committed/pushed at `cdf87fb` before test access; guard tests reject wrong/unpushed state |
| Independent final test | Verified | 905 predictions; TN=752 FP=49 FN=75 TP=29; F1=.318681, AUC=.692428; no subsequent tuning; original test hash unchanged |
| Reproducible serialization (5 marks code/reproducibility) | Verified | `src/train_final_model.py`; Joblib artifact + metadata regenerated from training only; save/load predictions checked; binary remains ignored |
| Functional decision support app (5 marks) | Verified | Five Streamlit pages; actual model inference, negative balances, pdays=-1, missing/unknown handling; AppTest passes; browser confirms synthetic inference |
| Batch ranking and CSV download | Verified / Optional enhancement | Browser uploaded 3 synthetic customers, prioritized 1, downloaded ranked scores; screenshot `student2_app_batch.jpg`; tests check order and validation |
| Automated testing and original preservation | Verified | 62 tests passed in 42.99s on primary environment; original 28 retained; all 76 original tracked file hashes and all data hashes unchanged |
| Separate Python 3.12 environment | Verified | Official signed Python 3.12.10, `.venv312`, 125 pins match and pip check passes; original .venv 3.14 remains intact |
| Independent clean workspace / fresh environment | Verified | `experiments/verify_student2_reproducibility.py`, separate installed environment and copied tracked files; all 62 tests and three model CV reproductions pass in `student2_independent_verification.json`; final holdout is not reevaluated |
| Stable dataset source / dictionary / reproducible dependencies | Verified | Original UCI source link, dictionary, scripts, requirements preserved; `docs/application_guide.md` |
| Experiment log incl. negative results | Verified | `docs/haya/experiment_log.md`, complete trial CSVs and warnings; original log preserved |
| 6-10 page technical report | Verified | [BankReach AI final joint technical report](BankReach_AI_Technical_Report.pdf): 10 pages; original results and figures, shared contribution statement, AI disclosure and rendered visual review |
| Individual contribution and AI disclosure | Verified | `docs/individual_contributions.md`, `docs/haya/contributions.md` and final report; Aesha used ChatGPT, Haya used Codex |
| Individual practical defense (20 marks) | Prepared; student assessment remains human | Arabic `docs/haya/defense_guide.md` and safe `student2_defense_exercises.py`; actual depth/feature-removal exercise executed without frozen/test changes |
| Git history and review | Verified commits/push; review remains human | Existing feature branch, independent commits; no main commit, destructive Git command, force push or merge; draft PR delivery recorded in final handoff |

Known limitations are scientific rather than hidden: modest positive-class recall,
uncalibrated outputs, limited historical data, finite search budgets, small differences
between candidate metrics, adaptive validation selection and synthetic rather than
prospective robustness. Strict Student 1 score reproduction is not exact at KNN ties.

Restricted AppTest runs stalled; running with normal host permissions passed all
three AppTest tests. No test was skipped or weakened to obtain success. Final test
evaluation was not repeated while diagnosing application tests.

Final documentation note: this matrix records the earlier technical verification. The joint report supersedes the PDF draft, which remains in Git history with its source and generator. The final README, shared contribution statement and documentation layout are intentional documentation changes after the original-file integrity check; the recorded evidence and experiment outputs remain unchanged.
