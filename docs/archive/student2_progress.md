# Student 2 implementation checklist

Owner: Haya Abdat. Branch: feature/student2-models-evaluation-app.
Latest user instructions authorize all phases, superseding the earlier RF-only stop.

- [x] Audit repository, original 28 tests and fixed split (previous session).
- [x] Install official signed Python 3.12.10 alongside preserved Python 3.14 environment.
- [x] Verify separate .venv312, all 125 pins and original 28 tests.
- [x] Reproduce Student 1 results in isolated workspace; preserve original file hashes.
- [x] Random Forest, Logistic Regression, SVM, with independent tests/results/commits.
- [x] Scaling, mutual information, tuning, complexity experiments (42 configurations / 210 fits).
- [x] OOF and nested model comparison.
- [x] Hypothetical error costs, threshold selection, robustness and failures.
- [x] Freeze and push selection BEFORE accessing holdout for final evaluation (cdf87fb).
- [x] Final evaluation, reproducible serialization, application.
- [x] 62 tests, independent reproduction, documentation, Arabic defense guide, 8-page report.
- [x] Final QA, commits/pushes, draft PR #2 for review (never merge).

All original files remain protected. Outputs use student2 names. Data and artifacts
remain ignored. No development script may load test.csv. Shared source/docs need
approval to edit; proposed shared documentation will be supplied separately.

Executed: RF nested F1=0.3205013, NB=0.3146067, LR=0.2995951, SVM=0.2987805.
RF threshold=0.6300493287 frozen and pushed at cdf87fb before final test.
Final test: F1=0.3186813, recall=.2788462, AUC=.6924277;
TN=752 FP=49 FN=75 TP=29. No retuning followed final evaluation.
All 62 tests passed in primary and independent environments; all three initial
CV result tables reproduce. Original 76 tracked files and data hashes unchanged.
Browser verified dashboard, negative-balance single prediction, synthetic batch
upload (3 scored, 1 prioritized), ranking and actual CSV download.
Report: 8 pages, all rendered and visually reviewed; actual app screenshots included.

Delivery: https://github.com/aeshamajid/BankReach-AI/pull/2 (draft).
Review requested from aeshamajid; no merge performed. Final handoff is recorded in
docs/student2_delivery_report.md. Main remains at 8d4c93b; original files untouched.

Student 1 strict reproduction has documented small KNN score/AUC differences:
two OOF score changes at fifth/sixth-neighbor ties, zero class mismatches. All
original data hashes match and original 98 tuning trials match excluding time.
See dedicated reproducibility report; do not claim bit-exact score reproduction.

New sources already written include app, decision functions, frozen-selection
guard, training and integrity verification, documentation builder and independent
verification. No original source/docs/results have been edited. Python 3.14 .venv
remains intact. Python 3.12.10 .venv312 is primary; independent environment has
the same full requirements installed. PDF tools are isolated in artifacts/authoring.
