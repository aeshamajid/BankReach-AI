# Student 2 implementation checklist

Owner: Haya Abdat. Branch: feature/student2-models-evaluation-app.
Latest user instructions authorize all phases, superseding the earlier RF-only stop.

- [x] Audit repository, original 28 tests and fixed split (previous session).
- [x] Install official signed Python 3.12.10 alongside preserved Python 3.14 environment.
- [ ] Verify separate .venv312, all pins and original tests.
- [ ] Reproduce Student 1 results in isolated workspace; preserve original file hashes.
- [ ] Random Forest, Logistic Regression, SVM, with independent tests/results/commits.
- [ ] Scaling, mutual information, tuning, complexity experiments.
- [ ] OOF and nested model comparison.
- [ ] Hypothetical error costs, threshold selection, robustness and failures.
- [ ] Freeze and push selection BEFORE accessing holdout for final evaluation.
- [ ] Final evaluation, reproducible serialization, application.
- [ ] Tests, independent reproduction, documentation, Arabic defense guide, report.
- [ ] Final QA, commits/pushes, draft PR for review (never merge).

All original files remain protected. Outputs use student2 names. Data and artifacts
remain ignored. No development script may load test.csv. Shared source/docs need
approval to edit; proposed shared documentation will be supplied separately.
