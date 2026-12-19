# Separate environment and Student 1 reproducibility

The original `.venv` (Python 3.14.3) remains intact. Python 3.12.10 was downloaded
over HTTPS from python.org; Authenticode status was Valid and the signer was Python
Software Foundation. Installer exited 0. `.venv312` was created separately and is
excluded locally using `.git/info/exclude`, without editing Student 1's `.gitignore`.
All 125 requirements pins match. `pip check` passed. The original 28 tests passed
on Python 3.12.10 in 25.21 seconds.

`experiments/verify_student1_reproducibility.py` copies the baseline tracked files
and ignored data to `artifacts/student1_reproduction`, executes original scripts
there, and compares saved tables. Original source, figures, tables and data remain
unchanged. Hash evidence is in `results/tables/student1_reproducibility.json`.
The dataset split hashes are byte-identical. The 98 original tuning trials match
at atol=1e-8, rtol=1e-6 after excluding execution-time columns.

Strict numerical reproduction is NOT exact for KNN. All 25,312 original OOF class
predictions match. Two KNN Initial scores change: row 2792 (fold 1) 0.2 -> 0.4,
and row 2960 (fold 4) 0.2 -> 0.0. In both cases the fifth and sixth nearest distances
are exactly tied in the diagnostic calculation. KNN pooled AUC changes from
0.6278509546 to 0.6283910665 (absolute 0.0005401118). Some mean/std AUC and score
agreement summaries also vary. This is consistent with boundary-tie ordering and
numerical implementation differences; Python version alone does not guarantee
identical neighbor choices on different runtimes/CPUs. No cause beyond the observed
ties is claimed as proven. We retain strict mismatch flags and separately assess
aggregate differences against a documented absolute bound of 0.003, requiring
unchanged classifications and tied boundaries for differing OOF scores.

No original results are replaced. Subsequent integrated comparisons retain and
label Student 1's original evidence. Nested comparisons are recomputed independently.

Compatibility: sklearn 1.10 deprecates LogisticRegression C, so new code uses alpha
(alpha=1/C). L1/L2 use l1_ratio and compatible solvers. SVC probability is also
deprecated; new SVC code leaves it unset and uses decision_function margins.

Sources: [official Python release](https://www.python.org/downloads/release/python-31210/),
[LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
[SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).
