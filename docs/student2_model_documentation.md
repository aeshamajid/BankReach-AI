# Student 2 model implementation and methodology

Haya Abdat extends Aesha Odeh's original work using new files only. Models share
the original feature list and preprocessing implementation; each factory is safe
to import without reading data, training a model or writing results.

## Random Forest

`src/models/random_forest_model.py` builds 100 seeded bootstrap Gini trees initially.
At each split, a random subset of features is eligible; diversity helps reduce
variance compared with a single unrestricted tree. sklearn averages class scores
from trees and chooses the highest class, rather than just hard majority voting.
Numerical scaling is disabled initially because axis-aligned split order usually
does not need it. A forest can still overfit and perform poorly on rare positives.
See `student2_random_forest.md` for the actual initial results and interpretation.

## Logistic Regression

`src/models/logistic_regression_model.py` uses scaled features, a linear log-odds
boundary and a sigmoid score. Coefficients describe conditional score associations,
not causal effects. Regularization shrinks coefficients; L1 can set some to zero,
while L2 penalizes squared magnitudes. In sklearn 1.10, alpha replaces deprecated C;
alpha=1/C, so smaller C (larger alpha) means stronger regularization. The factory
accepts C for teaching exercises and translates it before model construction.
The compatible search uses L2/lbfgs and L1/newton-cd-gram via l1_ratio=0 or 1.
The initial solver has max_iter=3000. Convergence warnings are recorded, not hidden.

## Support Vector Machine

`src/models/svm_model.py` uses scaled features and RBF SVC initially. A soft margin
balances boundary width and classification violations through C. Larger C penalizes
violations more strongly. gamma sets RBF locality: large gamma gives very local
influence and can overfit. Support vectors determine the boundary. Linear and RBF
kernels are searched using compatible grids. Ranking metrics use decision_function;
the default class threshold is zero. Margins are not probabilities. Deprecated
SVC probability is not explicitly enabled. Calibration is not claimed.

## Controlled experiments and evaluation

`experiments/student2_experiments.py` supports separate scaling, MI selection,
tuning and one-factor complexity entry points. All use only training data and
the original seed-42 five stratified folds. Preprocessing and MI are inside the
pipeline. MI k=12 uses the same dense-input auto treatment as Student 1; one-hot
columns are not specially marked discrete. This is a methodological limitation
and may affect MI estimates. No claim that selection must improve results is made.
Selected feature names are saved per fold.

RF uses a seeded randomized sample of 12 of 96 configurations to keep computation
reasonable. LR searches 12 compatible combinations. SVM search details and actual
counts are saved in `student2_search_summary.json`. All trial scores and negative
findings are retained. Training and validation means and population SD are saved
for Accuracy, Precision, Recall, F1, ROC-AUC and Average Precision.

`evaluate_student2_models.py` produces initial/tuned pooled OOF scores and classes
in the original training order. `compare_all_models.py` preserves Student 1's
original descriptive metrics and computes separate nested results for all six
classifiers plus the baseline. Nested CV uses the original five outer folds and
three seeded stratified inner folds to limit computation. Thus inner search scores
are not directly comparable to the five-fold full-training tuning scores.
The old-model nested grids are explicitly smaller than Aesha's original exhaustive
grids; this is a fresh, limited computational comparison, not a replacement for her
experiments. Outer-fold parameters and counts are recorded. Pooled OOF metrics are
not means of fold metrics; neither should be labelled independent test performance.

The final model rule ranks nested default-threshold pooled F1 and breaks ties by
Average Precision. Hypothetical FP=1, FN=3 costs set the threshold rule. Outer-CV
model and threshold selection remains adaptive, so the final held-out evaluation
is necessary. Score scales may differ between outer-fitted models, particularly
SVM margins; an empirical pooled threshold has this transfer limitation.

## Robustness, deployment and limitations

`robustness_experiment.py` fits each selected candidate using outer-training rows
and the corresponding inner-selected parameters, then corrupts independent copies
of outer validation inputs. It tests 5/10/20% missing cells, 5/10/20% numerical
noise relative to outer-training SD, unseen categories, and synthetic shifts.
Noise preserves pdays=-1, non-negative contact counts, valid ages and negative
balances. Models are not retrained on corrupted validation inputs. These stress
tests are not proof of robustness to real future populations. Subgroups and errors
are descriptive; no fairness certification or causal conclusions are claimed.

Frozen JSON and selection documentation are committed and pushed before the
one-time final evaluation. The fitted pipeline is regenerated using training only,
serialized locally with metadata, and checked after loading. `decision_support.py`
centralizes validation, cost, threshold and ranking rules for the app and tests.
The application uses actual artifacts and generated evidence. The raw dataset,
virtual environments, local model and temporary workspaces are never uploaded.

Sources: [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html),
[Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
[SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html),
[nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

AI disclosure: Codex assisted code, tests, experiment execution and interpretation.
Haya and Aesha must independently understand, reproduce, explain and modify their
submitted contributions.
