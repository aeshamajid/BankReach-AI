# Random Forest - Haya Abdat

Run with `.venv312/Scripts/python.exe src/models/random_forest_model.py`.
Implementation: `src/models/random_forest_model.py`; tests: `tests/test_random_forest.py`.
Result: `results/tables/student2_random_forest_results.csv`.

100 Gini trees, bootstrap sampling, random feature subsets (`sqrt`), seed 42,
unscaled original preprocessing inside each of the original five stratified folds.
Only the 3,616 training records and 11 eligible features are read. Standard deviation
is the population standard deviation of five fold scores, matching Student 1.

| Metric | Train mean | Validation mean | Validation SD |
|---|---:|---:|---:|
| Accuracy | 0.998963 | 0.883296 | 0.003139 |
| Precision | 1.000000 | 0.489098 | 0.049210 |
| Recall | 0.991005 | 0.160872 | 0.062056 |
| F1 | 0.995481 | 0.234816 | 0.067883 |
| ROC-AUC | 0.999994 | 0.676168 | 0.032681 |
| Average Precision | 0.999936 | 0.296171 | 0.044349 |

The large training-validation F1 gap is evidence of overfitting. At the initial
default threshold the forest misses most positive customers: recall is only 0.161.
Accuracy is close to the majority baseline; it is not evidence of useful positive
class detection by itself. Ranking performance is more promising than default
threshold recall. Tuning and validation-derived threshold analysis are needed;
these results do not justify final model selection or accessing the held-out test.

ببساطة: كل شجرة بتشوف عينة Bootstrap مختلفة، وبتجرب مجموعة عشوائية من الميزات
عند كل انقسام. هذا التنوع يقلل تشابه أخطاء الأشجار. التصنيف في scikit-learn
يستخدم متوسط درجات الفئات من الأشجار ثم يختار الفئة الأعلى؛ ليس تصويتاً صلباً
فقط. عدد الأشجار يزيد استقرار المتوسط، بينما عمق الشجرة يتحكم بقدرتها على حفظ
التدريب. النتيجة الفعلية هنا: حفظ التدريب قوي، لكن اكتشاف المشتركين في التحقق ضعيف.

Verification: original 28 tests plus two RF tests passed (30 total, 6.12 seconds).
Python 3.12.10; original pinned dependencies unchanged. AI assistance: Codex helped
implementation, testing and interpretation; Haya must reproduce and defend this work.
