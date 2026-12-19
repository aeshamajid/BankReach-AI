# تقرير تسليم Student 2 — هيا عبدات

اكتمل نطاق أحدث تعليماتك: النماذج الثلاثة، التجارب والتقييم والتطبيق والتوثيق، دون تعديل عمل Aesha.

## التحقق الفعلي

- Python 3.12.10 في .venv312 منفصلة؛ البيئة القديمة .venv 3.14 محفوظة.
- 125 إصدار اعتماد مطابق، وpip check ناجح.
- 62 اختباراً نجحت في البيئة الأساسية خلال 42.99 ثانية.
- 62 اختباراً نجحت في بيئة مستقلة ونسخة ملفات نظيفة خلال 12.55 ثانية.
- نتائج CV الأولية للغابة والانحدار وSVM تطابقت في التحقق المستقل عند atol=1e-8 وrtol=1e-6.
- جميع ملفات Aesha الأصلية الـ76 وبصمات البيانات بقيت كما هي.
- bank.csv: 4521 سجلاً؛ 3616 تدريب و905 اختبار، تقسيم طبقي 80/20 وبذرة42.
- لا بيانات خام أو أسرار أو بيئات أو ملف نموذج ثنائي في الرفع.

## مقارنة Nested CV — ليست نتائج الاختبار النهائي

| model | accuracy | precision | recall | f1 | roc_auc | average_precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.8847 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1153 | 3199 | 0 | 417 | 0 |
| KNN | 0.8426 | 0.2738 | 0.2206 | 0.2444 | 0.5890 | 0.1603 | 2955 | 244 | 325 | 92 |
| Naive Bayes | 0.8144 | 0.2740 | 0.3693 | 0.3146 | 0.6694 | 0.2749 | 2791 | 408 | 263 | 154 |
| Decision Tree | 0.7705 | 0.2079 | 0.3525 | 0.2616 | 0.5949 | 0.2414 | 2639 | 560 | 270 | 147 |
| Random Forest | 0.7901 | 0.2557 | 0.4293 | 0.3205 | 0.6782 | 0.3245 | 2678 | 521 | 238 | 179 |
| Logistic Regression | 0.7129 | 0.2085 | 0.5324 | 0.2996 | 0.6773 | 0.2912 | 2356 | 843 | 195 | 222 |
| SVM | 0.7456 | 0.2190 | 0.4700 | 0.2988 | 0.6649 | 0.2650 | 2500 | 699 | 221 | 196 |

## الضبط والتجارب

42 إعداداً و210 CV fits وثلاثة refits. الغابة: 12 عينة عشوائية ثابتة من96، والانحدار12، وSVM18. أفضل F1 على طيات البحث: RF=.3249 وLR=.2996 وSVM=.3101؛ هذه تقديرات اختيار وليست اختباراً مستقلاً.

```json
{
  "Random Forest": {
    "classifier__n_estimators": 200,
    "classifier__min_samples_split": 2,
    "classifier__min_samples_leaf": 5,
    "classifier__max_features": 0.7,
    "classifier__max_depth": 8,
    "classifier__class_weight": "balanced"
  },
  "Logistic Regression": {
    "classifier__alpha": 10.0,
    "classifier__class_weight": "balanced",
    "classifier__l1_ratio": 1.0,
    "classifier__solver": "newton-cd-gram"
  },
  "SVM": {
    "classifier__C": 1.0,
    "classifier__class_weight": "balanced",
    "classifier__gamma": "auto",
    "classifier__kernel": "rbf"
  }
}
```

### التقييس — F1

| model | metric | Scaled | Unscaled |
| --- | --- | --- | --- |
| Logistic Regression | f1 | 0.2183 | 0.2188 |
| SVM | f1 | 0.1815 | 0.0000 |

### اختيار الميزات — F1

| model | metric | All features | MI k=12 |
| --- | --- | --- | --- |
| Logistic Regression | f1 | 0.2183 | 0.2247 |
| Random Forest | f1 | 0.2348 | 0.2528 |
| SVM | f1 | 0.1815 | 0.2086 |

الغابة العميقة تحفظ التدريب؛ رفع C في SVM حسّن التدريب أكثر من التحقق؛ C صغير جداً أعطى underfitting في منحنيات F1. النتائج السلبية محفوظة وليست مخفية. تفاصيل كل العمق/القيمة في student2_experiment_log.md.

## التكلفة والحد والمتانة

تكاليف FP/FN افتراضية فقط: 1:1،1:3،1:5. اخترنا الغابة بقاعدة F1 المتداخل المحددة مسبقاً ثم الحد 0.6300493286864146 لتكلفة1:3؛ انخفضت تكلفة التحقق من1235 إلى1054. لا ندعي أن score احتمال معاير.

| scenario | level | precision | recall | f1 | total_cost |
| --- | --- | --- | --- | --- | --- |
| clean | 0.0000 | 0.4596 | 0.2590 | 0.3313 | 1054.0000 |
| missing | 0.0500 | 0.4700 | 0.2446 | 0.3218 | 1060.0000 |
| missing | 0.1000 | 0.4721 | 0.2230 | 0.3029 | 1076.0000 |
| missing | 0.2000 | 0.4684 | 0.1775 | 0.2574 | 1113.0000 |
| noise | 0.0500 | 0.4592 | 0.2566 | 0.3292 | 1056.0000 |
| noise | 0.1000 | 0.4526 | 0.2518 | 0.3236 | 1063.0000 |
| noise | 0.2000 | 0.4095 | 0.2278 | 0.2928 | 1103.0000 |
| unknown | 0.1000 | 0.4813 | 0.2470 | 0.3265 | 1053.0000 |
| unknown | 0.3000 | 0.4278 | 0.1847 | 0.2580 | 1123.0000 |
| shift | 0.5000 | 0.2750 | 0.2902 | 0.2824 | 1207.0000 |
| shift | 1.0000 | 0.2108 | 0.3094 | 0.2507 | 1347.0000 |

## الاختبار النهائي بعد تجميد القرار

تجمّد القرار وارتفع في commit `cdf87fbdf073c33ef9686c5baba9b82079d1eb8d` قبل قراءة الاختبار النهائي. لم نعدّل المعاملات أو الحد بعد النتيجة، ولم نكرر التقييم النهائي.

| metric | value |
| --- | --- |
| accuracy | 0.8630 |
| precision | 0.3718 |
| recall | 0.2788 |
| f1 | 0.3187 |
| roc_auc | 0.6924 |
| average_precision | 0.3085 |

المصفوفة [[752,49],[75,29]]؛ المجموع905. تكلفة FP+3FN=274 مقابل312 لو توقعنا no للجميع. الأداء متواضع: اكتشفنا29 من104 مشتركين وفوّتنا75؛ هذا سبب مهم للحذر في التطبيق.

## التطبيق والتقرير

خمس صفحات فعلية: Dashboard، Single Customer، Batch Prediction، Model Insights، About & Methodology. تحقق المتصفح من رصيد سالب وpdays=-1، ورفع3 أمثلة اصطناعية وترتيبها وتنزيل CSV؛ أُعطيت أولوية لعميل واحد. صور حقيقية في results/figures/student2_app_*.jpg.

```powershell
.\.venv312\Scripts\python.exe src/train_final_model.py
.\.venv312\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

التقرير المشترك للمراجعة: `docs/student2_technical_report_draft.pdf`،8صفحات فعلية، مع مصدر Markdown وسكربت توليد ومراجعة صور الصفحات. دليل المناقشة العربي: `docs/student2_defense_guide.md`. مصفوفة المتطلبات والأدلة: `docs/student2_compliance_matrix.md`.

## حدود ومشاكل موثقة

- إعادة نتائج Aesha ليست تطابقاً صارماً لكل درجات KNN: درجتان تختلفان عند تعادل الجار5 و6، لكن جميع تصنيفات OOF الأصلية متطابقة؛ فرق AUC المجمع .0005401.
- Logistic Regression غير المقيّس أصدر5 تحذيرات عدم تقارب؛ النسخة الأساسية المقيّسة تقاربت.
- AppTest علق في التشغيل المقيّد؛ نجحت الاختبارات كاملة بصلاحيات المضيف، دون تخطي أو إضعاف أي اختبار.
- درجات غير معايرة، بيانات تاريخية محدودة، بحث محدود، اختيار عائلة/حد من validation يظل قابلاً للتفاؤل، والمتانة اصطناعية وليست إثبات أداء مستقبلي أو عدالة.
- التقرير مسودة مشتركة ومراجعة Aesha وموافقتكما على الدمج ما زالتا مطلوبتين.

## Git والتسليم

الفرع `feature/student2-models-evaluation-app`، بلا تعديل main أو force push أو أوامر Git مدمرة. كل مرحلة محفوظة ومرتفعة بcommit مستقل. طلب المراجعة Draft: https://github.com/aeshamajid/BankReach-AI/pull/2؛ طُلبت مراجعة aeshamajid ولم يحدث دمج.

السجل قبل commit تقرير التسليم هذا:

```text
cb560a9 chore: preserve the generated report as a binary PDF
f8d1271 docs: prepare an eight-page integrated technical report draft
f5fccde docs: document executed experiments reproducibility and practical defense
0e5d5af test: verify application decisions deployment guards and original file integrity
e5584fe feat: build and verify the BankReach decision support application
1f534c9 feat: record one-time independent evaluation of the frozen final model
27e7fa2 feat: serialize a reproducible frozen pipeline with versioned metadata
cdf87fb docs: freeze final Random Forest selection before held-out evaluation
46e01e0 experiment: assess missingness noise unknown categories and distribution shifts
2204527 experiment: select validation-derived thresholds with explicit cost assumptions
a339edb experiment: quantify hypothetical classification error costs
6277f52 feat: compare all classifiers with independent inner-search outer validation
8734048 feat: evaluate initial and tuned Student 2 out-of-fold predictions
43645c0 experiment: tune Student 2 classifiers with reproducible bounded searches
1e141a3 experiment: analyze classifier complexity and generalization gaps
a1156c6 experiment: evaluate fold-specific mutual information selection
217391f experiment: compare scaled and unscaled classifiers with convergence evidence
49d6035 feat: implement and evaluate Support Vector Machine classifier
9299df8 feat: implement and evaluate Logistic Regression classifier
85253dc feat: implement and evaluate Random Forest classifier
19632de chore: verify Python 3.12 and preserve Student 1 reproducibility evidence
```

## الملفات المضافة

جميع فروق المستودع عن baseline هي إضافات فقط؛ لا ملف أصلي معدل أو محذوف. القائمة قبل إضافة تقرير التسليم الحالي:

```text
.gitattributes
.streamlit/config.toml
app/streamlit_app.py
docs/application_guide.md
docs/final_model_selection.md
docs/proposed_shared_documentation.md
docs/student2_compliance_matrix.md
docs/student2_contributions.md
docs/student2_defense_guide.md
docs/student2_experiment_log.md
docs/student2_model_documentation.md
docs/student2_progress.md
docs/student2_random_forest.md
docs/student2_reproducibility.md
docs/student2_technical_report_draft.md
docs/student2_technical_report_draft.pdf
examples/student2_customers.csv
experiments/build_student2_documentation.py
experiments/error_cost_analysis.py
experiments/robustness_experiment.py
experiments/student2_defense_exercises.py
experiments/student2_experiments.py
experiments/student2_feature_selection_experiment.py
experiments/student2_hyperparameter_tuning.py
experiments/student2_model_complexity_experiment.py
experiments/student2_scaling_experiment.py
experiments/threshold_optimization.py
experiments/verify_student1_reproducibility.py
experiments/verify_student2_reproducibility.py
results/figures/student2_all_models_baseline_confusion.png
results/figures/student2_all_models_comparison.png
results/figures/student2_all_models_curves.png
results/figures/student2_all_models_decision_tree_initial_confusion.png
results/figures/student2_all_models_decision_tree_tuned_confusion.png
results/figures/student2_all_models_knn_initial_confusion.png
results/figures/student2_all_models_knn_tuned_confusion.png
results/figures/student2_all_models_logistic_regression_initial_confusion.png
results/figures/student2_all_models_logistic_regression_tuned_confusion.png
results/figures/student2_all_models_naive_bayes_initial_confusion.png
results/figures/student2_all_models_naive_bayes_tuned_confusion.png
results/figures/student2_all_models_random_forest_initial_confusion.png
results/figures/student2_all_models_random_forest_tuned_confusion.png
results/figures/student2_all_models_svm_initial_confusion.png
results/figures/student2_all_models_svm_tuned_confusion.png
results/figures/student2_app_batch.jpg
results/figures/student2_app_dashboard.jpg
results/figures/student2_app_prediction.jpg
results/figures/student2_error_costs.png
results/figures/student2_feature_selection.png
results/figures/student2_final_test.png
results/figures/student2_model_complexity.png
results/figures/student2_nested_baseline_confusion.png
results/figures/student2_nested_comparison.png
results/figures/student2_nested_curves.png
results/figures/student2_nested_decision_tree_confusion.png
results/figures/student2_nested_knn_confusion.png
results/figures/student2_nested_logistic_regression_confusion.png
results/figures/student2_nested_naive_bayes_confusion.png
results/figures/student2_nested_random_forest_confusion.png
results/figures/student2_nested_svm_confusion.png
results/figures/student2_robustness.png
results/figures/student2_robustness_confusions.png
results/figures/student2_scaling.png
results/figures/student2_thresholds.png
results/figures/student2_tuning.png
results/tables/student1_reproducibility.json
results/tables/student2_all_model_comparison.csv
results/tables/student2_best_hyperparameters.json
results/tables/student2_calibration_diagnostics.json
results/tables/student2_candidate_decision.json
results/tables/student2_error_costs.csv
results/tables/student2_failure_cases.csv
results/tables/student2_feature_selection_comparison.csv
results/tables/student2_feature_selection_experiment.csv
results/tables/student2_final_test_costs.csv
results/tables/student2_final_test_metrics.json
results/tables/student2_final_test_predictions.csv
results/tables/student2_frozen_selection.json
results/tables/student2_hyperparameter_trials.csv
results/tables/student2_independent_verification.json
results/tables/student2_logistic_regression_results.csv
results/tables/student2_model_complexity.csv
results/tables/student2_model_evaluation.csv
results/tables/student2_model_metadata.json
results/tables/student2_nested_comparison.csv
results/tables/student2_nested_parameters.json
results/tables/student2_nested_predictions.csv
results/tables/student2_oof_predictions.csv
results/tables/student2_quality_assurance.json
results/tables/student2_random_forest_results.csv
results/tables/student2_robustness.csv
results/tables/student2_scaling_comparison.csv
results/tables/student2_scaling_experiment.csv
results/tables/student2_scaling_warnings.json
results/tables/student2_search_summary.json
results/tables/student2_selected_features.csv
results/tables/student2_subgroups.csv
results/tables/student2_svm_results.csv
results/tables/student2_threshold_choices.csv
results/tables/student2_threshold_trials.csv
results/tables/student2_tuned_model_results.csv
results/tables/student2_tuning_comparison.csv
src/decision_support.py
src/evaluation/compare_all_models.py
src/evaluation/evaluate_student2_models.py
src/evaluation/final_test_evaluation.py
src/freeze_selection.py
src/models/logistic_regression_model.py
src/models/random_forest_model.py
src/models/svm_model.py
src/student2_common.py
src/student2_registry.py
src/train_final_model.py
src/verify_student2_integrity.py
tests/test_application.py
tests/test_decision_support.py
tests/test_final_evaluation_guards.py
tests/test_logistic_regression.py
tests/test_random_forest.py
tests/test_student2_experiments.py
tests/test_svm.py
```

أضيف تقرير التسليم الحالي كذلك. تغييرات README ووثائق Aesha المشتركة مقترحة في ملف مستقل ولم تُطبّق دون مراجعتها.

## كشف المساعدة بالذكاء الاصطناعي

Codex ساعد في الكود والتجارب والاختبارات والتوثيق والتفسير. مسؤوليتك فهمه وإعادة تنفيذه وشرحه وتعديله في المناقشة؛ لا يُعد التقرير شهادة على تنفيذ مستقل دون مساعدة.
