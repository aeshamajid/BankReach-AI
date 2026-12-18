# دليل هيا عبدات للمناقشة العملية

النموذج النهائي الفعلي: **Random Forest**، الحد **0.630049**. F1 النهائي **0.3187** وRecall **0.2788** وROC-AUC **0.6924**.

نتائج كل موضوع مرتبطة بالجداول الفعلية في student2_experiment_log.md؛ فرّقي دائماً بين mean CV وpooled OOF وfinal test.

## Random Forest

عينات Bootstrap وأشجار متنوعة بميزات عشوائية؛ متوسط درجاتها يقلل تباين شجرة منفردة.

الكود/الدليل: `src/models/random_forest_model.py`.

**سؤال الدكتور:** Why random features?

**English answer:** They decorrelate trees; averaging reduces variance.

## Logistic Regression

حد خطي في log-odds وSigmoid للدرجة؛ معاملات L1/L2 تقلل التعقيد.

الكود/الدليل: `src/models/logistic_regression_model.py`.

**سؤال الدكتور:** What does smaller C mean?

**English answer:** Stronger regularization; alpha equals one over C.

## SVM

يوازن الهامش وأخطاء التصنيف؛ Support Vectors تحدد الحد وRBF يسمح بحد غير خطي.

الكود/الدليل: `src/models/svm_model.py`.

**سؤال الدكتور:** What is gamma?

**English answer:** It controls how local the RBF influence is.

## Scaling

يوحد مقياس الأرقام حتى لا يهيمن balance على المسافة؛ نلائم scaler على التدريب فقط.

الكود/الدليل: `experiments/student2_scaling_experiment.py`.

**سؤال الدكتور:** Why fit scaler inside CV?

**English answer:** To prevent validation statistics leaking into training.

## Feature selection / MI

MI يقيس اعتماد الميزة على الهدف؛ SelectKBest يختار 12 عموداً داخل كل طية.

الكود/الدليل: `experiments/student2_feature_selection_experiment.py`.

**سؤال الدكتور:** Must selection improve?

**English answer:** No; it can discard useful information and depends on estimator assumptions.

## Cross-validation

نقسّم التدريب لخمس طيات طبقية؛ كل سجل يتحقق مرة ولا يدخل تدريب نموذجه.

الكود/الدليل: `src/config.py`.

**سؤال الدكتور:** Is OOF a test set?

**English answer:** No. It is training-derived validation evidence.

## Hyperparameters

نختار إعدادات النموذج بالـCV؛ البحث والملاءمة لا يشاهدان الاختبار النهائي.

الكود/الدليل: `experiments/student2_experiments.py`.

**سؤال الدكتور:** Why nested CV?

**English answer:** The outer fold is excluded from hyperparameter selection.

## Overfitting / Underfitting

الفجوة الكبيرة بين التدريب والتحقق دليل حفظ؛ الضعف في الاثنين قد يعني نقص قدرة.

الكود/الدليل: `results/tables/student2_model_complexity.csv`.

**سؤال الدكتور:** Does larger depth always help?

**English answer:** No; training can improve while validation worsens.

## Confusion matrix

TN رفض صحيح، FP اتصال غير مفيد، FN فرصة فائتة، TP مشترك مكتشف.

الكود/الدليل: `src/student2_common.py`.

**سؤال الدكتور:** What is the matrix order?

**English answer:** Rows are true classes and columns predicted classes: TN FP, FN TP.

## Precision

TP/(TP+FP): من الذين أعطيناهم أولوية، كم واحداً كان مشتركاً؟

الكود/الدليل: `src/student2_common.py`.

**سؤال الدكتور:** Why precision?

**English answer:** It measures the quality of selected contacts.

## Recall

TP/(TP+FN): من المشتركين، كم واحداً اكتشفنا؟

الكود/الدليل: `src/student2_common.py`.

**سؤال الدكتور:** Why recall?

**English answer:** It measures how many positive opportunities we recover.

## F1

المتوسط التوافقي بين Precision وRecall؛ لا يحتوي TN ولا يكفي وحده لكل قرار.

الكود/الدليل: `src/student2_common.py`.

**سؤال الدكتور:** What is F1?

**English answer:** Two times precision times recall divided by their sum.

## ROC-AUC

جودة ترتيب الموجب فوق السالب عبر الحدود؛ لا تعني جودة قرار threshold محدد.

الكود/الدليل: `src/student2_common.py`.

**سؤال الدكتور:** Is AUC accuracy?

**English answer:** No; it evaluates ranking over thresholds.

## Average Precision

يلخص منحنى Precision-Recall؛ baseline يرتبط بنسبة الفئة الموجبة.

الكود/الدليل: `src/student2_common.py`.

**سؤال الدكتور:** Why also AP?

**English answer:** It highlights positive-class ranking under imbalance.

## Class imbalance

الأغلبية no؛ توقع no دائماً يعطي دقة عالية لكنه يكتشف صفر مشتركين.

الكود/الدليل: `results/tables/student2_nested_comparison.csv`.

**سؤال الدكتور:** Why not accuracy alone?

**English answer:** The majority baseline misses every positive customer.

## Error costs

التكلفة=FP×CostFP+FN×CostFN؛ السيناريوهات افتراضية وليست مال البنك الحقيقي.

الكود/الدليل: `experiments/error_cost_analysis.py`.

**سؤال الدكتور:** What changes with FN cost?

**English answer:** Missing positives becomes more expensive; the preferred threshold can decrease.

## Threshold

نختار الحد من validation وليس test؛ رفعه عادة يقلل عدد أصحاب الأولوية.

الكود/الدليل: `experiments/threshold_optimization.py`.

**سؤال الدكتور:** Why freeze it?

**English answer:** To prevent tuning against the held-out test.

## Calibration

درجة predict_proba غير المعايرة ليست ضمان احتمال واقعي؛ SVM margin ليست احتمالاً.

الكود/الدليل: `results/tables/student2_calibration_diagnostics.json`.

**سؤال الدكتور:** Are scores probabilities?

**English answer:** We display uncalibrated scores, not reliable individual probabilities.

## Robustness

نضيف نقصاً وضجيجاً وتغير توزيع لنسخ validation؛ نحافظ على pdays=-1.

الكود/الدليل: `experiments/robustness_experiment.py`.

**سؤال الدكتور:** Why not retrain on corruption?

**English answer:** We want to measure robustness of the already fitted model.

## Leakage

أي معلومة من المستقبل أو validation داخل التدريب تعطي نتيجة مضللة؛ duration مستبعد.

الكود/الدليل: `src/preprocessing/pipeline.py`.

**سؤال الدكتور:** Why exclude duration?

**English answer:** Call duration is unavailable before contact.

## Final selection

نقارن Nested F1 ونختار الحد بتكلفة 1:3، ثم نجمّد القرار ونستخدم test مرة.

الكود/الدليل: `docs/final_model_selection.md`.

**سؤال الدكتور:** Can we tune after final results?

**English answer:** No; that would destroy test independence.

## Application

الواجهة تتحقق من 11 مدخلاً وتستخدم pipeline المحفوظ؛ ليست نتائج أو تنبؤات ثابتة.

الكود/الدليل: `app/streamlit_app.py`.

**سؤال الدكتور:** Where does prediction happen?

**English answer:** Validated inputs go through the loaded trained pipeline and frozen threshold.

## Serialization

Joblib يحفظ المعالجة والموديل معاً، وmetadata تحفظ الإصدارات والحد والبصمة.

الكود/الدليل: `src/train_final_model.py`.

**سؤال الدكتور:** Why save the full pipeline?

**English answer:** It preserves the exact preprocessing used during training.

## Batch ranking

customer_row يعيد السجل لأصله وpriority_rank يرتب الدرجة من الأعلى.

الكود/الدليل: `src/decision_support.py`.

**سؤال الدكتور:** How are missing values handled?

**English answer:** Training-fitted imputers handle blanks; invalid numeric inputs are rejected.

## ملخص النتائج التي لازم تعرفيها

| model | precision | recall | f1 | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1153 |
| KNN | 0.2738 | 0.2206 | 0.2444 | 0.5890 | 0.1603 |
| Naive Bayes | 0.2740 | 0.3693 | 0.3146 | 0.6694 | 0.2749 |
| Decision Tree | 0.2079 | 0.3525 | 0.2616 | 0.5949 | 0.2414 |
| Random Forest | 0.2557 | 0.4293 | 0.3205 | 0.6782 | 0.3245 |
| Logistic Regression | 0.2085 | 0.5324 | 0.2996 | 0.6773 | 0.2912 |
| SVM | 0.2190 | 0.4700 | 0.2988 | 0.6649 | 0.2650 |

## تتبع يدوي صغير

إذا أقرب خمسة جيران أعطوا [0,0,1,0,1] فدرجة الموجب 2/5=0.4. بالحد 0.5 القرار 0، وبالحد 0.3 القرار 1. هذا مثال تعليمي، وليس تنبؤاً فعلياً من الغابة. إذا FP=4 وFN=2 وتكاليفهما 1 و3، فالتكلفة 4+6=10.

## تدريبات عملية بدون لمس النموذج النهائي

قبل كل تشغيل اكتبي توقعك ثم قارنيه بالنتيجة. استخدمي training_data وevaluate_cv فقط. لا تعدلي frozen_selection أو test.csv أو artifact النهائي أثناء التدريب للمناقشة.

```python
from student2_common import evaluate_cv
from models.random_forest_model import build_model
print(evaluate_cv(build_model(max_depth=3, n_estimators=50), "RF exercise"))
```

شغّلي المثال من داخل src أو أضيفي src إلى PYTHONPATH. قارني max_depth=3 مع None، و50 شجرة مع200 مع إبقاء باقي الإعدادات ثابتة. للانحدار استخدمي build_model(C=0.1) ثم C=10، ولـSVM قارني kernel=linear مع rbf أو غيّري gamma. لإزالة ميزة، أنشئي preprocessor محلياً لقائمة مصغرة بدلاً من تعديل pipeline المشتركة؛ توقعي أثرها ثم قارني CV. لتجربة الحد استخدمي درجات nested المحفوظة وclassify وقارني عدد FP وFN؛ لا تعيدي اختيار الحد باستخدام final test.

## كشف المساعدة بالذكاء الاصطناعي

قولي بوضوح إن Codex ساعد في التنفيذ والتجارب والاختبارات، وإن مسؤوليتك فهم الكود وإعادة تشغيله وتفسير نتائجه. حفظ الأجوبة وحده لا يكفي؛ نفّذي التمارين بنفسك.
