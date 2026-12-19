"""Build actual-result documentation and an eight-page joint-review report draft.

Optional PDF authoring packages: pypdf and reportlab, isolated in artifacts/authoring.
"""
from pathlib import Path
import html
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd
from student2_common import ROOT, TABLES, FIGURES


def md_table(frame):
    frame = frame.copy()
    for column in frame.select_dtypes('number'):
        frame[column] = frame[column].map(lambda value: f'{value:.4f}')
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines += ['| ' + ' | '.join(map(str, row)) + ' |' for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(lines)


def main():
    read = lambda name: pd.read_csv(TABLES / name)
    decision = json.loads((TABLES / 'student2_frozen_selection.json').read_text())
    final = json.loads((TABLES / 'student2_final_test_metrics.json').read_text())
    qa = json.loads((TABLES / 'student2_quality_assurance.json').read_text())
    nested = read('student2_nested_comparison.csv')
    scaling, selection = read('student2_scaling_comparison.csv'), read('student2_feature_selection_comparison.csv')
    tuning = read('student2_tuned_model_results.csv')
    complexity = read('student2_model_complexity.csv')
    robustness = read('student2_robustness.csv')
    costs = read('student2_error_costs.csv')
    choices = read('student2_threshold_choices.csv')
    chosen = choices[(choices.model == decision['model']) & (choices.cost_fn == 3)].iloc[0]
    search = json.loads((TABLES / 'student2_search_summary.json').read_text())
    docs = ROOT / 'docs'
    (docs / 'haya').mkdir(parents=True, exist_ok=True)
    (docs / 'archive').mkdir(parents=True, exist_ok=True)
    initial = pd.concat([read(f'student2_{name}_results.csv') for name in ('random_forest', 'logistic_regression', 'svm')])
    initial_f1 = initial[initial.metric == 'f1'][['model', 'train_mean', 'validation_mean', 'validation_std']]
    tuned_f1 = tuning[tuning.metric == 'f1'][['model', 'train_mean', 'validation_mean', 'validation_std']]
    log = '# Student 2 experiment log - Haya Abdat\n\n'
    log += ('All results below are executed evidence, not targets. Python 3.12.10; 125 unchanged pins. '
            'Original source, results and split fingerprints are preserved. See reproducibility.md '
            'for strict KNN score differences despite identical classifications.\n\n')
    for title, frame in [('Initial 5-fold F1', initial_f1), ('Controlled scaling', scaling[scaling.metric.isin(['f1', 'roc_auc'])]),
                         ('MI selection', selection[selection.metric.isin(['f1', 'roc_auc'])]),
                         ('Tuned 5-fold F1 (selection estimates)', tuned_f1),
                         ('Nested pooled OOF comparison (5 outer, 3 inner folds)', nested),
                         ('Error costs at model default thresholds', costs[['model', 'cost_fn', 'total_cost', 'average_cost']]),
                         ('Selected thresholds by hypothetical cost', choices[['model', 'cost_fn', 'threshold', 'f1', 'recall', 'total_cost']]),
                         ('Complexity curves: actual training/validation F1', complexity[complexity.metric == 'f1'][['model', 'parameter', 'value', 'train_mean', 'validation_mean']]),
                         ('Synthetic robustness (selected threshold)', robustness)]:
        log += f'## {title}\n\n{md_table(frame)}\n\n'
    log += '## Search accounting\n\n' + md_table(pd.DataFrame(search)) + '\n\n'
    log += ('RF randomized 12/96 with seed 42; LR 12 compatible L1/L2 configurations; SVM 18. '
            'Total 42 candidates, 210 CV fits and 3 full-training refits. Nested CV repeats '
            'search inside outer training folds; it is a separate computational experiment.\n\n')
    log += ('## Negative findings and interpretation\n\n'
            'Unscaled SVM predicted no positive customers (F1=0). Scaling improved its ranking '
            'and detection. Unscaled LR generated five ConvergenceWarnings at max_iter=3000; '
            'its scores are recorded but are not evidence of a fully optimized solution. '
            'Scaled LR converged in the initial test. MI improved default-threshold F1 slightly '
            'but reduced ROC-AUC in all three initial models; it does not establish universally '
            'better predictive information. Dense auto MI treats encoded features using the same '
            'configuration as Student 1, a documented estimator limitation.\n\n'
            'RF depth=1 has limited capacity, while unrestricted depth strongly fits training. '
            'Use the saved train/validation curves to distinguish observed patterns rather than '
            'assuming complexity must help. LR regularization changes may have only small effects; '
            'SVM high C increases training fit without a comparable validation gain. '
            'The wide RF initial F1 gap is evidence of overfitting.\n\n'
            'Initial/tuned descriptive OOF results share tuning folds and are optimistic. Nested '
            'outer predictions exclude each sample from inner parameter selection, but choosing '
            'a model and threshold using these results still introduces adaptive selection bias. '
            'The independent final test was used only after a pushed freeze commit.\n\n')
    log += f"Final frozen candidate: {decision['model']}; threshold={decision['threshold']:.6f}; hypothetical FP=1, FN=3. "
    log += f"Final held-out F1={final['f1']:.6f}, recall={final['recall']:.6f}, ROC-AUC={final['roc_auc']:.6f}. "
    log += f"Confusion matrix [[{final['TN']}, {final['FP']}], [{final['FN']}, {final['TP']}]] sums to 905. "
    log += f"Frozen commit: {final['frozen_commit']}. Final metrics did not trigger any retuning.\n\n"
    log += ('Robustness corrupts only outer validation copies using outer-training statistics; no '
            'retraining on corrupted evaluation data occurs. Synthetic shift does not demonstrate '
            'real future performance. Error IDs and threshold-near cases are in student2_failure_cases.csv; '
            'subgroup results are descriptive and do not certify fairness. No calibration claim is made.\n\n')
    log += f"QA: {qa['test_count']} tests passed; all original file and dataset hashes unchanged.\n"
    (docs / 'haya' / 'experiment_log.md').write_text(log, encoding='utf8')

    topics = [
        ('Random Forest', 'عينات Bootstrap وأشجار متنوعة بميزات عشوائية؛ متوسط درجاتها يقلل تباين شجرة منفردة.', 'src/models/random_forest_model.py', 'Why random features?', 'They decorrelate trees; averaging reduces variance.'),
        ('Logistic Regression', 'حد خطي في log-odds وSigmoid للدرجة؛ معاملات L1/L2 تقلل التعقيد.', 'src/models/logistic_regression_model.py', 'What does smaller C mean?', 'Stronger regularization; alpha equals one over C.'),
        ('SVM', 'يوازن الهامش وأخطاء التصنيف؛ Support Vectors تحدد الحد وRBF يسمح بحد غير خطي.', 'src/models/svm_model.py', 'What is gamma?', 'It controls how local the RBF influence is.'),
        ('Scaling', 'يوحد مقياس الأرقام حتى لا يهيمن balance على المسافة؛ نلائم scaler على التدريب فقط.', 'experiments/student2_scaling_experiment.py', 'Why fit scaler inside CV?', 'To prevent validation statistics leaking into training.'),
        ('Feature selection / MI', 'MI يقيس اعتماد الميزة على الهدف؛ SelectKBest يختار 12 عموداً داخل كل طية.', 'experiments/student2_feature_selection_experiment.py', 'Must selection improve?', 'No; it can discard useful information and depends on estimator assumptions.'),
        ('Cross-validation', 'نقسّم التدريب لخمس طيات طبقية؛ كل سجل يتحقق مرة ولا يدخل تدريب نموذجه.', 'src/config.py', 'Is OOF a test set?', 'No. It is training-derived validation evidence.'),
        ('Hyperparameters', 'نختار إعدادات النموذج بالـCV؛ البحث والملاءمة لا يشاهدان الاختبار النهائي.', 'experiments/student2_experiments.py', 'Why nested CV?', 'The outer fold is excluded from hyperparameter selection.'),
        ('Overfitting / Underfitting', 'الفجوة الكبيرة بين التدريب والتحقق دليل حفظ؛ الضعف في الاثنين قد يعني نقص قدرة.', 'results/tables/student2_model_complexity.csv', 'Does larger depth always help?', 'No; training can improve while validation worsens.'),
        ('Confusion matrix', 'TN رفض صحيح، FP اتصال غير مفيد، FN فرصة فائتة، TP مشترك مكتشف.', 'src/student2_common.py', 'What is the matrix order?', 'Rows are true classes and columns predicted classes: TN FP, FN TP.'),
        ('Precision', 'TP/(TP+FP): من الذين أعطيناهم أولوية، كم واحداً كان مشتركاً؟', 'src/student2_common.py', 'Why precision?', 'It measures the quality of selected contacts.'),
        ('Recall', 'TP/(TP+FN): من المشتركين، كم واحداً اكتشفنا؟', 'src/student2_common.py', 'Why recall?', 'It measures how many positive opportunities we recover.'),
        ('F1', 'المتوسط التوافقي بين Precision وRecall؛ لا يحتوي TN ولا يكفي وحده لكل قرار.', 'src/student2_common.py', 'What is F1?', 'Two times precision times recall divided by their sum.'),
        ('ROC-AUC', 'جودة ترتيب الموجب فوق السالب عبر الحدود؛ لا تعني جودة قرار threshold محدد.', 'src/student2_common.py', 'Is AUC accuracy?', 'No; it evaluates ranking over thresholds.'),
        ('Average Precision', 'يلخص منحنى Precision-Recall؛ baseline يرتبط بنسبة الفئة الموجبة.', 'src/student2_common.py', 'Why also AP?', 'It highlights positive-class ranking under imbalance.'),
        ('Class imbalance', 'الأغلبية no؛ توقع no دائماً يعطي دقة عالية لكنه يكتشف صفر مشتركين.', 'results/tables/student2_nested_comparison.csv', 'Why not accuracy alone?', 'The majority baseline misses every positive customer.'),
        ('Error costs', 'التكلفة=FP×CostFP+FN×CostFN؛ السيناريوهات افتراضية وليست مال البنك الحقيقي.', 'experiments/error_cost_analysis.py', 'What changes with FN cost?', 'Missing positives becomes more expensive; the preferred threshold can decrease.'),
        ('Threshold', 'نختار الحد من validation وليس test؛ رفعه عادة يقلل عدد أصحاب الأولوية.', 'experiments/threshold_optimization.py', 'Why freeze it?', 'To prevent tuning against the held-out test.'),
        ('Calibration', 'درجة predict_proba غير المعايرة ليست ضمان احتمال واقعي؛ SVM margin ليست احتمالاً.', 'results/tables/student2_calibration_diagnostics.json', 'Are scores probabilities?', 'We display uncalibrated scores, not reliable individual probabilities.'),
        ('Robustness', 'نضيف نقصاً وضجيجاً وتغير توزيع لنسخ validation؛ نحافظ على pdays=-1.', 'experiments/robustness_experiment.py', 'Why not retrain on corruption?', 'We want to measure robustness of the already fitted model.'),
        ('Leakage', 'أي معلومة من المستقبل أو validation داخل التدريب تعطي نتيجة مضللة؛ duration مستبعد.', 'src/preprocessing/pipeline.py', 'Why exclude duration?', 'Call duration is unavailable before contact.'),
        ('Final selection', 'نقارن Nested F1 ونختار الحد بتكلفة 1:3، ثم نجمّد القرار ونستخدم test مرة.', 'docs/final_model_selection.md', 'Can we tune after final results?', 'No; that would destroy test independence.'),
        ('Application', 'الواجهة تتحقق من 11 مدخلاً وتستخدم pipeline المحفوظ؛ ليست نتائج أو تنبؤات ثابتة.', 'app/streamlit_app.py', 'Where does prediction happen?', 'Validated inputs go through the loaded trained pipeline and frozen threshold.'),
        ('Serialization', 'Joblib يحفظ المعالجة والموديل معاً، وmetadata تحفظ الإصدارات والحد والبصمة.', 'src/train_final_model.py', 'Why save the full pipeline?', 'It preserves the exact preprocessing used during training.'),
        ('Batch ranking', 'customer_row يعيد السجل لأصله وpriority_rank يرتب الدرجة من الأعلى.', 'src/decision_support.py', 'How are missing values handled?', 'Training-fitted imputers handle blanks; invalid numeric inputs are rejected.'),
    ]
    guide = '# دليل هيا عبدات للمناقشة العملية\n\n'
    guide += f"النموذج النهائي الفعلي: **{decision['model']}**، الحد **{decision['threshold']:.6f}**. "
    guide += f"F1 النهائي **{final['f1']:.4f}** وRecall **{final['recall']:.4f}** وROC-AUC **{final['roc_auc']:.4f}**.\n\n"
    guide += 'نتائج كل موضوع مرتبطة بالجداول الفعلية في experiment_log.md؛ فرّقي دائماً بين mean CV وpooled OOF وfinal test.\n\n'
    for title, explanation, path, question, answer in topics:
        guide += f'## {title}\n\n{explanation}\n\nالكود/الدليل: `{path}`.\n\n**سؤال الدكتور:** {question}\n\n**English answer:** {answer}\n\n'
    guide += '## ملخص النتائج التي لازم تعرفيها\n\n' + md_table(nested[['model', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']]) + '\n\n'
    guide += ('## تتبع يدوي صغير\n\n'
              'إذا أقرب خمسة جيران أعطوا [0,0,1,0,1] فدرجة الموجب 2/5=0.4. بالحد 0.5 القرار 0، '
              'وبالحد 0.3 القرار 1. هذا مثال تعليمي، وليس تنبؤاً فعلياً من الغابة. '
              'إذا FP=4 وFN=2 وتكاليفهما 1 و3، فالتكلفة 4+6=10.\n\n'
              '## تدريبات عملية بدون لمس النموذج النهائي\n\n'
              'قبل كل تشغيل اكتبي توقعك ثم قارنيه بالنتيجة. استخدمي training_data وevaluate_cv فقط. '
              'لا تعدلي frozen_selection أو test.csv أو artifact النهائي أثناء التدريب للمناقشة.\n\n'
              '```python\nfrom student2_common import evaluate_cv\nfrom models.random_forest_model import build_model\n'
              'print(evaluate_cv(build_model(max_depth=3, n_estimators=50), "RF exercise"))\n```\n\n'
              'شغّلي المثال من داخل src أو أضيفي src إلى PYTHONPATH. قارني max_depth=3 مع None، '
              'و50 شجرة مع200 مع إبقاء باقي الإعدادات ثابتة. للانحدار استخدمي build_model(C=0.1) '
              'ثم C=10، ولـSVM قارني kernel=linear مع rbf أو غيّري gamma. '
              'لإزالة ميزة، أنشئي preprocessor محلياً لقائمة مصغرة بدلاً من تعديل pipeline المشتركة؛ '
              'توقعي أثرها ثم قارني CV. لتجربة الحد استخدمي درجات nested المحفوظة وclassify '
              'وقارني عدد FP وFN؛ لا تعيدي اختيار الحد باستخدام final test.\n\n'
              '## كشف المساعدة بالذكاء الاصطناعي\n\n'
              'قولي بوضوح إن Codex ساعد في التنفيذ والتجارب والاختبارات، وإن مسؤوليتك فهم '
              'الكود وإعادة تشغيله وتفسير نتائجه. حفظ الأجوبة وحده لا يكفي؛ نفّذي التمارين بنفسك.\n')
    (docs / 'haya' / 'defense_guide.md').write_text(guide, encoding='utf8')
    contribution = ('# Haya Abdat - Student 2 contributions\n\n'
                    'Implemented Random Forest, Logistic Regression and SVM; controlled scaling, MI selection, '
                    'tuning and complexity studies; initial/tuned OOF and nested model comparison; hypothetical '
                    'costs, threshold selection, robustness and failure analysis; pushed frozen selection before '
                    'final evaluation; reproducible pipeline serialization; validated local Streamlit application; '
                    'automated tests, reproducibility verification and academic documentation.\n\n'
                    f"Verified {qa['test_count']} total tests including Aesha's original 28. All {qa['original_files_checked']} original tracked file hashes and data hashes are unchanged.\n\n"
                    'Aesha retains credit for her original dataset preparation, shared preprocessing, baseline, '
                    'KNN, Gaussian Naive Bayes, Decision Tree, NumPy KNN, experiments and documentation. '
                    'The technical report is an integrated draft for joint review, not a claim that Haya '
                    'implemented Aesha\'s work. AI assistance from ChatGPT/Codex is disclosed.\n')
    (docs / 'haya' / 'contributions.md').write_text(contribution, encoding='utf8')
    (docs / 'archive' / 'proposed_shared_documentation.md').write_text(
        '# Proposed additions for Aesha review (original documents unchanged)\n\n'
        '## README addition\n\nStudent 2 models, controlled experiments, nested comparison, costs, thresholds, '
        'robustness, frozen final evaluation and application are implemented. See application_guide.md '
        'for reproduction and student2_experiment_log.md for actual results.\n\n'
        '## Individual contributions addition\n\n' + contribution + '\n## Experiment log addition\n\n'
        'Link student2_experiment_log.md, final_model_selection.md and student2_reproducibility.md; '
        'preserve all original results and their preliminary validation labels.\n', encoding='utf8')

    # Fixed eight report pages. The Markdown source mirrors the PDF content.
    pages = []
    def page(title, paragraphs, table=None, image=None):
        pages.append((title, paragraphs, table, image))
    page('BankReach AI - Machine Learning Decision Support System', [
        'Joint technical report DRAFT for Aesha Odeh and Haya Abdat review. An-Najah National University, Computer Engineering. Data Mining & Machine Learning semester project.',
        f"Abstract. BankReach AI prioritizes customers for term-deposit marketing using a reproducible binary-classification workflow. Six classifiers and a majority baseline were studied. {decision['model']} was selected using training-derived nested evidence, then a cost-sensitive threshold was frozen before independent test evaluation. Final F1={final['f1']:.4f}, recall={final['recall']:.4f}, ROC-AUC={final['roc_auc']:.4f}. These are historical predictive results, not proof of marketing impact.",
        'Problem and decision. Bank staff prioritize outreach. A false positive consumes contact resources; a false negative misses a potential subscriber. The application supports human judgment, not guaranteed subscription or automatic financial decisions.',
        'Dataset. UCI Bank Marketing bank.csv has 4,521 records and 16 original predictors. We retain 11 pre-contact predictors. The original stratified seed-42 split contains 3,616 training and 905 test records.'],
        pd.DataFrame({'Subset': ['All', 'Training', 'Test'], 'Records': [4521,3616,905], 'No': [4000,3199,801], 'Yes': [521,417,104]}))
    page('Data quality, preprocessing and reproducibility', [
        'Aesha investigated missing values, duplicates, unknown categories, outliers and imbalance. Original bank.csv contains zero NaN values and duplicate rows. Unknown text categories remain meaningful categories. Extreme numeric values were investigated with IQR and plots, not arbitrarily removed.',
        'Leakage prevention. Call duration is unavailable before contact. Duration, campaign, contact, day and month are excluded. Numerical features are age, balance, pdays and previous. Categorical features are job, marital, education, default, housing, loan and poutcome. Negative balances are valid; pdays=-1 means no earlier contact.',
        'Shared preprocessing uses training-fitted median imputation, categorical constant imputation, one-hot encoding and optional StandardScaler. Full-training fitting produces 33 columns. All learned transforms and MI selection are inside each CV pipeline.',
        'Both Python environments are preserved. The separate official signed Python 3.12.10 environment matches all 125 pins. Original 28 tests passed. Dataset split hashes are byte-identical. Original source, figures and tables remain unchanged.',
        'Reproduction limitation. All 25,312 original OOF classifications match. Two KNN scores differ at tied fifth/sixth neighbor distances; pooled initial KNN ROC-AUC differs by 0.0005401. Strict mismatch flags are retained; no original result is replaced. The 98 original tuning trials reproduce within strict numeric tolerance excluding time columns.'],
        image='class_distribution.png')
    page('Models and controlled experiments', [
        'Aesha implemented KNN, Gaussian Naive Bayes, Gini Decision Tree, the majority baseline and NumPy KNN. The original custom implementation is retained and verified against sklearn on matched inputs; minor score differences are disclosed.',
        'Haya adds Random Forest (bootstrap trees and randomized split features), scaled Logistic Regression (sigmoid linear log-odds with regularization), and scaled SVM (maximum-margin RBF/linear kernels). sklearn 1.10 alpha=1/C and l1_ratio preserve compatible LR regularization; SVC margins are never called probabilities.',
        'Scaling is controlled with fixed data, features, folds and parameters. Unscaled SVM F1=0 versus scaled 0.1815. Unscaled LR did not converge in five folds at 3000 iterations; these results are explicitly qualified. MI k=12 slightly improves F1 but reduces initial ROC-AUC across all three models; dense auto MI treatment matches Aesha and is a limitation.',
        'Tuning uses F1: RF samples 12 of 96 seeded configurations, LR searches 12 and SVM 18, totaling 210 CV fits plus 3 refits. Every trial is saved. Depth/C curves show actual generalization gaps; RF initial training F1=0.9955 versus validation 0.2348 illustrates overfitting. High SVM C improves training much more than validation.'],
        tuned_f1, 'student2_model_complexity.png')
    page('Nested evaluation and comprehensive model comparison', [
        'Initial/tuned pooled OOF comparisons preserve Student 1 results and use the same training order and outer folds. Pooled metrics differ from mean-fold metrics. Reusing tuning folds gives optimistic selection estimates.',
        'A separate nested comparison uses the original five outer folds and three inner stratified folds. Hyperparameters are chosen without the corresponding outer-validation samples. Old-model nested grids are deliberately limited and documented; they are not replacements for Aesha\'s experiments.',
        'The final candidate rule uses highest nested default-threshold pooled F1, then Average Precision. Comparing model families and selecting a threshold on these outer predictions remains adaptive; only the final frozen-model test provides independent final evidence. Accuracy alone is misleading: the majority baseline attains 0.8847 while recalling zero subscribers.'],
        nested[['model','precision','recall','f1','roc_auc','average_precision']], 'student2_nested_curves.png')
    page('Error costs, threshold selection and score interpretation', [
        'Total cost = FP x Cost_FP + FN x Cost_FN. Experiments use hypothetical (1,1), (1,3) and (1,5) units. No actual bank financial error costs are supplied.',
        f"Selected model: {decision['model']}. The FP=1, FN=3 scenario expresses greater concern about missed subscribers. The threshold {decision['threshold']:.6f} minimizes empirical validation cost, breaking ties by F1 then higher threshold. At this threshold, nested-derived F1={chosen.f1:.4f}, recall={chosen.recall:.4f}, cost={chosen.total_cost:.0f}.",
        'Threshold curves show the precision-recall-cost tradeoff; moving a threshold changes decisions, not the underlying ranking scores. The selected threshold is applied unchanged at final evaluation. Pooled thresholds may transfer imperfectly between separately fitted models, especially uncalibrated SVM margins.',
        'Probability-based outputs are explicitly uncalibrated model scores. Brier diagnostics are saved for probabilistic classifiers; they do not constitute calibration. No calibrated individual-probability claim is made. Threshold/model selection bias is acknowledged.'],
        choices[choices.model == decision['model']][['cost_fn','threshold','precision','recall','f1','total_cost']], 'student2_thresholds.png')
    page('Robustness, subgroup observations and failures', [
        'Each stress-test model fits only outer-training rows using inner-selected hyperparameters. Independent copies of outer-validation inputs receive 5/10/20% missing cells, numerical Gaussian noise relative to outer-training SD, unseen categories and synthetic distribution shifts. Models are not retrained on corrupted inputs.',
        'Sentinel pdays=-1 and valid feature ranges are preserved. Negative balances remain allowed. Original data files never change. These synthetic shifts do not simulate all future populations or certify real-world robustness.',
        'Failure analysis stores training-row IDs, actual/predicted classes, scores and distance to the threshold. FP cases waste hypothetical contacts; FN cases miss potential subscribers. Age/contact-history subgroup results are observational, with limited positive samples; they are not causal or a fairness certification.'],
        robustness[['scenario','level','precision','recall','f1','roc_auc','total_cost']], 'student2_robustness.png')
    page('Frozen final evaluation and decision-support application', [
        f"Model, features, preprocessing, parameters, score type, costs and threshold were committed and pushed before final evaluation. Freeze commit: {final['frozen_commit']}. The final script checks committed configuration, remote branch synchronization and existing evidence before reading test.csv.",
        f"The pipeline was fitted on all 3,616 training records, then evaluated once on 905 held-out records. Confusion matrix [[{final['TN']}, {final['FP']}], [{final['FN']}, {final['TP']}]] sums to 905. Hypothetical FP+3FN cost={final['total_cost']:.0f}. Results were not used to retune the decision.",
        'The local Streamlit application supplies Dashboard, single-customer prediction, batch scoring/ranking/download, Model Insights and methodology pages. It loads the actual Joblib pipeline and matching frozen metadata. Exact 11-column validation permits negative balances and pdays=-1, imputes blanks and rejects invalid numbers or leakage fields.',
        'Actual score, threshold, class and a cautious outreach recommendation are displayed. Uploaded customer data is processed locally, not used for retraining. Uncalibrated outputs and historical-data limits are visible. The model artifact is regenerated from source and stays ignored in Git.'],
        pd.DataFrame([{'Metric': key, 'Final value': final[key]} for key in ('accuracy','precision','recall','f1','roc_auc','average_precision')]), 'student2_final_test.png')
    page('Verification, contributions, limitations and references', [
        f"QA confirms {qa['test_count']} passing tests including the original 28; pip check and compilation passed. All {qa['original_files_checked']} original tracked files and data hashes remain unchanged. Independent environment verification is recorded separately; its report gives exact checks and results. Model save/load and unseen single/batch inference are tested. Final test evaluation is not repeated for reproduction.",
        'Contributions. Aesha Odeh: dataset, shared preprocessing/configuration, baseline/KNN/NB/DT, NumPy KNN, initial experiments and documentation. Haya Abdat: additional classifiers, controlled studies, nested comparison, costs, thresholds, robustness, frozen final evaluation, serialization, application and extended QA/documentation. Separate commits preserve authorship history.',
        'Limitations. Historical single-dataset performance does not establish prospective or causal benefit. Minority-positive counts are limited. Dense MI assumptions, finite search budgets, nested model/threshold selection adaptation, uncalibrated scores and synthetic corruption constrain interpretation. No actual bank costs or demographic fairness certification is available.',
        'AI assistance. ChatGPT/Codex assisted implementation, debugging, test design, experiment execution and interpretation. Both students are responsible for understanding, reproducing and defending their submitted work. This report is a joint-review draft, not a claim of independent unaided authorship.',
        'References: UCI Bank Marketing (Moro et al.), https://archive.ics.uci.edu/dataset/222/bank+marketing ; original university project specification supplied by the instructor; sklearn 1.10 documentation for RandomForestClassifier, LogisticRegression, SVC and nested cross-validation; python.org release 3.12.10. Detailed URLs and reproducible commands appear in student2_model_documentation.md and application_guide.md.',
        'Practical assessment. Predict the effect of depth, regularization, kernel, feature or threshold changes before running training-derived validation exercises. Never alter the frozen final decision or reuse the held-out test for practice. See the Arabic ../haya/defense_guide.md.'], image='student2_app_dashboard.jpg')

    report_source = '# Integrated technical report DRAFT (eight planned pages)\n\n'
    for index, (title, paragraphs, table, image) in enumerate(pages, 1):
        report_source += f'## Page {index}: {title}\n\n' + '\n\n'.join(paragraphs) + '\n\n'
        if table is not None:
            report_source += md_table(table) + '\n\n'
        if image:
            report_source += f'![Executed experimental evidence](../../results/figures/{image})\n\n'
    (docs / 'archive' / 'student2_technical_report_draft.md').write_text(report_source, encoding='utf8')
    sys.path.insert(0, str(ROOT / 'artifacts/authoring'))
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4
    from pypdf import PdfReader
    styles = getSampleStyleSheet()
    styles['BodyText'].fontSize = 9
    styles['BodyText'].leading = 12.5
    styles['Heading1'].fontSize = 18
    styles['Heading1'].leading = 22
    styles['Heading1'].textColor = colors.HexColor('#10273e')
    story = []
    for index, (title, paragraphs, table, image) in enumerate(pages):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(html.escape(title), styles['Heading1']))
        story.append(Spacer(1, 8))
        for paragraph in paragraphs:
            story.append(Paragraph(html.escape(paragraph), styles['BodyText']))
            story.append(Spacer(1, 7))
        if table is not None:
            rows = [list(table.columns)]
            for row in table.itertuples(index=False, name=None):
                rows.append([f'{v:.4f}' if isinstance(v, float) else str(v) for v in row])
            cells = [[Paragraph(html.escape(str(cell)), styles['BodyText']) for cell in row] for row in rows]
            rendered = Table(cells, colWidths=[480/len(rows[0])] * len(rows[0]), repeatRows=1)
            rendered.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dcece9')),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#c8d6df')),
                ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
            story.extend([rendered, Spacer(1, 8)])
        if image:
            chart = Image(str(FIGURES / image))
            chart.drawHeight *= 470/chart.drawWidth
            chart.drawWidth = 470
            # Large stress-test panels are limited to keep each planned section on one page.
            if chart.drawHeight > 190:
                ratio = 190/chart.drawHeight
                chart.drawWidth *= ratio
                chart.drawHeight = 190
            story.append(chart)
    def footer(canvas, document):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#456178'))
        canvas.drawString(48, 28, 'BankReach AI | Joint-review draft | Aesha Odeh & Haya Abdat')
        canvas.drawRightString(A4[0]-48, 28, str(document.page))
    output = docs / 'archive' / 'student2_technical_report_draft.pdf'
    SimpleDocTemplate(str(output), pagesize=A4, leftMargin=48, rightMargin=48,
                      topMargin=42, bottomMargin=45).build(story, onFirstPage=footer, onLaterPages=footer)
    count = len(PdfReader(str(output)).pages)
    print('Report pages:', count)
    assert 6 <= count <= 10, 'Report page count must meet instructor requirements'


if __name__ == '__main__':
    main()
