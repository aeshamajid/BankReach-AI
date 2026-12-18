"""Model factories for comparison and frozen deployment; no import-time data IO."""
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from models.random_forest_model import build_model as forest
from models.logistic_regression_model import build_model as logistic
from models.svm_model import build_model as svm
from preprocessing.pipeline import build_preprocessor
from config import RANDOM_STATE


def model_for(name, parameters=None):
    if name in ('Random Forest', 'Logistic Regression', 'SVM'):
        model = {'Random Forest': forest, 'Logistic Regression': logistic, 'SVM': svm}[name]()
    elif name == 'Baseline':
        model = DummyClassifier(strategy='most_frequent')
    else:
        classifier = {'KNN': KNeighborsClassifier(), 'Naive Bayes': GaussianNB(),
                      'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE)}[name]
        model = Pipeline([('preprocessor', build_preprocessor(scale=name == 'KNN')),
                          ('classifier', classifier)])
    return model.set_params(**(parameters or {}))


OTHER_SPACES = {
    'KNN': {'classifier__n_neighbors': [1, 5, 15],
            'classifier__metric': ['euclidean', 'manhattan'],
            'classifier__weights': ['uniform', 'distance']},
    'Naive Bayes': {'classifier__var_smoothing': [1e-9, 1e-7, 1e-5]},
    'Decision Tree': {'classifier__max_depth': [2, 5, None],
                      'classifier__min_samples_leaf': [1, 5],
                      'classifier__class_weight': [None, 'balanced']},
}
