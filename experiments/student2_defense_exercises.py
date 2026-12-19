"""Safe practical exercises: training-derived CV only, no frozen artifact writes."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from student2_common import evaluate_cv, training_data
from models.random_forest_model import build_model as forest
from models.logistic_regression_model import build_model as logistic
from models.svm_model import build_model as svm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['rf','lr','svm'], default='rf')
    parser.add_argument('--max-depth', type=int, default=None)
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--kernel', choices=['linear','rbf'], default='rbf')
    parser.add_argument('--gamma', choices=['scale','auto'], default='scale')
    parser.add_argument('--remove-feature', default=None)
    args = parser.parse_args()
    X, y = training_data()
    if args.model == 'rf':
        model = forest(max_depth=args.max_depth, n_estimators=args.n_estimators)
    elif args.model == 'lr':
        model = logistic(C=args.C)
    else:
        model = svm(C=args.C, kernel=args.kernel, gamma=args.gamma)
    if args.remove_feature:
        if args.remove_feature not in X:
            raise ValueError('Choose an existing eligible feature.')
        X = X.drop(columns=[args.remove_feature])
        pre = model['preprocessor']
        # Only this local unfitted estimator changes, never shared feature definitions.
        pre.transformers = [(name, transformer, [c for c in columns if c != args.remove_feature])
                            for name, transformer, columns in pre.transformers]
    print(evaluate_cv(model, 'Defense exercise', X, y).to_string(index=False))


if __name__ == '__main__':
    main()
