"""Run a saved regressor on a Boston benchmark feature CSV."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from run_experiments import FEATURES, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['ols', 'ridge', 'lasso', 'svr', 'mlp'], required=True)
    parser.add_argument('--input', type=Path, required=True, help='CSV header: ' + ','.join(FEATURES))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline='') as f:
        reader = csv.reader(f)
        if [s.strip().upper() for s in next(reader)] != FEATURES:
            raise ValueError('Expected ordered feature header: ' + ','.join(FEATURES))
        X = np.asarray([[float(v) for v in row] for row in reader])
    if X.ndim != 2 or X.shape[1] != len(FEATURES) or not np.isfinite(X).all():
        raise ValueError('Input must contain finite rows of 13 features')
    # Only load trusted locally trained joblib artifacts.
    model = joblib.load(ROOT / 'models' / f'{args.model}.joblib')
    np.savetxt(args.output, model.predict(X), delimiter=',', header='predicted_MEDV',
               comments='', fmt='%.12g')


if __name__ == '__main__':
    main()
