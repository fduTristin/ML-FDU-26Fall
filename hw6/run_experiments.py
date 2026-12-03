"""Compare four regressors on Boston housing with a shared held-out test set."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = 'CRIM ZN INDUS CHAS NOX RM AGE DIS RAD TAX PTRATIO B LSTAT'.split()
SEED = 42


def load_data(path):
    """Read the cached CSV or Kaggle's headerless whitespace-delimited file."""
    first = path.read_text().splitlines()[0]
    if ',' in first:
        names = [s.strip().strip('"').upper() for s in first.split(',')]
        try:
            [float(s) for s in names]
            header = False
        except ValueError:
            header = True
        if header:
            if names != FEATURES + ['MEDV']:
                raise ValueError(f'Unexpected column order: {names}')
        data = np.loadtxt(path, delimiter=',', skiprows=int(header), quotechar='"')
    else:
        data = np.loadtxt(path)
    if data.shape != (506, 14) or not np.isfinite(data).all():
        raise ValueError('Expected 506 finite rows with 13 features and MEDV')
    return data[:, :-1], data[:, -1]


def metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return dict(mse=float(mse), rmse=float(np.sqrt(mse)),
                mae=float(mean_absolute_error(y, pred)), r2=float(r2_score(y, pred)))


def specifications():
    # Model parameters are selected by RMSE on the original target scale.
    mlp = TransformedTargetRegressor(
        regressor=MLPRegressor(solver='lbfgs', activation='relu', random_state=SEED,
                               max_iter=3000, max_fun=50000, tol=1e-4),
        transformer=StandardScaler())
    return {
        'OLS': (LinearRegression(), {}),
        'Ridge': (Ridge(), {'model__alpha': [0.001, 0.01, 0.1, 1., 10., 30., 100., 300.]}),
        'Lasso': (Lasso(max_iter=30000, tol=1e-7),
                  {'model__alpha': [0.001, 0.005, 0.01, 0.03, 0.1, 0.3, 1., 3.]}),
        'SVR': (SVR(kernel='rbf'), {'model__C': [1., 10., 30., 100., 300.],
                                  'model__gamma': [0.01, 0.03, 0.1, 0.3],
                                  'model__epsilon': [0.1, 0.5, 1.]}),
        'MLP': (mlp, {'model__regressor__hidden_layer_sizes': [(16,), (32,), (32, 16)],
                      'model__regressor__alpha': [0.01, 0.1, 1., 10.]}),
    }


def run(path):
    X, y = load_data(path)
    order = np.random.RandomState(SEED).permutation(len(y))
    dev, test = order[:int(.8 * len(y))], order[int(.8 * len(y)):]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(dev))
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    (ROOT / 'models').mkdir(exist_ok=True)
    out = {'seed': SEED, 'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
           'numpy_version': np.__version__, 'sklearn_version': sklearn.__version__,
           'features': FEATURES, 'n_samples': len(y), 'target': {
               'min': float(y.min()), 'max': float(y.max()), 'mean': float(y.mean()),
               'std': float(y.std()), 'at_cap': int((y == 50).sum())},
           'development_indices': dev.tolist(), 'test_indices': test.tolist(),
           'cv_folds': [{'train': dev[tr].tolist(), 'validation': dev[va].tolist()} for tr, va in folds],
           'models': {}}
    predictions = [test, y[test]]
    with threadpool_limits(limits=1):
        for name, (model, grid) in specifications().items():
            pipe = Pipeline([('scale', StandardScaler()), ('model', model)])
            search = GridSearchCV(pipe, grid, cv=folds, scoring='neg_root_mean_squared_error',
                                  return_train_score=True, n_jobs=1, refit=True, error_score='raise')
            start = perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                search.fit(X[dev], y[dev])
            elapsed = perf_counter() - start
            pred = search.predict(X[test])
            cv = search.cv_results_
            candidates = [dict(params=params,
                               validation_rmse=float(-cv['mean_test_score'][i]),
                               validation_std=float(cv['std_test_score'][i]),
                               training_rmse=float(-cv['mean_train_score'][i]),
                               fold_rmse=[float(-cv[f'split{k}_test_score'][i]) for k in range(5)])
                          for i, params in enumerate(cv['params'])]
            fitted = search.best_estimator_.named_steps['model']
            item = dict(best=candidates[search.best_index_], candidates=candidates,
                        development=metrics(y[dev], search.predict(X[dev])), test=metrics(y[test], pred),
                        search_seconds=elapsed, refit_seconds=search.refit_time_,
                        convergence_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                        warning_messages=sorted({str(w.message) for w in caught}))
            if hasattr(fitted, 'coef_'):
                item['coefficients'] = dict(zip(FEATURES, fitted.coef_.tolist()))
            if name == 'SVR':
                item['n_support'] = int(fitted.support_.size)
            if name == 'MLP':
                item['iterations'] = int(fitted.regressor_.n_iter_)
            out['models'][name] = item
            predictions.append(pred)
            joblib.dump(search.best_estimator_, ROOT / 'models' / f'{name.lower()}.joblib')
            print(f'{name:5s} CV RMSE={item["best"]["validation_rmse"]:.3f} '
                  f'test RMSE={item["test"]["rmse"]:.3f} R2={item["test"]["r2"]:.4f} '
                  f'params={search.best_params_} warnings={item["convergence_warnings"]} '
                  f'time={elapsed:.2f}s', flush=True)
    np.savetxt(results / 'predictions.csv', np.column_stack(predictions), delimiter=',',
               header='row_index,MEDV,' + ','.join(out['models']), comments='', fmt=['%d'] + ['%.12g'] * 6)
    (results / 'summary.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / 'data' / 'boston.csv'
    if not default.exists():
        default = ROOT.parent / 'hw4' / 'data' / 'boston.csv'
    parser.add_argument('--data', type=Path, default=default)
    run(parser.parse_args().data)
