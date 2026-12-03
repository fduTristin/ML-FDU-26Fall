"""Verify saved metrics and generate report tables and plots."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_experiments import metrics

ROOT = Path(__file__).resolve().parent
MODELS = ['OLS', 'Ridge', 'Lasso', 'SVR', 'MLP']
COLORS = ['#7b8590', '#4285b4', '#56a37c', '#d78336', '#9662bc']


def main():
    summary = json.loads((ROOT / 'results' / 'summary.json').read_text())
    data = np.genfromtxt(ROOT / 'results' / 'predictions.csv', delimiter=',', names=True)
    y = data['MEDV']
    assert np.array_equal(data['row_index'], summary['test_indices'])
    development, test = set(summary['development_indices']), set(summary['test_indices'])
    assert not development & test and len(development | test) == 506
    validation = []
    for fold in summary['cv_folds']:
        tr, va = set(fold['train']), set(fold['validation'])
        assert not tr & va and tr | va == development
        validation.extend(va)
    assert sorted(validation) == sorted(development)
    results = summary['models']
    for name in MODELS:
        for key, value in metrics(y, data[name]).items():
            assert np.isclose(value, results[name]['test'][key], rtol=1e-9, atol=1e-9)
        candidates = results[name]['candidates']
        best = results[name]['best']
        assert np.isclose(best['validation_rmse'], min(c['validation_rmse'] for c in candidates))
        for c in candidates:
            assert np.isclose(c['validation_rmse'], np.mean(c['fold_rmse']))
            assert np.isclose(c['validation_std'], np.std(c['fold_rmse']))

    report = ROOT / 'report'
    figures = report / 'figures'
    figures.mkdir(exist_ok=True)
    rows = []
    for name in MODELS:
        r = results[name]
        v, t = r['best'], r['test']
        rows.append(f"{name} & {v['validation_rmse']:.3f} $\\pm$ {v['validation_std']:.3f} & "
                    f"{t['mse']:.3f} & {t['rmse']:.3f} & {t['mae']:.3f} & {t['r2']:.4f} \\\\")
    (report / 'results_rows.tex').write_text('\\newcommand{\\ResultRows}{%\n' + '\n'.join(rows) + '\n}\n')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                        'pdf.fonttype': 42, 'figure.dpi': 120})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)
    x = np.arange(len(MODELS))
    cv = [results[n]['best']['validation_rmse'] for n in MODELS]
    std = [results[n]['best']['validation_std'] for n in MODELS]
    test_rmse = [results[n]['test']['rmse'] for n in MODELS]
    axes[0].bar(x - .18, cv, width=.36, color='#9eb1c6', label='CV mean',
                yerr=std, capsize=3)
    axes[0].bar(x + .18, test_rmse, width=.36, color='#287894', label='Held-out test')
    axes[0].set_ylabel('RMSE (USD thousands)')
    axes[0].legend(frameon=False)
    axes[1].bar(x, [results[n]['test']['r2'] for n in MODELS], color=COLORS)
    axes[1].set_ylabel('Test $R^2$')
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xticks(x, MODELS)
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(figures / 'comparison.pdf')
    plt.close(fig)

    names = MODELS[1:]
    all_pred = np.concatenate([data[n] for n in names])
    lims = (min(y.min(), all_pred.min()) - 2, max(y.max(), all_pred.max()) + 2)
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7), sharex=True, sharey=True,
                             constrained_layout=True)
    for name, color, ax in zip(names, COLORS[1:], axes.flat):
        ax.scatter(y[y < 50], data[name][y < 50], color=color, s=20, alpha=.72, edgecolors='none')
        ax.scatter(y[y == 50], data[name][y == 50], marker='x', color='#b53736',
                   s=35, label='MEDV = 50')
        ax.plot(lims, lims, '--', color='gray', linewidth=1)
        ax.set(xlim=lims, ylim=lims, title=f"{name} | RMSE={results[name]['test']['rmse']:.2f}")
        ax.grid(alpha=.15)
        ax.legend(loc='upper left', frameon=False, fontsize=8)
    fig.supxlabel('Observed MEDV (USD thousands)')
    fig.supylabel('Predicted MEDV (USD thousands)')
    fig.savefig(figures / 'prediction.pdf')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.2), constrained_layout=True)
    errors = [data[n] - y for n in MODELS]
    boxes = ax.boxplot(errors, tick_labels=MODELS, patch_artist=True, showmeans=True)
    for box, color in zip(boxes['boxes'], COLORS):
        box.set_facecolor(color)
        box.set_alpha(.5)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.set_ylabel('Prediction minus observation (USD thousands)')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(figures / 'residuals.pdf')
    plt.close(fig)

    print('Verified all prediction metrics, split integrity and CV summaries.')
    for n in MODELS:
        r = results[n]
        print(n, r['best'], r['test'], 'cap bias:', float((data[n][y == 50] - y[y == 50]).mean()))
    print('Test cap count:', (y == 50).sum())


if __name__ == '__main__':
    main()
