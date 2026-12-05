"""Reproduce the three saved models and their validation-selected thresholds."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from credit_scoring.modeling.evaluation import evaluate, threshold_analysis
from credit_scoring.modeling.training import load_model
from credit_scoring.preprocessing import FEATURES, prepare_data, validate_frame

MODELS = {
    'previous': 'boosted-1eff74c5ef5ad654',
    'revised': 'current',
    'catboost': 'catboost',
}


def metrics(y, p, threshold=.5):
    result = evaluate(y, p, threshold)
    (_, fp), (fn, tp) = result['confusion_matrix']
    return dict(result, f1=2 * tp / (2 * tp + fp + fn),
                gini=2 * result['roc_auc'] - 1)


def operating_points(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=precision + recall > 0)
    return {
        'cost_3_to_1': threshold_analysis(y, p, false_negative_cost=3)['selected_threshold'],
        'cost_1_to_1': threshold_analysis(y, p, false_negative_cost=1)['selected_threshold'],
        'recall_45': float(thresholds[np.flatnonzero(recall[:-1] >= .45)[-1]]),
        'max_f1': float(thresholds[np.argmax(f1[:-1])]),
        'fixed_0.5': .5,
    }


def read_split(path, seed):
    frame = pd.read_csv(path)
    split = prepare_data(frame, seed=seed)
    clean = validate_frame(frame)
    partitions = {key: clean.loc[getattr(split, f'X_{key}').index, list(FEATURES)]
                  for key in ('train', 'validation', 'test')}
    y = {key: getattr(split, f'y_{key}') for key in partitions}
    groups = {key: pd.util.hash_pandas_object(value, index=False)
              for key, value in partitions.items()}
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert set(groups[left]).isdisjoint(groups[right]), (left, right)
    return split, clean, partitions, y, groups


def plot_curves(series, path):
    fig, grid = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    pr, precision_ax, recall_ax, f1_ax, calibration_ax, unused = grid.flat
    for name, (y, p, result) in series.items():
        precision, recall, threshold = precision_recall_curve(y, p)
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros_like(precision), where=precision + recall > 0)
        pr.plot(recall, precision, label=name)
        for ax, values in ((precision_ax, precision), (recall_ax, recall), (f1_ax, f1)):
            ax.plot(threshold, values[:-1], label=name)
        bins = result['calibration_bins']
        calibration_ax.plot([b['mean_pd'] for b in bins], [b['observed_rate'] for b in bins],
                            marker='o', label=name)
    pr.axhline(float(y.mean()), linestyle=':', color='gray', label='Prevalence')
    calibration_ax.plot([0, 1], [0, 1], ':', color='gray')
    for ax, title, xlabel, ylabel in [
        (pr, 'Precision–recall', 'Recall', 'Precision'),
        (precision_ax, 'Precision by threshold', 'Threshold', 'Precision'),
        (recall_ax, 'Recall by threshold', 'Threshold', 'Recall'),
        (f1_ax, 'F1 by threshold', 'Threshold', 'F1'),
        (calibration_ax, 'Calibration', 'Mean predicted probability', 'Observed event rate'),
    ]:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    unused.axis('off')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(data, model_root, output, seed):
    split, clean, parts, y, _ = read_split(data, seed)
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(clean.to_csv(index=False).encode()).hexdigest()
    audit = dict(raw_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                 dataset_sha256=digest, quality=split.report, models={})
    validation_plots, test_plots = {}, {}
    for name, folder in MODELS.items():
        directory = model_root / folder
        model = load_model(directory / 'model.joblib')
        saved = json.loads((directory / 'evaluation.json').read_text())
        indices = json.loads((directory / 'splits.json').read_text())
        assert model.metadata['dataset_sha256'] == digest
        assert model.metadata['seed'] == seed
        assert all(parts[key].index.tolist() == indices[key] for key in parts)
        val_pd = model.predict_pd(parts['validation'])
        test_pd = model.predict_pd(parts['test'])
        points = operating_points(y['validation'], val_pd)
        original = saved['thresholds']['selected_threshold']
        assert np.isclose(original, points['cost_3_to_1'], rtol=0, atol=1e-12)
        val_scores = {key: metrics(y['validation'], val_pd, threshold)
                      for key, threshold in points.items()}
        test_scores = {key: metrics(y['test'], test_pd, threshold)
                       for key, threshold in points.items()}
        for key in ('precision', 'recall', 'pr_auc', 'roc_auc', 'ks', 'brier', 'threshold'):
            assert np.isclose(saved['test'][key], test_scores['cost_3_to_1'][key],
                              rtol=0, atol=1e-12), (name, key)
        assert saved['test']['confusion_matrix'] == test_scores['cost_3_to_1']['confusion_matrix']
        pipeline = model.base_pipeline()
        audit['models'][name] = dict(
            metadata=model.metadata,
            steps={key: dict(class_name=type(step).__name__, parameters=step.get_params(deep=False))
                   for key, step in pipeline.steps},
            preprocessing=json.loads((directory / 'preprocessing.json').read_text()),
            validation=val_scores, test=test_scores)
        validation_plots[name] = (y['validation'], val_pd, val_scores['cost_3_to_1'])
        test_plots[name] = (y['test'], test_pd, test_scores['cost_3_to_1'])
    (output / 'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    plot_curves(validation_plots, output / 'baseline-validation.png')
    plot_curves(test_plots, output / 'baseline-test.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/raw/cs-training.csv'))
    parser.add_argument('--models', type=Path, default=Path('models'))
    parser.add_argument('--output', type=Path, default=Path('reports/model-improvement'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.models, args.output, args.seed)
