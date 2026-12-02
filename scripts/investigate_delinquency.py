"""Measure delinquency ablations without fitting to or scoring the historical test."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from audit_credit_models import MODELS, metrics, operating_points, read_split
from review_model_stability import SEEDS
from credit_scoring.modeling.training import load_model
from credit_scoring.preprocessing import FEATURES, DatasetPreprocessor, prepare_data
from credit_scoring.preprocessing.dataset import DELINQUENCIES

NINETY_PLUS = 'NumberOfTimes90DaysLate'
AGGREGATES = ['total_late', 'max_late']
# Financial and demographic sources are the complement of the three direct counts.
CONFIGURATIONS = {'A': (), 'B': (NINETY_PLUS,), 'C': DELINQUENCIES, 'D': DELINQUENCIES}
METRICS = ('pr_auc', 'roc_auc', 'ks', 'brier', 'precision', 'recall', 'threshold')
RULES = ('cost_3_to_1', 'recall_45')


class AblationPreprocessor(DatasetPreprocessor):
    """Reuse the current feature formulas, with explicit delinquency exclusions."""

    def __init__(self, excluded):
        super().__init__(tree_features=True)
        self.excluded = excluded

    def _tree_values(self, clean):
        # Mask excluded inputs before generating any features and remove their raw columns.
        masked = clean.assign(**dict.fromkeys(self.excluded, np.nan))
        values = super()._tree_values(masked).drop(columns=list(self.excluded))
        kept = [name for name in DELINQUENCIES if name not in self.excluded]
        if not kept:
            return values.drop(columns=AGGREGATES)
        late = clean[kept]
        return values.assign(total_late=late.sum(axis=1, min_count=len(kept)),
                             max_late=late.max(axis=1))


def pipeline_for(base, name):
    pipeline = clone(base)
    if CONFIGURATIONS[name]:
        pipeline.set_params(preprocessing=AblationPreprocessor(CONFIGURATIONS[name]))
    return pipeline


def subgroup_scores(X, y, p, threshold):
    bands = {
        'age': pd.cut(X['age'], [-np.inf, 40, 60, np.inf], right=False,
                      labels=['<40', '40–59', '60+']),
        'income': pd.cut(X['MonthlyIncome'], [-np.inf, 0, 3000, 7500, np.inf],
                         labels=['0', '(0,3000]', '(3000,7500]', '>7500']),
    }
    groups = {}
    for dimension, labels in bands.items():
        scores = {}
        for label in [*labels.cat.categories, 'missing']:
            mask = (labels.isna() if label == 'missing' else labels == label).to_numpy()
            target, probability = y.iloc[mask], p[mask]
            n, positives = len(target), int(target.sum())
            scores[label] = dict(
                n=n, positives=positives, prevalence=float(target.mean()) if n else None,
                ap=average_precision_score(target, probability) if 0 < positives < n else None,
                recall=float(((probability >= threshold) & target.to_numpy().astype(bool)).sum() / positives)
                if positives else None,
                mean_pd=float(probability.mean()) if n else None,
                brier=brier_score_loss(target, probability) if n else None,
            )
        groups[dimension] = scores
    return groups


def score_at_cutoffs(y_cutoff, p_cutoff, y_score, p_score):
    cutoffs = operating_points(y_cutoff, p_cutoff)
    return {rule: metrics(y_score, p_score, cutoffs[rule]) for rule in RULES}


def summarize_seeds(rows):
    results = {}
    for name in ('A', 'B', 'C'):
        results[name] = {}
        for rule in RULES:
            comparison = {}
            for key in METRICS:
                values = [row['models'][name][rule][key] for row in rows]
                delta = [value - row['models']['A'][rule][key] for row, value in zip(rows, values)]
                comparison[key] = dict(mean=mean(values), sd=stdev(values),
                                       paired_delta_mean=mean(delta), paired_delta_sd=stdev(delta))
            results[name][rule] = comparison
    return results


def run(data, model_root, output):
    original, clean, parts, labels, groups = read_split(data, 42)
    saved = load_model(model_root / MODELS['revised'] / 'model.joblib')
    digest = hashlib.sha256(clean.to_csv(index=False).encode()).hexdigest()
    if saved.metadata['dataset_sha256'] != digest or saved.metadata['seed'] != 42 or saved.metadata['calibrated']:
        raise ValueError('Expected the matching uncalibrated revised model and original seed.')
    base = saved.base_pipeline()
    train, validation = parts['train'], parts['validation']
    yt, yv = labels['train'], labels['validation']
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
                 .split(train, yt, groups['train']))
    assert all(set(groups['train'].iloc[a]).isdisjoint(groups['train'].iloc[b]) for a, b in folds)
    result = dict(dataset_sha256=digest, model_version=saved.metadata['model_version'],
                  configurations=CONFIGURATIONS, validation={}, seed_runs=[])
    # C and D define exactly the same columns. Fit each distinct pipeline once per split.
    for name in ('A', 'B', 'C'):
        pipeline = pipeline_for(base, name)
        ap = cross_val_score(pipeline, train, yt, scoring='average_precision', cv=folds)
        pipeline.fit(train, yt)
        p = pipeline.predict_proba(validation)[:, 1]
        scores = score_at_cutoffs(yv, p, yv, p)
        result['validation'][name] = dict(cv_ap=ap.tolist(), mean_cv_ap=float(ap.mean()),
                                          metrics=scores, subgroups=subgroup_scores(
                                              validation, yv, p, scores['cost_3_to_1']['threshold']))
        if name == 'A':
            np.testing.assert_allclose(p, saved.predict_pd(validation), rtol=0, atol=1e-12)
        print(name, f'CV AP={ap.mean():.5f}, validation AP={scores["cost_3_to_1"]["pr_auc"]:.5f}', flush=True)
    result['validation']['D'] = result['validation']['C']

    development = clean.loc[original.X_train.index]
    for seed in SEEDS:
        split = prepare_data(development, seed=seed)
        fit, cutoff, score = [development.loc[part.index, list(FEATURES)]
                              for part in (split.X_train, split.X_validation, split.X_test)]
        seed_groups = [set(pd.util.hash_pandas_object(part, index=False)) for part in (fit, cutoff, score)]
        assert all(seed_groups[i].isdisjoint(seed_groups[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
        models = {}
        for name in ('A', 'B', 'C'):
            pipeline = pipeline_for(base, name).fit(fit, split.y_train)
            models[name] = score_at_cutoffs(split.y_validation, pipeline.predict_proba(cutoff)[:, 1],
                                             split.y_test, pipeline.predict_proba(score)[:, 1])
        result['seed_runs'].append(dict(seed=seed, models=models))
        print(seed, {name: round(m['cost_3_to_1']['pr_auc'], 5) for name, m in models.items()}, flush=True)

    result['stability_summary'] = summarize_seeds(result['seed_runs'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/raw/cs-training.csv'))
    parser.add_argument('--models', type=Path, default=Path('models'))
    parser.add_argument('--output', type=Path, default=Path('reports/model-improvement/delinquency.json'))
    args = parser.parse_args()
    run(args.data, args.models, args.output)
