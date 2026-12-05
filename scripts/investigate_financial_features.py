"""Evaluate nested financial feature exclusions on the existing grouped folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from audit_credit_models import MODELS, read_split
from investigate_delinquency import AblationPreprocessor, score_at_cutoffs
from credit_scoring.modeling.training import load_model
from credit_scoring.preprocessing.dataset import DELINQUENCIES

RATIOS = ('RevolvingUtilizationOfUnsecuredLines', 'DebtRatio')
ACCOUNT_COUNTS = ('NumberOfOpenCreditLinesAndLoans', 'NumberRealEstateLoansOrLines')
CONFIGURATIONS = {
    'A': (),
    'B': DELINQUENCIES,
    'C': DELINQUENCIES + RATIOS,
    'D': DELINQUENCIES + RATIOS + ACCOUNT_COUNTS,
}


class FinancialPreprocessor(AblationPreprocessor):
    def _tree_values(self, clean):
        values = super()._tree_values(clean)
        dependent = {
            'estimated_monthly_debt': ('DebtRatio',),
            'nonmortgage_lines': ACCOUNT_COUNTS,
        }
        return values.drop(columns=[name for name, sources in dependent.items()
                                    if set(sources).intersection(self.excluded)])


def run(data, model_root, output):
    _, clean, parts, labels, groups = read_split(data, 42)
    saved = load_model(model_root / MODELS['revised'] / 'model.joblib')
    digest = hashlib.sha256(clean.to_csv(index=False).encode()).hexdigest()
    if saved.metadata['dataset_sha256'] != digest or saved.metadata['seed'] != 42 or saved.metadata['calibrated']:
        raise ValueError('Expected the matching uncalibrated revised model and original seed.')
    train, validation = parts['train'], parts['validation']
    yt, yv = labels['train'], labels['validation']
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
                 .split(train, yt, groups['train']))
    assert all(set(groups['train'].iloc[a]).isdisjoint(groups['train'].iloc[b]) for a, b in folds)
    result = dict(dataset_sha256=digest, model_version=saved.metadata['model_version'],
                  seed=42, validation={})
    for name, excluded in CONFIGURATIONS.items():
        pipeline = clone(saved.base_pipeline())
        if excluded:
            pipeline.set_params(preprocessing=FinancialPreprocessor(excluded))
        ap = cross_val_score(pipeline, train, yt, scoring='average_precision', cv=folds)
        pipeline.fit(train, yt)
        p = pipeline.predict_proba(validation)[:, 1]
        if name == 'A':
            np.testing.assert_allclose(p, saved.predict_pd(validation), rtol=0, atol=1e-12)
        scores = score_at_cutoffs(yv, p, yv, p)
        result['validation'][name] = dict(
            features=pipeline['preprocessing'].transform(validation).columns.tolist(),
            cv_ap=ap.tolist(), mean_cv_ap=float(ap.mean()), metrics=scores,
        )
        print(name, f'CV AP={ap.mean():.5f}, validation AP={scores["cost_3_to_1"]["pr_auc"]:.5f}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/raw/cs-training.csv'))
    parser.add_argument('--models', type=Path, default=Path('models'))
    parser.add_argument('--output', type=Path, default=Path('reports/model-improvement/financial.json'))
    args = parser.parse_args()
    run(args.data, args.models, args.output)
