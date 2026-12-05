"""Refit the existing model configurations on five grouped development splits."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from audit_credit_models import MODELS, metrics, operating_points, read_split
from credit_scoring.modeling.training import load_model
from credit_scoring.preprocessing import FEATURES, prepare_data

SEEDS = (11, 23, 42, 71, 97)


def run(data, model_root, output):
    original, clean, _, _, _ = read_split(data, 42)
    development = clean.loc[original.X_train.index]
    models = {name: load_model(model_root / folder / 'model.joblib')
              for name, folder in MODELS.items()}
    digest = hashlib.sha256(clean.to_csv(index=False).encode()).hexdigest()
    if any(model.metadata['dataset_sha256'] != digest for model in models.values()):
        raise ValueError('Saved model artifacts must match the input dataset.')
    rows = []
    for seed in SEEDS:
        split = prepare_data(development, seed=seed)
        train, validation, score = (
            development.loc[part.index, list(FEATURES)]
            for part in (split.X_train, split.X_validation, split.X_test)
        )
        groups = [pd.util.hash_pandas_object(part, index=False) for part in (train, validation, score)]
        assert all(set(groups[i]).isdisjoint(groups[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
        assert all(target.nunique() == 2 for target in (split.y_train, split.y_validation, split.y_test))
        for name, saved in models.items():
            pipeline = clone(saved.base_pipeline())
            if saved.metadata['calibrated']:
                folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                             .split(train, split.y_train, groups[0]))
                assert all(set(groups[0].iloc[fit]).isdisjoint(groups[0].iloc[check])
                           for fit, check in folds)
                pipeline = CalibratedClassifierCV(pipeline, method='sigmoid',
                                                  cv=folds, ensemble=False)
            pipeline.fit(train, split.y_train)
            cutoffs = operating_points(split.y_validation, pipeline.predict_proba(validation)[:, 1])
            probability = pipeline.predict_proba(score)[:, 1]
            rows.append(dict(seed=seed, model=name, train_rows=len(train),
                             validation_rows=len(validation), score_rows=len(score),
                             cost_3_to_1=metrics(split.y_test, probability, cutoffs['cost_3_to_1']),
                             recall_45=metrics(split.y_test, probability, cutoffs['recall_45'])))
            print(seed, name, f"AP={rows[-1]['cost_3_to_1']['pr_auc']:.5f}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(dataset_sha256=digest, source_partition='seed-42 train',
                                      artifact_versions={name: model.metadata['model_version']
                                                         for name, model in models.items()},
                                      results=rows), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/raw/cs-training.csv'))
    parser.add_argument('--models', type=Path, default=Path('models'))
    parser.add_argument('--output', type=Path, default=Path('reports/model-improvement/stability.json'))
    args = parser.parse_args()
    run(args.data, args.models, args.output)
