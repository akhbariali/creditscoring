"""Paired five-fold development-only GBDT search. Never scores the test partition."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from credit_scoring.preprocessing import FEATURES, TARGET, DatasetPreprocessor, prepare_data, validate_frame
from evaluate_credit_decisions import comparison_metrics

SEED = 42
DIGEST = 'bed68f76d5ef8ffca62bbe6931f1a73699cec58e40bfb64c3ba7e381c9d4bcd9'


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def grouped_folds(X, y, n=5):
    groups = pd.util.hash_pandas_object(X, index=False)
    folds = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(X, y, groups))
    for fit, check in folds:
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[check])
    return folds


def acceptance(baseline, candidate):
    if len(baseline)!=5 or len(candidate)!=5:
        raise ValueError('Acceptance requires five paired folds.')
    differences = {name:np.array([c[name]-b[name] for b,c in zip(baseline,candidate)],float)
                   for name in ('auc','ks','recall95','precision95')}
    if not all(np.isfinite(v).all() for v in differences.values()):
        raise ValueError('Acceptance requires finite metrics.')
    gains={name:float(v.mean()) for name,v in differences.items()}
    wins=int((differences['auc']>0).sum())
    return dict(mean_auc_gain=gains['auc'],fold_wins=wins,mean_ks_gain=gains['ks'],
                mean_recall95_gain=gains['recall95'],mean_precision95_gain=gains['precision95'],
                accepted=gains['auc']>=.002 and wins>=4 and
                all(gains[name]>=0 for name in ('ks','recall95','precision95')))


def make_model(family, parameters, iterations=600):
    if family == 'baseline':
        return HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, learning_rate=.05,
                                             l2_regularization=5, early_stopping=False, random_state=SEED)
    if family == 'lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**parameters, n_estimators=iterations, random_state=SEED, n_jobs=3,
                              verbosity=-1, deterministic=True, force_col_wise=True)
    if family == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(**parameters, n_estimators=iterations, random_state=SEED, n_jobs=3,
                             tree_method='hist', eval_metric='aucpr')
    if family == 'catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**parameters, iterations=iterations, random_seed=SEED, thread_count=3,
                                  verbose=False, allow_writing_files=False, eval_metric='PRAUC')
    raise ValueError(f'Unknown family {family}')


def tree_values(preprocessor, X, family):
    values = preprocessor.transform(X)
    # CatBoost accepts a fixed sentinel, not NaN, for numeric missing features.
    return values.fillna(-999.) if family == 'catboost' else values


def fit_fold(family, parameters, X, y):
    iterations = 120 if family == 'baseline' else 600
    if family != 'baseline':
        fit, stop = grouped_folds(X, y)[0]
        prep = DatasetPreprocessor(tree_features=True).fit(X.iloc[fit])
        model = make_model(family, parameters)
        a, b = tree_values(prep, X.iloc[fit], family), tree_values(prep, X.iloc[stop], family)
        kwargs = dict(eval_set=[(b, y.iloc[stop])])
        if family == 'lightgbm':
            from lightgbm import early_stopping
            kwargs.update(callbacks=[early_stopping(40, verbose=False)], eval_metric='average_precision')
        elif family == 'xgboost':
            model.set_params(early_stopping_rounds=40)
            kwargs['verbose'] = False
        else:
            kwargs.update(early_stopping_rounds=40, verbose=False)
        model.fit(a, y.iloc[fit], **kwargs)
        if family == 'lightgbm':
            iterations = int(model.best_iteration_)
        elif family == 'xgboost':
            iterations = int(model.best_iteration + 1)
        else:
            iterations = int(model.get_best_iteration() + 1)
    prep = DatasetPreprocessor(tree_features=True).fit(X)
    model = make_model(family, parameters, iterations=max(1, iterations))
    model.fit(tree_values(prep, X, family), y)
    return prep, model, iterations


def cross_validate(family, parameters, X, y, folds):
    oof = np.full(len(X), np.nan)
    rows = []
    for number, (fit, check) in enumerate(folds):
        prep, model, iterations = fit_fold(family, parameters, X.iloc[fit], y.iloc[fit])
        probabilities = model.predict_proba(tree_values(prep, X.iloc[check], family))[:, 1]
        oof[check] = probabilities
        rows.append(dict(fold=number, **comparison_metrics(y.iloc[check], probabilities), iterations=iterations))
    assert np.isfinite(oof).all()
    return oof, rows


def parameters(trial, family):
    common = dict(learning_rate=trial.suggest_float('learning_rate', .02, .10, log=True))
    if family == 'catboost':
        return dict(**common, depth=trial.suggest_int('depth', 4, 7),
                    l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 2, 20, log=True),
                    random_strength=trial.suggest_float('random_strength', .2, 2))
    if family == 'lightgbm':
        return dict(**common, num_leaves=trial.suggest_int('num_leaves', 8, 31),
                    min_child_samples=trial.suggest_int('min_child_samples', 30, 200),
                    reg_lambda=trial.suggest_float('reg_lambda', 1, 20, log=True),
                    colsample_bytree=trial.suggest_float('colsample_bytree', .7, 1))
    return dict(**common, max_depth=trial.suggest_int('max_depth', 2, 5),
                min_child_weight=trial.suggest_float('min_child_weight', 5, 50, log=True),
                reg_lambda=trial.suggest_float('reg_lambda', 1, 20, log=True),
                colsample_bytree=trial.suggest_float('colsample_bytree', .7, 1))


def run(data, private, output, trials, families, reuse_startup=True):
    import optuna
    if not 1 <= trials <= 60:
        raise ValueError('Choose between 1 and 60 trials per family.')
    private.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    clean = validate_frame(pd.read_csv(data))
    digest = hashlib.sha256(clean.to_csv(index=False).encode()).hexdigest()
    if digest != DIGEST:
        raise ValueError('Benchmark fingerprint mismatch; do not silently change its partitions.')
    split = prepare_data(clean, seed=SEED)
    indices = sorted(list(split.X_train.index) + list(split.X_validation.index))
    development = clean.loc[indices]
    X, y = development[list(FEATURES)], development[TARGET].astype(int)
    folds = grouped_folds(X, y)
    joblib.dump(dict(X=X, y=y, folds=folds), private / 'development.joblib')
    # Test rows remain private and sealed; no prediction/evaluation is performed here.
    if not (private / 'sealed-test.joblib').exists():
        joblib.dump(clean.loc[split.X_test.index], private / 'sealed-test.joblib')
    protocol = dict(seed=SEED, dataset_sha256=digest, raw_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                    development_rows=len(X), test_rows=len(split.X_test), folds=5, trials_per_family=trials,
                    acceptance='mean paired AUC gain >=0.002, wins>=4/5, KS/recall95/precision95 nondecreasing',
                    objective='mean CV AUC; tie-break mean KS',
                    startup_cache_policy='reuse only identical prior startup configurations and verified development folds; --no-cache refits all',
                    early_stopping='first inner 5-fold grouped split of outer training; refit full outer training',
                    test_status='sealed; reused test, not an independent confirmation',
                    packages={n: version(n) for n in ('numpy','pandas','scikit-learn','optuna','lightgbm','xgboost','catboost')})
    protocol_path = output / 'protocol-auc-20261203.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Existing run has a different protocol; use a new output directory.')
    write_json(protocol_path, protocol)
    source_private=Path('data/processed/ml-research-20261203')
    source_output=Path('reports/model-improvement')
    cache_available=reuse_startup and (source_private/'development.joblib').exists()
    if cache_available:
        previous=joblib.load(source_private/'development.joblib')
        pd.testing.assert_frame_equal(X,previous['X'])
        pd.testing.assert_series_equal(y,previous['y'])
        for (a,b),(c,d) in zip(folds,previous['folds']):
            np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    baseline_path = output / 'baseline-auc-20261203.json'
    if baseline_path.exists():
        baseline=json.loads(baseline_path.read_text())
    else:
        if cache_available and (source_private/'baseline.npy').exists():
            oof=np.load(source_private/'baseline.npy')
            rows=[dict(fold=i,iterations=120,**comparison_metrics(y.iloc[check],oof[check]))
                  for i,(_,check) in enumerate(folds)]
        else:
            oof,rows=cross_validate('baseline',{},X,y,folds)
        np.save(private/'baseline.npy',oof)
        baseline=dict(family='baseline',parameters={},folds=rows,
                      mean_auc=float(np.mean([r['auc'] for r in rows])),
                      mean_ap=float(np.mean([r['ap'] for r in rows])))
        write_json(baseline_path,baseline)
    print('baseline AUC',baseline['mean_auc'],flush=True)
    for family in families:
        trial_path = output / f'{family}-trials-auc-20261203.json'
        if trial_path.exists():
            print('already completed', family, flush=True)
            continue
        history = []
        def objective(trial):
            params=parameters(trial,family)
            old_path=source_output/f'{family}-trials-20261203.json'
            reused=False
            if trial.number<10 and cache_available and old_path.exists():
                old=json.loads(old_path.read_text())['trials'][trial.number]
                if params!=old['parameters']:
                    raise ValueError('Startup cache parameters differ; use original Optuna environment or pass --no-cache with fresh output paths.')
                oof=np.load(source_private/f'{family}-{trial.number}.npy')
                rows=[dict(fold=i,iterations=old['folds'][i]['iterations'],
                           **comparison_metrics(y.iloc[check],oof[check])) for i,(_,check) in enumerate(folds)]
                reused=True
            else:
                oof,rows=cross_validate(family,params,X,y,folds)
            value=float(np.mean([r['auc'] for r in rows]))
            np.save(private/f'{family}-{trial.number}.npy',oof)
            item=dict(number=trial.number,parameters=params,mean_auc=value,
                      mean_ks=float(np.mean([r['ks'] for r in rows])),
                      mean_ap=float(np.mean([r['ap'] for r in rows])),folds=rows,reused_startup_cache=reused,
                      **acceptance(baseline['folds'],rows))
            history.append(item)
            write_json(output/f'{family}-progress-auc-20261203.json',history)
            trial.set_user_attr('mean_ks',item['mean_ks'])
            print(f'{family} trial={trial.number} AUC={value:.6f} wins={item["fold_wins"]}/5 cached={reused}',flush=True)
            return value
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=trials, n_jobs=1)
        best=max(history,key=lambda r:(r['mean_auc'],r['mean_ks']))
        write_json(trial_path, dict(family=family,best_trial=best['number'],trials=history))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/raw/cs-training.csv'))
    p.add_argument('--private', type=Path, default=Path('data/processed/ml-research-auc-20261203'))
    p.add_argument('--output', type=Path, default=Path('reports/model-improvement'))
    p.add_argument('--trials', type=int, default=12)
    p.add_argument('--families', nargs='+', choices=['lightgbm','xgboost','catboost'], default=['lightgbm','xgboost','catboost'])
    p.add_argument('--no-cache',action='store_true',help='Refit startup trials instead of reusing verified prior OOFs.')
    args = p.parse_args()
    run(args.data, args.private, args.output, args.trials, args.families,not args.no_cache)
