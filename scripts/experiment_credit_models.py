"""Run grouped feature, imbalance, tuning and calibration experiments."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from catboost import CatBoostClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from audit_credit_models import metrics, operating_points, plot_curves, read_split
from credit_scoring.features import WOETransformer
from credit_scoring.preprocessing import DatasetPreprocessor


def drop_aggregates(frame):
    return frame.drop(columns=['total_late', 'max_late'])


def derived():
    return DatasetPreprocessor(tree_features=True)


def logistic(seed, woe=False, k='all'):
    if woe:
        return Pipeline([('preprocessing', DatasetPreprocessor()),
                         ('woe', WOETransformer()),
                         ('model', LogisticRegression(max_iter=1000, random_state=seed))])
    return Pipeline([('preprocessing', DatasetPreprocessor()), ('scale', StandardScaler()),
                     ('select', SelectKBest(f_classif, k=k)),
                     ('model', LogisticRegression(max_iter=1000, random_state=seed))])


def hist(seed, *steps, class_weight=None):
    return Pipeline([*steps, ('model', HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, learning_rate=.05, l2_regularization=5.,
        early_stopping=False, random_state=seed, class_weight=class_weight))])


def feature_candidates(seed):
    return {
        'hist_raw_native': hist(seed),
        'hist_raw_median': hist(seed, ('median', SimpleImputer())),
        'hist_capped_median': hist(seed, ('preprocessing', DatasetPreprocessor())),
        'hist_derived_native': hist(seed, ('preprocessing', derived())),
        'hist_derived_without_delinquency_aggregates': hist(
            seed, ('preprocessing', derived()), ('drop', FunctionTransformer(drop_aggregates))),
        'logistic_scaled': logistic(seed),
        'logistic_woe': logistic(seed, woe=True),
        'logistic_top_5': logistic(seed, k=5),
    }


def imbalance_candidates(seed):
    # The same medians and scaling precede every strategy, including Euclidean SMOTE.
    steps = [('preprocessing', derived()), ('median', SimpleImputer()),
             ('scale', StandardScaler())]
    candidates = {'original': hist(seed, *steps),
                  'balanced_weights': hist(seed, *steps, class_weight='balanced')}
    for name, sampler in [('undersample', RandomUnderSampler),
                          ('oversample', RandomOverSampler), ('smote', SMOTE)]:
        candidates[name] = hist(seed, *steps, ('sampler', sampler(
            sampling_strategy=.25, random_state=seed)))
    return candidates


def search_spaces(seed):
    trees = [
        ('random_forest', RandomForestClassifier(random_state=seed, n_jobs=3),
         [{'n_estimators': [100], 'min_samples_leaf': [5, 15, 30], 'max_features': [.7]}]),
        ('xgboost', XGBClassifier(learning_rate=.05, reg_lambda=5, n_jobs=3, random_state=seed),
         [{'max_depth': [3], 'n_estimators': [300]},
          {'max_depth': [4], 'n_estimators': [200, 300]}]),
        ('lightgbm', LGBMClassifier(learning_rate=.05, reg_lambda=5, n_jobs=3,
                                    verbosity=-1, random_state=seed),
         [{'num_leaves': [8], 'n_estimators': [350]},
          {'num_leaves': [16], 'n_estimators': [150, 250]}]),
        ('catboost', CatBoostClassifier(learning_rate=.05, l2_leaf_reg=5, thread_count=3,
                                       verbose=False, allow_writing_files=False, random_seed=seed),
         [{'depth': [4], 'iterations': [250]}, {'depth': [6], 'iterations': [175, 250]}]),
    ]
    spaces = {'logistic': (logistic(seed), {'C': [.01, .1, 1.]})}
    for name, model, grid in trees:
        spaces[name] = (Pipeline([('preprocessing', derived()), ('model', model)]), grid)
    return spaces


def grouped_folds(x, y, groups, seed):
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                 .split(x, y, groups))
    for fit, score in folds:
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[score])
        assert y.iloc[fit].nunique() == y.iloc[score].nunique() == 2
    assert np.array_equal(np.sort(np.concatenate([score for _, score in folds])),
                          np.arange(len(y)))
    return folds


def cross_validate(model, x, y, folds):
    p = np.empty(len(y))
    scores = []
    for fit, score in folds:
        fitted = clone(model).fit(x.iloc[fit], y.iloc[fit])
        p[score] = fitted.predict_proba(x.iloc[score])[:, 1]
        scores.append(dict(ap=average_precision_score(y.iloc[score], p[score]),
                           brier=brier_score_loss(y.iloc[score], p[score])))
    return dict(folds=scores, mean_ap=float(np.mean([m['ap'] for m in scores])),
                mean_brier=float(np.mean([m['brier'] for m in scores]))), p


def measure(candidates, x, y, folds):
    results = {}
    for name, model in candidates.items():
        results[name], _ = cross_validate(model, x, y, folds)
        print(f'{name}: CV AP {results[name]["mean_ap"]:.5f}', flush=True)
    return results


def calibrated_predictions(oof, labels, validation):
    # Platt scaling fits a sigmoid to raw log odds, including for probability-only models.
    def log_odds(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p)).reshape(-1, 1)

    platt = LogisticRegression(C=1e6).fit(log_odds(oof), labels)
    isotonic = IsotonicRegression(out_of_bounds='clip').fit(oof, labels)
    transforms = {'none': np.asarray,
                  'platt': lambda p: platt.predict_proba(log_odds(p))[:, 1],
                  'isotonic': isotonic.predict}
    return transforms, {name: transform(validation) for name, transform in transforms.items()}


def run(data, output, seed):
    split, _, parts, y, groups = read_split(data, seed)
    output.mkdir(parents=True, exist_ok=True)
    x, target = parts['train'], y['train']
    folds = grouped_folds(x, target, groups['train'], seed)
    features = feature_candidates(seed)
    imbalance = imbalance_candidates(seed)
    result = dict(seed=seed, raw_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                  splits=split.report, fold_sizes=[len(score) for _, score in folds],
                  dependencies={name: version(name) for name in (
                      'numpy', 'pandas', 'scikit-learn', 'imbalanced-learn',
                      'xgboost-cpu', 'lightgbm', 'catboost')})
    result['features'] = measure(features, x, target, folds)
    result['imbalance'] = measure(imbalance, x, target, folds)
    result['tuning'] = {}
    for family, (model, space) in search_spaces(seed).items():
        grid = list(ParameterGrid(space))
        candidates = [clone(model).set_params(**{f'model__{k}': v for k, v in params.items()})
                      for params in grid]
        family_results = measure({f'{family}_{i}': m for i, m in enumerate(candidates)}, x, target, folds)
        result['tuning'][family] = [
            dict(params=params, **score)
            for params, score in zip(grid, family_results.values())]
        best = max(range(len(candidates)), key=lambda i: result['tuning'][family][i]['mean_ap'])
        result['tuning'][family][best]['selected'] = True
        features[f'tuned_{family}'] = candidates[best]

    comparison = {**features, **{f'imbalance_{k}': v for k, v in imbalance.items() if k != 'original'}}
    fitted = {name: model.fit(x, target) for name, model in comparison.items()}
    predictions = {name: model.predict_proba(parts['validation'])[:, 1]
                   for name, model in fitted.items()}
    result['validation_candidates'] = {
        name: metrics(y['validation'], p) for name, p in predictions.items()}
    name = max(predictions, key=lambda n: result['validation_candidates'][n]['pr_auc'])
    result['selected_candidate'] = name

    # Interpretation uses training correlations/IV and validation permutation scores.
    result['correlations'] = x.assign(target=target).corr(method='spearman').to_dict()
    result['iv'] = fitted['logistic_woe']['woe'].iv_
    result['top_5'] = x.columns[fitted['logistic_top_5']['select'].get_support()].tolist()
    important = permutation_importance(fitted[name], parts['validation'], y['validation'],
                                       scoring='average_precision', n_repeats=3, random_state=seed)
    result['permutation_importance'] = {
        feature: dict(mean_ap_loss=float(mean), std=float(std))
        for feature, mean, std in zip(x.columns, important.importances_mean, important.importances_std)}

    _, oof = cross_validate(comparison[name], x, target, folds)
    transforms, cal = calibrated_predictions(oof, target, predictions[name])
    result['calibration_validation'] = {key: metrics(y['validation'], p) for key, p in cal.items()}
    calibration = min(cal, key=lambda key: result['calibration_validation'][key]['brier'])
    result['selected_calibration'] = calibration
    result['thresholds'] = operating_points(y['validation'], cal[calibration])
    (output / 'selection.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    plot_curves({key: (y['validation'], p, result['calibration_validation'][key])
                 for key, p in cal.items()}, output / 'candidate-calibration-validation.png')

    # The selection snapshot is frozen before asking the candidate for test predictions.
    p = transforms[calibration](fitted[name].predict_proba(parts['test'])[:, 1])
    result['test'] = {key: metrics(y['test'], p, threshold)
                      for key, threshold in result['thresholds'].items()}
    (output / 'experiments.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    plot_curves({name: (y['test'], p, result['test']['cost_3_to_1'])},
                output / 'candidate-test.png')
    print(f'Selected {name} with {calibration} calibration', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/raw/cs-training.csv'))
    parser.add_argument('--output', type=Path, default=Path('reports/model-improvement'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.output, args.seed)
