"""Frozen-reference population stability and descriptive risk segmentation."""
from dataclasses import asdict
import math

import numpy as np
import pandas as pd

from .scorecard import DecisionPolicy, ScoreScale

ARTIFACT_VERSION = 1
RESERVED = {'target', 'SeriousDlqin2yrs', 'outcome_status', 'loan_status', 'model_version', 'schema_version'}


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string.')


def _missing(series):
    return series.isna() | series.map(lambda value: isinstance(value, str) and not value.strip())


def _numeric(series):
    if series.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError('Numeric monitoring values cannot be booleans.')
    try:
        values = pd.to_numeric(series.mask(_missing(series)), errors='raise').to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as exc:
        raise ValueError('Numeric monitoring values must be finite numbers or missing.') from exc
    if np.isinf(values).any():
        raise ValueError('Numeric monitoring values must be finite or missing.')
    return values


def _categories(series):
    missing = _missing(series)
    if any(not isinstance(value, str) for value in series[~missing]):
        raise ValueError('Categorical monitoring values must be strings or missing.')
    return series[~missing], int(missing.sum())


def _counts(series, definition):
    if definition['kind'] == 'numeric':
        values = _numeric(series)
        present = values[~np.isnan(values)]
        if definition['minimum'] is None:
            return [len(present), int(np.isnan(values).sum())]
        lower, upper = definition['minimum'], definition['maximum']
        inside = present[(present >= lower) & (present <= upper)]
        counts = np.bincount(np.searchsorted(definition['cuts'], inside, side='right'),
                             minlength=len(definition['cuts']) + 1).tolist()
        return [int((present < lower).sum()), *counts, int((present > upper).sum()), int(np.isnan(values).sum())]
    values, missing = _categories(series)
    counts = values.value_counts()
    known = definition['categories']
    return [*[int(counts.get(value, 0)) for value in known], int((~values.isin(known)).sum()), missing]


def _population(frame, names, schema_version, model_version):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError('A nonempty monitoring population with unique columns is required.')
    if not set(names) <= set(frame.columns):
        raise ValueError('Monitoring population is missing contracted feature columns.')
    if 'schema_version' in frame and not frame['schema_version'].eq(schema_version).fillna(False).all():
        raise ValueError('Row schema versions do not match the monitoring contract.')
    if model_version is not None and 'model_version' in frame:
        if not frame['model_version'].eq(model_version).fillna(False).all():
            raise ValueError('Row model versions do not match the monitoring contract.')


def fit_reference(frame: pd.DataFrame, *, numeric=(), categorical=(), schema_version: str,
                  prediction_column=None, model_version=None, bins=10, epsilon=1e-6,
                  policy=None, scale=None) -> dict:
    """Fit bins on the approved reference only; retain aggregate counts, not rows."""
    _text(schema_version, 'schema_version')
    if type(bins) is not int or not 1 <= bins <= 100:
        raise ValueError('bins must be an integer from 1 to 100.')
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError('epsilon must be finite and strictly between zero and one.')
    numeric, categorical = list(numeric), list(categorical)
    if prediction_column is not None:
        _text(prediction_column, 'prediction_column')
        _text(model_version, 'model_version for supplied predictions')
        if prediction_column not in numeric:
            numeric.append(prediction_column)
    elif model_version is not None:
        _text(model_version, 'model_version')
    names = numeric + categorical
    if not names or len(names) != len(set(names)):
        raise ValueError('Specify unique numeric/categorical feature names.')
    for name in names:
        _text(name, 'feature name')
    if set(names) & RESERVED:
        raise ValueError('Outcome and model-identity fields cannot be monitoring features.')
    _population(frame, names, schema_version, model_version)
    definitions = {}
    for name in numeric:
        values = _numeric(frame[name])
        present = values[~np.isnan(values)]
        lower, upper = (float(present.min()), float(present.max())) if len(present) else (None, None)
        cuts = np.unique(np.quantile(present, np.linspace(0, 1, bins + 1)[1:-1], method='linear')) if len(present) else []
        cuts = [float(value) for value in cuts if lower < value < upper]
        definition = dict(kind='numeric', minimum=lower, maximum=upper, cuts=cuts)
        definition['bin_names'] = (['present', 'missing'] if lower is None else
                                   ['below_reference_min', *[f'reference_bin_{i + 1}' for i in range(len(cuts) + 1)],
                                    'above_reference_max', 'missing'])
        definition['reference_counts'] = _counts(frame[name], definition)
        definitions[name] = definition
    for name in categorical:
        values, _ = _categories(frame[name])
        categories = sorted(values.unique().tolist())
        if len(categories) > 100:
            raise ValueError('Categorical reference exceeds 100 levels; review feature identity/cardinality.')
        definition = dict(kind='categorical', categories=categories,
                          bin_names=[*[f'category_{i + 1}' for i in range(len(categories))], 'unseen', 'missing'])
        definition['reference_counts'] = _counts(frame[name], definition)
        definitions[name] = definition
    if prediction_column is not None:
        _prediction_values(frame[prediction_column])
    profile = dict(artifact_version=ARTIFACT_VERSION, schema_version=schema_version,
                   model_version=model_version, reference_rows=len(frame), epsilon=float(epsilon),
                   features=definitions, prediction_column=prediction_column,
                   policy=asdict(policy or DecisionPolicy()), score_scale=asdict(scale or ScoreScale()))
    validate_reference(profile)
    return profile


def validate_reference(profile):
    """Reject corrupt counts/bins before using a saved monitoring contract."""
    try:
        if type(profile['artifact_version']) is not int or profile['artifact_version'] != ARTIFACT_VERSION:
            raise ValueError('Unsupported monitoring artifact version.')
        _text(profile['schema_version'], 'schema_version')
        n, epsilon = profile['reference_rows'], profile['epsilon']
        if type(n) is not int or n <= 0 or type(epsilon) not in (int, float) or not math.isfinite(epsilon) or not 0 < epsilon < 1:
            raise ValueError('Invalid reference row count or smoothing.')
        features = profile['features']
        if not isinstance(features, dict) or not features or set(features) & RESERVED:
            raise ValueError('Invalid monitoring feature registry.')
        for name, spec in features.items():
            _text(name, 'feature name')
            if spec['kind'] == 'numeric':
                low, high, cuts = spec['minimum'], spec['maximum'], spec['cuts']
                if low is None and high is None and cuts == []:
                    expected = ['present', 'missing']
                else:
                    if (type(low) not in (int, float) or type(high) not in (int, float)
                            or not math.isfinite(low) or not math.isfinite(high) or low > high
                            or not isinstance(cuts, list) or len(cuts) > 99
                            or any(type(cut) not in (int, float) or not math.isfinite(cut) or not low < cut < high for cut in cuts)
                            or cuts != sorted(set(cuts))):
                        raise ValueError('Invalid frozen numeric boundaries.')
                    expected = ['below_reference_min', *[f'reference_bin_{i + 1}' for i in range(len(cuts) + 1)],
                                'above_reference_max', 'missing']
            elif spec['kind'] == 'categorical':
                categories = spec['categories']
                if (not isinstance(categories, list) or len(categories) > 100
                        or any(not isinstance(value, str) or not value.strip() for value in categories)
                        or len(categories) != len(set(categories))):
                    raise ValueError('Invalid frozen categories.')
                expected = [*[f'category_{i + 1}' for i in range(len(categories))], 'unseen', 'missing']
            else:
                raise ValueError('Unknown monitoring feature kind.')
            counts = spec['reference_counts']
            if (spec['bin_names'] != expected or not isinstance(counts, list) or len(counts) != len(expected)
                    or any(type(value) is not int or value < 0 for value in counts) or sum(counts) != n):
                raise ValueError('Frozen reference bin counts do not reconcile.')
            if spec['kind'] == 'numeric':
                impossible = counts[0] != 0 if spec['minimum'] is None else counts[0] != 0 or counts[-2] != 0
            else:
                impossible = counts[-2] != 0
            if impossible:
                raise ValueError('Reference counts cannot contain unseen/out-of-range reference values.')
        prediction = profile['prediction_column']
        if profile['model_version'] is not None:
            _text(profile['model_version'], 'model_version')
        if prediction is not None:
            _text(profile['model_version'], 'model_version')
            if features[prediction]['kind'] != 'numeric':
                raise ValueError('Prediction feature must be numeric.')
            spec = features[prediction]
            if spec['minimum'] is not None and not 0 <= spec['minimum'] <= spec['maximum'] <= 1:
                raise ValueError('Frozen PD boundaries must be between zero and one.')
        DecisionPolicy(**profile['policy'])
        ScoreScale(**profile['score_scale'])
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed monitoring reference contract.') from exc


def _prediction_values(series):
    values = _numeric(series)
    present = values[~np.isnan(values)]
    if ((present < 0) | (present > 1)).any():
        raise ValueError('Supplied PDs must be between zero and one.')
    return values, present


def risk_segments(series, policy: DecisionPolicy, scale: ScoreScale):
    values, present = _prediction_values(series)
    bands = policy.risk_bands(present)
    scores = scale.score(present)
    segments = []
    for name in ('LOW', 'MEDIUM', 'HIGH'):
        selected = bands == name
        count = int(selected.sum())
        segments.append(dict(risk_band=name, rows=count,
                             share_of_scored=count / len(present) if len(present) else None,
                             mean_pd=float(present[selected].mean()) if count else None,
                             sum_pd=float(present[selected].sum()),
                             mean_score=float(scores[selected].mean()) if count else None))
    return dict(scored_rows=len(present), missing_pd=int(np.isnan(values).sum()),
                mean_pd=float(present.mean()) if len(present) else None,
                sum_pd=float(present.sum()), segments=segments)


def compare_population(frame: pd.DataFrame, profile: dict, *, schema_version: str, model_version=None) -> dict:
    """Use frozen bins; PSI is descriptive distribution shift, not a significance test."""
    validate_reference(profile)
    if schema_version != profile['schema_version'] or model_version != profile['model_version']:
        raise ValueError('Population schema/model version differs from the frozen reference.')
    _population(frame, profile['features'], schema_version, model_version)
    results = {}
    for name, spec in profile['features'].items():
        counts = _counts(frame[name], spec)
        reference = np.asarray(spec['reference_counts'], dtype=float) / profile['reference_rows']
        current = np.asarray(counts, dtype=float) / len(frame)
        smooth_reference = np.maximum(reference, profile['epsilon'])
        smooth_current = np.maximum(current, profile['epsilon'])
        smooth_reference /= smooth_reference.sum()
        smooth_current /= smooth_current.sum()
        contributions = (smooth_current - smooth_reference) * np.log(smooth_current / smooth_reference)
        results[name] = dict(psi=float(contributions.sum()), current_counts=counts,
                            current_proportions=current.tolist(), reference_proportions=reference.tolist(),
                            smoothed_current_proportions=smooth_current.tolist(),
                            smoothed_reference_proportions=smooth_reference.tolist(),
                            contributions=contributions.tolist(),
                            reference_missing_rate=float(reference[-1]), current_missing_rate=float(current[-1]))
    segments = None
    if profile['prediction_column'] is not None:
        segments = risk_segments(frame[profile['prediction_column']], DecisionPolicy(**profile['policy']),
                                 ScoreScale(**profile['score_scale']))
    return dict(artifact_version=ARTIFACT_VERSION, schema_version=schema_version, model_version=model_version,
                reference_rows=profile['reference_rows'], current_rows=len(frame), epsilon=profile['epsilon'], features=results,
                risk_summary=segments, policy=dict(profile['policy']), score_scale=dict(profile['score_scale']),
                interpretation='Descriptive population shift only; no automatic alert, retraining or predictive-performance claim.')
