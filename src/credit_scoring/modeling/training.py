"""Credit-risk models with validation comparison and optional train-CV calibration."""
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold

from .. import __version__
from ..features import WOETransformer
from ..preprocessing import FEATURES, TARGET, DatasetPreprocessor, prepare_data, validate_frame
from ..preprocessing.dataset import PREPROCESSING_VERSION
from .evaluation import evaluate, save_evaluation_plot, threshold_analysis

ARTIFACT_VERSION = 1


def dependency_versions(model_family=None) -> dict:
    names = ('scikit-learn', 'numpy', 'pandas', 'joblib')
    if model_family == 'catboost':
        names += ('catboost',)
    return {name: version(name) for name in names}


@dataclass
class TrainedModel:
    estimator: object
    metadata: dict

    def predict_pd(self, frame: pd.DataFrame) -> np.ndarray:
        clean = validate_frame(frame, labeled=False)
        probabilities = self.estimator.predict_proba(clean)[:, 1]
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError('Model returned invalid probabilities.')
        return probabilities

    def base_pipeline(self) -> Pipeline:
        if isinstance(self.estimator, CalibratedClassifierCV):
            return self.estimator.calibrated_classifiers_[0].estimator
        return self.estimator

    def explain(self, frame: pd.DataFrame) -> list[dict | None]:
        """Exact additive contributions to the underlying logistic log odds."""
        base = self.base_pipeline()
        if 'woe' not in base.named_steps:
            return [None] * len(frame)
        values = base['woe'].transform(base['preprocessing'].transform(frame))
        contributions = values.to_numpy() * base['classifier'].coef_[0]
        return [dict(intercept=float(base['classifier'].intercept_[0]),
                     contributions=dict(zip(FEATURES, map(float, row))),
                     underlying_log_odds=float(base['classifier'].intercept_[0] + row.sum()),
                     scale='underlying logistic log odds; before optional PD calibration')
                for row in contributions]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        manifest = {**self.metadata, 'artifact_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        path.with_suffix('.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')


def load_model(path: str | Path) -> TrainedModel:
    """Only load trusted local joblib; a checksum is not an authenticity guarantee."""
    path = Path(path)
    manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if (manifest.get('artifact_version') != ARTIFACT_VERSION or manifest.get('features') != list(FEATURES)
            or manifest.get('preprocessing_version') != PREPROCESSING_VERSION):
        raise ValueError('Unsupported model artifact contract or feature schema.')
    if (manifest.get('dependencies') != dependency_versions(manifest.get('model_family'))
            or manifest.get('python') != list(platform.python_version_tuple()[:2])):
        raise ValueError('Artifact dependency versions differ; recreate its training environment.')
    if manifest.get('artifact_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Model checksum mismatch.')
    model = joblib.load(path)
    if not isinstance(model, TrainedModel) or model.metadata != {k: v for k, v in manifest.items() if k != 'artifact_sha256'}:
        raise ValueError('Artifact and manifest metadata do not match.')
    return model


def train(frame: pd.DataFrame, *, seed: int = 42, calibrate: bool = False,
          model_family: str = 'hist_gradient_boosting', false_negative_cost: float = 3.,
          false_positive_cost: float = 1.) -> tuple[TrainedModel, dict]:
    if model_family not in ('hist_gradient_boosting', 'logistic', 'catboost'):
        raise ValueError('Unknown model family. Choose hist_gradient_boosting, logistic or catboost.')
    data = prepare_data(frame, seed=seed)
    clean = validate_frame(frame)
    train_X = clean.loc[data.X_train.index, list(FEATURES)]
    val_X = clean.loc[data.X_validation.index, list(FEATURES)]
    test_X = clean.loc[data.X_test.index, list(FEATURES)]
    baseline = Pipeline([('preprocessing', DatasetPreprocessor()), ('woe', WOETransformer()),
                         ('classifier', LogisticRegression(max_iter=1000, random_state=seed))])
    forest = Pipeline([('preprocessing', DatasetPreprocessor()),
                       ('classifier', RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                            random_state=seed, n_jobs=1))])
    boosted = Pipeline([('preprocessing', DatasetPreprocessor(tree_features=True)),
                        ('classifier', HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                                      learning_rate=.05, l2_regularization=5.,
                                                                      early_stopping=False, random_state=seed))])
    models = dict(logistic=baseline, random_forest=forest, hist_gradient_boosting=boosted)
    if model_family == 'catboost':
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ValueError('Install the CatBoost extra with pip install -e ".[catboost]".') from exc
        models['catboost'] = Pipeline([
            ('preprocessing', DatasetPreprocessor(tree_features=True)),
            ('classifier', CatBoostClassifier(iterations=250, depth=6, learning_rate=.05,
                                              l2_leaf_reg=5, thread_count=3, verbose=False,
                                              allow_writing_files=False, random_seed=seed)),
        ])
    validation = {}
    for name, pipeline in models.items():
        pipeline.fit(train_X, data.y_train)
        validation[name] = evaluate(data.y_validation, pipeline.predict_proba(val_X)[:, 1])
    estimator, calibrated = models[model_family], False
    if calibrate:
        if data.y_train.value_counts().min() < 3:
            raise ValueError('Three-fold calibration needs at least three training rows in each class.')
        groups = pd.util.hash_pandas_object(train_X, index=False)
        if data.y_train.groupby(groups).max().value_counts().min() < 3:
            raise ValueError('Calibration needs at least three profile groups in each stratum.')
        folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                     .split(train_X, data.y_train, groups))
        candidate = CalibratedClassifierCV(estimator=estimator, method='sigmoid', cv=folds, ensemble=False)
        candidate.fit(train_X, data.y_train)
        calibrated_name = f'calibrated_{model_family}'
        validation[calibrated_name] = evaluate(data.y_validation, candidate.predict_proba(val_X)[:, 1])
        if validation[calibrated_name]['brier'] < validation[model_family]['brier']:
            estimator, calibrated = candidate, True
    validation_pd = estimator.predict_proba(val_X)[:, 1]
    threshold_report = threshold_analysis(data.y_validation, validation_pd,
                                          false_negative_cost=false_negative_cost,
                                          false_positive_cost=false_positive_cost)
    selected_validation = evaluate(data.y_validation, validation_pd, threshold_report['selected_threshold'])
    digest = hashlib.sha256(clean.to_csv(index=False).encode()).hexdigest()
    run_config = dict(training_version=__version__, dependencies=dependency_versions(model_family),
                      dataset_sha256=digest, seed=seed, calibration_requested=calibrate, model_family=model_family,
                      false_negative_cost=false_negative_cost, false_positive_cost=false_positive_cost)
    if model_family == 'hist_gradient_boosting':
        run_config['model_revision'] = 2
    model_version = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()[:16]
    metadata = dict(artifact_version=ARTIFACT_VERSION, model_version=model_version,
                    preprocessing_version=PREPROCESSING_VERSION, features=list(FEATURES),
                    python=list(platform.python_version_tuple()[:2]),
                    calibrated=calibrated, target=TARGET, horizon_years=2, **run_config)
    model = TrainedModel(estimator, metadata)
    report = dict(metadata=metadata, data_quality=data.report, validation=validation,
                  selected_validation=selected_validation,
                  deployment_choice=f'Serving family: {model_family}.',
                  calibration_rule='Optional training-only three-fold grouped sigmoid calibration; retain only if validation Brier improves.',
                  thresholds=threshold_report, iv=baseline['woe'].iv_, bins=baseline['woe'].report_,
                  test=evaluate(data.y_test, model.predict_pd(test_X), threshold_report['selected_threshold']))
    return model, report


def train_to_directory(frame: pd.DataFrame, output: str | Path, **kwargs) -> tuple[TrainedModel, dict]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model, report = train(frame, **kwargs)
    model.save(output / 'model.joblib')
    model.base_pipeline()['preprocessing'].save(output / 'preprocessing.joblib')
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    split = prepare_data(frame, seed=kwargs.get('seed', 42))
    test_X = validate_frame(frame).loc[split.X_test.index, list(FEATURES)]
    save_evaluation_plot(split.y_test, model.predict_pd(test_X), output / 'evaluation.png')
    # Store indices for reproducibility, not applicant feature values.
    (output / 'splits.json').write_text(json.dumps({
        'train': split.X_train.index.tolist(), 'validation': split.X_validation.index.tolist(),
        'test': split.X_test.index.tolist()}, indent=2), encoding='utf-8')
    return model, report
