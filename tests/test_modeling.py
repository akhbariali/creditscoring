import json
import numpy as np
import pytest
from credit_scoring.modeling.evaluation import evaluate, threshold_analysis
from credit_scoring.modeling.training import load_model, train, train_to_directory
from credit_scoring.preprocessing import FEATURES


def test_known_metrics_and_cost_threshold():
    metrics = evaluate([0, 0, 1, 1], [.1, .2, .8, .9])
    assert metrics['roc_auc'] == metrics['pr_auc'] == metrics['ks'] == 1
    assert metrics['confusion_matrix'] == [[2, 0], [0, 2]]
    assert metrics['brier'] == pytest.approx(.025)
    result = threshold_analysis([0, 1, 0, 1], [.1, .2, .3, .8], false_negative_cost=10)
    assert result['selected_threshold'] == .2
    with pytest.raises(ValueError):
        evaluate([0, 1], [0, float('nan')])


def test_training_artifact_explanation_and_manifest(applicants, tmp_path):
    model, report = train_to_directory(applicants, tmp_path, model_family='logistic')
    assert set(report['validation']) == {'logistic', 'random_forest', 'hist_gradient_boosting'}
    assert report['test']['rows'] == 40
    assert (tmp_path / 'evaluation.png').stat().st_size > 0
    loaded = load_model(tmp_path / 'model.joblib')
    X = applicants[list(FEATURES)].iloc[:3]
    assert np.allclose(model.predict_pd(X), loaded.predict_pd(X))
    explanation = loaded.explain(X)[0]
    logit = explanation['intercept'] + sum(explanation['contributions'].values())
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(loaded.predict_pd(X)[0])
    manifest_path = tmp_path / 'model.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['features'] = ['wrong']
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='contract'):
        load_model(tmp_path / 'model.joblib')


def test_calibration_and_reproducibility(applicants):
    first, report = train(applicants, calibrate=True, model_family='logistic')
    second, again = train(applicants, calibrate=True, model_family='logistic')
    assert 'calibrated_logistic' in report['validation']
    assert report['test'] == again['test']
    X = applicants[list(FEATURES)].iloc[:2]
    base = first.base_pipeline()
    explanation = first.explain(X)[0]
    assert explanation['underlying_log_odds'] == pytest.approx(base.decision_function(X)[0])
    assert np.array_equal(first.predict_pd(X), second.predict_pd(X))


def test_all_missing_feature_reports_and_artifact_integrity(applicants, tmp_path):
    applicants['MonthlyIncome'] = np.nan
    model, report = train_to_directory(applicants, tmp_path)
    assert model.metadata['model_family'] == 'hist_gradient_boosting'
    assert report['selected_validation']['threshold'] == report['test']['threshold']
    assert report['data_quality']['all']['quantiles']['MonthlyIncome']['0.5'] is None
    path = tmp_path / 'model.joblib'
    manifest_path = tmp_path / 'model.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['dependencies']['scikit-learn'] = 'incompatible'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='dependency versions'):
        load_model(path)
    model.save(path)
    path.write_bytes(path.read_bytes() + b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_model(path)


def test_calibration_keeps_duplicate_profiles_together(applicants, monkeypatch):
    import pandas as pd
    import credit_scoring.modeling.training as training
    from credit_scoring.preprocessing import prepare_data, validate_frame
    repeated = pd.concat([applicants, applicants.iloc[:20]], ignore_index=True)
    observed_folds = []
    original = training.CalibratedClassifierCV

    def capture_folds(*args, **kwargs):
        observed_folds.extend(kwargs['cv'])
        return original(*args, **kwargs)

    monkeypatch.setattr(training, 'CalibratedClassifierCV', capture_folds)
    training.train(repeated, calibrate=True)
    split = prepare_data(repeated)
    X = validate_frame(repeated).loc[split.X_train.index, list(FEATURES)]
    groups = pd.util.hash_pandas_object(X, index=False)
    assert len(observed_folds) == 3
    for fitting, heldout in observed_folds:
        assert set(groups.iloc[fitting]).isdisjoint(groups.iloc[heldout])
