import sqlite3
import pytest
from credit_scoring.preprocessing import prepare_data
from credit_scoring.storage.analytics import analyze, save_applicants, save_features, save_predictions


def test_analytics_and_versioned_storage(applicants, tmp_path):
    db = tmp_path / 'analytics.db'
    assert save_applicants(db, applicants, dataset='synthetic') == 200
    assert save_applicants(db, applicants, dataset='synthetic') == 200
    overall = analyze(db, 'overall_default_rate')[0]
    assert overall['labeled_count'] == 200
    assert overall['default_rate'] == .25
    bands = analyze(db, 'default_rate_by_band')
    assert sum(row['labeled_count'] for row in bands) == 200
    assert len(analyze(db, 'segment_default_rate')) == 2
    data = prepare_data(applicants)
    save_features(db, data.X_train, dataset='synthetic', version='1')
    save_predictions(db, [dict(applicant_key='synthetic:0', model_version='test',
                               pd=.2, score=600., recommendation='MANUAL_REVIEW')])
    assert analyze(db, 'prediction_risk_rank')[0]['risk_decile'] == 1
    with pytest.raises(sqlite3.IntegrityError):
        save_predictions(db, [dict(applicant_key='unknown', model_version='test',
                                   pd=.2, score=600., recommendation='APPROVE')])
    with pytest.raises(ValueError):
        analyze(db, 'curated_applicants; DROP TABLE curated_applicants')
