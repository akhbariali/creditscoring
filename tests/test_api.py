import json
from fastapi.testclient import TestClient
from credit_scoring.api import create_app
from credit_scoring.modeling.training import train
from credit_scoring.preprocessing import FEATURES


def test_api_predictions_validation_and_custom_policy(applicants, tmp_path):
    model, _ = train(applicants)
    path = tmp_path / 'model.joblib'
    model.save(path)
    config = tmp_path / 'policy.json'
    config.write_text(json.dumps({'policy': {'approve_max_pd': 0, 'reject_min_pd': 1},
                                  'score_scale': {'base_score': 700}}))
    payload = json.loads(applicants[list(FEATURES)].iloc[1].to_json())
    # The API intentionally requires integral JSON values for counts and age.
    for key in payload:
        if key not in ['DebtRatio', 'MonthlyIncome', 'RevolvingUtilizationOfUnsecuredLines']:
            payload[key] = int(payload[key])
    with TestClient(create_app(path, config)) as client:
        assert client.get('/health').status_code == 200
        response = client.post('/predict', json=payload)
        assert response.status_code == 200, response.text
        prediction = response.json()
        assert 0 <= prediction['pd'] <= 1
        assert prediction['explanation'] is None
        assert prediction['recommendation'] == 'MANUAL_REVIEW'
        assert prediction['score_scale']['base_score'] == 700
        batch = client.post('/predict/batch', json={'applicants': [payload, payload]})
        assert batch.status_code == 200
        assert batch.json()['predictions'] == [prediction, prediction]
        for invalid in [dict(payload, age=-1), dict(payload, NumberOfDependents=1.5),
                        dict(payload, SeriousDlqin2yrs=1), {k: v for k, v in payload.items() if k != 'age'}]:
            assert client.post('/predict', json=invalid).status_code == 422
        assert client.post('/predict/batch', json={'applicants': []}).status_code == 422
        assert client.post('/predict/batch', json={'applicants': [payload] * 1001}).status_code == 422
        assert client.post('/predict', json=dict(payload, MonthlyIncome=None)).status_code == 200


def test_api_never_predicts_without_trained_model(tmp_path):
    with TestClient(create_app(tmp_path / 'missing.joblib')) as client:
        assert client.get('/health').status_code == 503
        assert 'unavailable' in client.get('/health').text.lower()
        assert client.post('/predict/batch', json={'applicants': [{name: None for name in FEATURES}]}).status_code == 503
