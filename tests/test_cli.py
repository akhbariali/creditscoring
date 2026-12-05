import json
import subprocess
import sys

from credit_scoring.preprocessing import TARGET


def test_cli_end_to_end(applicants, tmp_path):
    source = tmp_path / 'training.csv'
    applicants.to_csv(source, index=False)
    unlabeled = tmp_path / 'unlabeled.csv'
    applicants.drop(columns=TARGET).to_csv(unlabeled, index=False)
    database = tmp_path / 'test.db'
    output = tmp_path / 'run'

    def run(*args, expected=0):
        result = subprocess.run([sys.executable, '-m', 'credit_scoring.cli', *map(str, args)],
                                capture_output=True, text=True)
        assert result.returncode == expected, result.stderr
        return result.stdout

    run('init-db', '--db', database)
    run('ingest', '--source', 'csv', '--path', source, '--db', database)
    run('curate', '--path', source, '--db', database, '--dataset', 'fixture')
    assert json.loads(run('analyze', '--db', database))[0]['default_rate'] == .25
    run('preprocess', '--path', source, '--output', tmp_path / 'splits')
    run('train', '--path', source, '--output', output)
    predictions = tmp_path / 'predictions.json'
    run('predict', '--path', unlabeled, '--model', output / 'model.joblib',
        '--output', predictions, '--db', database, '--dataset', 'fixture')
    assert len(json.loads(predictions.read_text())) == len(applicants)
    assert len(json.loads(run('analyze', '--db', database, '--view', 'prediction_risk_rank'))) == len(applicants)
    run('predict', '--path', source, '--model', output / 'model.joblib', expected=2)
