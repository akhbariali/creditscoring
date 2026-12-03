"""Synthetic checks for descriptive drift; no real-data model-quality claims."""
from copy import deepcopy
import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from credit_scoring.monitoring import fit_reference, compare_population


def fit(frame, **kwargs):
    return fit_reference(frame, schema_version='synthetic-features-v1', **kwargs)


def compare(frame, profile, **kwargs):
    return compare_population(frame, profile, schema_version='synthetic-features-v1', **kwargs)


def test_psi_matches_known_distribution_and_reconciles_every_bin():
    profile = fit(pd.DataFrame({'value': [0, 0, 1, 1]}), numeric=['value'], bins=2)
    result = compare(pd.DataFrame({'value': [0, 1, 1, 1]}), profile)['features']['value']
    expected = math.log(3) / 4 / (1 + 3e-6)
    assert result['psi'] == pytest.approx(expected)
    assert sum(result['current_counts']) == 4
    assert sum(result['smoothed_current_proportions']) == pytest.approx(1)
    assert sum(result['contributions']) == pytest.approx(result['psi'])


def test_identical_distributions_with_different_sample_sizes_have_zero_psi():
    frame = pd.DataFrame({'value': [0., 0., 2., np.nan], 'category': ['A', 'B', 'B', None]})
    profile = fit(frame, numeric=['value'], categorical=['category'])
    before = json.dumps(profile, sort_keys=True)
    for result in compare(pd.concat([frame] * 5, ignore_index=True), profile)['features'].values():
        assert result['psi'] == pytest.approx(0, abs=1e-15)
    assert json.dumps(profile, sort_keys=True) == before


def test_numeric_boundaries_overflow_and_missingness_use_frozen_reference_bins():
    profile = fit(pd.DataFrame({'value': [0, 1, 2, 3]}), numeric=['value'], bins=2)
    result = compare(pd.DataFrame({'value': [-1, 0, 1.5, 3, 4, None]}), profile)['features']['value']
    assert profile['features']['value']['cuts'] == [1.5]
    assert result['current_counts'] == [1, 1, 2, 1, 1]
    assert result['reference_missing_rate'] == 0
    assert result['current_missing_rate'] == pytest.approx(1 / 6)


def test_constant_and_all_missing_references_detect_previously_unobserved_values():
    frame = pd.DataFrame({'constant': [5, 5], 'missing': [None, None]})
    profile = fit(frame, numeric=['constant', 'missing'])
    result = compare(pd.DataFrame({'constant': [6, 6], 'missing': [7, None]}), profile)['features']
    assert result['constant']['current_counts'] == [0, 0, 2, 0]
    assert result['missing']['current_counts'] == [1, 1]
    assert all(value['psi'] > 0 and math.isfinite(value['psi']) for value in result.values())


def test_unseen_categories_and_literal_missing_names_remain_distinct():
    profile = fit(pd.DataFrame({'kind': ['A', '__MISSING__', None]}), categorical=['kind'])
    result = compare(pd.DataFrame({'kind': ['__MISSING__', 'PRIVATE_NEW_CATEGORY', None]}), profile)
    assert result['features']['kind']['current_counts'] == [0, 1, 1, 1]
    assert 'PRIVATE_NEW_CATEGORY' not in json.dumps(result)


def test_pd_risk_segments_reuse_existing_policy_and_score_scale():
    frame = pd.DataFrame({'pd': [0, .1, .2, .3, 1, None], 'model_version': ['synthetic-model'] * 6})
    profile = fit(frame, prediction_column='pd', model_version='synthetic-model')
    result = compare(frame, profile, model_version='synthetic-model')
    risk = result['risk_summary']
    assert risk['scored_rows'] == 5 and risk['missing_pd'] == 1
    assert risk['mean_pd'] == pytest.approx(.32)
    assert [row['rows'] for row in risk['segments']] == [2, 1, 2]
    assert sum(row['share_of_scored'] for row in risk['segments']) == pytest.approx(1)
    assert sum(row['sum_pd'] for row in risk['segments']) == pytest.approx(risk['sum_pd'])
    missing = compare(pd.DataFrame({'pd': [None]}), profile, model_version='synthetic-model')['risk_summary']
    assert missing['mean_pd'] is None and missing['missing_pd'] == 1
    assert all(row['mean_pd'] is None and row['share_of_scored'] is None for row in missing['segments'])


@pytest.mark.parametrize('bad', [True, float('inf'), -float('inf'), 'PRIVATE_INVALID_NUMBER'])
def test_invalid_numeric_data_is_rejected_without_raw_values_in_error(bad):
    with pytest.raises(ValueError) as caught:
        fit(pd.DataFrame({'value': [bad]}), numeric=['value'])
    assert 'PRIVATE_INVALID_NUMBER' not in str(caught.value)


@pytest.mark.parametrize('bad', [-.01, 1.01, True])
def test_invalid_predictions_and_missing_model_identity_are_rejected(bad):
    with pytest.raises(ValueError):
        fit(pd.DataFrame({'pd': [bad]}), prediction_column='pd', model_version='test')
    with pytest.raises(ValueError, match='model_version'):
        fit(pd.DataFrame({'pd': [.2]}), prediction_column='pd')


def test_schema_model_and_row_versions_cannot_silently_change():
    profile = fit(pd.DataFrame({'pd': [.2]}), prediction_column='pd', model_version='one')
    with pytest.raises(ValueError, match='differs'):
        compare(pd.DataFrame({'pd': [.2]}), profile, model_version='two')
    with pytest.raises(ValueError, match='differs'):
        compare_population(pd.DataFrame({'pd': [.2]}), profile, schema_version='different', model_version='one')
    with pytest.raises(ValueError, match='Row schema'):
        compare(pd.DataFrame({'pd': [.2], 'schema_version': ['different']}), profile, model_version='one')
    with pytest.raises(ValueError, match='Row model'):
        compare(pd.DataFrame({'pd': [.2], 'model_version': ['two']}), profile, model_version='one')
    for column, version in [('model_version', 'one'), ('schema_version', 'synthetic-features-v1')]:
        frame = pd.DataFrame({'pd': [.2, .3], column: pd.Series([version, pd.NA], dtype='string')})
        with pytest.raises(ValueError, match='Row'):
            compare(frame, profile, model_version='one')


def test_corrupt_profile_counts_and_boundaries_fail_before_comparison():
    profile = fit(pd.DataFrame({'value': [0, 1, 2, 3]}), numeric=['value'], bins=2)
    corruptions = [dict(reference_counts=[0, 2, 1, 0, 0]), dict(cuts=[2, 1]),
                   dict(reference_counts=[1, 1, 2, 0, 0]), dict(kind='unknown'),
                   dict(minimum=float('nan'))]
    for update in corruptions:
        damaged = deepcopy(profile)
        damaged['features']['value'].update(update)
        with pytest.raises(ValueError):
            compare(pd.DataFrame({'value': [0]}), damaged)
    with pytest.raises(ValueError):
        compare(pd.DataFrame({'value': [0]}), {'artifact_version': True})


def test_empty_populations_duplicate_features_and_high_cardinality_are_rejected():
    with pytest.raises(ValueError):
        fit(pd.DataFrame({'value': []}), numeric=['value'])
    with pytest.raises(ValueError):
        fit(pd.DataFrame({'value': [1]}), numeric=['value'], categorical=['value'])
    with pytest.raises(ValueError):
        fit(pd.DataFrame({'kind': [str(i) for i in range(101)]}), categorical=['kind'])
    with pytest.raises(ValueError):
        fit(pd.DataFrame({'target': [0, 1]}), numeric=['target'])


def test_cli_freezes_reference_and_writes_aggregate_report_without_overwriting(tmp_path):
    reference, current = tmp_path / 'reference.csv', tmp_path / 'current.csv'
    reference.write_text('value,kind,pd,model_version\n1,A,0.1,synthetic-v1\n2,B,0.3,synthetic-v1\n')
    current.write_text('value,kind,pd,model_version\n3,C,0.5,synthetic-v1\n,,0.2,synthetic-v1\n')
    profile, report = tmp_path / 'profile.json', tmp_path / 'report.json'

    def run(*args):
        return subprocess.run([sys.executable, '-m', 'credit_scoring.cli', *map(str, args)],
                              capture_output=True, text=True)

    args = ['monitor-fit', '--path', reference, '--numeric', 'value', '--categorical', 'kind',
            '--prediction-column', 'pd', '--schema-version', 'test-v1', '--model-version', 'synthetic-v1', '--output', profile]
    assert run(*args).returncode == 0
    frozen = profile.read_bytes()
    result = run('monitor', '--path', current, '--profile', profile, '--schema-version', 'test-v1',
                 '--model-version', 'synthetic-v1', '--output', report)
    assert result.returncode == 0, result.stderr
    saved = json.loads(report.read_text())
    assert saved['current_rows'] == 2 and saved['features']['kind']['current_counts'][-2:] == [1, 1]
    assert 'C' not in saved['features']['kind']
    assert saved['profile_sha256'] and saved['current_sha256']
    assert profile.read_bytes() == frozen
    assert run(*args).returncode == 2
    assert profile.read_bytes() == frozen
