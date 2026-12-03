"""Synthetic histories verify chronology; they are not credit-model evidence."""
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from credit_scoring.temporal import (DatasetContract, FeatureObservation, FeatureSpec,
                                     LabeledApplication, ObservationIndex, build_temporal_dataset)
from credit_scoring.temporal_export import checksum, export_temporal_dataset, json_text


def date(year, month=1, day=1):
    return datetime(year, month, day, tzinfo=timezone.utc)


SPEC = FeatureSpec('income', 'synthetic-bureau', 'income-v1', 'raw-v1')
CONTRACT = DatasetContract((SPEC,), 'synthetic-default-24m-v1', 24, 30,
                           ((date(2018), date(2020)), (date(2022), date(2023)),
                            (date(2025), date(2026))), date(2027, 2, 2))


def application(key='train', borrower='one', year=2019):
    return LabeledApplication(key, borrower, date(year), date(year), date(year + 2),
                              date(year + 2, 2), 0, CONTRACT.target_definition_version,
                              'synthetic-outcomes-v1', date(year + 2, 2))


def observation(borrower='one', **updates):
    values = dict(borrower_id=borrower, feature_name=SPEC.name, feature_source=SPEC.source,
                  source_record_id='original', source_record_version='v1',
                  feature_definition_version=SPEC.definition_version,
                  transformation_version=SPEC.transformation_version,
                  feature_observation_timestamp=date(2018, 12, 1),
                  feature_availability_timestamp=date(2018, 12, 2), feature_value=5000.)
    return FeatureObservation(**{**values, **updates})


def test_as_of_excludes_late_backfilled_and_exact_cutoff_versions():
    app = application()
    original = observation()
    correction = replace(original, source_record_version='v2', feature_value=9000.,
                         feature_availability_timestamp=app.application_timestamp)
    backfill = observation(source_record_id='backfill', feature_observation_timestamp=date(2018, 12, 30),
                           feature_availability_timestamp=date(2019, 2), feature_value=0.)
    index = ObservationIndex([backfill, correction, original], (SPEC,))
    snapshot, error = index.snapshot(app, (SPEC,))
    assert error is None and snapshot['income'] == original
    later = replace(app, application_timestamp=date(2019, 1, 2),
                    target_observation_window_start=date(2019, 1, 2))
    assert index.snapshot(later, (SPEC,))[0]['income'] == correction
    offset = timezone(timedelta(hours=-6))
    assert index.snapshot(replace(app, application_timestamp=app.application_timestamp.astimezone(offset)),
                          (SPEC,))[0]['income'] == original


def test_correction_suppresses_old_version_even_when_observation_date_changes():
    original = observation(feature_observation_timestamp=date(2018, 12, 30),
                           feature_availability_timestamp=date(2018, 12, 31))
    correction = replace(original, source_record_version='v2', feature_value=10.,
                         feature_observation_timestamp=date(2018, 12, 1),
                         feature_availability_timestamp=date(2019, 1, 2))
    other = observation(source_record_id='other', feature_observation_timestamp=date(2018, 12, 15),
                        feature_availability_timestamp=date(2018, 12, 16), feature_value=100.)
    app = replace(application(), application_timestamp=date(2019, 1, 3),
                  target_observation_window_start=date(2019, 1, 3))
    for rows in ([original, correction, other], [other, correction, original]):
        assert ObservationIndex(rows, (SPEC,)).snapshot(app, (SPEC,))[0]['income'] == other


def test_versions_unknown_clocks_and_explicit_nulls_are_distinct():
    for field in ('feature_definition_version', 'transformation_version'):
        changed = replace(observation(), source_record_version='v2',
                          feature_availability_timestamp=date(2018, 12, 3), **{field: 'v2'})
        index = ObservationIndex([observation(), changed], (SPEC,))
        assert index.snapshot(application(), (SPEC,)) == (None, 'missing_feature:income')
    unknown = observation(feature_availability_timestamp=None)
    index = ObservationIndex([unknown], (SPEC,))
    assert index.counts['unknown_timestamps'] == 1
    assert index.snapshot(application(), (SPEC,))[1] == 'unknown_availability:income'
    explicit_null = observation(feature_value=None)
    assert ObservationIndex([explicit_null], (SPEC,)).snapshot(application(), (SPEC,))[0]['income'].feature_value is None


def test_duplicate_versions_and_ambiguous_source_order_fail_closed():
    row = observation()
    for rows in ([row, row], [row, replace(row, source_record_version='v2')]):
        with pytest.raises(ValueError):
            ObservationIndex(rows, (SPEC,))
    tied = replace(row, source_record_id='different')
    assert ObservationIndex([row, tied], (SPEC,)).snapshot(application(), (SPEC,)) == (None, 'ambiguous_feature:income')
    wrong_source = replace(row, feature_source='unapproved')
    assert ObservationIndex([wrong_source], (SPEC,)).snapshot(application(), (SPEC,))[1] == 'missing_feature:income'


def test_chronological_cohorts_enforce_label_availability_and_borrower_isolation():
    train, validation, test = application(), application('validation', 'two', 2022), application('test', 'three', 2025)
    repeated = application('repeat', 'one', 2022)
    immature = replace(application('immature', 'four'), target_maturity_timestamp=date(2022, 2),
                       target_available_at=date(2022, 2), target=1)
    late_label = replace(application('late-label', 'five'), target_available_at=date(2022, 1, 2))
    edge = replace(application('boundary', 'six'), target_available_at=date(2022),
                   target_maturity_timestamp=date(2022))
    outside = application('outside', 'seven', 2020)
    rows = [test, repeated, outside, immature, validation, late_label, train, edge]
    result = build_temporal_dataset(rows, [observation(borrower) for borrower in ('one', 'two', 'three', 'six')], CONTRACT)
    ids = {key: [row['application']['application_id'] for row in values] for key, values in result['partitions'].items()}
    assert ids == {'train': ['boundary', 'train'], 'validation': ['validation'], 'test': ['test']}
    assert result['excluded'] == {'repeat': 'borrower_in_earlier_partition',
                                  'immature': 'target_not_mature_by_deadline',
                                  'late-label': 'target_not_available_by_deadline',
                                  'outside': 'outside_partition_windows'}
    assert result == build_temporal_dataset(list(reversed(rows)), [observation(b) for b in ('one', 'two', 'three', 'six')], CONTRACT)


def test_bad_horizon_definition_lag_and_missing_snapshots_are_audited():
    apps = [replace(application('definition'), target_definition_version='different'),
            replace(application('horizon'), target_observation_window_end=date(2021, 1, 2)),
            replace(application('lag'), target_maturity_timestamp=date(2021, 1, 15)),
            application('missing')]
    result = build_temporal_dataset(apps, [], CONTRACT)
    assert result['excluded'] == {'definition': 'target_definition_mismatch', 'horizon': 'target_horizon_mismatch',
                                  'lag': 'insufficient_reporting_lag', 'missing': 'missing_feature:income'}
    assert result['summary']['empty_partitions'] == ['train', 'validation', 'test']
    with pytest.raises(ValueError, match='Duplicate application'):
        build_temporal_dataset([application(), application()], [], CONTRACT)


@pytest.mark.parametrize('updates', [
    {'feature_availability_timestamp': datetime(2018, 12, 3)},
    {'feature_observation_timestamp': date(2019)}, {'feature_value': float('nan')},
    {'feature_value': True}, {'source_record_version': ''},
])
def test_invalid_feature_contracts_are_rejected(updates):
    with pytest.raises(ValueError):
        observation(**updates)


def inputs(tmp_path):
    paths = {name: tmp_path / (name + '.jsonl') for name in ('applications', 'observations')}
    paths['contract'] = tmp_path / 'contract.json'
    paths['applications'].write_text('\n'.join(json_text(asdict(app)) for app in (
        application(), application('validation', 'two', 2022), application('test', 'three', 2025))) + '\n')
    paths['observations'].write_text('\n'.join(json_text(asdict(observation(b))) for b in ('one', 'two', 'three')) + '\n')
    paths['contract'].write_text(json_text(asdict(CONTRACT)))
    return paths


def test_cli_exports_reproducible_lineage_and_never_overwrites(tmp_path):
    paths = inputs(tmp_path)
    output = tmp_path / 'cohort'
    result = subprocess.run([sys.executable, '-m', 'credit_scoring.cli', 'build-temporal-dataset',
                             *[arg for name, path in paths.items() for arg in ('--' + name, str(path))],
                             '--output', str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['partitions']['train']['rows'] == 1
    assert not (output / '.incomplete').exists()
    assert manifest['input_sha256'] == {key: checksum(path) for key, path in paths.items()}
    for name, digest in manifest['output_sha256'].items():
        assert checksum(output / name) == digest
    row = json.loads((output / 'train.jsonl').read_text())
    assert row['feature_provenance']['income']['source_record_version'] == 'v1'
    assert row['application']['outcome_source_version'] == 'synthetic-outcomes-v1'
    second = tmp_path / 'reproduction'
    assert export_temporal_dataset(**paths, output=second) == manifest
    before = (output / 'manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        export_temporal_dataset(**paths, output=output)
    assert (output / 'manifest.json').read_bytes() == before


def test_invalid_label_input_leaves_no_export(tmp_path):
    paths = inputs(tmp_path)
    row = asdict(application())
    row['target'] = None
    paths['applications'].write_text(json_text(row))
    with pytest.raises(ValueError, match='binary'):
        export_temporal_dataset(**paths, output=tmp_path / 'invalid')
    assert not (tmp_path / 'invalid').exists()


def test_unknown_clock_corrections_never_resurrect_stale_values():
    row = observation()
    unknown_availability = replace(row, source_record_version='v2', feature_availability_timestamp=None)
    assert ObservationIndex([row, unknown_availability], (SPEC,)).snapshot(application(), (SPEC,))[1] == 'unknown_availability:income'
    unknown_observation = replace(row, source_record_version='v2', feature_observation_timestamp=None,
                                  feature_availability_timestamp=date(2018, 12, 3))
    assert ObservationIndex([row, unknown_observation], (SPEC,)).snapshot(application(), (SPEC,))[1] == 'unknown_observation:income'
    late = replace(unknown_observation, feature_availability_timestamp=date(2019, 2))
    assert ObservationIndex([row, late], (SPEC,)).snapshot(application(), (SPEC,))[0]['income'] == row


def test_incomplete_export_stays_marked_and_is_not_silently_reused(tmp_path, monkeypatch):
    paths = inputs(tmp_path)
    original = Path.write_text

    def fail_manifest(path, *args, **kwargs):
        if path.name == 'manifest.json':
            raise OSError('Synthetic disk failure')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', fail_manifest)
    output = tmp_path / 'interrupted'
    with pytest.raises(OSError, match='Synthetic disk failure'):
        export_temporal_dataset(**paths, output=output)
    assert (output / '.incomplete').exists()
    assert not (output / 'manifest.json').exists()
    with pytest.raises(FileExistsError):
        export_temporal_dataset(**paths, output=output)


def test_calendar_horizon_handles_month_end_and_rejects_bad_registry():
    from credit_scoring.temporal import add_months
    assert add_months(date(2020, 2, 29), 12) == date(2021, 2, 28)
    with pytest.raises(ValueError, match='unique'):
        replace(CONTRACT, features=(SPEC, SPEC))
    with pytest.raises(ValueError):
        replace(CONTRACT, reporting_lag_days=-1)
    with pytest.raises(ValueError, match='Outcome'):
        replace(SPEC, name='SeriousDlqin2yrs')
