import json
import os
import uuid

import pytest

from credit_scoring.schemas import FEATURES, TARGET


@pytest.fixture
def postgres():
    dsn = os.getenv('CREDIT_SCORING_POSTGRES_TEST_DSN')
    if not dsn:
        pytest.skip('Set CREDIT_SCORING_POSTGRES_TEST_DSN to run PostgreSQL integration tests')
    psycopg = pytest.importorskip('psycopg')
    from psycopg import sql

    schema = sql.Identifier('credit_test_' + uuid.uuid4().hex)
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL('CREATE SCHEMA {}').format(schema))
        try:
            connection.execute(sql.SQL('SET search_path TO {}').format(schema))
            yield connection
        finally:
            connection.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(schema))


def test_postgres_migrations_atomic_load_and_analytics(postgres, tmp_path):
    from credit_scoring.storage.postgres import VIEWS, analyze, migrate, publish
    from credit_scoring.validation.datasets import give_me_some_credit

    migrate(postgres)
    migrate(postgres)
    assert postgres.execute('SELECT count(*) FROM credit_schema_migrations').fetchone()[0] == 5

    source = tmp_path / 'fixture.json'
    row = {**dict.fromkeys(FEATURES, 1), 'id': '001', TARGET: 1}
    source.write_text(json.dumps([row, {**row, 'id': '002', TARGET: 0}]))
    args = dict(dataset='synthetic-integration', adapter_name='gmsc',
                adapter=give_me_some_credit, source='json', path=source, mapping={})
    assert publish(postgres, **args)['status'] == 'loaded'
    with pytest.raises(ValueError, match='Dataset key already exists'):
        publish(postgres, **args)
    result = analyze(postgres, 'default_rate', args['dataset'])[0]
    assert (result['applications'], result['labeled'], result['default_rate']) == (2, 2, .5)
    assert postgres.execute('SELECT count(*) FROM applications WHERE borrower_id IS NULL '
                            'AND application_timestamp IS NULL').fetchone()[0] == 2
    assert analyze(postgres, 'vintage_default_rate', args['dataset']) == []
    # Timestamp inserted solely to exercise the vintage query on a synthetic fixture.
    postgres.execute("UPDATE applications SET application_timestamp = '2020-04-04T12:00:00Z' WHERE source_row = 1")
    assert str(analyze(postgres, 'vintage_default_rate', args['dataset'])[0]['vintage']) == '2020-04-01'
    for view in VIEWS:
        assert analyze(postgres, view, args['dataset'])
    with pytest.raises(ValueError):
        analyze(postgres, 'datasets; DROP TABLE datasets', args['dataset'])

    source.write_text(json.dumps([row, {**row, TARGET: 2}]))
    rejected = publish(postgres, **{**args, 'dataset': 'synthetic-rejected'})
    assert rejected['status'] == 'rejected' and rejected['errors'] == 1
    assert analyze(postgres, 'data_quality_summary', 'synthetic-rejected')[0]['status'] == 'rejected'
    assert postgres.execute("SELECT count(*) FROM datasets WHERE dataset_key = 'synthetic-rejected'").fetchone()[0] == 0
    assert postgres.execute('SELECT count(*) FROM applications').fetchone()[0] == 2


def test_lendingclub_month_and_status_do_not_create_default_label(postgres, tmp_path):
    from credit_scoring.ingestion.lendingclub import lendingclub
    from credit_scoring.storage.postgres import analyze, migrate, publish

    migrate(postgres)
    source = tmp_path / 'fixture.json'
    source.write_text(json.dumps(dict(id='synthetic-loan', issue_d='Dec-2011', loan_status='Charged Off',
                                      annual_inc=60000, dti=12.1, revol_util='83.7%', delinq_2yrs=0,
                                      open_acc=4, revol_bal=15000, home_ownership='RENT', purpose='other')))
    report = publish(postgres, dataset='synthetic-lendingclub', adapter_name='lendingclub',
                     adapter=lendingclub, source='json', path=source, mapping={})
    assert report['outcomes'] == {'unlabeled': 1}
    vintage = analyze(postgres, 'vintage_default_rate', 'synthetic-lendingclub')[0]
    assert str(vintage['vintage']) == '2011-12-01'
    assert vintage['labeled'] == 0 and vintage['default_rate'] is None
    assert postgres.execute('SELECT outcome_status FROM credit_outcomes').fetchone()[0] == 'Charged Off'


def test_timestamp_constraints_all_null_combinations(postgres, tmp_path):
    from itertools import product
    import psycopg
    from credit_scoring.storage.postgres import migrate, publish
    from credit_scoring.validation.datasets import give_me_some_credit

    migrate(postgres)
    source = tmp_path / 'fixture.json'
    source.write_text(json.dumps({**dict.fromkeys(FEATURES, 1), TARGET: 0}))
    publish(postgres, dataset='timestamps', adapter_name='gmsc', adapter=give_me_some_credit,
            source='json', path=source, mapping={})
    for present in product((False, True), repeat=2):
        values = tuple('2020-01-01Z' if flag else None for flag in present)
        query = 'UPDATE feature_snapshots SET feature_observed_at=%s, feature_available_at=%s'
        if len(set(present)) == 1:
            postgres.execute(query, values)
        else:
            with pytest.raises(psycopg.errors.CheckViolation):
                postgres.execute(query, values)
    for present in product((False, True), repeat=3):
        values = tuple(f'2020-01-0{i + 1}Z' if flag else None for i, flag in enumerate(present))
        query = 'UPDATE credit_outcomes SET target_window_start=%s, target_window_end=%s, target_maturity_at=%s'
        if len(set(present)) == 1:
            postgres.execute(query, values)
        else:
            with pytest.raises(psycopg.errors.CheckViolation):
                postgres.execute(query, values)
    for query in (
        "UPDATE feature_snapshots SET feature_observed_at='2021-01-01Z', feature_available_at='2020-01-01Z'",
        "UPDATE credit_outcomes SET target_window_start='2020-01-02Z', target_window_end='2020-01-02Z', target_maturity_at='2020-01-03Z'",
        "UPDATE credit_outcomes SET target_window_start='2020-01-01Z', target_window_end='2020-01-03Z', target_maturity_at='2020-01-02Z'",
    ):
        with pytest.raises(psycopg.errors.CheckViolation):
            postgres.execute(query)


def test_feature_level_provenance_and_unknowns(postgres, tmp_path):
    from datetime import datetime, timezone
    import psycopg
    from credit_scoring.schemas.records import FeatureProvenance
    from credit_scoring.storage.postgres import migrate, publish
    from credit_scoring.validation.datasets import give_me_some_credit

    migrate(postgres)
    source = tmp_path / 'fixture.json'
    source.write_text(json.dumps({**dict.fromkeys(FEATURES, 1), 'MonthlyIncome': None}))

    def adapter(payload, warnings):
        row = give_me_some_credit(payload, warnings)
        row.feature_provenance = {
            name: FeatureProvenance(feature_source=system,
                                    feature_observed_at=datetime(2020, 1, day, tzinfo=timezone.utc),
                                    feature_available_at=datetime(2020, 1, day + 1, tzinfo=timezone.utc),
                                    source_record_version=f'v{day}',
                                    transformation_metadata={'version': 'synthetic-1'})
            for name, system, day in [('age', 'synthetic-registry', 1), ('DebtRatio', 'synthetic-bureau', 3)]
        }
        return row

    publish(postgres, dataset='provenance', adapter_name='gmsc', adapter=adapter,
            source='json', path=source, mapping={})
    values = postgres.execute('SELECT feature_name, feature_source, feature_observed_at, '
                              'feature_available_at, source_record_version, transformation_metadata '
                              'FROM feature_values ORDER BY feature_name').fetchall()
    by_name = {row[0]: row[1:] for row in values}
    assert len(values) == len(FEATURES)
    assert by_name['age'][0] == 'synthetic-registry'
    assert by_name['DebtRatio'][0] == 'synthetic-bureau'
    assert by_name['age'][1] < by_name['DebtRatio'][1]
    assert by_name['age'][3:] == ('v1', {'version': 'synthetic-1'})
    assert by_name['MonthlyIncome'][1:4] == (None, None, None)
    assert postgres.execute("SELECT feature_value FROM feature_values WHERE feature_name='MonthlyIncome'").fetchone()[0] is None
    with pytest.raises(psycopg.errors.CheckViolation):
        postgres.execute("UPDATE feature_values SET feature_available_at='2020-01-01Z' WHERE feature_name='MonthlyIncome'")


def test_upgrade_preserves_legacy_values_and_rejects_bad_timestamps(postgres):
    import hashlib
    from importlib.resources import files
    import psycopg
    from credit_scoring.storage.postgres import migrate

    postgres.execute('CREATE TABLE credit_schema_migrations (name text PRIMARY KEY, sha256 text NOT NULL)')
    for name in ('postgres_001.sql', 'postgres_002.sql'):
        body = files('credit_scoring.storage').joinpath(name).read_bytes()
        postgres.execute(body.decode(), prepare=False)
        postgres.execute('INSERT INTO credit_schema_migrations (name, sha256) VALUES (%s, %s)',
                         (name, hashlib.sha256(body).hexdigest()))
    postgres.execute("INSERT INTO datasets (dataset_key, adapter, schema_version, source_format, source_sha256, column_mapping) VALUES ('legacy','gmsc',1,'json',repeat('0',64),'{}')")
    postgres.execute("INSERT INTO applications (dataset_key,source_row) VALUES ('legacy',1)")
    postgres.execute("INSERT INTO feature_snapshots (dataset_key,source_row,feature_source,features,feature_observed_at) VALUES ('legacy',1,'gmsc','{\"age\":40,\"MonthlyIncome\":null}','2020-01-01Z')")
    with pytest.raises(psycopg.errors.CheckViolation):
        migrate(postgres)
    assert postgres.execute('SELECT count(*) FROM credit_schema_migrations').fetchone()[0] == 2
    postgres.execute('UPDATE feature_snapshots SET feature_observed_at=NULL')
    migrate(postgres)
    migrate(postgres)
    rows = postgres.execute('SELECT feature_name,feature_value,feature_observed_at,feature_available_at,source_record_version FROM feature_values ORDER BY feature_name').fetchall()
    assert sorted(rows) == [('MonthlyIncome', None, None, None, None), ('age', 40, None, None, None)]
    postgres.execute("UPDATE credit_schema_migrations SET sha256='invalid' WHERE name='postgres_001.sql'")
    with pytest.raises(ValueError, match='Applied migration changed'):
        migrate(postgres)


def test_migration_failure_rolls_back_ddl_and_history(postgres, tmp_path, monkeypatch):
    from importlib.resources import files
    import psycopg
    import credit_scoring.storage.postgres as storage

    for resource in files('credit_scoring.storage').iterdir():
        if resource.name.startswith('postgres_') and resource.name.endswith('.sql'):
            (tmp_path / resource.name).write_bytes(resource.read_bytes())
    (tmp_path / 'postgres_006.sql').write_text('CREATE TABLE rollback_probe (id int); SELECT 1/0;')
    monkeypatch.setattr(storage, 'files', lambda _: tmp_path)
    with pytest.raises(psycopg.errors.DivisionByZero):
        storage.migrate(postgres)
    assert postgres.execute("SELECT to_regclass('applications'), to_regclass('rollback_probe'), to_regclass('credit_schema_migrations')").fetchone() == (None, None, None)


def test_late_json_failure_rolls_back_every_publication_table(postgres, tmp_path):
    from credit_scoring.storage.postgres import migrate, publish
    from credit_scoring.validation.datasets import give_me_some_credit

    migrate(postgres)
    source = tmp_path / 'late.json'
    row = {**dict.fromkeys(FEATURES, 1), TARGET: 0}
    source.write_text('[' + ','.join(json.dumps({**row, 'id': str(number)})
                                    for number in range(1200)) + ',' + ' ' * 100000 + '{bad]')
    result = publish(postgres, dataset='late-failure', adapter_name='gmsc',
                     adapter=give_me_some_credit, source='json', path=source, mapping={})
    assert result['status'] == 'rejected' and result['valid'] == 1200
    assert result['errors'] == 1
    for table in ('datasets', 'applications', 'feature_snapshots', 'feature_values', 'credit_outcomes'):
        assert postgres.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 0
    assert postgres.execute('SELECT status FROM ingestion_history').fetchone()[0] == 'rejected'
