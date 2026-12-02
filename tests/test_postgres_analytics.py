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
    assert postgres.execute('SELECT count(*) FROM credit_schema_migrations').fetchone()[0] == 2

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
