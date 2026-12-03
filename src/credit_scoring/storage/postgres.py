"""Transactional PostgreSQL migrations, publication and analytics."""
import hashlib
from importlib.resources import files
from itertools import islice
import os

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..validation.datasets import add_error, quality_report, scan

VIEWS = ('default_rate', 'default_rate_by_age', 'default_rate_by_income',
         'default_rate_by_utilization', 'delinquency_analysis', 'vintage_default_rate',
         'data_quality_summary')


class RejectedDataset(Exception):
    """Roll back the dataset savepoint while keeping a rejected-run audit row."""


def connect():
    dsn = os.getenv('CREDIT_SCORING_POSTGRES_DSN')
    if not dsn:
        raise ValueError('Set CREDIT_SCORING_POSTGRES_DSN to the analytics database connection string.')
    return psycopg.connect(dsn)


def migrate(conn):
    resources = files(__package__)
    with conn.transaction():
        conn.execute('SELECT pg_advisory_xact_lock(82734191)')
        conn.execute('CREATE TABLE IF NOT EXISTS credit_schema_migrations '
                     '(name text PRIMARY KEY, sha256 text NOT NULL)')
        applied = dict(conn.execute('SELECT name, sha256 FROM credit_schema_migrations'))
        for migration in sorted(resources.iterdir(), key=lambda item: item.name):
            if not migration.name.startswith('postgres_') or not migration.name.endswith('.sql'):
                continue
            body = migration.read_bytes()
            digest = hashlib.sha256(body).hexdigest()
            if migration.name in applied:
                if applied[migration.name] != digest:
                    raise ValueError(f'Applied migration changed: {migration.name}')
                continue
            conn.execute(body.decode('utf-8'), prepare=False)
            conn.execute('INSERT INTO credit_schema_migrations (name, sha256) VALUES (%s, %s)',
                         (migration.name, digest))


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def publish(conn, *, dataset, adapter_name, adapter, source, path, mapping):
    if not dataset.strip():
        raise ValueError('Dataset key must be nonempty.')
    checksum = file_digest(path)
    metadata = (dataset, adapter_name, source, checksum, Jsonb(mapping))
    quality = quality_report()
    rows = scan(source, path, adapter, mapping, quality)
    with conn.transaction():
        try:
            with conn.transaction():
                conn.execute('''INSERT INTO datasets
                    (dataset_key, adapter, schema_version, source_format, source_sha256, column_mapping)
                    VALUES (%s, %s, 1, %s, %s, %s)''', metadata)
                with conn.cursor() as cursor:
                    while batch := list(islice(rows, 1000)):
                        cursor.executemany('''INSERT INTO applications
                            (dataset_key, source_row, source_record_id, borrower_id,
                             application_timestamp, origination_month) VALUES (%s, %s, %s, %s, %s, %s)''',
                                           [(dataset, pos, row.source_record_id, row.borrower_id,
                                             row.application_timestamp, row.origination_month) for pos, row in batch])
                        cursor.executemany('''INSERT INTO feature_snapshots
                            (dataset_key, source_row, feature_source, features) VALUES (%s, %s, %s, %s)''',
                                           [(dataset, pos, adapter_name, Jsonb(row.features)) for pos, row in batch])
                        cursor.executemany('''INSERT INTO feature_values
                            (dataset_key, source_row, feature_name, feature_value, feature_source,
                             feature_observed_at, feature_available_at, source_record_version,
                             transformation_metadata) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)''',
                                           feature_values(dataset, adapter_name, batch))
                        outcomes = [(dataset, pos, row.target, row.outcome_status) for pos, row in batch
                                    if row.target is not None or row.outcome_status is not None]
                        if outcomes:
                            cursor.executemany('''INSERT INTO credit_outcomes
                                (dataset_key, source_row, target, outcome_status) VALUES (%s, %s, %s, %s)''', outcomes)
                if quality['errors'] or file_digest(path) != checksum:
                    if not quality['errors']:
                        add_error(quality, None, 'Source changed during ingestion')
                    raise RejectedDataset
            status = 'loaded'
        except RejectedDataset:
            status = 'rejected'
        except psycopg.errors.UniqueViolation as exc:
            raise ValueError('Dataset key already exists. Choose a new key for a new immutable import.') from exc
        run_id = conn.execute('''INSERT INTO ingestion_history
            (dataset_key, adapter, source_format, source_sha256, column_mapping, status, quality)
            VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING run_id''',
                              (*metadata, status, Jsonb(quality))).fetchone()[0]
    return dict(dataset=dataset, sha256=checksum, status=status, run_id=run_id, **quality)


def analyze(conn, view, dataset):
    if view not in VIEWS:
        raise ValueError(f'Choose a view from {VIEWS}.')
    query = sql.SQL('SELECT * FROM {} WHERE dataset_key = %s').format(sql.Identifier(view))
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(query, (dataset,)).fetchall()


def feature_values(dataset, adapter_name, batch):
    """Bounded per-batch normalized values, including explicit missing values."""
    for pos, row in batch:
        for name, value in row.features.items():
            evidence = row.feature_provenance.get(name)
            yield (dataset, pos, name, Jsonb(value),
                   evidence.feature_source if evidence else adapter_name,
                   evidence.feature_observed_at if evidence else None,
                   evidence.feature_available_at if evidence else None,
                   evidence.source_record_version if evidence else None,
                   Jsonb(evidence.transformation_metadata if evidence else
                         {'adapter': adapter_name, 'schema_version': '1'}))
