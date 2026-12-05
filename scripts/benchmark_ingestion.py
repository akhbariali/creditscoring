"""Synthetic ingestion benchmark; no real applicant values or performance claims.

Run from the root with PYTHONPATH=src. Each measurement uses a fresh process.
--legacy-materialize reproduces the old SQLite CLI's full-file materialization.
Use the same script with PYTHONPATH pointing at a baseline checkout to compare.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
import uuid
from xml.sax.saxutils import escape


def fixture(path, source, count):
    from credit_scoring.schemas import FEATURES, TARGET
    with path.open('w') as stream:
        if source == 'csv':
            writer = csv.DictWriter(stream, fieldnames=['id', *FEATURES, TARGET])
            writer.writeheader()
        elif source == 'json':
            stream.write('{"data":[')
        elif source == 'xml':
            stream.write('<records>')
        for number in range(count):
            row = {**dict.fromkeys(FEATURES, 1), 'id': str(number),
                   'MonthlyIncome': number, TARGET: number % 2}
            if source == 'csv':
                writer.writerow(row)
            elif source == 'xml':
                stream.write('<record>' + ''.join(f'<{key}>{escape(str(value))}</{key}>'
                                                  for key, value in row.items()) + '</record>')
            else:
                if source == 'json' and number:
                    stream.write(',')
                stream.write(json.dumps(row))
                if source == 'jsonl':
                    stream.write('\n')
        if source == 'json':
            stream.write(']}')
        elif source == 'xml':
            stream.write('</records>')


def measure(args):
    from credit_scoring.ingestion.readers import read_records
    from credit_scoring.storage.database import save_records
    from credit_scoring.validation.datasets import give_me_some_credit, quality_report, scan
    from credit_scoring.validation.records import validate_records

    with tempfile.TemporaryDirectory(prefix='credit-benchmark-') as directory:
        path = Path(directory) / ('fixture.' + args.source)
        fixture(path, args.source, args.rows)
        connection = None
        if args.operation == 'postgres':
            import psycopg
            from psycopg import sql
            from credit_scoring.storage.postgres import migrate, publish
            connection = psycopg.connect(os.environ['CREDIT_SCORING_POSTGRES_TEST_DSN'], autocommit=True)
            schema = sql.Identifier('credit_benchmark_' + uuid.uuid4().hex)
            connection.execute(sql.SQL('CREATE SCHEMA {}').format(schema))
            connection.execute(sql.SQL('SET search_path TO {}').format(schema))
            migrate(connection)
        tracemalloc.start()
        started = time.perf_counter()
        if args.operation == 'validate':
            report = quality_report()
            for _ in scan('json' if args.source == 'jsonl' else args.source,
                          path, give_me_some_credit, {}, report):
                pass
            assert report['errors'] == 0 and report['valid'] == args.rows
        elif args.operation == 'postgres':
            try:
                result = publish(connection, dataset='synthetic-benchmark', adapter_name='gmsc',
                                 adapter=give_me_some_credit,
                                 source='json' if args.source == 'jsonl' else args.source,
                                 path=path, mapping={})
                assert result['status'] == 'loaded' and result['valid'] == args.rows
            finally:
                # Drop only the isolated schema created by this worker.
                connection.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(schema))
                connection.close()
        else:
            records = read_records('json' if args.source == 'jsonl' else args.source, path)
            if args.legacy_materialize:
                records, errors = validate_records(list(records))
                assert not errors
            else:
                from credit_scoring.validation.records import validated_records
                records = validated_records(records)
            assert save_records(Path(directory) / 'benchmark.db', records) == (args.rows, 0)
        seconds = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(dict(operation=args.operation, source=args.source, rows=args.rows,
                              seconds=round(seconds, 3), rows_per_second=round(args.rows / seconds),
                              peak_python_mib=round(peak / 2**20, 2),
                              peak_rss_mib=round(rss / (2**20 if sys.platform == 'darwin' else 1024), 2))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[10000, 100000])
    parser.add_argument('--sources', nargs='+', choices=['csv', 'json', 'xml', 'jsonl'],
                        default=['csv', 'json', 'xml', 'jsonl'])
    parser.add_argument('--legacy-materialize', action='store_true')
    parser.add_argument('--postgres', action='store_true', help='Measure only PostgreSQL publication in isolated disposable schemas using the test DSN.')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--rows', type=int)
    parser.add_argument('--source')
    parser.add_argument('--operation')
    args = parser.parse_args()
    if args.worker:
        measure(args)
        return
    results = []
    for count in args.sizes:
        for source in args.sources:
            for operation in (('postgres',) if args.postgres else ('validate', 'sqlite')):
                command = [sys.executable, __file__, '--worker', '--rows', str(count),
                           '--source', source, '--operation', operation]
                if args.legacy_materialize:
                    command.append('--legacy-materialize')
                completed = subprocess.run(command, check=True, capture_output=True, text=True)
                results.append(json.loads(completed.stdout))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
