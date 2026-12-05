"""Ingestion, reproducible training, SQL analysis and local batch inference."""
import argparse
import json
import sqlite3
from pathlib import Path

from .config import get_settings
from .ingestion.readers import read_records
from .logging_config import configure_logging
from .storage.database import initialize_database, save_records
from .validation.records import validated_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='credit-scoring')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init-db', help='Initialize raw and analytical SQLite tables.')
    init.add_argument('--db', type=Path)
    ingest = commands.add_parser('ingest', help='Ingest raw CSV, JSON, or XML records.')
    ingest.add_argument('--source', choices=['csv', 'json', 'xml'], required=True)
    ingest.add_argument('--path', type=Path, required=True)
    ingest.add_argument('--db', type=Path)
    for name in ('preprocess', 'train', 'curate'):
        command = commands.add_parser(name, help=f'{name.capitalize()} a labeled Give Me Some Credit CSV.')
        command.add_argument('--path', type=Path, required=True)
        if name == 'curate':
            command.add_argument('--dataset', required=True, help='Dataset namespace for applicant keys.')
            command.add_argument('--db', type=Path)
        else:
            command.add_argument('--seed', type=int, default=42)
            command.add_argument('--output', type=Path, default=Path('models/current' if name == 'train' else 'data/processed'))
        if name == 'train':
            command.add_argument('--calibrate', action='store_true')
            command.add_argument('--model-family', choices=['hist_gradient_boosting', 'logistic', 'catboost'],
                                 default='hist_gradient_boosting')
            command.add_argument('--false-negative-cost', type=float, default=3.)
            command.add_argument('--false-positive-cost', type=float, default=1.)
    analyze = commands.add_parser('analyze', help='Query observed default rates or prediction ranks.')
    analyze.add_argument('--db', type=Path)
    analyze.add_argument('--view', default='overall_default_rate', choices=[
        'overall_default_rate', 'default_rate_by_band', 'segment_default_rate', 'prediction_risk_rank'])
    predict = commands.add_parser('predict', help='Predict an unlabeled applicant CSV with a trusted local model.')
    predict.add_argument('--path', type=Path, required=True)
    predict.add_argument('--model', type=Path, default=Path('models/current/model.joblib'))
    predict.add_argument('--policy', type=Path)
    predict.add_argument('--output', type=Path, default=Path('reports/predictions.json'))
    predict.add_argument('--db', type=Path, help='Optionally persist predictions for previously curated applicants.')
    predict.add_argument('--dataset', help='Required with --db; row indices must match the curated CSV.')
    commands.add_parser('pg-migrate', help='Apply PostgreSQL analytics migrations.')
    for name, description in (
        ('data-validate', 'Validate a dataset and report data quality.'),
        ('pg-ingest', 'Validate and publish a dataset to PostgreSQL.'),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument('--source', choices=['csv', 'json', 'xml'], required=True)
        command.add_argument('--path', type=Path, required=True)
        command.add_argument('--adapter', choices=['gmsc', 'lendingclub'], default='gmsc')
        command.add_argument('--mapping', type=Path, help='JSON object mapping source field names to canonical names.')
        command.add_argument('--report', type=Path, help='Optional data-quality JSON output.')
        if name == 'pg-ingest':
            command.add_argument('--dataset', required=True, help='Immutable dataset key.')
    command = commands.add_parser('pg-analyze', help='Query a PostgreSQL analytics view for one dataset.')
    command.add_argument('--view', default='default_rate')
    command.add_argument('--dataset', required=True)
    command = commands.add_parser('build-temporal-dataset', help='Reconstruct versioned point-in-time cohorts from explicit source history.')
    command.add_argument('--applications', type=Path, required=True)
    command.add_argument('--observations', type=Path, required=True)
    command.add_argument('--contract', type=Path, required=True)
    command.add_argument('--output', type=Path, required=True, help='New private output directory; existing directories are never overwritten.')
    command = commands.add_parser('monitor-fit', help='Freeze an aggregate monitoring reference from an approved CSV.')
    command.add_argument('--path', type=Path, required=True)
    command.add_argument('--numeric', nargs='*', default=[])
    command.add_argument('--categorical', nargs='*', default=[])
    command.add_argument('--schema-version', required=True)
    command.add_argument('--model-version')
    command.add_argument('--prediction-column')
    command.add_argument('--bins', type=int, default=10)
    command.add_argument('--epsilon', type=float, default=1e-6)
    command.add_argument('--policy', type=Path)
    command.add_argument('--output', type=Path, required=True)
    command = commands.add_parser('monitor', help='Compare a CSV with a frozen monitoring reference.')
    command.add_argument('--path', type=Path, required=True)
    command.add_argument('--profile', type=Path, required=True)
    command.add_argument('--schema-version', required=True)
    command.add_argument('--model-version')
    command.add_argument('--output', type=Path, required=True)
    return parser


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def main() -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()
    try:
        _run(args)
    except ImportError as exc:
        parser.exit(2, f'Missing dependency: {exc}. Install with pip install -e ".[dev,ml,api,analytics]"\n')
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        parser.exit(2, f'{exc}\n')


def _run(args) -> None:
    if args.command in ('monitor-fit', 'monitor'):
        _run_monitoring(args)
        return
    if args.command == 'build-temporal-dataset':
        from .temporal_export import export_temporal_dataset
        report = export_temporal_dataset(applications=args.applications, observations=args.observations,
                                         contract=args.contract, output=args.output)
        print(json.dumps(report['partitions'], indent=2))
        return
    if args.command == 'data-validate' or args.command.startswith('pg-'):
        _run_analytics(args)
        return
    if args.command in ('init-db', 'ingest', 'curate', 'analyze'):
        database_path = args.db or get_settings().database_path
    if args.command == 'init-db':
        initialize_database(database_path)
        print(f'Database initialized: {database_path}')
        return
    if args.command == 'ingest':
        records = validated_records(read_records(args.source, args.path))
        inserted, duplicates = save_records(database_path, records)
        count = inserted + duplicates
        print(f'Read: {count} | Valid: {count} | Inserted: {inserted} | Duplicates: {duplicates}')
        return
    if args.command == 'analyze':
        from .storage.analytics import analyze
        print(json.dumps(analyze(database_path, args.view), indent=2))
        return

    import pandas as pd
    frame = pd.read_csv(args.path)
    if args.command == 'curate':
        from .preprocessing import prepare_data
        from .storage.analytics import save_applicants, save_features
        from .preprocessing.dataset import PREPROCESSING_VERSION
        split = prepare_data(frame)
        count = save_applicants(database_path, frame, dataset=args.dataset)
        for features in (split.X_train, split.X_validation, split.X_test):
            save_features(database_path, features, dataset=args.dataset, version=PREPROCESSING_VERSION)
        print(f'Curated: {count} | Dataset: {args.dataset}')
    elif args.command == 'preprocess':
        from .preprocessing import TARGET, prepare_data
        data = prepare_data(frame, seed=args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        data.preprocessor.save(args.output / 'preprocessing.joblib')
        for name, X, y in [('train', data.X_train, data.y_train),
                           ('validation', data.X_validation, data.y_validation), ('test', data.X_test, data.y_test)]:
            X.assign(**{TARGET: y}).to_csv(args.output / f'{name}.csv', index_label='id')
        _write_json(args.output / 'quality.json', data.report)
        print(f'Preprocessed splits and train-fitted artifact: {args.output}')
    elif args.command == 'train':
        from .modeling.training import train_to_directory
        model, _ = train_to_directory(frame, args.output, seed=args.seed, calibrate=args.calibrate,
                                       model_family=args.model_family,
                                       false_negative_cost=args.false_negative_cost,
                                       false_positive_cost=args.false_positive_cost)
        print(f'Model: {model.metadata["model_version"]} | Artifacts and evaluation: {args.output}')
    elif args.command == 'predict':
        from .modeling.training import load_model
        from .scorecard import load_policy, predict_records
        if bool(args.db) != bool(args.dataset):
            raise ValueError('--db and --dataset must be supplied together.')
        model = load_model(args.model)
        policy, scale = load_policy(args.policy)
        predictions = predict_records(model, frame, policy=policy, scale=scale)
        if args.db:
            from .storage.analytics import save_predictions
            save_predictions(args.db, [dict(prediction, applicant_key=f'{args.dataset}:{index}')
                                      for index, prediction in zip(frame.index, predictions)])
        _write_json(args.output, predictions)
        print(f'Predictions: {len(predictions)} | Output: {args.output}')


def _run_analytics(args):
    from .validation.datasets import column_mapping, give_me_some_credit, quality_report, scan

    if args.command in ('data-validate', 'pg-ingest'):
        adapter = give_me_some_credit
        if args.adapter == 'lendingclub':
            from .ingestion.lendingclub import lendingclub
            adapter = lendingclub
    if args.command == 'data-validate':
        report = quality_report()
        for _ in scan(args.source, args.path, adapter, column_mapping(args.mapping), report):
            pass
    else:
        from .storage.postgres import analyze, connect, migrate, publish
        import psycopg

        try:
            with connect() as connection:
                if args.command == 'pg-migrate':
                    migrate(connection)
                    print('PostgreSQL migrations applied.')
                    return
                if args.command == 'pg-analyze':
                    print(json.dumps(analyze(connection, args.view, args.dataset), indent=2, default=str))
                    return
                report = publish(connection, dataset=args.dataset, adapter_name=args.adapter,
                                 adapter=adapter, source=args.source, path=args.path,
                                 mapping=column_mapping(args.mapping))
        except psycopg.Error as exc:
            raise ValueError(f'PostgreSQL operation failed ({exc.sqlstate or type(exc).__name__}). '
                             'Check the connection and run pg-migrate before loading.') from exc
    if args.report:
        _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if report['errors']:
        raise ValueError('Dataset rejected. See the data-quality report.')


def _run_monitoring(args):
    import pandas as pd
    from .ingestion.readers import read_csv, unique_json_object, _invalid_constant
    from .monitoring import fit_reference, compare_population
    from .scorecard import load_policy
    from .temporal_export import checksum

    before = checksum(args.path)
    # Reuse strict CSV header/row checks; preserve strings, blanks and leading zeros.
    frame = pd.DataFrame(record.payload for record in read_csv(args.path))
    if args.command == 'monitor-fit':
        policy, scale = load_policy(args.policy)
        result = fit_reference(frame, numeric=args.numeric, categorical=args.categorical,
                               schema_version=args.schema_version, model_version=args.model_version,
                               prediction_column=args.prediction_column, bins=args.bins, epsilon=args.epsilon,
                               policy=policy, scale=scale)
        result['reference_sha256'] = before
    else:
        profile_bytes = args.profile.read_bytes()
        profile = json.loads(profile_bytes, object_pairs_hook=unique_json_object, parse_constant=_invalid_constant)
        result = compare_population(frame, profile, schema_version=args.schema_version, model_version=args.model_version)
        import hashlib
        result['profile_sha256'] = hashlib.sha256(profile_bytes).hexdigest()
        result['current_sha256'] = before
    if checksum(args.path) != before:
        raise ValueError('Monitoring population changed during analysis.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + '\n'
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(encoded)
    print(f'Monitoring artifact written: {args.output}')


if __name__ == '__main__':
    main()
