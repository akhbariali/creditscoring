"""Ingestion, reproducible training, SQL analysis and local batch inference."""
import argparse
import json
import sqlite3
from pathlib import Path

from .config import get_settings
from .ingestion.readers import read_records
from .logging_config import configure_logging
from .storage.database import initialize_database, save_records
from .validation.records import validate_records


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
            command.add_argument('--false-negative-cost', type=float, default=5.)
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
        parser.exit(2, f'Missing dependency: {exc}. Install with pip install -e ".[dev,ml,api]"\n')
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        parser.exit(2, f'{exc}\n')


def _run(args) -> None:
    if args.command in ('init-db', 'ingest', 'curate', 'analyze'):
        database_path = args.db or get_settings().database_path
    if args.command == 'init-db':
        initialize_database(database_path)
        print(f'Database initialized: {database_path}')
        return
    if args.command == 'ingest':
        records = list(read_records(args.source, args.path))
        valid, errors = validate_records(records)
        # Do not silently drop malformed source rows.
        if errors:
            raise ValueError('Validation issues: ' + '; '.join(errors))
        inserted, duplicates = save_records(database_path, valid)
        print(f'Read: {len(records)} | Valid: {len(valid)} | Inserted: {inserted} | Duplicates: {duplicates}')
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


if __name__ == '__main__':
    main()
