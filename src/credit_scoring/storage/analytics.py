"""Curated storage; raw landing payloads remain unchanged."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .database import connect, initialize_database
from ..preprocessing import FEATURES, TARGET, validate_frame

VIEWS = ('overall_default_rate', 'default_rate_by_band', 'segment_default_rate', 'prediction_risk_rank')


def save_applicants(database_path: str | Path, frame: pd.DataFrame, *, dataset: str) -> int:
    clean = validate_frame(frame)
    if not dataset.strip() or not frame.index.is_unique:
        raise ValueError('dataset must be nonempty and applicant indices unique.')
    initialize_database(database_path)
    rows = [(f'{dataset}:{index}', dataset, int(row[TARGET]),
             None if pd.isna(row['age']) else float(row['age']),
             None if pd.isna(row['MonthlyIncome']) else float(row['MonthlyIncome']),
             'income_missing' if pd.isna(row['MonthlyIncome']) else 'income_reported')
            for index, row in clean.iterrows()]
    with closing(connect(database_path)) as connection, connection:
        connection.executemany('''INSERT INTO curated_applicants
            (applicant_key, dataset, target, age, monthly_income, segment) VALUES (?,?,?,?,?,?)
            ON CONFLICT(applicant_key) DO UPDATE SET target=excluded.target,
            age=excluded.age, monthly_income=excluded.monthly_income, segment=excluded.segment''', rows)
    return len(rows)


def save_features(database_path: str | Path, frame: pd.DataFrame, *, dataset: str, version: str) -> None:
    values = frame[list(FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not frame.index.is_unique or not version.strip():
        raise ValueError('Features must be finite, uniquely indexed, and versioned.')
    with closing(connect(database_path)) as connection, connection:
        connection.executemany('''INSERT INTO applicant_features (applicant_key, preprocessing_version, features_json) VALUES (?,?,?)
            ON CONFLICT(applicant_key, preprocessing_version) DO UPDATE SET features_json=excluded.features_json''',
            [(f'{dataset}:{index}', version, json.dumps(row.to_dict(), allow_nan=False))
             for index, row in frame.iterrows()])


def save_predictions(database_path: str | Path, rows: list[dict]) -> None:
    with closing(connect(database_path)) as connection, connection:
        for row in rows:
            if not np.isfinite([row['pd'], row['score']]).all() or not row['model_version']:
                raise ValueError('Predictions must be finite and versioned.')
            connection.execute('''INSERT INTO predictions
                (applicant_key, model_version, pd, score, recommendation) VALUES (?,?,?,?,?)''',
                tuple(row[key] for key in ('applicant_key', 'model_version', 'pd', 'score', 'recommendation')))


def analyze(database_path: str | Path, view: str) -> list[dict]:
    if view not in VIEWS:
        raise ValueError(f'Choose a view from {VIEWS}.')
    initialize_database(database_path)
    with closing(connect(database_path)) as connection:
        return [dict(row) for row in connection.execute(f'SELECT * FROM {view}')]
