"""SQLite storage for raw ingested applicant records."""
from contextlib import closing
from importlib.resources import files
from itertools import islice
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Iterable

from ..ingestion.models import DataRecord


SCHEMA = """
CREATE TABLE IF NOT EXISTS applicant_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    source_record_id TEXT,
    payload_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE,
    ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_applicant_records_source
    ON applicant_records(source);
"""


def connect(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(database_path: str | Path) -> None:
    with closing(connect(database_path)) as connection, connection:
        connection.executescript(SCHEMA + files(__package__).joinpath("analytics.sql").read_text(encoding="utf-8"))


def fingerprint(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_records(database_path: str | Path, records: Iterable[DataRecord]) -> tuple[int, int]:
    inserted = 0
    duplicates = 0
    with closing(connect(database_path)) as connection, connection:
        connection.executescript(SCHEMA + files(__package__).joinpath("analytics.sql").read_text(encoding="utf-8"))
        iterator = iter(records)
        while batch := list(islice(iterator, 1000)):
            values = [(record.source, record.source_record_id,
                       json.dumps(record.payload, ensure_ascii=False, sort_keys=True, default=str),
                       fingerprint(record.payload)) for record in batch]
            before = connection.total_changes
            connection.executemany(
                """INSERT OR IGNORE INTO applicant_records
                   (source, source_record_id, payload_json, fingerprint)
                   VALUES (?, ?, ?, ?)""", values)
            added = connection.total_changes - before
            inserted += added
            duplicates += len(batch) - added
    return inserted, duplicates
