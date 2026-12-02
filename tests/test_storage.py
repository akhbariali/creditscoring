import sqlite3

from credit_scoring.ingestion.models import DataRecord
from credit_scoring.storage.database import initialize_database, save_records


def test_save_records_and_skip_duplicate(tmp_path):
    db = tmp_path / "test.db"
    initialize_database(db)
    rows = [
        DataRecord(source="json", payload={"id": 1, "income": 100}, source_record_id="1"),
        DataRecord(source="json", payload={"id": 1, "income": 100}, source_record_id="1"),
    ]
    inserted, duplicates = save_records(db, rows)
    assert (inserted, duplicates) == (1, 1)
    with sqlite3.connect(db) as connection:
        count = connection.execute("SELECT COUNT(*) FROM applicant_records").fetchone()[0]
    assert count == 1
