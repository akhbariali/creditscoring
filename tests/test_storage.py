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


def test_batched_sqlite_rolls_back_late_source_failure(tmp_path):
    import pytest
    from credit_scoring.validation.records import validated_records

    db = tmp_path / 'rollback.db'
    save_records(db, [DataRecord(source='json', payload={'existing': True})])

    def rows():
        for number in range(2500):
            yield DataRecord(source='json', payload={'id': number})
        yield DataRecord(source='json', payload={})

    with pytest.raises(ValueError, match='Record 2501'):
        save_records(db, validated_records(rows()))
    with sqlite3.connect(db) as connection:
        assert connection.execute('SELECT count(*) FROM applicant_records').fetchone()[0] == 1
