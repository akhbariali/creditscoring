from credit_scoring.ingestion.models import DataRecord
from credit_scoring.validation.records import validate_records


def test_validation_rejects_empty_payload():
    valid, errors = validate_records([
        DataRecord(source="csv", payload={}),
        DataRecord(source="csv", payload={"income": 100}),
    ])
    assert len(valid) == 1
    assert len(errors) == 1
