"""Basic structural validation for ingested records."""
from collections.abc import Iterable
from ..ingestion.models import DataRecord


def validate_records(records: Iterable[DataRecord]) -> tuple[list[DataRecord], list[str]]:
    valid: list[DataRecord] = []
    errors: list[str] = []
    for index, record in enumerate(records, start=1):
        if not record.payload:
            errors.append(f"Record {index}: payload is empty.")
            continue
        if any(not isinstance(key, str) or not key.strip() for key in record.payload):
            errors.append(f"Record {index}: field names must be non-empty strings.")
            continue
        valid.append(record)
    return valid, errors
