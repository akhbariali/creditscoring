"""Basic structural validation for ingested records."""
from collections.abc import Iterable, Iterator
from ..ingestion.models import DataRecord


def record_error(record: DataRecord, index: int) -> str | None:
    if not record.payload:
        return f"Record {index}: payload is empty."
    if any(not isinstance(key, str) or not key.strip() for key in record.payload):
        return f"Record {index}: field names must be non-empty strings."
    return None


def validated_records(records: Iterable[DataRecord]) -> Iterator[DataRecord]:
    """Fail inside the caller's storage transaction, including late failures."""
    for index, record in enumerate(records, start=1):
        if error := record_error(record, index):
            raise ValueError('Validation issues: ' + error)
        yield record


def validate_records(records: Iterable[DataRecord]) -> tuple[list[DataRecord], list[str]]:
    valid, errors = [], []
    for index, record in enumerate(records, start=1):
        if error := record_error(record, index):
            errors.append(error)
        else:
            valid.append(record)
    return valid, errors
