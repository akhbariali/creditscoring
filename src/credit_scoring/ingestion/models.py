"""Shared data structures for source-independent ingestion."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DataRecord:
    source: str
    payload: dict[str, Any]
    source_record_id: str | None = None
