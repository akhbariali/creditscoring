"""CSV, JSON, and XML readers. Values are preserved as supplied by the source."""
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterator

from .models import DataRecord


def _record(payload: Any, source: str) -> DataRecord:
    if not isinstance(payload, dict):
        raise ValueError(f"{source} record must be an object/dictionary.")
    cleaned = {str(k): (None if v == "" else v) for k, v in payload.items()}
    source_id = cleaned.get("id", cleaned.get("Id"))
    return DataRecord(
        source=source,
        payload=cleaned,
        source_record_id=None if source_id is None else str(source_id),
    )


def read_csv(path: str | Path) -> Iterator[DataRecord]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("CSV file must contain a header row.")
        # Common exported CSV index (including Kaggle): give its unnamed column
        # a stable generic identifier; all named source fields remain unchanged.
        if reader.fieldnames[0] == "" and not {"id", "Id"}.intersection(reader.fieldnames):
            reader.fieldnames[0] = "id"
        if len(set(reader.fieldnames)) != len(reader.fieldnames) or any(not name.strip() for name in reader.fieldnames):
            raise ValueError("CSV headers must be unique and nonempty.")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("CSV row length does not match the header.")
            yield _record(dict(row), "csv")


def read_json(path: str | Path) -> Iterator[DataRecord]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict) and isinstance(data.get("data"), list):
        rows = data["data"]
    elif isinstance(data, list):
        rows = data
    else:
        rows = [data]

    for row in rows:
        yield _record(row, "json")


def read_xml(path: str | Path) -> Iterator[DataRecord]:
    tree = ET.parse(path)
    root = tree.getroot()
    elements = list(root) if list(root) else [root]

    for element in elements:
        payload: dict[str, Any] = {}
        for child in list(element):
            value: Any = child.text
            if list(child):
                value = {nested.tag: nested.text for nested in list(child)}
            payload[child.tag] = value
        if not payload and element.text and element.text.strip():
            raise ValueError("XML records must contain child elements representing fields.")
        yield _record(payload, "xml")


def read_records(source: str, path: str | Path) -> Iterator[DataRecord]:
    readers = {"csv": read_csv, "json": read_json, "xml": read_xml}
    try:
        reader = readers[source.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported source '{source}'. Choose csv, json, or xml.") from exc
    yield from reader(path)
