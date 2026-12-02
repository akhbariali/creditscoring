"""CSV, JSON, and XML readers. Values are preserved as supplied by the source."""
import csv
import json
from pathlib import Path
from typing import Any, Iterator
from xml.etree.ElementTree import ParseError

from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import iterparse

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
        reader = csv.DictReader(file, strict=True)
        try:
            headers = reader.fieldnames
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV header near line {reader.line_num}.") from exc
        if not headers:
            raise ValueError("CSV file must contain a header row.")
        # Common exported CSV index (including Kaggle): give its unnamed column
        # a stable generic identifier; all named source fields remain unchanged.
        if reader.fieldnames[0] == "" and not {"id", "Id"}.intersection(reader.fieldnames):
            reader.fieldnames[0] = "id"
        if len(set(reader.fieldnames)) != len(reader.fieldnames) or any(not name.strip() for name in reader.fieldnames):
            raise ValueError("CSV headers must be unique and nonempty.")
        try:
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"CSV line {reader.line_num}: row length does not match the header.")
                yield _record(dict(row), "csv")
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV near line {reader.line_num}.") from exc


def unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON object keys must be unique.")
    return result


def _invalid_constant(_):
    raise ValueError("JSON numbers must be finite.")


def read_json(path: str | Path) -> Iterator[DataRecord]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file, object_pairs_hook=unique_json_object, parse_constant=_invalid_constant)

    if isinstance(data, dict) and isinstance(data.get("data"), list):
        rows = data["data"]
    elif isinstance(data, list):
        rows = data
    else:
        rows = [data]

    for row in rows:
        yield _record(row, "json")


def read_xml(path: str | Path) -> Iterator[DataRecord]:
    def payload(element):
        fields = {}
        for child in element:
            if child.tag in fields:
                raise ValueError("XML record fields must be unique.")
            fields[child.tag] = payload(child) if len(child) else child.text
        if not fields and element.text and element.text.strip():
            raise ValueError("XML records must contain child elements representing fields.")
        return fields

    with Path(path).open("rb") as file:
        depth = 0
        try:
            for event, element in iterparse(file, events=("start", "end"), forbid_dtd=True):
                if event == "start":
                    depth += 1
                    if depth == 1:
                        root = element
                        record_depth = 1 if root.tag in {"applicant", "record", "loan"} else 2
                    continue
                if depth == record_depth:
                    yield _record(payload(element), "xml")
                    if depth == 2:
                        root.remove(element)
                depth -= 1
        except (ParseError, DefusedXmlException) as exc:
            raise ValueError(f"Invalid XML: {exc}") from exc


def read_records(source: str, path: str | Path) -> Iterator[DataRecord]:
    readers = {"csv": read_csv, "json": read_json, "xml": read_xml}
    try:
        reader = readers[source.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported source '{source}'. Choose csv, json, or xml.") from exc
    yield from reader(path)
