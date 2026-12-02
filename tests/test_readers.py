import json
from pathlib import Path

import pytest

from credit_scoring.ingestion.readers import read_csv, read_json, read_xml, read_records


def test_read_csv(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text("Id,Income\n1,2500\n2,\n", encoding="utf-8")
    rows = list(read_csv(path))
    assert len(rows) == 2
    assert rows[0].source_record_id == "1"
    assert rows[1].payload["Income"] is None


def test_read_json_supports_list_and_data_wrapper(tmp_path: Path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"data": [{"id": 7, "income": 100}]}), encoding="utf-8")
    rows = list(read_json(path))
    assert rows[0].source_record_id == "7"
    assert rows[0].payload["income"] == 100


def test_read_xml(tmp_path: Path):
    path = tmp_path / "data.xml"
    path.write_text("<applicants><applicant><id>9</id><income>500</income></applicant></applicants>", encoding="utf-8")
    rows = list(read_xml(path))
    assert rows[0].source_record_id == "9"
    assert rows[0].payload["income"] == "500"


def test_reject_unsupported_source(tmp_path: Path):
    with pytest.raises(ValueError):
        list(read_records("parquet", tmp_path / "x"))


def test_unnamed_csv_index_and_malformed_rows(tmp_path):
    path = tmp_path / 'kaggle.csv'
    path.write_text(',SeriousDlqin2yrs,age\n1,0,45\n')
    row = list(read_csv(path))[0]
    assert row.source_record_id == '1'
    assert row.payload['age'] == '45'
    for content in ['id,id\n1,2\n', 'id,age\n1,2,3\n', 'id,age\n1\n']:
        path.write_text(content)
        with pytest.raises(ValueError):
            list(read_csv(path))
