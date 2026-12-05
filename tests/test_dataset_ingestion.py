import csv
import json
from xml.etree.ElementTree import Element, SubElement, tostring

import pytest

from credit_scoring.schemas import FEATURES, TARGET

pytest.importorskip('pydantic')
from credit_scoring.validation.datasets import column_mapping, give_me_some_credit, quality_report, scan


def gmsc_row(**overrides):
    return {**dict.fromkeys(FEATURES, 1), 'id': '001', TARGET: 0, **overrides}


def test_mapped_csv_json_xml_normalize_to_same_record(tmp_path):
    payload = gmsc_row(age=0, MonthlyIncome=100001, NumberOfTimes90DaysLate=96)
    payload['annual'] = payload.pop('MonthlyIncome')
    mapping = {'annual': 'MonthlyIncome'}
    results = []
    for source in ('csv', 'json', 'xml'):
        path = tmp_path / source
        if source == 'csv':
            with path.open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(payload))
                writer.writeheader()
                writer.writerow(payload)
        elif source == 'json':
            path.write_text(json.dumps({'data': [payload]}))
        else:
            root = Element('applicants')
            row = SubElement(root, 'applicant')
            for key, value in payload.items():
                SubElement(row, key).text = str(value)
            path.write_bytes(tostring(root))
        report = quality_report()
        [(position, row)] = scan(source, path, give_me_some_credit, mapping, report)
        assert position == 1
        assert report['errors'] == 0
        assert report['warnings'] == {
            'sentinel:age': 1, 'sentinel:NumberOfTimes90DaysLate': 1, 'outlier:MonthlyIncome': 1,
        }
        assert report['missing'] == {'age': 1, 'NumberOfTimes90DaysLate': 1}
        results.append(row)
    assert results[0] == results[1] == results[2]
    assert results[0].application_timestamp is results[0].borrower_id is None


def test_mapping_rejects_duplicate_source_and_destination_names(tmp_path):
    path = tmp_path / 'mapping.json'
    for data in ('{"source":"age","source":"MonthlyIncome"}', '{"one":"age","two":"age"}'):
        path.write_text(data)
        with pytest.raises(ValueError):
            column_mapping(path)


def test_reports_invalid_columns_types_targets_and_duplicates(tmp_path):
    path = tmp_path / 'records.json'
    path.write_text(json.dumps([
        gmsc_row(),
        gmsc_row(),
        gmsc_row(id='other'),
        gmsc_row(id='bad', age=121),
        gmsc_row(id='bad', DebtRatio='Infinity'),
        gmsc_row(id='bad', NumberOfDependents=1.5),
        gmsc_row(id='bad', SeriousDlqin2yrs=2),
        gmsc_row(id='bad', MonthlyIncome=False),
        gmsc_row(id='bad', unexpected=0),
        {'id': 'bad'},
    ]))
    report = quality_report()
    assert len(list(scan('json', path, give_me_some_credit, {}, report))) == 2
    assert report['read'] == 10 and report['errors'] == 8
    assert report['warnings']['repeated_payload'] == 1
    assert report['examples'][0] == {'record': 2, 'message': 'duplicate source record ID'}


def test_gmsc_na_marker_is_missing_without_accepting_nonfinite_values(tmp_path):
    source = tmp_path / 'fixture.json'
    source.write_text(json.dumps([gmsc_row(MonthlyIncome='NA', NumberOfDependents='NA'),
                                 gmsc_row(id='2', MonthlyIncome='NaN')]))
    report = quality_report()
    [(_, row)] = scan('json', source, give_me_some_credit, {}, report)
    assert row.features['MonthlyIncome'] is None
    assert report['missing'] == {'MonthlyIncome': 1, 'NumberOfDependents': 1}
    assert report['errors'] == 1


@pytest.mark.parametrize(('source', 'content'), [
    ('csv', 'id,age\n1,"unclosed\n'),
    ('json', '{"age":1,"age":2}'),
    ('xml', '<!DOCTYPE records [<!ENTITY x "test">]><records>&x;</records>'),
    ('xml', '<records><record><age>1</age><age>2</age></record></records>'),
])
def test_bad_files_are_reported(tmp_path, source, content):
    path = tmp_path / 'bad'
    path.write_text(content)
    report = quality_report()
    assert list(scan(source, path, give_me_some_credit, {}, report)) == []
    assert report['errors'] == 1 and report['examples'][0]['record'] == 1


def test_lendingclub_keeps_allowlist_and_does_not_infer_a_target():
    from collections import Counter
    from datetime import date

    from credit_scoring.ingestion.lendingclub import lendingclub

    row = dict(id='L-1', member_id='B-1', issue_d='Dec-2011', loan_status='Charged Off',
               annual_inc='60000', dti='12.1', revol_util='83.7%', delinq_2yrs='0',
               open_acc='4', revol_bal='15000', home_ownership='RENT', purpose='other',
               last_pymnt_d='May-2014', recoveries='123', grade='B', loan_amnt=5000)
    record = lendingclub(row, Counter())
    assert record.origination_month == date(2011, 12, 1)
    assert record.source_record_id == 'L-1' and record.borrower_id == 'B-1'
    assert record.application_timestamp is record.target is None
    assert record.outcome_status == 'Charged Off'
    assert record.features['revol_util'] == pytest.approx(.837)
    assert record.features['dti'] == pytest.approx(.121)
    assert set(record.features).isdisjoint({'recoveries', 'last_pymnt_d', 'grade', 'loan_amnt', 'loan_status'})
    assert lendingclub({**row, 'id': None, 'member_id': ''}, Counter()).borrower_id is None
    with pytest.raises(ValueError, match='funding month'):
        lendingclub({**row, 'issue_d': '2011-12-01'}, Counter())


def test_provenance_requires_paired_aware_timestamps_and_known_features():
    from datetime import datetime, timezone
    from credit_scoring.schemas.records import ApplicationRecord, FeatureProvenance

    observed = datetime(2020, 1, 1, tzinfo=timezone.utc)
    available = datetime(2020, 1, 2, tzinfo=timezone.utc)
    evidence = FeatureProvenance(feature_source='synthetic-bureau',
                                 feature_observed_at=observed, feature_available_at=available)
    assert ApplicationRecord(features={'age': 40}, feature_provenance={'age': evidence})
    for invalid in [dict(feature_observed_at=observed),
                    dict(feature_available_at=available),
                    dict(feature_observed_at=available, feature_available_at=observed),
                    dict(feature_observed_at=datetime(2020, 1, 1), feature_available_at=available)]:
        with pytest.raises(ValueError):
            FeatureProvenance(feature_source='synthetic-bureau', **invalid)
    with pytest.raises(ValueError, match='existing feature'):
        ApplicationRecord(features={'age': 40}, feature_provenance={'unknown': evidence})


def test_disk_duplicate_index_preserves_no_id_and_cross_batch_rules(tmp_path):
    source = tmp_path / 'fixture.json'
    rows = [gmsc_row(id=str(number), MonthlyIncome=number) for number in range(1200)]
    rows += [rows[0], {key: value for key, value in rows[1].items() if key != 'id'},
             {**rows[1], 'id': 'distinct'}]
    source.write_text(json.dumps(rows))
    report = quality_report()
    count = sum(1 for _ in scan('json', source, give_me_some_credit, {}, report))
    assert count == 1201
    assert report['errors'] == 2 and report['warnings']['repeated_payload'] == 1
