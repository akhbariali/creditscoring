"""Synthetic provider wrappers verify full-source audits without private outputs."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest

spec = importlib.util.spec_from_file_location('lendingclub_audit', Path(__file__).resolve().parents[1] / 'scripts/audit_lendingclub_source.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def row(**updates):
    return dict(id='PRIVATE-LOAN', member_id='PRIVATE-BORROWER', annual_inc='60000',
                dti='12', revol_util='80%', delinq_2yrs='0', open_acc='4', revol_bal='1000',
                home_ownership='RENT', purpose='other', issue_d='Dec-2011', loan_status='Fully Paid',
                policy_code='1', desc='PRIVATE-FREE-TEXT', **updates)


def archive(tmp_path, name, rows, *, preamble=True, extra=None):
    path = tmp_path / name
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    if preamble:
        writer.writerow([audit.PROSPECTUS])
    header = list(row())
    writer.writerow(header)
    for payload in rows:
        if payload == 'section':
            writer.writerow([audit.SECTION])
        else:
            writer.writerow([payload[field] for field in header])
    if extra is not None:
        writer.writerow(extra)
    writer.writerow(['Total amount funded in policy code 1: 10000'])
    writer.writerow(['Total amount funded in policy code 2: 0'])
    with zipfile.ZipFile(path, 'w') as package:
        package.writestr('fixture.csv', stream.getvalue())
    return path


def test_audit_keeps_policy_section_and_never_derives_labels_or_exports_values(tmp_path):
    first = row()
    second = {**row(), 'id': 'PRIVATE-SECOND', 'loan_status': 'Does not meet the credit policy.  Status:Charged Off'}
    path = archive(tmp_path, 'source.zip', [first, 'section', second])
    before = path.read_bytes()
    result = audit.audit_archives([path])
    file = result['files'][0]
    assert result['total_rows'] == 2
    assert file['raw_aggregates']['source_section'] == {'standard': 1, 'does_not_meet_credit_policy': 1}
    assert file['raw_aggregates']['policy_code'] == {'1': 2}
    assert file['canonical_validation']['outcomes'] == {'unlabeled': 2}
    assert file['canonical_coverage']['binary_targets_present'] == 0
    assert file['canonical_coverage']['application_timestamps_present'] == 0
    assert file['canonical_validation']['errors'] == 0
    assert result['source_identity_coverage']['member_id']['rows_beyond_first'] == 1
    assert 'PRIVATE' not in json.dumps(result)
    assert before == path.read_bytes()


def test_audit_counts_raw_id_overlap_without_claiming_identity_resolution(tmp_path):
    one = archive(tmp_path, 'one.zip', [row()], preamble=False)
    two = archive(tmp_path, 'two.zip', [row()], preamble=False)
    result = audit.audit_archives([one, two])
    assert result['source_identity_coverage']['id'] == dict(distinct=1, populated_rows=2,
                                                          repeated_identities=1, rows_beyond_first=1)
    assert result['temporal_training_readiness'] == 'not_established'


def test_audit_reports_adapter_failures_and_buckets_unexpected_statuses(tmp_path):
    bad = {**row(), 'annual_inc': 'PRIVATE-INVALID', 'loan_status': 'PRIVATE-STATUS'}
    result = audit.audit_archives([archive(tmp_path, 'bad.zip', [bad])])
    file = result['files'][0]
    assert file['rows'] == 1 and file['canonical_validation']['errors'] == 1
    assert file['raw_aggregates']['status'] == {'__unexpected__': 1}
    assert 'examples' not in file['canonical_validation']
    assert 'PRIVATE' not in json.dumps(result)


@pytest.mark.parametrize('metadata', [['unrecognized provider text'], ['truncated', 'record']])
def test_audit_never_silently_discards_unrecognized_short_records(tmp_path, metadata):
    with pytest.raises(ValueError, match='Unexpected record shape'):
        audit.audit_archives([archive(tmp_path, 'unknown.zip', [row()], extra=metadata)])


def test_audit_rejects_multiple_members_and_records_after_footer(tmp_path):
    path = archive(tmp_path, 'multi.zip', [row()])
    with zipfile.ZipFile(path, 'a') as package:
        package.writestr('second.csv', 'id\n')
    with pytest.raises(ValueError, match='exactly one'):
        audit.audit_archives([path])
    path = archive(tmp_path, 'after-footer.zip', [row()])
    with zipfile.ZipFile(path) as package:
        content = package.read('fixture.csv').decode()
    content += ','.join(row().values()) + '\n'
    with zipfile.ZipFile(path, 'w') as package:
        package.writestr('fixture.csv', content)
    with pytest.raises(ValueError, match='Unexpected record shape'):
        audit.audit_archives([path])
