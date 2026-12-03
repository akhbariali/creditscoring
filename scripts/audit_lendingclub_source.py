"""Audit complete accepted-loan ZIP snapshots without exporting borrower rows.

Preserves originals; temporary header-first projections reuse the canonical
validator. Reports contain aggregate categories only and never generate labels.
"""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import zipfile

from credit_scoring.ingestion.lendingclub import NUMERIC_FIELDS, TEXT_FIELDS, funding_month, lendingclub
from credit_scoring.validation.datasets import identifier, quality_report, scan

REQUIRED = {*NUMERIC_FIELDS, *TEXT_FIELDS, 'issue_d', 'loan_status'}
PROSPECTUS = 'Notes offered by Prospectus (https://www.lendingclub.com/info/prospectus.action)'
SECTION = 'Loans that do not meet the credit policy'
FOOTER = re.compile(r'Total amount funded in policy code [12]: [0-9]+(?:\.[0-9]+)?')
STATUSES = {'Fully Paid', 'Charged Off', 'Current', 'Default', 'Issued', 'In Grace Period',
            'Late (16-30 days)', 'Late (31-120 days)',
            'Does not meet the credit policy. Status:Fully Paid',
            'Does not meet the credit policy. Status:Charged Off',
            'Does not meet the credit policy.  Status:Fully Paid',
            'Does not meet the credit policy.  Status:Charged Off',
            'Does not meet the credit policy.  Status:Current'}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def audit_archive(path, directory, identities):
    path = Path(path)
    before = digest(path)
    counts = dict(status=Counter(), funding_month=Counter(), policy_code=Counter(),
                  source_section=Counter(), missing=Counter(), metadata=Counter())
    rows = 0
    projection = Path(directory) / 'projection.csv'
    with zipfile.ZipFile(path) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        if len(members) != 1 or not members[0].filename.lower().endswith('.csv'):
            raise ValueError('Expected exactly one CSV member; split other archive layouts explicitly.')
        member = members[0]
        if member.file_size > 1024**3:
            raise ValueError('CSV member exceeds the 1 GiB audit limit.')
        with archive.open(member) as binary, io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as stream, projection.open('w', encoding='utf-8', newline='') as prepared:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if header == [PROSPECTUS]:
                counts['metadata']['prospectus_preamble'] += 1
                header = next(reader, [])
            if not REQUIRED <= set(header) or len(header) != len(set(header)) or any(not name.strip() for name in header):
                raise ValueError('Missing required source columns or ambiguous headers.')
            fields = sorted(REQUIRED | ({'id', 'member_id'} & set(header)))
            writer = csv.DictWriter(prepared, fieldnames=fields)
            writer.writeheader()
            section, footer = 'standard', False
            for row in reader:
                if not row or not any(value.strip() for value in row):
                    counts['metadata']['blank_records'] += 1
                    continue
                if row == [SECTION] and not footer and section == 'standard':
                    section = 'does_not_meet_credit_policy'
                    counts['metadata']['policy_section_marker'] += 1
                    continue
                if len(row) == 1 and FOOTER.fullmatch(row[0]):
                    footer = True
                    counts['metadata']['funding_total_footer'] += 1
                    continue
                if footer or len(row) != len(header):
                    raise ValueError(f'Unexpected record shape near CSV physical line {reader.line_num}; audit stopped.')
                payload = dict(zip(header, row))
                writer.writerow({name: payload[name] for name in fields})
                rows += 1
                counts['source_section'][section] += 1
                status = payload['loan_status'].strip()
                counts['status'][status if status in STATUSES else '__unexpected__'] += 1
                policy = payload.get('policy_code', '').strip()
                counts['policy_code'][policy if policy in ('1', '2') else '__missing_or_unexpected__'] += 1
                counts['missing'].update(name for name, value in payload.items() if not value.strip())
                try:
                    month = funding_month(payload['issue_d']).strftime('%Y-%m')
                except ValueError:
                    month = '__invalid__'
                counts['funding_month'][month] += 1
                for kind in ('id', 'member_id'):
                    try:
                        value = identifier(payload.get(kind), kind)
                    except ValueError:
                        counts['metadata'][f'invalid_{kind}'] += 1
                        continue
                    if value is not None:
                        hashed = hashlib.sha256(value.encode()).digest()
                        identities.execute('''INSERT INTO identities (kind, digest, occurrences) VALUES (?, ?, 1)
                            ON CONFLICT(kind, digest) DO UPDATE SET occurrences=occurrences+1''', (kind, hashed))
    quality = quality_report()
    canonical = dict(borrower_ids_present=0, application_timestamps_present=0,
                     feature_timestamp_pairs_present=0, binary_targets_present=0,
                     origination_months_present=0, outcome_statuses_present=0)
    for _, record in scan('csv', projection, lendingclub, {}, quality):
        canonical['borrower_ids_present'] += record.borrower_id is not None
        canonical['application_timestamps_present'] += record.application_timestamp is not None
        canonical['feature_timestamp_pairs_present'] += sum(
            value.feature_observed_at is not None and value.feature_available_at is not None
            for value in record.feature_provenance.values())
        canonical['binary_targets_present'] += record.target is not None
        canonical['origination_months_present'] += record.origination_month is not None
        canonical['outcome_statuses_present'] += record.outcome_status is not None
    if before != digest(path):
        raise ValueError('Source archive changed during audit.')
    # Canonical error examples may contain parser/source values: retain counts only.
    quality.pop('examples')
    return dict(archive=path.name, sha256=before, member=member.filename,
                uncompressed_bytes=member.file_size, columns=header, rows=rows,
                raw_aggregates=counts, canonical_validation=quality, canonical_coverage=canonical)


def audit_archives(paths):
    with tempfile.TemporaryDirectory(prefix='credit-lendingclub-audit-') as directory, closing(
        sqlite3.connect(Path(directory) / 'identity-index.db')
    ) as identities:
        identities.execute('PRAGMA cache_size=-2048')
        identities.execute('''CREATE TABLE identities (kind TEXT, digest BLOB, occurrences INTEGER NOT NULL,
                              PRIMARY KEY (kind,digest)) WITHOUT ROWID''')
        files = [audit_archive(path, directory, identities) for path in paths]
        coverage = {}
        for kind in ('id', 'member_id'):
            unique, present, repeated = identities.execute('''SELECT count(*), coalesce(sum(occurrences),0),
                count(*) FILTER (WHERE occurrences > 1) FROM identities WHERE kind=?''', (kind,)).fetchone()
            coverage[kind] = dict(distinct=unique, populated_rows=present,
                                  repeated_identities=repeated, rows_beyond_first=present - unique)
    return dict(schema_version=1, files=files, total_rows=sum(file['rows'] for file in files),
                source_identity_coverage=coverage,
                temporal_training_readiness='not_established',
                limitations=['Snapshot statuses do not define fixed-horizon binary outcomes.',
                             'Funding months are not application or decision timestamps.',
                             'Feature observation/availability and target maturity are not supplied.',
                             'Populated member IDs do not independently verify borrower identity resolution.',
                             'No performance-event history, source revision history or verified freeze is inferred.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True, help='New aggregate JSON report; never overwritten.')
    args = parser.parse_args()
    report = audit_archives(args.archives)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(total_rows=report['total_rows'], archives=len(report['files']),
                          validation_errors=sum(file['canonical_validation']['errors'] for file in report['files']))))


if __name__ == '__main__':
    main()
