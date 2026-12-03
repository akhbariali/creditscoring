"""Dataset-aware row validation and aggregate data-quality reports."""
from collections import Counter
from contextlib import closing
import sqlite3
from tempfile import TemporaryDirectory
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path

from ..ingestion.readers import read_records, unique_json_object
from ..schemas import COUNTS, DELINQUENCIES, FEATURES, TARGET
from ..schemas.records import ApplicationRecord

# Review thresholds flag records for inspection. Values are retained unchanged.
OUTLIERS = {'MonthlyIncome': 100000, 'DebtRatio': 10, 'RevolvingUtilizationOfUnsecuredLines': 2}
IDS = {'id', 'Id'}


def nullable(value):
    return None if value is None or (isinstance(value, str) and not value.strip()) else value


def numeric(value, field, *, integer=False, required=False, nonnegative=True):
    value = nullable(value)
    if value is None:
        if required:
            raise ValueError(f'{field}: value is required')
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f'{field}: expected a number')
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise ValueError(f'{field}: expected a number') from exc
    if not number.is_finite() or not math.isfinite(float(number)) or (nonnegative and number < 0):
        raise ValueError(f'{field}: expected a finite {"nonnegative " if nonnegative else ""}number')
    if integer and (number != number.to_integral_value() or abs(number) > 2**53):
        raise ValueError(f'{field}: expected a whole number within the exact numeric range')
    return int(number) if integer else float(number)


def identifier(value, field):
    value = nullable(value)
    if value is None:
        return None
    if type(value) not in (str, int):
        raise ValueError(f'{field}: expected a string or integer identifier')
    result = str(value).strip()
    if '\x00' in result or len(result.encode()) > 256:
        raise ValueError(f'{field}: identifier contains an invalid character or exceeds 256 bytes')
    return result


def require_fields(payload, fields):
    missing = sorted(set(fields) - payload.keys())
    if missing:
        raise ValueError(f'missing columns: {", ".join(missing)}')


def give_me_some_credit(payload, warnings):
    require_fields(payload, FEATURES)
    extra = sorted(payload.keys() - set(FEATURES) - {TARGET} - IDS)
    if extra or IDS <= payload.keys():
        raise ValueError(f'unexpected or ambiguous columns: {", ".join(extra or sorted(IDS))}')
    features = {}
    for field in FEATURES:
        raw = payload[field]
        value = numeric(None if raw == 'NA' else raw, field, integer=field in (*COUNTS, 'age'))
        if field == 'age' and value is not None and value > 120:
            raise ValueError('age: expected 0 (missing sentinel) or 1–120')
        if (field == 'age' and value == 0) or (field in DELINQUENCIES and value in (96, 98)):
            warnings[f'sentinel:{field}'] += 1
            value = None
        if field in OUTLIERS and value is not None and value > OUTLIERS[field]:
            warnings[f'outlier:{field}'] += 1
        features[field] = value
    target = payload.get(TARGET)
    label = numeric(None if target == 'NA' else target, TARGET, integer=True)
    if label not in (None, 0, 1):
        raise ValueError(f'{TARGET}: expected a binary target or null')
    return ApplicationRecord(
        source_record_id=identifier(payload.get('id', payload.get('Id')), 'id'),
        features=features, target=label,
    )


def column_mapping(path: Path | None) -> dict[str, str]:
    mapping = {} if path is None else json.loads(path.read_text(encoding='utf-8'),
                                                 object_pairs_hook=unique_json_object)
    if (not isinstance(mapping, dict) or any(
        not key.strip() or '\x00' in key or not isinstance(value, str) or not value.strip() or '\x00' in value
        for key, value in mapping.items()
    ) or len(set(mapping.values())) != len(mapping)):
        raise ValueError('Column mapping must be a JSON object with distinct nonempty destination names.')
    return mapping


def scan(source, path, adapter, mapping, report):
    """Yield canonical rows. A report with any errors must block publication."""
    # Temporary on-disk indexes bound RAM independently of dataset row count.
    with TemporaryDirectory(prefix='credit-duplicates-') as directory, closing(
        sqlite3.connect(Path(directory) / 'duplicates.db')
    ) as index:
        index.execute('PRAGMA cache_size = -2048')
        index.execute('CREATE TABLE ids (value TEXT PRIMARY KEY) WITHOUT ROWID')
        index.execute('CREATE TABLE digests (value BLOB PRIMARY KEY) WITHOUT ROWID')
        seen_columns = set()
        rows = read_records(source, path)
        while True:
            position = report['read'] + 1
            try:
                raw = next(rows)
            except StopIteration:
                break
            except (OSError, ValueError) as exc:
                add_error(report, position, str(exc))
                return
            report['read'] += 1
            seen_columns.update(mapping.keys() & raw.payload.keys())
            warnings = Counter()
            try:
                payload = {mapping.get(key, key): value for key, value in raw.payload.items()}
                if len(payload) != len(raw.payload):
                    raise ValueError('multiple source fields map to one destination')
                row = adapter(payload, warnings)
                comparable = row.model_dump_json(exclude={'source_record_id'})
                digest = hashlib.sha256(comparable.encode()).digest()
                if row.source_record_id is not None and index.execute(
                    'SELECT 1 FROM ids WHERE value = ?', (row.source_record_id,)).fetchone():
                    raise ValueError('duplicate source record ID')
                if index.execute('SELECT 1 FROM digests WHERE value = ?', (digest,)).fetchone():
                    if row.source_record_id is None:
                        raise ValueError('duplicate normalized record without a source ID')
                    warnings['repeated_payload'] += 1
                if row.source_record_id is not None:
                    index.execute('INSERT INTO ids (value) VALUES (?)', (row.source_record_id,))
                index.execute('INSERT OR IGNORE INTO digests (value) VALUES (?)', (digest,))
            except ValueError as exc:
                add_error(report, position, str(exc))
                continue
            report['valid'] += 1
            report['warnings'].update(warnings)
            report['missing'].update(name for name, value in row.features.items() if value is None)
            report['outcomes']['unlabeled' if row.target is None else str(row.target)] += 1
            yield position, row
        if not report['read']:
            add_error(report, None, 'source contains no records')
        if missing := mapping.keys() - seen_columns:
            add_error(report, None, f'mapped source columns not found: {", ".join(sorted(missing))}')


def add_error(report, position, message):
    report['errors'] += 1
    # Prevent error reports from retaining arbitrary source values or oversized messages.
    if len(report['examples']) < 50:
        report['examples'].append(dict(record=position, message=message.splitlines()[0][:240]))


def quality_report():
    return dict(read=0, valid=0, errors=0, examples=[], missing=Counter(),
                warnings=Counter(), outcomes=Counter())
