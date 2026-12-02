"""Adapter for accepted-loan exports with the inspected LendingClub field names."""
from datetime import date
import re

from ..schemas.records import ApplicationRecord
from ..validation.datasets import identifier, nullable, numeric, require_fields

NUMERIC_FIELDS = {
    'annual_inc': (False, 1_200_000),
    'dti': (False, 100),
    'revol_util': (False, 100),
    'delinq_2yrs': (True, None),
    'open_acc': (True, None),
    'revol_bal': (False, None),
}
TEXT_FIELDS = ('home_ownership', 'purpose')
MONTHS = 'jan feb mar apr may jun jul aug sep oct nov dec'.split()


def text(value, field, *, required=False):
    value = nullable(value)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 160 or '\x00' in value:
        raise ValueError(f'{field}: expected nonempty text up to 160 characters')
    return value.strip()


def funding_month(value):
    month = text(value, 'issue_d', required=True)
    try:
        if re.fullmatch(r'\d{4}-\d{2}', month):
            year, number = map(int, month.split('-'))
        else:
            abbreviation, year_text = month.split('-')
            if not re.fullmatch(r'\d{4}', year_text):
                raise ValueError
            year, number = int(year_text), MONTHS.index(abbreviation.lower()) + 1
        return date(year, number, 1)
    except ValueError as exc:
        raise ValueError('issue_d: expected a funding month in Mon-YYYY or YYYY-MM format') from exc


def lendingclub(payload, warnings):
    require_fields(payload, (*NUMERIC_FIELDS, *TEXT_FIELDS, 'issue_d', 'loan_status'))
    features = {}
    for field, (integer, review_above) in NUMERIC_FIELDS.items():
        raw = payload[field]
        percent = field in ('dti', 'revol_util')
        if percent and isinstance(raw, str):
            raw = raw.strip().removesuffix('%')
        value = numeric(raw, field, integer=integer)
        if value is not None and review_above is not None and value > review_above:
            warnings[f'outlier:{field}'] += 1
        features[field] = value / 100 if percent and value is not None else value
    features.update({key: text(payload[key], key) for key in TEXT_FIELDS})
    return ApplicationRecord(
        source_record_id=identifier(payload.get('id'), 'id'),
        borrower_id=identifier(payload.get('member_id'), 'member_id'),
        origination_month=funding_month(payload['issue_d']),
        outcome_status=text(payload['loan_status'], 'loan_status', required=True),
        features=features,
    )
