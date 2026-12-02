from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from credit_scoring.preprocessing import FEATURES


@pytest.fixture
def design(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import temporal_validation
    return temporal_validation


def date(year, month=1, day=1):
    return datetime(year, month, day, tzinfo=timezone.utc)


def test_as_of_snapshot_rejects_late_reports_backfill_and_duplicates(design):
    app = design.Application('a', 'borrower', date(2020), date(2020), date(2022), date(2022, 2), 0)
    feature = design.Feature('a', 'utilization', date(2019, 12, 1), date(2019, 12, 2), 'bureau', .5)
    names = {'utilization'}
    design.validate_snapshot(app, [feature], names)
    design.validate_snapshot(app, [replace(feature, feature_value=None)], names)
    for invalid in [
        replace(feature, feature_availability_timestamp=date(2020)),
        replace(feature, feature_availability_timestamp=date(2020, 2)),
        replace(feature, feature_observation_timestamp=date(2020, 2)),
        replace(feature, feature_availability_timestamp=datetime(2019, 12, 2)),
        replace(feature, application_id='different'),
        replace(feature, feature_name='target'),
        replace(feature, feature_value=float('inf')),
    ]:
        with pytest.raises(ValueError):
            design.validate_snapshot(app, [invalid], names)
    with pytest.raises(ValueError, match='unique'):
        design.validate_snapshot(app, [feature, feature], names)
    with pytest.raises(ValueError, match='missing'):
        design.validate_snapshot(app, [], names)
    with pytest.raises(ValueError, match='window'):
        replace(app, target_maturity_timestamp=date(2021))
    with pytest.raises(ValueError, match='binary'):
        replace(app, target=2)


def test_temporal_split_enforces_gaps_maturity_and_borrower_isolation(design):
    def app(key, borrower, year, maturity, month=1):
        applied = date(year, month)
        return design.Application(key, borrower, applied, applied, date(year + 2, month),
                                  maturity, 1)

    windows = [(date(2018), date(2020)), (date(2022), date(2023)), (date(2025), date(2026))]
    rows = [
        app('test', 'third', 2025, date(2027, 2)),
        app('train', 'first', 2019, date(2022)),
        app('repeat', 'first', 2022, date(2025)),
        app('validation', 'second', 2022, date(2025)),
        app('gap', 'gap', 2020, date(2022, 2)),
        app('late_train', 'late train', 2019, date(2022, 2)),
        app('late_validation', 'late val', 2022, date(2025, 2)),
        app('late_test', 'late test', 2025, date(2027, 3)),
        app('same_train', 'first', 2019, date(2021, 3), month=2),
    ]
    partitions, excluded = design.temporal_split(rows, windows, date(2027, 2))
    assert {name: [row.application_id for row in part] for name, part in partitions.items()} == {
        'train': ['train', 'same_train'], 'validation': ['validation'], 'test': ['test'],
    }
    assert excluded == {
        'gap': 'outside_partition_windows', 'repeat': 'borrower_in_earlier_partition',
        **dict.fromkeys(('late_train', 'late_validation', 'late_test'), 'target_not_mature_by_deadline'),
    }
    invalid = [windows[0], (windows[0][1] - timedelta(days=1), windows[1][1]), windows[2]]
    with pytest.raises(ValueError, match='disjoint'):
        design.temporal_split(rows, invalid, date(2027, 2))
    with pytest.raises(ValueError, match='Duplicate'):
        design.temporal_split(rows + rows[:1], windows, date(2027, 2))


def test_financial_exclusions_remove_derived_proxy_paths(applicants, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from investigate_financial_features import CONFIGURATIONS, FinancialPreprocessor

    x = applicants.loc[:, list(FEATURES)]
    for name in 'BCD':
        excluded = CONFIGURATIONS[name]
        output = FinancialPreprocessor(excluded).fit_transform(x)
        changed = x.assign(**dict.fromkeys(excluded, 11))
        transformed = FinancialPreprocessor(excluded).fit_transform(changed)
        pd.testing.assert_frame_equal(output, transformed)
        assert set(output).isdisjoint([*excluded, 'total_late', 'max_late'])
        if name != 'B':
            assert 'estimated_monthly_debt' not in output
        if name == 'D':
            assert set(output) == {'age', 'MonthlyIncome', 'NumberOfDependents',
                                   'income_per_household_member'}
