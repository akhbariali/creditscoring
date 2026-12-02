"""Reference point-in-time contract and borrower-disjoint temporal split."""
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite


def utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('Timestamps must be timezone-aware.')
    return value.astimezone(timezone.utc)


def require_text(*values: str) -> None:
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError('Identifiers and feature source must be nonempty strings.')


@dataclass(frozen=True)
class Application:
    application_id: str
    borrower_id: str
    application_timestamp: datetime
    target_observation_window_start: datetime
    target_observation_window_end: datetime
    target_maturity_timestamp: datetime
    target: int

    def __post_init__(self):
        require_text(self.application_id, self.borrower_id)
        applied, start, end, maturity = map(utc, (
            self.application_timestamp, self.target_observation_window_start,
            self.target_observation_window_end, self.target_maturity_timestamp,
        ))
        if not applied <= start < end <= maturity:
            raise ValueError('Target window and maturity must follow the application in order.')
        if type(self.target) is not int or self.target not in (0, 1):
            raise ValueError('A finalized target must be binary.')


@dataclass(frozen=True)
class Feature:
    application_id: str
    feature_name: str
    feature_observation_timestamp: datetime
    feature_availability_timestamp: datetime
    feature_source: str
    feature_value: float | None


def validate_snapshot(application: Application, features: list[Feature], expected_names: set[str]) -> None:
    """Validate a materialized snapshot after the as-of join selects source versions."""
    applied = utc(application.application_timestamp)
    names = set()
    for feature in features:
        require_text(feature.application_id, feature.feature_name, feature.feature_source)
        if (feature.application_id != application.application_id
                or feature.feature_name in names or feature.feature_name not in expected_names):
            raise ValueError('Features must match the application and have unique, approved names.')
        observed = utc(feature.feature_observation_timestamp)
        available = utc(feature.feature_availability_timestamp)
        if not observed <= available < applied:
            raise ValueError('Feature observation and availability must precede application.')
        value = feature.feature_value
        if value is not None and (type(value) not in (int, float) or not isfinite(value)):
            raise ValueError('Feature values must be finite numeric values or explicit nulls.')
        names.add(feature.feature_name)
    if names != expected_names:
        raise ValueError('Snapshot is missing required feature rows.')


def temporal_split(applications: list[Application], windows, as_of: datetime):
    """Use half-open train/validation/test windows. Return rows and exclusion reasons."""
    names = ('train', 'validation', 'test')
    bounds = [(utc(start), utc(end)) for start, end in windows]
    freeze = utc(as_of)
    if (len(bounds) != len(names) or any(start >= end for start, end in bounds)
            or any(left[1] > right[0] for left, right in zip(bounds, bounds[1:]))
            or bounds[-1][1] > freeze):
        raise ValueError('Expected three ordered, disjoint, nonempty windows ending by as_of.')
    deadlines = (bounds[1][0], bounds[2][0], freeze)

    partitions = {name: [] for name in names}
    excluded, owners, seen = {}, {}, set()
    for app in sorted(applications, key=lambda row: utc(row.application_timestamp)):
        if app.application_id in seen:
            raise ValueError('Duplicate application ID.')
        seen.add(app.application_id)
        applied = utc(app.application_timestamp)
        for name, (start, end), deadline in zip(names, bounds, deadlines):
            if start <= applied < end:
                if app.borrower_id in owners and owners[app.borrower_id] != name:
                    excluded[app.application_id] = 'borrower_in_earlier_partition'
                elif utc(app.target_maturity_timestamp) > deadline:
                    excluded[app.application_id] = 'target_not_mature_by_deadline'
                else:
                    owners[app.borrower_id] = name
                    partitions[name].append(app)
                break
        else:
            excluded[app.application_id] = 'outside_partition_windows'
    return partitions, excluded
