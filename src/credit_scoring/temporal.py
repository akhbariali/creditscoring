"""Point-in-time contracts, versioned reconstruction and temporal cohorts."""
from collections.abc import Iterable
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
    for app in sorted(applications, key=lambda row: (utc(row.application_timestamp), row.application_id)):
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


@dataclass(frozen=True)
class LabeledApplication(Application):
    """Finalized upstream label evidence, not an outcome-label generator."""
    target_definition_version: str
    outcome_source_version: str
    target_available_at: datetime

    def __post_init__(self):
        super().__post_init__()
        require_text(self.target_definition_version, self.outcome_source_version)
        if utc(self.target_available_at) < utc(self.target_maturity_timestamp):
            raise ValueError('Finalized target availability must not precede maturity.')


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    source: str
    definition_version: str
    transformation_version: str

    def __post_init__(self):
        require_text(self.name, self.source, self.definition_version, self.transformation_version)
        if self.name in {'target', 'SeriousDlqin2yrs', 'loan_status', 'outcome_status'}:
            raise ValueError('Outcome fields cannot be approved features.')


@dataclass(frozen=True)
class FeatureObservation:
    borrower_id: str
    feature_name: str
    feature_source: str
    source_record_id: str
    source_record_version: str
    feature_definition_version: str
    transformation_version: str
    feature_observation_timestamp: datetime | None
    feature_availability_timestamp: datetime | None
    feature_value: float | None

    def __post_init__(self):
        require_text(self.borrower_id, self.feature_name, self.feature_source,
                     self.source_record_id, self.source_record_version,
                     self.feature_definition_version, self.transformation_version)
        observed, available = self.feature_observation_timestamp, self.feature_availability_timestamp
        if observed is not None:
            utc(observed)
        if available is not None:
            utc(available)
        if observed is not None and available is not None and utc(observed) > utc(available):
            raise ValueError('Observation must not follow availability.')
        if self.feature_value is not None and (
            type(self.feature_value) not in (int, float) or not isfinite(self.feature_value)
        ):
            raise ValueError('Feature values must be finite numeric values or explicit nulls.')


def add_months(value: datetime, months: int) -> datetime:
    """Calendar-month horizon: clip the day to the destination month's last day."""
    from calendar import monthrange
    year, month = divmod(value.year * 12 + value.month - 1 + months, 12)
    return value.replace(year=year, month=month + 1,
                         day=min(value.day, monthrange(year, month + 1)[1]))


@dataclass(frozen=True)
class DatasetContract:
    features: tuple[FeatureSpec, ...]
    target_definition_version: str
    performance_window_months: int
    reporting_lag_days: int
    windows: tuple[tuple[datetime, datetime], ...]
    as_of: datetime

    def __post_init__(self):
        require_text(self.target_definition_version)
        if not self.features or any(not isinstance(spec, FeatureSpec) for spec in self.features):
            raise ValueError('A nonempty approved feature registry is required.')
        if len({spec.name for spec in self.features}) != len(self.features):
            raise ValueError('Approved feature names must be unique.')
        if (type(self.performance_window_months) is not int or self.performance_window_months <= 0
                or type(self.reporting_lag_days) is not int or self.reporting_lag_days < 0):
            raise ValueError('Specify a positive month horizon and nonnegative reporting lag.')
        temporal_split([], self.windows, self.as_of)


class ObservationIndex:
    """Immutable input history indexed by borrower, approved feature and availability."""

    def __init__(self, observations: Iterable[FeatureObservation], specs: tuple[FeatureSpec, ...]):
        from collections import Counter, defaultdict
        self.rows = defaultdict(list)
        self.times = {}
        self.counts = Counter()
        self.unknown_availability = set()
        registry = {spec.name: spec for spec in specs}
        versions, arrivals = set(), set()
        for row in observations:
            self.counts['input'] += 1
            identity = (row.borrower_id, row.feature_name, row.feature_source, row.source_record_id)
            if (*identity, row.source_record_version) in versions:
                raise ValueError('Duplicate source record version; history must be immutable.')
            versions.add((*identity, row.source_record_version))
            spec = registry.get(row.feature_name)
            if spec is None or row.feature_source != spec.source:
                self.counts['unapproved_feature_or_source'] += 1
                continue
            if row.feature_observation_timestamp is None or row.feature_availability_timestamp is None:
                self.counts['unknown_timestamps'] += 1
            if row.feature_availability_timestamp is None:
                self.unknown_availability.add((row.borrower_id, row.feature_name))
                continue
            arrival = (*identity, utc(row.feature_availability_timestamp))
            if arrival in arrivals:
                raise ValueError('Source versions with identical availability have ambiguous ordering.')
            arrivals.add(arrival)
            self.rows[(row.borrower_id, row.feature_name)].append(row)
            self.counts['indexed'] += 1
        for key, rows in self.rows.items():
            rows.sort(key=lambda row: utc(row.feature_availability_timestamp))
            self.times[key] = [utc(row.feature_availability_timestamp) for row in rows]

    def snapshot(self, application: Application, specs: tuple[FeatureSpec, ...]):
        from bisect import bisect_left
        from itertools import islice
        selected = {}
        for spec in specs:
            key = (application.borrower_id, spec.name)
            if key in self.unknown_availability:
                return None, f'unknown_availability:{spec.name}'
            rows = self.rows.get(key, ())
            end = bisect_left(self.times.get(key, ()), utc(application.application_timestamp))
            # ponytail: scans one borrower's eligible history; use a database sweep
            # when repeated applications with long histories exceed cohort memory/time.
            heads = {}
            for row in islice(rows, end):
                heads[row.source_record_id] = row
            if any(row.feature_observation_timestamp is None for row in heads.values()):
                return None, f'unknown_observation:{spec.name}'
            candidates = [row for row in heads.values()
                          if row.feature_definition_version == spec.definition_version
                          and row.transformation_version == spec.transformation_version]
            if not candidates:
                return None, f'missing_feature:{spec.name}'
            latest = max((utc(row.feature_observation_timestamp),
                          utc(row.feature_availability_timestamp)) for row in candidates)
            winners = [row for row in candidates if (
                utc(row.feature_observation_timestamp), utc(row.feature_availability_timestamp)
            ) == latest]
            if len(winners) != 1:
                return None, f'ambiguous_feature:{spec.name}'
            selected[spec.name] = winners[0]
        # Reuse the materialized-snapshot checks from the original design.
        validate_snapshot(application, [Feature(
            application.application_id, name, row.feature_observation_timestamp,
            row.feature_availability_timestamp, row.feature_source, row.feature_value,
        ) for name, row in selected.items()], {spec.name for spec in specs})
        return selected, None


def build_temporal_dataset(applications: Iterable[LabeledApplication],
                           observations: Iterable[FeatureObservation], contract: DatasetContract) -> dict:
    """Reconstruct as-known features, then export mature borrower-isolated cohorts.

    Inputs are explicit, finalized upstream labels and immutable feature versions.
    No source-label inference, imputation, model fitting or policy selection occurs.
    """
    from collections import Counter
    from dataclasses import asdict
    from datetime import timedelta

    applications = list(applications)
    index = ObservationIndex(observations, contract.features)
    names = ('train', 'validation', 'test')
    deadlines = (utc(contract.windows[1][0]), utc(contract.windows[2][0]), utc(contract.as_of))
    excluded, eligible, seen = {}, [], set()
    for app in applications:
        if not isinstance(app, LabeledApplication):
            raise ValueError('Finalized applications must include versioned target provenance.')
        if app.application_id in seen:
            raise ValueError('Duplicate application ID.')
        seen.add(app.application_id)
        if app.target_definition_version != contract.target_definition_version:
            excluded[app.application_id] = 'target_definition_mismatch'
        elif utc(app.target_observation_window_end) != add_months(
            utc(app.target_observation_window_start), contract.performance_window_months
        ):
            excluded[app.application_id] = 'target_horizon_mismatch'
        elif utc(app.target_maturity_timestamp) < utc(app.target_observation_window_end) + timedelta(days=contract.reporting_lag_days):
            excluded[app.application_id] = 'insufficient_reporting_lag'
        else:
            for (start, end), deadline in zip(contract.windows, deadlines):
                if utc(start) <= utc(app.application_timestamp) < utc(end):
                    if utc(app.target_maturity_timestamp) > deadline:
                        excluded[app.application_id] = 'target_not_mature_by_deadline'
                    elif utc(app.target_available_at) > deadline:
                        excluded[app.application_id] = 'target_not_available_by_deadline'
                    break
            if app.application_id not in excluded:
                eligible.append(app)
    partitions, split_exclusions = temporal_split(eligible, contract.windows, contract.as_of)
    excluded.update(split_exclusions)
    output, summary = {}, {}
    for name in names:
        rows = []
        for app in partitions[name]:
            snapshot, reason = index.snapshot(app, contract.features)
            if reason:
                excluded[app.application_id] = reason
                continue
            rows.append(dict(application=asdict(app),
                             features={key: row.feature_value for key, row in snapshot.items()},
                             feature_provenance={key: asdict(row) for key, row in snapshot.items()}))
        output[name] = rows
        events = sum(row['application']['target'] for row in rows)
        dates = [utc(row['application']['application_timestamp']) for row in rows]
        summary[name] = dict(rows=len(rows), borrowers=len({row['application']['borrower_id'] for row in rows}),
                             events=events, default_rate=events / len(rows) if rows else None,
                             application_start=min(dates) if dates else None,
                             application_end=max(dates) if dates else None)
    return dict(partitions=output, excluded=excluded,
                summary=dict(partitions=summary, input_applications=len(applications),
                             observations=dict(index.counts),
                             exclusion_counts=dict(Counter(excluded.values())),
                             cutoff='observation <= availability < application',
                             borrower_policy='earliest label-eligible partition; no later-partition reuse',
                             empty_partitions=[name for name in names if not output[name]]))
