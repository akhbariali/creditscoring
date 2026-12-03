"""Explicit temporal contracts and private, versioned dataset exports."""
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

from . import __version__
from .ingestion.readers import read_json, unique_json_object, _invalid_constant
from .temporal import (DatasetContract, FeatureObservation, FeatureSpec, LabeledApplication,
                       build_temporal_dataset, utc)

APPLICATION_TIMES = ('application_timestamp', 'target_observation_window_start',
                     'target_observation_window_end', 'target_maturity_timestamp', 'target_available_at')
FEATURE_TIMES = ('feature_observation_timestamp', 'feature_availability_timestamp')


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError('Supply explicit ISO-8601 timezone-aware timestamp strings.')
    try:
        return utc(datetime.fromisoformat(value.removesuffix('Z') + ('+00:00' if value.endswith('Z') else '')))
    except ValueError as exc:
        raise ValueError('Supply explicit ISO-8601 timezone-aware timestamp strings.') from exc


def records(path, constructor, time_fields):
    for number, record in enumerate(read_json(path), start=1):
        payload = record.payload.copy()
        for field in time_fields:
            if payload.get(field) is not None:
                payload[field] = timestamp(payload[field])
        try:
            yield constructor(**payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{constructor.__name__} record {number}: {exc}') from exc


def load_contract(path):
    values = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_json_object,
                        parse_constant=_invalid_constant)
    if not isinstance(values, dict):
        raise ValueError('Contract must be a JSON object.')
    values = dict(values)
    values['features'] = tuple(FeatureSpec(**spec) for spec in values.get('features', []))
    values['windows'] = tuple(tuple(timestamp(value) for value in window)
                             for window in values.get('windows', []))
    values['as_of'] = timestamp(values.get('as_of'))
    return DatasetContract(**values)


def json_text(value):
    def serialize(item):
        if isinstance(item, datetime):
            return utc(item).isoformat()
        raise TypeError('Unsupported temporal export value.')
    return json.dumps(value, default=serialize, sort_keys=True, allow_nan=False, ensure_ascii=False)


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_temporal_dataset(*, applications, observations, contract, output):
    """Never overwrite an existing output; manifest + no marker means complete."""
    paths = dict(applications=Path(applications), observations=Path(observations), contract=Path(contract))
    digests = {name: checksum(path) for name, path in paths.items()}
    definition = load_contract(paths['contract'])
    dataset = build_temporal_dataset(
        records(paths['applications'], LabeledApplication, APPLICATION_TIMES),
        records(paths['observations'], FeatureObservation, FEATURE_TIMES), definition,
    )
    if digests != {name: checksum(path) for name, path in paths.items()}:
        raise ValueError('Temporal source files changed during construction.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    marker = output / '.incomplete'
    marker.write_text('Incomplete export: do not consume without a manifest and no marker.\n')
    for name, rows in dataset['partitions'].items():
        with (output / f'{name}.jsonl').open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json_text(row) + '\n')
    (output / 'exclusions.json').write_text(json_text(dataset['excluded']) + '\n', encoding='utf-8')
    source_root = Path(__file__).parent
    implementation = {name: checksum(source_root / name)
                      for name in ('temporal.py', 'temporal_export.py', 'ingestion/readers.py')}
    manifest = dict(schema_version=1, package_version=__version__, implementation_sha256=implementation, contract=asdict(definition), input_sha256=digests,
                    output_sha256={path.name: checksum(path) for path in sorted(output.iterdir())
                                   if path.name != '.incomplete'}, **dataset['summary'])
    manifest = json.loads(json_text(manifest))
    (output / 'manifest.json').write_text(json_text(manifest) + '\n', encoding='utf-8')
    marker.unlink()
    return manifest
