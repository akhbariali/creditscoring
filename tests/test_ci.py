"""Verify required CI suites cannot silently become optional skips."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(('flag', 'target', 'label', 'missing_module'), [
    ('CREDIT_SCORING_REQUIRE_POSTGRES_TESTS',
     'tests/test_postgres_analytics.py::test_lendingclub_month_and_status_do_not_create_default_label',
     'PostgreSQL integration', None),
    ('CREDIT_SCORING_REQUIRE_RESEARCH_TESTS',
     'tests/test_model_investigation.py::test_research_folds_resampling_and_operating_points',
     'Optional research', 'imblearn'),
])
def test_required_suites_fail_instead_of_skipping(tmp_path, flag, target, label, missing_module):
    environment = dict(os.environ, **{flag: '1'})
    environment.pop('CREDIT_SCORING_POSTGRES_TEST_DSN', None)
    if missing_module:
        # Simulate one missing optional dependency only in the nested process.
        (tmp_path / f'{missing_module}.py').write_text("raise ModuleNotFoundError('Synthetic missing dependency', name='imblearn')\n")
        environment['PYTHONPATH'] = str(tmp_path) + os.pathsep + environment.get('PYTHONPATH', '')
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', target],
        cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'{label} tests are required and cannot be skipped' in result.stdout
