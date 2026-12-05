import numpy as np
import pandas as pd
import pytest
from credit_scoring.preprocessing import FEATURES, TARGET


@pytest.fixture
def applicants():
    """Artificial data for checks, never reported as dataset performance."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({name: rng.integers(0, 8, 200).astype(float) for name in FEATURES})
    frame["age"] = rng.integers(21, 80, len(frame))
    frame["MonthlyIncome"] *= 1000
    frame.loc[::7, "MonthlyIncome"] = np.nan
    frame[TARGET] = (np.arange(len(frame)) % 4 == 0).astype(int)
    return frame


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """CI must never succeed by silently skipping database verification."""
    import os
    report = yield
    required = {
        'tests/test_postgres_analytics.py': ('CREDIT_SCORING_REQUIRE_POSTGRES_TESTS', 'PostgreSQL integration'),
        'tests/test_model_investigation.py': ('CREDIT_SCORING_REQUIRE_RESEARCH_TESTS', 'Optional research'),
    }
    flag, label = required.get(report.nodeid.split('::')[0], (None, None))
    if report.skipped and flag and os.getenv(flag) == '1':
        report.outcome = 'failed'
        report.longrepr = f'{label} tests are required and cannot be skipped.'
    return report
