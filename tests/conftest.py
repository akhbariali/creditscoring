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
