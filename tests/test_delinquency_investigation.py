from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_scoring.preprocessing import FEATURES
from credit_scoring.preprocessing.dataset import DELINQUENCIES


def test_ablation_excludes_direct_and_derived_delinquency_signals(applicants, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from investigate_delinquency import AGGREGATES, CONFIGURATIONS, NINETY_PLUS, AblationPreprocessor

    x = applicants.loc[:, list(FEATURES)].iloc[:3].copy()
    x[list(DELINQUENCIES)] = [[2, 4, 3], [np.nan, 7, 1], [1, 96, 2]]
    changed = x.assign(**{NINETY_PLUS: [100, 0, np.nan]})
    for name in ('B', 'C', 'D'):
        processor = AblationPreprocessor(CONFIGURATIONS[name])
        expected = processor.fit_transform(x)
        actual = processor.fit_transform(changed)
        pd.testing.assert_frame_equal(actual, expected)
        assert NINETY_PLUS not in actual
        if name == 'B':
            assert expected['total_late'].iloc[[0, 2]].tolist() == [5, 3]
            assert np.isnan(expected['total_late'].iloc[1])
            assert expected['max_late'].tolist() == [3, 1, 2]
        else:
            assert set(actual).isdisjoint([*DELINQUENCIES, *AGGREGATES])
    assert CONFIGURATIONS['C'] == CONFIGURATIONS['D']


def test_subgroups_preserve_missing_rows_and_share_one_threshold(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from investigate_delinquency import subgroup_scores

    x = pd.DataFrame({'age': [39, 40, 59, 60, np.nan],
                      'MonthlyIncome': [0, 3000, 7500, 7501, np.nan]})
    scores = subgroup_scores(x, pd.Series([0, 1, 0, 0, 1]),
                             np.array([.1, .2, .3, .4, .5]), .25)
    for bands in scores.values():
        assert sum(band['n'] for band in bands.values()) == len(x)
        assert bands['missing']['recall'] == 1
        assert bands['missing']['ap'] is None
    age = scores['age']['40–59']
    assert age['prevalence'] == .5
    assert age['recall'] == 0
    assert age['mean_pd'] == .25
    assert age['brier'] == pytest.approx((.8**2 + .3**2) / 2)
