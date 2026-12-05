from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_research_folds_resampling_and_operating_points(monkeypatch):
    pytest.importorskip('imblearn')
    pytest.importorskip('xgboost')
    pytest.importorskip('lightgbm')
    pytest.importorskip('catboost')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from audit_credit_models import metrics, operating_points
    from experiment_credit_models import grouped_folds, hist
    from imblearn.over_sampling import RandomOverSampler

    groups = pd.Series(np.repeat(np.arange(30), 2))
    x = groups.to_frame('profile')
    y = (groups % 5 == 0).astype(int)
    folds = grouped_folds(x, y, groups, 42)
    fit, val = folds[0]
    assert set(groups.iloc[fit]).isdisjoint(groups.iloc[val])

    model = hist(42, ('sampler', RandomOverSampler(random_state=42)))
    model.fit(x.iloc[fit], y.iloc[fit])
    sampler = model.named_steps['sampler']
    assert len(sampler.sample_indices_) > len(fit)
    assert sampler.sample_indices_.max() < len(fit)
    assert model.predict_proba(x.iloc[val]).shape == (len(val), 2)

    scores = [.05, .2, .4, .9]
    labels = [0, 0, 1, 1]
    threshold = operating_points(labels, scores)['max_f1']
    result = metrics(labels, scores, threshold)
    assert threshold == .4
    assert result['confusion_matrix'] == [[2, 0], [0, 2]]
    assert result['f1'] == result['gini'] == 1
