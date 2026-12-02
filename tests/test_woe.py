import numpy as np
import pandas as pd
import pytest
from credit_scoring.features import WOETransformer


def test_woe_sign_smoothing_iv_and_frozen_bins():
    X = pd.DataFrame({'value': [0., 0., 1., 1., np.nan, np.nan],
                      'category': ['good', 'good', 'bad', 'bad', None, None]})
    y = pd.Series([0, 0, 1, 1, 0, 1])
    woe = WOETransformer(bins=2).fit(X, y)
    values = woe.transform(X)
    assert values.loc[0, 'value'] > 0
    assert values.loc[2, 'value'] < 0
    # 2.5/0.5 = 5, equal class totals and smoothing denominators.
    assert values.loc[0, 'category'] == pytest.approx(np.log(5))
    assert all(iv >= 0 for iv in woe.iv_.values())
    edges = woe.edges_['value'].copy()
    result = woe.transform(pd.DataFrame({'value': [-100., 1e10], 'category': ['new', None]}))
    assert np.isfinite(result.to_numpy()).all()
    assert result.loc[0, 'category'] == 0
    assert np.array_equal(edges, woe.edges_['value'])


def test_constant_missing_and_bad_labels():
    X = pd.DataFrame({'constant': [1., 1., 1., 1.], 'missing': [np.nan] * 4})
    y = [0, 1, 0, 1]
    transformer = WOETransformer().fit(X, y)
    assert np.allclose(transformer.transform(X), 0)
    with pytest.raises(ValueError):
        WOETransformer(smoothing=0).fit(X, y)
    with pytest.raises(ValueError):
        WOETransformer().fit(X, [1] * 4)
    with pytest.raises(ValueError):
        WOETransformer().fit(X, pd.Series(y, index=[3, 2, 1, 0]))
