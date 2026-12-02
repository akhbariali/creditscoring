import numpy as np
import pandas as pd
import pytest
from credit_scoring.features import WOETransformer
from credit_scoring.preprocessing import FEATURES, TARGET, DatasetPreprocessor, prepare_data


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


def test_sparse_counts_preserve_minimum_cut():
    X = pd.DataFrame({'late_count': [0.] * 90 + [1.] * 10})
    y = pd.Series([0] * 90 + [1] * 10)
    transformer = WOETransformer(bins=5).fit(X, y)
    assert transformer.edges_['late_count'].tolist() == [0.]
    result = transformer.transform(X)
    assert result.loc[0, 'late_count'] > result.loc[99, 'late_count']


def test_target_is_rejected_by_woe_and_absent_from_fitted_inputs(applicants):
    with pytest.raises(ValueError, match='cannot be a WOE feature'):
        WOETransformer().fit(applicants, applicants[TARGET])

    data = prepare_data(applicants)
    woe = WOETransformer().fit(data.X_train, data.y_train)
    assert tuple(woe.iv_) == tuple(woe.transform(data.X_validation).columns) == FEATURES
    raw = applicants.loc[data.X_train.index, list(FEATURES)]
    tree = DatasetPreprocessor(tree_features=True).fit(raw, data.y_train)
    assert TARGET not in tree.transform(raw)
