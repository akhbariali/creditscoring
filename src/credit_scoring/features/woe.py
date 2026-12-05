"""Quantile binning with WOE = log(distribution_good / distribution_bad)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ..preprocessing import TARGET


class WOETransformer(TransformerMixin, BaseEstimator):
    """Fixed training bins; missing gets its own bin, unknown categories WOE=0."""

    def __init__(self, bins: int = 5, smoothing: float = .5):
        self.bins = bins
        self.smoothing = smoothing

    def _keys(self, series, name):
        if self.numeric_[name]:
            values = pd.to_numeric(series, errors='raise').to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise ValueError('WOE inputs cannot contain infinities.')
            result = np.searchsorted(self.edges_[name], values, side='left').astype(object)
        else:
            result = series.map(lambda v: f'category:{v}' if pd.notna(v) else None).to_numpy(dtype=object)
        result[pd.isna(series).to_numpy()] = 'missing'
        return result

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError('WOE needs a nonempty DataFrame with unique feature names.')
        if TARGET in X.columns:
            raise ValueError(f'Target column {TARGET} cannot be a WOE feature.')
        if not isinstance(self.bins, int) or self.bins < 1 or not np.isfinite(self.smoothing) or self.smoothing <= 0:
            raise ValueError('bins must be a positive integer and smoothing positive and finite.')
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError('Target index must match feature rows.')
        target = np.asarray(y)
        if target.shape != (len(X),) or not np.isin(target, [0, 1]).all() or len(np.unique(target)) != 2:
            raise ValueError('WOE fitting requires aligned binary labels with both classes.')
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.numeric_, self.edges_, self.mappings_, self.iv_, self.report_ = {}, {}, {}, {}, []
        good_total, bad_total = (target == 0).sum(), (target == 1).sum()
        for name in X.columns:
            self.numeric_[name] = pd.api.types.is_numeric_dtype(X[name])
            if self.numeric_[name]:
                values = X[name].dropna().to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError('WOE inputs cannot contain infinities.')
                cuts = np.unique(np.quantile(values, np.linspace(0, 1, self.bins + 1)[1:-1])) if len(values) else np.array([])
                # Keep minimum-valued cuts for zero-heavy counts; only a maximum cut makes an empty tail.
                self.edges_[name] = cuts[cuts < values.max()] if len(values) else cuts
                bins = list(range(len(self.edges_[name]) + 1)) + ['missing']
            else:
                self.edges_[name] = np.array([])
                bins = sorted({f'category:{v}' for v in X[name].dropna()}) + ['missing']
            keys = self._keys(X[name], name)
            mapping, iv = {}, 0.
            for key in bins:
                mask = keys == key
                good, bad = int(((target == 0) & mask).sum()), int(((target == 1) & mask).sum())
                dg = (good + self.smoothing) / (good_total + self.smoothing * len(bins))
                db = (bad + self.smoothing) / (bad_total + self.smoothing * len(bins))
                woe = float(np.log(dg / db))
                contribution = float((dg - db) * woe)
                mapping[key] = woe
                iv += contribution
                self.report_.append(dict(feature=name, bin=str(key), good=good, bad=bad,
                                         woe=woe, iv=contribution))
            self.mappings_[name], self.iv_[name] = mapping, float(iv)
        return self

    def transform(self, X):
        if set(X.columns) != set(self.feature_names_in_):
            raise ValueError('WOE feature schema does not match training.')
        return pd.DataFrame({name: [self.mappings_[name].get(key, 0.)
                                   for key in self._keys(X[name], name)]
                             for name in self.feature_names_in_}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.copy()
