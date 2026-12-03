"""Research-only estimators; existing serving defaults and API remain unchanged."""
from importlib.metadata import version

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from ..features.woe import WOETransformer
from ..schemas import DELINQUENCIES


class ResearchGBDT(ClassifierMixin, BaseEstimator):
    """Already-fitted GBDTs with frozen nonnegative mixture weights and calibration."""

    def __init__(self, members, weights, calibrator=None, calibration='none', dependencies=None):
        self.members = members
        self.weights = weights
        self.calibrator = calibrator
        self.calibration = calibration
        self.dependencies = dependencies
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        raise RuntimeError("ResearchGBDT stores fitted members; use the research scripts to train them.")

    def predict_proba(self, X):
        for package, expected in (self.dependencies or {}).items():
            if version(package) != expected:
                raise ValueError(f'Research artifact dependency mismatch: {package}')
        p = sum(weight * estimator.predict_proba(X.fillna(-999.) if family == 'catboost' else X)[:, 1]
                for (family, estimator), weight in zip(self.members, self.weights))
        if self.calibration == 'sigmoid':
            logits = np.log(np.clip(p, 1e-8, 1-1e-8) / np.clip(1-p, 1e-8, 1))
            p = self.calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
        elif self.calibration == 'isotonic':
            p = self.calibrator.predict(p)
        return np.column_stack([1-p, p])


class MonotonicWOE(WOETransformer):
    """Training quantile bins with adjacent event-rate merges, then smoothed WOE.

    Increasing event rate for utilization and delinquency counts. Decreasing age
    is an explicit interpretability assumption, not a causal or fairness claim.
    Other features remain unconstrained; missing is always a separate bin.
    """

    def fit(self, X, y):
        super().fit(X, y)
        target = np.asarray(y)
        increasing = {'RevolvingUtilizationOfUnsecuredLines', *DELINQUENCIES}
        for name in X.columns:
            if name not in increasing and name != 'age':
                continue
            keys = self._keys(X[name], name)
            blocks = []
            direction = -1 if name == 'age' else 1
            for key in range(len(self.edges_[name]) + 1):
                mask = keys == key
                if not mask.any():
                    continue
                blocks.append([key, key, int(mask.sum()), float(target[mask].sum())])
                while len(blocks) > 1:
                    left, right = blocks[-2:]
                    if direction * (left[3] / left[2] - right[3] / right[2]) <= 0:
                        break
                    blocks[-2:] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
            self.edges_[name] = np.asarray([self.edges_[name][b[1]] for b in blocks[:-1]])
        self.report_, self.iv_, self.mappings_ = [], {}, {}
        for name in X.columns:
            keys = self._keys(X[name], name)
            bins = list(range(len(self.edges_[name]) + 1)) + ['missing']
            mapping, iv = {}, 0.
            for key in bins:
                mask = keys == key
                good, bad = int(((target == 0) & mask).sum()), int(((target == 1) & mask).sum())
                dg = (good + self.smoothing) / ((target == 0).sum() + self.smoothing * len(bins))
                db = (bad + self.smoothing) / ((target == 1).sum() + self.smoothing * len(bins))
                woe = float(np.log(dg / db))
                contribution = float((dg - db) * woe)
                mapping[key] = woe
                iv += contribution
                if key == 'missing':
                    bounds = dict(lower=None, upper=None, missing=True)
                else:
                    bounds = dict(lower=float(self.edges_[name][key-1]) if key else None,
                                  upper=float(self.edges_[name][key]) if key < len(self.edges_[name]) else None,
                                  missing=False)
                self.report_.append(dict(feature=name, bin=str(key), good=good, bad=bad,
                                         woe=woe, iv=contribution, **bounds))
            self.mappings_[name], self.iv_[name] = mapping, float(iv)
        return self
