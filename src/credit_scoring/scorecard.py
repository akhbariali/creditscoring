"""Transparent PD-to-points scaling and separate configurable decision policy."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


def _probabilities(pd):
    values = np.asarray(pd, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('PD must be finite and in [0, 1].')
    return values


@dataclass(frozen=True)
class ScoreScale:
    base_score: float = 600.
    base_odds: float = 50.  # Good:bad, corresponding to PD = 1 / 51.
    pdo: float = 20.

    def __post_init__(self):
        if not np.isfinite([self.base_score, self.base_odds, self.pdo]).all() or min(self.base_odds, self.pdo) <= 0:
            raise ValueError('Scale must be finite with positive base odds and PDO.')

    def score(self, pd) -> np.ndarray:
        probability = np.clip(_probabilities(pd), 1e-12, 1 - 1e-12)
        return self.base_score + self.pdo / np.log(2) * (np.log1p(-probability) - np.log(probability) - np.log(self.base_odds))


@dataclass(frozen=True)
class DecisionPolicy:
    approve_max_pd: float = .1
    reject_min_pd: float = .3

    def __post_init__(self):
        if not 0 <= self.approve_max_pd < self.reject_min_pd <= 1:
            raise ValueError('Policy must satisfy 0 <= approve_max_pd < reject_min_pd <= 1.')

    def outcomes(self, pd) -> np.ndarray:
        values = _probabilities(pd)
        return np.where(values <= self.approve_max_pd, 'APPROVE',
                        np.where(values >= self.reject_min_pd, 'REJECT', 'MANUAL_REVIEW'))

    def risk_bands(self, pd) -> np.ndarray:
        values = _probabilities(pd)
        return np.where(values <= self.approve_max_pd, 'LOW',
                        np.where(values >= self.reject_min_pd, 'HIGH', 'MEDIUM'))


def load_policy(path: str | Path | None) -> tuple[DecisionPolicy, ScoreScale]:
    config = json.loads(Path(path).read_text(encoding='utf-8')) if path else {}
    if set(config) - {'policy', 'score_scale'}:
        raise ValueError('Configuration accepts only policy and score_scale.')
    return DecisionPolicy(**config.get('policy', {})), ScoreScale(**config.get('score_scale', {}))


def predict_records(model, frame, *, policy=None, scale=None) -> list[dict]:
    policy, scale = policy or DecisionPolicy(), scale or ScoreScale()
    probabilities = model.predict_pd(frame)
    scores, outcomes, bands = scale.score(probabilities), policy.outcomes(probabilities), policy.risk_bands(probabilities)
    explanations = model.explain(frame)
    return [dict(pd=float(pd), score=float(score), risk_band=str(band),
                 model_version=model.metadata['model_version'], recommendation=str(outcome),
                 policy=asdict(policy), score_scale=asdict(scale), explanation=explanation)
            for pd, score, band, outcome, explanation in zip(probabilities, scores, bands, outcomes, explanations)]
