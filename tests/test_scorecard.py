import numpy as np
import pytest
from credit_scoring.scorecard import DecisionPolicy, ScoreScale


def test_score_anchor_pdo_direction_and_extremes():
    scale = ScoreScale()
    assert scale.score(1 / 51) == pytest.approx(600)
    assert scale.score(1 / 101) == pytest.approx(620)
    assert np.all(np.diff(scale.score([0, .01, .1, .9, 1])) < 0)
    assert np.isfinite(scale.score([0, 1])).all()
    with pytest.raises(ValueError):
        scale.score(float('nan'))
    with pytest.raises(ValueError):
        ScoreScale(pdo=0)


def test_configurable_policy_boundaries():
    policy = DecisionPolicy(.05, .2)
    assert policy.outcomes([.05, .1, .2]).tolist() == ['APPROVE', 'MANUAL_REVIEW', 'REJECT']
    assert policy.risk_bands([.05, .1, .2]).tolist() == ['LOW', 'MEDIUM', 'HIGH']
    with pytest.raises(ValueError):
        DecisionPolicy(.3, .1)
    with pytest.raises(ValueError):
        policy.outcomes([-1])
