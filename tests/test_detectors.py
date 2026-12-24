import numpy as np
import pytest

from tingescan import ZScore

RNG = np.random.default_rng(3)


def test_zscore_max_and_rms():
    X = RNG.normal(size=(500, 4))
    det = ZScore().fit(X)
    probe = np.zeros((2, 4))
    probe[1, 2] = 10.0
    s = det.decision_function(probe)
    assert s[0] < 1 and s[1] > 8
    rms = ZScore(aggregate="rms").fit(X).decision_function(probe)
    assert rms[1] < s[1]  # one feature off is diluted by rms


def test_zscore_robust_ignores_training_outliers():
    X = RNG.normal(size=(500, 1))
    X[:10] = 1000.0
    probe = np.array([[5.0]])
    assert ZScore(robust=True).fit(X).decision_function(probe)[0] > 3
    assert ZScore(robust=False).fit(X).decision_function(probe)[0] < 1


def test_zscore_constant_feature_is_finite():
    X = np.c_[np.ones(100), RNG.normal(size=100)]
    s = ZScore().fit(X).decision_function(X)
    assert np.isfinite(s).all()


def test_zscore_errors():
    with pytest.raises(ValueError):
        ZScore(aggregate="sum")
    with pytest.raises(RuntimeError):
        ZScore().decision_function(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        ZScore().fit(np.zeros((5, 2))).decision_function(np.zeros((2, 3)))
