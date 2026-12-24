import numpy as np
import pytest

import tingescan
from tingescan.base import Detector, Transform, as_bundle


class Identity(Transform):
    def _transform(self, X):
        return X


class ZScoreDetector:
    def fit(self, X, y=None):
        X = np.asarray(X)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-12
        return self

    def decision_function(self, X):
        return np.abs((np.asarray(X) - self.mean_) / self.std_).max(axis=1)


def test_version():
    assert isinstance(tingescan.__version__, str)


def test_as_bundle_shapes():
    assert as_bundle([1.0, 2.0, 3.0]).shape == (3, 1)
    assert as_bundle(np.zeros((5, 2))).shape == (5, 2)
    with pytest.raises(ValueError):
        as_bundle(np.zeros((2, 2, 2)))


def test_transform_identity_and_times():
    X = np.arange(10.0)
    t = Identity()
    out = t.fit_transform(X)
    assert out.shape == (10, 1)
    np.testing.assert_array_equal(t.output_times(10), np.arange(10))


def test_base_transform_requires_implementation():
    with pytest.raises(NotImplementedError):
        Transform().transform(np.zeros(3))


def test_detector_protocol():
    det = ZScoreDetector()
    assert isinstance(det, Detector)
    X = np.random.default_rng(0).normal(size=(100, 2))
    scores = det.fit(X).decision_function(X)
    assert scores.shape == (100,)


def test_transform_repr_shows_non_default_arguments():
    from tingescan import BandPower, Slope

    assert repr(Slope()) == "Slope()"
    assert repr(Slope(window=11, orders=(1,))) == "Slope(window=11, orders=(1,))"
    assert repr(BandPower(log=False)) == "BandPower(log=False)"
