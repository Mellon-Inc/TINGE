import numpy as np

from tingescan._period import estimate_period


def test_estimate_period_sine():
    t = np.arange(1000)
    x = np.sin(2 * np.pi * t / 25) + 0.1 * np.random.default_rng(0).normal(size=t.size)
    assert abs(estimate_period(x) - 25) <= 1


def test_estimate_period_noise_returns_one():
    for seed in range(10):
        x = np.random.default_rng(seed).normal(size=500)
        assert estimate_period(x) == 1


def test_estimate_period_ignores_a_linear_drift():
    t = np.arange(4000)
    rng = np.random.default_rng(0)
    for rise in (2.0, 10.0):
        drift = np.linspace(0, rise, t.size)
        x = np.sin(2 * np.pi * t / 200) + drift + 0.1 * rng.normal(size=t.size)
        assert abs(estimate_period(x) - 200) <= 2


def test_estimate_period_short_series():
    assert estimate_period(np.arange(4.0)) == 1
