import numpy as np
import pytest

import tingescan as tg
from tingescan.inject import KINDS


def _data(n=2000, n_series=2):
    t = np.arange(n)
    rng = np.random.default_rng(0)
    return np.sin(2 * np.pi * t / 50)[:, None] + 0.1 * rng.normal(size=(n, n_series))


@pytest.mark.parametrize("kind", KINDS)
def test_events_change_only_their_segment(kind):
    X = _data()
    out = tg.inject(X, kind, n_events=4, length=40, region=(100, 1900), seed=1)
    assert out.kind == kind
    assert len(out.events) == 4
    seg = 1 if kind == "spike" else 40
    assert out.labels.sum() == 4 * seg
    changed = np.any(out.X != X, axis=1)
    assert not changed[~out.labels].any()
    assert changed[out.labels].mean() > 0.5
    for (a, b, s), (a2, _, _) in zip(out.events, out.events[1:], strict=False):
        assert 100 <= a < b <= a2
        assert b - a == seg and s in (0, 1)


def test_decouple_keeps_values_in_range():
    X = _data()
    out = tg.inject(X, "decouple", n_events=3, length=40, seed=2)
    for a, b, s in out.events:
        assert X[:, s].min() <= out.X[a:b, s].min()
        assert out.X[a:b, s].max() <= X[:, s].max()


def test_inject_is_reproducible_and_checks_inputs():
    X = _data()
    a = tg.inject(X, "level", seed=5)
    b = tg.inject(X, "level", seed=5)
    np.testing.assert_array_equal(a.X, b.X)
    with pytest.raises(ValueError):
        tg.inject(X, "earthquake")
    with pytest.raises(ValueError):
        tg.inject(X[:, :1], "decouple")
    with pytest.raises(ValueError):
        tg.inject(X, "level", n_events=50, length=100)


def test_frequency_does_not_read_past_the_data_and_decouple_scales():
    X = _data(n=600)
    out = tg.inject(X, "frequency", n_events=1, length=100, strength=4.0, region=(0, 600), seed=0)
    a, b, s = out.events[0]
    assert b + 2 * (b - a) <= 600  # reads ahead up to (length - 1) * 3
    small = tg.inject(X, "decouple", n_events=2, length=40, strength=0.25, seed=3)
    full = tg.inject(X, "decouple", n_events=2, length=40, strength=1.0, seed=3)
    for a, b, s in small.events:
        moved_small = np.abs(small.X[a:b, s] - X[a:b, s]).mean()
        moved_full = np.abs(full.X[a:b, s] - X[a:b, s]).mean()
        assert moved_small == pytest.approx(0.25 * moved_full)
