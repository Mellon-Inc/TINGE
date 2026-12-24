import numpy as np
import pytest

import tingescan as tg

RNG = np.random.default_rng(11)


def test_chain_matches_steps_in_sequence():
    X = RNG.normal(size=(200, 2))
    a, b = tg.WindowStats(window=10, step=2, stats=("std",)), tg.Slope(window=7, orders=(1,))
    chain = tg.Chain(
        tg.WindowStats(window=10, step=2, stats=("std",)), tg.Slope(window=7, orders=(1,))
    )
    expected = b.fit_transform(a.fit_transform(X))
    np.testing.assert_allclose(chain.fit_transform(X), expected)


def test_chain_composes_output_times():
    chain = tg.Chain(tg.WindowStats(window=10, step=2), tg.WindowStats(window=5))
    first = np.arange(9, 100, 2)
    np.testing.assert_array_equal(chain.output_times(100), first[4:])


def test_chain_names_sources_and_reach():
    chain = tg.Chain(
        tg.RollingCorr(window=10, shift=False), tg.WindowStats(window=5, stats=("mean",))
    )
    assert chain.feature_names(["a", "b", "c"]) == ["a~b:mean", "a~c:mean", "b~c:mean"]
    assert chain.feature_series(3) == [(0, 1), (0, 2), (1, 2)]
    assert chain.reach() == (0, 9 + 4)
    assert chain.default_name() == "rollingcorr+windowstats"
    assert (
        repr(chain)
        == "RollingCorr(window=10, shift=False) > WindowStats(window=5, stats=('mean',))"
    )


def test_chain_in_pipeline_reports_original_series():
    X = RNG.normal(size=(300, 3))
    pipe = tg.Pipeline([tg.Chain(tg.RollingCorr(window=20, shift=False), tg.Raw())]).fit(X)
    assert pipe.feature_names_[0] == "rollingcorr+raw/x0~x1"
    assert pipe.feature_series_[0] == ("x0", "x1")


def test_chain_errors():
    with pytest.raises(ValueError):
        tg.Chain()
    with pytest.raises(TypeError):
        tg.Chain(tg.Raw(), "slope")


def test_chain_reach_counts_in_the_previous_step_rows():
    chain = tg.Chain(tg.WindowStats(window=10, step=2), tg.WindowStats(window=5))
    assert chain.reach() == (0, 9 + 4 * 2)
    x = RNG.normal(size=200)
    base = chain.fit_transform(x)
    times = chain.output_times(200)
    y = x.copy()
    y[100] += 10.0
    moved = times[np.abs(chain.fit_transform(y) - base).max(axis=1) > 1e-12]
    assert moved.min() >= 100 and moved.max() <= 100 + chain.reach()[1]


def test_single_step_chain_is_named_apart_from_its_step():
    assert repr(tg.Chain(tg.Raw())) != repr(tg.Raw())
