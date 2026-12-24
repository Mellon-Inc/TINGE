import numpy as np
import pytest
import scipy.stats

from tingescan import BandPower, ForecastResidual, RollingCorr, Slope, WindowStats, seasonal_naive

RNG = np.random.default_rng(42)


def _check_shapes(t, X, series_names):
    out = t.fit_transform(X)
    times = t.output_times(len(X))
    assert out.ndim == 2
    assert len(times) == out.shape[0]
    assert times.min() >= 0 and times.max() < len(X)
    assert np.all(np.diff(times) > 0)
    assert len(t.feature_names(series_names)) == out.shape[1]
    sources = t.feature_series(len(series_names))
    assert len(sources) == out.shape[1]
    assert all(0 <= j < len(series_names) for src in sources for j in src)
    assert np.isfinite(out).all()
    return out, times


@pytest.mark.parametrize(
    "t",
    [
        Slope(window=11),
        BandPower(window=32, step=4, n_bands=4),
        RollingCorr(window=20, step=2),
        WindowStats(window=20, step=3),
        ForecastResidual(),
    ],
)
def test_shapes_two_series(t):
    X = RNG.normal(size=(300, 2))
    _check_shapes(t, X, ["a", "b"])


def test_feature_names_follow_column_order():
    # column 0 of series "b" must be named after "b", not "a"
    X = np.c_[np.zeros(200), RNG.normal(size=200)]
    for t, name in [
        (Slope(window=11, orders=(1, 2)), "a:d2"),
        (WindowStats(window=20, stats=("mean", "std")), "a:std"),
    ]:
        out = t.fit_transform(X)
        names = t.feature_names(["a", "b"])
        assert np.allclose(out[:, names.index(name)], 0)
        assert not np.allclose(out[:, names.index(name.replace("a:", "b:"))], 0)
    bp = BandPower(window=32, n_bands=4)
    out = bp.fit_transform(X)
    names = bp.feature_names(["a", "b"])
    assert np.allclose(out[:, [names.index(f"a:band{b}") for b in range(4)]], 0)


def test_slope_reveals_drift():
    n = 600
    x = RNG.normal(scale=1.0, size=n)
    x[300:] += np.linspace(0, 3, 300)  # slow drift buried in noise
    slope = Slope(window=101, orders=(1,))
    out = slope.fit_transform(x)[:, 0]
    times = slope.output_times(n)
    late = (times >= 400) & (times < 600)
    early = (times >= 100) & (times < 300)
    assert out[late].mean() > 5 * abs(out[early].mean())


def test_slope_is_causal_and_has_no_noisy_edges():
    x = RNG.normal(size=400)
    slope = Slope(window=31)
    out = slope.fit_transform(x)
    times = slope.output_times(400)
    np.testing.assert_array_equal(times, np.arange(30, 400))
    y = x.copy()
    y[200] += 10.0
    moved = np.flatnonzero(np.abs(slope.fit_transform(y) - out).max(axis=1) > 1e-12)
    assert times[moved].min() >= 200  # nothing before the change moves
    # first and last rows are as noisy as the middle, not several times noisier
    d1 = np.stack([Slope(window=31).fit_transform(RNG.normal(size=400))[:, 0] for _ in range(200)])
    assert d1[:, -1].std() < 1.5 * d1[:, 150].std()
    assert d1[:, 0].std() < 1.5 * d1[:, 150].std()


def test_bandpower_reveals_high_frequency_burst():
    n = 1000
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 50) + 0.05 * RNG.normal(size=n)
    x[600:700] += 0.3 * np.sin(2 * np.pi * t[600:700] * 0.4)  # small, fast oscillation
    bp = BandPower(window=64, step=1, n_bands=8)
    out = bp.fit_transform(x)
    times = bp.output_times(n)
    freqs = bp.band_frequencies()
    band = int(np.argmin(np.abs(freqs.mean(axis=1) - 0.4)))  # band around 0.4 cycles/sample
    top = out[:, band]
    inside = top[(times >= 660) & (times < 700)].mean()
    outside = top[times < 500].mean()
    assert inside > outside + 1.0


def test_bandpower_band_frequencies_cover_up_to_nyquist():
    freqs = BandPower(window=64, n_bands=8).band_frequencies()
    assert freqs.shape == (8, 2)
    assert freqs[0, 0] == 1 / 64
    assert freqs[-1, 1] == 0.5
    assert np.all(freqs[1:, 0] > freqs[:-1, 1])


def test_rollingcorr_reveals_decoupling():
    n = 800
    base = np.cumsum(RNG.normal(size=n))
    a = base + 0.3 * RNG.normal(size=n)
    b = base + 0.3 * RNG.normal(size=n)
    b[500:600] = RNG.normal(size=100) * b.std()  # b stops following a
    X = np.c_[a, b]
    rc = RollingCorr(window=40)
    rc.fit(X[:400])
    out = rc.transform(X)
    times = rc.output_times(n)
    shift = out[:, rc.feature_names(["a", "b"]).index("b:corr_shift")]
    assert shift[(times >= 560) & (times < 600)].mean() > 3 * shift[times < 400].mean()


def test_rollingcorr_shift_points_to_the_decoupled_series():
    n = 800
    base = np.cumsum(RNG.normal(size=n))
    X = base[:, None] + 0.3 * RNG.normal(size=(n, 3))
    X[500:600, 2] = RNG.normal(size=100) * X[:, 2].std()  # c stops following a and b
    rc = RollingCorr(window=40, pairs=False)
    rc.fit(X[:400])
    out = rc.transform(X)
    times = rc.output_times(n)
    during = out[(times >= 560) & (times < 600)].mean(axis=0)
    assert rc.feature_names(["a", "b", "c"]) == ["a:corr_shift", "b:corr_shift", "c:corr_shift"]
    assert during.argmax() == 2


def test_rollingcorr_reference_is_what_one_window_sees():
    # the two series share only a slow swing: correlated over the whole fit
    # data, uncorrelated within a 60-sample window
    rng = np.random.default_rng(0)
    slow = 5 * np.sin(2 * np.pi * np.arange(5000) / 2000)
    X = np.c_[slow + rng.normal(size=5000), slow + rng.normal(size=5000)]
    rc = RollingCorr(window=60, pairs=False).fit(X[:3000])
    assert abs(rc.reference_[0, 1]) < 0.2
    assert np.all(np.median(rc.transform(X[3000:]), axis=0) < 0.2)


def test_rollingcorr_rejects_other_series_count():
    rc = RollingCorr(window=10).fit(RNG.normal(size=(50, 3)))
    with pytest.raises(ValueError):
        rc.transform(RNG.normal(size=(50, 2)))


def test_rollingcorr_needs_fit_for_shift():
    with pytest.raises(RuntimeError):
        RollingCorr().transform(RNG.normal(size=(100, 2)))


def test_rollingcorr_pairs_only_without_fit():
    out = RollingCorr(window=10, shift=False).transform(RNG.normal(size=(50, 3)))
    assert out.shape == (41, 3)


def test_windowstats_reveals_variance_change():
    x = RNG.normal(size=600)
    x[400:] *= 3
    ws = WindowStats(window=50, stats=("mean", "std"))
    out = ws.fit_transform(x)
    times = ws.output_times(600)
    std = out[:, 1]
    assert std[times >= 450].mean() > 2 * std[times < 350].mean()


def test_windowstats_constant_window_is_finite():
    out = WindowStats(window=10).fit_transform(np.ones(30))
    assert np.isfinite(out).all()


@pytest.mark.parametrize("value", [0.0, 0.1, 0.3, 0.7, 1.0, 123.456])
def test_stuck_sensor_does_not_depend_on_its_value(value):
    # 0.3 is not exactly representable, so its variance has rounding residue
    ws = WindowStats(window=50, stats=("skew", "kurtosis"))
    np.testing.assert_array_equal(ws.fit_transform(np.full(120, value)), 0.0)
    X = np.c_[np.full(120, value), np.full(120, 0.7), RNG.normal(size=120)]
    rc = RollingCorr(window=50, shift=False)
    np.testing.assert_array_equal(rc.fit_transform(X), 0.0)


@pytest.mark.parametrize("value", [0.1, 0.3, 7.9, 12.6, 80.3, 1149.03, 101325.7])
def test_a_stuck_sensor_has_no_slope_band_power_or_std(value):
    # not rounding residue of the level: on a feature flat on most training rows,
    # the residue would become the spread (see test_scaling). Windows that are
    # powers of two give exact 0 for most levels anyway, so these are not.
    x = np.full(200, value)
    np.testing.assert_array_equal(Slope(window=17).fit_transform(x), 0.0)
    np.testing.assert_array_equal(BandPower(window=30).fit_transform(x), 0.0)
    np.testing.assert_array_equal(BandPower(window=30, log=False).fit_transform(x), 0.0)
    std = WindowStats(window=15, stats=("std", "skew", "kurtosis")).fit_transform(x)
    np.testing.assert_array_equal(std, 0.0)


def test_small_real_variation_at_a_large_level_is_kept():
    # only values equal up to rounding give 0: noise of 0.001 on 1e7, or a meter
    # at 1.2e7 rising by 0.0003 a sample, still has its std, band power and slope
    noise = 1e-3 * RNG.normal(size=400)
    for t in (BandPower(window=30, log=False), WindowStats(window=15, stats=("std",))):
        np.testing.assert_allclose(t.fit_transform(1e7 + noise), t.fit_transform(noise), rtol=1e-4)
    meter = 12_345_678.9 + 0.0003 * np.arange(400.0)
    slope = Slope(window=31, orders=(1,)).fit_transform(meter)
    np.testing.assert_allclose(slope, 0.0003, rtol=1e-4)


def test_a_last_bit_that_flickers_is_rounding():
    x = 0.4 + RNG.choice([-1, 0, 1], size=200) * np.spacing(0.4)
    np.testing.assert_array_equal(Slope(window=17).fit_transform(x), 0.0)
    np.testing.assert_array_equal(BandPower(window=30, log=False).fit_transform(x), 0.0)
    np.testing.assert_array_equal(WindowStats(window=15, stats=("std",)).fit_transform(x), 0.0)


def test_skew_kurtosis_and_correlation_treat_variation_below_a_billionth_as_flat():
    # they do not depend on the scale, so they keep the wider level: the std of
    # noise of 0.001 on 1e7 is kept, its skew, kurtosis and correlations are 0
    x = 1e7 + 1e-3 * RNG.normal(size=200)
    out = WindowStats(window=15, stats=("std", "skew", "kurtosis")).fit_transform(x)
    assert (out[:, 0] > 0).all()
    np.testing.assert_array_equal(out[:, 1:], 0.0)
    corr = RollingCorr(window=15, shift=False).fit_transform(np.c_[x, RNG.normal(size=200)])
    np.testing.assert_array_equal(corr, 0.0)


@pytest.mark.filterwarnings("ignore:invalid value encountered")  # inf - inf in the windows
@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_a_non_finite_value_in_a_flat_window_is_not_hidden(bad):
    x = np.full(100, 2.5)
    x[50] = bad
    window = 11
    transforms = (
        Slope(window=window),
        BandPower(window=window + 1, n_bands=2),
        WindowStats(window=window, stats=("std", "skew", "kurtosis")),
    )
    outs = [t.fit_transform(x) for t in transforms]
    ends = [t.output_times(100) for t in transforms]
    holds = [(e >= 50) & (e < 50 + t.window) for t, e in zip(transforms, ends, strict=True)]
    for t, out, held in zip(transforms, outs, holds, strict=True):
        assert not np.isfinite(out[held]).any(), t
    for out, held in zip(outs, holds, strict=True):
        np.testing.assert_array_equal(out[~held], 0.0)
    X = np.c_[x, RNG.normal(size=100)]
    rc = RollingCorr(window=window, shift=False)
    ends = rc.output_times(100)
    assert np.isnan(rc.fit_transform(X)[(ends >= 50) & (ends < 50 + window), 0]).all()


def test_flat_spans_match_flat_windows():
    from numpy.lib.stride_tricks import sliding_window_view

    from tingescan._windows import FLAT_RTOL, ROUNDING_RTOL, flat_spans, flat_windows

    rng = np.random.default_rng(11)
    for case in range(200):
        n, n_series = int(rng.integers(5, 120)), int(rng.integers(1, 4))
        if case % 50 == 0:
            n_series = 2000  # flat_spans works in chunks of rows; many series make more than one
        window = int(rng.integers(2, min(n, 30) + 1))
        steps = np.repeat(rng.normal(size=(n // 5 + 1, n_series)), 5, axis=0)[:n]
        X = rng.choice([0.0, 0.1, 12.6, 1e6]) + steps * rng.choice([0.0, 1e-12, 1.0])
        noisy = rng.random(X.shape) < rng.choice([0.0, 0.05, 0.5])
        X[noisy] += rng.normal(size=noisy.sum()) * rng.choice([1e-15, 1e-9, 1.0])
        for _ in range(int(rng.integers(0, 3))):
            X[rng.integers(n), rng.integers(n_series)] = rng.choice([np.nan, np.inf, -np.inf])
        frames = sliding_window_view(X, window, axis=0).transpose(0, 2, 1)
        spread, magnitude = np.ptp(frames, axis=1), np.abs(frames).max(axis=1)
        for rtol in (FLAT_RTOL, ROUNDING_RTOL):
            expected = np.isfinite(spread) & (spread <= rtol * magnitude)
            np.testing.assert_array_equal(flat_windows(frames, rtol), expected)
            X_in = np.array(X, order=rng.choice(["C", "F"]))  # a copy, to see it is left alone
            np.testing.assert_array_equal(flat_spans(X_in, window, rtol), expected)
            np.testing.assert_array_equal(X_in, X)


def test_windowstats_matches_each_window():
    x = RNG.normal(size=57)
    ws = WindowStats(window=13, step=4, stats=("mean", "max"))
    out = ws.fit_transform(x)
    for row, t in zip(out, ws.output_times(57), strict=True):
        np.testing.assert_allclose(row, [x[t - 12 : t + 1].mean(), x[t - 12 : t + 1].max()])


def test_windowstats_every_stat_matches_each_window():
    # every statistic, in an order unlike the internal one, on two series
    rng = np.random.default_rng(7)  # own generator: leaves RNG's sequence for later tests as is
    X = np.c_[rng.normal(size=90), rng.standard_t(3, size=90) + 50.0]
    stats = ("rms", "kurtosis", "min", "skew", "ptp", "std", "max", "mean")
    ws = WindowStats(window=17, step=3, stats=stats)
    out = ws.fit_transform(X)
    names = ws.feature_names(["a", "b"])
    reference = {
        "mean": np.mean,
        "std": np.std,
        "skew": scipy.stats.skew,
        "kurtosis": scipy.stats.kurtosis,
        "min": np.min,
        "max": np.max,
        "ptp": np.ptp,
        "rms": lambda w: np.sqrt(np.mean(w**2)),
    }
    for row, t in zip(out, ws.output_times(90), strict=True):
        for j, series in enumerate("ab"):
            window = X[t - 16 : t + 1, j]
            for stat in stats:
                got = row[names.index(f"{series}:{stat}")]
                np.testing.assert_allclose(got, reference[stat](window), rtol=1e-10, atol=1e-12)


def test_nan_in_a_window_stays_nan():
    X = RNG.normal(size=(100, 2))
    X[50:55, 1] = np.nan
    ws = WindowStats(window=10, stats=("mean", "skew", "kurtosis"))
    out = ws.fit_transform(X)
    names = ws.feature_names(["a", "b"])
    hit = (ws.output_times(100) >= 50) & (ws.output_times(100) < 64)
    for stat in ("mean", "skew", "kurtosis"):
        assert np.isnan(out[hit, names.index(f"b:{stat}")]).all()
        assert np.isfinite(out[hit, names.index(f"a:{stat}")]).all()
    rc = RollingCorr(window=10, shift=False)
    assert np.isnan(rc.fit_transform(X)[hit, 0]).all()


def test_windowstats_rejects_unknown_stat():
    with pytest.raises(ValueError):
        WindowStats(stats=("median",))


def test_forecastresidual_reveals_missing_cycle():
    n = 1000
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 40) + 0.05 * RNG.normal(size=n)
    x[700:740] = 0.0  # one cycle missing; level and range stay normal
    fr = ForecastResidual()
    out = fr.fit(x[:600]).transform(x)
    times = fr.output_times(n)
    assert fr.periods_ == [40] or abs(fr.periods_[0] - 40) <= 1
    resid = np.abs(out[:, 0])
    assert resid[(times >= 700) & (times < 740)].mean() > 5 * resid[times < 600].mean()


def test_forecastresidual_scales_by_sample_spread():
    def sampler(history, horizon):
        return np.stack([np.full(horizon, history[-1] + d) for d in (-1.0, 1.0)])

    fr = ForecastResidual(forecaster=sampler, context=5, horizon=2)
    x = np.arange(20.0)
    out = fr.fit(x).transform(x)
    # mean forecast is the last value, spread (std) is 1, so residual = steps ahead
    np.testing.assert_allclose(out[:4, 0], [1.0, 2.0, 1.0, 2.0])


def test_seasonal_naive():
    f = seasonal_naive(3)
    np.testing.assert_array_equal(f(np.array([1.0, 2, 3, 4, 5, 6]), 5), [4, 5, 6, 4, 5])
    with pytest.raises(ValueError, match="shorter than period"):
        f(np.array([1.0, 2]), 1)


def test_forecastresidual_context_shorter_than_period():
    x = np.sin(2 * np.pi * np.arange(400) / 40)
    with pytest.raises(ValueError, match="shorter than the estimated period"):
        ForecastResidual(context=10).fit(x)
    out = ForecastResidual(context=40).fit(x).transform(x)
    assert np.abs(out).max() < 1e-9


def test_forecastresidual_no_period_in_noise():
    from scipy.signal import lfilter

    # strongly autocorrelated noise used to get a period in 9 of these 10 seeds
    found = [
        ForecastResidual()
        .fit(lfilter([1], [1, -0.98], np.random.default_rng(s).normal(size=2000)))
        .periods_
        for s in range(10)
    ]
    assert sum(p != [1] for p in found) <= 1


def test_forecastresidual_needs_fit():
    with pytest.raises(RuntimeError):
        ForecastResidual().transform(np.zeros(50))


def test_window_longer_than_series():
    with pytest.raises(ValueError):
        WindowStats(window=100).fit_transform(np.zeros(50))
