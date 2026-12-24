import numpy as np
import pytest

import tingescan as tg
from tingescan._scaling import location_scale, location_scale_tolerance


def _deviation(pipe, x, t, feature):
    explanation = pipe.explain(t, x)
    return float(explanation.deviation[explanation.feature.index(feature)])


@pytest.mark.filterwarnings("ignore:overflow encountered in square")  # robust=False at 1e300
@pytest.mark.parametrize("robust", [True, False])
def test_rounding_residue_is_no_spread(robust):
    # constant up to the last bits, as window statistics of a two-valued series are;
    # a column of 0.4 alone already has a standard deviation of about 5.6e-17
    rng = np.random.default_rng(1)
    column = 4.129483209670112 + rng.choice([-1, 0, 1], size=300) * 8.9e-16
    huge = 1e300 + rng.choice([-1, 0, 1], size=300) * np.spacing(1e300)  # std overflows
    X = np.c_[column, np.full(300, 0.4), rng.normal(size=300), huge]
    _, spread = location_scale(X, robust=robust)
    assert spread[0] == 1.0 and spread[1] == 1.0 and spread[3] == 1.0
    assert 0.5 < spread[2] < 2.0


def test_an_exactly_constant_column_gets_the_rounding_tolerance():
    # it must not reach the std fallback, where a zero scale would leave no tolerance
    _, spread, tolerance = location_scale_tolerance(np.full((1000, 1), 1.0))
    assert spread[0] == 1.0 and tolerance[0] == 1e-12


def test_mostly_constant_column_falls_back_to_its_real_spread():
    # the MAD is rounding residue, and real excursions on 2% of the rows give a real std
    column = 2.0 + np.tile([-1.0, 1.0], 200) * 4.4e-16
    column[:8] = 7.0
    _, spread = location_scale(column[:, None])
    assert spread[0] == pytest.approx(column.std())


def test_residue_around_zero_with_real_jumps_falls_back_to_the_std():
    # a feature that is 0 up to rounding except where a window holds a step
    # (2.5% of the rows here), as a transform that leaves rounding residue on
    # flat stretches gives
    column = np.tile([1.0, -1.0, 0.5, -0.5], 100) * 1e-9
    column[50:60] = 1e8
    _, spread = location_scale(column[:, None])
    assert spread[0] == pytest.approx(column.std())


def test_far_rows_are_real_variation_only_above_one_percent():
    column = np.tile([1.0, -1.0, 0.5, -0.5], 250) * 1e-9
    column[:10] = 1e8  # 1% of the rows: outliers, the MAD stays
    _, spread = location_scale(column[:, None])
    assert spread[0] < 1e-8
    column[10] = 1e8  # 1.1%: real variation that the MAD misses
    _, spread = location_scale(column[:, None])
    assert spread[0] == pytest.approx(column.std())


@pytest.mark.parametrize(
    ("base", "noise", "far"), [(0.0, 1e-6, -9999.0), (0.0, 1.0, 1e10), (1e7, 1e-3, 0.0)]
)
def test_one_far_value_in_training_does_not_set_the_spread(base, noise, far):
    # a fill value, a glitch, a dropout: more than a billion noise sds away, but
    # one row; the noise sets the spread, and a later shift of ten sds stands out
    rng = np.random.default_rng(16)
    x = np.c_[base + noise * rng.normal(size=4000), rng.normal(size=4000)]
    x[300, 0] = far
    x[3000:3100, 0] += 10 * noise
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:2000])
    assert pipe.spread_[0] == pytest.approx(noise, rel=0.2)
    s = pipe.score(x)
    assert np.nanmax(s[3000:3100]) > 2 * np.nanmax(s[2000:3000])


def test_small_but_real_spread_is_kept():
    X = 1e-12 * np.random.default_rng(2).normal(size=(300, 1))
    _, spread = location_scale(X)
    assert 1e-13 < spread[0] < 1e-11


def test_infinite_and_missing_values_keep_the_old_spread():
    X = np.random.default_rng(3).normal(size=(300, 2))
    X[5, 0] = np.inf
    X[7, 1] = np.nan
    _, spread, tolerance = location_scale_tolerance(X)
    assert 0.5 < spread[0] < 2.0  # the median and MAD ignore one infinity
    assert spread[1] == 1.0  # NaN makes the median NaN and the spread 1, as before
    assert (tolerance == 0.0).all()


def test_infinities_are_not_far_values():
    # far values on 0.5% of the rows and infinities on 2%: only the far values
    # count, so they stay outliers and the MAD stays
    column = 1e-9 * np.tile([1.0, -1.0, 0.5, -0.5], 250)
    column[:5] = 1e8
    column[100::50] = np.inf
    _, spread = location_scale(column[:, None])
    assert spread[0] < 1e-8


@pytest.mark.parametrize(
    ("glitches", "times", "falls_back"),
    [(0, 1.1e9, True), (0, 0.9e9, False), (10, 2000.0, False), (10, 0.9e9, False)],
)
def test_far_values_start_at_a_billion_spreads(glitches, times, falls_back):
    # noise and 2% of the rows `times` its scaled MAD away: beyond a billion MADs
    # they are real variation and the std is used, below it the MAD stays; glitches
    # at 1e30 on 0.5% of the rows do not change that
    column = np.random.default_rng(20).normal(size=2000)
    column[: 40 + glitches] = 1e30  # above the rest: the median and MAD stay put
    centre = np.median(column)
    mad = 1.4826 * np.median(np.abs(column - centre))
    column[:40] = centre + times * mad
    _, spread = location_scale(column[:, None])
    expected = column.std() if falls_back else mad
    assert spread[0] == pytest.approx(expected, rel=1e-9)


def test_one_glitch_does_not_mute_a_column_with_regular_peaks():
    # peaks of 2000 noise sds on 2% of the rows and one glitch at 1e10: the MAD
    # stays, and a later shift of 50 sds stands out
    x = np.random.default_rng(8).normal(size=(6000, 1))
    x[::50] += 2000.0
    x[301] = 1e10
    x[4000:4100] += 50.0
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:3000])
    assert pipe.spread_[0] == pytest.approx(1.0, rel=0.1)
    s = pipe.score(x)
    clean = np.r_[s[3000:4000], s[4100:]][np.r_[3000:4000, 4100:6000] % 50 != 0]
    assert np.nanmin(s[4000:4100]) > 2 * np.nanmax(clean)


def test_the_far_share_counts_finite_values():
    # 8 far values among 600 finite ones (1.3%) and 400 infinities (0.8% of all rows)
    column = np.tile([1.0, -1.0, 0.5, -0.5], 250) * 1e-9
    column[600:] = np.inf
    column[:8] = 1e8
    _, spread = location_scale(column[:, None])
    assert spread[0] == pytest.approx(column[:600].std())


def test_one_infinity_does_not_spoil_the_standard_deviation():
    column = np.tile([1.0, -1.0, 0.5, -0.5], 250) * 1e-9
    column[50:75] = 1e8  # 2.5% far: the std is used
    column[500] = np.inf
    _, spread = location_scale(column[:, None])
    finite = np.isfinite(column)
    assert spread[0] == pytest.approx(column[finite].std())


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("infinity", [False, True])
@pytest.mark.parametrize(
    ("offset", "noise", "far"),
    [(0.0, 1e-11, 1e300), (0.0, 1e-310, 1e-300), (1e-152, 0.0, 1e-162)],
)
def test_the_std_neither_overflows_nor_underflows(offset, noise, far, infinity):
    column = offset + noise * np.tile([1.0, -1.0, 0.5, -0.5], 250)
    size = np.random.default_rng(33).uniform(0.5, 1.0, size=20)
    column[::100] = offset + far * size[:10]  # 2% far, on both sides
    column[50::100] = offset - far * size[10:]
    if infinity:
        column[7] = np.inf
    _, spread = location_scale(column[:, None])
    finite = column[np.isfinite(column)] - offset
    assert spread[0] == pytest.approx(far * (finite / far).std(), rel=1e-9, abs=0)


@pytest.mark.filterwarnings("error")
def test_noise_near_the_float_limit_keeps_its_mad():
    # a billion of its MADs overflows, and no finite value lies beyond that
    column = 1e300 * np.random.default_rng(34).normal(size=500)
    _, spread = location_scale(column[:, None])
    mad = 1.4826 * np.median(np.abs(column - np.median(column)))
    assert spread[0] == pytest.approx(mad, rel=1e-12)


def test_the_std_is_numpys_std_bit_for_bit():
    # main took numpy's std where the MAD is 0; keeping its last bits keeps the
    # order of near ties in the benchmark's raw rows
    rng = np.random.default_rng(32)
    X = np.full((1001, 40), 0.3)
    for j in range(40):
        X[rng.choice(1001, 400, replace=False), j] = 7.1 + 3.3 * rng.normal(size=400)
    _, spread = location_scale(X)
    np.testing.assert_array_equal(spread, [X[:, j].std() for j in range(40)])


def test_the_std_is_taken_around_the_mean_of_signed_values():
    # a MAD of 0 and values on both sides of the median
    column = np.zeros(1000)
    column[:100] = 1.0
    column[100:200] = -1.0
    _, spread = location_scale(column[:, None])
    assert spread[0] == pytest.approx(column.std(), rel=1e-12)


@pytest.mark.parametrize(
    ("offset", "noise", "jump"),
    [(1e7, 1e-3, 10.0), (0.0, 1e-3, 1e10), (1000.0, 0.0, 1.0), (0.0, 1e-310, 1e-300)],
)
def test_standardising_twice_keeps_the_choice(offset, noise, jump):
    # the ZScore detector standardises the pipeline's output again; whether it
    # falls back to the std must not change once the data are centred and scaled
    x = offset + noise * np.random.default_rng(19).normal(size=(6000, 1))
    x[:3000:40] += jump  # 2.5% of training
    x[4000:4100] += 10 * noise + 0.1 * jump
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:3000])
    assert pipe.detector_.spread_[0] == pytest.approx(1.0)
    # with one feature, the score is the size of its deviation
    assert pipe.score(x)[4050] == pytest.approx(abs(_deviation(pipe, x, 4050, "raw/x0")))


def test_a_subnormal_mad_keeps_the_choice_when_standardised_again():
    # the scaled MAD is rounded to the subnormal grid (1.48 steps become 1), the
    # limit of a billion MADs is not: 2% of the rows at 1.2e9 steps stay within it
    column = np.tile([1.0, -1.0, 2.0, -2.0, 0.0], 400) * 5e-324
    column[::50] = 6e-315
    centre, spread = location_scale(column[:, None])
    assert spread[0] < 1e-322  # the MAD, not the std of 8e-316
    _, again = location_scale((column[:, None] - centre) / spread)
    assert 1.0 <= again[0] <= 2.0  # the MAD again, not 1e-8


def test_two_valued_series_scores_do_not_hang_on_the_last_bit():
    # every training window holds the same count of spikes, so the window
    # statistics are constant on training up to rounding; nudging the input
    # must not move the scores by more than rounding
    x = np.zeros(1200)
    x[::50] = 20.0
    assert x[1010] == 0.0
    x[1010] = 20.0  # an extra spike between two regular ones
    pipe = tg.Pipeline([tg.WindowStats(window=100)]).fit(x[:600])
    a = pipe.score(x)
    assert np.nanmax(a[1010:1110]) > 3.0  # the extra spike is seen
    for nudged in (np.nextafter(x, np.inf), x + 1e-12):
        assert np.nanmax(np.abs(pipe.score(nudged) - a)) < 1e-9


@pytest.mark.parametrize("level", [0.4, 20.0, 123.456])
def test_a_feature_constant_up_to_rounding_is_measured_in_its_own_units(level):
    # a series stuck on the training part, up to its last bit, that later moves by 5
    rng = np.random.default_rng(5)
    off = rng.choice([-1, 0, 1], size=800)
    x = np.c_[level + off * np.spacing(level), rng.normal(size=800)]
    x[700:720, 0] = level + 5.0
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:500])
    # times on the scored part where the stuck value is one ulp off
    residue = 500 + np.flatnonzero(off[500:700])[:5]
    assert len(residue) == 5
    for t in residue:
        assert _deviation(pipe, x, t, "raw/x0") == 0.0
    assert _deviation(pipe, x, 710, "raw/x0") == pytest.approx(5.0)


def test_a_real_excursion_in_training_is_not_rounding():
    # one excursion of ten rounding levels among 2000 constant rows: the std
    # (2.2e-10) is below the level (1e-9), but the excursion is real
    x = np.c_[np.full(3000, 1000.0), np.random.default_rng(9).normal(size=3000)]
    x[100, 0] += 1e-8
    x[2500, 0] += 1e-8
    assert x[:2000, 0].std() < 1e-12 * 1000.0
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:2000])
    assert pipe.tolerance_[0] == 0.0
    expected = (x[2500, 0] - 1000.0) / x[:2000, 0].std()
    assert _deviation(pipe, x, 2500, "raw/x0") == pytest.approx(expected)


def test_real_noise_far_below_the_value_is_not_rounding():
    # the window mean of a signal at 1e6 with noise of 0.01 varies by less than a
    # billionth of its value; a level shift of five noise sds must still stand out
    x = 1e6 + 0.01 * np.random.default_rng(12).normal(size=6000)
    x[4000:4500] += 0.05
    pipe = tg.Pipeline([tg.WindowStats(window=200, stats=("mean",))]).fit(x[:3000])
    assert (pipe.tolerance_ == 0.0).all()
    s = pipe.score(x)
    assert np.nanmax(s[4100:4500]) > 5 * np.nanmax(s[3200:4000])
    # noise of 5 on 1e10 is below a billionth too
    noise = 1e10 + 5 * np.random.default_rng(13).normal(size=(3000, 1))
    _, spread, tolerance = location_scale_tolerance(noise)
    assert spread[0] == pytest.approx(5.0, rel=0.1) and tolerance[0] == 0.0


def test_residue_above_the_level_is_set_to_zero_on_training_too():
    # residue that strays two levels (2**-39 is about 1.8e-12 next to 1.0, and
    # exact): the tolerance covers it, so the detector after the pipeline sees an
    # exactly constant column
    column = np.ones(800)
    column[::97] += np.resize([2.0**-39, -(2.0**-39)], len(column[::97]))
    x = np.c_[column, np.random.default_rng(10).normal(size=800)]
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:500])
    assert pipe.tolerance_[0] == 2.0**-39
    assert pipe.detector_.spread_[0] == 1.0
    for t in (582, 679):  # one of each sign on the scored part
        assert column[t] != 1.0
        assert _deviation(pipe, x, t, "raw/x0") == 0.0


@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_a_huge_constant_that_moves_is_measured_in_its_own_units():
    # the standard deviation of rounding residue at 1e300 overflows
    rng = np.random.default_rng(11)
    stuck = 1e300 + rng.choice([-1, 0, 1], size=800) * np.spacing(1e300)
    x = np.c_[stuck, rng.normal(size=800)]
    x[700, 0] = 2e300
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:500])
    assert pipe.spread_[0] == 1.0
    assert _deviation(pipe, x, 700, "raw/x0") == pytest.approx(1e300)


def test_an_all_zero_feature_is_measured_in_its_own_units():
    x = np.c_[np.zeros(800), np.random.default_rng(6).normal(size=800)]
    x[700, 0] = 5.0
    pipe = tg.Pipeline([tg.Raw()]).fit(x[:500])
    assert _deviation(pipe, x, 600, "raw/x0") == 0.0
    assert _deviation(pipe, x, 700, "raw/x0") == 5.0


def test_a_tiny_constant_that_moves_gives_finite_scores():
    x = np.c_[np.full(800, 1e-300), np.random.default_rng(7).normal(size=800)]
    x[700:720, 0] = 1.0
    steps = [tg.Raw(), tg.WindowStats(window=10, stats=("rms", "std"))]
    pipe = tg.Pipeline(steps, detector=tg.ZScore(aggregate="rms")).fit(x[:500])
    s = pipe.score(x)
    assert np.isfinite(s[9:]).all()


def test_pipelines_fitted_before_the_tolerance_was_kept_still_score():
    # a pipeline unpickled from an earlier version has no tolerance_; it scores
    # as before, dividing the residue of a constant column by its spread
    rng = np.random.default_rng(8)
    stuck = 0.4 + rng.choice([-1, 0, 1], size=600) * np.spacing(0.4)
    x = np.c_[stuck, rng.normal(size=600)]
    pipe = tg.Pipeline([tg.Raw(), tg.Slope(window=9)]).fit(x[:400])
    assert pipe.tolerance_[0] > 0  # raw/x0 is constant up to rounding
    t = 400 + int(np.flatnonzero(stuck[400:] != 0.4)[0])
    assert _deviation(pipe, x, t, "raw/x0") == 0.0
    del pipe.tolerance_
    assert np.isfinite(pipe.score(x)[8:]).all()
    expected = abs(stuck[t] - pipe.centre_[0]) / pipe.spread_[0]
    assert _deviation(pipe, x, t, "raw/x0") == expected > 0


def test_a_slow_sensor_with_rare_steps_is_not_divided_by_rounding():
    # read at a resolution of 1 and flat between a few steps, as a slow
    # temperature is: steps reach about 0.4% of the slope's training rows, too
    # few to count as real variation, so the slope's MAD sets the spread. It is
    # 0 now, and the standard deviation of the steps is used; when flat windows
    # gave rounding residue, every later step scored about 2.7e16.
    rng = np.random.default_rng(1)
    t = np.arange(4000)
    runs = [
        np.c_[np.round(80 + 1.2 * np.sin(t / 900 + rng.uniform(0, 6))), 0.5 * rng.normal(size=4000)]
        for _ in range(26)
    ]
    transforms = [tg.Slope(window=5), tg.BandPower(window=32), tg.WindowStats(window=16)]
    pipe = tg.Pipeline(transforms).fit(np.concatenate(runs[:20]))
    assert max(np.nanmax(pipe.score(r)) for r in runs[20:]) < 100
