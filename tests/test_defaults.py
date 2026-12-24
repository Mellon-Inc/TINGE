import numpy as np
import pytest

import tingescan as tg
from tingescan.defaults import NO_PERIOD_WINDOW, WINDOW_RULE, default_window


def _sine(n, period, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.sin(2 * np.pi * t / period) + noise * rng.normal(size=n)


def test_one_series_gets_slope_bandpower_and_window_stats():
    ts = tg.default_transforms(_sine(2000, 40))
    assert [type(t) for t in ts] == [tg.Slope, tg.BandPower, tg.WindowStats]
    slope, band, stats = ts
    assert slope.window == 11 and slope.orders == (1, 2)  # 40 // 4 made odd
    assert band.window == 40 and stats.window == 40


def test_two_or_more_series_add_correlations_in_pairs_up_to_eight():
    x = _sine(2000, 40)
    few = tg.default_transforms(np.c_[x, x[::-1]])
    assert isinstance(few[-1], tg.RollingCorr) and few[-1].pairs and few[-1].window == 40
    many = tg.default_transforms(np.tile(x[:, None], 9))
    assert isinstance(many[-1], tg.RollingCorr) and not many[-1].pairs


def test_small_windows_are_raised_to_the_floors_of_each_transform():
    slope, band, stats, corr = tg.default_transforms(np.c_[_sine(500, 8), _sine(500, 8, seed=1)])
    assert (slope.window, band.window, stats.window, corr.window) == (5, 32, 8, 20)


def test_a_given_window_is_used_as_is():
    ts = tg.default_transforms(_sine(2000, 40), window=100)
    assert [t.window for t in ts] == [25, 100, 100]
    # not capped at an eighth of the data, unlike an estimated window
    assert [t.window for t in tg.default_transforms(_sine(500, 40), window=200)] == [51, 200, 200]


def test_eight_series_still_get_pairs():
    x = _sine(2000, 40)
    assert tg.default_transforms(np.tile(x[:, None], 8))[-1].pairs


def test_bad_windows_and_inputs_are_rejected():
    with pytest.raises(ValueError, match=">= 2"):
        tg.default_transforms(_sine(2000, 40), window=1)
    with pytest.raises(ValueError, match="rule"):
        default_window(_sine(2000, 40), rule="fft")
    x = _sine(2000, 40)
    x[100] = np.nan
    for call in (default_window, tg.default_transforms):
        with pytest.raises(ValueError, match="NaN"):
            call(x)
        with pytest.raises(ValueError, match="no samples or no series"):
            call(np.empty((0, 1)))
        with pytest.raises(ValueError, match="no samples or no series"):
            call(np.empty((100, 0)))
    with pytest.raises(ValueError, match="no samples or no series"):
        tg.Pipeline().fit(np.empty((0, 1)))


def test_rule_period_gives_the_period_or_64_without_one():
    assert default_window(_sine(2000, 40), rule="period") == 40
    noise = np.random.default_rng(1).normal(size=2000)
    assert NO_PERIOD_WINDOW == 64 and default_window(noise, rule="period") == 64


def test_the_default_rule_is_acf():
    assert WINDOW_RULE == "acf"
    noise = np.random.default_rng(1).normal(size=2000)
    assert default_window(noise, rule="period") == 64
    # like TSB-AD, rule "acf" takes the highest peak, here one of the noise
    assert default_window(noise) == default_window(noise, rule="acf") == 132
    assert [t.window for t in tg.default_transforms(noise)] == [33, 132, 132]


def test_acf_rule_takes_the_highest_autocorrelation_peak():
    assert default_window(_sine(3000, 50), rule="acf") == 50
    t = np.arange(3000)
    two_cycles = np.sin(2 * np.pi * t / 30) + np.sin(2 * np.pi * t / 90)
    assert default_window(two_cycles, rule="acf") == 90  # the first peak is at 30


def test_acf_rule_falls_back_to_64_where_tsb_ad_takes_125():
    assert default_window(_sine(3000, 5), rule="acf") == 64  # peak before lag 6
    assert default_window(_sine(4000, 250), rule="acf") == 249  # up to lag 303 is kept
    assert default_window(_sine(4000, 350), rule="acf") == 64  # beyond it is not
    assert default_window(np.arange(3000.0), rule="acf") == 64  # no peak
    assert default_window(np.ones(3000), rule="acf") == 64  # constant


def test_acf_rule_reads_the_first_20000_values():
    t = np.arange(30000)
    x = np.where(t < 2000, np.sin(2 * np.pi * t / 30), np.sin(2 * np.pi * t / 90))
    assert default_window(x, rule="acf") == 90
    y = np.where(t < 20000, np.sin(2 * np.pi * t / 50), np.sin(2 * np.pi * t / 120))
    assert default_window(y, rule="acf") == 50


def test_acf_rule_uses_the_series_with_the_clearest_period():
    for clear, unclear in [(0, 1), (1, 0)]:
        x = np.empty((3000, 2))
        x[:, clear] = _sine(3000, 70, noise=0.05, seed=3)
        x[:, unclear] = _sine(3000, 30, noise=2.0, seed=2)
        assert default_window(x, rule="acf") == 70
    # a drifting, noisy series has autocorrelation near 1 and must not win on that
    rng = np.random.default_rng(5)
    drift = np.cumsum(rng.normal(size=3000)) + 5 * rng.normal(size=3000)
    assert default_window(np.c_[_sine(3000, 50, noise=0.3), drift], rule="acf") == 50
    # without a clear period, the first series as in TSB-AD
    noise = np.random.default_rng(1).normal(size=(3000, 2))
    assert default_window(noise, rule="acf") == default_window(noise[:, 0], rule="acf")


def test_window_is_capped_at_an_eighth_of_the_data_and_raised_to_8():
    assert default_window(_sine(400, 120)) == 50
    assert default_window(_sine(2000, 7)) == 8
    assert default_window(_sine(2000, 4), rule="period") == 8
    assert default_window(_sine(40, 10)) == 8  # above 40 / 8: 8 is the floor


def test_too_short_data_say_how_many_samples_are_needed():
    with pytest.raises(ValueError, match="at least 32 samples"):
        tg.default_transforms(_sine(31, 5))
    assert [t.window for t in tg.default_transforms(_sine(32, 5))] == [5, 32, 8]


def test_pipeline_without_transforms_uses_the_defaults():
    x = _sine(3000, 50)
    x[2500:2520] += 3.0
    pipe = tg.Pipeline().fit(x[:2000])
    assert pipe.window_ == 50
    assert [repr(t) for _, t in pipe.steps_] == [repr(t) for t in tg.default_transforms(x[:2000])]
    s = pipe.score(x)
    assert 2500 <= int(np.nanargmax(s)) < 2570  # within a window after the event
    assert pipe.explain(int(np.nanargmax(s))).feature


def test_pipeline_defaults_are_built_at_fit_and_left_unchanged_after():
    pipe = tg.Pipeline()
    assert pipe.transforms is None and repr(pipe).startswith("Pipeline(transforms=None")
    pipe.fit(_sine(2000, 40))
    assert pipe.window_ == 40
    pipe.fit(_sine(2000, 60))  # refitting estimates again
    assert pipe.window_ == 60 and pipe.transforms is None
    pipe.fit(np.arange(3000.0))  # no peak: rule "acf" falls back to 64
    assert pipe.window_ == 64 and [t.window for _, t in pipe.steps_] == [17, 64, 64]


def test_after_a_failed_refit_window_and_steps_still_match():
    pipe = tg.Pipeline().fit(_sine(2000, 40))
    with pytest.raises(ValueError, match="at least 32 samples"):
        pipe.fit(_sine(30, 5))
    assert pipe.window_ == 40 and [t.window for _, t in pipe.steps_] == [11, 40, 40]


def test_given_transforms_leave_no_window():
    pipe = tg.Pipeline([tg.Raw()]).fit(_sine(500, 40))
    assert pipe.window_ is None


def test_an_empty_transform_list_is_still_an_error():
    with pytest.raises(ValueError, match="at least one transform"):
        tg.Pipeline([])


def test_with_alignment_the_window_comes_from_the_aligned_data():
    x = _sine(4000, 100, noise=0.05)
    pipe = tg.Pipeline(align=tg.CycleAligner(period=100)).fit(x[:3000])
    inner, _ = pipe._inner(np.asarray(x[:3000])[:, None])
    assert pipe.window_ == default_window(inner)
