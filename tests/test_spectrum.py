import numpy as np
import pytest

from tingescan import Spectrum
from tingescan.spectrum import _sliding_max, view_slope, view_stats

RNG = np.random.default_rng(5)


def _signal(n=3000, period=40, noise=0.1, seed=0):
    t = np.arange(n)
    return np.sin(2 * np.pi * t / period) + noise * np.random.default_rng(seed).normal(size=n)


def test_views_match_direct_computation():
    X = RNG.normal(size=(200, 2)).cumsum(axis=0)
    w = 16
    stats = view_stats(X, w)
    slope = view_slope(X, w)
    for start in (0, 50, 184):
        win = X[start : start + w]
        expected = np.r_[win.std(0), np.ptp(win, 0), win.max(0), win.min(0), win.mean(0)]
        np.testing.assert_allclose(stats[start], expected, rtol=1e-9, atol=1e-9)
        fitted = [np.polyfit(np.arange(w), win[:, j], 1)[0] for j in range(2)]
        np.testing.assert_allclose(slope[start, :2], fitted, rtol=1e-8, atol=1e-10)
        d = np.diff(X[max(start - 1, 0) : start + w], axis=0)[-w:] if start else None
        if d is not None:
            np.testing.assert_allclose(slope[start, 2:], d.std(0), rtol=1e-8, atol=1e-10)


def test_trailing_max_uses_no_later_data():
    z = np.arange(10.0)[::-1]
    padded = np.concatenate([np.full(2, -np.inf), z])
    np.testing.assert_array_equal(
        _sliding_max(padded[:, None], 3)[:, 0], [9, 9, 9, 8, 7, 6, 5, 4, 3, 2]
    )


@pytest.mark.parametrize("placement", ["end", "cover"])
def test_finds_injected_bump_and_explains_it(placement):
    x = _signal()
    x[2000:2030] += 1.5
    sp = Spectrum(placement=placement).fit(x[:1000])
    s = sp.score(x)
    top = int(np.nanargmax(s))
    # "cover" may move the peak up to the largest window (128 here) before the bump
    lower = 1990 if placement == "end" else 2000 - 128
    assert lower <= top <= 2100
    why = sp.explain(top)
    first = next(iter(why))
    assert first.split("@")[0] in ("stats", "slope", "diff")
    assert list(why.values()) == sorted(why.values(), reverse=True)


def test_end_placement_is_causal(monkeypatch):
    # the robust z is taken over the scored batch, so switch it off to see the raw parts
    import tingescan.spectrum as spectrum

    monkeypatch.setattr(spectrum, "_robust_z", lambda s: s)
    x = _signal()
    later = x.copy()
    later[2500:] += 5.0
    for diff in (False, True):
        sp = Spectrum(placement="end", diff=diff).fit(x[:1000])
        # equal up to rounding (the running sums are centred on the batch mean)
        np.testing.assert_allclose(sp.score(x)[:2500], sp.score(later)[:2500], rtol=1e-9)
    cover = Spectrum(placement="cover", diff=False).fit(x[:1000])
    assert not np.allclose(cover.score(x)[:2500], cover.score(later)[:2500], rtol=1e-9)


def test_warm_up_is_nan_with_end_placement():
    x = _signal()
    s = Spectrum(scales=(16, 64)).fit(x[:1000]).score(x)
    assert np.isnan(s[:15]).all() and np.isfinite(s[15:]).all()


def test_cover_has_no_nan():
    x = _signal()
    s = Spectrum(placement="cover").fit(x[:1000]).score(x)
    assert np.isfinite(s).all()


def test_scales_capped_by_training_length():
    x = _signal(n=600)
    sp = Spectrum().fit(x[:200])
    assert sp.scales_ == [16, 32]


def test_multivariate_wide_views_are_projected():
    X = RNG.normal(size=(1500, 12))
    X[1200:1230, 3] += 4.0
    sp = Spectrum(max_dim=8).fit(X[:800])
    assert all(r.axes is not None and r.axes.shape[1] == 8 for r in sp.references_)
    assert not sp.use_diff_  # "auto" adds differences for one series only
    s = sp.score(X)
    assert 1190 <= int(np.nanargmax(s)) <= 1300


def test_constant_training_series_is_finite():
    x = np.r_[np.ones(500), np.ones(100) * 2]
    s = Spectrum(placement="cover").fit(x[:500]).score(x)
    assert np.isfinite(s).all()
    assert s[520:].max() > s[:400].max()


def test_errors():
    with pytest.raises(ValueError):
        Spectrum(views=("fft",))
    with pytest.raises(ValueError):
        Spectrum(placement="middle")
    with pytest.raises(RuntimeError):
        Spectrum().score(np.zeros(100))
    sp = Spectrum().fit(_signal()[:1000])
    with pytest.raises(ValueError):
        sp.score(np.zeros((100, 2)))
    with pytest.raises(RuntimeError):
        Spectrum().fit(_signal()[:1000]).explain(0)


def test_repr_shows_non_defaults():
    assert repr(Spectrum()) == "Spectrum()"
    assert repr(Spectrum(placement="cover", k=5)) == "Spectrum(k=5, placement='cover')"


def test_separate_test_segment_has_no_start_artefact():
    # a fake zero first difference used to make the first window look abnormally calm
    x = np.sin(2 * np.pi * np.arange(6000) / 40)
    alone = Spectrum().fit(x[:3000]).score(x[3000:])
    assert np.nanmax(alone) < 100


def test_diff_must_be_bool_or_auto():
    with pytest.raises(ValueError):
        Spectrum(diff=1)
