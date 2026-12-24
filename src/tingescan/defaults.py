"""The transforms a pipeline uses when none are given.

The set is the one measured as the ``fixed`` condition of the TSB-AD benchmark
(``benchmarks/tsb_ad``): slopes, band powers and window statistics of every
series, and how the series' correlations move when there are two or more. One
window size ``w``, estimated from the training data, sets every window.

Two rules estimate ``w``; :data:`WINDOW_RULE` names the one used by default.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from tingescan._period import autocorrelation, clearest_period
from tingescan.base import Transform, as_bundle
from tingescan.transforms import BandPower, RollingCorr, Slope, WindowStats

MIN_WINDOW = 8
NO_PERIOD_WINDOW = 64
"""Window when the data have no clear period (rule ``"period"``): the long
window :func:`tingescan.default_candidates` uses for such data."""
ACF_MAX_LAG = 400
ACF_MAX_LENGTH = 20_000
ACF_FALLBACK_WINDOW = NO_PERIOD_WINDOW
"""Rule ``"acf"`` follows ``find_length_rank`` of TSB-AD 1.5 (Apache-2.0) on one
series of the training data, its first 20,000 values, with no trend removed:
the lag of the highest local peak of the autocorrelation between lags 4 and
400, kept if it is from 6 to 303. When there is no peak, or it lies outside
that range, the window is this value, 64, where TSB-AD takes 125: on TSB-AD-U,
in the series where neither the training part nor the whole series had a peak
in range, 64 scored better than 125 with detector ZScore. The highest peak
need not be a period: in noise it is often a chance bump, and with a period
longer than about 400 it is a shorter lag (a bump on the slope, a shorter
cycle, or a bump in a trough), so on such data the window changes with the
data. The series is the one whose period is clearest, as rule
``"period"`` picks it, or the first series when none repeats clearly; TSB-AD
uses the first series."""

WindowRule = Literal["period", "acf"]
WINDOW_RULE: WindowRule = "acf"
"""The rule :func:`default_window` and :class:`~tingescan.Pipeline` use when none
is named: ``"period"`` or ``"acf"``. In the TSB-AD benchmark
(``benchmarks/tsb_ad``, detector ZScore) the windows of rule ``"acf"`` scored
on average about as well as the ``fixed`` condition, which takes its window
from the whole series: the mean difference in VUS-PR (``"acf"`` minus
``fixed``) was +0.015 on TSB-AD-U and -0.001 on TSB-AD-M. The pass mark set
before the run, a lower end of the 95 % bootstrap interval of that difference
above -0.02, was met on TSB-AD-U but not on TSB-AD-M (-0.022), and rule
``"acf"`` was kept as the default. The windows of rule ``"period"`` scored lower
on TSB-AD-U, and a long period gave windows of thousands of samples that slowed
the transforms down."""


def default_transforms(X: ArrayLike, window: int | None = None) -> list[Transform]:
    """The transforms :class:`~tingescan.Pipeline` uses when it is given none.

    =============  ================================  ====================
    transform      window                            included
    =============  ================================  ====================
    Slope          ``w // 4`` made odd, at least 5   always (orders 1, 2)
    BandPower      ``w``, at least 32                always
    WindowStats    ``w``                             always
    RollingCorr    ``w``, at least 20                two or more series;
                                                     pairs up to 8 series
    =============  ================================  ====================

    ``w`` is ``window`` when given, used as it is. Otherwise it is estimated
    from ``X`` (see :func:`default_window`). Other arguments keep their
    defaults. Raises ValueError when ``window`` is below 2, when ``X`` is empty
    or holds NaN or infinite values, or when ``X`` is shorter than the longest
    window.
    """
    data = _check_data(X)
    n, n_series = data.shape
    w = default_window(data) if window is None else int(window)
    if w < 2:
        raise ValueError(f"window must be >= 2, got {w}")
    transforms: list[Transform] = [
        Slope(window=max(5, (w // 4) | 1), orders=(1, 2)),
        BandPower(window=max(32, w)),
        WindowStats(window=w),
    ]
    if n_series >= 2:
        transforms.append(RollingCorr(window=max(20, w), pairs=n_series <= 8))
    need = max(t.window for t in transforms)  # type: ignore[attr-defined]
    if n < need:
        raise ValueError(
            f"the default transforms need at least {need} samples (window {w}), got {n}; "
            "pass more data or choose transforms"
        )
    return transforms


def default_window(X: ArrayLike, rule: WindowRule | None = None) -> int:
    """The window size :func:`default_transforms` uses, estimated from ``X``.

    Rule ``"period"``: the clearest period among the series (the lag of the
    highest autocorrelation after the first zero crossing of the detrended
    series, up to a third of its length, if it reaches 0.3), or 64 when none
    repeats clearly. Rule
    ``"acf"``: see :data:`ACF_FALLBACK_WINDOW`. The default rule is
    :data:`WINDOW_RULE`. The result is raised to at least 8 and capped at an
    eighth of the data, so that windows fit well inside it; with fewer than 64
    samples it is 8. Raises ValueError for an unknown rule, and when ``X`` is
    empty or holds NaN or infinite values.
    """
    data = _check_data(X)
    rule = WINDOW_RULE if rule is None else rule
    if rule == "period":
        period, _ = clearest_period(data)
        w = period if period > 1 else NO_PERIOD_WINDOW
    elif rule == "acf":
        w = _acf_window(data)
    else:
        raise ValueError(f"rule must be 'period' or 'acf', got {rule!r}")
    cap = max(MIN_WINDOW, data.shape[0] // 8)
    return int(min(max(w, MIN_WINDOW), cap))


def _check_data(X: ArrayLike) -> np.ndarray:
    data = as_bundle(X)
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("X has no samples or no series")
    if not np.isfinite(data).all():
        raise ValueError("X contains NaN or infinite values; fill or drop them first")
    return data


def _acf_window(data: np.ndarray) -> int:
    """Rule ``"acf"`` (see :data:`ACF_FALLBACK_WINDOW`)."""
    _, series = clearest_period(data)
    # the clearest series rather than the highest peak: a drifting, noisy series
    # has autocorrelation near 1 at every lag, and small bumps there would win
    lag = _acf_lag(data[:, 0 if series is None else series])
    return ACF_FALLBACK_WINDOW if lag is None else lag


def _acf_lag(x: np.ndarray) -> int | None:
    """The window ``find_length_rank(x, rank=1)`` of TSB-AD 1.5 gives for finite
    ``x``, or None where it falls back to 125."""
    x = x[:ACF_MAX_LENGTH]
    if len(x) < 5 or np.ptp(x) == 0:
        return None
    base = 3
    acf = autocorrelation(x)[base : ACF_MAX_LAG + 1]
    inner = acf[1:-1]
    peaks = np.flatnonzero((inner > acf[:-2]) & (inner > acf[2:])) + 1
    if peaks.size == 0:
        return None
    top = peaks[np.argsort(acf[peaks])[::-1][0]]
    if top < 3 or top > 300:
        return None
    return int(top) + base
