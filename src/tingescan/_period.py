"""Period estimation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from tingescan.base import as_bundle

MIN_STRENGTH = 0.3
"""Autocorrelation a period must reach to count. White noise of 2,000 samples
stays below 0.1, but shorter noise reaches more (median about 0.14 at 200
samples and 0.18 at 60), so a short noisy series can still get a period.
Strongly autocorrelated noise (AR(1) with coefficient 0.98) mostly stays below
0.3, while a sine buried in noise of equal amplitude reaches about 0.35."""


def autocorrelation(x: ArrayLike) -> np.ndarray:
    """Normalised autocorrelation of a 1-D series for lags 0..n-1 (via FFT)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, size)
    acf = np.fft.irfft(spec * np.conj(spec), size)[:n]
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


def _detrend(x: ArrayLike) -> np.ndarray:
    """Remove the least-squares line, so a slow drift does not hide the period."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 3:
        return x
    t = np.arange(len(x), dtype=np.float64)
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)


def periodicity(
    x: ArrayLike, min_period: int = 2, max_period: int | None = None
) -> tuple[int, float]:
    """Dominant period of ``x`` in samples and its autocorrelation (0 to 1).

    The period is the lag with the highest autocorrelation after the first zero
    crossing of the linearly detrended series, searched up to ``max_period``
    (default: a third of the length). Returns ``(1, 0.0)`` when the
    autocorrelation never turns positive again. Any lag is returned with its
    strength, however weak; compare it with :data:`MIN_STRENGTH`.
    """
    acf = autocorrelation(_detrend(x))
    n = len(acf)
    hi = min(max_period or n // 3, n - 1)
    if hi <= min_period:
        return 1, 0.0
    below = np.flatnonzero(acf[1:] <= 0)
    if below.size == 0:
        return 1, 0.0
    start = max(min_period, int(below[0]) + 1)
    if start >= hi:
        return 1, 0.0
    lag = start + int(np.argmax(acf[start : hi + 1]))
    return (lag, float(acf[lag])) if acf[lag] > 0 else (1, 0.0)


def estimate_period(
    x: ArrayLike,
    min_period: int = 2,
    max_period: int | None = None,
    min_strength: float = MIN_STRENGTH,
) -> int:
    """Return the dominant period of ``x`` in samples, or 1 if none is found.

    See :func:`periodicity`. A period whose autocorrelation is below
    ``min_strength`` does not count.
    """
    period, strength = periodicity(x, min_period, max_period)
    return period if strength >= max(min_strength, np.finfo(float).tiny) else 1


def clearest_period(X: ArrayLike, min_strength: float = MIN_STRENGTH) -> tuple[int, int | None]:
    """The clearest period among the series and the series it comes from.

    Returns ``(1, None)`` if no series repeats clearly (see :func:`periodicity`
    and :data:`MIN_STRENGTH`); ties go to the first series.
    """
    data = as_bundle(X)
    best_period, best_strength, best_series = 1, 0.0, None
    for j in range(data.shape[1]):
        period, strength = periodicity(data[:, j])
        if strength > best_strength:
            best_period, best_strength, best_series = period, strength, j
    return (best_period, best_series) if best_strength >= min_strength else (1, None)


def data_period(X: ArrayLike, min_strength: float = MIN_STRENGTH) -> int:
    """The clearest period among the series, or 1 if none repeats clearly."""
    return clearest_period(X, min_strength)[0]
