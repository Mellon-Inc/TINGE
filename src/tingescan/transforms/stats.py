from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tingescan._windows import ROUNDING_RTOL, flat_range, flat_spans, map_windows, window_end_times
from tingescan.base import Transform


def _window_stats(frames: NDArray[np.float64], stats: tuple[str, ...]) -> NDArray[np.float64]:
    """The requested statistics of each series in frames of shape ``(n_frames, window, n_series)``.

    Intermediates (mean, deviations, variance, flatness) are computed only when a
    requested statistic needs them, and once for all of them. Higher powers of
    the deviations are built by multiplication: ``np.power`` with an exponent
    of 3 or 4 costs many times as much per element and dominated the time on
    long windows. The moments therefore differ from a ``**k`` computation in
    the last bits; the other statistics are bitwise the same as ``np.mean``,
    ``np.std``, ``np.min``, ``np.max``, ``np.ptp`` and the root of the mean of
    ``np.square`` applied along the window axis of the frames (a 1-D call on
    one series' window can differ in the last bit, as it sums in another
    order). Products reuse the arrays of the deviations, so a chunk holds at
    most two arrays of the frames' size at a time. Skew and kurtosis are 0 for
    flat windows (see :func:`~tingescan._windows.flat_windows`), whose deviations
    are rounding residue or variation below 1e-9 of the level. Std, skew and
    kurtosis are NaN where the window holds NaN or an infinity.
    """
    need = set(stats)
    out: dict[str, NDArray[np.float64]] = {}
    if "rms" in need:
        out["rms"] = np.sqrt(np.square(frames).mean(axis=1))
    if need & {"min", "ptp"}:
        out["min"] = frames.min(axis=1)
    if need & {"max", "ptp"}:
        out["max"] = frames.max(axis=1)
    if "ptp" in need:
        out["ptp"] = out["max"] - out["min"]
    if need & {"mean", "std", "skew", "kurtosis"}:
        out["mean"] = frames.mean(axis=1)
    if need & {"std", "skew", "kurtosis"}:
        flat = None
        if need & {"skew", "kurtosis"}:
            high = out["max"] if "max" in out else frames.max(axis=1)
            low = out["min"] if "min" in out else frames.min(axis=1)
            flat = flat_range(high, low)
        centred = frames - out["mean"][:, None, :]
        # the squares overwrite the deviations unless skew still needs them
        sq = centred * centred if "skew" in need else np.multiply(centred, centred, out=centred)
        var = sq.mean(axis=1)
        out["std"] = np.sqrt(var)
        with np.errstate(invalid="ignore", divide="ignore"):
            if "skew" in need:
                m3 = np.multiply(sq, centred, out=centred).mean(axis=1) / var**1.5
                out["skew"] = np.where(flat, 0.0, m3)
            del centred
            if "kurtosis" in need:
                m4 = np.multiply(sq, sq, out=sq).mean(axis=1) / var**2.0
                out["kurtosis"] = np.where(flat, 0.0, m4 - 3.0)
    return np.concatenate([out[s] for s in stats], axis=1)


_STATS = ("mean", "std", "skew", "kurtosis", "min", "max", "ptp", "rms")


class WindowStats(Transform):
    """Summary statistics of each series over a sliding window.

    Makes changes in spread, asymmetry or peakiness visible when the average
    level does not move. ``std`` is 0 for a window whose values are equal up
    to rounding (they spread over at most 1e-12 of their magnitude), and
    ``skew`` and ``kurtosis`` are 0 for a flat window (at most 1e-9), rather
    than ratios of rounding residue. Skew and kurtosis are therefore 0 for real
    variation below 1e-9 of the level too, such as noise of 0.001 on 1e7.

    Parameters
    ----------
    window : int
        Samples per window.
    step : int
        Hop between windows. Each output row is placed at its window's last sample.
    stats : tuple of str
        Any of ``mean``, ``std``, ``skew``, ``kurtosis`` (excess), ``min``, ``max``,
        ``ptp`` (max minus min) and ``rms``.
    """

    available = _STATS

    def __init__(
        self,
        window: int = 50,
        step: int = 1,
        stats: tuple[str, ...] = ("mean", "std", "skew", "kurtosis", "ptp"),
    ):
        unknown = set(stats) - set(_STATS)
        if unknown or not stats:
            raise ValueError(f"unknown stats {sorted(unknown)}; choose from {self.available}")
        self.window = window
        self.step = step
        self.stats = tuple(stats)

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        def features(frames: NDArray[np.float64]) -> NDArray[np.float64]:
            return _window_stats(frames, self.stats)

        out = map_windows(X, self.window, self.step, features)
        if "std" in self.stats:
            # the std of values equal up to rounding is residue of their level, not spread
            flat = flat_spans(X, self.window, ROUNDING_RTOL)[:: self.step]
            n_series = X.shape[1]
            for k, stat in enumerate(self.stats):
                if stat == "std":
                    out[:, k * n_series : (k + 1) * n_series][flat] = 0.0
        return out

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        return window_end_times(n_times, self.window, self.step)

    def reach(self) -> tuple[int, int]:
        return (0, self.window - 1)

    def feature_names(self, series_names: list[str]) -> list[str]:
        return [f"{s}:{stat}" for stat in self.stats for s in series_names]

    def feature_series(self, n_series: int) -> list[tuple[int, ...]]:
        return [(j,) for _ in self.stats for j in range(n_series)]
