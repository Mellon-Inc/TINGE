from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter

from tingescan._windows import ROUNDING_RTOL, flat_spans, window_end_times
from tingescan.base import Transform


class Slope(Transform):
    """Derivatives of the Savitzky-Golay-smoothed signal.

    Makes slow drifts and changes in rise/fall speed visible as level shifts.

    Each output row is the derivative at the centre of a window, placed at the
    window's last sample like the other windowed transforms, so no output looks
    ahead. Windows that would run past either end of the series are dropped:
    a polynomial fitted at an edge is several times noisier than in the middle.
    A window whose values are equal up to rounding (they spread over at most
    1e-12 of their magnitude) has derivatives of exactly 0, rather than
    rounding residue of its level.

    Parameters
    ----------
    window : odd int
        Smoothing window in samples.
    polyorder : int
        Order of the local polynomial; must be less than ``window``.
    orders : tuple of int
        Derivative orders to return (1 = slope, 2 = curvature).
    """

    def __init__(self, window: int = 31, polyorder: int = 3, orders: tuple[int, ...] = (1, 2)):
        if window % 2 == 0 or window < 3:
            raise ValueError(f"window must be an odd integer >= 3, got {window}")
        if not 0 < polyorder < window:
            raise ValueError("polyorder must satisfy 0 < polyorder < window")
        if not orders or any(d < 1 or d > polyorder for d in orders):
            raise ValueError("each derivative order must be between 1 and polyorder")
        self.window = window
        self.polyorder = polyorder
        self.orders = tuple(orders)

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if X.shape[0] < self.window:
            raise ValueError(f"series of length {X.shape[0]} is shorter than window={self.window}")
        inner = slice(self.window // 2, X.shape[0] - self.window // 2)
        # derivatives over values equal up to rounding are residue of their level, not a slope
        flat = flat_spans(X, self.window, ROUNDING_RTOL)
        outs = []
        for d in self.orders:
            out = savgol_filter(X, self.window, self.polyorder, deriv=d, axis=0)[inner]
            out[flat] = 0.0
            outs.append(out)
        return np.concatenate(outs, axis=1)

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        return window_end_times(n_times, self.window, 1)

    def feature_names(self, series_names: list[str]) -> list[str]:
        return [f"{s}:d{d}" for d in self.orders for s in series_names]

    def reach(self) -> tuple[int, int]:
        return (0, self.window - 1)  # the whole window, placed at its last sample

    def feature_series(self, n_series: int) -> list[tuple[int, ...]]:
        return [(j,) for _ in self.orders for j in range(n_series)]
