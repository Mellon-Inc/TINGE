"""A dependency-free baseline detector.

TINGE does not reimplement detectors. :class:`ZScore` exists so a pipeline
runs with NumPy and SciPy alone; for anything stronger, pass a PyOD or
scikit-learn style detector (``fit`` and ``decision_function``) to
:class:`tingescan.Pipeline`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan._scaling import location_scale


class ZScore:
    """How far each row is from normal, in units of normal spread.

    Each feature's distance from its training centre is divided by its training
    spread, then the per-feature values are combined into one score per row.

    Parameters
    ----------
    aggregate : {"max", "rms"}
        ``max`` scores a row by its most unusual feature, so one feature going
        off is enough. ``rms`` uses the root mean square, which rewards many
        features moving together but dilutes a single one.
    robust : bool
        Use the median and MAD instead of the mean and standard deviation, so
        anomalies in the training data shift the reference less.
    """

    def __init__(self, aggregate: str = "max", robust: bool = True):
        if aggregate not in ("max", "rms"):
            raise ValueError(f"aggregate must be 'max' or 'rms', got {aggregate!r}")
        self.aggregate = aggregate
        self.robust = robust

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> ZScore:
        X = _as_2d(X)
        self.centre_, self.spread_ = location_scale(X, robust=self.robust)
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        if not hasattr(self, "centre_"):
            raise RuntimeError("call fit() before decision_function()")
        X = _as_2d(X)
        if X.shape[1] != len(self.centre_):
            raise ValueError(f"fitted on {len(self.centre_)} features, got {X.shape[1]}")
        z = np.abs(X - self.centre_) / self.spread_
        if self.aggregate == "max":
            return z.max(axis=1)
        return np.sqrt((z**2).mean(axis=1))

    def __repr__(self) -> str:
        return f"ZScore(aggregate={self.aggregate!r}, robust={self.robust})"


def _as_2d(X: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {arr.ndim}-D")
    return arr
