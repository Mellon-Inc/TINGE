"""Prototype transforms for the surprise spectrum (ideas B and C).

Resilience (idea B, critical slowing down)
    Systems near a tipping point recover more slowly from small disturbances,
    which shows as rising lag-1 autocorrelation within a window (Scheffer et
    al., 2009). Output per series: lag-1 autocorrelation of the demeaned
    values and of the first differences in each window.

PeerResidual (idea C, differential measurement)
    Each series is predicted from the other series at the same time with a
    ridge regression fitted on the training data, like comparison stars in
    differential photometry; the residual keeps what is specific to the series
    and cancels what all of them share.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tingescan._windows import map_windows, window_end_times
from tingescan.base import Transform


def _ac1(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Lag-1 autocorrelation along axis 1 of frames ``(F, w, S)`` (already demeaned)."""
    num = (a[:, 1:] * a[:, :-1]).sum(axis=1)
    den = (a * a).sum(axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-300)


class Resilience(Transform):
    def __init__(self, window: int = 64):
        self.window = window

    def _transform(self, X):
        def feats(frames):
            lvl = frames - frames.mean(axis=1, keepdims=True)
            d = np.diff(frames, axis=1)
            d = d - d.mean(axis=1, keepdims=True)
            return np.concatenate([_ac1(lvl), _ac1(d)], axis=1)

        return map_windows(X, self.window, 1, feats)

    def output_times(self, n_times):
        return window_end_times(n_times, self.window, 1)

    def reach(self):
        return (0, self.window - 1)

    def feature_names(self, series_names):
        return [f"{s}:ac1" for s in series_names] + [f"{s}:ac1_diff" for s in series_names]

    def feature_series(self, n_series):
        return [(j,) for j in range(n_series)] * 2


class PeerResidual(Transform):
    def __init__(self, ridge: float = 1e-2):
        self.ridge = ridge

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mu_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        Z = (X - self.mu_) / self.sd_
        n, s = Z.shape
        self.coef_ = np.zeros((s, s))
        for j in range(s):
            others = [k for k in range(s) if k != j]
            A = Z[:, others]
            G = A.T @ A / n + self.ridge * np.eye(len(others))
            self.coef_[others, j] = np.linalg.solve(G, A.T @ Z[:, j] / n)
        return self

    def _transform(self, X):
        Z = (X - self.mu_) / self.sd_
        return Z - Z @ self.coef_

    def feature_names(self, series_names):
        return [f"{s}:peer_resid" for s in series_names]
