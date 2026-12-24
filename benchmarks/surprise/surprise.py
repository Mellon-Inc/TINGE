"""Calibrated per-feature surprise, combined into one score (prototype).

Every feature gets its own tail probability from the training data: how often
a value at least this far from normal was seen. The probabilities of all
features are then combined with the Cauchy combination test (Liu & Xie, 2020,
JASA; arXiv:1808.09011), which stays valid when the features are strongly
dependent, as features of one signal at several windows are.

This is the "prism" view of a pipeline: split the signal into many transforms
and window lengths, ask each one how surprising the present is, and report
both the combined surprise and which component lit up.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

_P_MAX = 1.0 - 1e-6  # cot(pi * p) is -inf at p = 1


class Surprise:
    """Cauchy-combined tail probabilities of every feature.

    Parameters
    ----------
    tail : float
        Fraction of the training values treated as the tail. Beyond the
        ``1 - tail`` quantile of a feature's distance from its median, the tail
        probability is extrapolated with an exponential tail fitted to the
        exceedances (peaks over threshold), so values never seen in training
        still get distinct, finite probabilities.
    combine : {"cauchy", "min"}
        ``cauchy`` scores by the log of the mean of ``1 / p`` over the features
        (the harmonic-mean p-value, which the Cauchy combination statistic
        approaches for small p); ``min`` uses the smallest probability alone.
    """

    def __init__(self, tail: float = 0.1, combine: str = "cauchy", reference: str = "empirical"):
        if not 0 < tail < 1:
            raise ValueError(f"tail must be in (0, 1), got {tail}")
        if combine not in ("cauchy", "min"):
            raise ValueError(f"combine must be 'cauchy' or 'min', got {combine!r}")
        if reference not in ("empirical", "gaussian"):
            raise ValueError(f"reference must be 'empirical' or 'gaussian', got {reference!r}")
        self.tail = tail
        self.combine = combine
        self.reference = reference

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Surprise:
        X = _as_2d(X)
        n, d = X.shape
        self.centre_ = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - self.centre_), axis=0)
        sd = X.std(axis=0)
        self.spread_ = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
        dist = np.sort(np.abs(X - self.centre_), axis=0)
        k = max(1, int(round(self.tail * n)))
        self.n_ = n
        self.sorted_ = dist
        self.threshold_ = dist[n - k]
        excess = dist[n - k :] - self.threshold_
        scale = excess.mean(axis=0)
        floor = 1e-12 * np.maximum(1.0, np.abs(self.threshold_))
        self.tail_scale_ = np.maximum(scale, floor)
        self.k_ = k
        return self

    def log_pvalues(self, X: ArrayLike) -> NDArray[np.float64]:
        """Natural log of every feature's tail probability, shape ``(n_rows, n_features)``."""
        if not hasattr(self, "sorted_"):
            raise RuntimeError("call fit() first")
        X = _as_2d(X)
        a = np.abs(X - self.centre_)
        if self.reference == "gaussian":
            from scipy.stats import norm

            return np.minimum(np.log(2.0) + norm.logsf(a / self.spread_), np.log(_P_MAX))
        n = self.n_
        logp = np.empty_like(a)
        for j in range(a.shape[1]):
            col = self.sorted_[:, j]
            at_least = n - np.searchsorted(col, a[:, j], side="left")
            logp[:, j] = np.log((1.0 + at_least) / (n + 1.0))
        beyond = a > self.threshold_
        ext = np.log(self.k_ / (n + 1.0)) - (a - self.threshold_) / self.tail_scale_
        logp = np.where(beyond, np.minimum(logp, ext), logp)
        return np.minimum(logp, np.log(_P_MAX))

    def pvalues(self, X: ArrayLike) -> NDArray[np.float64]:
        """Tail probability of every feature at every row, shape ``(n_rows, n_features)``."""
        if not hasattr(self, "sorted_"):
            raise RuntimeError("call fit() first")
        X = _as_2d(X)
        a = np.abs(X - self.centre_)
        n = self.n_
        p = np.empty_like(a)
        for j in range(a.shape[1]):
            col = self.sorted_[:, j]
            at_least = n - np.searchsorted(col, a[:, j], side="left")
            p[:, j] = (1.0 + at_least) / (n + 1.0)
        beyond = a > self.threshold_
        if beyond.any():
            ext = (self.k_ / (n + 1.0)) * np.exp(-(a - self.threshold_) / self.tail_scale_)
            p = np.where(beyond, np.minimum(p, ext), p)
        return np.clip(p, 1e-300, _P_MAX)

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Higher is more surprising.

        ``cauchy`` returns ``log`` of the mean of ``1 / p`` over the features
        (the harmonic-mean p-value, which the Cauchy statistic approaches for
        small p), computed in log space so p below 1e-308 still ranks.
        """
        from scipy.special import logsumexp

        logp = self.log_pvalues(X)
        if self.combine == "min":
            return -logp.min(axis=1)
        return logsumexp(-logp, axis=1) - np.log(logp.shape[1])

    def __repr__(self) -> str:
        return f"Surprise(tail={self.tail}, combine={self.combine!r}, reference={self.reference!r})"


def combined_pvalue(statistic: ArrayLike) -> NDArray[np.float64]:
    """Turn the Cauchy combination statistic back into a probability."""
    t = np.asarray(statistic, dtype=np.float64)
    return 0.5 - np.arctan(t) / np.pi


def _as_2d(X: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {arr.ndim}-D")
    return arr
