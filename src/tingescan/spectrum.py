"""Multi-scale nearest-neighbour scoring of window views: :class:`Spectrum`.

Every time is looked at through several *views* of the window that ends (or
covers) it, at several window lengths, the way a prism splits light into lines.
Each view at each length is compared with the windows of the training part by
the mean distance to its ``k`` nearest neighbours. The distances are put on a
common footing (robust z over the scored batch) and the final score is the
largest of them, so the line that lights up most decides, and
:meth:`Spectrum.explain` says which line it was.

No window length has to be chosen: the default ladder 16, 32, ..., 512 is used
as far as the training part allows (a quarter of its length).

The recipe follows the statistical part of the strongest entries of the
TSB-AD benchmark (window statistics compared with training windows by kNN at
several lengths, the maximum over lengths), and adds the slope view and a
robust z of first differences for single series.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from tingescan._period import estimate_period
from tingescan._scaling import MAD_TO_STD
from tingescan.base import as_bundle

EPS = 1e-8
DEFAULT_SCALES = (16, 32, 64, 128, 256, 512)
VIEW_NAMES = ("stats", "slope")


# ----------------------------------------------------------------- window views
# Each returns one row per window start, shape (n - w + 1, n_series * k).


def _window_sums(x: NDArray[np.float64], w: int) -> NDArray[np.float64]:
    c = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    return c[w:] - c[:-w]


def _sliding_max(x: NDArray[np.float64], w: int) -> NDArray[np.float64]:
    """Max over every window of ``w`` rows (rows = window starts)."""
    return maximum_filter1d(x, w, axis=0, mode="nearest")[w // 2 : w // 2 + len(x) - w + 1]


def view_stats(X: NDArray[np.float64], w: int) -> NDArray[np.float64]:
    """Standard deviation, range, maximum, minimum and mean of each series."""
    shift = X.mean(axis=0)  # centring keeps the running sums precise
    Y = X - shift
    mean = _window_sums(Y, w) / w
    var = np.maximum(_window_sums(Y * Y, w) / w - mean * mean, 0.0)
    hi = _sliding_max(X, w)
    lo = -_sliding_max(-X, w)
    return np.concatenate([np.sqrt(var), hi - lo, hi, lo, mean + shift], axis=1)


def view_slope(X: NDArray[np.float64], w: int) -> NDArray[np.float64]:
    """Least-squares slope of each series, and the spread of its first differences."""
    n = len(X)
    t = np.arange(n, dtype=np.float64)[:, None]
    t = t - t.mean()
    Y = X - X.mean(axis=0)
    ones = np.ones_like(Y)
    st = _window_sums(t * ones, w)
    sy = _window_sums(Y, w)
    sty = _window_sums(t * Y, w)
    stt = _window_sums(t * t * ones, w)
    slope = (w * sty - st * sy) / np.maximum(w * stt - st * st, EPS)
    # the first difference is unknown; repeat the second rather than invent a zero,
    # which would make the first window of every scored batch look unusually calm
    d = np.diff(X, axis=0)
    d = np.concatenate([d[:1], d]) if len(d) else np.zeros_like(X)
    dm = _window_sums(d, w) / w
    dv = np.maximum(_window_sums(d * d, w) / w - dm * dm, 0.0)
    return np.concatenate([slope, np.sqrt(dv)], axis=1)


_VIEWS = {"stats": view_stats, "slope": view_slope}


def _robust_z(s: NDArray[np.float64]) -> NDArray[np.float64]:
    """(s - median) / IQR over the finite values; NaN stays NaN."""
    finite = s[np.isfinite(s)]
    if finite.size == 0:
        return s
    med = np.median(finite)
    q75, q25 = np.percentile(finite, [75, 25])
    return (s - med) / (q75 - q25 + EPS)


def _place(win_score: NDArray[np.float64], w: int, n: int, placement: str) -> NDArray[np.float64]:
    """Window scores (one per window start) to one score per time."""
    if placement == "end":
        out = np.full(n, np.nan)
        out[w - 1 :] = win_score
        return out
    padded = np.concatenate([np.full(w - 1, -np.inf), win_score, np.full(w - 1, -np.inf)])
    return maximum_filter1d(padded, w)[w // 2 : w // 2 + n]


@dataclass
class _Reference:
    view: str
    scale: int
    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    axes: NDArray[np.float64] | None
    tree: cKDTree
    k: int


class Spectrum:
    """Score each time by how unlike the training windows its windows are.

    Parameters
    ----------
    scales : sequence of int
        Window lengths. Those longer than a quarter of the training part (at
        least 8) are dropped; if none is left, that cap is used as the only
        length.
    views : sequence of str
        ``"stats"`` (standard deviation, range, max, min and mean of each
        series) and ``"slope"`` (least-squares slope and spread of the first
        differences). Each view gets its own neighbour search.
    k : int
        Neighbours whose mean distance is the window score.
    placement : {"end", "cover"}
        ``"end"`` puts a window's score at its last sample, so a score uses no
        later data (for monitoring). ``"cover"`` gives every time the largest
        score of the windows that contain it, which uses up to ``w - 1`` later
        samples (for looking back at recorded data; TSB-AD's setting).
    diff : bool or "auto"
        Add the robust z of absolute first differences against training,
        spread over ``diff_window`` samples, with weight 1/3. ``"auto"`` adds
        it for a single series only.
    diff_window : int or None
        ``None`` uses the period of the first series estimated on the training
        part, or the smallest fitted scale when there is none.
    max_reference : int
        At most this many training windows (evenly spaced) per scale.
    max_dim : int
        Views with more columns (many series) are projected on their first
        ``max_dim`` principal axes of the training windows.

    Notes
    -----
    The parts are made comparable by a robust z (median and interquartile
    range) over the data passed to :meth:`score`, so scores of different
    :meth:`score` calls are not on the same scale. Score the whole stretch
    you want to rank at once.
    """

    def __init__(
        self,
        scales: Sequence[int] = DEFAULT_SCALES,
        views: Sequence[str] = VIEW_NAMES,
        k: int = 3,
        placement: str = "end",
        diff: bool | str = "auto",
        diff_window: int | None = None,
        max_reference: int = 20000,
        max_dim: int = 32,
    ):
        unknown = set(views) - set(_VIEWS)
        if unknown or not views:
            raise ValueError(f"unknown views {sorted(unknown)}; choose from {sorted(_VIEWS)}")
        if placement not in ("end", "cover"):
            raise ValueError(f"placement must be 'end' or 'cover', got {placement!r}")
        if not (isinstance(diff, bool) or diff == "auto"):
            raise ValueError(f"diff must be True, False or 'auto', got {diff!r}")
        if not scales or min(scales) < 2:
            raise ValueError("scales must be window lengths of at least 2")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.scales = tuple(int(s) for s in scales)
        self.views = tuple(views)
        self.k = k
        self.placement = placement
        self.diff = diff
        self.diff_window = diff_window
        self.max_reference = max_reference
        self.max_dim = max_dim

    # ------------------------------------------------------------------ fitting

    def fit(self, X: ArrayLike) -> Spectrum:
        """Learn the training windows of every view and scale from mostly normal ``X``."""
        data = _check(X)
        n, n_series = data.shape
        cap = max(8, n // 4)
        used = sorted(s for s in set(self.scales) if s <= cap)
        if not used:
            used = [min(max(self.scales), cap)]
        if n < max(used):
            raise ValueError(f"training part of {n} samples is shorter than the window {used}")
        self.scales_ = used
        self.n_series_ = n_series
        self.references_: list[_Reference] = []
        for w in used:
            for v in self.views:
                F = np.nan_to_num(_VIEWS[v](data, w))
                mean, std = F.mean(axis=0), F.std(axis=0) + EPS
                Z = (F - mean) / std
                if len(Z) > self.max_reference:
                    Z = Z[np.linspace(0, len(Z) - 1, self.max_reference).astype(int)]
                axes = None
                if Z.shape[1] > self.max_dim:
                    _, _, vt = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
                    axes = vt[: self.max_dim].T
                    Z = Z @ axes
                k = min(self.k, len(Z))
                self.references_.append(_Reference(v, w, mean, std, axes, cKDTree(Z), k))
        self.use_diff_ = self.diff is True or (self.diff == "auto" and n_series == 1)
        if self.use_diff_:
            d = np.abs(np.diff(data, axis=0))
            self.diff_centre_ = np.median(d, axis=0)
            self.diff_spread_ = MAD_TO_STD * np.median(np.abs(d - self.diff_centre_), axis=0)
            if self.diff_window is not None:
                self.diff_window_ = int(self.diff_window)
            else:
                period = estimate_period(data[:, 0])
                self.diff_window_ = period if period > 1 else min(used)
        return self

    # ------------------------------------------------------------------ scoring

    def score(self, X: ArrayLike) -> NDArray[np.float64]:
        """Anomaly score for every time of ``X``; higher is more anomalous.

        With ``placement="end"`` the first ``min(scales_) - 1`` times (the
        shortest fitted window) have no window yet and get NaN.
        """
        if not hasattr(self, "references_"):
            raise RuntimeError("call fit() first")
        data = _check(X)
        if data.shape[1] != self.n_series_:
            raise ValueError(f"fitted on {self.n_series_} series, got {data.shape[1]}")
        n = len(data)
        parts, names = [], []
        for ref in self.references_:
            if n < ref.scale:
                continue
            F = (np.nan_to_num(_VIEWS[ref.view](data, ref.scale)) - ref.mean) / ref.std
            if ref.axes is not None:
                F = F @ ref.axes
            dist, _ = ref.tree.query(F, k=ref.k)
            dist = dist.reshape(len(F), -1).mean(axis=1)
            parts.append(_robust_z(_place(dist, ref.scale, n, self.placement)))
            names.append(f"{ref.view}@{ref.scale}")
        if not parts:
            raise ValueError(f"series of {n} samples is shorter than every window")
        P = np.vstack(parts)
        with np.errstate(all="ignore"):
            all_nan = np.all(np.isnan(P), axis=0)
            score = np.where(all_nan, np.nan, np.nanmax(np.where(np.isnan(P), -np.inf, P), axis=0))
        if self.use_diff_:
            dz = self._diff_score(data)
            parts.append(_robust_z(dz))
            names.append("diff")
            score = (2.0 * _robust_z(score) + parts[-1]) / 3.0
        self._last = (np.vstack(parts), names)
        return score

    def _diff_score(self, data: NDArray[np.float64]) -> NDArray[np.float64]:
        d = np.abs(np.diff(data, axis=0, prepend=data[:1]))
        z = ((d - self.diff_centre_) / (self.diff_spread_ + EPS)).max(axis=1)
        w = max(self.diff_window_, 1)
        if self.placement == "cover":
            return maximum_filter1d(z, w)
        # trailing maximum: the largest of the last w values, no later data
        padded = np.concatenate([np.full(w - 1, -np.inf), z])
        return _sliding_max(padded[:, None], w)[:, 0]

    def explain(self, t: int) -> dict[str, float]:
        """Robust z of every view and scale (and ``diff``) at time ``t`` of the last scores.

        Largest first. The view and scale on top is the one that set the score
        (``diff`` enters the score with weight 1/3 when used).
        """
        if not hasattr(self, "_last"):
            raise RuntimeError("call score() first")
        P, names = self._last
        if not 0 <= t < P.shape[1]:
            raise ValueError(f"t must be between 0 and {P.shape[1] - 1}, got {t}")
        values = {name: float(v) for name, v in zip(names, P[:, t], strict=True)}
        return dict(sorted(values.items(), key=lambda kv: -np.nan_to_num(kv[1], nan=-np.inf)))

    def __repr__(self) -> str:
        defaults = Spectrum()
        parts = [
            f"{name}={getattr(self, name)!r}"
            for name in (
                "scales",
                "views",
                "k",
                "placement",
                "diff",
                "diff_window",
                "max_reference",
                "max_dim",
            )
            if getattr(self, name) != getattr(defaults, name)
        ]
        return f"Spectrum({', '.join(parts)})"


def _check(X: ArrayLike) -> NDArray[np.float64]:
    data = as_bundle(X)
    if not np.isfinite(data).all():
        raise ValueError("X contains NaN or infinite values; fill or drop them first")
    return data
