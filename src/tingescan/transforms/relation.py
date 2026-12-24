from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan._windows import flat_windows, map_windows, window_end_times
from tingescan.base import Transform, as_bundle


def _corr(frames: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pearson correlation matrices for frames of shape (F, window, S) -> (F, S, S).

    A series that is flat in a window (spread at most 1e-9 of its magnitude,
    which includes real variation that small) has correlation 0 with
    everything in it. Otherwise NaN or an infinity in a window gives NaN.
    """
    centred = frames - frames.mean(axis=1, keepdims=True)
    norm = np.sqrt((centred**2).sum(axis=1))  # (F, S)
    cov = np.einsum("fws,fwt->fst", centred, centred)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / (norm[:, :, None] * norm[:, None, :])
    flat = flat_windows(frames)
    return np.where(flat[:, :, None] | flat[:, None, :], 0.0, corr)


class RollingCorr(Transform):
    """Correlation between series over a sliding window, and its drift from normal.

    Makes a breakdown in how sensors move together visible even when every
    individual value stays within its normal range.

    Parameters
    ----------
    window : int
        Samples per window.
    step : int
        Hop between windows. Each output row is placed at its window's last sample.
    pairs : bool
        Return the correlation of every pair of series.
    shift : bool
        For each series, return how far its correlations with all other series
        have moved from those learned in :meth:`fit` (Euclidean norm of the
        differences). The series that stopped moving with the rest gets the
        largest value. The learned correlations are the median over the
        windows of the fit data, so they match what one window shows.
    """

    def __init__(self, window: int = 60, step: int = 1, pairs: bool = True, shift: bool = True):
        if not (pairs or shift):
            raise ValueError("at least one of pairs and shift must be True")
        self.window = window
        self.step = step
        self.pairs = pairs
        self.shift = shift

    def fit(self, X: ArrayLike) -> RollingCorr:
        X = as_bundle(X)
        if X.shape[1] < 2:
            raise ValueError("RollingCorr needs at least two series")
        n_series = X.shape[1]

        def flat_corr(frames: NDArray[np.float64]) -> NDArray[np.float64]:
            return _corr(frames).reshape(len(frames), -1)

        per_frame = max(self.window, n_series) * n_series
        windows = map_windows(X, self.window, self.step, flat_corr, elements_per_frame=per_frame)
        self.reference_ = np.nanmedian(windows, axis=0).reshape(n_series, n_series)
        return self

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if X.shape[1] < 2:
            raise ValueError("RollingCorr needs at least two series")
        if self.shift and not hasattr(self, "reference_"):
            raise RuntimeError("call fit() before transform() when shift=True")
        n_series = X.shape[1]
        if self.shift and self.reference_.shape[0] != n_series:
            raise ValueError(f"fitted on {self.reference_.shape[0]} series, got {n_series}")
        iu = np.triu_indices(n_series, k=1)
        off_diagonal = ~np.eye(n_series, dtype=bool)

        def features(frames: NDArray[np.float64]) -> NDArray[np.float64]:
            corr = _corr(frames)
            out = []
            if self.pairs:
                out.append(corr[:, iu[0], iu[1]])
            if self.shift:
                diff = (corr - self.reference_) * off_diagonal
                out.append(np.sqrt((diff**2).sum(axis=2)))
            return np.concatenate(out, axis=1)

        per_frame = max(self.window, n_series) * n_series
        return map_windows(X, self.window, self.step, features, elements_per_frame=per_frame)

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        return window_end_times(n_times, self.window, self.step)

    def reach(self) -> tuple[int, int]:
        return (0, self.window - 1)

    def feature_names(self, series_names: list[str]) -> list[str]:
        names = []
        if self.pairs:
            iu = np.triu_indices(len(series_names), k=1)
            names += [f"{series_names[a]}~{series_names[b]}" for a, b in zip(*iu, strict=True)]
        if self.shift:
            names += [f"{s}:corr_shift" for s in series_names]
        return names

    def feature_series(self, n_series: int) -> list[tuple[int, ...]]:
        sources: list[tuple[int, ...]] = []
        if self.pairs:
            iu = np.triu_indices(n_series, k=1)
            sources += [(int(a), int(b)) for a, b in zip(*iu, strict=True)]
        if self.shift:
            sources += [(j,) for j in range(n_series)]
        return sources
