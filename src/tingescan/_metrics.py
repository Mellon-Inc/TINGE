"""Scoring helpers for the transform search."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter1d


def event_auc(
    scores: NDArray[np.float64],
    events: Sequence[tuple[int, int]],
    margin: int,
    exclude: NDArray[np.bool_] | None = None,
    reach: tuple[int, int] = (0, 0),
    normal: NDArray[np.float64] | None = None,
) -> float:
    """How often an event's peak score beats a normal stretch of the same width.

    Each event ``[start, end)`` is widened by ``margin`` on both sides and
    represented by its highest score. It is compared with the highest score of
    every equally wide window of normal data (no NaN, not excluded). The result
    is the share of those windows the event beats (ties count half), averaged
    over events: 0.5 is chance, 1 is perfect.

    The normal windows come from ``normal``, the scores of the same data
    without the events, when it is given. Otherwise they come from ``scores``
    and must stay clear of every event, its margin, and the ``reach``
    ``(before, after)`` over which the transform keeps reacting to it.

    Comparing maxima over equal widths keeps the measure fair between a
    transform that reacts for one sample and one that reacts for a whole window.
    """
    shares = event_shares(scores, events, margin, exclude, reach, normal)
    return float(np.mean(shares)) if shares else float("nan")


def event_shares(
    scores: NDArray[np.float64],
    events: Sequence[tuple[int, int]],
    margin: int,
    exclude: NDArray[np.bool_] | None = None,
    reach: tuple[int, int] = (0, 0),
    normal: NDArray[np.float64] | None = None,
) -> list[float]:
    """Per event, the share of normal windows it beats; see :func:`event_auc`.

    Events whose widened range has no score, or whose width no normal window
    has, are left out.
    """
    s = np.asarray(scores, dtype=np.float64).copy()
    n = len(s)
    if exclude is not None:
        s[exclude] = np.nan
    near = np.zeros(n, dtype=bool)
    if normal is None:
        pool = s
        before, after = reach
        for a, b in events:
            near[max(0, a - margin - before) : min(n, b + margin + after)] = True
    else:
        pool = np.asarray(normal, dtype=np.float64).copy()
        if pool.shape != s.shape:
            raise ValueError("normal must have the same length as scores")
        if exclude is not None:
            pool[exclude] = np.nan
    bad = np.r_[0, np.cumsum(near | np.isnan(pool))]
    filled = np.where(np.isnan(pool), -np.inf, pool)
    normal_max: dict[int, NDArray[np.float64] | None] = {}
    shares = []
    for a, b in events:
        lo, hi = max(0, a - margin), min(n, b + margin)
        window = s[lo:hi]
        if np.isnan(window).all():
            continue
        width = hi - lo
        if width not in normal_max:
            normal_max[width] = _clean_window_max(filled, bad, width)
        normal = normal_max[width]
        if normal is None:
            continue
        peak = np.nanmax(window)
        below = np.searchsorted(normal, peak, side="left")
        ties = np.searchsorted(normal, peak, side="right") - below
        shares.append(float((below + 0.5 * ties) / len(normal)))
    return shares


def _clean_window_max(
    filled: NDArray[np.float64], bad: NDArray[np.int64], width: int
) -> NDArray[np.float64] | None:
    """Sorted maxima of every clean window of ``width`` samples, or None if there is none."""
    n = len(filled)
    if width > n:
        return None
    starts = np.arange(n - width + 1)
    clean = (bad[starts + width] - bad[starts]) == 0
    if not clean.any():
        return None
    centred = maximum_filter1d(filled, size=width, mode="constant", cval=-np.inf)
    return np.sort(centred[starts[clean] + width // 2])
