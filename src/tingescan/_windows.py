"""Sliding-window helpers shared by windowed transforms."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

CHUNK_ELEMENTS = 1 << 22  # about 32 MB of float64 per chunk
# relative spread below which a window counts as flat for statistics that do
# not depend on the scale (skew, kurtosis, correlation): above rounding residue
# (Slope(window=5) of the ramp 1000 + 0.01 t, as a chain passes it on, varies by
# up to 1.5e-11 of its value over its first 10,000 samples; the figure grows as
# the ramp climbs and differs with the window and polynomial order) and below
# what most sensors resolve. Real variation below it, such as noise of 0.001 on
# 1e7, counts as flat too.
FLAT_RTOL = 1e-9
# relative spread of values equal up to rounding (about 4500 times the float64
# resolution), far below realistic noise: the level for statistics that scale
# with the data (std, slope, band power), which keep noise of 0.001 on 1e7.
# Residue that a chain passes on can spread wider, such as the slope of a ramp
# above, and is not caught.
ROUNDING_RTOL = 1e-12


def flat_windows(frames: NDArray[np.float64], rtol: float = FLAT_RTOL) -> NDArray[np.bool_]:
    """Which series are flat in each frame of shape ``(n_frames, window, n_series)``.

    A sensor stuck at 0.3 leaves rounding residue in the variance, so an exact
    ``var > 0`` test would give it a skew or a correlation that depends on the
    stuck value. The spread is compared with the window's magnitude instead:
    a frame is flat where its spread is at most ``rtol`` of its largest
    magnitude. The default ``FLAT_RTOL`` suits statistics that do not depend on
    the scale (skew, kurtosis, correlation); ``ROUNDING_RTOL`` suits those that
    do (a standard deviation, a slope, a band power), whose real values can be
    far smaller than the level. Frames containing NaN or an infinity are not
    flat, so they propagate.
    """
    return flat_range(frames.max(axis=1), frames.min(axis=1), rtol)


def flat_range(
    high: NDArray[np.float64], low: NDArray[np.float64], rtol: float = FLAT_RTOL
) -> NDArray[np.bool_]:
    """The test of :func:`flat_windows` from the windows' maxima and minima."""
    spread = high - low  # infinite or NaN with any non-finite value
    magnitude = np.maximum(high, -low)  # the largest |value|, as high >= low
    return np.isfinite(spread) & (spread <= rtol * magnitude)


def flat_spans(X: NDArray[np.float64], window: int, rtol: float = FLAT_RTOL) -> NDArray[np.bool_]:
    """:func:`flat_windows` of every window ``X[i : i + window]``, shape ``(n - window + 1, S)``.

    The same test from running maxima and minima, in time of order length
    times ``log2(window)`` instead of length times window, and in chunks of
    rows, for transforms that do not build the frames themselves.
    """
    n, n_series = X.shape
    flat = np.empty((n - window + 1, n_series), dtype=bool)
    rows = max(window, (1 << 16) // max(n_series, 1))  # windows per chunk
    # inf - inf, or values near the float limits: such windows are not flat
    with np.errstate(invalid="ignore", over="ignore"):
        for i in range(0, len(flat), rows):
            part = np.asarray(X[i : i + rows + window - 1], dtype=np.float64)
            high = _running(np.maximum, part, window)  # NaN and infinities carry through
            low = _running(np.minimum, part, window)
            flat[i : i + rows] = flat_range(high, low, rtol)
    return flat


def _running(op: np.ufunc, X: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """``op`` (np.maximum or np.minimum) over every ``X[i : i + window]`` along axis 0."""
    out, span = X, 1
    while 2 * span <= window:  # out[i] covers X[i : i + span]
        out = op(out[:-span], out[span:])
        span *= 2
    if span == window:
        return out
    # two overlapping spans of the largest power of 2 up to the window cover it
    return op(out[: len(X) - window + 1], out[window - span :])


def check_window(window: int, step: int, n_times: int) -> None:
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    if n_times < window:
        raise ValueError(f"series of length {n_times} is shorter than window={window}")


def window_end_times(n_times: int, window: int, step: int) -> NDArray[np.intp]:
    """Input-time index of the last sample in each window."""
    return np.arange(window - 1, n_times, step)


def map_windows(
    X: NDArray[np.float64],
    window: int,
    step: int,
    fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    elements_per_frame: int | None = None,
) -> NDArray[np.float64]:
    """Apply ``fn`` to frames of shape ``(n_frames, window, n_series)``, chunk by chunk.

    ``fn`` must return an array of shape ``(n_frames, n_features)``. Chunking keeps
    memory bounded for long series, since ``fn`` usually copies its input.
    ``elements_per_frame`` is the size of the largest array ``fn`` builds per frame
    (default ``window * n_series``); chunks are sized to stay near 32 MB.
    """
    check_window(window, step, X.shape[0])
    frames = sliding_window_view(X, window, axis=0)[::step]  # (F, S, window)
    frames = frames.transpose(0, 2, 1)  # (F, window, S)
    per_frame = elements_per_frame or window * X.shape[1]
    chunk = max(1, CHUNK_ELEMENTS // per_frame)
    parts = [fn(frames[i : i + chunk]) for i in range(0, len(frames), chunk)]
    return np.concatenate(parts, axis=0)
