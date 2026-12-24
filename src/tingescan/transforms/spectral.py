from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tingescan._windows import ROUNDING_RTOL, flat_spans, map_windows, window_end_times
from tingescan.base import Transform


class BandPower(Transform):
    """Power in frequency bands over a sliding window (a coarse spectrogram).

    Makes changes in vibration frequency, or a rise in high-frequency noise,
    visible even when the signal's level and range stay the same. A frame whose
    values are equal up to rounding (they spread over at most 1e-12 of their
    magnitude) has power 0 in every band, rather than rounding residue of its
    level.

    Parameters
    ----------
    window : int
        Samples per FFT frame.
    step : int
        Hop between frames. Each output row is placed at its frame's last sample.
    n_bands : int
        Number of equal-width bands between DC (excluded) and Nyquist.
    log : bool
        Return ``log1p`` of the band power.
    """

    def __init__(self, window: int = 64, step: int = 1, n_bands: int = 8, log: bool = True):
        if n_bands < 1 or n_bands > window // 2:
            raise ValueError(f"n_bands must be between 1 and window // 2 ({window // 2})")
        self.window = window
        self.step = step
        self.n_bands = n_bands
        self.log = log

    def _bin_edges(self) -> NDArray[np.intp]:
        n_bins = self.window // 2  # rfft bins without DC
        return np.linspace(0, n_bins, self.n_bands + 1).round().astype(int)

    def band_frequencies(self) -> NDArray[np.float64]:
        """Lowest and highest FFT bin frequency of each band, in cycles per sample.

        Returns an array of shape ``(n_bands, 2)``. Multiply by the sampling rate
        to get Hz.
        """
        edges = self._bin_edges()
        return np.column_stack([edges[:-1] + 1, edges[1:]]) / self.window

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        taper = np.hanning(self.window)[None, :, None]
        n_bins = self.window // 2
        edges = self._bin_edges()

        def frame_bands(frames: NDArray[np.float64]) -> NDArray[np.float64]:
            centred = frames - frames.mean(axis=1, keepdims=True)
            power = np.abs(np.fft.rfft(centred * taper, axis=1)[:, 1 : n_bins + 1]) ** 2
            bands = np.add.reduceat(power, edges[:-1], axis=1)  # (F, B, S)
            if self.log:
                bands = np.log1p(bands)
            return bands.transpose(0, 2, 1).reshape(len(frames), -1)

        out = map_windows(X, self.window, self.step, frame_bands)
        # the power of values equal up to rounding is residue of their level, not a
        # signal (log1p keeps 0 at 0)
        flat = flat_spans(X, self.window, ROUNDING_RTOL)[:: self.step]
        out.reshape(len(out), X.shape[1], self.n_bands)[flat] = 0.0
        return out

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        return window_end_times(n_times, self.window, self.step)

    def reach(self) -> tuple[int, int]:
        return (0, self.window - 1)

    def feature_names(self, series_names: list[str]) -> list[str]:
        return [f"{s}:band{b}" for s in series_names for b in range(self.n_bands)]

    def feature_series(self, n_series: int) -> list[tuple[int, ...]]:
        return [(j,) for j in range(n_series) for _ in range(self.n_bands)]
