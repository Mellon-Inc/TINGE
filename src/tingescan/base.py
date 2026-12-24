"""Core interfaces.

The API is provisional and will change before the first release.

Data layout: a bundle of series is a 2-D array of shape ``(n_times, n_series)``.
A single series may be passed as a 1-D array and is treated as one column.
"""

from __future__ import annotations

import inspect
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_bundle(X: ArrayLike) -> NDArray[np.float64]:
    """Return ``X`` as a float array of shape ``(n_times, n_series)``."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D array, got {arr.ndim}-D")
    return arr


class Transform:
    """Turn a bundle of series into a representation where anomalies are easier to see.

    Subclasses implement :meth:`_transform` and, when the output rows do not map
    one-to-one to the input times (for example windowed transforms), override
    :meth:`output_times` so scores can be mapped back to the original time axis.
    """

    def fit(self, X: ArrayLike) -> Transform:
        """Learn anything the transform needs from (normal) data. Default: nothing."""
        as_bundle(X)
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return an array of shape ``(n_out_times, n_features)``."""
        out = np.asarray(self._transform(as_bundle(X)), dtype=np.float64)
        if out.ndim != 2:
            raise ValueError(f"{type(self).__name__} must return a 2-D array")
        return out

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        return self.fit(X).transform(X)

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        """Index into the input time axis for each output row. Default: identity."""
        return np.arange(n_times)

    def feature_names(self, series_names: list[str]) -> list[str]:
        """Name of each output column, given the input series names. Default: unchanged."""
        return list(series_names)

    def reach(self) -> tuple[int, int]:
        """How far a change at one input time spreads in the output, as ``(before, after)``.

        A change at input time ``t`` can move outputs placed between
        ``t - before`` and ``t + after``. Used to give windowed transforms a fair
        margin when scoring how well they reveal an anomaly. Default: ``(0, 0)``.
        """
        return (0, 0)

    def default_name(self) -> str:
        """Step name used by :class:`~tingescan.Pipeline` when none is given."""
        return type(self).__name__.lower()

    def feature_series(self, n_series: int) -> list[tuple[int, ...]]:
        """Input series each output column is computed from, as column indices.

        Used to attribute anomaly scores back to series. Default: output column
        ``j`` comes from input series ``j``.
        """
        return [(j,) for j in range(n_series)]

    def _transform(self, X: NDArray[np.float64]) -> ArrayLike:
        raise NotImplementedError

    def __repr__(self) -> str:
        """Class name with the constructor arguments that differ from their defaults."""
        parts = []
        for name, param in inspect.signature(type(self).__init__).parameters.items():
            if name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            try:
                is_default = bool(value == param.default)
            except (TypeError, ValueError):
                is_default = False
            if not is_default:
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


@runtime_checkable
class Detector(Protocol):
    """Anything with the scikit-learn / PyOD outlier-detector interface.

    Higher scores from ``decision_function`` mean more anomalous.
    """

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Detector: ...

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]: ...
