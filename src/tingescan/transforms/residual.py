from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan._period import estimate_period
from tingescan.base import Transform, as_bundle

Forecaster = Callable[[NDArray[np.float64], int], ArrayLike]
"""``forecaster(history, horizon)`` returns either a point forecast of shape
``(horizon,)`` or sample paths of shape ``(n_samples, horizon)``."""


def seasonal_naive(period: int) -> Forecaster:
    """Forecast each step as the value one period earlier."""
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    def forecast(history: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
        if len(history) < period:
            raise ValueError(f"history of {len(history)} samples is shorter than period={period}")
        last = history[-period:]
        return last[np.arange(horizon) % period]

    return forecast


def flair_forecaster(freq: str, n_samples: int = 50, seed: int | None = 0) -> Forecaster:
    """Use FLAIR (``pip install tingescan[flair]``) as the forecaster.

    Returns sample paths, so :class:`ForecastResidual` scales residuals by the
    forecast spread.
    """
    try:
        from flaircast import FLAIR
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("flair_forecaster needs flaircast: pip install tingescan[flair]") from exc

    model = FLAIR(freq=freq, n_samples=n_samples, seed=seed)

    def forecast(history: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
        return model.predict(history, horizon)

    return forecast


class ForecastResidual(Transform):
    """Difference between each value and its forecast from the preceding context.

    Makes departures from the usual periodic pattern visible, such as a missing
    or shifted cycle, while removing the pattern itself.

    The series is cut into consecutive blocks of ``horizon`` samples. Each block
    is forecast from the ``context`` samples before it. When the forecaster
    returns sample paths, the residual is divided by their standard deviation.

    Parameters
    ----------
    forecaster : callable or None
        ``forecaster(history, horizon)``; see :data:`Forecaster`. ``None`` uses a
        seasonal-naive forecast with each series' period estimated in :meth:`fit`.
    context : int or None
        History length passed to the forecaster. ``None``: twice the largest
        estimated period, at least 8.
    horizon : int
        Samples forecast per call. Larger is faster, smaller follows the data closer.
    """

    def __init__(
        self, forecaster: Forecaster | None = None, context: int | None = None, horizon: int = 1
    ):
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if context is not None and context < 1:
            raise ValueError(f"context must be >= 1, got {context}")
        self.forecaster = forecaster
        self.context = context
        self.horizon = horizon

    def fit(self, X: ArrayLike) -> ForecastResidual:
        X = as_bundle(X)
        self.periods_ = [estimate_period(X[:, j]) for j in range(X.shape[1])]
        if self.forecaster is None:
            self.forecasters_ = [seasonal_naive(p) for p in self.periods_]
        else:
            self.forecasters_ = [self.forecaster] * X.shape[1]
        self.context_ = self.context or max(8, 2 * max(self.periods_))
        if self.forecaster is None and self.context_ < max(self.periods_):
            raise ValueError(
                f"context={self.context_} is shorter than the estimated period "
                f"{max(self.periods_)}; seasonal-naive forecasts need one full period"
            )
        return self

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if not hasattr(self, "forecasters_"):
            raise RuntimeError("call fit() before transform()")
        if X.shape[1] != len(self.forecasters_):
            raise ValueError(f"fitted on {len(self.forecasters_)} series, got {X.shape[1]}")
        n, ctx = X.shape[0], self.context_
        if n <= ctx:
            raise ValueError(f"series of length {n} is not longer than context={ctx}")
        out = np.empty((n - ctx, X.shape[1]))
        for j, forecaster in enumerate(self.forecasters_):
            x = X[:, j]
            for start in range(ctx, n, self.horizon):
                h = min(self.horizon, n - start)
                fc = np.asarray(forecaster(x[start - ctx : start], h), dtype=np.float64)
                actual = x[start : start + h]
                if fc.ndim == 2:
                    spread = fc.std(axis=0)
                    resid = (actual - fc.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
                else:
                    resid = actual - fc
                out[start - ctx : start - ctx + h, j] = resid
        return out

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        return np.arange(self.context_, n_times)

    def reach(self) -> tuple[int, int]:
        # a changed value is compared with its forecast now, and feeds later forecasts
        context = getattr(self, "context_", self.context or 0)
        return (0, context + self.horizon - 1)

    def feature_names(self, series_names: list[str]) -> list[str]:
        return [f"{s}:resid" for s in series_names]
