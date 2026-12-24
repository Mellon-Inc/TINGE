"""Transforms applied one after another."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan.base import Transform, as_bundle


class Chain(Transform):
    """Apply transforms in sequence: each one sees the previous one's output.

    ``Chain(CycleAligner(), WindowStats(window=20))`` computes window statistics
    of each time's deviation from the normal cycle. Output times, feature names
    and the series behind each feature are traced back through every step.
    """

    def __init__(self, *steps: Transform):
        if not steps:
            raise ValueError("a chain needs at least one transform")
        for t in steps:
            if not isinstance(t, Transform):
                raise TypeError(f"expected a Transform, got {type(t).__name__}")
        self.steps = tuple(steps)

    def fit(self, X: ArrayLike) -> Chain:
        X = as_bundle(X)
        for t in self.steps[:-1]:
            X = t.fit(X).transform(X)
        self.steps[-1].fit(X)
        return self

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        for t in self.steps:
            X = t.transform(X)
        return X

    def output_times(self, n_times: int) -> NDArray[np.intp]:
        times = np.arange(n_times)
        for t in self.steps:
            times = times[np.asarray(t.output_times(len(times)))]
        return times

    def feature_names(self, series_names: list[str]) -> list[str]:
        names = list(series_names)
        for t in self.steps:
            names = t.feature_names(names)
        return names

    def feature_series(self, n_series: int) -> list[tuple[int, ...]]:
        sources = [(j,) for j in range(n_series)]
        for t in self.steps:
            inner = t.feature_series(len(sources))
            sources = [tuple(dict.fromkeys(j for i in src for j in sources[i])) for src in inner]
        return sources

    def reach(self) -> tuple[int, int]:
        # a later step's reach counts in the previous step's rows, which are
        # ``step`` input samples apart
        before = after = 0
        spacing = 1
        for t in self.steps:
            b, a = t.reach()
            before += b * spacing
            after += a * spacing
            spacing *= output_spacing(t)
        return before, after

    def default_name(self) -> str:
        return "+".join(t.default_name() for t in self.steps)

    def __repr__(self) -> str:
        if len(self.steps) == 1:
            return f"Chain({self.steps[0]!r})"
        return " > ".join(repr(t) for t in self.steps)


def output_spacing(t: Transform) -> int:
    """Input samples between consecutive output rows of ``t`` (its ``step``, or 1)."""
    if isinstance(t, Chain):
        spacing = 1
        for s in t.steps:
            spacing *= output_spacing(s)
        return spacing
    return int(getattr(t, "step", 1))
