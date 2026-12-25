"""How well every sensor still follows the others, learned from single samples.

Every sensor is predicted from all others at the same moment, by a ridge
regression over the samples that count as usual. A record is then described by
the size of what the prediction misses. Learning from samples rather than from
one number per record matters: a machine with 200 sensors rarely has more than a
few hundred usual records, but it has tens of thousands of samples.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

RIDGE = 1e-2  # of the mean square of a standardized sensor
FOLDS = 4  # usual samples are predicted by a model that has not seen their quarter
MAX_DEVIATION = 20.0  # in standard deviations: one wild sensor must not swamp all predictions
MARGIN = 1.25  # a sensor is blamed when it misses by this times more than ever while usual
FLOOR = 1e-3  # misses below this, in standard deviations, are rounding


class Relation(NamedTuple):
    """What the other sensors fail to predict, for every record and sensor."""

    miss: NDArray[np.float64]
    """Log of the root mean square of what the prediction misses, in the sensor's usual
    standard deviations, ``(n_records, n_sensors)``."""
    lean: NDArray[np.float64]
    """The mean miss as a share of its root mean square, -1 (all below) to 1 (all above)."""
    alone: NDArray[np.float64]
    """How much of a sensor's usual variation the others leave unexplained, 0 to 1."""
    blamed: NDArray[np.bool_]
    """The sensors that left the others, by which no other sensor is judged."""
    gap: NDArray[np.float64] | None = None
    """Every sample of one sensor minus what the others predict, in its own units."""


def relate(
    x: NDArray[np.float64],
    ends: NDArray[np.intp],
    window: int,
    n_usual: int,
    hold: int,
    gaps_of: int | None = None,
) -> Relation:
    """Compare every sensor with what all others predict.

    ``x`` holds the samples ``(n_samples, n_sensors)``. Record ``i`` is the
    ``window`` samples up to and including ``ends[i]``; the first ``n_usual`` are
    learned. Their own misses come from models learned without them, or they
    would look better predicted than any later record can be. ``gaps_of`` is the sensor of
    which to give the gap at every sample.
    """
    usual = covered(ends[:n_usual], window, len(x))
    learned = np.flatnonzero(usual)
    centre, spread = x[learned].mean(axis=0), x[learned].std(axis=0)
    size = np.abs(x[learned]).max(axis=0)
    # a sensor that never moved while usual predicts nothing, and nothing predicts it
    spread = np.maximum(spread, 1e-9 * np.where(size > 0, size, 1.0))
    z = np.clip((x - centre) / spread, -MAX_DEVIATION, MAX_DEVIATION)
    gap: NDArray[np.float64] | None = None

    folds = np.array_split(learned, FOLDS)
    counts = np.array([len(f) for f in folds])
    sums = np.stack([z[f].sum(axis=0) for f in folds])
    grams = np.stack([z[f].T @ z[f] for f in folds])
    models = [_Model(z, slice(None), counts.sum(), sums.sum(axis=0), grams.sum(axis=0))]
    for k, f in enumerate(folds):
        if 0 < counts[k] < counts.sum():
            rest = np.arange(FOLDS) != k
            models.append(
                _Model(z, f, counts[rest].sum(), sums[rest].sum(axis=0), grams[rest].sum(axis=0))
            )

    def describe(which: NDArray[np.bool_]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        v = models[0].miss(which)
        for model in models[1:]:  # the first was learned from all; put right what it had seen
            v[model.at] = model.miss(which)
        nonlocal gap
        if gaps_of is not None and which[gaps_of]:
            predicted = z[:, gaps_of] - v[:, which[:gaps_of].sum()]
            gap = x[:, gaps_of] - centre[gaps_of] - spread[gaps_of] * predicted
        return _record_means(v, ends, window), np.sqrt(_record_means(v**2, ends, window))

    blamed = np.zeros(z.shape[1], dtype=bool)
    swept = blamed.copy()  # blamed together with a worse one, which may have misled them
    mean, rms = describe(~blamed)
    # a sensor that has left the others spoils what they predict from it
    while blamed.sum() < z.shape[1] // 2:
        miss = np.log(rms + FLOOR)
        beyond = miss[n_usual:] - np.log(MARGIN) - miss[:n_usual].max(axis=0)
        excess = np.where(
            (beyond > 0).sum(axis=0) >= max(hold // 4, 1), np.maximum(beyond, 0.0).sum(axis=0), 0.0
        )
        excess[blamed] = 0.0
        if not excess.any():
            break
        # one at a time, or a tenth of them when most of the machine has changed
        n_worst = max(int((excess > 0).sum()) // 10, 1)
        worst = np.argsort(-excess, kind="stable")[:n_worst]
        blamed[worst] = True
        swept[worst[1:]] = True
        for model in models:
            model.forget(worst)
        mean[:, ~blamed], rms[:, ~blamed] = describe(~blamed)
    if swept.any():  # judge them by the sensors that nobody blames
        for model in models:
            model.recall(~blamed, swept)
        mean[:, swept], rms[:, swept] = describe(swept)
    return Relation(
        miss=np.log(rms + FLOOR),
        lean=mean / (rms + FLOOR),
        alone=np.median(rms[:n_usual], axis=0).clip(0.0, 1.0),
        blamed=blamed,
        gap=gap,
    )


class _Model:
    """Ridge regressions of every sensor on all others, applied to the samples ``at``."""

    def __init__(
        self,
        z: NDArray[np.float64],
        at: NDArray[np.intp] | slice,
        n: int,
        total: NDArray[np.float64],
        gram: NDArray[np.float64],
    ) -> None:
        centre = total / n
        self.at = at
        # one inverse gives the regressions of all sensors
        self.C = gram / n - np.outer(centre, centre) + RIDGE * np.eye(len(gram))
        self.P = np.linalg.inv(self.C)
        self.z, self.centre = z, centre
        self.y = (z[at] - centre) @ self.P

    def miss(self, which: NDArray[np.bool_]) -> NDArray[np.float64]:
        return np.asarray(self.y[:, which] / np.diag(self.P)[which])

    def forget(self, some: NDArray[np.intp]) -> None:
        """Predict without the sensors ``some`` from now on (Schur complement of ``P``)."""
        rows = np.linalg.solve(self.P[np.ix_(some, some)], self.P[some])
        self.y -= self.y[:, some] @ rows
        self.P -= self.P[:, some] @ rows
        self.P[some, some] = 1.0  # their rows and columns are zero now, up to rounding

    def recall(self, by: NDArray[np.bool_], some: NDArray[np.bool_]) -> None:
        """Predict the forgotten sensors ``some`` too, from the others only."""
        x = self.z[self.at] - self.centre
        self.y[:, some] = x[:, some] - self.y[:, by] @ self.C[np.ix_(by, some)]


def covered(ends: NDArray[np.intp], window: int, n: int) -> NDArray[np.bool_]:
    """Samples that belong to any of the records."""
    edge = np.zeros(n + 1, dtype=np.intp)
    np.add.at(edge, ends + 1 - window, 1)
    np.add.at(edge, ends + 1, -1)
    return np.asarray(np.cumsum(edge)[:n] > 0)


def _record_means(
    v: NDArray[np.float64], ends: NDArray[np.intp], window: int
) -> NDArray[np.float64]:
    # one sum per record: differences of a running total would carry the rounding of all before
    bounds = np.stack([ends + 1 - window, ends + 1], axis=1).ravel()
    padded = np.concatenate([v, np.zeros((1, v.shape[1]))])  # a record may end with the samples
    return np.asarray(np.add.reduceat(padded, bounds, axis=0)[::2] / window)
