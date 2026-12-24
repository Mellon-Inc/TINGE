"""Moves that neither a sensor's own past nor the other sensors explain.

A sensor can leave usual without leaving the others: when a valve is moved by hand,
the pressures and flows follow it as always. What gives it away is the moment it
moves, for no reason that the machine has shown before. So the move of every sensor
over a short stretch is predicted from where all sensors stood before it, where they
were heading, and how all the others move meanwhile. A record is described by the
size of what this prediction misses.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from tingescan._relation import FLOOR, FOLDS, MARGIN, MAX_DEVIATION, RIDGE, covered

STRETCH = 3  # a move is seen over a record's length divided by this
MAX_MOVE = 50.0  # in standard deviations of a sensor's usual moves
CHUNK = 20_000  # samples described at a time: three numbers per sensor and sample add up
MIN_SHARE = 0.25  # of a record's samples must have a past, or the record counts as usual
MIN_KNOWN = 0.75  # of the usual records must have one: too few tell little about usual misses
MIN_ROWS = 15  # usual samples per sensor, or 5 for each of the numbers predicted from


def missed_moves(
    x: NDArray[np.float64],
    ends: NDArray[np.intp],
    window: int,
    n_usual: int,
    hold: int,
    starts: NDArray[np.bool_],
    blamed: NDArray[np.bool_],
) -> NDArray[np.float64] | None:
    """Log of the root mean square of what the prediction misses, ``(n_records, n_sensors)``.

    In standard deviations of the sensor's usual moves. ``x``, ``ends``, ``window``,
    ``n_usual`` and ``hold`` are those of :func:`~tingescan._relation.relate`. ``starts``
    tells the samples that do not follow the one before them, as after a pause of the
    recording. ``blamed`` tells the sensors that left the others. ``None`` if there are too
    few usual samples to learn from.

    A sensor that moves for no reason misleads the prediction of those that never
    followed it, and explains the moves of those that do. So the sensors are predicted
    again without the worst one, and each is described by the prediction that explains
    it better. One whose readings are off, but move as always, misleads them too: the
    sensors that ``blamed`` names are left out first.
    """
    m = _Moves(x, ends, window, n_usual, starts)
    p = x.shape[1]
    if not m.can_learn:
        return None
    out = m.miss(np.ones(p, dtype=bool))
    if blamed.any():
        _keep_better(out, m.miss(~blamed), n_usual)
    excess = _excess(out, n_usual, hold)
    trusted = np.ones(p, dtype=bool)
    while (~trusted).sum() < p // 2:
        left = np.where(trusted, excess, 0.0)
        if not left.any():
            break
        # one at a time, or a tenth of them when most of the machine has changed
        worst = np.argsort(-left, kind="stable")[: max(int((left > 0).sum()) // 10, 1)]
        trusted[worst] = False
        again = m.miss(trusted)
        better = _keep_better(out, again, n_usual)
        excess[better] = _excess(again, n_usual, hold)[better]
    return out


def _keep_better(
    out: NDArray[np.float64], again: NDArray[np.float64], n_usual: int
) -> NDArray[np.bool_]:
    """Put the sensors that ``again`` explains better into ``out``, and tell which.

    Also those misled by less than the margin: their usual misses may vary even less.
    """
    better = _strain(again, n_usual) < _strain(out, n_usual)
    out[:, better] = again[:, better]
    return better


def _strain(miss: NDArray[np.float64], n_usual: int) -> NDArray[np.float64]:
    """How far every sensor's misses lie above those while usual."""
    above = miss[n_usual:] - np.median(miss[:n_usual], axis=0)
    return np.asarray(np.maximum(above, 0.0).sum(axis=0))


def _excess(miss: NDArray[np.float64], n_usual: int, hold: int) -> NDArray[np.float64]:
    """By how much every sensor misses more than it ever did while usual, over all records."""
    beyond = miss[n_usual:] - np.log(MARGIN) - miss[:n_usual].max(axis=0)
    often = (beyond > 0).sum(axis=0) >= max(hold // 4, 1)
    return np.where(often, np.maximum(beyond, 0.0).sum(axis=0), 0.0)


class _Moves:
    """The moves of all sensors, and the regressions that predict them.

    A sample is described by three numbers per sensor: its move, where it stood before,
    and where it was heading. They are computed in chunks, as often as they are needed.
    """

    def __init__(
        self,
        x: NDArray[np.float64],
        ends: NDArray[np.intp],
        window: int,
        n_usual: int,
        starts: NDArray[np.bool_],
    ) -> None:
        self.x, self.ends, self.window, self.n_usual = x, ends, window, n_usual
        self.learned = covered(ends[:n_usual], window, len(x))
        self.stretch = max(window // STRETCH, 1)
        self.centre, spread = x[self.learned].mean(axis=0), x[self.learned].std(axis=0)
        size = np.abs(x[self.learned]).max(axis=0)
        self.spread = np.maximum(spread, 1e-9 * np.where(size > 0, size, 1.0))
        past, part = 2 * self.stretch, np.cumsum(starts)
        self.has_past = np.zeros(len(x), dtype=bool)
        self.has_past[past:] = part[past:] == part[: len(x) - past]

        known = np.flatnonzero(self.learned & self.has_past)
        enough = self._known(ends[:n_usual]).mean() >= MIN_KNOWN
        self.can_learn = bool(enough and len(known) >= max(MIN_ROWS * x.shape[1], 2 * FOLDS))
        if not self.can_learn:
            return
        # usual samples are predicted by a model that has not seen their quarter
        folds = np.array_split(known, FOLDS)
        self.fold = np.searchsorted([f[0] for f in folds[1:]], np.arange(len(x)), side="right")
        self.fold[~self.learned] = FOLDS
        self.size = np.ones(3 * x.shape[1])
        square = sum((F**2).sum(axis=0) for _, F in self._chunks(self.learned))
        size = np.sqrt(square / len(known))
        self.size = np.where(size > 0, size, 1.0)
        grams = np.zeros((FOLDS, len(size), len(size)))
        sums = np.zeros((FOLDS, len(size)))
        for at, F in self._chunks(self.learned):
            for k in np.unique(self.fold[at]):
                f = F[self.fold[at] == k]
                grams[k] += f.T @ f
                sums[k] += f.sum(axis=0)
        self.models = []  # the last one has seen all
        for k in range(FOLDS + 1):
            seen = np.arange(FOLDS) != k
            n = sum(len(f) for f, s in zip(folds, seen, strict=True) if s)
            mean = sums[seen].sum(axis=0) / n
            C = grams[seen].sum(axis=0) / n - np.outer(mean, mean) + RIDGE * np.eye(len(size))
            self.models.append((mean, C))

    def _chunks(
        self, which: NDArray[np.bool_]
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.float64]]]:
        """The samples of ``which`` that have a past, and their descriptions."""
        for i in range(0, len(self.x), CHUNK):
            at = i + np.flatnonzero((which & self.has_past)[i : i + CHUNK])
            if len(at):
                now, before, earlier = (
                    np.clip(
                        (self.x[at - lag] - self.centre) / self.spread,
                        -MAX_DEVIATION,
                        MAX_DEVIATION,
                    )
                    for lag in (0, self.stretch, 2 * self.stretch)
                )
                F = np.hstack([now - before, before, before - earlier]) / self.size
                yield at, np.clip(F, -MAX_MOVE, MAX_MOVE)

    def _count(self, ends: NDArray[np.intp]) -> NDArray[np.intp]:
        """How many samples of every record have a past."""
        count = np.concatenate([[0], np.cumsum(self.has_past)])
        return np.asarray(count[ends + 1] - count[ends + 1 - self.window])

    def _known(self, ends: NDArray[np.intp]) -> NDArray[np.bool_]:
        return np.asarray(self._count(ends) >= MIN_SHARE * self.window)

    def miss(self, trusted: NDArray[np.bool_]) -> NDArray[np.float64]:
        """Predict every sensor from its own past and the ``trusted`` other sensors."""
        p = self.x.shape[1]
        weights = [_weights(C, trusted) for _, C in self.models]
        total = np.zeros((len(self.x) + 1, p))
        for at, F in self._chunks(np.ones(len(self.x), dtype=bool)):
            for k in np.unique(self.fold[at]):
                these = self.fold[at] == k
                total[at[these] + 1] = ((F[these] - self.models[k][0]) @ weights[k]) ** 2
        np.cumsum(total, axis=0, out=total)
        first, last = self.ends + 1 - self.window, self.ends + 1
        n = np.maximum(self._count(self.ends), 1)[:, None]
        square = np.maximum(total[last] - total[first], 0.0) / n
        out = np.asarray(np.log(np.sqrt(square) + FLOOR))
        known = self._known(self.ends)
        out[~known] = np.median(out[: self.n_usual][known[: self.n_usual]], axis=0)
        return out


def _weights(C: NDArray[np.float64], trusted: NDArray[np.bool_]) -> NDArray[np.float64]:
    """The matrix that turns descriptions into what the ridge regressions miss.

    ``C`` is the covariance of the descriptions, ridge included. The move of every sensor
    is predicted from all three numbers of the ``trusted`` ones and from its own past.
    """
    p = len(trusted)
    by = np.flatnonzero(np.tile(trusted, 3))
    P = np.linalg.inv(C[np.ix_(by, by)])  # one inverse gives the regressions of all trusted ones
    n = int(trusted.sum())
    W = np.zeros((3 * p, p))
    W[np.ix_(by, np.flatnonzero(trusted))] = P[:, :n] / np.diag(P)[:n]
    # what the trusted ones leave of the others' numbers, and what their own past says of that
    rest = np.flatnonzero(np.tile(~trusted, 3)).reshape(3, -1)
    known = P @ C[np.ix_(by, rest.ravel())]
    left = C[np.ix_(rest.ravel(), rest.ravel())] - C[np.ix_(rest.ravel(), by)] @ known
    for i, j in enumerate(rest[0]):
        at = np.array([i, i + rest.shape[1], i + 2 * rest.shape[1]])  # move, before, heading
        a = np.linalg.solve(left[np.ix_(at[1:], at[1:])], left[at[1:], at[0]])
        W[by, j] = known[:, at[1:]] @ a - known[:, at[0]]
        W[[j, p + j, 2 * p + j], j] = 1.0, -a[0], -a[1]
    return W
