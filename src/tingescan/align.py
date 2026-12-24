"""Cycle alignment: cut repeated cycles, stretch them to 0-100 %, compare position by position.

Machines that repeat an operation (presses, servo axes, injection moulding)
produce one cycle after another, with slightly different lengths. Statistics
over a whole cycle dilute a change that happens in a small part of it. Aligning
the cycles first lets each position of the cycle have its own normal range, so
the question becomes "how many spreads off is it, at what % of the cycle".

:class:`CycleAligner` works on its own (:meth:`CycleAligner.cycles`,
:meth:`CycleAligner.deviation`, :meth:`CycleAligner.locate`) and as a
:class:`~tingescan.base.Transform`, so it can sit in a :class:`~tingescan.Pipeline`
either before the other transforms (``Pipeline(align=CycleAligner(), ...)``)
or beside them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate

from tingescan._period import MIN_STRENGTH, periodicity
from tingescan._scaling import MAD_TO_STD
from tingescan.base import Transform, as_bundle

# the shortest typical cycle, in samples, that either mode accepts; trigger
# rises closer than this are chatter
MIN_CYCLE = 4


@dataclass(frozen=True)
class Cycles:
    """Complete cycles cut from a bundle.

    ``values[k, j, s]`` is series ``s`` at position ``j / n_points`` of cycle
    ``k``, which runs from input time ``starts[k]`` up to (not including)
    ``ends[k]``.
    """

    starts: NDArray[np.intp]
    ends: NDArray[np.intp]
    values: NDArray[np.float64]

    @property
    def lengths(self) -> NDArray[np.intp]:
        return self.ends - self.starts

    def __len__(self) -> int:
        return len(self.starts)


def trigger_starts(
    signal: ArrayLike,
    level: float | None = None,
    min_gap: float | None = None,
    min_off: int | None = None,
) -> NDArray[np.intp]:
    """Cycle starts from a control signal: the times it rises through ``level``.

    ``level`` defaults to halfway between the signal's minimum and maximum.
    Rises less than ``min_gap`` samples after the previous kept rise are
    ignored (chatter). ``min_gap`` defaults to half the typical cycle spacing,
    to which gaps under 4 samples never count. The default handles pauses
    after up to a quarter of the cycles, and bounces in the first third of
    the cycle: one on every pulse, or two on every pulse once there are at
    least 6 cycles. Three or more such bounces on every pulse, or a bounce
    later in the cycle (an ON/OFF signal that bounces when it switches off),
    are taken as cycles without an error; pass ``min_off`` for those.

    ``min_off`` keeps only the rises that come after the signal has stayed
    below ``level`` for at least that many samples, which a bounce does not.
    Set it longer than the longest low stretch before a bounce (inside a
    pulse, after switching off, or between bounces), and no longer than the
    shortest low stretch just before a cycle start, counted
    from the last bounce rather than from when the signal switched off; a
    start after a shorter low stretch is dropped without an error. Each rise
    is judged on its own, so for a given ``level`` this does not depend on
    where the data begins; a rise whose low stretch began before the data and
    is shorter than ``min_off`` in it is dropped. A stray spike while the
    signal is low is still taken as a start. NaN is neither low nor high: it
    never makes a rise, and with ``min_off`` it does not end a low stretch.
    With ``min_off``, ``min_gap``
    defaults to 0 (no further filter). A large ``min_gap`` alone counts from
    the previous kept rise, so data that begins inside a pulse can take every
    later bounce for a start.
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    if level is None:
        level = (x.min() + x.max()) / 2
    below, high = x < level, x >= level  # NaN is neither
    rises = np.flatnonzero(below[:-1] & high[1:]) + 1
    if min_off is not None:
        if isinstance(min_off, bool) or not min_off >= 1:
            raise ValueError(f"min_off must be a number of samples >= 1, got {min_off!r}")
        idx = np.arange(len(x))
        last_high = np.maximum.accumulate(np.where(high, idx, -1))  # -1: none yet
        low_for = rises - 1 - last_high[rises - 1]  # samples below level just before the rise
        rises = rises[low_for >= min_off]
        if min_gap is None:
            min_gap = 0.0
    if min_gap is None:
        min_gap = cycle_gap(rises)
    if len(rises) < 2 or min_gap <= 0:
        return rises
    kept = [rises[0]]
    for r in rises[1:]:
        if r - kept[-1] >= min_gap:
            kept.append(r)
    return np.asarray(kept, dtype=np.intp)


def cycle_gap(rises: NDArray[np.intp]) -> float:
    """Half the typical spacing of trigger rises, ignoring short (chatter) gaps.

    Gaps shorter than ``MIN_CYCLE`` samples are always chatter, since no
    typical cycle is that short. Of the rest, the typical spacing is the median
    of the gaps at least half as long as their upper quartile. The limits this
    gives are listed in :func:`trigger_starts`.
    """
    if len(rises) < 3:
        return 0.0
    gaps = np.diff(rises)
    if np.count_nonzero(gaps >= MIN_CYCLE) >= 2:
        gaps = gaps[gaps >= MIN_CYCLE]
    # compare with the upper quartile rather than the longest gap, so that a
    # pause or two between cycles do not make every real gap look short; the
    # quartile is taken from the gaps themselves ("lower"), since with few gaps
    # interpolating towards a pause would pull it up
    return 0.5 * float(np.median(gaps[gaps >= 0.5 * np.percentile(gaps, 75, method="lower")]))


def find_cycles(
    x: ArrayLike,
    period: int | None = None,
    tolerance: float = 0.2,
    min_strength: float = MIN_STRENGTH,
) -> NDArray[np.intp]:
    """Cycle starts in a 1-D signal, found from the signal's own repetition.

    A typical cycle (template) is matched along the signal by normalised
    cross-correlation; each next start is searched within ``tolerance`` times
    the period around the previous start plus the period, so cycles up to that
    much longer or shorter than the period are followed. Each start is then
    refined with a shorter template centred on the cycle boundary, which is
    less affected by cycles being stretched. A cycle starts where the typical cycle rises fastest.

    When ``period`` is not given it is estimated, and its autocorrelation must
    reach ``min_strength``; otherwise the signal is treated as not repeating
    and ``ValueError`` is raised.
    """
    starts, _ = _learn_cycles(np.asarray(x, dtype=np.float64), period, tolerance, min_strength)
    return starts


@dataclass(frozen=True)
class _Templates:
    """What is needed to find the same kind of cycle in new data."""

    cycle: NDArray[np.float64]  # one typical cycle, from its start
    boundary: NDArray[np.float64]  # samples around a cycle start, start in the middle
    tolerance: float

    @property
    def period(self) -> int:
        return len(self.cycle)

    @property
    def half(self) -> int:
        return len(self.boundary) // 2

    def locate(self, x: NDArray[np.float64]) -> NDArray[np.intp]:
        r = _standardise(x)
        starts = _track(r, self.cycle, self.period, self.tolerance)
        starts = self._last_start(r, starts)
        return _refine(r, starts, self.boundary, self._refine_width())

    def _last_start(self, r: NDArray[np.float64], starts: NDArray[np.intp]) -> NDArray[np.intp]:
        """Add the start of the final, incomplete cycle when the data reaches it.

        Tracking matches whole cycles, so it cannot see a start with less than a
        period of data after it; the boundary template needs only ``half``.
        The whole search range must fit, so a start beyond the data end is not
        forced onto an earlier sample.
        """
        if len(starts) == 0:
            return starts
        w = max(1, round(self.tolerance * self.period))
        lo = int(starts[-1]) + self.period - w
        hi = int(starts[-1]) + self.period + w
        if lo - self.half < 0 or hi + self.half > len(r):
            return starts
        score = _ncc(r, self.boundary)  # score[p]: boundary at p + half
        best = lo + int(np.argmax(score[lo - self.half : hi - self.half + 1]))
        return np.r_[starts, best].astype(np.intp)

    def _refine_width(self) -> int:
        return max(1, round(self.tolerance * self.period / 2))


def _learn_cycles(
    x: NDArray[np.float64],
    period: int | None,
    tolerance: float,
    min_strength: float,
    n_iter: int = 2,
) -> tuple[NDArray[np.intp], _Templates]:
    r = _standardise(x)
    if period is None:
        period, strength = periodicity(r)
        if strength < min_strength:
            period = 1
    if period < MIN_CYCLE or len(r) < 3 * period:
        raise ValueError("no repeating cycle found; pass period= or use a trigger signal")
    # first guess: the median of the first period-long slices (few, so phase drift stays small)
    n_slices = min(len(r) // period, 10)
    cycle = np.median(r[: n_slices * period].reshape(n_slices, period), axis=0)
    smooth = uniform_filter1d(cycle, size=max(1, period // 20), mode="wrap")
    cycle = np.roll(cycle, -int(np.argmax(np.gradient(smooth))))  # start at the steepest rise
    half = max(2, period // 4)
    starts = _track(r, cycle, period, tolerance)
    for _ in range(n_iter):
        if len(starts) < 3:
            break
        cycle = np.median(_resample(r[:, None], starts[:-1], starts[1:], period)[:, :, 0], axis=0)
        starts = _track(r, cycle, period, tolerance)
    boundary = _boundary_template(r, starts, half)
    templates = _Templates(cycle, boundary, tolerance)
    # tracking stops a cycle before the data end; place the final start as
    # new data gets it, which short fits need to keep enough cycles
    starts = templates._last_start(r, starts)
    for _ in range(n_iter):
        starts = _refine(r, starts, boundary, templates._refine_width())
        boundary = _boundary_template(r, starts, half)
    templates = _Templates(cycle, boundary, tolerance)
    return starts, templates


def _standardise(x: NDArray[np.float64]) -> NDArray[np.float64]:
    r = np.asarray(x, dtype=np.float64).ravel()
    return (r - r.mean()) / (r.std() or 1.0)


def _boundary_template(
    r: NDArray[np.float64], starts: NDArray[np.intp], half: int
) -> NDArray[np.float64]:
    inner = starts[(starts >= half) & (starts + half <= len(r))]
    if len(inner) == 0:
        raise ValueError("no cycle boundary far enough from the ends of the series")
    windows = np.stack([r[s - half : s + half] for s in inner])
    return np.median(windows, axis=0)


def _refine(
    r: NDArray[np.float64], starts: NDArray[np.intp], boundary: NDArray[np.float64], width: int
) -> NDArray[np.intp]:
    """Move each start to where the boundary template fits best, within ``width``."""
    if len(starts) == 0:
        return starts
    half = len(boundary) // 2
    score = _ncc(r, boundary)  # score[p]: window starting at p, i.e. a boundary at p + half
    refined = starts.copy()
    for i, s in enumerate(starts):
        lo = max(s - width, half)
        hi = min(s + width, len(score) - 1 + half)
        if lo > hi:
            continue
        refined[i] = lo + int(np.argmax(score[lo - half : hi - half + 1]))
    # keep starts strictly increasing
    keep = np.r_[True, np.diff(refined) > 0]
    return refined[keep]


class CycleAligner(Transform):
    """Align repeated cycles and measure each time's deviation from the normal cycle.

    :meth:`fit` cuts the cycles, stretches each to ``n_points`` positions, and
    learns the normal value (median) and spread (scaled MAD) at every position
    for every series. As a transform, each time's value becomes its distance
    from the normal value at the same cycle position, in units of the spread
    there. The output has one row per input time and one column per series.
    With a ``trigger``, the trigger column only marks the cycles, so its
    deviation is set to 0.

    Parameters
    ----------
    trigger : int or None
        Column of a control signal (such as a cycle-start or ON/OFF signal) whose
        rises mark cycle starts. ``None`` finds cycles from the waveform itself.
        Chatter on the trigger is ignored within the limits given in
        :func:`trigger_starts`; beyond them, pass ``min_off``. :meth:`fit`
        raises ``ValueError`` when the learned cycle is shorter than 4 samples.
    level : float or None
        Rise threshold for ``trigger`` (default: halfway between min and max).
    min_off : int or None
        With ``trigger`` only: a rise starts a cycle only after the trigger has
        stayed below ``level`` for at least this many samples (see
        :func:`trigger_starts`). Set it longer than the longest low stretch
        before a bounce (inside a pulse, after switching off, or between
        bounces), and no longer than the shortest low stretch just before a
        cycle start, after its last bounce; pass ``level`` too
        when spikes could move the default one. ``None`` (default) instead
        ignores rises that come too soon
        after the previous one, with a gap learned in :meth:`fit`, which misses
        bounces late in the cycle or three or more per pulse.
    reference : int or None
        Column used to find cycles when there is no trigger. ``None`` picks the
        column with the strongest periodicity, which can be a fast ripple rather
        than the machine cycle; pass ``reference`` (or ``period``) when the data
        has several rhythms.
    period : int or None
        Typical cycle length in samples. ``None`` estimates it, and the
        estimate's autocorrelation must reach 0.3; noisier cycles raise
        ``ValueError`` and need ``period``.
    n_points : int
        Positions per aligned cycle (100 means 1 % steps).
    tolerance : float
        How far, as a fraction of the period, a cycle may be longer or shorter
        than the period learned in :meth:`fit`. Cycles that slow down further
        than that are not followed; refit or pass a new ``period``.
    min_spread : float
        Lower bound on a position's spread, as a fraction of the series' median
        spread over positions, so near-constant stretches (idle) do not turn
        tiny noise into huge deviations.
    """

    def __init__(
        self,
        trigger: int | None = None,
        level: float | None = None,
        reference: int | None = None,
        period: int | None = None,
        n_points: int = 100,
        tolerance: float = 0.2,
        min_spread: float = 0.1,
        min_off: int | None = None,
    ):
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        if min_off is not None and trigger is None:
            raise ValueError("min_off applies to trigger rises; pass trigger too")
        if min_off is not None and (isinstance(min_off, bool) or not min_off >= 1):
            raise ValueError(f"min_off must be a number of samples >= 1, got {min_off!r}")
        if not 0 < tolerance < 1:
            raise ValueError(f"tolerance must be between 0 and 1, got {tolerance}")
        self.trigger = trigger
        self.level = level
        self.reference = reference
        self.period = period
        self.n_points = n_points
        self.tolerance = tolerance
        self.min_spread = min_spread
        self.min_off = min_off

    # ------------------------------------------------------------------ fitting

    def fit(self, X: ArrayLike) -> CycleAligner:
        X = as_bundle(X)
        if self.trigger is not None:
            self.reference_ = int(self.trigger)
            self.level_ = (
                self.level
                if self.level is not None
                else float((X[:, self.reference_].min() + X[:, self.reference_].max()) / 2)
            )
            if self.min_off is None:
                rises = trigger_starts(X[:, self.reference_], self.level_, min_gap=0)
                self.min_gap_ = cycle_gap(rises)
            else:
                self.min_gap_ = 0.0  # each rise is judged by how long the trigger was low
            starts = self._trigger_starts(X[:, self.reference_])
            self.templates_ = None
        else:
            self.reference_ = self._pick_reference(X)
            starts, self.templates_ = _learn_cycles(
                X[:, self.reference_], self.period, self.tolerance, MIN_STRENGTH
            )
        if len(starts) < 4:
            raise ValueError(f"found {max(len(starts) - 1, 0)} complete cycles; need at least 3")
        self.cycle_length_ = float(np.median(np.diff(starts)))
        if self.cycle_length_ < MIN_CYCLE:
            raise ValueError(
                f"trigger cycles of {self.cycle_length_:g} samples are too short; "
                "the trigger rises every few samples (chatter?)"
            )
        values = _resample(X, starts[:-1], starts[1:], self.n_points)
        self.normal_, self.spread_ = self._band(values)
        self.n_series_ = X.shape[1]
        return self

    def _trigger_starts(self, ref: NDArray[np.float64]) -> NDArray[np.intp]:
        return trigger_starts(ref, self.level_, self.min_gap_, min_off=self.min_off)

    def _pick_reference(self, X: NDArray[np.float64]) -> int:
        if self.reference is not None:
            return int(self.reference)
        strengths = [periodicity(X[:, j])[1] for j in range(X.shape[1])]
        return int(np.argmax(strengths))

    def _band(self, values: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        normal = np.median(values, axis=0)  # (n_points, S)
        spread = MAD_TO_STD * np.median(np.abs(values - normal), axis=0)
        typical = np.median(spread, axis=0)  # per series
        overall = values.reshape(-1, values.shape[2]).std(axis=0)
        floor = np.where(typical > 0, self.min_spread * typical, self.min_spread * overall)
        spread = np.maximum(spread, floor)
        return normal, np.where(spread > 0, spread, 1.0)

    # ---------------------------------------------------------------- the cycles

    def cycle_starts(self, X: ArrayLike) -> NDArray[np.intp]:
        """Start time of every cycle found in ``X`` (the last one may be incomplete)."""
        self._check_fitted()
        X = as_bundle(X)
        if X.shape[1] != self.n_series_:
            raise ValueError(f"fitted on {self.n_series_} series, got {X.shape[1]}")
        ref = X[:, self.reference_]
        if self.templates_ is None:
            return self._trigger_starts(ref)
        return self.templates_.locate(ref)

    def cycles(self, X: ArrayLike) -> Cycles:
        """The complete cycles of ``X``, each stretched to ``n_points`` positions."""
        X = as_bundle(X)
        starts = self.cycle_starts(X)
        if len(starts) < 2:
            return Cycles(starts[:0], starts[:0], np.empty((0, self.n_points, X.shape[1])))
        values = _resample(X, starts[:-1], starts[1:], self.n_points)
        return Cycles(starts[:-1], starts[1:], values)

    def deviation(self, X: ArrayLike) -> Cycles:
        """Like :meth:`cycles`, with each value replaced by its deviation from normal.

        The deviation is ``(value - normal) / spread`` at the same position, so
        ``abs(...).argmax()`` over a cycle tells at what % of the cycle, and by
        how many spreads, it departed most.
        """
        c = self.cycles(X)
        return Cycles(
            c.starts, c.ends, self._trigger_to_zero((c.values - self.normal_) / self.spread_)
        )

    def locate(self, t: ArrayLike, X: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Cycle number and position (0 to 1) of input time(s) ``t`` in ``X``.

        Times before the first detected start get cycle -1; their position is
        extrapolated with the typical cycle length, as is the position after the
        last start.
        """
        starts = self.cycle_starts(X)
        if len(starts) == 0:
            raise ValueError("no cycle found in X")
        return _phase(np.atleast_1d(np.asarray(t)), starts, self.cycle_length_)

    # ------------------------------------------------------------- as Transform

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        self._check_fitted()
        starts = self.cycle_starts(X)
        if len(starts) == 0:
            raise ValueError("no cycle found in X")
        _, phase = _phase(np.arange(X.shape[0]), starts, self.cycle_length_)
        pos = phase * self.n_points
        grid = np.arange(self.n_points + 1)
        out = np.empty_like(X)
        for s in range(X.shape[1]):
            normal = np.interp(pos, grid, np.r_[self.normal_[:, s], self.normal_[0, s]])
            spread = np.interp(pos, grid, np.r_[self.spread_[:, s], self.spread_[0, s]])
            out[:, s] = (X[:, s] - normal) / spread
        return self._trigger_to_zero(out)

    def _trigger_to_zero(self, deviation: NDArray[np.float64]) -> NDArray[np.float64]:
        """The trigger defines the alignment; its jittering edges are not a deviation."""
        if self.templates_ is None:
            deviation[..., self.reference_] = 0.0
        return deviation

    def reach(self) -> tuple[int, int]:
        # a change anywhere in a cycle can move the start found for it, since a
        # whole-cycle template is matched there; a moved start shifts the phase
        # of the cycle after it, and of the one before it (each time's phase
        # uses the next start), and tracking can carry it a cycle further back.
        # Measured: up to 1.9 cycles before and 1.3 after. Triggers do not move.
        templates = getattr(self, "templates_", None)
        if templates is not None:
            cycle = math.ceil((1 + self.tolerance) * max(self.cycle_length_, templates.period))
            return (2 * cycle, cycle + templates.half)
        if self.trigger is None and self.period is not None:
            cycle = math.ceil((1 + self.tolerance) * self.period)
            return (2 * cycle, cycle + max(2, self.period // 4))
        return (0, 0)

    def _check_fitted(self) -> None:
        if not hasattr(self, "normal_"):
            raise RuntimeError("call fit() first")


def _track(
    r: NDArray[np.float64], template: NDArray[np.float64], period: int, tolerance: float
) -> NDArray[np.intp]:
    """Starts of successive template matches, each searched near the previous + period."""
    score = _ncc(r, template)
    if len(score) == 0:
        return np.empty(0, dtype=np.intp)
    w = max(1, round(tolerance * period))
    s = int(np.argmax(score[: min(period, len(score))]))
    starts = [s]
    while True:
        lo = s + period - w
        hi = s + period + w + 1
        if hi > len(score):
            # a search range cut by the data end would push a later start onto
            # its last sample; the boundary template places that start instead
            break
        s = lo + int(np.argmax(score[lo:hi]))
        starts.append(s)
    return np.asarray(starts, dtype=np.intp)


def _ncc(r: NDArray[np.float64], template: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalised cross-correlation of ``template`` with every slice of ``r``."""
    m = len(template)
    if len(r) < m:
        return np.empty(0)
    t = template - template.mean()
    num = correlate(r, t, mode="valid")
    cs = np.cumsum(np.r_[0.0, r])
    cs2 = np.cumsum(np.r_[0.0, r * r])
    total = cs[m:] - cs[:-m]
    local_ss = np.maximum(cs2[m:] - cs2[:-m] - total**2 / m, 0.0)
    den = np.sqrt(local_ss) * np.linalg.norm(t)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, 0.0)


def _resample(
    X: NDArray[np.float64],
    starts: NDArray[np.intp],
    ends: NDArray[np.intp],
    n_points: int,
) -> NDArray[np.float64]:
    """Stretch each cycle [start, end) to ``n_points`` positions -> (n_cycles, n_points, S)."""
    frac = np.arange(n_points) / n_points
    where = starts[:, None] + frac[None, :] * (ends - starts)[:, None]  # (C, n_points)
    t = np.arange(X.shape[0])
    out = np.empty((len(starts), n_points, X.shape[1]))
    for s in range(X.shape[1]):
        out[:, :, s] = np.interp(where, t, X[:, s])
    return out


def _phase(
    t: NDArray[np.intp], starts: NDArray[np.intp], typical_length: float
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Cycle index (-1 before the first start) and position in [0, 1) for each time."""
    k = np.searchsorted(starts, t, side="right") - 1
    length = np.full(len(t), float(typical_length))
    inside = (k >= 0) & (k < len(starts) - 1)
    length[inside] = np.diff(starts)[k[inside]]
    anchor = starts[np.clip(k, 0, len(starts) - 1)]
    phase = ((t - anchor) / length) % 1.0
    return k, phase
