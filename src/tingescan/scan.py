"""Which sensors stopped being usual, since when, and how: :func:`scan`.

The first records of a machine are learned as *usual*. Every later record of
every sensor is compared with them from several angles (how much it varies, how
peaky it is, which frequencies carry the energy, how it relates to the other
sensors, ...). The result, a :class:`Scan`, is a table and four figures: every
signal and where it changed, one signal and every angle on it, usual against now, and
now against pieces of usual that are forgotten and seen as new.

No labels and no thresholds are needed. The rules that turn distances into
"usual", "changed" and "since" live in :mod:`tingescan._rules`.
"""

from __future__ import annotations

import copy
import itertools
import operator
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from tingescan import _rules
from tingescan._angles import (
    ANGLES,
    SPECTRUM_SAMPLES,
    OwnAngle,
    OwnParts,
    Values,
    describe_all,
    flat_spread,
    own_parts,
    split_records,
)
from tingescan._moves import STRETCH, missed_moves
from tingescan._relation import FOLDS, Relation, covered, relate
from tingescan._scaling import MAD_TO_STD
from tingescan._windows import FLAT_RTOL, check_window, window_end_times
from tingescan.base import Transform, as_bundle
from tingescan.defaults import default_window
from tingescan.pipeline import _series_names

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.figure import Figure

MIN_USUAL = 10  # records needed to learn what is usual
MAX_SMOOTH = 18  # records in the running median, at most
OFF_SHARE = 0.05  # warn when most sensors stand still in more of the usual records than this
RELATION_RIDGE = 1e-2
FEW_RETURNS = 20  # warn when slow sensors crossed their usual middle less often than this
MAX_PAUSE = 3.0  # rows further apart than this many usual steps do not follow each other
MIN_MOVES = 6  # samples in a record, for the angle moves
REPLAYS = (10, 5, 3, 2)  # pieces of usual to forget one at a time; the most that are long enough
PIECES = 8  # parts of a record whose lowest and highest samples are kept for the figures
_ALONE = ("relation", "moves")  # angles that count on their own in a table of slow signals

_OUT_OF_STEP = "no longer follows the others"
_DIRECTIONS = {
    "level": ("lower", "higher"),
    "spread": ("calmer", "wilder"),
    "trend": ("falling", "rising"),
    "skew": ("leans down", "leans up"),
    "spikes": ("fewer peaks", "more peaks"),
    "smoothness": ("rougher", "smoother"),
    "relation": ("below what others predict", "above what others predict"),
    "moves": ("as expected", "for no known reason"),
}


@dataclass(frozen=True)
class SensorChange:
    """One sensor in :meth:`Scan.sensors`."""

    sensor: str
    distance: float
    """How far out it is now, on its farthest angle: 1 is the edge of usual."""
    size: float
    """Size of the change now, next to typical variation: see :attr:`Scan.size`."""
    began: Any
    """When the lasting change it is in began in the signal, or None. It may have calmed since."""
    ago: float | None
    """How long before the last record that was, in :attr:`Scan.unit`."""
    angle: str
    """The angle that changed most: now, or when the change began if it has calmed since."""
    how: str
    """What changed on that angle, in words."""
    changed: bool
    """Whether the sensor is listed as changed: its change lasted, or it is unusual right now."""
    earlier: int = 0
    """How many lasting changes came and went before that one, or before now if there is none."""


@dataclass(frozen=True)
class AngleChange:
    """The latest lasting change of one sensor on one angle, in :meth:`Scan.changes`."""

    sensor: str
    angle: str
    began: Any
    ago: float
    distance: float
    """Distance from usual now; 1 is the edge of usual."""
    how: str
    earlier: int = 0
    """How many lasting changes came and went before this one."""


class _Samples(NamedTuple):
    """The samples behind a scan of slow signals."""

    x: NDArray[np.float64]
    ends: NDArray[np.intp]
    """The last sample of every record."""
    starts: NDArray[np.bool_] | None
    """The samples that do not follow the one before them; None if moves were not looked at."""


class _Signal(NamedTuple):
    """The signals themselves, for the figures: the lowest and highest value in short stretches."""

    low: NDArray[Any]
    """``(n_stretches, n_sensors)``."""
    high: NDArray[Any]
    time: NDArray[Any] | None
    """The time of every row of a long table; None when every record has equally many stretches."""


@dataclass(eq=False, repr=False)
class Scan:
    """What :func:`scan` found. Print it for a table; call :meth:`plot` for figures."""

    names: list[str]
    time: NDArray[Any]
    """Time of every record, without those in :attr:`left_out`."""
    unit: str
    """Unit of durations: the unit of numeric times, or days, hours... for dates."""
    n_usual: int
    """How many of the first records were learned as usual."""
    hold: int
    """How many records a change must last to count."""
    angles: list[str]
    distance: NDArray[np.float64]
    """Distance from usual, ``(n_records, n_sensors, n_angles)``. 1 is the edge of usual."""
    features: Values = field(repr=False)
    """The smoothed description behind it, ``{angle: (n_records, n_sensors, n_parts)}``.

    ``spread``, ``spikes``, ``spectrum`` and ``rhythm`` are natural logs, and so is
    ``relation`` for slow signals: the size of what the other sensors fail to predict. So is
    ``moves``: the size of the moves that neither the past nor the others predict. The parts of
    a transform of yours are the means of its columns, then the logs of their spreads.
    """
    frequencies: Values = field(repr=False)
    """The frequency of every part of ``spectrum`` and ``rhythm``."""
    left_out: NDArray[Any] = field(repr=False)
    """Time of the records left out because most sensors stood still, as when a machine is off.

    Without those of ``earlier_runs``, which are left out in the same way.
    """
    first_moved: dict[str, Any] = field(repr=False)
    """Sensors that stood still in all usual records of slow signals, and when they first moved.

    Settings, switches and alarms, for example. How rare such a move is cannot be learned from
    records in which there was none, so these sensors are never listed as changed. Changes that
    begin right after such a move may be the machine's answer to it.
    """
    _shift: NDArray[np.float64] = field(repr=False)  # size of the change in the angle's own units
    _usual_size: NDArray[np.float64] = field(repr=False)  # (n_sensors, n_angles), what divides it
    # {angle: (n_records, n_sensors)} in usual spreads; the user's angles have a last axis of parts
    _signed: Values = field(repr=False)
    _peak: dict[str, NDArray[np.intp]] = field(repr=False)  # {angle: the part that rose most}
    _own: dict[str, OwnParts] = field(repr=False)  # the user's angles
    _settings: dict[str, Any] = field(repr=False)  # what scans must share to be comparable
    # what the others predict, sample by sample; None for one sensor and for fast signals
    _related: Relation | None = field(repr=False)
    _never_moved: NDArray[np.bool_] = field(repr=False)  # sensors that stood still while usual
    _constant: NDArray[np.bool_] = field(repr=False)  # the same, of fast signals too
    _runs: NDArray[np.intp] = field(repr=False)  # the first record of every run but the first
    _samples: _Samples | None = field(repr=False)  # of slow signals, to learn from fewer of them
    _signal: _Signal = field(repr=False)
    n_earlier: int = 0
    """How many of the first :attr:`n_usual` records are from the ``earlier_runs``."""

    # ------------------------------------------------------------------ sizes

    @cached_property
    def size(self) -> NDArray[np.float64]:
        """How unusual every sensor is at every record, ``(n_records, n_sensors)``.

        In times the usual size: 1 is usual. A size is the mean, on a log scale,
        of the two most changed angles, and each counts up to 64: a change seen
        from one angle only reaches 8 at most.
        Sizes share one scale, so sensors can be compared: each angle's change
        is divided by what is typical for it while usual, over all sensors, or
        by more for a sensor that was already restless then.

        In a table of slow signals, a sensor is judged by whether it still follows the
        others and moves for a known reason: ``relation`` and ``moves`` each count on their
        own, up to 64, and angles of your own count too. The other angles are shown, and tell
        what changed, but count only for a sensor that the others never predicted, or more
        than 8 times as far out as the edge of usual (:attr:`distance`), and then by the
        share of the sensor's variation that the others leave unexplained. A modest
        change that sensors share, such as a new load, does not count. That also hides a
        change that a few sensors on one part make together: look at :attr:`distance` for
        it. A sensor in :attr:`first_moved` has size 1.

        Which sensors left the others is decided from all records. So sizes of earlier
        records can differ from what a scan at that time showed, and a mark can go when
        the sensor that revealed it changes too.
        """
        ratio = np.where(self._counted, self._ratio(slice(None)), 1.0)
        ratio[:, self._never_moved] = 1.0
        if self._related is None:
            return _rules.sensor_size(ratio)
        by_itself = np.array([k in _ALONE for k in self.angles])
        size = _rules.sensor_size(ratio[..., ~by_itself])
        for a in np.flatnonzero(by_itself):
            size = np.maximum(size, _rules.sensor_size(ratio[..., [a]]))
        return size

    def _ratio(self, at: slice) -> NDArray[np.float64]:
        """The change on every angle over the usual size, ``(n_records, n_sensors, n_angles)``."""
        ratio = self._shift[at] / self._usual_size
        if self._related is not None:
            for a, k in enumerate(self.angles):
                if k not in _ALONE and k not in self._own:
                    ratio[..., a] **= self._related.alone
        return ratio

    @cached_property
    def _counted(self) -> NDArray[np.bool_]:
        """Where an angle counts for a sensor's size, ``(n_records, n_sensors, n_angles)``."""
        far = self._telling & (self.distance > _rules.FAR_BEYOND)
        return self._ranked | far if self._related is not None else self._ranked[None]

    @cached_property
    def _ranked(self) -> NDArray[np.bool_]:
        """Angles that count for a sensor's size however small, ``(n_sensors, n_angles)``.

        For slow signals that is only what the other sensors fail to predict: the shape of
        a single record changes with every change of operation. A sensor that they never
        predicted is judged from all angles.
        """
        counts = np.broadcast_to(self._telling, (len(self.names), len(self.angles)))
        if self._related is None:
            return counts
        always = np.array([k in _ALONE or k in self._own for k in self.angles])
        return counts & (always | (self._related.alone >= _rules.UNPREDICTED)[:, None])

    @cached_property
    def _telling(self) -> NDArray[np.bool_]:
        """Angles that can name what changed.

        For fast signals (records long enough for a spectrum) the average value
        and the relation to other sensors are shown but not counted: the level
        of a vibration sensor is its electronics, and one fault moves the
        relations of its healthy neighbours too.
        """
        return np.array([not (self._fast and k in ("level", "relation")) for k in self.angles])

    @property
    def _fast(self) -> bool:
        return "spectrum" in self.angles

    # ------------------------------------------------------------------ onsets

    @cached_property
    def _outside(self) -> NDArray[np.bool_]:
        """Whether an angle that counts is beyond the edge of usual, ``(n_records, n_sensors)``."""
        beyond = np.asarray(((self.distance > 1.0) & self._counted).any(axis=-1))
        beyond[:, self._never_moved] = False
        return beyond

    @cached_property
    def _farthest(self) -> NDArray[np.float64]:
        """Distance on the farthest angle that can name a change, ``(n_records, n_sensors)``.

        What the figures and the table show, whether it counts as a change or not.
        """
        far = self.distance[..., self._telling].max(axis=-1)
        far[:, self._never_moved] = 0.0
        return np.asarray(far)

    @cached_property
    def _lasting(self) -> list[tuple[list[int], bool]]:
        """For every sensor, the first record of each lasting change, and whether the last is over.

        A large change that no angle shows beyond the edge of usual is one that was
        there at times while usual.
        """
        on = self._outside & (self.size >= _rules.BEGIN_TIMES)
        usual = self.size < _rules.USUAL_SIZE
        return [
            _rules.beginnings(on[:, j], usual[:, j], self.n_usual, self.hold)
            for j in range(len(self.names))
        ]

    _FIRST_MOVE: ClassVar[str] = "never moved while usual, not judged"

    @property
    def _began(self) -> list[int | None]:
        """For every sensor, the first record of the lasting change it is in, or None."""
        return [b[-1] if b and not over else None for b, over in self._lasting]

    @property
    def _beginnings(self) -> list[list[int]]:
        return [b for b, _ in self._lasting]

    def _earlier(self, j: int) -> int:
        """How many lasting changes of sensor ``j`` are over."""
        begun, over = self._lasting[j]
        return len(begun) - (not over) if begun else 0

    def _angle_beginnings(self, j: int, a: int) -> list[int]:
        on = self.distance[:, j, a] > 1.0
        return _rules.beginnings(on, ~on, self.n_usual, self.hold)[0]

    @cached_property
    def _first_out(self) -> dict[int, int]:
        """The record in which the change of every sensor in one first showed.

        For a change that counts by itself, that is when the first of the angles that count
        passed its edge: before :attr:`_began`, which takes a size of 3x. Any other sensor of a
        table changed with those if it left its own usual since the first of them did, stayed out
        for most of the time and is out now: what is no proof alone is part of the change then.
        One that was out already has to be farther out than in the :attr:`hold` records before.
        """
        out = {j: self._out_before(j, i) for j, i in enumerate(self._began) if i is not None}
        if self._related is None or not out:
            return out
        since = min(out.values())
        before = self._farthest[max(since - self.hold, self.n_usual) : since]
        edge = np.maximum(before.max(axis=0, initial=1.0), 1.0)
        beyond = self._farthest[since:] > edge
        share = beyond[::-1].cumsum(axis=0)[::-1] / np.arange(len(beyond), 0, -1)[:, None]
        for j in range(len(self.names)):
            if j not in out and self._now(j) > edge[j]:
                left = np.flatnonzero(beyond[:, j] & (share[:, j] >= 0.5))
                if len(left):
                    out[j] = since + int(left[0])
        return out

    def _out_before(self, j: int, began: int) -> int:
        """When the first of the angles that count left usual, for a change that counts since."""
        counted = np.broadcast_to(self._counted, self.distance.shape)[:, j]
        first = [began]
        for a in np.flatnonzero(counted[began : began + self.hold].mean(axis=0) >= 0.5):
            before = [i for i in self._angle_beginnings(j, int(a)) if i <= began]
            if before and (self.distance[before[-1] : began + 1, j, a] > 1.0).mean() >= 0.8:
                first.append(before[-1])
        return min(first)

    @property
    def _all_out(self) -> list[list[int]]:
        """For every sensor, when each of its changes first showed, those that are over too."""
        out = [[self._out_before(j, i) for i in begun] for j, begun in enumerate(self._beginnings)]
        for j, i in self._first_out.items():
            if self._began[j] is None:
                out[j].append(i)
        return out

    @cached_property
    def _drawn(self) -> NDArray[np.float64]:
        """:attr:`_farthest` where a sensor stayed out for long, else 0: the colour of the signals.

        Long is what counts as lasting anywhere else: most of the next :attr:`hold` records.
        """
        beyond, out = self._farthest > 1.0, np.zeros_like(self._farthest)
        for j in range(len(self.names)):
            keep = _rules.within_lasting(beyond[:, j], self.hold)
            if j in self._first_out:
                keep[self._first_out[j] :] = True
            out[keep, j] = self._farthest[keep, j]
        return out

    @cached_property
    def _alone(self) -> list[int]:
        """The sensors whose change counts by itself, first to change first."""
        n = len(self.time)
        alone = _rules.changed(self.size[-1], self._outside[-1], self._began, n)
        return sorted(alone, key=lambda j: self._first_out.get(j, n))

    @cached_property
    def _beside(self) -> list[int]:
        """The sensors that left usual with those of :attr:`_alone`, the first first."""
        first = self._first_out
        return sorted((j for j in first if j not in self._alone), key=lambda j: first[j])

    @property
    def _listed(self) -> list[int]:
        return [*self._alone, *self._beside]

    @property
    def changed(self) -> list[str]:
        """Names of the sensors that changed, in the order of their latest beginnings.

        A sensor whose change lasted stays here while its last records are calmer, until it
        has been back to usual for :attr:`hold` records; :attr:`SensorChange.distance` tells how
        far out it is now, and :attr:`SensorChange.earlier` counts the changes that are over.

        In a table of slow signals, those that left their own usual together with a sensor whose
        change counts by itself (:attr:`size`), and are still out, come after it.
        """
        return [self.names[j] for j in self._listed]

    # ------------------------------------------------------------------ words

    def _shown_in(self, began: int | None, still: bool) -> slice:
        """The records that show a change: the latest, or its first ones if it has calmed since."""
        n = len(self.time)
        if still or began is None:
            return slice(max(n - max(self.hold // 4, 1), began or 0, self.n_earlier), n)
        return slice(began, min(began + self.hold, n))

    def _how(self, j: int, angle: str, at: slice) -> str:
        """What sensor ``j`` does differently on ``angle`` in the records ``at``."""
        if angle in self._peak:
            f = self._peak_name(angle, self._risen(j, angle, at))
            return f"{'more around' if angle == 'spectrum' else 'pulsing at'} {f}"
        if angle in self._own:
            return self._own_how(j, angle, *self._own_moved(j, angle, at))
        if angle == "relation" and self._related is not None:
            lean = float(np.median(self._related.lean[at, j]))
            if abs(lean) < 0.5:
                return _OUT_OF_STEP
            return _DIRECTIONS[angle][lean > 0]
        up = bool(np.median(self._signed[angle][at, j]) > 0)
        return _DIRECTIONS[angle][up]

    def _own_moved(self, j: int, angle: str, at: slice) -> tuple[int, bool]:
        """The part of the user's ``angle`` that moved most in the records ``at``; whether up."""
        moved = np.median(self._signed[angle][at, j], axis=0)
        part = int(np.abs(moved).argmax())
        return part, bool(moved[part] > 0)

    def _own_how(self, j: int, angle: str, part: int, up: bool) -> str:
        return f"{self._own[angle].labels[j][part]} {'higher' if up else 'lower'}".strip()

    def _story(self, j: int, angle: str, began: int | None, still: bool) -> str:
        """:meth:`_how` for a change that ``began`` then; says so if it has turned round since."""
        how = self._how(j, angle, self._shown_in(began, still))
        if began is None or not still:
            return how
        first = self._shown_in(began, False)
        if angle in self._own and len(self._own[angle].logs) > 1:
            return how  # which of many parts moved most is often chance
        if angle in self._peak and not self._moved(j, angle, first, self._shown_in(began, still)):
            return how
        out = np.median(self.distance[first, j, self.angles.index(angle)]) > 1.0
        before = self._how(j, angle, first)
        if _OUT_OF_STEP in (before, how):  # to neither side is no turn
            return how
        return f"{before}, now {how}" if out and before != how else how

    def _moved(self, j: int, angle: str, first: slice, last: slice) -> bool:
        """Whether the peak of ``first`` has faded by ``last`` and another has come up.

        When many frequencies rise about equally, which one rose the most is chance.
        """
        a, b = self._risen(j, angle, first), self._risen(j, angle, last)
        if abs(a - b) <= (1 if angle == "spectrum" else 3):  # neighbours are the same peak
            return False
        v = self.features[angle][:, j]
        usual = np.median(v[: self.n_usual], axis=0)
        then, now = np.median(v[first], axis=0) - usual, np.median(v[last], axis=0) - usual
        return bool(now[a] <= then[a] / 2 and then[b] <= now[b] / 2)

    def _risen(self, j: int, angle: str, at: slice) -> int:
        """The frequency (its index) that rose the most in the records ``at``."""
        part = int(np.bincount(self._peak[angle][at, j]).argmax())
        if angle == "spectrum":
            return part
        # the steadiest neighbour of a pulse can stand out more than the pulse itself
        near = slice(max(part - 3, 0), part + 4)
        v = self.features[angle][:, j, near]
        rise = np.median(v[at], axis=0) - np.median(v[: self.n_usual], axis=0)
        return int(near.start + rise.argmax())

    def _peak_now(self, j: int, angle: str) -> tuple[int, float]:
        """The frequency (its index) that rose the most lately, and now over usual."""
        part = self._risen(j, angle, self._shown_in(None, True))
        v = self.features[angle][:, j, part]
        latest = v[self._shown_in(None, True)]
        return part, float(np.exp(np.median(latest) - np.median(v[: self.n_usual])))

    def _peak_name(self, angle: str, part: int) -> str:
        f = float(self.frequencies[angle][part])
        # a band of the spectrum is about 30% wide, so two digits say all there is to know
        return self._freq(float(f"{f:.2g}") if angle == "spectrum" else f)

    def _freq(self, f: float) -> str:
        if self._settings["fs"] is None:
            return f"{f:.3g} cycles/sample"
        return f"{f:,.0f} Hz" if f >= 100 else f"{f:.3g} Hz"

    def _most_changed(self, j: int, at: slice) -> int:
        """Index of the angle on which sensor ``j`` was farthest out in the records ``at``."""
        far = np.where(self._telling, np.median(self.distance[at, j], axis=0), -1.0)
        if self._related is not None:
            # to miss the others' prediction says little of a sensor they never predicted
            far[self.angles.index("relation")] **= 1.0 - self._related.alone[j]
        if "moves" in self.angles:  # any other angle says more about what changed
            a = self.angles.index("moves")
            if np.delete(far, a).max() > 1.0:
                far[a] = -1.0
        return int(far.argmax())

    def _what(self, j: int) -> tuple[str, str]:
        """The angle on which sensor ``j`` changed most, and how."""
        began, still = self._first_out.get(j), bool(self._now(j) > 1.0)
        if self._began[j] is not None:  # a stray angle is not the change that calmed
            still = bool(self.size[-1, j] >= _rules.BEGIN_TIMES)
        angle = self.angles[self._most_changed(j, self._shown_in(began, still))]
        return angle, self._story(j, angle, began, still)

    def _now(self, j: int) -> float:
        return float(np.median(self._farthest[self._shown_in(None, True), j]))

    @cached_property
    def _read_at(self) -> NDArray[Any]:
        """The middle of what the distances of every record were read from, in time.

        A running median looks back over ``smooth`` records, and a record of a long table over
        ``window`` rows. A change in the signal takes half of that to show, but none that shows
        after a pause or a standstill for the first time is dated before it.
        """
        n, step = self.n_earlier, self._settings["step"]
        out = self.time[np.maximum(np.arange(len(self.time)) - self._settings["smooth"] // 2, n)]
        # what was left out, as in a standstill, is a pause between the records
        starts = [self.time[n:][_after_a_pause(self.time[n:])]]
        if step is not None:
            steps = np.diff(self.time[n:])
            steps = steps[steps > np.zeros(1, steps.dtype)]
            per = np.sort(steps)[len(steps) // 2] if len(steps) else np.zeros(1, steps.dtype)[0]
            long = self._settings["window"] / step  # a record, in intervals between two
            out = out - (per * (long / 2)).astype(steps.dtype)
            starts = [starts[0] - (per * long).astype(steps.dtype)]
            if self._signal.time is not None:
                starts.append(self._signal.time[_after_a_pause(self._signal.time)])
        resumed = np.sort(np.concatenate(starts))
        last = np.searchsorted(resumed, self.time, side="right") - 1
        known = last >= 0
        out[known] = np.maximum(out[known], resumed[last[known]])
        return np.asarray(out)

    def _when(self, i: int) -> Any:
        """The time in the signal of what record ``i`` was the first to show."""
        start = self.time[max(self.n_usual, self.n_earlier)]
        return min(max(self._read_at[i], start), self.time[i])

    def _before_last(self, t: Any) -> float:
        """How long before the last record the time ``t`` is, in :attr:`unit`."""
        delta = self.time[-1] - t
        if self.time.dtype.kind == "M":
            delta = delta / np.timedelta64(1, _UNITS[self.unit])
        return abs(float(delta))

    def _ago(self, t: Any) -> str:
        return f"{_duration(self._before_last(t), self.unit)} ago"

    # ------------------------------------------------------------------ results

    def sensors(self) -> list[SensorChange]:
        """Every sensor, the changed ones first, in the order they changed.

        Then come those in :attr:`first_moved`, also in order, then the rest, those out of
        usual first.
        """
        order = self._order
        out = []
        for j in order:
            began = self._when(self._first_out[j]) if j in self._first_out else None
            angle, how = self._what(j)
            out.append(
                SensorChange(
                    sensor=self.names[j],
                    distance=self._now(j),
                    size=float(self.size[-1, j]),
                    began=began,
                    ago=None if began is None else self._before_last(began),
                    angle=angle,
                    how=how,
                    changed=j in self._listed,
                    earlier=self._earlier(j),
                )
            )
        return out

    def changes(self) -> list[AngleChange]:
        """The latest lasting change of every sensor and angle, the most distant now first.

        These are distances from each sensor's own usual, not judged by :attr:`size`: a
        shared load change is here, and so are the sensors in :attr:`first_moved`.
        """
        out = []
        for j, name in enumerate(self.names):
            for a, angle in enumerate(self.angles):
                begun = self._angle_beginnings(j, a)
                if not begun:
                    continue
                i, began = begun[-1], self._when(begun[-1])
                now = float(np.median(self.distance[self._shown_in(None, True), j, a]))
                how = self._story(j, angle, i, now > 1.0)
                ago = self._before_last(began)
                out.append(AngleChange(name, angle, began, ago, now, how, len(begun) - 1))
        return sorted(out, key=lambda c: -c.distance)

    def to_frame(self, by: str = "sensor") -> pd.DataFrame:
        """:meth:`sensors` (``by="sensor"``) or :meth:`changes` (``by="angle"``) as a DataFrame.

        Needs pandas, which TINGE does not install.
        """
        if by not in ("sensor", "angle"):
            raise ValueError(f"by must be 'sensor' or 'angle', got {by!r}")
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError("to_frame needs pandas: pip install pandas") from e
        kind = SensorChange if by == "sensor" else AngleChange
        rows = self.sensors() if by == "sensor" else self.changes()
        columns = list(kind.__dataclass_fields__)
        return pd.DataFrame([[getattr(r, c) for c in columns] for r in rows], columns=columns)

    def table(self, top: int | None = 12) -> str:
        """The first ``top`` rows of :meth:`sensors` as text (``None`` for all)."""
        rows = [("sensor", "now", "began", "what changed")]
        sensors = self.sensors()
        for s in sensors[:top]:
            began = "-" if s.ago is None else f"{_duration(s.ago, self.unit)} ago"
            began += f" ({_nth(s.earlier + 1)})" if s.earlier else ""
            what = f"{s.angle}: {s.how}" if s.changed else "-"
            now, j = _times(s.distance), self.names.index(s.sensor)
            if j in self._first_moves:
                now, began = "-", self._ago(self.time[self._first_moves[j]])
                what = self._FIRST_MOVE
            elif not s.changed and s.distance > 1.0:
                began, what = "-", f"{s.angle}: {s.how}, not counted"
            elif s.earlier and not s.changed:
                began, what = "-", f"back to usual, after {_changes(s.earlier)}"
            rows.append((s.sensor, now, began, what))
        w = [max(len(r[c]) for r in rows) for c in range(4)]
        lines = [f"{a:<{w[0]}}  {b:>{w[1]}}  {c:>{w[2]}}  {d}".rstrip() for a, b, c, d in rows]
        if len(rows) <= len(sensors):
            lines.append(f"... and {len(sensors) - len(rows) + 1} more")
        return "\n".join(lines)

    def __repr__(self) -> str:
        n_sensors, n_angles = len(self.names), len(self.angles)
        head = (
            f"Scan: {n_sensors} sensor{'s' * (n_sensors > 1)} x {n_angles} angles, "
            f"{len(self.time) - self.n_earlier:,} records ({self._learned_words()})"
        )
        if len(self.left_out):
            head += f"\n{self._left_out_words()}"
        names, beside = self.changed, [self.names[j] for j in self._beside]
        verdict = (
            f"{self._order_words()}: {', '.join(self.names[j] for j in self._alone)}"
            if names
            else "Everything looked usual before the last standstill."
            if self._stopped
            else f"Everything {'else ' * bool(self.first_moved)}looks usual now."
        )
        if beside:
            them = "it" if len(self._alone) == 1 else "them"
            verdict += f"\nLeft usual with {them}: {', '.join(beside)}"
        more = f"Figures: .plot(), .plot({(names or self.names)[0]!r})   All changes: .changes()"
        return f"{head}\n\n{self.table()}\n\n{verdict}\n{more}"

    def _learned_words(self) -> str:
        first = self.n_usual - self.n_earlier
        words = f"first {first:,} learned as usual"
        if not self.n_earlier:
            return words
        runs = f"{self.n_earlier:,} of earlier runs"
        return f"{words}, and {runs}" if first else f"learned as usual: {runs}"

    @property
    def _stopped(self) -> int:
        """How many records at the end were left out."""
        return int((self.left_out > self.time[-1]).sum())

    def _left_out_words(self) -> str:
        n = len(self.left_out)
        words = f"Left out: {n:,} record{'s' * (n > 1)} in or next to a standstill"
        if self._stopped:
            words += (
                f", {self._stopped:,} of them at the end. "
                '"Now" and "ago" mean the last record before those'
            )
        return words

    @cached_property
    def _order(self) -> list[int]:
        """All sensors: those listed, those that moved for the first time, the rest.

        The rest are those beyond their edge, the farthest first, and those within it by size.
        """
        now = np.array([max(self._now(j), 1.0) for j in range(len(self.names))])
        rest = [int(j) for j in np.lexsort([-self.size[-1], -now])]
        return list(dict.fromkeys([*self._listed, *self._first_moves, *rest]))

    @cached_property
    def _first_moves(self) -> dict[int, int]:
        """:attr:`first_moved` as ``{sensor: record}``, the earliest first."""
        at = {
            self.names.index(k): int(np.searchsorted(self.time, t))
            for k, t in self.first_moved.items()
        }
        return dict(sorted(at.items(), key=lambda q: q[1]))

    def _in_order(self) -> bool:
        """Whether the listed sensors are in the order in which they first changed."""
        return all(self._earlier(j) == 0 for j in self._listed)

    def _order_words(self) -> str:
        if self._in_order():
            return "Changed, first to change first"
        return "Changed, by when the latest change began"

    # ------------------------------------------------------------------ figures

    def plot(self, sensor: str | None = None, title: str | None = None) -> Figure:
        """The signals of all sensors, or of one ``sensor`` and every angle on it.

        A signal is grey while usual, and coloured by its distance from usual where it stays
        outside. A line marks where a change begins, as in the table. A change in the last sixth
        of the time is drawn again close up.

        Returns a matplotlib figure; ``.savefig("scan.png")`` writes it.
        """
        from tingescan import _figures

        if sensor is None:
            return _figures.overview(self, title)
        return _figures.sensor(self, self._index(sensor), title)

    def compare(self, sensor: str, angle: str, title: str | None = None) -> Figure:
        """What the change looks like: ``sensor`` on ``angle``, usual against the last records."""
        from tingescan import _figures

        self._check_angle(angle)
        return _figures.compare(self, self._index(sensor), angle, title)

    def replay(self, sensor: str, angle: str | None = None, title: str | None = None) -> Figure:
        """How rare the change is: ``sensor`` after usual against pieces of its usual, seen as new.

        One piece of the usual records at a time is forgotten, what is usual is learned
        from the rest, and the piece is measured as if it had just come in. A healthy
        machine strays past what is remembered then, too. The figure shows how far, next
        to how far the records after the usual ones stray. ``angle`` is the one that
        changed most unless you name another. Nothing here decides what counts as
        changed: that is up to :attr:`size` and :attr:`distance`.

        It needs enough usual records to forget some and still learn: in a long table, 16
        windows or more with the default ``step``, about 30 for ``moves``.
        ``relation`` and ``moves`` of slow signals are learned again for every piece, which can
        take several times as long as the scan.
        """
        from tingescan import _figures

        j = self._index(sensor)
        if angle is None:
            angle = self._what(j)[0]
        self._check_angle(angle)
        if self.n_usual == len(self.time):
            raise ValueError("nothing to replay: there are no records after the usual ones")
        if self._never_moved[j] or self._constant[j]:
            raise ValueError(f"{sensor!r} hardly moved while usual, so there is nothing to replay")
        return _figures.replay(self, j, angle, title)

    def _replayed(
        self, j: int, angle: str
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        """How far every forgotten piece of usual strays, and the records after usual.

        In times the farthest that the records still remembered do, which counts as at
        least the floor of the edge of usual. NaN where a run has just begun, but for no more
        than a quarter of it: the running median is over fewer records there, and less steady.
        """
        u, n = self.n_usual, len(self.time)
        smooth, window = self._settings["smooth"], self._settings["window"]
        step = self._settings["step"] or window
        # records that share samples with a piece, or a running median, remember it
        reach = window + 2 * (window // STRETCH) if angle == "moves" else window  # and its past
        near = smooth - 1 + -(-reach // step) - 1
        floor = _rules.EDGE_FLOOR_SPECTRUM if angle == "spectrum" else _rules.EDGE_FLOOR
        settled = np.ones(n, dtype=bool)
        bounds = [0, *self._runs.tolist(), n]
        for a, b in itertools.pairwise(bounds):
            settled[a : a + min(smooth - 1, (b - a) // 4)] = False
        among_records = angle == "relation" and self._related is None

        def strays(remembered: NDArray[np.intp], at: slice) -> NDArray[np.float64]:
            if among_records:
                v = _relation_unseen(self.features["spread"][..., 0], remembered)[:, [j], None]
            elif angle in _ALONE and at.stop <= u:
                v = self._missed_without(angle, remembered)[:, [j], None]
            else:
                v = self.features[angle][:, [j]]
            learned = v[remembered]
            centre, spread = _usual_range(learned, slice(None), len(learned))
            z = (v - centre) / spread
            if angle in _ALONE and self._related is not None:
                z = np.maximum(z, 0.0)
            q = _how_far(z, angle)[:, 0]
            far = q / max(q[remembered].max(), floor)
            return np.asarray(np.where(settled[: len(far)], far, np.nan)[at])

        # as long as what came after usual, if at least two such pieces fit in
        n_pieces = next(k for k in REPLAYS if u // k >= min(n - u, u // REPLAYS[-1]))
        edges = np.linspace(0, u, n_pieces + 1).astype(int)
        pieces = []
        for a, b in itertools.pairwise(edges.tolist()):
            rest = settled[:u].copy()
            rest[max(a - near, 0) : b + near] = False
            if rest.sum() < MIN_USUAL // 2:
                raise ValueError(
                    f"too few usual records ({u}) to forget a piece of them and learn from the "
                    "rest; raise usual"
                )
            pieces.append(strays(np.flatnonzero(rest), slice(a, b)))
        pieces = [p for p in pieces if np.isfinite(p).any()]
        return pieces, strays(np.flatnonzero(settled[:u]), slice(u, n))

    def _missed_without(self, angle: str, remembered: NDArray[np.intp]) -> NDArray[np.float64]:
        """``relation`` or ``moves`` of the usual records, learned from those ``remembered``."""
        assert self._samples is not None
        x, ends, starts = self._samples
        # what is learned comes first, and the rest of usual is judged as if it came later
        order = np.append(remembered, np.setdiff1d(np.arange(self.n_usual), remembered))
        window, m = self._settings["window"], len(remembered)
        related = relate(x, ends[order], window, m, self.hold)
        miss: NDArray[np.float64] | None = related.miss
        if angle == "moves":
            assert starts is not None
            miss = missed_moves(x, ends[order], window, m, self.hold, starts, related.blamed)
            if miss is None:
                raise ValueError(
                    "too few usual rows to forget a piece of them and learn moves from the rest; "
                    "raise usual"
                )
        out = np.empty_like(miss)
        out[order] = miss
        runs = self._runs[self._runs < self.n_usual]
        return _running_median(out, self._settings["smooth"], runs)

    def _expected(self, j: int) -> NDArray[np.float64] | None:
        """What the other sensors predict of sensor ``j``, for every row of a long table."""
        if self._related is None or self._samples is None or self._signal.time is None:
            return None
        if self._related.alone[j] >= _rules.UNPREDICTED or self._never_moved[j]:
            return None
        x, ends, _ = self._samples
        window = self._settings["window"]
        gap = relate(x, ends, window, self.n_usual, self.hold, gaps_of=j).gap
        assert gap is not None
        signal = self._signal.low[:, j]
        return np.asarray(signal - gap[len(gap) - len(signal) :])

    def _check_angle(self, angle: str) -> None:
        if angle not in self.angles:
            raise ValueError(f"unknown angle {angle!r}; this scan has {self.angles}")

    def _index(self, sensor: str) -> int:
        if sensor not in self.names:
            raise ValueError(f"unknown sensor {sensor!r}; this scan has {self.names}")
        return self.names.index(sensor)


def scan(
    X: ArrayLike | Iterable[ArrayLike],
    usual: float | int = 0.25,
    *,
    names: Sequence[str] | None = None,
    time: ArrayLike | None = None,
    unit: str | None = None,
    fs: float | None = None,
    window: int | None = None,
    step: int | None = None,
    smooth: int | None = None,
    hold: int | None = None,
    common: bool = False,
    angles: Mapping[str, OwnAngle] | None = None,
    earlier_runs: Sequence[ArrayLike] | None = None,
) -> Scan:
    """Learn what is usual from the first records and measure every later one against it.

    Parameters
    ----------
    X : array, DataFrame or iterable of records
        Either *records*, short stretches taken again and again (a second of
        vibration every ten minutes, one machine cycle after another): an array
        of shape ``(n_records, n_samples, n_sensors)``, or any iterable, such as
        a generator that reads one file after another, of arrays of shape
        ``(n_samples, n_sensors)``, all of one size. Or one *long table* of
        shape ``(n_times, n_sensors)``, which is cut into records of ``window``
        rows. Records of a single sensor need the last axis too:
        ``X[:, :, None]``.
    usual : float or int
        The rows of ``X`` (records, or rows of a long table) learned as usual,
        from the start: a share up to 1.0, or a count. The machine should
        run normally there. At least 10 records must fit in; with fewer than
        about 50, expect false marks. For slow signals, the fewer windows were usual, the
        farther beyond usual a change must lie to be listed: twice as far for 200 windows
        as for very many, three times for 80. A warning tells when they have hardly gone up
        and down yet; without one, something usual can still be missing. The angle
        ``moves`` of a long table needs 15 rows per sensor. Records in which most of the
        sensors that usually move stand still, as when the machine is off, are left out
        everywhere, and so are the records of a long table next to them: see
        :attr:`Scan.left_out`. Sensors that still tremble when it is off are not
        recognised; leave those records out yourself.
    names : sequence of str, optional
        Sensor names. Default: the columns of a DataFrame, else ``x0, x1, ...``.
    time : array, optional
        Time of every row of ``X``: dates, or numbers such as operating hours.
        Default: the index of a DataFrame, else the row number. Dates with a
        time zone are converted to UTC. Pass it when the recording has pauses: what a
        sensor did during a pause is then not taken for a sudden move. The angle ``moves``
        is left out when most stretches between pauses are shorter than a record.
    unit : str, optional
        What to call the unit of numeric times, for example ``"hours"``.
    fs : float, optional
        Samples per time unit inside a record, in Hz. Only names the
        frequencies; without it they are in cycles per sample.
    window, step : int, optional
        For a long table: rows per record (default
        :func:`~tingescan.default_window` of the usual rows) and rows from one
        record to the next (default a quarter of ``window``).
    smooth : int, optional
        Records in the running median that steadies every angle. It looks back
        only, so a change shows up to half of it late. Default a twelfth of the
        usual records, at most 18.
    hold : int, optional
        How many records a change must last to count. Default 8 times
        ``smooth``.
    common : bool
        Take away the change that most sensors share (their median), such as a
        new product or a new season, and keep what each sensor did on its own.
        Applies to every angle, before anything is compared. For five or more
        alike sensors in the same units; with fewer, the faulty one moves the median.
    angles : dict, optional
        Angles of your own, by name, next to the built-in ones. Each is a function
        that gets one record, ``(n_samples, n_sensors)``, and returns one number per
        sensor, or an array ``(n_sensors, n_parts)``; always finite, also for a sensor
        that stands still. Or it is a transform such as :class:`~tingescan.Slope`: a copy
        is fitted and applied on every record on its own, and the mean and spread of
        its output describe the record. If that is slow, raise the transform's ``step``.

        An angle is as unusual as its most unusual part, so many parts, or one that
        wanders, hide a small change in the others. Your angles always count towards
        the size of a change. One that compares sensors, such as
        :class:`~tingescan.RollingCorr`, therefore also marks healthy neighbours of a
        sensor that changed; ``common`` leaves its pairs as they are.
    earlier_runs : sequence of tables, optional
        Whole runs of the same machine in which it was normal, each a long table with the
        columns of ``X``. They are learned as usual too, before the first ``usual`` rows of
        ``X``, which may then be 0. Use it for a process that starts, runs and ends, such as
        a batch: the beginning of one run does not show what is usual later in it. Runs like
        the current one are best; of runs under other conditions, more is learned as usual
        and fewer changes are found. Their records come first in the result
        (:attr:`Scan.n_earlier`), with times moved to end shortly before ``X`` begins. The
        first records of every run are steadied by few others or none, so a few long runs
        are better than many short ones.

    Returns
    -------
    Scan

    Notes
    -----
    The first half of the usual records sets the centre and spread of every
    angle, the second half how far a usual record can stray.
    """
    if smooth is not None:
        smooth = _positive(smooth, "smooth")
    if hold is not None:
        hold = _positive(hold, "hold")
    if fs is not None and not (np.isfinite(fs) and fs > 0):
        raise ValueError(f"fs must be positive, got {fs!r}")
    own = _own_angles(angles)
    before = _earlier_tables(earlier_runs, X)
    frames, rows, table_names = _records(X, window, step, usual, before)
    kept: list[NDArray[np.floating]] = []
    ranges: list[NDArray[np.floating]] = []
    if rows is None:
        frames = _keep_ranges(_keep_slow(frames, kept), ranges)
    values, freqs, n_samples = describe_all(frames, fs, own)
    n, n_sensors = values["level"].shape[:2]
    sensor_names = _series_names(table_names, n_sensors, names)
    if rows is None:
        times, unit, all_times = _times_of(X, time, unit, None, n)
        n_usual, runs = _count(usual, n), np.zeros(0, dtype=np.intp)
    else:
        times, unit, all_times = _times_of(X, time, unit, rows, n)
        if before:
            all_times = _times_before(earlier_runs, all_times, 3 * n_samples)
            times = all_times[rows.ends]
        runs = np.searchsorted(rows.ends, rows.joins)  # the first record of every table but one
        learned = rows.first + _count(usual, rows.total - rows.first, none=bool(before))
        n_usual = int(np.searchsorted(rows.ends, learned))
    if n_usual < MIN_USUAL:
        raise ValueError(
            f"usual={usual!r} covers {n_usual} records, but at least {MIN_USUAL} are needed to "
            "learn what is usual; raise usual" + (", or lower window or step" if rows else "")
        )
    running = _running(values, n_usual, 0 if rows is None else rows.reach(n_samples), runs)
    if common and n_sensors < 3:
        raise ValueError("common=True needs at least 3 sensors (5 or more work better)")
    if smooth is None:
        smooth = max(1, min(MAX_SMOOTH, n_usual // 12))
    if hold is None:
        hold = 8 * smooth
    settings = {
        "window": n_samples,
        "step": None if rows is None else rows.step,
        "smooth": smooth,
        "fs": None if fs is None else float(fs),
        "common": bool(common),
    }
    # named after the user's own transform, because fitting may change the settings of the copy
    parts = {
        k: own_parts(a, sensor_names, values[k].shape[2], repr((angles or {})[k]))
        for k, a in own.items()
    }
    now = np.arange(n) >= (runs[-1] if len(runs) else 0)  # not of an earlier run
    left_out, times = times[~running & now], times[running]
    if not running.all():
        values = {k: v[running] for k, v in values.items()}
        n_usual = int(running[:n_usual].sum())
        for i, part in enumerate(np.split(running, runs)):
            if len(runs) and not part.any():
                which = f"earlier run {i}" if i < len(runs) else "X"
                raise ValueError(
                    f"most sensors stand still in all of {which}: nothing to learn or see"
                )
        runs = np.array([running[:i].sum() for i in runs], dtype=np.intp)
    related, missed, slow = None, None, None
    if n_sensors > 1 and n_samples < SPECTRUM_SAMPLES:
        if rows is None:
            samples = np.concatenate(kept, dtype=np.float64)
            ends = np.arange(1, n + 1) * n_samples - 1
        else:
            samples, ends = np.concatenate([*before, as_bundle(X)]), rows.ends
        still, ends = ends[~running], ends[running]
        if common:
            samples = _without_common(samples, covered(ends[:n_usual], n_samples, len(samples)))
        related = relate(samples, ends, n_samples, n_usual, hold)
        starts = None
        if rows is not None and n_samples >= MIN_MOVES:
            # a standstill is a pause as well
            in_use = covered(ends, n_samples, len(samples))
            # every table has pauses of its own, and what was before it is not its past
            starts = np.concatenate([_after_a_pause(t) for t in np.split(all_times, rows.joins)])
            starts[rows.joins] = True
            starts |= covered(still, n_samples, len(samples)) & ~in_use
            missed = missed_moves(samples, ends, n_samples, n_usual, hold, starts, related.blamed)
        slow = _Samples(samples, ends, starts)
    if rows is None:
        low, high = np.concatenate(ranges, axis=1)[:, running].reshape(2, -1, n_sensors)
        signal = _Signal(low, high, None)
    else:
        # of the current run only; a copy unless it is one already
        table = np.array(as_bundle(X)) if slow is None or common else slow.x[rows.first :]
        signal = _Signal(table, table, all_times[rows.first :])
    return _measure(
        values,
        freqs,
        sensor_names,
        times,
        unit,
        n_usual,
        smooth,
        hold,
        settings,
        parts,
        left_out,
        related,
        missed,
        runs,
        slow,
        signal,
    )


def _keep_slow(
    frames: Iterable[NDArray[np.floating]], kept: list[NDArray[np.floating]]
) -> Iterable[NDArray[np.floating]]:
    """Pass the records on, and put the samples of those of slow signals into ``kept``.

    In fast signals, such as vibration, what two sensors read at the same moment has
    little in common, and their samples would not fit into memory.
    """
    for chunk in frames:
        if chunk.ndim == 3 and chunk.shape[1] < SPECTRUM_SAMPLES:
            kept.append(chunk.reshape(-1, chunk.shape[2]))
        yield chunk


def _keep_ranges(
    frames: Iterable[NDArray[np.floating]], ranges: list[NDArray[np.floating]]
) -> Iterable[NDArray[np.floating]]:
    """Pass the records on, and put the lowest and highest samples of their parts into ``ranges``.

    That is all a figure can show of a signal with thousands of samples per pixel.
    """
    for chunk in frames:
        if chunk.ndim == 3 and chunk.size:
            n = chunk.shape[1]
            first = np.arange(PIECES) * n // PIECES if n > PIECES else np.arange(PIECES) % n
            parts = [f.reduceat(chunk, first, axis=1) for f in (np.minimum, np.maximum)]
            ranges.append(np.stack(parts))
        yield chunk


def _running(values: Values, n_usual: int, reach: int, runs: NDArray[np.intp]) -> NDArray[np.bool_]:
    """Records to keep: not those of a standstill, nor up to ``reach`` next to one in its run."""
    spread, level = values["spread"][..., 0], values["level"][..., 0]
    off = _rules.standing_still(spread, flat_spread(spread, level), n_usual)
    at, run = np.flatnonzero(off), np.searchsorted(runs, np.arange(len(off)), side="right")
    for k in range(1, reach + 1):
        for near in (np.maximum(at - k, 0), np.minimum(at + k, len(off) - 1)):
            off[near[run[near] == run[at]]] = True
    if (~off[:n_usual]).sum() < MIN_USUAL:  # then standing still is what is usual
        off[:] = False
    return ~off


def _own_angles(angles: Mapping[str, OwnAngle] | None) -> dict[str, OwnAngle]:
    if angles is None:
        return {}
    if not isinstance(angles, Mapping):
        raise TypeError(f"angles must be a dict of names and functions, got {type(angles)}")
    for name, angle in angles.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"an angle needs a name, got {name!r}")
        if name in ANGLES:
            raise ValueError(f"{name!r} is the name of a built-in angle; choose another")
        if not (isinstance(angle, Transform) or callable(angle)) or isinstance(angle, type):
            raise TypeError(f"angle {name!r} must be a function or a Transform, got {angle!r}")
    own = dict(angles)
    for name, angle in own.items():
        if isinstance(angle, Transform):  # fitting it on every record would undo the user's fit
            try:
                own[name] = copy.deepcopy(angle)
            except Exception as e:
                raise ValueError(f"angle {name!r} cannot be copied: {e}") from e
    return own


# ---------------------------------------------------------------------- measuring


def _measure(
    values: Values,
    freqs: Values,
    names: list[str],
    time: NDArray[Any],
    unit: str,
    u: int,
    smooth: int,
    hold: int,
    settings: dict[str, Any],
    own: dict[str, OwnParts],
    left_out: NDArray[Any],
    related: Relation | None,
    missed: NDArray[np.float64] | None,
    runs: NDArray[np.intp],
    slow: _Samples | None,
    signal: _Signal,
) -> Scan:
    n_earlier = int(runs[-1]) if len(runs) else 0
    F = {k: _running_median(v, smooth, runs) for k, v in values.items()}
    n, n_sensors = F["level"].shape[:2]
    # before what most sensors share is taken away, which makes a constant move
    spread, level = F["spread"][:u, :, 0], F["level"][:u, :, 0]
    constant = flat_spread(spread, level).all(axis=0) & (np.ptp(level, axis=0) == 0)
    margin = _rules.EDGE_MARGIN
    never_moved = np.zeros(n_sensors, dtype=bool)
    first_moved = {}
    if "spectrum" not in values:
        step = settings["step"] or settings["window"]
        margin = _rules.slow_margin(u * min(step / settings["window"], 1.0))
        level = values["level"][..., 0]
        moving = ~flat_spread(values["spread"][..., 0], level)
        moved = moving | (np.abs(level - level[0]) > FLAT_RTOL * np.abs(level[0]))
        never_moved = ~moved[:u].any(axis=0)
        if not n_earlier:
            # valves and setpoints, which mostly stand still, have no ups and downs
            is_table = settings["step"] is not None
            _warn_if_little(level[:u, moving[:u].mean(axis=0) > 0.5], is_table)
        first_moved = {
            names[j]: time[moved[:, j].argmax()]
            for j in np.flatnonzero(never_moved & moved.any(axis=0))
        }
    fit = slice(min(smooth, u // 4), u // 2)  # the first records fill the running median
    check = slice(u // 2, u)
    _warn_if_off(values["spread"][:u, :, 0])
    if settings["common"]:
        for k, v in F.items():
            # a part shared by several sensors is a different one for each, so none is common
            alone = ~np.array(own[k].shared) if k in own else np.ones(v.shape[2], dtype=bool)
            F[k] = v.copy()
            F[k][..., alone] = _without_common(v[..., alone], fit)
    if related is not None:
        F["relation"] = _running_median(related.miss, smooth, runs)[..., None]
    elif n_sensors > 1:
        F["relation"] = _relation(F["spread"][..., 0], fit)[..., None]
    if missed is not None:
        F["moves"] = _running_median(missed, smooth, runs)[..., None]
    angles = [k for k in ANGLES if k in F] + list(own)
    distance = np.empty((n, n_sensors, len(angles)))
    shift = np.empty_like(distance)
    signed: Values = {}
    peak: dict[str, NDArray[np.intp]] = {}
    for a, k in enumerate(angles):
        v = F[k]
        centre, spread = _usual_range(v, fit, u)
        moved = v - centre
        z = moved / spread
        if k == "rhythm":  # a new pulse is one frequency that rises
            peak[k] = z.argmax(axis=2)
        elif k == "spectrum":
            # shares sum to 1, so most of what falls falls because something else rises
            peak[k] = moved.argmax(axis=2)
        elif k in own:
            signed[k] = z
        else:
            if k in _ALONE and related is not None:  # to be predicted better is no change
                z, moved = np.maximum(z, 0.0), np.maximum(moved, 0.0)
            signed[k] = z[..., 0]
        q = _how_far(z, k)
        distance[..., a] = q / _rules.edge_of_usual(q[check], k == "spectrum", margin)
        # the size of the change in the angle's own units, which sensors share;
        # level, a relation learned from records and the user's have none, so they stay
        # in usual spreads
        if k == "level" or (k == "relation" and related is None) or k in own:
            moved = z
        if k == "rhythm":
            g = np.maximum(moved, 0.0).max(axis=2)
        elif k in own:
            g = q
        else:
            g = np.sqrt((moved**2).mean(axis=2))
        shift[..., a] = _running_median(g, max(1, hold // 4), runs)
    return Scan(
        names=names,
        time=time,
        unit=unit,
        n_usual=u,
        hold=hold,
        angles=angles,
        distance=distance,
        features=F,
        frequencies=freqs,
        left_out=left_out,
        _shift=shift,
        _usual_size=_rules.usual_size(shift[:u]),
        _signed=signed,
        _peak=peak,
        _own=own,
        _settings=settings,
        first_moved=first_moved,
        _related=related,
        _never_moved=never_moved,
        _constant=constant,
        _runs=runs,
        _samples=slow,
        _signal=signal,
        n_earlier=n_earlier,
    )


def _how_far(z: NDArray[np.float64], angle: str) -> NDArray[np.float64]:
    """Distance from usual on ``angle``, from its parts (the last axis) in usual spreads."""
    if angle == "rhythm":
        return np.asarray(np.maximum(z.max(axis=-1), 0.0))
    return np.asarray(np.abs(z).mean(axis=-1) if angle == "spectrum" else np.abs(z).max(axis=-1))


def _without_common(v: NDArray[np.float64], fit: slice | NDArray[np.bool_]) -> NDArray[np.float64]:
    """``v`` without the change that most sensors share.

    In the units of ``v``: in usual spreads, which are estimates, a large change
    that is the same everywhere would come out different for every sensor.
    """
    moved = v - np.median(v[fit], axis=0)
    return v - np.median(moved, axis=1, keepdims=True)


def _warn_if_off(spread: NDArray[np.float64]) -> None:
    """Warn when most sensors stand still together in part of the usual records (log ``spread``)."""
    still = spread < spread.max(axis=0) - _rules.STILL
    # valves and setpoints stand still most of the time and move one by one; when a machine
    # stops or starts, most sensors leave what they mostly do in the same records
    together = (still != (still.mean(axis=0) > 0.5)).mean(axis=1) >= 0.5
    share = float(together.mean())
    if share > OFF_SHARE:
        if still[together].mean() < 0.5:  # mostly off, and these are the records when it runs
            share = 1.0 - share
        warnings.warn(
            f"most sensors stand still in {share:.0%} of the usual records, as when a machine is "
            "off; changes will be hard to see. Leave those records out",
            UserWarning,
            stacklevel=4,
        )


def _warn_if_little(level: NDArray[np.float64], is_table: bool) -> None:
    """Warn when the usual records of slow signals show little of what they do again and again.

    A sensor that drifts through all of them, as in a batch, crosses its middle a few times;
    one whose usual ups and downs have been seen many times crosses it often.
    """
    if not level.size:
        return
    above = level > np.median(level, axis=0)
    returns = float(np.median((above[1:] != above[:-1]).sum(axis=0)))
    if returns < FEW_RETURNS:
        warnings.warn(
            f"half of the sensors crossed their usual middle {returns:.0f} times or less while "
            "usual, so slower ups and downs have hardly been seen and may be marked later. Learn "
            "a longer stretch" + ", or pass whole normal runs as earlier_runs" * is_table,
            UserWarning,
            stacklevel=4,
        )


def _usual_range(
    v: NDArray[np.float64], fit: slice, u: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Centre and spread of every column of ``v`` while usual (records first).

    A column that never moved while usual gets a tiny spread, not 1 as in
    :func:`~tingescan._scaling.location_scale`: when such a sensor moves, that is
    as unusual as it gets, whatever its units.
    """
    centre = np.median(v[fit], axis=0)
    spread = MAD_TO_STD * np.median(np.abs(v[fit] - centre), axis=0)
    size = np.abs(v[:u]).max(axis=0)  # of the usual records only: what comes later must not count
    size = np.where(size > 0, size, 1.0)
    still = np.maximum(v[:u].std(axis=0), 1e-6 * size)
    return centre, np.where(spread > 1e-9 * size, spread, still)


def _relation(b: NDArray[np.float64], fit: slice) -> NDArray[np.float64]:
    """How far each sensor is from what the others predict, learned from the records ``fit``."""
    centre, spread, M = _relation_model(b[fit])
    return (b - centre) / spread @ M


def _relation_unseen(b: NDArray[np.float64], learned: NDArray[np.intp]) -> NDArray[np.float64]:
    """:func:`_relation`, but the records ``learned`` are predicted without their quarter too.

    Judged by the regression that was fitted to them, they would look better predicted than
    any new record can be.
    """
    centre, spread, M = _relation_model(b[learned])
    out = np.asarray((b - centre) / spread @ M)
    for quarter in np.array_split(learned, FOLDS):
        centre, spread, M = _relation_model(b[np.setdiff1d(learned, quarter)])
        out[quarter] = (b[quarter] - centre) / spread @ M
    return out


def _relation_model(
    b: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Ridge regression of every sensor on all the others: centre, spread, and the matrix
    that turns standardized records into residuals. One inverse gives all regressions.
    """
    centre = b.mean(axis=0)
    size = np.abs(b).max(axis=0)
    spread = np.maximum(b.std(axis=0), 1e-9 * np.where(size > 0, size, 1.0))
    A = (b - centre) / spread
    P = np.linalg.inv(A.T @ A + RELATION_RIDGE * len(A) * np.eye(A.shape[1]))
    return centre, spread, P / np.diag(P)


def _running_median(a: NDArray[np.float64], w: int, runs: NDArray[np.intp]) -> NDArray[np.float64]:
    """:func:`trailing_median` that starts afresh at the first record of each of the ``runs``."""
    if not len(runs):
        return trailing_median(a, w)
    return np.concatenate([trailing_median(part, w) for part in np.split(a, runs) if len(part)])


def trailing_median(a: NDArray[np.float64], w: int) -> NDArray[np.float64]:
    """Median of each record and the ``w - 1`` before it, or as many as there are."""
    if w < 2:
        return a
    n = len(a)
    flat = a.reshape(n, -1)
    out = np.empty_like(flat)
    head = min(w - 1, n)
    for i in range(head):
        out[i] = np.median(flat[: i + 1], axis=0)
    if n >= w:
        rows = max(1, min(n - w + 1, (1 << 22) // w))
        columns = max(1, (1 << 22) // (rows * w))
        for c in range(0, flat.shape[1], columns):
            view = sliding_window_view(flat[:, c : c + columns], w, axis=0)
            for i in range(0, len(view), rows):
                out[w - 1 + i : w - 1 + i + rows, c : c + columns] = np.median(
                    view[i : i + rows], axis=-1
                )
    return out.reshape(a.shape)


# ---------------------------------------------------------------------- input


@dataclass(frozen=True)
class _Rows:
    """How the records of a long table map to its rows."""

    total: int
    ends: NDArray[np.intp]
    step: int
    joins: NDArray[np.intp]
    """The first row of every table but the first, when several are put one after another."""

    @property
    def first(self) -> int:
        """The first row of the table to look at."""
        return int(self.joins[-1]) if len(self.joins) else 0

    def reach(self, window: int) -> int:
        """How many records before and after one can share a standstill that fills it."""
        return -(-window // self.step)


def _earlier_tables(runs: Any, X: Any) -> list[NDArray[np.float64]]:
    """The samples of every earlier run, with the columns in the order of ``X``."""
    if runs is None:
        return []
    if hasattr(runs, "columns") or hasattr(runs, "__array__") or not isinstance(runs, Sequence):
        raise TypeError("earlier_runs must be a list of tables, one for every run")
    if _is_iterable_of_records(X) or np.ndim(X) == 3:
        raise ValueError(
            "earlier_runs go with a long table; put earlier records first in X and count them "
            "in usual"
        )
    n_sensors = as_bundle(X).shape[1]
    out = []
    for i, run in enumerate(runs):
        if hasattr(run, "columns") and hasattr(X, "columns"):
            missing = [c for c in X.columns if c not in run.columns]
            if missing:
                raise ValueError(f"earlier run {i} has no column {missing[0]!r}")
            run = run[list(X.columns)]
        data = as_bundle(run)
        if data.shape[1] != n_sensors:
            raise ValueError(f"earlier run {i} has {data.shape[1]} columns, but X has {n_sensors}")
        if not np.isfinite(data).all():
            raise ValueError(
                f"earlier run {i} contains NaN or infinite values; fill or drop them first"
            )
        out.append(data)
    return out


def _times_before(runs: Any, times: NDArray[Any], gap: int) -> NDArray[Any]:
    """``times`` with those of the earlier ``runs`` in front, each to end ``gap`` rows before the
    next begins: when they were recorded does not matter, and the figures count from the end.
    """
    steps = np.sort(np.diff(times))
    steps = steps[steps > np.zeros(1, steps.dtype)]
    row = steps[len(steps) // 2] if len(steps) else np.diff(times[:1].repeat(2))[0]
    out = [times]
    for i, run in reversed(list(enumerate(runs))):
        n, own = len(run), None
        if hasattr(run, "index") and hasattr(run, "columns"):
            try:
                index = _as_times(run.index)
            except ValueError as e:
                raise ValueError(f"earlier run {i}: {e}") from None
            if (np.isnat(index) if index.dtype.kind == "M" else ~np.isfinite(index)).any():
                raise ValueError(f"the times of earlier run {i} contain missing values")
            alike = (index.dtype.kind == "M") == (times.dtype.kind == "M")
            # numbers of rows, also of a part of a longer table, say nothing about pauses
            numbered = index.dtype.kind == "i" and bool((np.diff(index) == 1).all())
            if alike and not numbered:
                own = index - index[-1]
        if own is None:
            own = np.arange(1 - n, 1) * row
        elif (own[1:] < own[:-1]).any():
            raise ValueError(f"the times of earlier run {i} go backwards; sort it by time first")
        out.insert(0, out[0][0] - gap * row + own)
    return np.concatenate(out)


def _records(
    X: Any,
    window: int | None,
    step: int | None,
    usual: float | int,
    before: Sequence[NDArray[np.float64]] = (),
) -> tuple[Iterable[NDArray[np.floating]], _Rows | None, Any]:
    """Chunks of records, their rows (long table only), and what to read names from."""
    if _is_iterable_of_records(X):
        _no_window(window, step)
        items = iter(X)
        first = next(items, None)
        if first is None:
            raise ValueError("X holds no records")
        return _batches(itertools.chain([first], items)), None, first
    shape = np.shape(X)
    if len(shape) == 3:
        _no_window(window, step)
        if shape[0] == 0:
            raise ValueError("X holds no records")
        return split_records(np.asarray(X)), None, None
    data = as_bundle(X)
    n = len(data)
    if not np.isfinite(data).all():
        raise ValueError("X contains NaN or infinite values; fill or drop them first")
    if window is None:
        learned = [*before, data[: _count(usual, n, none=bool(before))]]
        window = default_window(max(learned, key=len))
    if step is None:
        step = max(1, window // 4)
    check_window(window, step, n)
    for i, run in enumerate(before):
        if len(run) < window:
            raise ValueError(f"earlier run {i} has {len(run)} rows, fewer than window={window}")
    # every table is cut on its own, so that no record lies across two of them
    tables = [*before, data]
    joins = np.cumsum([len(t) for t in tables])
    ends = [
        end - len(t) + window_end_times(len(t), window, step)
        for t, end in zip(tables, joins, strict=True)
    ]
    frames = itertools.chain.from_iterable(
        split_records(sliding_window_view(t, window, axis=0)[::step].transpose(0, 2, 1))
        for t in tables
    )
    return frames, _Rows(int(joins[-1]), np.concatenate(ends), int(step), joins[:-1]), X


def _is_iterable_of_records(X: Any) -> bool:
    if isinstance(X, list | tuple):
        if len(X) > 0 and isinstance(X[0], np.ndarray) and X[0].ndim == 1:
            raise ValueError(
                "X is a list of 1-D arrays; a record of one sensor needs shape (n_samples, 1)"
            )
        return len(X) > 0 and np.ndim(X[0]) == 2
    return hasattr(X, "__iter__") and not hasattr(X, "__array__")


def _no_window(window: int | None, step: int | None) -> None:
    if window is not None or step is not None:
        raise ValueError("window and step cut a long table into records; X already holds records")


def _batches(items: Iterable[Any]) -> Iterable[NDArray[np.floating]]:
    """Stack single records into chunks of one shape, so that FFTs run in batches."""
    batch: list[NDArray[np.floating]] = []
    columns: list[Any] | None = None
    for item in items:
        if hasattr(item, "columns"):
            if columns is None:
                columns = list(item.columns)
            elif list(item.columns) != columns:
                if len(item.columns) != len(columns) or set(item.columns) != set(columns):
                    raise ValueError(
                        f"records must all have the same columns: {list(item.columns)} "
                        f"differ from {columns}"
                    )
                item = item[columns]
        record = np.array(item)  # a copy: readers may fill one buffer again and again
        if record.dtype.kind == "O":
            record = record.astype(np.float64)
        if record.ndim != 2:
            raise ValueError(
                f"each record must have shape (n_samples, n_sensors), got {record.shape}"
            )
        if batch and (batch[0].shape != record.shape or len(batch) * record.size > 1 << 22):
            yield np.stack(batch)
            batch = []
        batch.append(record)
    if batch:
        yield np.stack(batch)


def _count(usual: float | int, n: int, none: bool = False) -> int:
    if none and usual == 0:
        return 0
    if not usual > 0:
        raise ValueError(f"usual must be positive, got {usual!r}")
    share = usual < 1 or (isinstance(usual, float) and usual == 1)
    count = int(n * usual) if share else int(usual)
    if count > n:
        raise ValueError(f"usual={usual!r} is more than the {n} rows of X")
    return count


def _positive(value: Any, name: str) -> int:
    try:
        count = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None
    if count < 1:
        raise ValueError(f"{name} must be >= 1, got {count}")
    return count


_UNITS = {"days": "D", "hours": "h", "minutes": "m", "seconds": "s"}
_SMALLER_UNITS = (("days", "hours", 24), ("hours", "minutes", 60), ("minutes", "seconds", 60))


def _times_of(
    X: Any, time: ArrayLike | None, unit: str | None, rows: _Rows | None, n: int
) -> tuple[NDArray[Any], str, NDArray[Any]]:
    """The time of every record, the unit durations are told in, and the time of every row."""
    total = n if rows is None else rows.total - rows.first
    named = time is not None
    if time is None and rows is not None and hasattr(X, "index") and hasattr(X, "columns"):
        time = X.index
        named = not np.array_equal(np.asarray(time), np.arange(total))
    if time is None:
        times: NDArray[Any] = np.arange(total)
    else:
        times = _as_times(time)
    if times.shape != (total,):
        raise ValueError(f"time has shape {times.shape}, but X has {total} rows")
    if times.dtype.kind == "M" and np.isnat(times).any():
        raise ValueError("time contains missing dates")
    if times.dtype.kind == "f" and not np.isfinite(times).all():
        raise ValueError("time contains NaN or infinite values")
    all_times = times
    if rows is not None:
        times = times[rows.ends[rows.ends >= rows.first] - rows.first]
    if times.dtype.kind == "M":
        if unit is not None:
            raise ValueError("unit names the unit of numeric times; dates have their own")
        span = (times[-1] - times[0]) / np.timedelta64(1, "s")
        limits = {"days": 86400.0, "hours": 3600.0, "minutes": 60.0}
        unit = next((k for k, s in limits.items() if span >= 3 * s), "seconds")
    else:
        unit = unit or ("time units" if named else "records" if rows is None else "rows")
    if (times[1:] < times[:-1]).any():
        raise ValueError("time must not go backwards; sort X by time first")
    return times, unit, all_times


def _after_a_pause(times: NDArray[Any]) -> NDArray[np.bool_]:
    """Whether every row comes after a longer pause than rows usually do.

    Rows may share a time that was cut to minutes, or come at irregular times. When a cut
    leaves few steps between the rows, pauses are a good part of them, but not half.
    """
    pause = np.diff(times).astype(np.float64)
    out = np.zeros(len(times), dtype=bool)
    steps = pause[pause > 0]
    if len(steps):
        out[1:] = pause > min(MAX_PAUSE * np.quantile(steps, 0.9), 10 * np.median(steps))
    return out


def _as_times(time: Any) -> NDArray[Any]:
    time = getattr(time, "array", time)  # what a pandas Series or index holds
    if getattr(time, "tz", None) is not None:  # dates with a time zone
        time = time.tz_convert(None)
    if hasattr(time, "to_timestamp"):  # pandas periods
        time = time.to_timestamp()
    times = np.asarray(time)
    if times.dtype.kind in "OUS":
        try:
            if getattr(getattr(time, "dtype", None), "kind", "O") in "iuf":
                times = times.astype(time.dtype.kind + "8")  # older pandas gives Int64 as objects
            else:
                times = np.array([np.datetime64(t) for t in times.tolist()])
        except (TypeError, ValueError):
            raise ValueError(
                f"time (or the index of X) must be dates or numbers, got {times[0]!r}; "
                "pass time= to name the times"
            ) from None
    if times.dtype.kind == "M" and np.datetime_data(times.dtype)[0] in ("Y", "M"):
        times = times.astype("M8[D]")  # months have no fixed length
    if times.dtype.kind == "M":
        return times
    if times.dtype.kind not in "iuf":
        raise ValueError(f"time must be dates or numbers, got {times.dtype}")
    return times.astype(np.float64) if times.dtype.kind == "u" else times


# ---------------------------------------------------------------------- words


def _nth(n: int) -> str:
    last = 0 if 10 < n % 100 < 14 else n % 10
    return f"{n}{('th', 'st', 'nd', 'rd')[last] if last < 4 else 'th'} time"


def _changes(n: int) -> str:
    return f"{n} change{'s' * (n > 1)}"


def _times(distance: float) -> str:
    if distance <= 1.0:
        return "usual"
    return f"{distance:.1f}x" if distance < 9.95 else f"{distance:,.0f}x"


def _duration(value: float, unit: str) -> str:
    if unit in ("records", "rows"):
        return f"{value:,.0f} {unit if value != 1 else unit[:-1]}"
    for larger, smaller, n in _SMALLER_UNITS:  # 4.3 hours rather than 0.18 days
        if unit == larger and 0 < value < 1:
            value, unit = value * n, smaller
    if value >= 100:
        return f"{value:,.0f} {unit}"
    return f"{value:,.1f} {unit}" if value >= 1 or value == 0 else f"{value:.2g} {unit}"
