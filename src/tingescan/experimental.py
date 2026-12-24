"""Parts that may change or go away: the time left until the next event.

:class:`TimeLeft` learns from past runs of a machine that each ended in an
*event*, a failure or a maintenance call, and tells how long before an event the
past runs looked like the machine does now::

    from tingescan.experimental import TimeLeft, split_at

    events = ["2026-03-02 08:00", "2026-07-19 14:30", "2026-11-05 09:10"]
    past, now = split_at(df, events)
    settings = dict(usual=2000, window=60, step=15, smooth=5)
    left = TimeLeft().fit([tg.scan(run, **settings) for run in past])
    left.predict(tg.scan(now, **settings))

It was tested on simulated engines only (NASA C-MAPSS, see
``benchmarks/time_left``), never on a real machine.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from numbers import Number
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

from tingescan.scan import (
    _DIRECTIONS,
    _UNITS,
    Scan,
    _relation_model,
    _usual_range,
)

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.figure import Figure

__all__ = ["Precursor", "TimeLeft", "TimeLeftEstimate", "split_at"]

_UNNAMED = {"rows", "time units"}  # what scan calls numeric times without a unit
GAP = 3.0  # a gap of more usual intervals than this is a pause
MIN_RUNS = 3  # with 1 or 2, counting the age of the machine was often as close or closer
ENOUGH_RUNS = 10  # with 3, the 80% range held the truth only 42 to 72% of the time
RANGE = (0.1, 0.5, 0.9)  # quantiles of the time left: low, mid, high
CLEAR_SHARE = 0.6  # a range wider than this share of a typical run says nothing yet

KEEP = 12  # features followed, those that moved most and most alike before the events
CAP = 0.7  # the axis towards the event starts this share of a typical run before it
RIDGE = 0.05
STEADY = 10  # records in the running average of the axis
MAX_DISTANCE = 50.0  # usual spreads
BANDWIDTHS = (0.02, 0.035, 0.05, 0.07, 0.1, 0.14, 0.2)
CHECKED_RUNS, CHECKED_MOMENTS = 30, 8  # used to choose the bandwidth


@dataclass(frozen=True)
class Precursor:
    """One change that came before the past events, in :meth:`TimeLeft.precursors`."""

    sensor: str
    angle: str
    how: str
    runs: int
    """In how many of the past runs it moved this way, by more than 2 usual spreads."""
    size: float
    """How far it was from usual at the end of those runs, in usual spreads (median)."""


@dataclass(frozen=True)
class TimeLeftEstimate:
    """What :meth:`TimeLeft.predict` found. Print it for a summary."""

    low: float
    """The time left was longer than this in 9 of 10 similar moments. NaN with too few runs."""
    mid: float
    """The median time left. NaN with too few runs."""
    high: float
    """The time left was shorter than this in 9 of 10 similar moments. NaN with too few runs."""
    clear: bool
    """False when the range is too wide to say more than ``low``, or the runs are too few."""
    similar: list[tuple[int, float]]
    """The past runs most like now: their index, and how long before its event that was."""
    unit: str
    n_runs: int

    def __repr__(self) -> str:
        n, runs = self.n_runs, f"{self.n_runs} past run{'s' * (self.n_runs != 1)}"
        note = ""
        if n < MIN_RUNS:
            head = f"not estimated, {runs} given and at least {MIN_RUNS} are needed"
        elif self.clear:
            head = f"about {_about(self.mid, self.unit)} ({self.range})"
        else:
            head = f"too early to say, probably more than {_about(self.low, self.unit)}"
        if MIN_RUNS <= n < ENOUGH_RUNS:
            note = f"; with fewer than {ENOUGH_RUNS}, the range is often too narrow"
        like = "; ".join(
            f"run {i}, {_about(r, self.unit)} before its event" for i, r in self.similar
        )
        return f"Time left: {head}\nMost like: {like}\nBased on {runs}{note}"

    @property
    def range(self) -> str:
        """The range in words."""
        name = "80% range" if self.n_runs >= ENOUGH_RUNS else "rough range"
        return f"{name} {_two_digits(self.low)} to {_about(self.high, self.unit)}"


def _two_digits(value: float) -> str:
    return f"{float(f'{value:.2g}'):,.10g}"


def _about(value: float, unit: str) -> str:
    """A duration as exact as an estimate is: two digits."""
    return f"{_two_digits(value)} {unit}"


class TimeLeft:
    """Time left until the next event, read off past runs that ended in one (experimental).

    Every record of a past run says "this is how the machine looked so long
    before the event". The records that look most like the machine now vote with
    the time that was left then, which gives a range and the past runs it comes
    from.

    What to know before you use it (numbers from simulated engines):

    - It needs at least 3 past runs, better 10 or more. From 10 runs on, the 80%
      range held the truth 70 to 90% of the time on average, with 3 runs 42 to
      72%. One set of 10 runs can still be far off: down to about half.
    - When it is wrong, the event usually comes sooner: about 2 answers in 3
      were later than the truth.
    - The past runs should start out alike. When their usual levels differ, the
      range gets too narrow.
    - It knows only the kinds of failure it was given. A machine that fails in a
      new way gets an answer too, and that answer is wrong.
    - It looks at the state of the machine only, not at its age.
    - If you only need one number, a regression on similar features was closer on
      most of the data. This shows which past runs an answer comes from, and how
      unsure it is.
    """

    def fit(self, past: Iterable[Scan]) -> TimeLeft:
        """Learn from scans of past runs, each ending at its event.

        Make every scan with the same ``window``, ``step``, ``smooth``, ``fs`` and
        ``common``, all named: the defaults depend on the data. Use the same
        ``angles`` of your own too: a function that was changed but kept its name,
        also one inside a transform, goes unnoticed and gives wrong answers. The event counts as
        the time of the last record, also if that one was left out as standstill (see
        :attr:`~tingescan.Scan.left_out`), so rows after it are not seen. Leave long
        standstills out of the times: they count as time before the event.

        The first records of the runs, those learned as usual, are pooled into one
        usual state, so the runs should come from one machine or from machines alike.
        """
        self.__dict__.clear()  # a fit that fails must not leave half of an old one
        past = list(past)
        if not past:
            raise ValueError("fit needs at least one scan of a past run")
        self._like = past[0]
        for i, scan in enumerate(past):
            self._check(scan, f"past run {i}")
        # dates choose their unit by the length of a run, so take that of the longest
        by_length = max(past, key=lambda s: _end(s) - s.time[0])
        self.unit_ = by_length.unit
        if by_length.unit in _UNNAMED and len({s.unit for s in past}) > 1:
            self.unit_ = "time units"
        self.n_runs_ = len(past)
        self._learn_usual(past)
        signed = [self._signed(s) for s in past]
        left = [np.abs(self._elapsed(s, _end(s))) for s in past]  # abs, or the last would be -0.0
        for i, t in enumerate(left):
            if t[0] == 0:
                raise ValueError(f"past run {i} has no length: all its records have the same time")
        life = float(np.median([t[0] for t in left]))

        ends = np.stack([np.median(z[-max(3, len(z) // 20) :], axis=0) for z in signed])
        score = np.abs(ends.mean(axis=0)) / (1.0 + ends.std(axis=0))
        self._kept = np.argsort(-score, kind="stable")[:KEEP]
        score = score[self._kept] + np.finfo(np.float64).tiny
        self._ends = ends[:, self._kept]
        self._weight = np.sqrt(score / score.sum()) / (np.abs(self._ends).mean(axis=0) + 1.0)
        self._fit_axis([z[:, self._kept] for z in signed], left, life)

        self._life, self._left = life, left
        self._places = [self._place(z) for z in signed]
        self._all_places = np.concatenate(self._places)
        self._all_left = np.concatenate(left)
        self._stands_for = np.concatenate([_time_covered(t) for t in left])
        self._run = np.repeat(np.arange(len(past)), [len(r) for r in left])
        self._order = np.argsort(self._all_left, kind="stable")
        usual = [p[: s.n_usual, 0] for p, s in zip(self._places, past, strict=True)]
        self._usual_axis = float(np.median(np.concatenate(usual)))
        self._bandwidth = self._choose_bandwidth() if len(past) >= MIN_RUNS else BANDWIDTHS[-1]
        return self

    def predict(self, scan: Scan, at: int = -1) -> TimeLeftEstimate:
        """The time left at record ``at`` of ``scan`` (default: the last), counted from there.

        Records left out as standstill do not count: if the machine stands still at
        the end, the answer is counted from the last record before that.
        Later records are not looked at, except that ``common=True`` learns what
        sensors share from the first half of the usual records.

        Make the scan with the settings of the past ones, from data that starts
        after the last event. Only ``usual`` may be smaller, if there is little data yet.
        """
        z = self._checked(scan)
        i = range(len(z))[at]  # an IndexError if there is no such record
        if scan._stopped and i == len(z) - 1:
            warnings.warn(
                f"the last {scan._stopped:,} records of the scan are standstill and were left out; "
                "the time left is counted from the last record before them",
                UserWarning,
                stacklevel=2,
            )
        weight = self._votes(self._place(z[: i + 1])[-1])[self._bandwidth]
        low, mid, high = self._quantiles(weight)
        best = [np.flatnonzero(self._run == k) for k in range(self.n_runs_)]
        top = [int(rows[weight[rows].argmax()]) for rows in best]
        order = sorted(range(self.n_runs_), key=lambda k: -weight[top[k]])[:3]
        enough = self.n_runs_ >= MIN_RUNS
        return TimeLeftEstimate(
            low=low if enough else np.nan,
            mid=mid if enough else np.nan,
            high=high if enough else np.nan,
            clear=enough and high - low < CLEAR_SHARE * self._life,
            similar=[(k, float(self._all_left[top[k]])) for k in order],
            unit=self.unit_,
            n_runs=self.n_runs_,
        )

    def precursors(self) -> list[Precursor]:
        """What had changed in at least one past run when its event came, the clearest first."""
        self._check_fitted()
        out = []
        for c, ends in zip(self._kept, self._ends.T, strict=True):
            j, angle, part = self._columns[c]
            rose, fell = ends[ends > 2.0], ends[ends < -2.0]
            up = len(rose) >= len(fell)
            moved = rose if up else fell
            if len(moved) == 0:
                continue
            if angle == "spectrum":
                how = f"{'more' if up else 'less'} around {self._like._peak_name(angle, part)}"
            elif angle == "rhythm":
                how = "pulses more" if up else "pulses less"
            elif angle in self._like._own:
                how = self._like._own_how(j, angle, part, up)
            else:
                how = _DIRECTIONS[angle][up]
            size = float(np.abs(np.median(moved)))
            out.append(Precursor(self._like.names[j], angle, how, len(moved), size))
        return out

    def plot(self, scan: Scan | None = None, title: str | None = None) -> Figure:
        """The past runs lined up at their events, and where the machine of ``scan`` stands now."""
        from tingescan import _figures

        self._check_fitted()
        return _figures.time_left(self, scan, title)

    # ------------------------------------------------------------------ input

    def _check_fitted(self) -> None:
        if not hasattr(self, "_bandwidth"):
            raise RuntimeError("call fit with scans of past runs first")

    def _checked(self, scan: Scan) -> NDArray[np.float64]:
        self._check_fitted()
        self._check(scan, "the scan")
        return self._signed(scan)

    def _check(self, scan: Scan, what: str) -> None:
        """Whether ``scan`` was made like the first past run."""
        like = self._like
        if not isinstance(scan, Scan):
            raise TypeError(f"{what} must be a Scan, made by tingescan.scan; got {type(scan)}")
        if scan.n_earlier:
            raise ValueError(
                f"{what} was made with earlier_runs, whose records are not part of the run; "
                "leave them out: usual is learned from all past runs here"
            )
        if scan.names != like.names:
            raise ValueError(f"{what} has sensors {scan.names}, but past run 0 has {like.names}")
        dates = [s.time.dtype.kind == "M" for s in (scan, like)]
        # a part of a table numbered 0, 1, 2, ... counts rows only if it is the first part
        units = {s.unit for s in (scan, like)}
        same = len(units) == 1 or (units <= _UNNAMED and _same_interval(scan, like))
        if dates[0] != dates[1] or not (dates[0] or same):
            raise ValueError(
                f"{what} counts time in {scan.unit}, but past run 0 in {like.unit}; if they are "
                "the same, pass the same unit to every scan"
            )
        for k, value in like._settings.items():
            if scan._settings[k] != value:
                name = "window (samples per record)" if k == "window" else k
                raise ValueError(
                    f"{what} was made with {name} {scan._settings[k]}, but past run 0 with "
                    f"{value}; use the same {k} for every scan"
                )
        if scan._own != like._own:
            raise ValueError(
                f"{what} has other angles of your own than past run 0 "
                f"({_own_names(scan)} against {_own_names(like)}); use the same angles for "
                "every scan"
            )

    def _elapsed(self, scan: Scan, end: Any) -> NDArray[np.float64]:
        """Time of every record relative to ``end`` (0 or negative), in ``unit_``."""
        delta = scan.time - end
        if delta.dtype.kind == "m":
            return delta / np.timedelta64(1, _UNITS[self.unit_])
        return delta.astype(np.float64)

    # --------------------------------------------------------------- features

    def _learn_usual(self, past: Sequence[Scan]) -> None:
        """Pool the usual records of all runs into one usual state."""

        def pooled(k: str) -> NDArray[np.float64]:
            return np.concatenate([s.features[k][: s.n_usual] for s in past])

        self._related = "spread" if "spectrum" in self._like.angles else "level"
        self._relation = None
        if "relation" in self._like.angles:
            self._relation = _relation_model(pooled(self._related)[..., 0])
        self._usual: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        self._columns: list[tuple[int, str, int]] = []  # sensor, angle, part
        self._pulse = (np.zeros(0), np.ones(0))
        for k, counts in zip(self._like.angles, self._like._telling, strict=True):
            if not counts or k == "moves":
                continue
            v = pooled(k)
            if k == "relation":
                v = self._relate(pooled(self._related))
            self._usual[k] = _usual_range(v, slice(None), len(v))
            if k == "rhythm":  # the strongest pulse, against how strong it is by chance
                strongest = self._from_usual(k, v).max(axis=2, keepdims=True)
                self._pulse = _usual_range(strongest, slice(None), len(v))
            parts = 1 if k == "rhythm" else v.shape[2]
            self._columns += [(j, k, p) for j in range(v.shape[1]) for p in range(parts)]

    def _relate(self, base: NDArray[np.float64]) -> NDArray[np.float64]:
        centre, spread, M = self._relation  # type: ignore[misc]
        return ((base[..., 0] - centre) / spread @ M)[..., None]

    def _from_usual(self, k: str, v: NDArray[np.float64]) -> NDArray[np.float64]:
        centre, spread = self._usual[k]
        return (v - centre) / spread

    def _signed(self, scan: Scan) -> NDArray[np.float64]:
        """Every feature of every record in usual spreads, ``(n_records, n_columns)``."""
        out = []
        for k in self._usual:
            v = self._relate(scan.features[self._related]) if k == "relation" else scan.features[k]
            z = self._from_usual(k, v)
            if k == "rhythm":
                z = (z.max(axis=2, keepdims=True) - self._pulse[0]) / self._pulse[1]
            out.append(np.clip(z, -MAX_DISTANCE, MAX_DISTANCE).reshape(len(z), -1))
        return np.concatenate(out, axis=1)

    # ------------------------------------------------------------------ model

    def _fit_axis(
        self, z: list[NDArray[np.float64]], left: list[NDArray[np.float64]], life: float
    ) -> None:
        """One direction that runs towards the event: ridge regression, every run counting alike."""
        Z = np.concatenate(z)
        y = np.concatenate([-np.minimum(r / life, CAP) for r in left])
        c = np.concatenate([np.full(len(r), 1.0 / len(r)) for r in left]) / len(left)
        self._centre, self._start = c @ Z, float(c @ y)
        D = Z - self._centre
        G = (D * c[:, None]).T @ D
        ridge = RIDGE * np.trace(G) / len(G) + np.finfo(np.float64).tiny
        self._slope = np.linalg.solve(
            G + ridge * np.eye(len(G)), (D * c[:, None]).T @ (y - self._start)
        )

    def _place(self, signed: NDArray[np.float64]) -> NDArray[np.float64]:
        """Where records stand: the axis towards the event, then the kept features themselves.

        The features keep different kinds of failure apart.
        """
        z = signed[:, self._kept]
        axis = self._start + (z - self._centre) @ self._slope
        return np.column_stack([_running_mean(axis, STEADY), z * self._weight])

    def _votes(self, place: NDArray[np.float64], without: int | None = None) -> _Votes:
        """How much every past record counts for a machine at ``place``."""
        d = ((self._all_places - place) ** 2).sum(axis=1)
        if without is not None:
            d = np.where(self._run == without, np.inf, d)
        return _Votes(d - d.min())

    def _quantiles(self, weight: NDArray[np.float64]) -> list[float]:
        # a run recorded more densely must not count more
        total = np.cumsum((weight * self._stands_for)[self._order])
        at = np.searchsorted(total, np.array(RANGE) * total[-1])
        return [float(r) for r in self._all_left[self._order[at]]]

    def _choose_bandwidth(self) -> float:
        """The one whose ranges fit best when each past run is predicted from the others."""
        loss = np.zeros(len(BANDWIDTHS))
        for i, places in enumerate(self._places[:CHECKED_RUNS]):
            for m in np.linspace(0, len(places) - 1, CHECKED_MOMENTS).astype(int):
                votes, truth = self._votes(places[m], without=i), self._left[i][m]
                for b, h in enumerate(BANDWIDTHS):
                    miss = truth - np.array(self._quantiles(votes[h]))
                    loss[b] += np.maximum(
                        np.array(RANGE) * miss, (np.array(RANGE) - 1) * miss
                    ).sum()
        return BANDWIDTHS[int(loss.argmin())]


@dataclass(frozen=True)
class _Votes:
    squared: NDArray[np.float64]

    def __getitem__(self, bandwidth: float) -> NDArray[np.float64]:
        return np.exp(-self.squared / (2.0 * bandwidth**2))


def _end(scan: Scan) -> Any:
    """Time of the last record, also if it was left out."""
    return max(scan.time[-1], scan.left_out[-1]) if len(scan.left_out) else scan.time[-1]


def _same_interval(a: Scan, b: Scan) -> bool:
    """Whether the records of two scans follow each other equally fast."""
    gaps = [np.diff(s.time) for s in (a, b)]
    x, y = (float(np.median(g[g > 0])) if (g > 0).any() else 0.0 for g in gaps)
    return abs(x - y) <= 0.01 * max(x, y)


def _time_covered(left: NDArray[np.float64]) -> NDArray[np.float64]:
    """How much time each record of a run stands for: the gap before it.

    A long pause is shared out over the whole run, so that no record gets it all.
    """
    gaps = -np.diff(left)
    usual = float(np.median(gaps[gaps > 0]))
    covered = np.clip(np.append(usual, gaps), 1e-3 * usual, GAP * usual)
    return covered * ((left[0] + usual) / covered.sum())


def _running_mean(a: NDArray[np.float64], span: int) -> NDArray[np.float64]:
    """Exponential running mean that starts at the first value."""
    keep = 1.0 - 2.0 / (span + 1.0)
    return lfilter([1.0], [1.0, -keep], a) / lfilter([1.0], [1.0, -keep], np.ones(len(a)))


def split_at(X: pd.DataFrame, events: Iterable[Any]) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Cut one long table at its events: the past runs, and the run going on now.

    ``X`` has its times as index and ``events`` holds the times of failures or
    maintenance calls. A run ends with the last row at or before its event, so
    give the time of day too when the index has one. The table after the last
    event can be empty. Cut out the repair itself, if the machine was off.
    """
    import pandas as pd

    if not isinstance(X, pd.DataFrame):
        raise TypeError("split_at needs a DataFrame with the times as its index")
    index = X.index
    if len(X) > 0 and isinstance(index[0], str):  # text sorts letter by letter, not by time
        raise ValueError("the index of X is text; convert it to dates with pandas.to_datetime")
    if len(X) == 0 or not index.is_monotonic_increasing:
        raise ValueError("X must have rows, and its index must not go backwards; sort X by time")
    if isinstance(events, str) or not isinstance(events, Iterable):
        raise TypeError(f"events must be a list of times, got {events!r}")
    at = sorted(_event_time(e, index) for e in events)
    if not at:
        raise ValueError("events is empty; give the time of at least one event")
    for e in (at[0], at[-1]):
        if not index[0] <= e <= index[-1]:
            raise ValueError(
                f"event {e} lies outside X, which runs from {index[0]} to {index[-1]}; if the "
                "data stopped just before the event, give the time of the last row"
            )
    cuts = [0, *(int(index.searchsorted(e, side="right")) for e in at)]
    past = [X.iloc[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
    return past, X.iloc[cuts[-1] :]


def _event_time(event: Any, index: pd.Index) -> Any:
    """``event`` in the kind of time ``index`` counts in."""
    import pandas as pd

    if pd.isna(event):
        raise ValueError("events holds a missing time")
    if not isinstance(index, pd.DatetimeIndex):
        if isinstance(event, str):
            raise ValueError(
                f"event {event!r} is text, but the index of X is {index.dtype}; "
                "if it holds dates, convert it with pandas.to_datetime"
            )
        if isinstance(event, date) and isinstance(index[0], Number):
            raise ValueError(f"event {event} is a date, but the index of X holds numbers")
        return event
    if isinstance(event, Number):
        raise ValueError(f"event {event!r} is a number, but the index of X holds dates")
    time = pd.Timestamp(event)
    if index.tz is not None:
        return time.tz_localize(index.tz) if time.tz is None else time.tz_convert(index.tz)
    if time.tz is not None:
        raise ValueError(f"event {event} has a time zone, but the index of X has none")
    return time


def _own_names(scan: Scan) -> str:
    """The angles of the user's in ``scan``, in words."""
    named = [
        f"{k}={own.made_by or f'function with {len(own.logs)} values per sensor'}"
        for k, own in scan._own.items()
    ]
    return ", ".join(named) or "none"
