"""Slow drifts: how soon a pipeline notices one, at an equal false alarm rate.

The anomaly kinds of :mod:`tingescan.inject` are short events that end. Wear,
fouling or a slow leak do not end: a signal starts to creep away from normal
and keeps going, often while it is still well inside the range normal data
covers. What matters then is not how high the score peaks but how soon it
crosses the alarm threshold after the drift begins.

:func:`drift_delay` measures exactly that. Normal data is split in time, as in
:func:`tingescan.search`. Each candidate is fitted on the first part. Into
copies of the second part, a drift is injected that starts at a random time,
ramps linearly to ``cap`` normal spreads over ``duration`` samples, and then
stays there until the end (:func:`inject_drift`). The delay is the number of
samples from the start of the drift to the first alarm, or a miss when there
is none within ``horizon`` samples.

**Equal false alarms.** For each drift, a candidate's threshold is set on its
scores of the second part *without* drift, leaving out the stretch the drift
is scored on: the highest of the remaining scores by default
(``false_alarm=0``), or the score they exceed at the given rate. So every
candidate alarms about equally often on drift-free data (equally up to how
many scores its warm-up leaves), and the threshold never sees the noise it
is then tested against (setting it on that same stretch
lets a drift of almost nothing "detect" itself whenever the noise sat close
to the maximum). A rate that looks small per sample is not small per drift:
at 0.5 %, white noise scored raw crosses the threshold about three times in
600 samples.

**Chance.** Even out of sample, drift-free data sometimes crosses the
threshold within the horizon. :attr:`DriftReport.chance` is how often that
happens at the same start times, and :meth:`DriftReport.overall` counts only
what a candidate does beyond it, so a candidate whose scores wander does not
win on its false alarms.

**Look-ahead.** A transform that uses data after a time to score it, such as
cycle alignment, lets a drift move scores before it starts
(:meth:`~tingescan.base.Transform.reach`). Such a score is known only once the
data it uses has arrived, so the delay is counted from when the alarm could
have been raised: alarm time plus the look-ahead.

**Persistence.** With ``persist > 1`` an alarm needs that many scores in a
row above the threshold. The threshold is then set on the running minimum of
``persist`` scores, so equal false alarms still means equal *alarms*, not
equal single crossings, which smooth scores would string together more
easily.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan._scaling import location_scale
from tingescan.base import Detector, Transform, as_bundle
from tingescan.inject import Injected
from tingescan.pipeline import Pipeline
from tingescan.search import _dilate, data_period, default_candidates, score_context, score_reach

MIN_REST = 30  # fewer drift-free scores than this behind a threshold draw a warning
DEFAULT_FALSE_ALARM = 0.0  # the threshold is the highest score of the data without drift


def inject_drift(
    X: ArrayLike,
    start: int,
    duration: int,
    cap: float = 2.0,
    series: int = 0,
    sign: float = 1.0,
    spread: float | None = None,
) -> Injected:
    """A copy of ``X`` with a drift on one series from ``start`` to the end.

    The drift ramps linearly from 0 at ``start`` to ``cap`` spreads at
    ``start + duration`` and holds there, so unlike the ``drift`` kind of
    :func:`tingescan.inject` it never jumps back. ``spread`` defaults to the
    series' spread in ``X`` as the pipeline measures it (the scaled MAD, or
    its fallback). The single event is ``(start, n, series)``.
    """
    data = as_bundle(X).copy()
    n, n_series = data.shape
    if not 0 <= start < n:
        raise ValueError(f"start {start} is outside the data (0 to {n - 1})")
    if duration < 1:
        raise ValueError("duration must be at least 1")
    if not 0 <= series < n_series:
        raise ValueError(f"series {series} does not exist (the data has {n_series})")
    if spread is None:
        spread = float(location_scale(data[:, [series]])[1][0])
    ramp = np.minimum(np.arange(n - start) / duration, 1.0) * cap * spread
    data[start:, series] += np.sign(sign or 1.0) * ramp
    labels = np.zeros(n, dtype=bool)
    labels[start:] = True
    return Injected(data, labels, [(start, n, series)], "drift_onset")


def first_alarm(
    scores: NDArray[np.float64], threshold: float, start: int, horizon: int, persist: int = 1
) -> int | None:
    """Samples from ``start`` to the first alarm, or None if there is none within ``horizon``.

    An alarm is ``persist`` consecutive scores above ``threshold``; its time is
    the last of them, and the run may begin before ``start``. NaN scores never
    alarm.
    """
    if persist < 1:
        raise ValueError("persist must be at least 1")
    s = running_min(np.asarray(scores, dtype=np.float64), persist)[start : start + horizon]
    hits = np.flatnonzero(np.nan_to_num(s, nan=-np.inf) > threshold)
    return int(hits[0]) if hits.size else None


def running_min(scores: NDArray[np.float64], persist: int) -> NDArray[np.float64]:
    """The lowest of the last ``persist`` scores at each time (NaN if any of them is NaN).

    A score above a threshold here means ``persist`` scores in a row above it.
    """
    s = np.asarray(scores, dtype=np.float64)
    if persist <= 1:
        return s.copy()
    out = np.full(len(s), np.nan)
    if len(s) < persist:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(s, persist)
    with np.errstate(invalid="ignore"):
        out[persist - 1 :] = windows.min(axis=1)  # NaN propagates through min
    return out


def equal_rate_threshold(scores: NDArray[np.float64], false_alarm: float) -> float:
    """The threshold the non-NaN ``scores`` exceed in a ``false_alarm`` share of times.

    ``false_alarm=0`` gives their maximum.
    """
    if not 0.0 <= false_alarm < 1.0:
        raise ValueError("false_alarm must be in [0, 1)")
    s = np.asarray(scores, dtype=np.float64)
    s = s[~np.isnan(s)]
    if s.size == 0:
        raise ValueError("no scores to set a threshold on")
    return float(np.quantile(s, 1.0 - false_alarm, method="higher"))


@dataclass
class DriftReport:
    """Result of :func:`drift_delay`. Candidates are identified by their ``repr``.

    ``delays[label][duration]`` lists one delay in samples per injected drift,
    ``nan`` for a miss. ``clean_delays[label][duration]`` lists the same for
    the data without drift at the same start times and thresholds, so
    ``chance[label]`` (the share of those with an alarm) is how often a
    detection needs no drift at all. ``lookahead[label]`` is the samples
    added to each delay for a transform that scores a time with later data.
    """

    candidates: dict[str, Transform]
    durations: list[int]
    delays: dict[str, dict[int, list[float]]]
    clean_delays: dict[str, dict[int, list[float]]]
    horizon: int
    cap: float
    false_alarm: float
    persist: int
    skipped: dict[str, str]
    lookahead: dict[str, int] = field(default_factory=dict)
    detector: Detector | None = field(repr=False, default=None)

    @property
    def chance(self) -> dict[str, float]:
        """Per candidate, the share of start times at which drift-free data alarms anyway."""
        return {lb: _hit_rate(rows) for lb, rows in self.clean_delays.items()}

    def detection_rate(self, label: str, duration: int) -> float:
        d = np.asarray(self.delays[label][duration])
        return float(np.mean(~np.isnan(d))) if d.size else float("nan")

    def median_delay(self, label: str, duration: int) -> float:
        """Median delay, misses counted as later than any detection; inf if half or more miss."""
        d = np.asarray(self.delays[label][duration], dtype=np.float64)
        if d.size == 0:
            return float("nan")
        return float(np.median(np.where(np.isnan(d), np.inf, d)))

    def drift_at_alarm(self, label: str, duration: int) -> float:
        """Median drift reached at the alarm, in spreads (misses as more than ``cap``)."""
        delay = self.median_delay(label, duration)
        if math.isinf(delay) or math.isnan(delay):
            return delay
        return min(delay / duration, 1.0) * self.cap

    def raw_overall(self, label: str) -> float:
        """Mean of ``1 - delay / horizon`` over every drift and duration; a miss counts 0."""
        return self._timeliness(self.delays[label])

    def overall(self, label: str) -> float:
        """How much sooner than chance the drifts are caught: 1 at once, 0 no better than chance.

        ``(raw - chance) / (1 - chance)``, with ``raw`` from :meth:`raw_overall`
        and ``chance`` the same measure on the data without drift. Negative
        when the drift delays alarms the data would raise anyway.
        """
        raw = self.raw_overall(label)
        base = self._timeliness(self.clean_delays[label])
        if math.isnan(raw) or math.isnan(base) or base >= 1.0:
            return float("nan")
        return (raw - base) / (1.0 - base)

    def _timeliness(self, rows: dict[int, list[float]]) -> float:
        values = [
            0.0 if math.isnan(d) else 1.0 - d / self.horizon for ds in rows.values() for d in ds
        ]
        return float(np.mean(values)) if values else float("nan")

    @property
    def ranking(self) -> list[str]:
        """Candidates, earliest warning beyond chance first."""

        def key(label: str) -> float:
            value = self.overall(label)
            return -(value if not math.isnan(value) else -np.inf)

        return sorted(self.delays, key=key)

    def best(self, min_overall: float = 0.0) -> str:
        """The top-ranked candidate, or ``Raw()`` when none beats chance by more than
        ``min_overall`` (ties keep the order the candidates were given in).

        Without ``Raw()`` among the candidates, the top-ranked one is returned
        even then; check :meth:`overall` before relying on it. A pipeline with
        it and the detector the report used:
        ``tg.Pipeline([report.candidates[report.best()]], detector=report.detector)``.
        """
        label = self.ranking[0]
        if not self.overall(label) > min_overall and "Raw()" in self.candidates:
            return "Raw()"
        return label

    def table(self) -> str:
        """Median delay (detection rate) per candidate and drift duration, as Markdown."""
        head = ["candidate", *[f"{d} samples" for d in self.durations], "chance", "overall"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        chance = self.chance
        for label in self.ranking:
            cells = [f"`{label}`"]
            for d in self.durations:
                delay = self.median_delay(label, d)
                shown = f">{self.horizon}" if math.isinf(delay) else _fmt(delay, 0)
                cells.append(f"{shown} ({100 * self.detection_rate(label, d):.0f} %)")
            cells += [f"{100 * chance[label]:.0f} %", _fmt(self.overall(label), 2)]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.table()


def drift_delay(
    X: ArrayLike,
    detector: Detector | None = None,
    candidates: Sequence[Transform] | None = None,
    durations: Sequence[int] | None = None,
    cap: float = 2.0,
    false_alarm: float = DEFAULT_FALSE_ALARM,
    n_events: int = 20,
    horizon: int | None = None,
    persist: int = 1,
    fit_fraction: float = 0.6,
    seed: int | None = 0,
    exclude: ArrayLike | None = None,
) -> DriftReport:
    """Rank transforms by how soon they notice a slow drift, at an equal false alarm rate.

    See the module documentation for how thresholds, chance, look-ahead and
    persistence are handled.

    Parameters
    ----------
    X : array of shape (n_times, n_series)
        Normal data, in time order.
    detector : Detector or None
        Detector behind every candidate (default :class:`~tingescan.ZScore`).
    candidates : list of Transform or None
        Default: :func:`~tingescan.default_candidates` of the fitted part.
    durations : list of int or None
        Samples each drift takes to reach ``cap`` spreads: the smaller, the
        steeper. Default: a quarter, a half and all of ``horizon``.
    cap : float
        Size the drift levels off at, in normal spreads (as the pipeline
        measures them on the fitted part) of the series it is put on. The
        default of 2 keeps it inside the range normal data covers.
    false_alarm : float
        Share of times the drift-free data outside the scored stretch alarms
        at each candidate's threshold, the same for every candidate. 0
        (default) puts the threshold at the highest of those scores.
    n_events : int
        Drifts per duration. Each goes into its own copy of the checked part,
        at a random start time and on a random series, with a random sign. All
        candidates see the same drifts, and the drifts of one duration do not
        depend on the other durations. The range of start times does depend on
        the longest warm-up among the candidates.
    horizon : int or None
        Samples after a drift starts within which an alarm counts. Default:
        half of the checked part after the longest warm-up and look-ahead.
    persist : int
        Consecutive scores above the threshold that make an alarm.
    fit_fraction : float
        Share of ``X`` (from the start) used to fit each candidate.
    seed : int or None
        Seed for start times, series and signs.
    exclude : boolean array of shape (n_times,) or None
        Times whose scores should not count, such as the joins of separate
        recordings put end to end. Their scores, and those of every time a
        candidate's reaction to them reaches, are ignored when setting
        thresholds and never alarm; a drift may still run across them.
    """
    if not 0.0 <= false_alarm < 1.0:
        raise ValueError("false_alarm must be in [0, 1)")
    if persist < 1:
        raise ValueError("persist must be at least 1")
    if n_events < 1:
        raise ValueError("n_events must be at least 1")
    data = as_bundle(X)
    n, n_series = data.shape
    n_fit = int(n * fit_fraction)
    fit_part, check = data[:n_fit], data[n_fit:]
    if len(check) < 4:
        raise ValueError("too little data after the fitted part")
    if candidates is None:
        candidates = default_candidates(fit_part, period=data_period(fit_part))
    labels_of = {repr(c): c for c in candidates}
    if len(labels_of) != len(candidates):
        raise ValueError("candidates must differ in type or parameters")
    _, spread = location_scale(fit_part)
    ignore = np.zeros(n, dtype=bool)
    if exclude is not None:
        ignore = np.asarray(exclude, dtype=bool)
        if ignore.shape != (n,):
            raise ValueError(f"exclude must have one value per time ({n}), got {ignore.shape}")

    fitted: dict[str, Pipeline] = {}
    contexts: dict[str, np.ndarray] = {}
    clean: dict[str, np.ndarray] = {}
    warmups: dict[str, int] = {}
    lookahead: dict[str, int] = {}
    lag: dict[str, int] = {}  # samples after a time whose (held) scores still use it
    blinds: dict[str, np.ndarray] = {}
    skipped: dict[str, str] = {}
    for label, cand in labels_of.items():
        pipe = Pipeline([copy.deepcopy(cand)], detector=copy.deepcopy(detector))
        try:
            pipe.fit(fit_part)
            fit_scores = pipe.score(fit_part)
            started = ~np.isnan(fit_scores)
            warmup = int(np.argmax(started)) if started.any() else n_fit
            lead = min(n_fit, score_context(pipe.steps_[0][1], warmup))
            context = fit_part[n_fit - lead :]
            blind = _dilate(ignore, *score_reach(pipe.steps_[0][1]))[n_fit:]
            scores = running_min(_masked(_score_after(pipe, context, check), blind), persist)
        except (ValueError, RuntimeError) as exc:
            skipped[label] = str(exc)
            continue
        ok = ~np.isnan(scores)
        if ok.sum() < 2:
            skipped[label] = "no scores left after the warm-up"
            continue
        fitted[label], contexts[label], clean[label] = pipe, context, scores
        blinds[label] = blind
        warmups[label] = int(np.argmax(ok))
        before, after = score_reach(pipe.steps_[0][1])
        lookahead[label], lag[label] = max(0, int(before)), max(0, int(after)) + persist - 1
    if not fitted:
        raise ValueError(f"no candidate could be fitted: {skipped}")

    first = max(warmups[lb] + lookahead[lb] for lb in fitted) + 1  # earliest start time
    room = len(check) - first
    if horizon is None:
        horizon = max(1, room // 2)
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if room - horizon < 1:
        raise ValueError(
            f"horizon {horizon} leaves no room for drift start times in the {room} samples "
            "after the warm-up; use more data, a smaller fit_fraction or a shorter horizon"
        )
    if durations is None:
        durations = sorted({max(1, horizon // 4), max(1, horizon // 2), horizon})
    durations = [int(d) for d in durations]
    if min(durations) < 1:
        raise ValueError("durations must be at least 1")
    if len(set(durations)) != len(durations):
        raise ValueError("durations must differ")

    delays: dict[str, dict[int, list[float]]] = {lb: {d: [] for d in durations} for lb in fitted}
    clean_delays: dict[str, dict[int, list[float]]] = {
        lb: {d: [] for d in durations} for lb in fitted
    }
    for duration in durations:
        rng = np.random.default_rng(None if seed is None else [seed, duration])
        starts = rng.integers(first, len(check) - horizon + 1, size=n_events)
        which = rng.integers(n_series, size=n_events)
        signs = rng.choice([-1.0, 1.0], size=n_events)
        for a, s, sign in zip(starts, which, signs, strict=True):
            a = int(a)
            drifted = inject_drift(check, a, duration, cap, int(s), float(sign), float(spread[s])).X
            for label, pipe in fitted.items():
                ahead = lookahead[label]
                # the scores the drift can move within the horizon, and those that
                # still use data from that stretch, stay out of the threshold
                lo, hi = a - ahead, a + horizon + lag[label]
                rest = np.r_[clean[label][: max(0, lo - persist + 1)], clean[label][hi:]]
                if np.count_nonzero(~np.isnan(rest)) < MIN_REST:
                    warnings.warn(
                        f"{label}: its threshold rests on fewer than {MIN_REST} drift-free "
                        "scores; use more data or a shorter horizon",
                        stacklevel=2,
                    )
                threshold = equal_rate_threshold(rest, false_alarm)
                scores = running_min(
                    _masked(_score_after(pipe, contexts[label], drifted), blinds[label]), persist
                )
                for target, values in ((delays, scores), (clean_delays, clean[label])):
                    hit = first_alarm(values, threshold, lo, horizon)
                    target[label][duration].append(np.nan if hit is None else float(hit))
    return DriftReport(
        candidates={lb: labels_of[lb] for lb in fitted},
        durations=durations,
        delays=delays,
        clean_delays=clean_delays,
        horizon=int(horizon),
        cap=cap,
        false_alarm=false_alarm,
        persist=persist,
        skipped=skipped,
        lookahead=lookahead,
        detector=detector,
    )


def _hit_rate(rows: dict[int, list[float]]) -> float:
    values = [d for ds in rows.values() for d in ds]
    return float(np.mean([not math.isnan(d) for d in values])) if values else float("nan")


def _masked(scores: np.ndarray, blind: np.ndarray) -> np.ndarray:
    if not blind.any():
        return scores
    out = scores.copy()
    out[blind] = np.nan
    return out


def _score_after(pipe: Pipeline, context: np.ndarray, X: np.ndarray) -> np.ndarray:
    if len(context) == 0:
        return pipe.score(X)
    return pipe.score(np.vstack([context, X]))[len(context) :]


def _fmt(value: float, digits: int) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"
