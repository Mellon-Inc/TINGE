"""Transform search: which transforms make which kinds of anomaly visible in your data.

It measures every candidate transform against anomalies injected into normal
data, so that you can read which transform reacts to what. To detect, start
from :class:`~tingescan.Pipeline` with its default transforms
(:func:`~tingescan.default_transforms`); the search can show what those react
to when they are passed as candidates.

Three yardsticks:

* **Synthetic anomalies.** Normal data is split in time. Each candidate is
  fitted on the first part; anomalies of each kind (see :mod:`tingescan.inject`)
  are injected into the second part, which is scored as a continuation of the
  first (see :func:`score_context`). For each event, the candidate's highest
  score within ``margin`` samples of it is compared with the highest score of
  every equally wide stretch of the second part without injections (see
  :func:`tingescan._metrics.event_auc`; 0.5 is chance, 1 is perfect). Equal
  widths keep this fair between transforms that react briefly and ones that
  react for a whole window, and taking the normal stretches from the clean
  data keeps a long window's lingering reaction to an event out of them.
  Events that one candidate's reaction to another could reach are injected
  into separate copies, so no event's peak holds part of another's.
  This gives the sensitivity table: candidate x anomaly kind.
* **Normal stability.** On the second part without injections, the share of
  times scoring above the 99.5th percentile of the first part. Close to 0.5 %
  means the candidate behaves the same on new normal data; much more means
  false alarms. A candidate that pools a window of ``w`` samples moves its
  scores in stretches of about ``w``, so the second part holds only about
  ``n / w`` independent stretches and the share varies by chance far more
  than for a sample-by-sample transform. The same holds for scores that move
  in stretches for other reasons, such as forecast residuals of cycles that
  vary from one to the next. Only the share beyond what chance reaches on
  white noise with a matching window counts as false alarms (see
  :func:`chance_window`, :func:`chance_alarm_rate` and
  :meth:`SearchReport.stability`).
* **Known anomalies** (optional). Time ranges the user already knows to be
  abnormal, e.g. from maintenance logs; scored the same way on all of ``X``
  with the candidate fitted on the first part. Known anomalies inside the
  first part are part of what the candidate is fitted on, so they are best
  placed in the second part.

Order of the table (:attr:`SearchReport.ranking`): by the known anomalies
when given; otherwise by the mean synthetic AUC, discounted by false alarms
beyond chance (:meth:`SearchReport.overall`).
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from tingescan._metrics import event_auc, event_shares
from tingescan._period import autocorrelation, data_period
from tingescan.align import CycleAligner
from tingescan.base import Detector, Transform, as_bundle
from tingescan.chain import Chain, output_spacing
from tingescan.inject import KINDS, inject
from tingescan.pipeline import Pipeline
from tingescan.transforms import (
    BandPower,
    ForecastResidual,
    Raw,
    RollingCorr,
    Slope,
    WindowStats,
)

if TYPE_CHECKING:
    from tingescan.early import DriftReport

NOMINAL_ALARM_RATE = 0.005  # the threshold is the 99.5th percentile of the fitted part
ALARM_PENALTY = 10.0  # stability reaches 0 at about 10 % false alarms beyond chance
CHANCE_QUANTILE = 0.977  # chance reaches this many false alarms in 1 run of 44 (about 2 sigma)
_SIM_RUNS = 2000  # reference runs behind chance_alarm_rate
_SIM_WINDOW, _SIM_MAX_LENGTH = 32, 8000  # longer windows and data are simulated scaled down


def default_candidates(X: ArrayLike, period: int | None = None) -> list[Transform]:
    """A small grid of transforms with windows sized to the data.

    Windows are set from the period when the data repeats (a quarter, one and
    a few periods), otherwise from fixed short and long sizes, and capped at an
    eighth of the data. Cycle alignment and the seasonal forecast residual are
    included only for repeating data, the correlation transform only for two
    or more series. Candidates the cap makes identical are listed once.
    """
    data = as_bundle(X)
    n, n_series = data.shape
    period = data_period(data) if period is None else period
    cap = max(8, n // 8)  # keep windows well inside the data

    def w(size: float) -> int:
        return int(min(max(size, 8), cap))

    def odd(size: float) -> int:
        k = w(size)
        return k if k % 2 else k + 1

    short, long = (period / 4, period) if period > 1 else (16, 64)
    cands: list[Transform] = [
        Raw(),
        Slope(window=odd(short), orders=(1, 2)),
        Slope(window=odd(long), orders=(1, 2)),
        BandPower(window=w(max(long, 32)), n_bands=min(8, w(max(long, 32)) // 2)),
        WindowStats(window=w(short), stats=("mean", "std", "ptp")),
        WindowStats(window=w(long), stats=("mean", "std", "skew", "kurtosis", "ptp")),
    ]
    if n_series >= 2:
        cands += [
            RollingCorr(window=w(max(long, 20)), pairs=n_series <= 8),
            RollingCorr(window=w(3 * max(long, 20)), pairs=n_series <= 8),
        ]
    if period > 1:
        cands += [
            ForecastResidual(horizon=max(1, period // 4)),
            CycleAligner(period=period),
            Chain(CycleAligner(period=period), WindowStats(window=w(period / 10), stats=("mean",))),
        ]
    return list({repr(c): c for c in cands}.values())


def score_window(t: Transform) -> int:
    """How many consecutive normal scores of a pipeline built on ``t`` share their input.

    The transform's ``window`` (1 when it has none, as for :class:`Raw`, a
    forecast residual or cycle alignment, whose outputs each move with one new
    sample), composed along a :class:`Chain` in the rows of the step before,
    plus the samples a pipeline holds each output row for (``step - 1``).
    Scores this close together move together, which is what makes the share
    of false alarms vary by chance (see :meth:`SearchReport.stability`).
    """
    steps = t.steps if isinstance(t, Chain) else [t]
    length, spacing = 1, 1
    for step in steps:
        window = getattr(step, "window", 1)
        if not isinstance(window, (int, np.integer)) or window < 1:
            window = 1  # e.g. a user transform that picks its window itself
        length += (int(window) - 1) * spacing
        spacing *= output_spacing(step)
    return length + spacing - 1


def autocorrelation_time(scores: np.ndarray) -> float:
    """Integrated autocorrelation time of a stretch of scores, at least 1.

    ``1 + 2 * (sum of the autocorrelations)``, summed with Geyer's initial
    monotone sequence: autocorrelations are added in pairs of neighbouring
    lags while the pairs are positive and keep falling, which stops the sum at
    the first oscillation or noise rather than at a lag that depends on the
    sum itself. The result is averaged over the two halves of the stretch, so
    that slow movement that only part of the fitted scores show counts less.
    The absolute moving sum of white noise over ``w`` samples gives about
    0.6 ``w``, a little less on short series (0.56 ``w`` for ``w = 100`` on
    1,500 samples).
    """
    s = np.asarray(scores, dtype=np.float64)
    if len(s) < 6:
        return _geyer_time(s)
    half = len(s) // 2
    moving = [h for h in (s[:half], s[half:]) if np.ptp(h) > 0]  # a flat half says nothing
    if not moving:
        return 1.0
    return float(np.mean([_geyer_time(h) for h in moving]))


def _geyer_time(s: np.ndarray) -> float:
    if len(s) < 3 or np.ptp(s) == 0:
        return 1.0
    acf = autocorrelation(s)
    m = len(acf) // 2
    pairs = acf[0 : 2 * m : 2] + acf[1 : 2 * m : 2]
    negative = np.flatnonzero(~(pairs > 0))
    if negative.size:
        pairs = pairs[: negative[0]]
    tau = 2.0 * np.minimum.accumulate(pairs).sum() - 1.0
    return max(1.0, float(tau))


def chance_window(t: Transform, fit_scores: np.ndarray, cap: int) -> int:
    """The window of the white-noise reference that :func:`chance_alarm_rate` gets.

    :func:`score_window`, or twice the autocorrelation time of the fitted
    part's normal scores when that is longer: a forecast residual, cycle
    alignment or raw values of autocorrelated data have no window but can move
    in long stretches too. The reference's own autocorrelation time is about
    0.6 of its window (see :func:`autocorrelation_time`), so a windowed
    candidate's measured window comes out a little over its own. The measured
    part is capped at ``cap``, so that slow wandering cannot excuse any share
    of false alarms.
    """
    measured = min(math.ceil(2.0 * autocorrelation_time(fit_scores)), cap)
    return max(score_window(t), measured)


def _longest_run(values: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The longest stretch of consecutive ``values`` where ``ok`` holds."""
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    if edges.size == 0:
        return values[:0]
    starts, ends = edges[0::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return values[starts[k] : ends[k]]


def chance_alarm_rate(window: int, n_fit: int, n_check: int) -> float:
    """False alarms beyond the nominal 0.5 % that chance alone reaches.

    Scores that move in stretches of ``window`` samples cross the threshold in
    stretches too, so the share of the ``n_check`` checked scores above it
    varies by chance far more than for sample-by-sample scores; and the
    threshold, a percentile of ``n_fit`` scores, is uncertain itself. This
    repeats the measurement on a reference without anomalies: the absolute
    moving sum of white noise over ``window`` samples, with ``n_fit`` scores to
    set the threshold and ``n_check`` to count false alarms on. It returns how
    far the :data:`CHANCE_QUANTILE` of the reference's false-alarm share lies
    above 0.5 %. With 3,600 fitted and 2,400 checked scores, that is about
    0.5 % for raw scores and 10 % for a 200-sample window.

    To keep this fast, windows over :data:`_SIM_WINDOW` samples are simulated
    scaled down together with the data, which keeps the number of independent
    stretches, and so is data longer than :data:`_SIM_MAX_LENGTH`. Both tend to
    make the allowance slightly wider. Deterministic.
    """
    if window < 1 or n_fit < 1 or n_check < 1:
        return 0.0
    scale = min(1.0, _SIM_WINDOW / window, _SIM_MAX_LENGTH / (n_fit + n_check))
    return _chance_alarm_rate(
        max(1, round(window * scale)), max(1, round(n_fit * scale)), max(1, round(n_check * scale))
    )


@functools.lru_cache(maxsize=512)
def _chance_alarm_rate(window: int, n_fit: int, n_check: int) -> float:
    rng = np.random.default_rng(0)
    length = n_fit + n_check + window - 1
    batch = max(1, min(_SIM_RUNS, 1_000_000 // length))
    shares = []
    for start in range(0, _SIM_RUNS, batch):
        runs = min(batch, _SIM_RUNS - start)
        noise = rng.standard_normal((runs, length))
        sums = np.concatenate([np.zeros((runs, 1)), np.cumsum(noise, axis=1)], axis=1)
        scores = np.abs(sums[:, window:] - sums[:, :-window])
        threshold = np.quantile(scores[:, :n_fit], 1 - NOMINAL_ALARM_RATE, axis=1)
        shares.append(np.mean(scores[:, n_fit:] > threshold[:, None], axis=1))
    reached = float(np.quantile(np.concatenate(shares), CHANCE_QUANTILE))
    return max(0.0, reached - NOMINAL_ALARM_RATE)


def score_context(t: Transform, warmup: int) -> int:
    """Samples of the fitted part to put before the checked part when scoring it.

    The checked part is scored as a continuation of the fitted part, the way a
    pipeline running over the whole series scores it: ``warmup`` samples (as
    many as the fitted part's scores stayed NaN for) so that every window is
    full, and two cycles for cycle alignment (``cycle_length_`` of any step),
    so that the first cycle is not cut off at the split. Scored on its own, the
    checked part started with a partial cycle, and a cycle aligner put most of
    its false alarms there.
    """
    steps = t.steps if isinstance(t, Chain) else [t]
    cycle = max(float(getattr(step, "cycle_length_", 0.0) or 0.0) for step in steps)
    return warmup + math.ceil(2 * cycle)


def _score_after(pipe: Pipeline, context: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Scores of ``X`` with ``context`` scored before it, then dropped."""
    if len(context) == 0:
        return pipe.score(X)
    return pipe.score(np.vstack([context, X]))[len(context) :]


def score_reach(t: Transform) -> tuple[int, int]:
    """How far a change at one time moves the scores of a pipeline built on ``t``.

    The transform's :meth:`~tingescan.base.Transform.reach`, plus the samples a
    pipeline holds each output row for until the next one (``step - 1``).
    """
    before, after = t.reach()
    return before, after + output_spacing(t) - 1


@dataclass
class SearchReport:
    """Result of :func:`search`. Candidates are identified by their ``repr``."""

    candidates: dict[str, Transform]
    kinds: list[str]
    sensitivity: dict[str, dict[str, float]]
    false_alarm: dict[str, float]
    known: dict[str, float] | None
    skipped: dict[str, str]
    detector: Detector | None = field(repr=False, default=None)
    n_events: int = 0
    length: int = 0
    chance_alarm: dict[str, float] = field(default_factory=dict)

    def stability(self, label: str) -> float:
        """1 up to the false alarms chance explains, falling linearly to 0 about 10 % above.

        Chance is the nominal 0.5 % plus :attr:`chance_alarm` for the candidate
        (see :func:`chance_alarm_rate`): wider for candidates whose scores move
        in long stretches, so a long window is not penalized for the luck of a
        few stretches, while a candidate that alarms well beyond it still is.
        """
        allowed = NOMINAL_ALARM_RATE + self.chance_alarm.get(label, 0.0)
        excess = (self.false_alarm[label] - allowed) / (1 - NOMINAL_ALARM_RATE)
        return float(1.0 - min(1.0, max(0.0, ALARM_PENALTY * excess)))

    def overall(self, label: str) -> float:
        """Mean synthetic AUC over the kinds, times :meth:`stability`."""
        aucs = [v for v in self.sensitivity[label].values() if not math.isnan(v)]
        mean = float(np.mean(aucs)) if aucs else float("nan")
        return mean * self.stability(label)

    @property
    def ranking(self) -> list[str]:
        """Candidates in the order of :meth:`table`: by the AUC on the known
        anomalies when there are any, otherwise by :meth:`overall`."""

        def key(label: str) -> tuple[float, float]:
            known = self.known.get(label, float("nan")) if self.known else float("nan")
            overall = self.overall(label)
            return (
                -(known if not math.isnan(known) else -1.0),
                -(overall if not math.isnan(overall) else -1.0),
            )

        return sorted(self.sensitivity, key=key)

    def recommended(self, min_auc: float = 0.7) -> dict[str, str]:
        """For each anomaly kind, the candidate that reveals it best (AUC x stability).

        Kinds no candidate reveals with an AUC of at least ``min_auc`` are left out.

        Experimental as a way to choose transforms for detection. The injected
        events depend on ``seed``, and with another seed another candidate
        often wins. In the TSB-AD benchmark (``benchmarks/tsb_ad``), the search
        picked candidates with ZScore, and pipelines of the recommended
        candidates were scored with ZScore and the benchmark's IForest and PCA
        on TSB-AD-U and TSB-AD-M. Against the transforms
        :func:`~tingescan.default_transforms` builds, sized by TSB-AD's window
        of the whole series (the ``fixed`` condition), none of these six scored
        significantly higher (Wilcoxon signed-rank test on VUS-PR per series,
        Holm's correction over the six). Four scored significantly lower: all
        three detectors on TSB-AD-M and PCA on TSB-AD-U. With ZScore and
        IForest on TSB-AD-U the differences were not significant. Start from
        the default transforms. To try the recommended ones anyway, with the
        detector the search used::

            labels = list(dict.fromkeys(report.recommended().values())) or report.ranking[:1]
            transforms = [report.candidates[label] for label in labels]
            pipe = tg.Pipeline(transforms, detector=report.detector)

        With known ``events``, ``report.ranking[0]`` is the candidate that
        reveals them best.
        """
        picks = {}
        for kind in self.kinds:
            best, best_value = None, -1.0
            for label, row in self.sensitivity.items():
                auc = row.get(kind, float("nan"))
                if math.isnan(auc) or auc < min_auc:
                    continue
                value = auc * self.stability(label)
                if value > best_value:
                    best, best_value = label, value
            if best is not None:
                picks[kind] = best
        return picks

    def table(self) -> str:
        """The sensitivity table as Markdown, in :attr:`ranking` order: one row per
        candidate the search could score (the others, with the reason, are in
        :attr:`skipped`), with its AUC for each anomaly kind (0.5 is chance),
        the share of false alarms on normal data, :meth:`overall`, and the AUC
        on known anomalies when there are any."""
        head = ["candidate", *self.kinds, "false alarms", "overall"]
        if self.known:
            head.append("known")
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for label in self.ranking:
            cells = [f"`{label}`"]
            cells += [_fmt(self.sensitivity[label].get(k, float("nan"))) for k in self.kinds]
            cells += [f"{100 * self.false_alarm[label]:.1f} %", _fmt(self.overall(label))]
            if self.known:
                cells.append(_fmt(self.known.get(label, float("nan"))))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.table()


_EVENT_DEFAULTS: dict[str, Any] = {
    "kinds": None,
    "n_events": 5,
    "repeats": 1,
    "length": None,
    "strengths": (0.25, 0.5, 1.0),
    "margin": None,
}


@overload
def search(
    X: ArrayLike,
    events: Sequence[tuple[int, int]] | None = ...,
    detector: Detector | None = ...,
    candidates: Sequence[Transform] | None = ...,
    kinds: Sequence[str] | None = ...,
    n_events: int = ...,
    repeats: int = ...,
    length: int | None = ...,
    strengths: Sequence[float] = ...,
    margin: int | None = ...,
    fit_fraction: float = ...,
    seed: int | None = ...,
    target: Literal["events"] = ...,
    drift_options: Mapping[str, Any] | None = ...,
) -> SearchReport: ...


@overload
def search(
    X: ArrayLike,
    events: Sequence[tuple[int, int]] | None = ...,
    detector: Detector | None = ...,
    candidates: Sequence[Transform] | None = ...,
    kinds: Sequence[str] | None = ...,
    n_events: int = ...,
    repeats: int = ...,
    length: int | None = ...,
    strengths: Sequence[float] = ...,
    margin: int | None = ...,
    fit_fraction: float = ...,
    seed: int | None = ...,
    *,
    target: Literal["drift"],
    drift_options: Mapping[str, Any] | None = ...,
) -> DriftReport: ...


def search(
    X: ArrayLike,
    events: Sequence[tuple[int, int]] | None = None,
    detector: Detector | None = None,
    candidates: Sequence[Transform] | None = None,
    kinds: Sequence[str] | None = None,
    n_events: int = 5,
    repeats: int = 1,
    length: int | None = None,
    strengths: Sequence[float] = (0.25, 0.5, 1.0),
    margin: int | None = None,
    fit_fraction: float = 0.6,
    seed: int | None = 0,
    target: Literal["events", "drift"] = "events",
    drift_options: Mapping[str, Any] | None = None,
) -> SearchReport | DriftReport:
    """Show which transforms reveal which kinds of anomaly in ``X``.

    Read the report's :meth:`~SearchReport.table` to see what each candidate
    reacts to. To see it for the transforms :class:`~tingescan.Pipeline` uses by
    default, pass ``candidates=[tg.Raw(), *tg.default_transforms(X)]``; ``Raw()``
    is the baseline of no transform.

    Parameters
    ----------
    X : array of shape (n_times, n_series)
        Mostly normal data, in time order.
    events : list of (start, end) or None
        Known anomalous time ranges in ``X`` (end exclusive). Their scores, and
        the scores a candidate keeps reacting to them with, are kept out of the
        synthetic and stability yardsticks; they are scored on their own.
    detector : Detector or None
        Detector behind every candidate (default :class:`~tingescan.ZScore`).
    candidates : list of Transform or None
        Default: :func:`default_candidates`.
    kinds : list of str or None
        Anomaly kinds to inject (default: all that apply, see
        :mod:`tingescan.inject`).
    n_events, repeats, length
        Injected events per kind, strength and repeat; number of repeats with
        different positions; event length (default: one period, or 2 % of the
        data).
    strengths : sequence of float
        Sizes of the injected anomalies (see :func:`~tingescan.inject`). The
        sensitivity is the mean over all of them, so it separates transforms
        that catch only large anomalies from those that also catch small ones.
    margin : int or None
        Scores this many samples before or after an event still count as
        detecting it (default: half the event length), for every candidate alike.
    fit_fraction : float
        Share of ``X`` (from the start) used to fit each candidate.
    seed : int or None
        Seed for event positions and sizes.
    target : {"events", "drift"}
        What to search for. ``"events"`` (default) ranks transforms by how well
        they reveal short anomalies, as described above, and returns a
        :class:`SearchReport`. ``"drift"`` is experimental: it ranks them by
        how soon they notice a slow drift that stays inside the normal range,
        at an equal false alarm rate, and returns a
        :class:`~tingescan.DriftReport` (see :func:`~tingescan.drift_delay`). Both
        reports have ``table()`` and ``ranking``. In benchmarks so far, the
        drift ranking gave earlier warnings than raw scores on NASA C-MAPSS
        turbofans but not on the IMS bearings, so check it on your own data
        before relying on it.
    drift_options : mapping or None
        With ``target="drift"`` only: further arguments for
        :func:`~tingescan.drift_delay`, such as ``durations``, ``horizon``,
        ``persist``, ``false_alarm`` or ``n_events``. ``events`` become its
        ``exclude`` mask, and ``detector``, ``candidates``, ``fit_fraction`` and
        ``seed`` are passed on. The arguments that only describe injected short
        events (``kinds``, ``n_events``, ``repeats``, ``length``,
        ``strengths``, ``margin``) must then be left at their defaults; a
        value equal to the default is ignored, so set the number of drifts
        with ``drift_options={"n_events": ...}``. In drift mode only the
        events themselves and the times a candidate's reaction to them reaches
        are kept out, without the extra ``margin`` used for short events.
    """
    if target == "drift":
        return _search_drift(
            X,
            events,
            detector,
            candidates,
            fit_fraction,
            seed,
            drift_options,
            {
                "kinds": kinds,
                "n_events": n_events,
                "repeats": repeats,
                "length": length,
                "strengths": strengths,
                "margin": margin,
            },
        )
    if target != "events":
        raise ValueError(f"target must be 'events' or 'drift', not {target!r}")
    if drift_options is not None:
        raise ValueError("drift_options is only used with target='drift'")
    data = as_bundle(X)
    n, n_series = data.shape
    if events:  # clip to the data, dropping ranges left empty
        clipped = [(max(0, min(n, a)), max(0, min(n, b))) for a, b in events]
        events = [(a, b) for a, b in clipped if b > a]
    ignore = _event_mask(events, n)
    n_fit = int(n * fit_fraction)
    fit_part, check = data[:n_fit], data[n_fit:]
    if kinds is None:
        kinds = [k for k in KINDS if n_series >= 2 or k != "decouple"]
    period = data_period(fit_part)
    if candidates is None:
        candidates = default_candidates(fit_part, period=period)
    if length is None:
        length = period if period > 1 else max(10, n // 50)
    margin_given = margin is not None
    if margin is None:
        margin = max(1, length // 2)
    rng = np.random.default_rng(seed)

    labels_of = {repr(c): c for c in candidates}
    if len(labels_of) != len(candidates):
        raise ValueError("candidates must differ in type or parameters")

    # fit every candidate, score normal data, note warm-ups
    fitted: dict[str, Pipeline] = {}
    false_alarm: dict[str, float] = {}
    chance_alarm: dict[str, float] = {}
    skipped: dict[str, str] = {}
    clean_scores: dict[str, np.ndarray] = {}
    warmups: dict[str, int] = {}
    contexts: dict[str, np.ndarray] = {}
    near_events: dict[str, np.ndarray] = {}
    for label, cand in labels_of.items():
        pipe = Pipeline([copy.deepcopy(cand)], detector=copy.deepcopy(detector))
        try:
            pipe.fit(fit_part)
            fit_scores = pipe.score(fit_part)
            started = ~np.isnan(fit_scores)
            warmup = int(np.argmax(started)) if started.any() else n_fit
            lead = min(n_fit, score_context(pipe.steps_[0][1], warmup))
            context = fit_part[n_fit - lead :]
            check_scores = _score_after(pipe, context, check)
        except (ValueError, RuntimeError) as exc:
            skipped[label] = str(exc)
            continue
        # keep known events, and the stretch a candidate keeps reacting to them, out
        before, after = score_reach(pipe.steps_[0][1])
        near_event = _dilate(ignore, margin + before, margin + after)
        fit_ok = ~np.isnan(fit_scores) & ~near_event[:n_fit]
        if not fit_ok.any():
            skipped[label] = "no normal scores left in the fitted part"
            continue
        threshold = np.quantile(fit_scores[fit_ok], 1 - NOMINAL_ALARM_RATE)
        ok = ~np.isnan(check_scores) & ~near_event[n_fit:]
        false_alarm[label] = float(np.mean(check_scores[ok] > threshold)) if ok.any() else 1.0
        window = chance_window(
            pipe.steps_[0][1], _longest_run(fit_scores, fit_ok), max(8, n_fit // 8)
        )
        chance_alarm[label] = chance_alarm_rate(window, int(fit_ok.sum()), int(ok.sum()))
        warmups[label] = int(np.argmax(~np.isnan(check_scores)))
        contexts[label] = context
        clean_scores[label] = check_scores
        near_events[label] = near_event[n_fit:]
        fitted[label] = pipe
    if not fitted:
        raise ValueError(f"no candidate could be fitted: {skipped}")

    # inject the same events for every candidate, after every warm-up and early
    # enough for the margin after the last event to fit (only the event and its
    # margins are looked at); drop the candidates that leave too little room
    # for even two short events
    read_ahead = 1.0 + 0.5 * max(strengths)  # how far a frequency change reads ahead
    while True:
        warmup = max(warmups[label] for label in fitted)
        region = (warmup + 1, len(check) - margin - 1)
        try:
            n_events, length = _fit_events(region[1] - region[0], n_events, length, read_ahead)
            break
        except ValueError:
            if len(fitted) == 1:
                raise
            worst = max(fitted, key=lambda lb: warmups[lb])
            skipped[worst] = (
                "its warm-up leaves too little normal data after the fitted part to "
                "inject anomalies into"
            )
            del fitted[worst], false_alarm[worst], chance_alarm[worst]
    if not margin_given:
        margin = max(1, length // 2)
    # every candidate sees the same events; an event whose margin a
    # candidate's reaction to another could reach is scored in a copy of its
    # own for that candidate, so that no event's peak holds part of another's
    apart = {label: margin + max(score_reach(p.steps_[0][1])) for label, p in fitted.items()}
    sensitivity: dict[str, dict[str, float]] = {label: {} for label in fitted}
    for kind in kinds:
        per_label: dict[str, list[float]] = {label: [] for label in fitted}
        for strength in [s for s in strengths for _ in range(repeats)]:
            made = _draw_events(check, kind, n_events, length, strength, region, rng)
            for label, pipe in fitted.items():
                shares = []
                for injected_X, spans in _copies(check, made, apart[label]):
                    scores = _score_after(pipe, contexts[label], injected_X)
                    shares += event_shares(
                        scores,
                        spans,
                        margin,
                        exclude=near_events[label],
                        normal=clean_scores[label],
                    )
                per_label[label].append(float(np.mean(shares)) if shares else float("nan"))
        for label, values in per_label.items():
            finite = [v for v in values if not math.isnan(v)]
            sensitivity[label][kind] = float(np.mean(finite)) if finite else float("nan")

    known = None
    if events:
        known = {}
        for label, pipe in fitted.items():
            try:
                scores = pipe.score(data)
            except (ValueError, RuntimeError):
                known[label] = float("nan")
                continue
            reach = score_reach(pipe.steps_[0][1])
            known[label] = event_auc(scores, list(events), margin, reach=reach)

    return SearchReport(
        candidates={label: labels_of[label] for label in fitted},
        kinds=list(kinds),
        sensitivity=sensitivity,
        false_alarm=false_alarm,
        known=known,
        skipped=skipped,
        detector=detector,
        n_events=n_events,
        length=length,
        chance_alarm=chance_alarm,
    )


def _search_drift(
    X: ArrayLike,
    events: Sequence[tuple[int, int]] | None,
    detector: Detector | None,
    candidates: Sequence[Transform] | None,
    fit_fraction: float,
    seed: int | None,
    drift_options: Mapping[str, Any] | None,
    event_args: dict[str, Any],
) -> DriftReport:
    """``search(target="drift")``: hand over to :func:`~tingescan.drift_delay`."""
    from tingescan.early import drift_delay  # early imports this module

    changed = [
        name for name, value in event_args.items() if not _same(value, _EVENT_DEFAULTS[name])
    ]
    if changed:
        raise ValueError(
            f"{', '.join(changed)} only apply to target='events'; "
            "pass drift settings in drift_options"
        )
    options = dict(drift_options or {})
    taken = {"X", "detector", "candidates", "fit_fraction", "seed", "exclude"} & options.keys()
    if taken:
        raise ValueError(
            f"{', '.join(sorted(taken))} must be passed to search() itself, not in drift_options"
        )
    exclude = _event_mask(events, as_bundle(X).shape[0]) if events else None
    return drift_delay(
        X,
        detector=detector,
        candidates=candidates,
        fit_fraction=fit_fraction,
        seed=seed,
        exclude=exclude,
        **options,
    )


def _same(value: Any, default: Any) -> bool:
    if default is None or value is None:
        return value is default
    try:
        if isinstance(default, tuple):
            return tuple(value) == default
        return bool(value == default)
    except (TypeError, ValueError):  # not comparable: certainly not the default
        return False


def _event_mask(events: Sequence[tuple[int, int]] | None, n: int) -> np.ndarray:
    """Boolean mask of the ``(start, end)`` ranges, clipped to ``[0, n)``."""
    mask = np.zeros(n, dtype=bool)
    for a, b in events or []:
        mask[max(0, min(n, a)) : max(0, min(n, b))] = True
    return mask


def _draw_events(
    check: np.ndarray,
    kind: str,
    n_events: int,
    length: int,
    strength: float,
    region: tuple[int, int],
    rng: np.random.Generator,
) -> list[tuple[int, int, int, np.ndarray]]:
    """One event at random in each of ``n_events`` equal slots of ``region``.

    Each is made on the clean data, so it does not depend on the others, and
    returned as ``(start, end, series, values)``.
    """
    lo, hi = region
    slot = (hi - lo) // n_events
    made = []
    for k in range(n_events):
        one = inject(
            check,
            kind,
            n_events=1,
            length=length,
            strength=strength,
            region=(lo + k * slot, lo + (k + 1) * slot),
            seed=rng,
        )
        a, b, s = one.events[0]
        made.append((a, b, s, one.X[a:b, s].copy()))
    return made


def _copies(
    check: np.ndarray, made: list[tuple[int, int, int, np.ndarray]], apart: int
) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """The events (in time order) in as few copies of ``check`` as keep at least
    ``apart`` samples between consecutive events of a copy, as ``(copy, spans)``."""
    copies: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    for a, b, s, values in made:
        room = [c for c in copies if a - c[1][-1][1] >= apart]
        if not room:
            copies.append((check.copy(), []))
        X, spans = room[0] if room else copies[-1]
        X[a:b, s] = values
        spans.append((a, b))
    return copies


def _fit_events(room: int, n_events: int, length: int, read_ahead: float = 2.0) -> tuple[int, int]:
    """Fewer, then shorter, events when the normal data after the warm-up is short.

    Each event needs a slot of ``read_ahead * length + 1`` samples (a frequency
    change reads ahead of its segment), and ``read_ahead`` is at least 2. At
    least two events of five samples are needed.
    """
    factor = max(2.0, read_ahead)
    fits = int(room // (math.ceil(factor * length) + 1))
    if fits >= n_events:
        return n_events, length
    if fits >= 2:
        return fits, length
    shorter = int((room // 2 - 1) // factor)
    if shorter < 5:
        raise ValueError(
            f"only {max(room, 0)} samples of normal data are left after the longest "
            "candidate's warm-up; use more data, a smaller fit_fraction, or candidates "
            "with shorter windows"
        )
    return 2, shorter


def _dilate(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    """Extend every True span of ``mask`` by ``before`` samples earlier and ``after`` later."""
    n = len(mask)
    counts = np.r_[0, np.cumsum(mask.astype(np.int64))]
    t = np.arange(n)
    return (counts[np.minimum(n, t + before + 1)] - counts[np.maximum(0, t - after)]) > 0


def _fmt(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.2f}"
