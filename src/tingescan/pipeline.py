"""Transforms, then a detector, with scores and explanations on the input time axis."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan._scaling import location_scale_tolerance
from tingescan.base import Detector, Transform, as_bundle
from tingescan.defaults import default_transforms, default_window
from tingescan.detectors import ZScore

Step = Transform | tuple[str, Transform]


class Pipeline:
    """Apply transforms side by side, feed the result to a detector, map scores back.

    Every transform sees the same input bundle. Their outputs are placed on the
    input time axis (windowed outputs at the last sample of their window, held
    until the next window ends) and joined column-wise into one feature matrix.
    Each feature is then standardised by its median and spread on the training
    data, because transforms produce values on very different scales. A
    feature that is constant on the training data up to rounding is treated
    as exactly constant: it has no spread to measure against, so its rounding
    residue is set to 0 and any change is measured in its own units.

    Times before every transform has produced its first output (the warm-up,
    e.g. the first ``window - 1`` samples of a windowed transform) get a
    score of NaN. Use ``np.nanargmax`` rather than ``argmax`` on the scores.

    Parameters
    ----------
    transforms : sequence of Transform or (name, Transform), or None
        Unnamed transforms are named after their class in lower case
        (``slope``, ``bandpower``...), with ``_2``, ``_3`` added for repeats.
        ``None`` (the default) uses :func:`~tingescan.default_transforms` of the
        data passed to :meth:`fit`, with the window it estimates kept in
        ``window_``. With ``align``, the window is estimated from the aligned
        data, which is what the transforms see; that combination is
        experimental.
    detector : Detector or None
        Anything with ``fit`` and ``decision_function`` where higher means more
        anomalous, such as a PyOD detector. ``None`` uses :class:`ZScore`.
    scale : bool
        Standardise features before the detector (recommended).
    align : Transform or None
        Applied before the transforms, which then see its output instead of the
        raw bundle. Meant for :class:`~tingescan.CycleAligner`, whose output is
        each time's deviation from the normal cycle at the same position.

    Notes
    -----
    :meth:`fit` works on copies of the transforms and the detector, so the
    objects passed in stay unfitted and can be reused.
    """

    def __init__(
        self,
        transforms: Sequence[Step] | None = None,
        detector: Detector | None = None,
        scale: bool = True,
        align: Transform | None = None,
    ):
        if transforms is not None and not transforms:
            raise ValueError(
                "a pipeline needs at least one transform (leave transforms out for the defaults)"
            )
        self.transforms = None if transforms is None else list(transforms)
        self.detector = detector
        self.scale = scale
        if align is not None and not isinstance(align, Transform):
            raise TypeError(f"align must be a Transform, got {type(align).__name__}")
        self.align = align
        self._named = None if self.transforms is None else _name_steps(self.transforms)

    # ------------------------------------------------------------------ fitting

    def fit(self, X: ArrayLike, series_names: Sequence[str] | None = None) -> Pipeline:
        """Fit the transforms, the feature scaling and the detector on ``X``.

        ``X`` has shape ``(n_times, n_series)``; it should be mostly normal.
        Series names come from ``series_names``, else from ``X.columns`` when
        ``X`` is a DataFrame, else ``x0, x1, ...``.
        """
        data = _check_input(X)
        self.__dict__.pop("_last", None)  # features from an earlier fit no longer apply
        self.series_names_ = _series_names(X, data.shape[1], series_names)
        self.align_ = copy.deepcopy(self.align) if self.align is not None else None
        if self.align_ is not None:
            self.align_.fit(data)
        inner, inner_times = self._inner(data)
        window: int | None = None
        if self._named is None:
            window = default_window(inner)
            named = _name_steps(default_transforms(inner, window=window))
        else:
            named = self._named
        self.window_ = window
        self.steps_ = [(name, copy.deepcopy(t)) for name, t in named]
        for _, t in self.steps_:
            t.fit(inner)
        features, _ = self._features(inner, inner_times, data.shape[0])
        self.centre_, self.spread_, self.tolerance_ = location_scale_tolerance(features)
        self._set_feature_metadata(data.shape[1], inner.shape[1], features.shape[1])
        self.detector_ = copy.deepcopy(self.detector) if self.detector is not None else ZScore()
        self.detector_.fit(self._detector_input(features))
        return self

    def score(self, X: ArrayLike) -> NDArray[np.float64]:
        """Anomaly score for every input time; NaN during the warm-up.

        The features behind the scores are kept, so :meth:`explain` can be
        called next without passing ``X`` again.
        """
        self._check_fitted()
        data = _check_input(X, n_series=len(self.series_names_))
        features, start = self._features(*self._inner(data), data.shape[0])
        raw = self._decision(self._detector_input(features))
        scores = np.full(data.shape[0], np.nan)
        scores[start:] = raw
        self._last = (features, start)
        return scores

    def explain(self, t: int, X: ArrayLike | None = None) -> Explanation:
        """Which features, transforms and series drive the score at time ``t``.

        Two measures are reported for every feature:

        ``contribution``
            How much the detector's score drops when that feature alone is set
            back to its normal (training median) value. This follows what the
            detector actually uses.
        ``deviation``
            How far the feature is from its normal value, in units of normal
            spread. This does not depend on the detector.

        Uses the data of the last :meth:`score` call unless ``X`` is given.
        """
        self._check_fitted()
        if X is not None:
            data = _check_input(X, n_series=len(self.series_names_))
            features, start = self._features(*self._inner(data), data.shape[0])
        elif hasattr(self, "_last"):
            features, start = self._last
        else:
            raise RuntimeError("call score() first, or pass X")
        row = int(t) - start
        if not 0 <= row < len(features):
            raise ValueError(
                f"no score at time {t}: scores start at {start} (warm-up) "
                f"and end at {start + len(features) - 1}"
            )
        f = features[row]
        z = self._detector_input(f[None, :])[0]
        normal = self._detector_input(self.centre_[None, :])[0]
        n_feat = len(z)
        occluded = np.repeat(z[None, :], n_feat, axis=0)
        occluded[np.arange(n_feat), np.arange(n_feat)] = normal
        both = self._decision(np.vstack([z[None, :], occluded]))
        return Explanation(
            time=int(t),
            score=float(both[0]),
            feature=list(self.feature_names_),
            transform=list(self.feature_transforms_),
            series=list(self.feature_series_),
            contribution=both[0] - both[1:],
            deviation=np.abs(self._standardise(f[None, :])[0]),
        )

    # ------------------------------------------------------------------ helpers

    def _inner(self, data: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """What the transforms see (the aligned bundle, if any) and its input times."""
        n = data.shape[0]
        if self.align_ is None:
            return data, np.arange(n)
        inner = self.align_.transform(data)
        times = np.asarray(self.align_.output_times(n))
        if len(times) != len(inner):
            raise RuntimeError(
                f"align: output_times gives {len(times)} rows, transform gave {len(inner)}"
            )
        return inner, times

    def _features(
        self, inner: NDArray[np.float64], inner_times: NDArray[np.intp], n: int
    ) -> tuple[NDArray[np.float64], int]:
        """Join transform outputs on the input time axis; return them and the first time."""
        outputs, starts = [], []
        for name, t in self.steps_:
            out = t.transform(inner)
            times = inner_times[np.asarray(t.output_times(len(inner)))]
            if len(times) != len(out):
                raise RuntimeError(
                    f"{name}: output_times gives {len(times)} rows, transform gave {len(out)}"
                )
            if len(times) == 0:
                raise ValueError(f"{name}: no output for a series of length {n}")
            # index of the latest output row available at each input time (-1: none yet)
            latest = np.full(n, -1)
            latest[times] = np.arange(len(times))
            outputs.append((out, np.maximum.accumulate(latest)))
            starts.append(int(times[0]))
        start = max(starts)
        features = np.concatenate([out[latest[start:]] for out, latest in outputs], axis=1)
        return features, start

    def _detector_input(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.scale:
            return features
        return self._standardise(features)

    def _standardise(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Features in units of normal spread; rounding residue of constant features is 0."""
        deviation = features - self.centre_
        tolerance = getattr(self, "tolerance_", None)  # pipelines fitted before it was kept
        if tolerance is not None and (tolerance > 0).any():
            cols = np.flatnonzero(tolerance > 0)  # the other columns stay as computed
            part = deviation[:, cols]
            part[np.abs(part) <= tolerance[cols]] = 0.0
            deviation[:, cols] = part
        return deviation / self.spread_

    def _decision(self, Z: NDArray[np.float64]) -> NDArray[np.float64]:
        s = np.asarray(self.detector_.decision_function(Z), dtype=np.float64).ravel()
        if s.shape != (len(Z),):
            raise ValueError(
                f"detector returned {s.shape[0]} scores for {len(Z)} rows; "
                "decision_function must return one score per row"
            )
        return s

    def _set_feature_metadata(self, n_series: int, n_inner: int, n_features: int) -> None:
        if self.align_ is None:
            inner_names = list(self.series_names_)
            inner_sources = [(j,) for j in range(n_series)]
        else:
            inner_names = self.align_.feature_names(self.series_names_)
            inner_sources = self.align_.feature_series(n_series)
        if len(inner_names) != n_inner or len(inner_sources) != n_inner:
            raise RuntimeError(
                "align reports feature names or sources that do not match its output"
            )
        names, owners, sources = [], [], []
        for name, t in self.steps_:
            feats = t.feature_names(inner_names)
            series = t.feature_series(n_inner)
            names += [f"{name}/{f}" for f in feats]
            owners += [name] * len(feats)
            for src in series:
                original = dict.fromkeys(j for i in src for j in inner_sources[i])
                sources.append(tuple(self.series_names_[j] for j in original))
        if not len(names) == len(sources) == n_features:
            raise RuntimeError(
                f"transforms report {len(names)} feature names and {len(sources)} sources "
                f"for {n_features} features"
            )
        self.feature_names_ = names
        self.feature_transforms_ = owners
        self.feature_series_ = sources

    def _check_fitted(self) -> None:
        if not hasattr(self, "detector_"):
            raise RuntimeError("call fit() first")

    def __repr__(self) -> str:
        if self._named is None:
            transforms = "None"
        else:
            transforms = "[" + ", ".join(f"({name!r}, {t!r})" for name, t in self._named) + "]"
        align = f", align={self.align!r}" if self.align is not None else ""
        return (
            f"Pipeline(transforms={transforms}, detector={self.detector!r}, "
            f"scale={self.scale}{align})"
        )


@dataclass(frozen=True)
class Explanation:
    """Per-feature breakdown of one score. See :meth:`Pipeline.explain`.

    ``feature``, ``transform``, ``series``, ``contribution`` and ``deviation``
    are aligned: entry ``i`` describes feature ``i`` of the pipeline.
    """

    time: int
    score: float
    feature: list[str]
    transform: list[str]
    series: list[tuple[str, ...]]
    contribution: NDArray[np.float64] = field(repr=False)
    deviation: NDArray[np.float64] = field(repr=False)

    def order(self, by: str = "contribution") -> NDArray[np.intp]:
        """Feature indices, largest first, by ``contribution`` or ``deviation``."""
        primary, secondary = self._measures(by)
        return np.lexsort((-secondary, -primary))

    def top(self, k: int = 10, by: str = "contribution") -> list[dict]:
        """The ``k`` features that matter most, as dicts."""
        return [self._row(i) for i in self.order(by)[:k]]

    def by_transform(self, by: str = "contribution") -> dict[str, float]:
        """Sum over each transform's features, largest first."""
        values, _ = self._measures(by)
        totals: dict[str, float] = {}
        for owner, v in zip(self.transform, values, strict=True):
            totals[owner] = totals.get(owner, 0.0) + float(v)
        return dict(sorted(totals.items(), key=lambda kv: -kv[1]))

    def by_series(self, by: str = "contribution") -> dict[str, float]:
        """Sum over each series' features, largest first.

        A feature computed from several series (such as the correlation of a
        pair) is split equally among them.
        """
        values, _ = self._measures(by)
        totals: dict[str, float] = {}
        for sources, v in zip(self.series, values, strict=True):
            for s in sources:
                totals[s] = totals.get(s, 0.0) + float(v) / len(sources)
        return dict(sorted(totals.items(), key=lambda kv: -kv[1]))

    def as_dict(self) -> dict[str, list]:
        """Columns for ``pandas.DataFrame(explanation.as_dict())``."""
        return {
            "feature": list(self.feature),
            "transform": list(self.transform),
            "series": [", ".join(s) for s in self.series],
            "contribution": self.contribution.tolist(),
            "deviation": self.deviation.tolist(),
        }

    def _measures(self, by: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if by == "contribution":
            return self.contribution, self.deviation
        if by == "deviation":
            return self.deviation, self.contribution
        raise ValueError(f"by must be 'contribution' or 'deviation', got {by!r}")

    def _row(self, i: int) -> dict:
        return {
            "feature": self.feature[i],
            "transform": self.transform[i],
            "series": self.series[i],
            "contribution": float(self.contribution[i]),
            "deviation": float(self.deviation[i]),
        }

    def __str__(self) -> str:
        lines = [
            f"time {self.time}, score {self.score:.4g}",
            f"{'contribution':>12}  {'deviation':>9}  feature",
        ]
        for row in self.top():
            lines.append(
                f"{row['contribution']:>12.4g}  {row['deviation']:>9.3g}  {row['feature']}"
            )
        return "\n".join(lines)


def _name_steps(steps: Sequence[Step]) -> list[tuple[str, Transform]]:
    """Give every step a unique name: explicit names as given, others from the class."""
    explicit = [step[0] for step in steps if isinstance(step, tuple)]
    if len(set(explicit)) != len(explicit):
        raise ValueError(f"duplicate step names in {explicit}")
    named: list[tuple[str, Transform]] = []
    taken = set(explicit)
    counts: dict[str, int] = {}
    for step in steps:
        if isinstance(step, tuple):
            name, t = step
        else:
            t = step
            if not isinstance(t, Transform):
                raise TypeError(f"expected a Transform, got {type(t).__name__}")
            base = t.default_name()
            counts[base] = counts.get(base, 0) + 1
            name = base if counts[base] == 1 else f"{base}_{counts[base]}"
            while name in taken:
                counts[base] += 1
                name = f"{base}_{counts[base]}"
            taken.add(name)
        if not isinstance(t, Transform):
            raise TypeError(f"expected a Transform, got {type(t).__name__}")
        named.append((str(name), t))
    return named


def _check_input(X: ArrayLike, n_series: int | None = None) -> NDArray[np.float64]:
    data = as_bundle(X)
    if n_series is not None and data.shape[1] != n_series:
        raise ValueError(f"fitted on {n_series} series, got {data.shape[1]}")
    if not np.isfinite(data).all():
        raise ValueError("X contains NaN or infinite values; fill or drop them first")
    return data


def _series_names(X: object, n_series: int, given: Sequence[str] | None) -> list[str]:
    if given is not None:
        names = [str(s) for s in given]
    elif hasattr(X, "columns"):
        names = [str(c) for c in X.columns]
    else:
        names = [f"x{j}" for j in range(n_series)]
    if len(names) != n_series:
        raise ValueError(f"got {len(names)} series names for {n_series} series")
    if len(set(names)) != len(names):
        raise ValueError("series names must be unique")
    return names
