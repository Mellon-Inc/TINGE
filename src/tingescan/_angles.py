"""What one record of a sensor looks like, from several angles.

A *record* is a short stretch of all sensors, shape ``(n_samples, n_sensors)``.
:func:`describe` turns every record into a few numbers per sensor and angle,
in units that do not depend on the sensor's scale wherever that is possible, so
that "how far from usual" can be compared between angles and between sensors.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.signal import hilbert

from tingescan._windows import CHUNK_ELEMENTS, FLAT_RTOL, flat_windows
from tingescan.base import Transform
from tingescan.transforms.stats import _window_stats

ANGLES = {
    "level": "average value",
    "spread": "how much it varies",
    "trend": "drift inside a record",
    "skew": "lopsidedness",
    "spikes": "sharp peaks",
    "smoothness": "how alike neighbouring samples are",
    "spectrum": "which frequencies carry the energy",
    "rhythm": "regular pulsing of the amplitude",
    "relation": "what the other sensors predict",
    "moves": "moves that neither its past nor the other sensors explain",
}
"""Every angle and what it looks at, in display order. ``spectrum`` and
``rhythm`` need records of at least :data:`SPECTRUM_SAMPLES` and
:data:`RHYTHM_SAMPLES` samples, ``relation`` two or more sensors, and ``moves`` those and a
long table of slow signals."""

SPECTRUM_SAMPLES = 256
RHYTHM_SAMPLES = 2048
N_BANDS = 24  # log-spaced frequency bands of the spectrum, up to Nyquist
BAND_SPAN = 500  # the lowest band starts at Nyquist over this, or at the first FFT bin
RHYTHM_BINS = slice(2, 513)  # FFT bins of the envelope: slower pulsing is drift
LOG_FLOOR = 1e-9  # added to shares and amplitudes before the logarithm

Values = dict[str, NDArray[np.float64]]
OwnAngle = Transform | Callable[[NDArray[np.float64]], Any]
"""An angle of the user's: a transform, or a function of one record ``(n_samples, n_sensors)``."""


def describe_all(
    chunks: Iterable[NDArray[np.floating]],
    fs: float | None,
    own: Mapping[str, OwnAngle] | None = None,
) -> tuple[Values, Values, int]:
    """:func:`describe` over chunks of records, and the angles in ``own`` with it.

    Returns ``({angle: (n_records, n_sensors, n_parts)}, {angle: frequencies},
    n_samples)``. All records must have the same shape and hold finite values.
    """
    parts: list[Values] = []
    freqs: Values = {}
    shape: tuple[int, ...] | None = None
    seen = 0
    for chunk in chunks:
        if shape is None:
            shape = chunk.shape[1:]
            if shape[0] < 4:
                raise ValueError(f"a record needs at least 4 samples, got {shape[0]}")
            if shape[1] < 1:
                raise ValueError("a record needs at least one sensor")
        elif chunk.shape[1:] != shape:
            raise ValueError(
                f"records must all have the same shape: record {seen} is {chunk.shape[1:]}, "
                f"the first is {shape}"
            )
        bad = ~np.isfinite(chunk).all(axis=(1, 2))
        if bad.any():
            raise ValueError(
                f"record {seen + int(np.flatnonzero(bad)[0])} contains NaN or infinite values; "
                "fill or drop them first"
            )
        frames = np.asarray(chunk, dtype=np.float64)
        values, freqs = describe(frames, fs)
        for name, angle in (own or {}).items():
            described: list[NDArray[np.float64]] = []
            for i, record in enumerate(frames, start=seen):
                described.append(_describe_own(name, angle, record, i))
                n_parts = (parts[0][name] if parts else described[0][None]).shape[2]
                if described[-1].shape[1] != n_parts:
                    raise ValueError(
                        f"angle {name!r} gives {described[-1].shape[1]} values per sensor for "
                        f"record {i}, but {n_parts} for the first record"
                    )
            values[name] = np.stack(described)
        parts.append(values)
        seen += len(chunk)
    if shape is None:
        raise ValueError("no records")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, freqs, shape[0]


def split_records(frames: NDArray[np.floating]) -> Iterable[NDArray[np.floating]]:
    """Cut ``(n_records, n_samples, n_sensors)`` into chunks that keep memory bounded."""
    size = max(1, CHUNK_ELEMENTS // max(1, frames.shape[1] * frames.shape[2]))
    for i in range(0, len(frames), size):
        yield frames[i : i + size]


def flat_spread(spread: NDArray[np.float64], level: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Whether a (log) ``spread`` from :func:`describe` is that of a constant record."""
    return np.asarray(spread < np.log(_flat_std(np.abs(level))) + 0.01)


def _flat_std(size: NDArray[np.float64]) -> NDArray[np.float64]:
    """A stuck sensor reads as a spread of a billionth of its level, not of its last bits."""
    return np.sqrt((FLAT_RTOL * size) ** 2 + np.finfo(np.float64).tiny)


def describe(frames: NDArray[np.float64], fs: float | None) -> tuple[Values, Values]:
    """The angles that a record shows on its own, ``(n_records, n_samples, n_sensors)``.

    The others, ``relation`` and ``moves``, need all records at once: see
    :mod:`tingescan._relation` and :mod:`tingescan._moves`.
    Returns ``({angle: (n_records, n_sensors, n_parts)}, {angle: frequency of
    each part})``. A flat record (see :func:`~tingescan._windows.flat_windows`)
    has the shape statistics of a featureless one instead of ratios of rounding
    residue. Frequencies are in cycles per sample when ``fs`` is None.
    """
    n = frames.shape[1]
    flat = flat_windows(frames)
    size = np.abs(frames).max(axis=1)
    mean, std, skew, kurtosis = np.split(
        _window_stats(frames, ("mean", "std", "skew", "kurtosis")), 4, axis=1
    )
    # a stuck sensor reads as a spread of a billionth of its level, not of its last bits
    std = np.sqrt(std**2 + (FLAT_RTOL * size) ** 2 + np.finfo(np.float64).tiny)
    x = (frames - mean[:, None, :]).transpose(0, 2, 1).copy()  # (records, sensors, samples)
    t = np.linspace(-1.0, 1.0, n)
    values = {
        "level": mean,
        "spread": np.log(std),
        "trend": np.where(flat, 0.0, x @ t / (t @ t) / std),
        "skew": skew,
        "spikes": np.log(kurtosis + 3.0 + LOG_FLOOR),
        "smoothness": np.arctanh(
            np.clip(
                np.where(flat, 0.0, (x[..., 1:] * x[..., :-1]).mean(axis=2) / std**2), -0.999, 0.999
            )
        ),
    }
    out = {k: v[..., None] for k, v in values.items()}
    freqs: Values = {}
    rate = 1.0 if fs is None else float(fs)
    f = np.fft.rfftfreq(n, 1.0 / rate)
    if n >= SPECTRUM_SAMPLES:
        out["spectrum"], freqs["spectrum"] = _spectrum(x, f, flat)
    if n >= RHYTHM_SAMPLES:
        out["rhythm"], freqs["rhythm"] = _rhythm(x, flat), f[RHYTHM_BINS]
    return out, freqs


def _spectrum(
    x: NDArray[np.float64], f: NDArray[np.float64], flat: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Log share of the energy in each band, and the bands' centre frequencies.

    Bands are equally wide in log frequency; those too narrow to hold an FFT
    bin (short records) are left out.
    """
    edges = np.geomspace(max(f[1], f[-1] / BAND_SPAN), f[-1], N_BANDS + 1)
    band = np.clip(np.digitize(f, edges) - 1, 0, N_BANDS - 1)
    used, start = np.unique(band, return_index=True)
    power = np.abs(np.fft.rfft(x, axis=2)) ** 2
    energy = np.add.reduceat(power, start, axis=2)
    energy[flat] = 1.0
    share = energy / energy.sum(axis=2, keepdims=True)
    return np.log(share + LOG_FLOOR), np.sqrt(edges[1:] * edges[:-1])[used]


def _rhythm(x: NDArray[np.float64], flat: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Log strength of the regular pulsing of the amplitude, at each envelope frequency."""
    envelope = np.abs(hilbert(x, axis=2))
    envelope[flat] = 1.0
    envelope = envelope / envelope.mean(axis=2, keepdims=True) - 1.0
    amplitude = np.abs(np.fft.rfft(envelope, axis=2))[..., RHYTHM_BINS] / x.shape[2] * 2.0
    return np.log(amplitude + LOG_FLOOR)


def _describe_own(
    name: str, angle: OwnAngle, record: NDArray[np.float64], i: int
) -> NDArray[np.float64]:
    """What the user's ``angle`` says of one record, ``(n_sensors, n_parts)``."""
    n_sensors = record.shape[1]
    record = record.copy()  # an angle may work in place
    try:
        if isinstance(angle, Transform):
            out = _summary(angle, record)
        else:
            out = np.asarray(angle(record), dtype=np.float64)
    except Exception as e:
        raise ValueError(f"angle {name!r} failed on record {i}: {type(e).__name__}: {e}") from e
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] != n_sensors or out.shape[1] == 0:
        raise ValueError(
            f"angle {name!r} must give one number per sensor, or an array of shape "
            f"(n_sensors, n_parts); with {n_sensors} sensors it gave shape {out.shape}"
        )
    bad = np.flatnonzero(~np.isfinite(out).all(axis=1))
    if bad.size:
        raise ValueError(
            f"angle {name!r} gives NaN or infinite values for column {bad[0]} of record {i}; "
            "it must give a finite number for every record, also for a sensor that stands still"
        )
    return out


def _columns_of(transform: Transform, n_sensors: int, n_columns: int) -> list[list[int]]:
    """The output columns of ``transform`` that each sensor takes part in."""
    series = transform.feature_series(n_sensors)
    names = transform.feature_names([f"x{j}" for j in range(n_sensors)])
    if not len(series) == len(names) == n_columns:
        raise ValueError(
            f"{type(transform).__name__} returns {n_columns} columns, but feature_names gives "
            f"{len(names)} and feature_series {len(series)}"
        )
    columns = [[c for c, s in enumerate(series) if j in s] for j in range(n_sensors)]
    if len({len(c) for c in columns}) != 1:
        raise ValueError(f"{type(transform).__name__} gives some sensors more columns than others")
    return columns


def _summary(transform: Transform, record: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean and log spread, over the record, of every column a sensor takes part in.

    The transform is fitted on the record itself: what is usual is learned later,
    from the numbers that describe the records.
    """
    out = transform.fit(record).transform(record)
    if len(out) == 0:
        raise ValueError(f"{transform!r} gives no output for {len(record)} samples")
    mean, std = out.mean(axis=0), out.std(axis=0)
    size = np.abs(out).max(axis=0)
    std = np.sqrt(std**2 + (FLAT_RTOL * size) ** 2 + np.finfo(np.float64).tiny)
    columns = np.array(_columns_of(transform, record.shape[1], out.shape[1]))
    return np.concatenate([mean[columns], np.log(std)[columns]], axis=1)


class OwnParts(NamedTuple):
    """The parts of an angle of the user's."""

    labels: list[list[str]]
    """What to call every part, for every sensor."""
    logs: list[bool]
    """Whether a part is on a log scale."""
    shared: list[bool]
    """Whether a part belongs to several sensors at once, such as a correlation."""
    made_by: str
    """The transform and its settings; empty for a function, which has no such name."""


def own_parts(angle: OwnAngle, names: list[str], n_parts: int, made_by: str) -> OwnParts:
    """Describe the parts of the user's ``angle`` for the sensors ``names``."""
    if not isinstance(angle, Transform):
        labels = [[f"value {p}" if n_parts > 1 else "" for p in range(n_parts)] for _ in names]
        return OwnParts(labels, [False] * n_parts, [False] * n_parts, "")
    features, series = angle.feature_names(names), angle.feature_series(len(names))
    columns = _columns_of(angle, len(names), len(series))
    labels = []
    for name, own in zip(names, columns, strict=True):
        short = []
        for c in own:  # "a:std" is "std" for sensor a, "a" is nothing, a pair keeps both names
            alone = len(series[c]) == 1
            label = features[c].removeprefix(f"{name}:") if alone else features[c]
            short.append("" if alone and label == name else label)
        labels.append([f"{s} {what}".strip() for what in ("mean", "spread") for s in short])
    n = len(columns[0])
    shared = [any(len(series[own[p]]) > 1 for own in columns) for p in range(n)]
    made_by = re.sub(r" at 0x[0-9a-fA-F]+", "", made_by)  # an address differs by session
    return OwnParts(labels, [False] * n + [True] * n, shared * 2, made_by)
