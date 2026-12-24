"""Synthetic anomalies, injected into normal data to measure what a transform reveals.

Each kind stands for a kind of trouble seen on equipment. Sizes are relative to
each series' normal spread (the scaled MAD, or its fallback, as the pipeline
measures it), so the same ``strength`` means the same thing on any signal.

========== ==================================================================
kind       what is injected into a segment of one series
========== ==================================================================
spike      one sample moved by 3 spreads (sensor glitch, impact)
level      the segment moved by 1 spread (offset, step change)
drift      a ramp from 0 to 2 spreads (wear, heating, slow leak)
noise      Gaussian noise of 0.5 spread (looseness, chatter)
frequency  the segment replayed 1.5 times faster, same amplitude (speed change,
           a new vibration frequency)
decouple   the segment replaced by the same series at another phase, so values
           stay in range but stop following the other series (needs 2+ series);
           a strength below 1 blends that share of it in
========== ==================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tingescan._period import estimate_period
from tingescan._scaling import location_scale
from tingescan.base import as_bundle

KINDS = ("spike", "level", "drift", "noise", "frequency", "decouple")


@dataclass(frozen=True)
class Injected:
    """Data with injected anomalies.

    ``events`` lists ``(start, end, series)``; ``labels`` is True on every
    injected sample.
    """

    X: NDArray[np.float64]
    labels: NDArray[np.bool_]
    events: list[tuple[int, int, int]]
    kind: str


def inject(
    X: ArrayLike,
    kind: str,
    n_events: int = 5,
    length: int = 50,
    strength: float = 1.0,
    region: tuple[int, int] | None = None,
    seed: int | np.random.Generator | None = None,
) -> Injected:
    """Inject ``n_events`` anomalies of one ``kind`` into a copy of ``X``.

    Events do not overlap: ``region`` (default: all of ``X``) is cut into
    ``n_events`` equal slots and each event is placed at random inside its own
    slot. Each event hits one series chosen at random. ``strength`` scales the
    size of every kind (the speed-up of ``frequency`` is ``1 + 0.5 * strength``;
    ``decouple`` blends ``min(strength, 1)`` of the other segment in).
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    data = as_bundle(X).copy()
    n, n_series = data.shape
    if kind == "decouple" and n_series < 2:
        raise ValueError("decouple needs at least two series")
    rng = np.random.default_rng(seed)
    seg = 1 if kind == "spike" else int(length)
    lo, hi = region if region is not None else (0, n)
    lo, hi = max(0, lo), min(n, hi)
    room = seg
    if kind == "frequency":  # reads ahead of the segment, up to (seg - 1) * speed
        room = int(np.ceil((seg - 1) * (1.0 + 0.5 * strength))) + 1
    slot = (hi - lo) // max(n_events, 1)
    if n_events < 1 or slot < room + 1:
        raise ValueError(
            f"region of {hi - lo} samples is too short for {n_events} events of length {seg}"
        )
    _, spread = location_scale(data)
    labels = np.zeros(n, dtype=bool)
    events = []
    for k in range(n_events):
        a = lo + k * slot + int(rng.integers(0, slot - room + 1))
        b = a + seg
        s = int(rng.integers(n_series))
        _apply(data, kind, a, b, s, spread[s], strength, rng)
        labels[a:b] = True
        events.append((a, b, s))
    return Injected(data, labels, events, kind)


def _apply(
    data: NDArray[np.float64],
    kind: str,
    a: int,
    b: int,
    s: int,
    spread: float,
    strength: float,
    rng: np.random.Generator,
) -> None:
    x = data[:, s]
    sign = rng.choice([-1.0, 1.0])
    if kind == "spike":
        x[a] += sign * 3.0 * spread * strength
    elif kind == "level":
        x[a:b] += sign * 1.0 * spread * strength
    elif kind == "drift":
        x[a:b] += sign * np.linspace(0.0, 2.0 * spread * strength, b - a)
    elif kind == "noise":
        x[a:b] += rng.normal(0.0, 0.5 * spread * strength, b - a)
    elif kind == "frequency":
        speed = 1.0 + 0.5 * strength
        t = a + np.arange(b - a) * speed
        x[a:b] = np.interp(t, np.arange(len(x)), x.copy())
    elif kind == "decouple":
        other = x[_other_phase(x, a, b - a, rng) :][: b - a].copy()
        share = min(max(strength, 0.0), 1.0)
        x[a:b] = (1.0 - share) * x[a:b] + share * other


def _other_phase(x: NDArray[np.float64], a: int, length: int, rng: np.random.Generator) -> int:
    """Start of another segment of ``x`` that is out of phase with the one at ``a``."""
    n = len(x)
    period = estimate_period(x)
    candidates = np.arange(0, n - length)
    far = np.abs(candidates - a) >= 2 * length
    if period > 1:
        phase = ((candidates - a) % period) / period
        far &= (phase > 0.25) & (phase < 0.75)
    pool = candidates[far] if far.any() else candidates[np.abs(candidates - a) >= length]
    if len(pool) == 0:
        raise ValueError("series too short to take a segment from elsewhere")
    return int(rng.choice(pool))
