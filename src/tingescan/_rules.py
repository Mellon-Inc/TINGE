"""The rules that turn distances into "usual", "changed" and "began".

They are kept together so that a rule can be replaced without touching how
records are described or drawn. Set ``RESTLESS_QUANTILE`` to None for the rules
without the check on restless sensors.

The values were chosen while looking at run-to-failure tests of bearings and at
synthetic data, and changed after they fell short on wind turbines and a
compressor (see docs/evidence.md): a mark says that something is unusual, not that
something will fail.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# one angle: the edge of usual
EDGE_MARGIN = 1.2  # the largest distance seen while usual, times this
SLOW_WINDOWS = 200.0  # usual windows of slow signals that make it twice that distance: see below
EDGE_FLOOR = 2.0  # but at least this many usual spreads
EDGE_FLOOR_SPECTRUM = 1.0  # the spectrum's distance is a mean over bands, which varies less

# one sensor: the size of its change, over all angles
TOP_ANGLES = 2  # the most changed angles, averaged
NOISE_QUANTILE = 0.9  # size of an angle's wandering while usual
RESTLESS_QUANTILE: float | None = 0.99  # the same for its loud moments; None: do not ask
MAX_DOUBLINGS = 6.0  # sizes saturate at 2**6 = 64 times usual
USUAL_SIZE = 2.0  # sizes below this are called usual
NOISE_FLOOR = 1e-9  # changes below this, in an angle's own units, are rounding

FAR_BEYOND = 8.0  # distance from which any angle of a slow signal counts

# beginnings and order
# a change begins when the sensor stays this many times its usual size, beyond the edge of
# usual on some angle
BEGIN_TIMES = 3.0
UNPREDICTED = 0.95  # share of its variation that a sensor nothing predicts keeps to itself
LASTING_SHARE = 0.8  # share of the next `hold` records that must agree
STILL = 12.0  # a sensor stands still when its log spread is this far below its liveliest
ALONE_SHARE = 0.1  # a sensor that stands still more often than this while others move has no say
STANDOUT_SHARE = (
    0.5  # a change too young to last is listed at this share of the largest, in doublings
)


def edge_of_usual(
    q: NDArray[np.float64], spectrum: bool, margin: float = EDGE_MARGIN
) -> NDArray[np.float64]:
    """The distance that counts as the edge of usual, from the check records ``(n, n_sensors)``."""
    floor = EDGE_FLOOR_SPECTRUM if spectrum else EDGE_FLOOR
    return np.maximum(margin * q.max(axis=0), floor)


def slow_margin(windows: float) -> float:
    """The margin of :func:`edge_of_usual` for slow signals, from how many windows were usual.

    What a slow signal does in an hour says little about what it does in a day, and the
    windows of a table follow each other without a break. The less was seen, the farther
    beyond it a change must lie.
    """
    return 1.0 + (SLOW_WINDOWS / windows) ** 0.75


def usual_size(shift: NDArray[np.float64]) -> NDArray[np.float64]:
    """What a change is divided by, ``(n_sensors, n_angles)``.

    ``shift`` holds the sizes seen while usual, ``(n_usual, n_sensors,
    n_angles)``. The base is the typical size over all sensors that vary at
    all: dividing by a sensor's own would make quiet sensors look alarming. A
    sensor that was already restless while usual gets a larger one, so that its
    change begins only beyond what it did then.
    """
    noise = np.quantile(shift, NOISE_QUANTILE, axis=0)
    common = np.full(shift.shape[2], NOISE_FLOOR)
    for a, column in enumerate(noise.T):
        varying = column[column > NOISE_FLOOR]
        if varying.size:
            common[a] = np.median(varying)
    if RESTLESS_QUANTILE is None:
        return np.broadcast_to(common, noise.shape)
    return np.maximum(common, np.quantile(shift, RESTLESS_QUANTILE, axis=0) / BEGIN_TIMES)


def sensor_size(ratio: NDArray[np.float64]) -> NDArray[np.float64]:
    """Size of every sensor's change, from the ratio to :func:`usual_size` on every angle.

    The most changed angles are averaged on a log scale, so that a change seen
    from one or two sides is not washed out by the rest. 1 is usual.
    """
    doublings = np.log2(np.maximum(ratio, 1.0)).clip(0.0, MAX_DOUBLINGS)
    return 2.0 ** np.sort(doublings, axis=-1)[..., -TOP_ANGLES:].mean(axis=-1)


def beginnings(
    beyond: NDArray[np.bool_], usual: NDArray[np.bool_], start: int, hold: int
) -> tuple[list[int], bool]:
    """First record of every lasting change from ``start`` on, and whether the last one is over.

    ``LASTING_SHARE`` of the next ``hold`` records must agree. Near the end the
    records that are left decide, down to an eighth of ``hold``. A change is over
    once the sensor has been back to ``usual`` in the same way for a full ``hold``:
    until then a calmer stretch belongs to it, also at the end. No record can be
    both ``beyond`` and ``usual``.
    """
    begins, ends = _lasting(beyond, hold, max(hold // 8, 1)), _lasting(usual, hold, hold)
    out: list[int] = []
    while (k := np.searchsorted(begins, start)) < len(begins):
        out.append(int(begins[k]))
        over = np.searchsorted(ends, out[-1])
        if over == len(ends):
            return out, False
        start = int(ends[over])
    return out, bool(out)


def within_lasting(on: NDArray[np.bool_], hold: int) -> NDArray[np.bool_]:
    """Records in the ``hold`` records after any at which ``on`` holds and keeps holding."""
    edges = np.zeros(len(on) + 1, dtype=np.intp)
    first = _lasting(on, hold, max(hold // 8, 1))
    np.add.at(edges, first, 1)
    np.add.at(edges, np.minimum(first + hold, len(on)), -1)
    return np.asarray(edges[:-1].cumsum() > 0)


def _lasting(on: NDArray[np.bool_], hold: int, shortest: int) -> NDArray[np.intp]:
    """Records where ``on`` holds and keeps holding; at least ``shortest`` must be left."""
    n = len(on)
    first = np.arange(max(n - shortest + 1, 0))
    stop = np.minimum(first + hold, n)
    count = np.concatenate([[0], np.cumsum(on)])
    share = (count[stop] - count[first]) / (stop - first)
    return np.flatnonzero(on[first] & (share >= LASTING_SHARE))


def standing_still(
    spread: NDArray[np.float64], flat: NDArray[np.bool_], n_usual: int
) -> NDArray[np.bool_]:
    """Records in which most sensors stand still, as when the machine is off.

    ``spread`` is the log spread and ``flat`` whether a record is constant, both
    ``(n_records, n_sensors)``. It takes most of the sensors that usually move, so
    not valves and setpoints, and most of those that never stand still alone, as
    slow sensors with few digits do. One sensor alone may be broken rather than off.
    """
    none = np.zeros(len(spread), dtype=bool)
    still = flat | (spread < spread[:n_usual].max(axis=0) - STILL)
    still = still[:, still[:n_usual].mean(axis=0) < 0.5]
    most = still.sum(axis=1) > still.shape[1] / 2
    others = still[:n_usual].sum(axis=1, keepdims=True) - still[:n_usual]
    running = others < (still.shape[1] - 1) / 2
    alone = (still[:n_usual] & running).sum(axis=0) / np.maximum(running.sum(axis=0), 1)
    still = still[:, alone <= ALONE_SHARE]
    if still.shape[1] < 2:
        return none
    return np.asarray(most & (still.mean(axis=1) > 0.5))


def changed(
    now: NDArray[np.float64], outside: NDArray[np.bool_], began: list[int | None], n: int
) -> list[int]:
    """Sensors to list as changed, from their sizes ``now`` and the beginnings of their changes.

    ``outside`` tells which of them are beyond the edge of usual on some angle now.
    Those with a lasting change come first, in the order they changed: near the
    end one fault shakes its neighbours too, so the order says more than the
    sizes. They stay listed when the last records are calmer. Then come those
    that have only just become unusual, the largest first.
    """
    doublings = np.log2(now)
    need = max(STANDOUT_SHARE * doublings.max(), np.log2(BEGIN_TIMES))
    listed = [
        j for j, b in enumerate(began) if b is not None or (outside[j] and doublings[j] >= need)
    ]
    return sorted(listed, key=lambda j: (n if (b := began[j]) is None else b, -now[j]))
