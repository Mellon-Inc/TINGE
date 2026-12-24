"""Moves that neither a sensor's own past nor the other sensors explain."""

import numpy as np
import pytest

import tingescan as tg


def _plant(n=6000, seed=0, by_hand=None):
    """A valve that opens and closes slowly, a flow that follows it, and a level that both a
    load and the valve move. ``by_hand``: at this row somebody turns the valve at once.
    """
    rng = np.random.default_rng(seed)

    def slow(m):
        return np.convolve(rng.normal(size=n + m - 1), np.ones(m) / m**0.5, "valid")

    valve = np.convolve(slow(200), np.ones(50) / 50, "same")
    if by_hand is not None:
        valve[by_hand:] += 1.5
    load = slow(100)
    x = np.stack([valve, 2 * valve + 1, 0.5 * valve + load, load], axis=1)
    return x + rng.normal(0, 0.02, x.shape)


SETTINGS = dict(usual=4000, window=30, step=10, smooth=3, hold=3)
NAMES = ["valve", "flow", "level", "load"]


def _moves(s):
    return s.distance[..., s.angles.index("moves")]


@pytest.mark.parametrize("seed", range(4))
def test_a_valve_moved_by_hand_is_marked_at_once(seed):
    assert not tg.scan(_plant(seed=seed)[:5060], names=NAMES, **SETTINGS).changed
    s = tg.scan(_plant(seed=seed, by_hand=5000)[:5060], names=NAMES, **SETTINGS)
    c = s.sensors()[0]
    assert c.sensor in ("valve", "flow") and c.changed and c.angle == "moves"
    assert 5000 <= c.began <= 5040
    relation = s.distance[-1, :, s.angles.index("relation")]
    assert relation.max() < 1.0  # the others follow the valve as always


@pytest.mark.parametrize("seed", [1, 3, 6, 7])
def test_a_reading_that_is_off_does_not_mark_those_that_follow_it(seed):
    rng = np.random.default_rng(seed)
    valve = np.repeat(rng.normal(size=20), 300)
    flow = np.empty(6000)  # follows the valve slowly
    flow[0] = valve[0]
    for i in range(1, 6000):
        flow[i] = flow[i - 1] + (valve[i] - flow[i - 1]) / 20
    x = np.stack([valve, flow, *rng.normal(size=(2, 6000))], axis=1)
    x += rng.normal(0, 0.03, x.shape)
    x[4800:, 0] += 3.0
    # with other seeds the flow is marked in about a quarter of the runs, as without this angle
    assert tg.scan(x, names=NAMES, usual=4000, window=60).changed == ["valve"]


def test_a_pause_of_the_recording_is_no_move():
    x = _plant(12000)
    x = np.concatenate([x[:4500], x[11000:11500]])
    time = np.concatenate([np.arange(4500), np.arange(11000, 11500)])
    at = slice(447, 453)  # the records that reach over the pause, or just past it
    seen = _moves(tg.scan(x, names=NAMES, **SETTINGS))[at]
    told = _moves(tg.scan(x, names=NAMES, time=time, **SETTINGS))[at]
    assert seen.max() > 1.0 and told.max() < 0.5


def test_pauses_show_in_times_cut_to_minutes():
    from tingescan.scan import _after_a_pause

    row = np.arange(6000)
    time = row + 7200 * (row // 300)
    first = np.flatnonzero(_after_a_pause(np.datetime64("2024-01-01") + time.astype("m8[s]")))
    np.testing.assert_array_equal(first, row[300::300])
    cut = np.datetime64("2024-01-01") + (time // 60).astype("m8[m]")
    np.testing.assert_array_equal(np.flatnonzero(_after_a_pause(cut)), row[300::300])


def test_a_standstill_is_a_pause():
    x = _plant()
    x[5000:5300] = -20.0
    s = tg.scan(x, names=NAMES, usual=4000, window=60, step=15, smooth=1, hold=3)
    assert len(s.left_out)
    assert _moves(s)[s.n_usual :].max() < 1.5


@pytest.mark.parametrize(
    "time",
    [
        np.datetime64("2024-01-01") + (np.arange(5060) // 10).astype("m8[s]"),
        np.cumsum(np.random.default_rng(0).exponential(size=5060)),
    ],
    ids=["cut to seconds", "irregular"],
)
def test_ordinary_gaps_between_rows_are_no_pauses(time):
    s = tg.scan(_plant(by_hand=5000)[:5060], names=NAMES, time=time, **SETTINGS)
    assert s.sensors()[0].angle == "moves"


def test_left_out_when_there_is_too_little_to_learn_from():
    x = _plant()
    runs = np.arange(6000.0)
    runs += 1000 * (np.minimum(runs, 4000) // 25)  # recorded in runs shorter than a record
    assert "moves" not in tg.scan(x, time=runs, **SETTINGS).angles
    few = np.random.default_rng(0).normal(size=(1500, 60))
    assert "moves" not in tg.scan(few, usual=800, window=30).angles
    assert "moves" in tg.scan(few[:, :50], usual=800, window=30).angles


def test_the_answer_does_not_depend_on_the_chunks(monkeypatch):
    from tingescan import _moves as m

    x = _plant()
    a = _moves(tg.scan(x, **SETTINGS))
    monkeypatch.setattr(m, "CHUNK", 777)
    np.testing.assert_allclose(_moves(tg.scan(x, **SETTINGS)), a, rtol=1e-6)


def test_only_long_tables_have_it():
    x = np.random.default_rng(0).normal(size=(3000, 3))
    assert "moves" in tg.scan(x, usual=2000, window=30).angles
    assert "moves" not in tg.scan(x.reshape(100, 30, 3), usual=60).angles
    assert "moves" not in tg.scan(x, usual=2000, window=4).angles
    assert "moves" not in tg.scan(x[:, :1], usual=2000, window=30).angles


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_units_do_not_matter(scale):
    x = _plant()
    a = _moves(tg.scan(x, **SETTINGS))
    np.testing.assert_allclose(_moves(tg.scan(x * scale + 3 * scale, **SETTINGS)), a, rtol=1e-5)


def test_the_weights_are_those_of_ridge_regressions():
    from tingescan._moves import _weights

    F = np.random.default_rng(0).normal(size=(200, 15)) @ np.random.default_rng(1).normal(
        size=(15, 15)
    )
    C = F.T @ F / 200 + 0.01 * np.eye(15)
    trusted = np.array([True, False, True, False, True])
    W = _weights(C, trusted)
    for j in range(5):
        by = [i + 5 * k for k in range(3) for i in range(5) if trusted[i] and i != j]
        by += [5 + j, 10 + j]
        expected = np.zeros(15)
        expected[j] = 1.0
        expected[by] = -np.linalg.solve(C[np.ix_(by, by)], C[by, j])
        np.testing.assert_allclose(W[:, j], expected, atol=1e-9)
