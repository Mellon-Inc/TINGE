import re

import numpy as np
import pytest
from scipy.signal import lfilter

import tingescan as tg
from tingescan._relation import FLOOR, FOLDS, RIDGE, _Model, relate
from tingescan._rules import slow_margin


def _machine(n=12000, sensors=6, seed=0, noise=0.1, swing=1.0):
    """Slow sensors that all follow the same two loads, which may ``swing`` wider from 8000 on."""
    r = np.random.default_rng(seed)
    loads = np.stack([np.sin(np.arange(n) / 97.0), np.sin(np.arange(n) / 31.0)], axis=1)
    loads[8000:] *= swing
    return loads @ r.normal(size=(2, sensors)) + noise * r.normal(size=(n, sensors))


def test_the_miss_is_that_of_a_ridge_regression_on_all_other_sensors():
    x, n = _machine(n=2000, sensors=4), 1000
    ends = np.arange(49, 2000, 50)
    out = relate(x, ends, 50, n_usual=20, hold=20)
    z = (x - x[:n].mean(axis=0)) / x[:n].std(axis=0)
    others = np.delete(z, 2, axis=1)
    gram = others[:n].T @ others[:n] / n + RIDGE * np.eye(3)
    miss = z[:, 2] - others @ np.linalg.solve(gram, others[:n].T @ z[:n, 2] / n)
    rms = np.sqrt((miss.reshape(40, 50) ** 2).mean(axis=1))
    np.testing.assert_allclose(out.miss[20:, 2], np.log(rms + FLOOR)[20:], rtol=1e-9)
    np.testing.assert_allclose(
        out.lean[20:, 2], (miss.reshape(40, 50).mean(axis=1) / (rms + FLOOR))[20:], rtol=1e-6
    )


def test_usual_records_are_predicted_without_having_been_learned():
    r = np.random.default_rng(1)
    x = r.normal(size=(600, 60))  # nothing to learn, and many sensors to imagine it from
    ends = np.arange(9, 600, 10)
    out = relate(x, ends, 10, n_usual=30, hold=20)
    assert FOLDS > 1
    # both halves are predicted equally badly, so the later one does not look changed
    assert np.median(out.miss[:30]) == pytest.approx(np.median(out.miss[30:]), abs=0.15)
    assert out.alone.min() > 0.9


def test_alone_tells_how_much_the_others_leave_unexplained():
    x = _machine()
    x[:, 5] = np.random.default_rng(2).normal(size=len(x))
    alone = relate(x, np.arange(99, len(x), 100), 100, n_usual=60, hold=20).alone
    assert alone[:5].max() < 0.5 and alone[5] > 0.9


def test_a_new_load_that_all_sensors_follow_is_no_change():
    x = _machine(swing=1.5)
    assert tg.scan(x, usual=6000, window=100).changed == []


@pytest.mark.parametrize("seed", range(5))
def test_only_the_sensor_that_drops_out_of_step_is_marked(seed):
    x = _machine(seed=seed)
    x[8000:, 3] = x[2000:6000, 3]  # its own past: the same values at the wrong moment
    s = tg.scan(x, usual=6000, window=100)
    assert s.changed == ["x3"]
    first = s.sensors()[0]
    assert first.angle == "relation"
    assert abs(first.began - 8000) <= 700  # half of the running median and a window


def test_out_of_step_to_neither_side_is_told():
    x = _machine()
    x[8000:, 2] += np.sin(np.arange(4000) / 3.0)
    first = tg.scan(x, usual=6000, window=100).sensors()[0]
    assert (first.sensor, first.how) == ("x2", "no longer follows the others")


def test_two_sensors_that_change_one_after_the_other_are_both_marked():
    x = _machine(n=24000, sensors=8)
    x[16000:, 3] = x[4000:12000, 3]
    x[20000:, 5] += 1.0
    assert tg.scan(x, usual=12000, window=100).changed == ["x3", "x5"]


def test_with_common_taken_away_first_the_odd_one_is_still_found():
    r = np.random.default_rng(0)
    x = np.cumsum(r.normal(size=12000))[:, None] / 30 + r.normal(size=(12000, 6))
    x[8000:, 3] += 2.0
    assert tg.scan(x, usual=6000, window=100, common=True).changed == ["x3"]


@pytest.mark.parametrize(("shift", "word"), [(0.5, "above"), (-0.5, "below")])
def test_the_side_on_which_a_sensor_misses_is_told(shift, word):
    x = _machine()
    x[8000:, 2] += shift  # far less than its usual swings
    first = tg.scan(x, usual=6000, window=100).sensors()[0]
    assert (first.sensor, first.angle) == ("x2", "relation")
    assert first.how == f"{word} what others predict"


def test_to_follow_better_than_usual_is_no_change():
    x = _machine()
    x[8000:, 1] = _machine(noise=0.0)[8000:, 1]
    s = tg.scan(x, usual=6000, window=100)
    assert not [c for c in s.changes() if c.sensor == "x1" and c.angle == "relation"]


def test_a_sensor_nothing_predicts_is_judged_by_its_own_angles():
    x = _machine()
    r = np.random.default_rng(3)
    x[:, 4] = r.normal(size=len(x))
    x[8000:, 4] = np.convolve(x[:, 4], np.ones(9) / 3, mode="same")[8000:]  # as large, smoother
    first = tg.scan(x, usual=6000, window=100).sensors()[0]
    assert (first.sensor, first.angle, first.how) == ("x4", "smoothness", "smoother")


def test_a_sensor_that_never_moved_predicts_nothing_and_is_told_apart_when_it_moves():
    x = _machine()
    x[:, 0] = 7.0
    s = tg.scan(x, usual=6000, window=100)
    assert s.changed == [] and s.first_moved == {}
    x[8000:, 0] = 7.5
    x[9000:, 2] += 1.0
    s = tg.scan(x, usual=6000, window=100, names=["setting", *"abcde"])
    assert s.changed == ["b"] and (s.size[:, 0] == 1.0).all()
    assert list(s.first_moved) == ["setting"] and 8000 <= s.first_moved["setting"] < 8100
    assert [c.sensor for c in s.sensors()][:2] == ["b", "setting"]
    assert re.search(r"setting +- +3,975 rows ago +never moved while usual, not judged", repr(s))
    for fig in (s.plot(), s.plot("setting")):
        (line,) = (q for q in fig.axes[0].lines if q.get_gid() == "first move")
        assert line.get_xdata()[0] == s.first_moved["setting"]
        assert "first move" in [t.get_text() for t in fig.legends[0].get_texts()]
    s = tg.scan(x[:9000], usual=6000, window=100)
    assert "Everything else looks usual now." in repr(s)


def test_the_less_was_usual_the_farther_a_change_must_lie(monkeypatch):
    assert slow_margin(200) == 2.0 and slow_margin(80) == pytest.approx(3.0, abs=0.02)
    assert slow_margin(1e6) < 1.01
    x = _machine()
    x[8000:, 2] += 0.2
    seen = tg.scan(x, usual=6000, window=100, step=50)  # 60 windows, though 119 records
    monkeypatch.setattr("tingescan._rules.slow_margin", lambda windows: windows)
    told = tg.scan(x, usual=6000, window=100, step=50)
    ratio = seen.distance[-1, 2, 6] / told.distance[-1, 2, 6]
    assert ratio == pytest.approx(59.5 / slow_margin(59.5))


def test_other_angles_of_a_sensor_that_others_predict_count_only_far_out():
    s = tg.scan(_machine(), usual=6000, window=100)
    a = s.angles.index("trend")
    assert s._related.alone[2] < 0.95
    s.distance[-4:, 2, a] = [0.5, 1.5, 7.9, 8.1]
    assert s._counted[-4:, 2, a].tolist() == [False, False, False, True]


def test_sensors_that_left_usual_together_are_listed_with_the_one_that_counts():
    x = _machine()
    x[8000:, [1, 3]] = _machine(noise=0.02)[8000:, [1, 3]]
    x[8000:] *= 1.18  # a load that is no proof alone
    s = tg.scan(x, usual=6000, window=100)
    assert s.changed == [] and s._now(5) > 1.0
    assert re.search(r"x5 +1\.\dx +- +\w+: .*, not counted\n", repr(s))
    x[8000:, [1, 3]] = 1.15 * _machine(noise=0.2)[8000:, [1, 3]]  # and two that count
    s = tg.scan(x, usual=6000, window=100)
    assert set(s.changed) > {"x1", "x3"}
    first, *rest = (c for c in s.sensors() if c.changed)
    assert first.sensor in ("x1", "x3")
    for c in rest:  # the others count only with these
        assert c.distance > 1.0 and c.began >= first.began
    assert re.search(r"first to change first: x[13], x[13].*\nLeft usual with them: x5\n", repr(s))
    assert "x5" in s.changed and s._began[5] is None  # as far out as before, and listed now


def test_a_sensor_changed_with_another_from_where_it_went_farther_out():
    x = _machine()
    x[8000:, 2] += 1.0
    s = tg.scan(x, usual=6000, window=100, hold=20)
    assert s.changed == ["x2"]
    since, n = s._first_out[2], len(s.time)
    far = np.zeros_like(s._farthest)
    far[since + 10 :, 0] = 2.0  # left usual a little later
    far[since - 5 :, 1] = 2.0  # was as far out before
    far[since - 5 :, 3] = 2.0
    far[since + 30 :, 3] = 3.0  # and went farther
    far[since + 5, 4] = 2.0  # a stray record is not when it left
    far[n - s.hold :, 4] = 2.0
    far[since : -s.hold, 5] = 2.0  # back to usual
    for name in ("_first_out", "_beside"):
        del s.__dict__[name]
    s.__dict__["_farthest"] = far
    assert s._first_out == {2: since, 0: since + 10, 3: since + 30, 4: n - s.hold}
    assert s.changed == ["x2", "x0", "x3", "x4"]


def test_every_angle_of_a_sensor_that_nothing_predicts_counts():
    x = _machine()
    x[:, 4] = np.random.default_rng(3).normal(size=len(x))
    s = tg.scan(x, usual=6000, window=100)
    assert s._counted[:, 4].all() and not s._counted[:, 3, :6].all()


@pytest.mark.parametrize("sensors", [1, 6])
@pytest.mark.parametrize("noise", [0.0, 1e-12])
def test_a_constant_with_rounding_noise_never_moved(sensors, noise):
    x = _machine(sensors=sensors)
    x[:, 0] = 0.1 * (1 + noise * np.random.default_rng(0).normal(size=len(x)))
    x[8000:, 0] += 0.05
    s = tg.scan(x, usual=6000, window=100)
    assert list(s.first_moved) == ["x0"] and s.changed == []
    assert (s.size[:, 0] == 1.0).all()
    s.plot("x0")


def test_records_and_a_table_agree():
    x = _machine(n=9000, sensors=4)
    x[7000:, 1] += 0.5
    table = tg.scan(x, usual=4000, window=100, step=100)
    records = tg.scan(x.reshape(90, 100, 4), usual=40)
    one_by_one = tg.scan((r for r in x.reshape(90, 100, 4).astype(np.float32)), usual=40)
    assert table.angles == [*records.angles, "moves"]  # which needs rows that follow each other
    np.testing.assert_allclose(table.distance[..., :-1], records.distance, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(records.size, one_by_one.size, rtol=1e-2)


def test_forgetting_a_sensor_equals_never_having_had_it():
    x = _machine(n=1000, sensors=5)
    gram, total = x.T @ x, x.sum(axis=0)
    model = _Model(x, slice(None), 1000, total, gram)
    model.forget(np.array([3, 1]))
    model.forget(np.array([0]))
    keep = np.array([2, 4])
    small = _Model(x[:, keep], slice(None), 1000, total[keep], gram[np.ix_(keep, keep)])
    which = np.isin(np.arange(5), keep)
    np.testing.assert_allclose(model.miss(which), small.miss(np.ones(2, dtype=bool)), atol=1e-10)


@pytest.mark.parametrize("seed", range(3))
def test_one_strong_fault_does_not_mark_the_many_sensors_it_misled(seed):
    r = np.random.default_rng(seed)
    load = np.sin(np.arange(12000) / 97.0)
    x = load[:, None] + r.normal(size=(12000, 60))
    x[:, 0] = load + 0.02 * r.normal(size=12000)  # the best guide to the load, for all others
    x[8000:, 0] += 5
    assert tg.scan(x, usual=4000, window=50).changed == ["x0"]


def test_a_sensor_blamed_by_mistake_is_judged_by_the_others_alone():
    x = _machine(sensors=5, seed=3)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    gram, total = z.T @ z, z.sum(axis=0)
    model = _Model(z, slice(None), len(z), total, gram)
    gone = np.array([False, True, False, True, False])
    model.forget(np.flatnonzero(gone))
    model.recall(~gone, gone)
    keep = [0, 1, 2, 4]  # sensor 1 predicted without sensor 3
    alone = _Model(z[:, keep], slice(None), len(z), total[keep], gram[np.ix_(keep, keep)])
    np.testing.assert_allclose(model.miss(gone)[:, 0], alone.miss(np.eye(4, dtype=bool)[1])[:, 0])


def test_a_change_stays_marked_when_the_sensor_that_revealed_it_breaks_later():
    r = np.random.default_rng(3)

    def slow(k):
        return lfilter([0.14], [1, -0.99], r.normal(size=(12000, k)), axis=0)

    x = slow(2) @ r.normal(size=(2, 8)) + 0.2 * r.normal(size=(12000, 8))
    x[:, :2] = slow(1) + 0.05 * r.normal(size=(12000, 2))  # two gauges of one quantity
    x[8000:, 0] += 0.5  # within its usual range: only the other gauge shows it
    x[9500:, 1] -= 10
    # the two only follow each other, so both may be marked
    assert set(tg.scan(x[:9500], usual=4000, window=50).changed) in ({"x0"}, {"x0", "x1"})
    assert tg.scan(x, usual=4000, window=50).changed == ["x0", "x1"]
