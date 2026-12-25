import collections
import dataclasses
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import lfilter

import tingescan as tg
from tingescan import _figures, _rules
from tingescan._angles import describe
from tingescan._rules import MAX_DOUBLINGS, beginnings
from tingescan.experimental import TimeLeft
from tingescan.scan import RELATION_RIDGE, _nth, _relation, trailing_median

RNG = np.random.default_rng(3)


def _records(n=240, samples=512, sensors=3, seed=0):
    return np.random.default_rng(seed).normal(size=(n, samples, sensors))


def _faulty(n=240, begin=150, sensor=1, **kw):
    """Noise whose spread on one sensor doubles from record ``begin`` on."""
    X = _records(n, **kw)
    X[begin:, :, sensor] *= 2.0
    return X


# ---------------------------------------------------------------- the answer


def test_finds_the_sensor_the_time_and_the_angle():
    s = tg.scan(_faulty(), usual=100, names=["pump", "motor", "fan"])
    assert s.changed == ["motor"]
    first = s.sensors()[0]
    assert first.sensor == "motor" and first.changed
    assert (first.angle, first.how) == ("spread", "wilder")
    assert abs(first.began - 150) <= 3  # dated in the signal, though the running medians lag
    assert first.ago == 239 - first.began
    assert first.size > 5 and first.distance > 5
    rest = s.sensors()[1:]
    assert not any(q.changed or q.began is not None for q in rest)


def test_first_to_change_comes_first_even_when_it_is_smaller():
    X = _records(n=300)
    X[150:, :, 2] *= 1.5
    X[220:, :, 0] *= 4.0
    s = tg.scan(X, usual=100)
    assert s.size[-1, 0] > s.size[-1, 2]
    assert s.changed == ["x2", "x0"]


def test_steady_noise_stays_usual():
    # over 12 draws of 4 sensors nothing may stand out, and few single angles may
    marks = 0
    for seed in range(12):
        s = tg.scan(_records(n=300, sensors=4, seed=seed))
        assert s.changed == []
        assert "Everything looks usual now." in repr(s)
        marks += len(s.changes())
    assert marks <= 12  # of 12 x 4 sensors x 8 angles


def test_a_change_stays_listed_until_it_has_been_usual_for_long():
    X = _records(n=400)
    X[150:260, :, 1] *= 3.0
    X[300:, :, 2] *= 3.0
    s = tg.scan(X, usual=100)
    assert s.changed == ["x2"]
    over = next(c for c in s.sensors() if c.sensor == "x1")
    assert over.began is None and over.earlier == 1
    assert re.search(r"x1 +usual +- +back to usual, after 1 change\n", repr(s))
    assert _marked_rows(s.plot()) == {1: 1, 2: 1}  # the one that is over stays marked
    s = tg.scan(X[:280], usual=100)  # just calmed
    assert s.changed == ["x1"]
    ended = s.sensors()[0]
    assert ended.began is not None and ended.distance < 1.5
    assert (ended.angle, ended.how) == ("spread", "wilder")  # told as it was, not as it is


def test_a_change_that_is_over_does_not_come_back():
    X = _records(n=400)
    X[150:220, :, 1] *= 3.0
    X[320:326, :, 1] *= 1.5  # a blip long after
    X[380:, :, 1] *= 3.0
    for n in range(300, 380, 4):
        s = tg.scan(X[:n], usual=100, smooth=1, hold=32)
        assert s.changed == [] and next(c.earlier for c in s.sensors() if c.sensor == "x1") == 1
    s = tg.scan(X, usual=100, smooth=1, hold=32)
    first = s.sensors()[0]
    assert first.sensor == "x1" and 380 <= first.began <= 384 and first.earlier == 1


def test_unusual_again_but_not_for_long_is_not_called_back_to_usual():
    X = np.random.default_rng(0).normal(size=(912, 512, 3))
    X[150:220, :, 1] *= 3.0
    X[900:, :, 1] *= 1.1
    s = tg.scan(X, usual=100)
    row = next(c for c in s.sensors() if c.sensor == "x1")
    assert not row.changed and row.earlier == 1 and row.distance > 1
    assert re.search(r"x1 +\d\.\dx +- +spread: wilder, not counted\n", s.table() + "\n")


def _restless(seed=0):
    """Sensor 1 has loud spells while usual and later: rare to learn from, but nothing new."""
    X = _records(n=600, sensors=4, seed=seed)
    for start in (165, 300, 420, 540):
        X[start : start + 30, :, 1] *= 2.0
    return X


def test_a_sensor_restless_while_usual_has_to_go_beyond_that(monkeypatch):
    calm = tg.scan(_restless(), usual=200, smooth=3)
    X = _restless()
    X[450:, :, 1] *= 8.0
    assert calm.changed == []
    assert tg.scan(X, usual=200, smooth=3).changed == ["x1"]
    monkeypatch.setattr(_rules, "RESTLESS_QUANTILE", None)
    alarmed = tg.scan(_restless(), usual=200, smooth=3)
    assert alarmed.size[540:570, 1].max() > 3 > calm.size[540:570, 1].max()


def test_a_change_minutes_old_is_told_as_it_is_now():
    for seed in range(20):
        X = _records(n=600, samples=128, sensors=4, seed=seed)
        X[-30:, :, 0] *= 4.0
        s = tg.scan(X)
        assert s.hold == 96 and s.changed == ["x0"]
        assert (s.sensors()[0].angle, s.sensors()[0].how) == ("spread", "wilder")


def test_what_comes_later_does_not_change_what_came_before():
    x = 1 + np.random.default_rng(0).normal(size=(8000, 3)) * 0.002
    x[4000:, 0] += 0.004
    x[7000:7400, 0] = -9999.0  # a fill value
    kw = {"usual": 2000, "window": 40, "step": 10, "smooth": 12, "hold": 96}
    before, after = tg.scan(x[:6900], **kw), tg.scan(x, **kw)
    n = len(before.time)
    # the later fault takes x0 from the sensors that predict the moves of the others
    assert before.angles[-1] == "moves"
    np.testing.assert_allclose(after.distance[:n, :, :-1], before.distance[..., :-1], rtol=1e-9)
    np.testing.assert_allclose(after.size[:n], before.size, rtol=0.05)


def test_a_large_offset_hides_nothing():
    x = np.random.default_rng(0).normal(size=(6000, 3)) * 0.05
    x[3000:, 0] += 0.25
    sizes = [
        tg.scan(x + [offset, 0, 0], usual=1500, window=40, step=10).size[-1, 0]
        for offset in (0.0, 1e5)
    ]
    assert sizes[1] == pytest.approx(sizes[0], rel=1e-3)


def test_relation_is_the_ridge_regression_on_all_other_sensors():
    b = np.random.default_rng(0).normal(size=(80, 5)) @ np.random.default_rng(1).normal(size=(5, 5))
    fit = slice(2, 40)
    Z = (b - b[fit].mean(axis=0)) / b[fit].std(axis=0)
    out = _relation(b, fit)
    for j in range(5):
        A = np.delete(Z, j, axis=1)
        gram = A[fit].T @ A[fit] + RELATION_RIDGE * 38 * np.eye(4)
        direct = Z[:, j] - A @ np.linalg.solve(gram, A[fit].T @ Z[fit, j])
        np.testing.assert_allclose(out[:, j], direct, atol=1e-10)


def test_a_machine_that_is_off_while_usual_gets_a_warning():
    x = np.random.default_rng(0).normal(size=(20000, 5)) + 10
    on = np.arange(20000) % 1000 >= 700  # mostly off: that is what these sensors usually do
    with pytest.warns(UserWarning, match="most sensors stand still in 70%"):
        s = tg.scan(np.stack(np.split(np.where(on[:, None], x, 3.0), 200)))
    assert len(s.left_out) == 0
    X = _records(n=300, samples=64, sensors=2)
    X[:30, :, 1] = 0.0  # one of two: broken, or off?
    with pytest.warns(UserWarning, match="most sensors stand still in 30%"):
        assert len(tg.scan(X, usual=100).left_out) == 0


@pytest.mark.parametrize("sensors", [3, 8])
def test_records_of_a_machine_that_is_off_are_left_out(sensors, recwarn):
    X = _records(n=400, samples=64, sensors=sensors)
    X[300:, :, 1] += 5.0
    off = np.r_[20:45, 150:200, 390:400]
    with_stops = X.copy()
    with_stops[off, :, 1:] = 3.0  # the first sensor still moves
    time = np.datetime64("2026-01-01") + np.arange(400) * np.timedelta64(1, "h")
    s = tg.scan(with_stops, usual=100, time=time, hold=20, smooth=3)
    on = np.setdiff1d(np.arange(400), off)
    same = tg.scan(X[on], usual=75, time=time[on], hold=20, smooth=3)
    np.testing.assert_array_equal(s.left_out, time[off])
    np.testing.assert_allclose(s.distance, same.distance, rtol=1e-6, atol=1e-9)
    assert s.sensors() == same.sensors() and s.changed[0] == "x1"
    words = "Left out: 85 records in or next to a standstill, 10 of them at the end"
    assert words in repr(s) and "Left out" not in repr(same)
    s.plot()
    s.plot("x1")
    assert not recwarn.list


def test_a_scan_that_ends_in_a_standstill_does_not_say_that_all_is_usual_now():
    X = _records(n=300, samples=64, sensors=4)
    X[250:] = 0.0
    s = tg.scan(X, usual=100)
    assert "50 of them at the end" in repr(s) and "usual now." not in repr(s)


def test_valves_do_not_hide_a_standstill():
    X = _records(n=300, samples=64, sensors=7)
    X[:, :, 3:] = np.array([0.0, 1.0, 5.0, 20.0])  # valves and setpoints
    X[30:50] = X[200:260] = 0.0
    assert len(tg.scan(X, usual=100).left_out) == 80


def test_slow_sensors_with_few_digits_are_not_a_machine_that_is_off():
    rng = np.random.default_rng(0)
    x = lfilter([1.0], [1.0, -0.99], rng.normal(size=(20000, 6)), axis=0)
    x = np.round(x / 100, 1)
    flat = np.ptp(np.lib.stride_tricks.sliding_window_view(x, 20, axis=0)[::5], axis=-1) == 0
    assert (flat.sum(axis=1) > 3).mean() > 0.15
    x[3000:3600] = 0.0
    with pytest.warns(UserWarning, match="most sensors stand still"):
        assert len(tg.scan(x, usual=8000, window=20).left_out) == 0  # better none than most
    x[:, 3:] += rng.normal(size=(20000, 3))
    x[3000:3600] = 0.0
    left_out = tg.scan(x, usual=8000, window=20).left_out  # told by the other three
    assert 2980 < left_out[0] < 3030 and 3600 < left_out[-1] < 3630 and len(left_out) > 115


def test_two_dead_sensors_among_slow_ones_are_not_a_machine_that_is_off():
    rng = np.random.default_rng(1)
    x = lfilter([1.0], [1.0, -0.99], rng.normal(size=(20000, 6)), axis=0)
    x = np.round(x / 100, 1)
    x[:, :2] = rng.normal(size=(20000, 2))
    x[15000:, :2] = 0.0
    x[15000:, 3] += 6.0
    s = tg.scan(x, usual=8000, window=60, step=15)
    assert {"x0", "x1", "x3"} <= set(s.changed)


def test_records_partly_of_a_standstill_are_left_out_too():
    x = np.random.default_rng(0).normal(size=(20000, 5))
    x[14000:, 1] *= 5.0
    kw = {"window": 100, "smooth": 4, "hold": 16}
    gone = np.r_[:3010, 3330:20000]
    by_hand = tg.scan(x[gone], usual=4680, time=gone, **kw)
    x[3010:3330] = 0.0
    s = tg.scan(x, usual=5000, **kw)
    assert s.changed == by_hand.changed == ["x1"]
    assert s.left_out[0] < 3010 + 100 and s.left_out[-1] >= 3330 + 74


def test_a_sensor_that_dies_alone_is_a_change():
    X = _records(n=300, samples=64, sensors=3)
    X[200:, :, 1] = 0.0
    s = tg.scan(X, usual=100)
    assert len(s.left_out) == 0 and s.sensors()[0].sensor == "x1"
    X = _records(n=300, samples=64, sensors=1)
    X[200:] = 0.0
    s = tg.scan(X, usual=100)
    assert len(s.left_out) == 0 and s.changed == ["x0"]


def test_too_few_running_records_to_learn_from_are_not_left_out():
    X = _records(n=200, samples=64, sensors=3)
    X[8:15] = 0.0
    with pytest.warns(UserWarning, match="most sensors stand still in 47%"):
        assert len(tg.scan(X, usual=15).left_out) == 0


def _marked_rows(fig):
    """How many beginnings are marked in every row of a figure."""
    lines = [q for ax in fig.axes for q in ax.lines if q.get_gid() == "change begins"]
    rows = [int(q.get_ydata()[0]) for q in lines]
    return dict(collections.Counter(rows))


def test_began_is_the_change_that_is_there_now():
    X = _records(n=400, samples=128)
    X[130:170, :, 0] *= 4.0  # came and went
    X[330:, :, 0] *= 4.0
    s = tg.scan(X, usual=100, smooth=3, hold=16)
    row = s.sensors()[0]
    assert row.sensor == "x0" and 328 <= row.began < 335 and row.earlier == 1
    (spread,) = (c for c in s.changes() if (c.sensor, c.angle) == ("x0", "spread"))
    assert 328 <= spread.began < 335 and spread.earlier == 1
    assert "(2nd time)" in repr(s)
    assert _marked_rows(s.plot()) == {0: 2} and _marked_rows(s.plot("x0"))[1] == 2
    s = tg.scan(X[:300], usual=100, smooth=3, hold=16)  # calm since
    row = next(c for c in s.sensors() if c.sensor == "x0")
    assert row.began is None and row.earlier == 1 and "time)" not in repr(s)
    row = tg.scan(X[:180], usual=100, smooth=3, hold=16).sensors()[0]
    assert 128 <= row.began < 135 and row.earlier == 0


def test_what_happened_while_usual_is_not_a_change():
    X = _records(n=400, samples=128)
    X[150, :, 0] *= 4.0  # once
    X[300:, :, 0] *= 4.0
    s = tg.scan(X, usual=200, smooth=1, hold=16)
    assert np.median(s.size[300:, 0]) > 3 and (s.distance[300:, 0] > 1).any(axis=1).mean() < 0.2
    assert s.changed == [] and s.changes() == []
    X[300:, :, 0] *= 3.0  # more than ever
    assert tg.scan(X, usual=200, smooth=1, hold=16).changed == ["x0"]


def test_a_change_goes_on_until_usual_has_lasted():
    on = np.zeros(200, dtype=bool)
    on[50:80] = on[90:120] = on[150:180] = True
    assert beginnings(on, ~on, 20, 20) == ([50, 150], True)  # 10 calm records do not end it
    assert beginnings(on, np.zeros(200, dtype=bool), 20, 20) == (
        [50],
        False,
    )  # never quite usual again
    for n in range(100, 200):  # what comes later does not bring back what was over
        later, _ = beginnings(on[:n], ~on[:n], 20, 20)
        assert later in ([50], [50, 150]) and (n > 150 or later == [50])
    assert beginnings(np.ones(200, dtype=bool), np.zeros(200, dtype=bool), 20, 20) == ([20], False)
    assert beginnings(np.zeros(200, dtype=bool), on, 20, 20) == ([], False)


def test_a_sensor_that_changed_before_does_not_change_first():
    X = _records(n=400, samples=64)
    X[130:200, :, 0] *= 5.0
    X[300:, :, 1] *= 5.0
    X[340:, :, 0] *= 5.0
    s = tg.scan(X, usual=100, smooth=3, hold=16)
    assert s.changed == ["x1", "x0"]
    assert "first to change" not in repr(s)


def test_ordinals():
    told = [_nth(n) for n in (2, 3, 4, 11, 12, 13, 21, 22, 101, 111)]
    assert (
        " ".join(t.split()[0] for t in told) == "2nd 3rd 4th 11th 12th 13th 21st 22nd 101st 111th"
    )


def test_common_takes_a_season_out_of_every_angle():
    X = _records(n=600, samples=128, sensors=6)
    X[300:] += 3.0
    s = tg.scan(X, common=True)
    assert s.changed == [] and s.changes() == []
    X[300:, :, 2] -= 1.5  # rises less than the others
    row = tg.scan(X, common=True).sensors()[0]
    assert (row.sensor, row.how) in {("x2", "lower"), ("x2", "below what others predict")}


def test_valves_and_glitches_are_not_a_machine_that_is_off(recwarn):
    rng = np.random.default_rng(0)
    x = np.zeros((20000, 5))
    x[:, :2] = rng.normal(size=(20000, 2))
    for column, start in ((2, 3000), (3, 3500), (4, 5000)):
        x[start:, column] = 1.0
    tg.scan(x, usual=8000, window=60)
    x = 20 + 0.01 * rng.normal(size=(200, 64, 4))
    x[30, 5] = 65535.0
    tg.scan(x, usual=100)
    assert not recwarn.list


def test_a_tone_that_moved_says_so():
    t = np.arange(512) / 1000
    X = _records(n=400)
    X[160:320, :, 1] += 2 * np.sin(2 * np.pi * 50 * t)
    X[320:, :, 1] += 2 * np.sin(2 * np.pi * 300 * t)
    s = tg.scan(X, usual=100, fs=1000)
    (how,) = {c.how for c in s.changes() if (c.sensor, c.angle) == ("x1", "spectrum")}
    before, now = (int(q) for q in re.findall(r"(\d+) Hz", how))
    assert ", now more around" in how and 40 < before < 60 and 250 < now < 350


def test_a_tone_that_went_away_did_not_move():
    t = np.arange(512) / 2000
    for seed in range(8):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(300, 512, 3))
        phase = rng.uniform(0, 2 * np.pi, size=(150, 1))
        X[:150, :, 1] += 4 * np.sin(2 * np.pi * 200 * t + phase)
        told = [c.how for c in tg.scan(X, usual=100, fs=2000).changes() if c.angle == "spectrum"]
        assert told and not any(", now" in how for how in told)


def test_a_change_that_turned_round_says_so():
    X = _records(n=400, samples=128)
    X[160:330, :, 0] *= 4.0
    X[330:, :, 0] *= 0.2
    s = tg.scan(X, usual=100, smooth=3, hold=16)
    row = s.sensors()[0]
    assert 160 <= row.began < 165 and (row.angle, row.how) == ("spread", "wilder, now calmer")
    assert "wilder, now calmer" in {c.how for c in s.changes() if c.sensor == "x0"}


def test_a_change_in_the_last_record_began_zero_records_ago():
    X = _records(n=200, samples=64)
    X[-1, :, 1] *= 30.0
    s = tg.scan(X, usual=100, smooth=1)
    assert "-0" not in s.table()
    assert "0 records ago" in s.table()


@pytest.mark.parametrize(
    ("angle", "how", "change"),
    [
        ("level", "higher", lambda x, t: x + 3.0),
        ("trend", "rising", lambda x, t: x + 2.0 * t),
        ("skew", "leans up", lambda x, t: np.exp(x)),
        ("spikes", "more peaks", lambda x, t: x**3),
        ("smoothness", "smoother", lambda x, t: np.cumsum(x) / np.std(np.cumsum(x))),
    ],
)
def test_every_shape_change_shows_on_its_angle(angle, how, change):
    X = _records(n=200)
    t = np.linspace(-1, 1, X.shape[1])
    for i in range(120, 200):
        X[i, :, 0] = change(X[i, :, 0], t)
    found = {(c.sensor, c.angle): c.how for c in tg.scan(X, usual=100).changes()}
    assert found[("x0", angle)] == how


def test_spectrum_and_rhythm_name_the_frequency():
    fs, n = 1000.0, 2048
    t = np.arange(n) / fs
    X = _records(n=160, samples=n, sensors=2)
    X[100:, :, 0] *= 1.0 + 0.8 * np.sin(2 * np.pi * 40 * t)
    X[100:, :, 1] += np.sin(2 * np.pi * 200 * t)
    s = tg.scan(X, usual=80, fs=fs)
    found = {(c.sensor, c.angle): c.how for c in s.changes()}
    hz = float(found[("x0", "rhythm")].removeprefix("pulsing at ").removesuffix(" Hz"))
    assert abs(hz - 40) < 1
    hz = float(found[("x1", "spectrum")].removeprefix("more around ").removesuffix(" Hz"))
    assert 170 < hz < 230
    plain = {(c.sensor, c.angle): c.how for c in tg.scan(X, usual=80).changes()}
    assert "cycles/sample" in plain["x1", "spectrum"]


def test_relation_shows_a_sensor_that_stops_following():
    r = np.random.default_rng(0)
    common = np.cumsum(r.normal(size=3000))
    X = common[:, None] + 0.1 * r.normal(size=(3000, 4))
    X[2000:, 2] = X[2000, 2] + 0.1 * r.normal(size=1000)
    s = tg.scan(X, usual=1500, window=20)
    began = {c.sensor: c.began for c in s.changes() if c.angle == "relation"}
    assert 1980 <= began["x2"] < 2300


# ---------------------------------------------------------------- invariances


def test_units_of_a_sensor_do_not_matter():
    X = _faulty()
    a = tg.scan(X, usual=100)
    b = tg.scan(X * [1e-7, 1e5, 1.0] + [0.0, 2e5, -3.0], usual=100)
    np.testing.assert_allclose(a.size, b.size, rtol=1e-5)
    np.testing.assert_allclose(a.distance, b.distance, rtol=1e-4, atol=1e-6)


def test_later_records_do_not_change_earlier_ones():
    X = _faulty()
    whole, part = tg.scan(X, usual=100), tg.scan(X[:180], usual=100)
    np.testing.assert_allclose(whole.size[:180], part.size, rtol=1e-12)
    np.testing.assert_allclose(whole.distance[:180], part.distance, rtol=1e-12)


def test_stuck_sensors_are_usual_until_they_move():
    X = _records(n=200, sensors=5)
    X[..., 0] = 0.0
    X[..., 1] = 0.3  # not exact in binary: its mean leaves rounding residue
    X[..., 2] = 7.0
    X[150:, :, 2] += 1e-3 * RNG.normal(size=(50, 512))
    X[150:, :, 4] = 1.0  # a live sensor that gets stuck
    s = tg.scan(X, usual=100)
    assert set(s.changed) == {"x2", "x4"}
    assert np.isfinite(s.size).all() and np.isfinite(s.distance).all()
    assert s.size[:, :2].max() == 1.0
    found = {(c.sensor, c.angle): c.how for c in s.changes()}
    assert found[("x2", "spread")] == "wilder" and found[("x4", "spread")] == "calmer"


def test_common_takes_away_what_most_sensors_share():
    X = _records(n=240, sensors=6)
    X[130:] *= 1.5
    X[180:, :, 4] *= 1.5
    assert len(tg.scan(X, usual=100).changed) == 6
    s = tg.scan(X, usual=100, common=True)
    assert s.changed == ["x4"]
    since = s._first_out[4]
    assert abs(s.sensors()[0].began - 180) <= 12 and since >= 170


def test_size_saturates():
    X = _faulty()
    X[150:, :, 1] *= 1e9
    s = tg.scan(X, usual=100)
    assert s.size.max() <= 2**MAX_DOUBLINGS and s.size.min() >= 1.0
    assert ">64x" not in tg.scan(_faulty(), usual=100).table()


# ---------------------------------------------------------------- parts


def test_angles_match_direct_computation():
    from scipy import stats

    X = RNG.normal(size=(3, 300, 2)).cumsum(axis=1)
    values, freqs = describe(X, fs=100.0)
    for r in range(3):
        for j in range(2):
            x = X[r, :, j]
            c = x - x.mean()
            slope = np.polyfit(np.linspace(-1, 1, 300), x, 1)[0]
            got = {k: v[r, j] for k, v in values.items()}
            np.testing.assert_allclose(got["level"], x.mean(), atol=1e-10)
            np.testing.assert_allclose(got["spread"], np.log(x.std()))
            np.testing.assert_allclose(got["trend"], slope / x.std())
            np.testing.assert_allclose(got["skew"], stats.skew(x), atol=1e-8)
            np.testing.assert_allclose(got["spikes"], np.log(stats.kurtosis(x, fisher=False)))
            lag1 = np.mean(c[1:] * c[:-1]) / x.var()
            np.testing.assert_allclose(got["smoothness"], np.arctanh(min(lag1, 0.999)))
            np.testing.assert_allclose(np.exp(got["spectrum"]).sum(), 1.0, atol=1e-6)
    assert "rhythm" not in values and freqs["spectrum"].max() < 50.0
    assert values["spectrum"].shape[2] == len(freqs["spectrum"])


@pytest.mark.parametrize("w", [1, 2, 5, 9, 40])
def test_trailing_median(w):
    a = RNG.normal(size=(30, 2, 3))
    direct = np.stack([np.median(a[max(0, i - w + 1) : i + 1], axis=0) for i in range(30)])
    np.testing.assert_array_equal(trailing_median(a, w), direct)


def test_lasting_matches_its_definition():
    n, hold = 200, 24

    def direct(on):
        for i in np.flatnonzero(on):
            if i < 50:
                continue
            if n - i < hold // 8:
                return None
            if on[i : i + hold].mean() >= 0.8:
                return i
        return None

    results = []
    for seed in range(200):
        r = np.random.default_rng(seed)
        on = r.random(n) < np.linspace(0, r.random(), n)
        results.append(direct(on))
        assert next(iter(beginnings(on, ~on, 50, hold)[0]), None) == results[-1]
    assert None in results and len(set(results)) > 20


# ---------------------------------------------------------------- input


def test_an_iterable_of_records_gives_the_same_scan():
    X = _faulty()
    a = tg.scan(X, usual=100)
    for b in (tg.scan((r for r in X), usual=100), tg.scan(list(X), usual=100)):
        np.testing.assert_allclose(b.distance, a.distance, rtol=1e-9)


def test_a_long_table_is_cut_into_records():
    x = np.random.default_rng(0).normal(size=(6000, 2))
    x[4000:, 1] *= 3.0
    s = tg.scan(x, usual=2000, window=50, step=10)
    cut = np.stack([x[i : i + 50] for i in range(0, 6000 - 49, 10)])
    t = np.arange(49, 6000, 10)
    r = tg.scan(cut, usual=int((t < 2000).sum()), time=t)
    # records do not tell which samples follow each other, so they have no moves
    assert r.angles[-1] == "relation" and s.angles == [*r.angles, "moves"]
    # nor how much they overlap, so each counts as a window of its own
    margin = [1 + (200 / w) ** 0.75 for w in (s.n_usual / 5, r.n_usual)]
    far = s.distance * margin[0] / margin[1]
    np.testing.assert_allclose(far[..., :-2], r.distance[..., :-1], rtol=1e-9)
    # records that overlap hold most samples more than once, a table every sample once
    np.testing.assert_allclose(far[..., -2], r.distance[..., -1], atol=0.05)
    np.testing.assert_array_equal(s.time, t)
    assert s.unit == "rows" and s.changed == ["x1"]
    assert 3950 <= s.sensors()[0].began < 4500


def test_default_window_and_single_series():
    x = np.sin(2 * np.pi * np.arange(4000) / 40) + 0.1 * RNG.normal(size=4000)
    x[3000:] += 0.5 * RNG.normal(size=1000)
    s = tg.scan(x)
    assert s.names == ["x0"] and s.changed == ["x0"]
    assert "relation" not in s.angles
    assert s.time[0] == tg.default_window(x[:1000]) - 1


def test_dataframe_gives_names_and_dates():
    pd = pytest.importorskip("pandas")
    x = np.random.default_rng(0).normal(size=(3000, 2))
    x[2000:, 0] *= 3.0
    index = pd.date_range("2026-01-01", periods=3000, freq="h", tz="Asia/Tokyo")
    df = pd.DataFrame(x, index=index, columns=["temperature", "pressure"])
    s = tg.scan(df, usual=1000, window=24)
    assert s.unit == "days" and s.changed == ["temperature"]
    since = s.sensors()[0].began
    assert index[2000].tz_convert(None) <= pd.Timestamp(since) < index[2300].tz_convert(None)
    assert "days ago" in repr(s)
    # numbers in the index are times too, unless they only count the rows
    hours = tg.scan(df.set_axis(np.arange(3000) * 0.5), usual=1000, window=24)
    assert hours.unit == "time units"
    assert tg.scan(df.reset_index(drop=True), usual=1000, window=24).unit == "rows"


def test_dates_as_strings_and_named_units():
    X = _faulty()
    minutes = np.datetime64("2026-03-01T00:00") + np.arange(240)
    s = tg.scan(X, usual=100, time=[str(m) for m in minutes])
    assert s.unit == "hours"
    assert s.sensors()[0].ago == pytest.approx(
        float((minutes[-1] - s.sensors()[0].began) / np.timedelta64(60, "m"))
    )
    assert tg.scan(X, usual=100, time=np.arange(240) / 6, unit="hours").unit == "hours"


def test_short_durations_are_told_in_smaller_units():
    from tingescan.scan import _duration

    assert _duration(0.18, "days") == "4.3 hours"
    assert _duration(0.01, "days") == "14.4 minutes"
    assert _duration(0.0001, "days") == "8.6 seconds"
    assert _duration(0.0, "days") == "0.0 days"
    assert _duration(1.0, "hours") == "1.0 hours"
    assert _duration(0.5, "cycles") == "0.5 cycles"


def test_to_frame():
    pytest.importorskip("pandas")
    s = tg.scan(_faulty(), usual=100)
    by_sensor, by_angle = s.to_frame(), s.to_frame("angle")
    assert list(by_sensor.sensor) == [q.sensor for q in s.sensors()]
    assert list(by_sensor.columns) == [f.name for f in dataclasses.fields(tg.SensorChange)]
    assert len(by_angle) == len(s.changes()) > 0
    with pytest.raises(ValueError, match="by must be"):
        s.to_frame("time")


def test_readers_may_reuse_one_buffer():
    X = _faulty()

    def reader():
        buffer = np.empty(X.shape[1:])
        for record in X:
            buffer[:] = record
            yield buffer

    np.testing.assert_array_equal(tg.scan(reader(), usual=100).size, tg.scan(X, usual=100).size)
    by_name = dict(enumerate(X))  # any iterable will do
    assert tg.scan(by_name.values(), usual=100).changed == ["x1"]


def test_files_with_another_column_order_are_put_in_order():
    pd = pytest.importorskip("pandas")
    frames = [pd.DataFrame(record, columns=["a", "b", "c"]) for record in _faulty()]
    frames[100:] = [f[["c", "b", "a"]] for f in frames[100:]]
    s = tg.scan(frames, usual=100)
    assert s.names == ["a", "b", "c"] and s.changed == ["b"]
    frames[7] = frames[7].rename(columns={"a": "z"})
    with pytest.raises(ValueError, match="same columns"):
        tg.scan(frames, usual=100)


def test_periods_keep_their_time_of_day():
    pd = pytest.importorskip("pandas")
    minutes = pd.period_range("2026-01-01", periods=240, freq="min")
    s = tg.scan(_faulty(), usual=100, time=minutes)
    assert s.time[1] - s.time[0] == np.timedelta64(1, "m")


@pytest.mark.parametrize("kind", ["dates", "zone", "periods", "numbers", "Int64"])
def test_time_may_be_a_pandas_series(kind):
    pd = pytest.importorskip("pandas")
    dates = pd.date_range("2026-01-01", periods=240, freq="min")
    values = {
        "dates": dates,
        "zone": dates.tz_localize("Asia/Tokyo"),
        "periods": dates.to_period("min"),
        "numbers": np.arange(240.0),
        "Int64": pd.array(range(240), dtype="Int64"),
    }[kind]
    index = tg.scan(_faulty(), usual=100, time=pd.Index(values))
    series = tg.scan(_faulty(), usual=100, time=pd.Series(values, index=dates))
    np.testing.assert_array_equal(series.time, index.time)
    assert series.unit == index.unit == ("time units" if kind in ("numbers", "Int64") else "hours")


@pytest.mark.parametrize("row", [5, 19, 230])
def test_a_missing_number_in_time_is_refused_wherever_it_stands(row):
    time = np.arange(240.0)
    time[row] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        tg.scan(np.random.default_rng(0).normal(size=(240, 3)), usual=100, window=20, time=time)


@pytest.mark.parametrize("dtype", ["Int64", "UInt8", "Float64"])
def test_a_missing_time_of_pandas_is_refused(dtype):
    pd = pytest.importorskip("pandas")
    time = pd.Series(range(240), dtype=dtype)
    time[5] = pd.NA
    with pytest.raises(ValueError, match="time"):
        tg.scan(np.random.default_rng(0).normal(size=(240, 3)), usual=100, window=20, time=time)


def test_table_is_cut_with_a_note():
    s = tg.scan(_records(n=60, samples=16, sensors=15), usual=30)
    assert s.table().endswith("... and 3 more")
    assert len(s.table(None).splitlines()) == 16


X_OK = _records(n=60, samples=32)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"X": np.where(np.arange(60)[:, None, None] == 7, np.nan, X_OK)}, "record 7 contains NaN"),
        ({"X": np.r_[np.nan, np.zeros(500)]}, "contains NaN"),
        ({"X": iter([])}, "no records"),
        ({"X": np.zeros((0, 32, 3))}, "no records"),
        ({"X": iter([np.zeros((8, 2)), np.zeros((9, 2))])}, "record 1 is"),
        ({"X": iter([np.zeros(8)])}, "n_samples, n_sensors"),
        ({"X": np.zeros((60, 3, 2))}, "at least 4 samples"),
        ({"usual": 5}, "at least 10"),
        ({"usual": 0.1}, "at least 10"),
        ({"usual": 61}, "more than the 60 rows"),
        ({"usual": 0}, "must be positive"),
        ({"window": 10}, "already holds records"),
        ({"names": ["a", "b"]}, "2 series names for 3"),
        ({"names": ["a", "a", "b"]}, "unique"),
        ({"time": np.arange(59)}, "60 rows"),
        ({"time": np.arange(60)[::-1]}, "backwards"),
        ({"time": np.full(60, np.nan)}, "NaN"),
        ({"time": np.full(60, "NaT", "datetime64[s]")}, "missing dates"),
        ({"time": np.zeros(60, bool)}, "dates or numbers"),
        ({"smooth": 0}, "must be >= 1"),
        ({"hold": 2.5}, "whole number"),
        ({"fs": 0}, "fs must be positive"),
        ({"time": [f"row {i}" for i in range(60)]}, "dates or numbers"),
        ({"X": list(X_OK[..., 0])}, r"\(n_samples, 1\)"),
        ({"X": X_OK[..., :2], "common": True}, "at least 3 sensors"),
    ],
)
def test_bad_input_says_what_is_wrong(args, message):
    with pytest.raises(ValueError, match=message):
        tg.scan(**{"X": X_OK, "usual": 30, **args})


# ---------------------------------------------------------------- figures


@pytest.fixture
def scanned():
    X = _records(n=200, samples=2048, sensors=3)
    X[130:, :, 1] *= 2.0
    return tg.scan(X, usual=100, names=["pump", "motor", "fan"], fs=1000.0)


def _title(fig):
    return fig.axes[0].get_title(loc="left")


def test_titles_are_names_or_yours(scanned):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    assert _title(scanned.plot()) == "" and _title(scanned.plot("motor")) == "motor"
    assert _title(scanned.compare("motor", "spread")) == "motor: spread"
    assert _title(scanned.replay("motor", "spread")) == "motor: spread"
    assert not any(f.texts or f.axes[0].texts for f in (scanned.plot(), scanned.plot("motor")))
    assert _title(scanned.plot(title="My title")) == "My title"
    assert plt.get_fignums() == before  # nothing is left open


def _line(fig, label):
    return next(q for q in fig.axes[0].lines if q.get_label() == label).get_ydata()


def test_replay_sets_now_against_forgotten_pieces_of_usual(scanned):
    fig = scanned.replay("motor", "spread")
    pieces, now = scanned._replayed(1, "spread")
    assert len(now) == 100 and sum(map(len, pieces)) == 100
    first = scanned._settings["smooth"] - 1  # the running median is not full yet
    assert np.isnan(pieces[0][:first]).all() and np.isfinite(pieces[0][first:]).all()
    assert now.max() > 5 * max(np.nanmax(p) for p in pieces)
    assert _line(fig, "after usual").max() == now.max()
    assert _title(scanned.replay("motor", title="Mine")) == "Mine"


def test_replay_forgets_the_piece():
    """A piece unlike the rest of usual stands out once it is forgotten, though it was learned."""
    X = _records(n=130, samples=64, sensors=3)
    X[50:60, :, 0] += 8.0
    s = tg.scan(X, usual=100, smooth=1)
    pieces, now = s._replayed(0, "level")
    assert int(np.argmax([p.max() for p in pieces])) == 1  # of three
    assert max(p.max() for p in pieces) > 2
    assert now.max() < 1


def test_replay_works_on_every_angle(scanned):
    r = np.random.default_rng(0)
    f = np.cumsum(r.normal(size=(3000, 2)), axis=0)
    X = f @ r.normal(size=(2, 4)) + r.normal(size=(3000, 4))
    X[:, 3] = 1.0  # a setting that is changed later
    X[2500:, 3] = 2.0
    two = {"two": lambda q: np.stack([q.max(axis=0), q.min(axis=0)], axis=1)}
    with pytest.warns(UserWarning):
        slow = tg.scan(X, usual=2000, window=40, angles=two)
    assert {"relation", "moves", "two"} <= set(slow.angles)
    assert {"relation", "spectrum", "rhythm"} <= set(scanned.angles)
    for s in (scanned, slow):
        for j, name in enumerate(s.names):
            if name == "x3":
                with pytest.raises(ValueError, match="hardly moved while usual"):
                    s.replay(name)
                continue
            for angle in s.angles:
                pieces, now = s._replayed(j, angle)
                assert np.isfinite(now).all() and all(np.isfinite(p).any() for p in pieces)
                s.replay(name, angle)
    before = slow.distance.copy()
    slow.replay("x0")
    assert np.array_equal(before, slow.distance)


def test_replay_of_few_records():
    s = tg.scan(_records(n=11, samples=64), usual=10)
    s.replay("x0").savefig(io.BytesIO())
    with pytest.raises(ValueError, match="unknown angle"):
        s.replay("x0", "colour")
    with pytest.raises(ValueError, match="nothing to replay"):
        tg.scan(_records(n=20, samples=64), usual=20).replay("x0")
    X = _records(n=150, samples=512, sensors=3)
    X[:120, :, 0] = 0.0
    with pytest.raises(ValueError, match="hardly moved while usual"):
        tg.scan(X, usual=100).replay("x0")
    with pytest.raises(ValueError, match="hardly moved while usual"):
        tg.scan(X, usual=100, common=True).replay("x0")
    with pytest.raises(ValueError, match="too few usual records"):
        tg.scan(_records(n=100, samples=64), usual=50, smooth=30).replay("x0")


def test_replay_judges_relations_by_what_was_not_seen():
    # slow: x0 follows the others differently in the last quarter of usual
    r = np.random.default_rng(1)
    f = r.normal(size=(8000, 3))
    X = np.column_stack([f @ [1.0, 0.5, -0.5] + 0.1 * r.normal(size=8000), f])
    X[3200:4000, 0] *= -1.0
    s = tg.scan(X[:4800], usual=4000, window=40, step=40, smooth=1)
    pieces, _ = s._replayed(0, "relation")
    assert len(pieces) == 5
    # as far as in a scan that has never seen the piece
    unseen = tg.scan(X[:4000], usual=3200, window=40, step=40, smooth=1)._replayed(0, "relation")
    np.testing.assert_allclose(pieces[4], unseen[1], rtol=1e-6)
    assert pieces[4].max() > 5
    moves, _ = s._replayed(0, "moves")
    unseen = tg.scan(X[:4000], usual=3200, window=40, step=40, smooth=1)._replayed(0, "moves")
    assert moves[4].max() == pytest.approx(unseen[1].max(), rel=0.2)
    # records: with many sensors, a healthy machine does not seem to leave usual
    s = tg.scan(_records(n=120, samples=512, sensors=20), usual=80)
    pieces, now = s._replayed(0, "relation")
    assert max(np.nanmax(p) for p in [*pieces, now]) < 4


def test_replay_after_earlier_runs():
    r = np.random.default_rng(0)
    runs = [r.normal(size=(1000, 3)) for _ in range(4)]
    s = tg.scan(runs[0], usual=0, window=40, smooth=4, earlier_runs=runs[1:])
    pieces, now = s._replayed(0, "spread")
    assert np.isnan(now[:3]).all() and np.isfinite(now[3:]).all()
    assert sum(np.isnan(p).sum() for p in pieces) == 9  # three at the start of each run
    s.replay("x0", "spread")


def _notes(ax):
    return [t.get_text() for t in ax.texts]


def _marks(ax):
    """``{row: time}`` of the marks where a change begins."""
    marks = [q for q in ax.lines if q.get_gid() == "change begins"]
    return {int(q.get_ydata()[0]): float(q.get_xdata()[0]) for q in marks}


def _scale(fig):
    """The values beside the colour scale."""
    return [t.get_text() for t in fig.axes[-1].get_yticklabels()]


def test_the_colours_get_steadily_darker():
    s = tg.scan(_faulty(), usual=100)
    signal, mesh = s.plot().axes[0].collections[0], s.plot("x0").axes[1].collections[0]
    values = np.geomspace(1, 64, 200)
    for drawn, most in ((signal, 0.6), (mesh, 0.8)):  # a line on white must not be too light
        light = drawn.cmap(drawn.norm(values))[:, :3] @ [0.2126, 0.7152, 0.0722]
        assert light[-1] < 0.2 and light[0] > most
        assert np.diff(light[40:]).max() <= 0 and np.ptp(light[:40]) < 0.4
    grey = signal.cmap(signal.norm(1.0))[:3]
    assert np.ptp(grey) < 0.01
    # what is nothing out of the ordinary, down to a distance of 0, is as light as it gets
    np.testing.assert_array_equal(mesh.cmap(mesh.norm(0.0)), mesh.cmap(0.0))
    assert not np.ma.is_masked(mesh.norm(np.ma.masked_invalid([0.0, 1.0])))


def _colours(ax, rows):
    """Values behind the coloured cells, ``(n_rows, n_records)``, first row on top."""
    assert ax.get_ylim() == (rows, 0)
    return np.ma.asarray(ax.collections[0].get_array()).reshape(rows, -1)


def test_the_overview_shows_what_the_scan_found():
    X = _records(n=400)
    X[150:260, :, 1] *= 3.0
    X[300:, :, 2] *= 3.0
    s = tg.scan(X, usual=100, names=["pump", "motor", "fan"])
    fig = s.plot()
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["pump", "motor", "fan"]
    assert _marks(ax) == {1: pytest.approx(150, abs=3), 2: s.sensors()[0].began}
    assert abs(s.sensors()[0].began - 300) <= 3 and s.sensors()[0].sensor == "fan"
    dashed = [q for q in ax.lines if q.get_linestyle() == "--"]
    assert [q.get_xdata()[0] for q in dashed] == [100]
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend == ["change begins", "end of usual"]
    assert _scale(fig) == ["1x", "2x", "5x", "10x", "20x", "50x"]

    fig = s.plot("motor")
    ax = fig.axes[1]
    np.testing.assert_array_equal(_colours(ax, len(s.angles)), s.distance[:, 1].T)
    assert _scale(fig) == ["1x", "2x", "5x", "10x", "20x", "50x"]
    began = {c.angle: c.ago for c in s.changes() if c.sensor == "motor"}
    assert _marks(ax) == {s.angles.index(k): 399 - v for k, v in began.items()}


def _drawn(ax, row=0):
    """The points of the signal in ``row`` and the value behind the colour that ends at each."""
    signal = [c for c in ax.collections if c.get_gid() == "signal"][row]
    points = np.array([q[1] if len(q) == 2 else (np.nan, np.nan) for q in signal.get_segments()])
    return points[:, 0], points[:, 1], np.asarray(signal.get_array())


def test_the_signal_is_drawn_and_coloured_where_it_changed():
    X = _records(n=400)
    X[150:220, :, 1] *= 3.0
    X[300:, :, 1] *= 3.0
    s = tg.scan(X, usual=100)
    t, y, colour = _drawn(s.plot("x1").axes[0])
    inside = (t > 0) & (t < 399)
    peak = [np.abs(y[(t > i) & (t < i + 9)]).max() for i in range(0, 390, 10)]
    true = [np.abs(X[i : i + 9, :, 1]).max() for i in range(0, 390, 10)]
    np.testing.assert_allclose(peak, true, rtol=0.35)
    assert inside.sum() > 1000 and y[inside].max() == X[:, :, 1].max()
    changed = ((t > 152) & (t < 218)) | (t > 302)
    usual = (t < 147) | ((t > 225) & (t < 297))
    assert colour[changed].min() > 1 and np.quantile(colour[usual], 0.95) < 1
    t, y, colour = _drawn(s.plot().axes[0], row=1)
    assert colour[(t > 301) & (t < 390)].min() > 1 and colour[t < 146].max() < 1
    assert colour[(t > 230) & (t < 295)].max() < 1.2 and 1 < y.min() < y.max() < 2
    assert _drawn(s.plot().axes[0], row=0)[2].max() < 1


@pytest.mark.parametrize("step", [25, 50])
def test_a_change_is_dated_where_the_signal_changed(step):
    r = np.random.default_rng(0)
    load = np.sin(np.arange(9000) / 31.0)[:, None]
    x = load * [1.0, -2.0, 0.5, 1.5] + 0.1 * r.normal(size=(9000, 4))
    x[7000:, 2] += 0.5
    time = np.datetime64("2026-03-01T00:00") + np.arange(9000)
    s = tg.scan(x, usual=5000, window=50, step=step, time=time)
    assert s.changed == ["x2"]
    late = (s.sensors()[0].began - time[7000]) / np.timedelta64(1, "m")
    assert -50 <= late <= 0 and s.sensors()[0].began < s.time[s._began[2]]
    X = _records(n=300)
    X[200:, :, 1] *= 2.0
    s = tg.scan(X, usual=100)
    assert abs(s.sensors()[0].began - 200) <= 3 < s._began[1] - 200


def _grey(s, sensor, since):
    """The share of the signal after the time ``since`` that is drawn as usual."""
    t, _, colour = _drawn(s.plot(sensor).axes[0])
    return (colour[t > since] <= 1.0).mean()


def _pump(n, seed=0, at=None):
    r = np.random.default_rng(seed)
    x = np.sin(np.arange(n) / 31.0)[:, None] * [1.0, -2.0, 0.5, 1.5] + 0.1 * r.normal(size=(n, 4))
    if at is not None:
        x[at:, 2] += 1.0
    return x


def test_a_change_after_a_pause_is_not_dated_before_it():
    time = np.arange(9000.0)
    time[7000:] += 20_000
    s = tg.scan(_pump(9000, at=7000), usual=5000, window=50, time=time)
    assert s.changed[0] == "x2" and s.sensors()[0].began == time[7000]
    assert {c.began for c in s.changes() if c.sensor == "x2"} == {time[7000]}
    x = _pump(9000, at=7000)
    x[6000:7000] = x[6000]  # switched off, and started again with the change
    s = tg.scan(x, usual=5000, window=50)
    assert len(s.left_out) and s.changed[0] == "x2" and 6950 <= s.sensors()[0].began <= 7050
    X, time = _faulty(n=300, begin=200), np.arange(300.0)
    time[200:] += 500
    s = tg.scan(X, usual=100, time=time)
    assert s.sensors()[0].began == time[200]


def test_a_changed_signal_is_coloured_after_long_earlier_runs_and_after_a_pause():
    earlier = [_pump(3000, 1), _pump(5000, 2)]
    s = tg.scan(_pump(4000, at=2500), usual=1000, window=50, earlier_runs=earlier)
    assert _grey(s, "x2", 2600) == 0
    time = np.arange(9000.0)
    time[-60:] += 5000  # a last stretch hardly longer than a record
    s = tg.scan(_pump(9000, at=7000), usual=5000, window=50, time=time)
    assert _grey(s, "x2", 9000) == 0
    x = _pump(9000, at=4000)
    x[6000:7000] = x[6000]  # switched off, so that nothing is known of it
    s = tg.scan(x, usual=3000, window=50)
    assert len(s.left_out) and _grey(s, "x2", 7200) == 0
    t, _, colour = _drawn(s.plot("x2").axes[0])
    assert (colour[(t > 6200) & (t < 6900)] <= 1).all()
    time = np.arange(240.0)
    time[-3:] += 200
    assert _grey(tg.scan(_faulty(), usual=100, time=time), "x1", 250) == 0


def test_the_time_axis_finds_a_step_for_every_span(recwarn):
    start = np.datetime64("2026-03-01")
    s = tg.scan(_records(), usual=100, time=start + np.arange(240) * np.timedelta64(1, "h"))
    ax = s.plot().axes[0]
    for days in np.geomspace(1e-3, 4000, 120):
        for views in (1, 2):
            left = float(_figures.date2num(start))
            _figures._time_axis(ax, s, (left, left + days), views)
            assert 1 <= len(ax.get_xticks()) <= 12
    assert not [w for w in recwarn if "Locator" in str(w.message)]


def test_long_titles_leave_room_for_the_legend():
    name = "station_7/second_stage/outlet_pressure_transmitter_PT-2041_on_the_B_side_of_the_hall"
    s = tg.scan(_faulty(), usual=100, names=["x0", name, "x2"])
    for fig in (s.plot(title=name * 2), s.plot(name), s.compare(name, "spread"), s.replay(name)):
        fig.canvas.draw()
        legend = fig.legends[0] if fig.legends else fig.axes[0].get_legend()
        title = fig.axes[0].title if fig.axes[0].title.get_text() else fig.axes[0]._left_title
        assert "…" in title.get_text()
        assert title.get_window_extent().x1 < legend.get_window_extent().x0


def test_a_change_near_the_end_is_drawn_again_close_up():
    X = _records(n=400)
    X[370:, :, 1] *= 3.0
    s = tg.scan(X, usual=100)
    for fig in (s.plot(), s.plot("x1")):
        whole, close = fig.axes[:2]
        assert whole.get_xlim() == (0, 400)
        left, right = close.get_xlim()
        assert 280 < left < 330 and right == 400
        assert _notes(close) == ["close-up"]
    assert len(tg.scan(X[:, :, :1], usual=100).plot().axes) == 2  # one view, and the scale


def test_what_the_others_predict_is_drawn_where_a_sensor_left_them():
    r = np.random.default_rng(0)
    load = np.sin(np.arange(9000) / 31.0)[:, None]
    alike = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0]  # with common, what they share is put back
    x = 1e4 + load * alike + 0.05 * r.normal(size=(9000, 6))
    x[7000:, 2] += 0.5
    for kw in ({}, {"common": True}):
        s = tg.scan(x, usual=5000, window=50, **kw)
        gap = x[:, 2] - s._expected(2)
        assert abs(gap[:7000].mean()) < 0.1 and np.median(gap[7000:]) == pytest.approx(0.5, abs=0.2)
    names = [t.get_text() for t in s.plot("x2").legends[0].get_texts()]
    assert "what the others predict" in names
    assert "what the others predict" not in [
        t.get_text() for t in s.plot("x0").legends[0].get_texts()
    ]
    assert tg.scan(_records(), usual=100)._expected(0) is None  # fast signals


def test_compare_draws_usual_and_now(scanned):
    ax = scanned.compare("motor", "spread").axes[0]
    usual, now = (
        [p.get_x() + p.get_width() / 2 for p in group if p.get_height() > 0]
        for group in ax.containers
    )
    assert max(usual) < 1.2 < 1.8 < min(now) and ax.get_xlabel() == "variation (std)"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["usual", "now"]


def test_the_dot_sits_on_the_top_of_a_new_pulse():
    t = np.arange(2048) / 1000
    X = _records(n=120, samples=2048, sensors=2)
    X[60:, :, 0] *= (1 + np.sin(2 * np.pi * 40 * t))[None]
    fig = tg.scan(X, usual=50, fs=1000).compare("x0", "rhythm")
    line, dot = fig.axes[0].lines[:2]
    assert dot.get_ydata()[0] == line.get_ydata().max()
    assert dot.get_xdata()[0] == pytest.approx(40, abs=0.5)


def test_any_name_fits_and_is_drawn_as_written(tmp_path):
    names = [
        "flow_$1$",
        "Line 3 / Gearbox output shaft bearing 5 horizontal acceleration",
        "温度" * 20,
    ]
    s = tg.scan(_faulty(), usual=100, names=names, time=np.arange(240) * 100.0, unit="cycles")
    for name in names:
        s.plot(name).savefig(tmp_path / "a.png", dpi=50)
    fig = s.plot()
    fig.savefig(tmp_path / "a.png", dpi=50)
    assert fig.axes[0].get_yticklabels()[0].get_text() == "flow_$1$"
    for t in [*fig.texts, *fig.axes[0].texts, *fig.axes[0].get_yticklabels()]:
        box = t.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width


def test_the_users_style_is_neither_used_nor_changed(scanned):
    import matplotlib as mpl

    with mpl.rc_context({"figure.autolayout": True, "font.size": 30}):
        before = dict(mpl.rcParams)
        assert not scanned.plot().get_tight_layout()
        assert dict(mpl.rcParams) == before


def test_a_backend_that_loads_with_the_first_figure_stays_interactive(tmp_path):
    # as the backend of notebooks: an ordinary plot after ours is shown only if this stays on
    (tmp_path / "like_inline.py").write_text(
        "import matplotlib\nfrom matplotlib.backends.backend_agg import *\n"
        "matplotlib.interactive(True)\n"
    )
    code = (
        "import matplotlib, numpy as np, tingescan as tg\n"
        "X = np.random.default_rng(0).normal(size=(80, 64, 2))\n"
        "tg.scan(X, usual=50).plot()\n"
        "assert matplotlib.is_interactive()\n"
    )
    path = os.pathsep.join([str(tmp_path), *sys.path])
    env = {**os.environ, "MPLBACKEND": "module://like_inline", "PYTHONPATH": path}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_readme_example_prints_what_it_says(capsys):
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    code, printed = re.search(r"```python\n(.*?)```\n\n```text\n(.*?)```", readme, re.S).groups()
    exec(code, {})
    assert capsys.readouterr().out.strip() == printed.strip()


def test_every_angle_can_be_compared_and_saved(scanned, tmp_path):
    for angle in scanned.angles:
        scanned.compare("motor", angle).savefig(tmp_path / f"{angle}.png", dpi=50)
    with pytest.raises(ValueError, match="unknown angle"):
        scanned.compare("motor", "colour")
    with pytest.raises(ValueError, match="unknown sensor"):
        scanned.plot("engine")


def test_overview_keeps_the_most_changed_of_many_sensors():
    X = _records(n=60, samples=16, sensors=50)
    X[40:, :, 47] *= 5
    fig = tg.scan(X, usual=30).plot()
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert len(labels) == 40 and "x47" in labels
    assert _notes(fig.axes[0]) == ["40 of 50 sensors"]


def test_a_long_pause_is_left_blank():
    time = np.arange(240.0)
    time[160:] += 500
    s = tg.scan(_faulty(), usual=100, time=time, unit="hours")
    fig = s.plot("x0")
    mesh = fig.axes[1].collections[0]
    cells = np.ma.asarray(mesh.get_array()).reshape(len(s.angles), -1)
    assert cells.shape[1] == 241
    assert np.ma.getmaskarray(cells).sum() == len(s.angles)
    blank = np.flatnonzero(np.ma.getmaskarray(cells)[0])
    edges = mesh.get_coordinates()[0, :, 0]
    assert edges[blank[0]] <= time[159] + 1 and edges[blank[0] + 1] == time[160]
    t, y, _ = _drawn(fig.axes[0])
    assert not np.isfinite(y[(t > 160) & (t < 660)]).any() and np.isfinite(y[t > 661]).all()


def test_dates_that_repeat_and_a_scan_of_usual_records_only():
    minutes = np.datetime64("2026-03-01T00:00") + np.repeat(np.arange(30), 2)
    s = tg.scan(X_OK, usual=60, time=minutes)
    assert s.changed == [] and "Everything looks usual now" in repr(s)
    s.plot()
    s.plot("x0")
    s.compare("x0", "spread")


def _crest(record):
    return np.abs(record).max(axis=0) / record.std(axis=0)


def test_an_angle_of_your_own_is_seen_next_to_the_others():
    X = _records(n=300, samples=128)
    plain = tg.scan(X, usual=100)
    X[200:, 5, 1] += 9.0
    X[200:, :, 1] += np.sin(2 * np.pi * np.arange(128) / 25)
    s = tg.scan(X, usual=100, angles={"crest": _crest, "slope": tg.Slope(window=31)})
    assert s.angles == [*plain.angles, "crest", "slope"]
    np.testing.assert_allclose(
        s.features["crest"][99, 1, 0], np.median([_crest(x)[1] for x in X[92:100]])
    )
    found = {c.angle: c for c in s.changes() if c.sensor == "x1"}
    assert found["crest"].how == "higher" and 197 <= found["crest"].began <= 206
    assert found["slope"].how.endswith("spread higher")
    assert s.changed == ["x1"]
    built_in = tg.scan(X, usual=100)
    np.testing.assert_array_equal(s.distance[..., : len(plain.angles)], built_in.distance)
    labels = [t.get_text() for t in s.plot("x1").axes[1].get_yticklabels()]
    assert labels[-2:] == ["crest", "slope"]
    assert s.compare("x1", "slope").axes[0].get_xlabel().startswith("slope d")


def test_a_change_only_your_own_angle_can_see():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 64, 3))
    first = X[:, :32, 1].copy()
    X[200:, 32:, 1] = first[200:]  # the second half repeats the first

    def repeats(record):
        half = len(record) // 2
        return (record[:half] * record[half:]).mean(axis=0)

    assert tg.scan(X, usual=100).changed == []
    s = tg.scan(X, usual=100, angles={"repeats": repeats})
    assert s.changed == ["x1"] and s.sensors()[0].angle == "repeats"


def test_your_own_angles_make_few_false_marks():
    angles = {
        "crest": _crest,
        "slope": tg.Slope(window=31),
        "bands": tg.BandPower(window=64),
        "corr": tg.RollingCorr(window=60),
    }
    marks = 0
    for seed in range(8):
        X = np.random.default_rng(seed).normal(size=(300, 128, 5))
        marks += len(tg.scan(X, usual=100, angles=angles).changed)
    assert marks <= 1


def test_parts_of_your_own_angle_have_names():
    X = _records(n=60, samples=128)
    s = tg.scan(
        X,
        usual=20,
        names=["a", "b", "c"],
        angles={
            "corr": tg.RollingCorr(window=60),
            "ends": lambda r: np.stack([r[0], r[-1]], axis=1),
        },
    )
    assert s._own["corr"].labels[1][:2] == ["a~b mean", "b~c mean"]
    assert tg.scan(X, usual=20, angles={"raw": tg.Raw()})._own["raw"].labels[0] == [
        "mean",
        "spread",
    ]
    assert s._own["ends"].labels[0] == ["value 0", "value 1"]
    assert s.features["ends"].shape == (60, 3, 2)


def test_a_function_may_work_in_place():
    X = _records(n=60)
    before = X.copy()

    def greedy(record):
        record -= record.mean(axis=0)
        return record.max(axis=0)

    s = tg.scan(X, usual=20, angles={"greedy": greedy, "mean": lambda r: r.mean(axis=0)})
    np.testing.assert_array_equal(X, before)
    np.testing.assert_allclose(s.features["mean"], s.features["level"])


@pytest.mark.parametrize(
    ("angles", "error", "match"),
    [
        ([_crest], TypeError, "must be a dict"),
        ({"level": _crest}, ValueError, "built-in angle"),
        ({"": _crest}, ValueError, "needs a name"),
        ({"x": 3}, TypeError, "function or a Transform"),
        ({"x": tg.Slope}, TypeError, "function or a Transform"),
        ({"x": lambda r: r.mean()}, ValueError, "one number per sensor"),
        (
            {"x": lambda r: r[0] * np.nan},
            ValueError,
            "NaN or infinite values for column 0 of record 0",
        ),
        ({"x": lambda r: 1 / 0}, ValueError, "failed on record 0: ZeroDivisionError"),
        ({"x": tg.WindowStats(window=600)}, ValueError, "'x' failed on record 0"),
    ],
)
def test_bad_angles_are_named(angles, error, match):
    with pytest.raises(error, match=match):
        tg.scan(_records(n=60), usual=20, angles=angles)


def test_pairs_have_no_common_change():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 256, 1)) + 0.5 * rng.normal(size=(300, 256, 5))
    X[200:, :, 2] = 1.118 * rng.normal(size=(100, 256))  # x2 stops following the others
    corr = tg.RollingCorr(60, step=10, shift=False)
    s = tg.scan(X, usual=100, common=True, angles={"corr": corr})
    moved = [c for c in s.changes() if c.angle == "corr"]
    assert len(moved) == 5
    assert all("x2" in c.how and "lower" in c.how for c in moved)
    np.testing.assert_array_less(np.abs(s.features["corr"][..., :4]), 1.0)


def test_an_angle_called_spread_is_drawn_as_it_is():
    X = _records(n=200, samples=64) + 1000.0
    s = tg.scan(X, usual=100, angles={"max spread": lambda r: r.max(axis=0)})
    assert s.compare("x1", "max spread").axes[0].get_xlim()[1] < 1100


def test_the_axis_of_compare_names_the_part_that_moved():
    def two(record):
        return np.stack([record.mean(axis=0), record.std(axis=0)], axis=1)

    for seed in range(8):
        X = _records(n=60, samples=64, seed=seed)
        X[40:, :, 1] *= 2
        X[58:, :, 1] += 3
        fig = tg.scan(X, usual=20, angles={"two": two}).compare("x1", "two")
        assert fig.axes[0].get_xlabel() in ("two value 0", "two value 1")


def test_a_transform_of_yours_is_left_as_it_was():
    class Centred(tg.Raw):
        def _transform(self, X):
            X -= X.mean(axis=0)
            return X

    X = _records(n=60)
    before = X.copy()
    corr = tg.RollingCorr(window=60).fit(X[0])
    reference = corr.reference_.copy()
    tg.scan(X, usual=20, angles={"corr": corr, "centred": Centred()})
    np.testing.assert_array_equal(X, before)
    np.testing.assert_array_equal(corr.reference_, reference)


def test_a_number_of_parts_that_changes_is_named():
    calls = iter(range(100))

    def odd(record):
        return np.ones((3, 1 + (next(calls) == 7)))

    with pytest.raises(ValueError, match="'odd' gives 2 values per sensor for record 7"):
        tg.scan(_records(n=60), usual=20, angles={"odd": odd})


def test_a_transform_that_hides_columns_is_refused():
    class Squares(tg.base.Transform):
        def _transform(self, X):
            return np.concatenate([X, X**2], axis=1)

    with pytest.raises(ValueError, match="'sq' failed on record 0.*returns 6 columns"):
        tg.scan(_records(n=60), usual=20, angles={"sq": Squares()})


def test_pair_names_stay_whole():
    X = _records(n=60, samples=128)
    s = tg.scan(X, 20, names=["x:y", "x", "z"], angles={"corr": tg.RollingCorr(60, shift=False)})
    assert s._own["corr"].labels[1][:2] == ["x:y~x mean", "x~z mean"]


def test_long_names_of_your_own_angles_fit():
    X = _faulty(n=120, begin=60, samples=128)
    name = "a very long name for an angle that goes on and on " * 3
    s = tg.scan(X, usual=50, angles={name: lambda r: r.std(axis=0)})
    for fig in (s.plot(), s.plot("x1"), s.compare("x1", name)):
        fig.canvas.draw()
        right = fig.bbox.width
        texts = [*fig.texts, *(t for ax in fig.axes for t in [*ax.texts, ax.xaxis.label])]
        over = {t.get_text(): t.get_window_extent().x1 - right for t in texts}
        assert {t: x for t, x in over.items() if x > 0} == {}
        assert all(t.get_fontsize() > 6 for t in texts)


def test_built_in_words_are_never_cut():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 64, 3)) + rng.normal(size=(300, 1, 1))
    X[120:200, :, 1] += 3
    X[200:, :, 1] -= 3
    s = tg.scan(X, usual=100)
    assert "now below what others predict" in " ".join(c.how for c in s.changes())
    assert "…" not in repr(s)


def test_an_endless_title_is_drawn(scanned):
    scanned.plot(title="long title " * 200)


def test_a_transform_that_cannot_be_copied_is_named():
    slope = tg.Slope(window=31)
    slope.lines = (i for i in range(3))
    with pytest.raises(ValueError, match="'slope' cannot be copied"):
        tg.scan(_records(n=60), usual=20, angles={"slope": slope})


# ---------------------------------------------------------------- earlier runs


def _batch(seed, n=1500, sensors=4):
    """One run of a process that heats up and cools down again, a little differently each time."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)[:, None]
    heat = np.sin(np.pi * t) * (1 + 0.02 * rng.normal()) + 0.3 * t * np.arange(sensors)
    noise = lfilter([1.0], [1.0, -0.7], rng.normal(size=(n, sensors)), axis=0)
    return 20 + 10 * heat + 0.1 * noise


SLOW = dict(window=20, step=10, smooth=3, hold=5)


def test_an_earlier_run_shows_what_is_usual_later_in_a_run(recwarn):
    marks = lambda **kw: sum(  # noqa: E731
        bool(tg.scan(_batch(k), usual=0.3, **SLOW, **kw).changed) for k in range(10)
    )
    assert marks() >= 8 and "earlier_runs" in str(recwarn.pop(UserWarning).message)
    recwarn.clear()
    assert marks(earlier_runs=[_batch(100), _batch(101)]) <= 1
    assert not recwarn.list

    x = _batch(0)
    x[1000:, 2] += 3.0
    s = tg.scan(x, usual=0.3, earlier_runs=[_batch(100), _batch(101)], **SLOW)
    assert s.changed[0] == "x2" and abs(s.sensors()[0].began - 1000) <= 40


def test_earlier_runs_come_first_and_no_record_spans_two_of_them():
    x, a, b = _batch(0)[:705], _batch(1)[:333], _batch(2)[:421]
    s = tg.scan(x, usual=0.4, earlier_runs=[a, b], **SLOW)
    alone = [tg.scan(q, usual=0.4, **SLOW) for q in (a, b, x)]
    n = [len(q.time) for q in alone]
    assert len(s.time) == sum(n) and s.n_earlier == n[0] + n[1]
    assert s.n_usual == s.n_earlier + alone[2].n_usual
    np.testing.assert_array_equal(s.time[s.n_earlier :], alone[2].time)
    assert (np.diff(s.time) > 0).all() and s.time[s.n_earlier - 1] < 0
    # nor does the running median look back into the run before
    for k in ("level", "spread"):
        each = [trailing_median(describe(np.stack(_cut(q)), None)[0][k], 3) for q in (a, b, x)]
        np.testing.assert_allclose(s.features[k], np.concatenate(each))
    first = f"first {alone[2].n_usual} learned as usual, and {s.n_earlier} of earlier runs"
    assert f"{n[2]} records ({first})" in repr(s)


def _cut(x):
    return [x[i : i + 20] for i in range(0, len(x) - 19, 10)]


def test_when_an_earlier_run_was_recorded_does_not_matter():
    pd = pytest.importorskip("pandas")
    x, a = _batch(0), _batch(1)
    names = list("abcd")
    seconds = lambda start, n: pd.date_range(start, periods=n, freq="s")  # noqa: E731
    now = pd.DataFrame(x, seconds("2026-05-01", len(x)), names)
    runs = [
        pd.DataFrame(a, index, names)[["d", "a", "c", "b"]]  # the columns are matched by name
        for index in (seconds("2026-04-01", len(a)), seconds("2027-01-01", len(a)), None)
    ]
    runs += [pd.DataFrame(a, np.arange(3000, 4500), names), pd.DataFrame(a, columns=names)]
    scans = [tg.scan(now, usual=0.3, earlier_runs=[run], **SLOW) for run in runs]
    for s in scans:
        assert s.unit == "minutes" and s.names == names
        np.testing.assert_array_equal(s.time, scans[0].time)
        np.testing.assert_allclose(s.distance, scans[0].distance, rtol=1e-6, atol=1e-9)
        assert s.time[s.n_earlier - 1] < np.datetime64("2026-05-01") <= s.time[s.n_earlier]


def test_a_pause_in_an_earlier_run_is_not_a_sudden_move():
    pd = pytest.importorskip("pandas")
    a = _batch(1, n=2000)
    a[1000:] += [3.0, 0.0, 0.0, 0.0]
    paused = np.arange(2000.0) + 5000.0 * (np.arange(2000) >= 1000)
    x = pd.DataFrame(_batch(0), np.arange(1500.0))
    told, untold = (
        tg.scan(x, usual=0.3, earlier_runs=[pd.DataFrame(a, t)], **SLOW).features["moves"][95:105]
        for t in (paused, np.arange(2000.0))
    )
    assert untold[:, 0].max() > told[:, 0].max() + 1


def test_figures_show_the_current_run_only():
    x = _batch(0)
    x[1000:, 2] += 3.0
    earlier = [_batch(100), _batch(101)]
    for usual in (0.3, 0):
        s = tg.scan(x, usual=usual, earlier_runs=earlier, **SLOW)
        fig = s.plot()
        left, right = fig.axes[0].get_xlim()
        assert 0 <= left < right < 1550
        dashed = [q for q in fig.axes[0].lines if q.get_linestyle() == "--"]
        assert len(dashed) == (usual > 0)
        top = s.plot("x2").axes[0]
        assert np.nanmin(_drawn(top)[0]) >= 0
        s.compare("x2", "level")
    assert "(learned as usual: 298 of earlier runs)" in repr(s)


def test_records_of_a_standstill_in_an_earlier_run_are_left_out():
    a, x = _batch(1), _batch(0)
    a[500:700] = 0.0
    s = tg.scan(x, usual=0.3, earlier_runs=[a], **SLOW)
    assert (s.time[: s.n_earlier] < 0).all() and s.time[s.n_earlier] > 0
    assert s.n_earlier < 130 and len(s.left_out) == 0 and "Left out" not in repr(s)
    a[1300:], x[700:900] = 0.0, 0.0  # one that lasts to the end of the run
    s = tg.scan(x, usual=0.3, earlier_runs=[a], **SLOW)
    np.testing.assert_array_equal(s.left_out, tg.scan(x, usual=0.3, **SLOW).left_out)


def test_earlier_runs_that_do_not_fit():
    pd = pytest.importorskip("pandas")
    x, a = _batch(0), _batch(1)
    go = lambda *runs, X=x, **kw: tg.scan(X, earlier_runs=runs, **SLOW, **kw)  # noqa: E731
    with pytest.raises(TypeError, match="list of tables"):
        tg.scan(x, earlier_runs=a, **SLOW)
    with pytest.raises(ValueError, match="earlier run 1 has 3 columns, but X has 4"):
        go(a, a[:, :3])
    with pytest.raises(ValueError, match="earlier run 0 has no column 'b'"):
        go(pd.DataFrame(a[:, :1], columns=["a"]), X=pd.DataFrame(x, columns=list("abcd")))
    with pytest.raises(ValueError, match="earlier run 0 contains NaN"):
        go(np.where(a > 25, np.nan, a))
    with pytest.raises(ValueError, match="earlier run 0 has 15 rows, fewer than window=20"):
        go(a[:15])
    with pytest.raises(ValueError, match="earlier run 0 go backwards"):
        go(pd.DataFrame(a, np.arange(1500.0)[::-1]))
    with pytest.raises(ValueError, match="earlier run 0 contain missing"):
        go(pd.DataFrame(a, np.r_[np.arange(1499.0) * 2, np.nan]))
    with pytest.raises(ValueError, match="earlier run 1: time .* must be dates or numbers"):
        go(a, pd.DataFrame(a, [f"row {i}" for i in range(1500)]))
    with pytest.raises(ValueError, match="long table"):
        tg.scan(_records(), earlier_runs=[a])
    with pytest.raises(ValueError, match="usual must be positive"):
        tg.scan(x, usual=0, **SLOW)
    past = [tg.scan(_batch(k), usual=0.3, **SLOW) for k in range(4)]
    with pytest.raises(ValueError, match="earlier_runs"):
        TimeLeft().fit(past).predict(go(a, usual=0.3))


@pytest.mark.parametrize("memory, warns", [(0.5, False), (0.999, True)])
def test_a_warning_when_ups_and_downs_were_hardly_seen(memory, warns, recwarn):
    rng = np.random.default_rng(0)
    x = lfilter([1.0], [1.0, -memory], rng.normal(size=(4000, 4)), axis=0)
    tg.scan(x, usual=0.5, **SLOW)
    told = [str(w.message) for w in recwarn.list]
    assert len(told) == warns and all("have hardly been seen" in t for t in told)


def test_parts_of_a_longer_table_are_earlier_runs_like_any_other():
    pd = pytest.importorskip("pandas")
    x = _batch(0)
    x[1000:, 2] += 3.0
    log = pd.DataFrame(np.concatenate([_batch(k) for k in range(100, 104)]))
    runs = [log.iloc[1500 * i : 1500 * (i + 1)] for i in range(1, 4)]
    kw = dict(usual=0.3, time=np.arange(1500) * 60.0, unit="seconds", **SLOW)
    s = tg.scan(x, earlier_runs=runs, **kw)
    same = tg.scan(x, earlier_runs=[r.to_numpy() for r in runs], **kw)
    np.testing.assert_allclose(s.distance, same.distance, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(s.time, same.time)
    # rows of a run may be closer together or farther apart than those of X
    times = [r.set_axis(np.arange(1500.0) * 0.5) for r in runs]
    s = tg.scan(x, earlier_runs=times, **kw)
    np.testing.assert_allclose(s.distance, same.distance, rtol=1e-6, atol=1e-9)


def test_nothing_of_an_earlier_run_is_shown_as_now():
    earlier = [_batch(k) for k in range(100, 103)]
    s = tg.scan(_batch(0)[:100] + 30.0, usual=0, window=20, earlier_runs=earlier)
    assert len(s.time) - s.n_earlier == 17
    fig = s.compare("x0", "level")
    assert _title(fig) == "x0: level"
    mesh = s.plot("x0").axes[1].collections[0]
    assert mesh.get_array().reshape(len(s.angles), -1).shape[1] == 17


def test_no_move_leads_from_one_run_to_the_next():
    a, x = _batch(1), _batch(0)
    x += 40.0 * np.array([1.0, -1.0, 1.0, -1.0])  # far from where the run before ended
    s = tg.scan(x, usual=0.3, earlier_runs=[a], **SLOW)
    first = s.features["moves"][s.n_earlier : s.n_earlier + 3]
    assert (first < s.features["moves"][s.n_earlier + 3 :].max(axis=0) + 1.0).all()


def test_the_default_window_fits_the_longest_stretch_learned():
    t = np.arange(6000)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * t / 90)[:, None] + 0.1 * rng.normal(size=(6000, 2))
    s = tg.scan(x[:400], usual=0.1, earlier_runs=[x[:5000]])
    assert s._settings["window"] == tg.default_window(x[:5000]) > 40


def test_the_medians_start_afresh_in_every_run():
    x, earlier = _batch(0), [_batch(100), _batch(101)]
    kw = dict(usual=0.3, window=20, step=10, earlier_runs=earlier)
    s, plain = tg.scan(x, smooth=5, hold=32, **kw), tg.scan(x, smooth=1, hold=32, **kw)
    for i in (s.n_earlier // 2, s.n_earlier):
        for k in ("level", "relation", "moves"):
            np.testing.assert_allclose(s.features[k][i], plain.features[k][i])
        assert not np.allclose(s.features["moves"][i + 4], plain.features["moves"][i + 4])
    alone = tg.scan(x, smooth=5, hold=4, **kw)  # sizes are steadied over a quarter of hold
    np.testing.assert_allclose(s._shift[s.n_earlier], alone._shift[s.n_earlier])


def test_the_interval_of_a_figure_is_that_of_the_current_run():
    pd = pytest.importorskip("pandas")
    runs = [pd.DataFrame(_batch(k), np.arange(1500.0) * 0.01) for k in (100, 101)]
    x = pd.DataFrame(_batch(0)[:600], np.arange(600.0) * 60)
    s = tg.scan(x, usual=0.3, earlier_runs=runs, **SLOW)
    colours = s.plot("0").axes[1].collections[0].get_array()
    assert not np.ma.getmaskarray(colours).any()  # a pause would be blank


def test_a_run_that_stands_still_is_refused():
    still = np.zeros((300, 4))
    with pytest.raises(ValueError, match="still in all of X"):
        tg.scan(still, usual=0, earlier_runs=[_batch(1)], **SLOW)
    with pytest.raises(ValueError, match="still in all of earlier run 1"):
        tg.scan(_batch(0), usual=0.3, earlier_runs=[_batch(1), still], **SLOW)
