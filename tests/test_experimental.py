"""TimeLeft: what past runs that ended in an event say about the time left now."""

import numpy as np
import pandas as pd
import pytest

import tingescan as tg
from tingescan.experimental import TimeLeft, split_at


def _run(life: int, seed: int, until: int | None = None, fault: int = 1) -> np.ndarray:
    """A long table of 4 sensors; sensor ``fault`` drifts over the last 60% of the life."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(life, 4))
    worn = np.clip(np.arange(life) / life - 0.4, 0.0, None) / 0.6
    X[:, fault] += 8.0 * worn**2
    return X[:until]


def _scan(X, **settings) -> tg.Scan:
    return tg.scan(X, **{"usual": 60, "window": 10, "step": 1, "smooth": 5, **settings})


@pytest.fixture(scope="module")
def fitted() -> TimeLeft:
    lives = np.random.default_rng(0).integers(250, 350, 12)
    return TimeLeft().fit(_scan(_run(int(n), i)) for i, n in enumerate(lives))


def test_the_range_holds_the_truth_near_the_event(fitted):
    inside, errors = [], []
    for seed in range(100, 120):
        left = 10 + 3 * (seed - 100)
        p = fitted.predict(_scan(_run(300, seed, until=300 - left)))
        assert p.low <= p.mid <= p.high and p.unit == "rows" and p.n_runs == 12
        inside.append(p.low <= left <= p.high)
        errors.append(abs(p.mid - left))
    assert np.mean(inside) >= 0.7
    assert np.median(errors) < 12


def test_a_healthy_machine_is_too_early_to_say():
    past = [_scan(_run(life, life)) for life in (150, 200, 280, 350, 450, 520, 600, 700, 800, 900)]
    left, now = TimeLeft().fit(past), _scan(_run(500, 1, until=100))
    p = left.predict(now)
    assert not p.clear and p.low > 60
    assert left.plot(now).texts[0].get_text().startswith("Too early to say")
    assert "too early to say, probably more than" in repr(p)


def test_only_what_was_seen_by_then_counts(fitted):
    X = _run(300, 300)
    s = _scan(X)
    at = 200
    early = _scan(X[: s.time[at] + 1])
    assert fitted.predict(s, at) == fitted.predict(early)
    assert fitted.predict(s, len(s.time) - 1) == fitted.predict(s)
    with pytest.raises(IndexError):
        fitted.predict(s, len(s.time))


def test_precursors_name_the_sensor_that_drifts(fitted):
    first = fitted.precursors()[0]
    assert all(c.runs > 0 for c in fitted.precursors())
    assert first.sensor == "x1" and first.runs == 12 and first.size > 5
    assert (first.angle, first.how) in {
        ("level", "higher"),
        ("relation", "above what others predict"),
    }


def test_a_change_within_usual_spreads_is_no_precursor():
    past = []
    for i in range(12):
        X = np.random.default_rng(i).normal(size=(300, 1))
        X[150:, 0] += 0.2  # less than the usual spread of the level
        past.append(_scan(X))
    left = TimeLeft().fit(past)
    beyond = {c.angle: c.runs for c in left.precursors()}
    for column, ends in zip(left._kept, left._ends.T, strict=True):
        most = max((ends > 2).sum(), (ends < -2).sum())
        assert beyond.get(left._columns[column][1], 0) == most


def test_relation_is_learned_from_all_runs_together():
    def related(seed: int, slope: float) -> tg.Scan:
        rng = np.random.default_rng(seed)
        load = np.repeat(rng.normal(size=60), 5)
        X = np.column_stack([load, slope * load]) + 0.1 * rng.normal(size=(300, 2))
        return _scan(X, usual=150)

    past = [related(i, 1.0) for i in range(5)]
    left = TimeLeft().fit(past)
    column = left._columns.index((1, "relation", 0))
    # this machine always had another relation, so its own scan finds nothing unusual
    other = related(9, 3.0)
    spread = np.abs(other._signed["relation"][:, 1]).mean()
    assert np.abs(left._signed(other)[:, column]).mean() > 3 * spread
    assert np.abs(left._signed(past[0])[:, column]).mean() < 2


def test_two_kinds_of_failure_stay_apart():
    past = [_scan(_run(300, i, fault=1 + i % 2)) for i in range(12)]
    p = TimeLeft().fit(past).predict(_scan(_run(300, 50, until=280, fault=2)))
    assert all(run % 2 == 1 for run, _ in p.similar)


def test_few_runs_give_no_number_or_a_warning():
    past = [_scan(_run(300, i)) for i in range(5)]
    now = _scan(_run(300, 50, until=280))
    p = TimeLeft().fit(past[:2]).predict(now)
    assert np.isnan([p.low, p.mid, p.high]).all() and not p.clear and len(p.similar) == 2
    assert "not estimated, 2 past runs given and at least 3 are needed" in repr(p)
    one = TimeLeft().fit(past[:1])
    assert "1 past run given" in repr(one.predict(now)) and one.precursors()
    p = TimeLeft().fit(past).predict(now)
    assert "rough range" in repr(p) and "with fewer than 10" in repr(p)


def test_dates_are_told_in_the_unit_of_the_longest_run():
    past = []
    for i, n in enumerate([40, 300, 280, 320]):  # the first lasts under 3 days
        at = pd.date_range("2026-01-01", periods=n, freq="h")
        past.append(tg.scan(pd.DataFrame(_run(n, i), index=at), 20, window=4, step=1, smooth=1))
    left = TimeLeft().fit(past)
    assert [s.unit for s in past] == ["hours", "days", "days", "days"]
    assert left.unit_ == "days"
    p = left.predict(past[0])
    assert p.unit == "days" and p.similar[0] == (0, 0.0)
    p = left.predict(past[3], at=-49)  # 48 hours before the end of that run
    assert p.similar[0] == (3, 2.0) and 1 < p.mid < 4


def test_one_odd_run_does_not_move_what_is_usual():
    past = [_scan(_run(300, i) + (30.0 if i == 0 else 0.0)) for i in range(12)]
    p = TimeLeft().fit(past).predict(_scan(_run(300, 50, until=280)))
    assert abs(p.mid - 20) < 12


def test_records_of_fast_signals():
    rng = np.random.default_rng(0)
    t = np.arange(2048) / 1000

    def run(n: int, until: int) -> tg.Scan:
        X = rng.normal(size=(n, 2048, 2))
        growth = np.clip(np.arange(n) - n // 2, 0, None) / n
        X[:, :, 0] *= 1 + 3 * growth[:, None] * (1 + np.sin(2 * np.pi * 40 * t))
        # the last sensor loses its high frequencies
        X[:, 1:, 1] += 2 * np.clip(growth * 4, 0, 1)[:, None] * X[:, :-1, 1]
        return tg.scan(X[:until], usual=20, fs=1000)

    left = TimeLeft().fit([run(n, n) for n in (60, 70, 80)])
    found = left.precursors()
    assert found[0].sensor == "x0" and {c.angle for c in found}.isdisjoint({"level", "relation"})
    pulse = next(c for c in found if c.angle == "rhythm" and c.sensor == "x0")
    assert pulse.how == "pulses more" and pulse.runs == 3
    dull = [c for c in found if (c.sensor, c.angle) == ("x1", "spectrum")]
    assert dull
    for c in dull:
        way, hz = c.how.split(" around ")
        assert way == ("less" if float(hz.removesuffix(" Hz")) > 300 else "more")
    assert left.predict(run(70, 66)).high < 25


def test_scans_must_match(fitted):
    X = _run(300, 0)
    with pytest.raises(RuntimeError, match="call fit"):
        TimeLeft().predict(_scan(X))
    with pytest.raises(ValueError, match="at least one scan"):
        TimeLeft().fit([])
    with pytest.raises(TypeError, match="must be a Scan"):
        fitted.predict(X)
    with pytest.raises(ValueError, match="has sensors"):
        fitted.predict(_scan(X[:, :3]))
    with pytest.raises(ValueError, match="counts time in"):
        fitted.predict(_scan(X, time=np.arange(300), unit="hours"))
    for setting in ({"window": 20}, {"step": 4}, {"smooth": 1}, {"common": True}, {"fs": 10}):
        with pytest.raises(ValueError, match=f"use the same {next(iter(setting))} for every scan"):
            fitted.predict(_scan(X, **setting))


def test_your_own_angles_count_too():
    def late(X, **settings):
        return _scan(X, angles={"top": lambda r: r.max(axis=0)}, **settings)

    left = TimeLeft().fit([late(_run(300, i)) for i in range(5)])
    top = next(c for c in left.precursors() if c.angle == "top")
    assert (top.sensor, top.how, top.runs) == ("x1", "higher", 5)
    assert left.predict(late(_run(300, 50, until=280))).mid < 60
    with pytest.raises(ValueError, match="use the same angles"):
        left.predict(_scan(_run(300, 50)))


def test_a_transform_that_learns_its_settings_stays_the_same():
    class Scaled(tg.Transform):
        def __init__(self, scale=None):
            self.scale = scale

        def fit(self, X):
            self.scale = float(np.std(X))
            return self

        def _transform(self, X):
            return X / self.scale

    past = [_scan(_run(300, i), angles={"s": Scaled()}) for i in range(3)]
    TimeLeft().fit(past).predict(_scan(_run(300, 9), angles={"s": Scaled()}))


def test_another_transform_under_the_same_name_is_refused():
    left = TimeLeft().fit([_scan(_run(300, i), angles={"t": tg.Slope(5)}) for i in range(3)])
    left.predict(_scan(_run(300, 9), angles={"t": tg.Slope(5)}))
    for other in (tg.WindowStats(5, stats=("rms", "max")), tg.Slope(7)):
        with pytest.raises(ValueError, match="use the same angles"):
            left.predict(_scan(_run(300, 9), angles={"t": other}))


def test_split_at_then_fit_on_numbers():
    table = pd.DataFrame(np.concatenate([_run(n, n) for n in (300, 280, 320, 200)]))
    past, now = split_at(table, [299, 579, 899])
    left = TimeLeft().fit([_scan(run) for run in past])
    assert left.predict(_scan(now)).unit == left.unit_ == "time units"


def test_a_lost_index_is_not_taken_for_hours():
    past = [_scan(pd.DataFrame(_run(300, i), index=np.arange(300) / 10)) for i in range(3)]
    past.append(_scan(pd.DataFrame(_run(300, 3))))
    with pytest.raises(ValueError, match="past run 3 counts time in rows, but past run 0 in time"):
        TimeLeft().fit(past)


def test_runs_recorded_in_bursts_keep_their_vote():
    def bursts(life: int, seed: int) -> tg.Scan:  # 20 records a second apart, every hour
        hour = np.repeat(np.arange(life), 20)
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(len(hour), 2))
        X[:, 1] += 8 * (np.clip(hour / life - 0.4, 0, None) / 0.6) ** 2
        time = hour + np.tile(np.arange(20) / 3600, life)
        return tg.scan(X, 1200, window=10, step=5, smooth=5, time=time, unit="hours")

    def hourly(life: int, seed: int) -> tg.Scan:
        X = np.random.default_rng(seed).normal(size=(life, 2))
        X[:, 1] += 8 * (np.clip(np.arange(life) / life - 0.4, 0, None) / 0.6) ** 2
        return tg.scan(X, 200, window=10, step=5, smooth=5, time=np.arange(life), unit="hours")

    left = TimeLeft().fit([hourly(900, 0), *(bursts(100 + 5 * i, i) for i in range(1, 6))])
    now = bursts(110, 50)
    votes = np.bincount(left._run, left._stands_for)
    np.testing.assert_allclose(votes, [t[0] for t in left._left], rtol=0.02)
    assert (
        np.median([abs(left.predict(now, -i).mid - now.time[-1] + now.time[-i]) for i in (40, 80)])
        < 25
    )


def test_a_densely_recorded_run_does_not_outvote_the_others():
    def hours(life: int, seed: int, per_hour: int) -> tg.Scan:
        X = _run(life * per_hour, seed)
        return _scan(X, time=np.arange(len(X)) / per_hour, unit="hours")

    past = [hours(300, i, 1) for i in range(11)]
    now = hours(300, 50, 1)
    errors = []
    for density in (1, 10):
        left = TimeLeft().fit([*past, hours(900, 99, density)])
        errors.append(np.median([abs(left.predict(now, at).mid - (290 - at)) for at in range(290)]))
    assert errors[1] < errors[0] + 15


def test_precursors_tell_direction_and_size_of_the_same_runs():
    past = []
    for i in range(10):
        X = np.random.default_rng(i).normal(size=(300, 1))
        X[150:, 0] += 30.0 if i < 3 else -2.0  # the mean of the runs rises, most of them fall
        past.append(_scan(X))
    c = next(p for p in TimeLeft().fit(past).precursors() if p.angle == "level")
    assert c.how == "lower" and c.runs == 7 and 2 < c.size < 20
    c = next(p for p in TimeLeft().fit(past[:3] + past[-1:]).precursors() if p.angle == "level")
    assert c.how == "higher" and c.runs == 3 and c.size > 40


def test_a_failed_fit_leaves_nothing_behind():
    left = TimeLeft().fit([_scan(_run(300, i)) for i in range(3)])
    now = _scan(_run(300, 9))
    assert "-0" not in repr(left.predict(_scan(_run(300, 0))))
    with pytest.raises(ValueError, match="past run 0 has no length"):
        left.fit([_scan(_run(300, 0), time=np.zeros(300), unit="rows")])
    with pytest.raises(RuntimeError, match="call fit"):
        left.predict(now)


def test_figures(fitted):
    assert fitted.plot().axes[0].get_xlabel() == "rows before the event"

    def title(left: TimeLeft, until: int) -> str:
        return left.plot(_scan(_run(300, 60, until=until))).texts[0].get_text()

    assert title(fitted, 285).startswith("About ") and "80% range" in title(fitted, 285)
    few = TimeLeft().fit([_scan(_run(300, i)) for i in range(2)])
    assert title(few, 285).startswith("Not enough past runs")
    assert fitted.plot(title="Pump 3").texts[0].get_text() == "Pump 3"


def test_the_figure_draws_the_answer_where_it_is():
    left = TimeLeft().fit([_scan(_run(300, i)) for i in range(5)])
    now = _scan(_run(300, 60, until=280))
    p, fig = left.predict(now), left.plot(now)
    lines = {ln.get_label(): ln for ln in fig.axes[0].get_lines()}
    rough, machine = lines["rough range of the time left"], lines["this machine"]
    assert list(rough.get_xdata()) == [-p.high, -p.low]
    np.testing.assert_allclose(machine.get_xdata()[[0, -1]], [-p.mid - now.time[-1] + 9, -p.mid])
    assert machine.get_ydata()[-1] == rough.get_ydata()[0]
    run = lines["5 past runs"]
    assert run.get_xdata()[-1] == 0 and run.get_ydata()[-1] > 0.8 > 0.5 > run.get_ydata()[40]
    usual, event = fig.axes[0].get_yticks()
    assert event == 1 and abs(np.median(run.get_ydata()[:50]) - usual) < 0.15
    assert "fewer than 10 runs" in fig.texts[1].get_text()


def test_split_at_cuts_after_each_event():
    df = pd.DataFrame({"a": range(10)}, index=pd.date_range("2026-01-01", periods=10))
    past, now = split_at(df, ["2026-01-07", "2026-01-03 12:00"])
    assert [list(p["a"]) for p in past] == [[0, 1, 2], [3, 4, 5, 6]] and list(now["a"]) == [7, 8, 9]
    hourly = pd.DataFrame({"a": range(72)}, index=pd.date_range("2026-01-01", periods=72, freq="h"))
    tokyo = hourly.tz_localize("Asia/Tokyo")
    for event in ("2026-01-02 05:00", pd.Timestamp("2026-01-01 20:00", tz="UTC")):
        assert [len(p) for p in split_at(tokyo, [event])[0]] == [30]
    text = hourly.set_axis(hourly.index.astype(str))
    numbers = df.reset_index(drop=True)
    past, now = split_at(numbers, [9])
    assert len(past) == 1 and len(now) == 0
    for X, events, match in (
        (df, [], "events is empty"),
        (
            df,
            ["2027-01-01"],
            "event 2027-01-01 00:00:00 lies outside X, which runs from 2026-01-01",
        ),
        (df, ["2026-01-03", None], "missing time"),
        (df, ["2026-01-03", float("nan")], "missing time"),
        (df, [np.int64(3)], "is a number"),
        (df, [pd.Timestamp("2026-01-03", tz="UTC")], "has a time zone"),
        (numbers, ["2026-01-03"], "is text"),
        (numbers, [pd.Timestamp("2026-01-03")], "is a date"),
        (df[::-1], ["2026-01-03"], "backwards"),
        (text, ["2026-01-02 05:00"], "index of X is text"),
    ):
        with pytest.raises(ValueError, match=match):
            split_at(X, events)
    with pytest.raises(TypeError, match="list of times"):
        split_at(df, "2026-01-03")
    with pytest.raises(TypeError, match="DataFrame"):
        split_at(df.to_numpy(), [3])


def test_a_standstill_before_the_event_counts_as_time_before_it():
    def stopped(life, seed):
        return np.concatenate([_run(life, seed), np.zeros((60, 4))])  # the event ends it

    past = [_scan(stopped(250 + 10 * i, i)) for i in range(10)]
    assert all(len(s.left_out) > 45 for s in past)
    plain = TimeLeft().fit(_scan(_run(250 + 10 * i, i)) for i in range(10))
    now = _scan(_run(300, 99, until=270))
    later = TimeLeft().fit(past).predict(now).mid - plain.predict(now).mid
    assert 50 < later < 70
    with pytest.warns(UserWarning, match="counted from the last record before them"):
        plain.predict(_scan(stopped(200, 98)))
