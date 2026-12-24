import math

import numpy as np
import pytest

import tingescan as tg
from tingescan.early import equal_rate_threshold, first_alarm, running_min


def _noise(n=1500, n_series=2, seed=0):
    return np.random.default_rng(seed).normal(size=(n, n_series))


def test_inject_drift_ramps_then_holds_and_never_returns():
    X = np.zeros((100, 2))
    out = tg.inject_drift(X, start=20, duration=40, cap=2.0, series=1, sign=-1.0, spread=0.5)
    assert np.all(out.X[:, 0] == 0)
    assert np.all(out.X[:20, 1] == 0)
    assert out.X[40, 1] == pytest.approx(-0.5 * 2.0 * 20 / 40)
    assert np.allclose(out.X[60:, 1], -1.0)  # cap * spread, held to the end
    assert out.labels[20:].all() and not out.labels[:20].any()
    assert out.events == [(20, 100, 1)]


def test_inject_drift_checks_inputs():
    X = np.zeros((50, 1))
    with pytest.raises(ValueError):
        tg.inject_drift(X, start=50, duration=5)
    with pytest.raises(ValueError):
        tg.inject_drift(X, start=0, duration=0)
    with pytest.raises(ValueError):
        tg.inject_drift(X, start=0, duration=5, series=1)


def test_first_alarm_counts_from_start_and_respects_persist_and_horizon():
    s = np.array([5, 0, 0, 2, 0, 2, 2, 2, np.nan, 2], dtype=float)
    assert first_alarm(s, 1.0, start=1, horizon=9) == 2  # index 3, two after start
    assert first_alarm(s, 1.0, start=1, horizon=2) is None
    assert first_alarm(s, 1.0, start=1, horizon=9, persist=3) == 6  # ends at index 7
    assert first_alarm(s, 1.0, start=8, horizon=2, persist=2) is None  # NaN breaks the run


def test_equal_rate_threshold_zero_is_the_maximum():
    s = np.array([1.0, np.nan, 3.0, 2.0])
    assert equal_rate_threshold(s, 0.0) == 3.0
    assert equal_rate_threshold(np.arange(1000.0), 0.01) == pytest.approx(989, abs=1)


def test_window_mean_warns_of_drift_in_noise_sooner_than_raw():
    report = tg.drift_delay(
        _noise(),
        candidates=[tg.Raw(), tg.WindowStats(window=32, stats=("mean",))],
        n_events=12,
        seed=1,
    )
    raw, mean = "Raw()", repr(tg.WindowStats(window=32, stats=("mean",)))
    assert report.ranking[0] == mean
    for d in report.durations:
        assert report.median_delay(mean, d) <= report.median_delay(raw, d)
    assert 0.0 <= report.chance[raw] < 0.5
    assert report.overall(mean) > report.overall(raw)
    assert report.overall(mean) <= 1.0
    assert "samples" in report.table()


def test_every_candidate_sees_the_same_drifts_and_reports_are_reproducible():
    cands = [tg.Raw(), tg.WindowStats(window=16, stats=("mean",))]
    a = tg.drift_delay(_noise(), candidates=cands, n_events=5, seed=3)
    b = tg.drift_delay(_noise(), candidates=cands, n_events=5, seed=3)
    assert a.delays == b.delays
    assert all(len(v) == 5 for row in a.delays.values() for v in row.values())


def test_a_transform_blind_to_level_scores_near_chance():
    # the rolling std of white noise hardly reacts to a slow level drift
    report = tg.drift_delay(
        _noise(),
        candidates=[tg.Raw(), tg.WindowStats(window=32, stats=("std",))],
        durations=[299],
        n_events=20,
        seed=0,
    )
    blind = repr(tg.WindowStats(window=32, stats=("std",)))
    assert report.ranking[-1] == blind
    assert report.overall(blind) < 0.25
    assert abs(report.detection_rate(blind, 299) - report.chance[blind]) <= 0.25


def test_median_delay_is_inf_when_half_or_more_miss():
    report = tg.drift_delay(_noise(), candidates=[tg.Raw()], durations=[10], n_events=4)
    report.delays["Raw()"][10] = [5.0, float("nan"), float("nan"), 7.0]
    assert math.isinf(report.median_delay("Raw()", 10))
    assert math.isinf(report.drift_at_alarm("Raw()", 10))
    report.delays["Raw()"][10] = [5.0, 6.0, float("nan"), 7.0]
    assert report.median_delay("Raw()", 10) == 6.5
    assert report.drift_at_alarm("Raw()", 10) == pytest.approx(min(6.5 / 10, 1.0) * 2.0)


def test_a_pipeline_with_the_best_candidate_leaves_the_report_unfitted():
    report = tg.drift_delay(
        _noise(), candidates=[tg.Raw(), tg.WindowStats(window=32, stats=("mean",))], n_events=6
    )
    assert report.best() == report.ranking[0]
    best = report.candidates[report.best()]
    pipe = tg.Pipeline([best]).fit(_noise())
    fitted = pipe.steps_[0][1]
    assert repr(fitted) == report.ranking[0] and fitted is not best  # the pipeline fits a copy


def test_too_long_horizon_is_refused():
    with pytest.raises(ValueError):
        tg.drift_delay(_noise(300), candidates=[tg.Raw()], horizon=500)


def test_a_drift_of_almost_nothing_scores_no_better_than_chance():
    # the threshold must not be set on the noise it is tested against: a drift of
    # 1e-9 spreads must not "detect" itself where the noise sat near the maximum
    cands = [tg.Raw(), tg.WindowStats(window=32, stats=("mean",))]
    report = tg.drift_delay(_noise(), candidates=cands, cap=1e-9, n_events=40, seed=1)
    for label in report.delays:
        assert report.delays[label] == report.clean_delays[label]
        assert report.overall(label) == pytest.approx(0.0)


def test_look_ahead_is_added_to_the_delay():
    t = np.arange(3000)
    rng = np.random.default_rng(0)
    X = np.c_[np.sin(2 * np.pi * t / 50), np.cos(2 * np.pi * t / 50)] + 0.1 * rng.normal(
        size=(3000, 2)
    )
    report = tg.drift_delay(X, candidates=[tg.CycleAligner(period=50)], n_events=10, seed=0)
    label = report.ranking[0]
    ahead = report.lookahead[label]
    assert ahead > 0
    hits = [d for ds in report.delays[label].values() for d in ds if not math.isnan(d)]
    assert hits  # it does detect


def test_running_min_and_persist_through_drift_delay():
    s = np.array([3.0, 1.0, 4.0, 5.0, np.nan, 6.0])
    assert np.allclose(running_min(s, 2)[1:4], [1.0, 1.0, 4.0])
    assert np.isnan(running_min(s, 2)[0]) and np.isnan(running_min(s, 2)[4:]).all()
    one = tg.drift_delay(_noise(), candidates=[tg.Raw()], n_events=8, seed=2)
    three = tg.drift_delay(_noise(), candidates=[tg.Raw()], n_events=8, seed=2, persist=3)
    assert three.persist == 3
    assert all(len(v) == 8 for v in three.delays["Raw()"].values())
    assert one.persist == 1


def test_drifts_of_one_duration_do_not_depend_on_the_others():
    cands = [tg.Raw()]
    a = tg.drift_delay(_noise(), candidates=cands, durations=[50, 200], horizon=300, n_events=6)
    b = tg.drift_delay(_noise(), candidates=cands, durations=[200], horizon=300, n_events=6)
    assert a.delays["Raw()"][200] == b.delays["Raw()"][200]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"false_alarm": 1.0},
        {"false_alarm": -0.1},
        {"persist": 0},
        {"n_events": 0},
        {"horizon": 0},
        {"durations": [10, 10]},
    ],
)
def test_bad_arguments_are_refused(kwargs):
    with pytest.raises(ValueError):
        tg.drift_delay(_noise(), candidates=[tg.Raw()], **kwargs)


def test_excluded_times_never_alarm_and_do_not_set_thresholds():
    X = _noise(2000)
    X[1500, :] += 50.0  # a glitch where two recordings were joined
    exclude = np.zeros(2000, dtype=bool)
    exclude[1500] = True
    cands = [tg.WindowStats(window=16, stats=("mean",))]
    blind = tg.drift_delay(X, candidates=cands, n_events=10, seed=0)
    masked = tg.drift_delay(X, candidates=cands, n_events=10, seed=0, exclude=exclude)
    label = masked.ranking[0]
    assert masked.overall(label) > blind.overall(label)
    with pytest.raises(ValueError):
        tg.drift_delay(X, candidates=cands, exclude=exclude[:10])


def test_best_falls_back_to_raw_when_nothing_beats_chance():
    report = tg.drift_delay(
        _noise(),
        candidates=[tg.Raw(), tg.WindowStats(window=32, stats=("std",))],
        cap=1e-9,
        n_events=10,
    )
    assert report.best() == "Raw()"


def test_search_target_drift_is_drift_delay():
    cands = [tg.Raw(), tg.WindowStats(window=16, stats=("mean",))]
    via_search = tg.search(
        _noise(), candidates=cands, seed=3, target="drift", drift_options={"n_events": 5}
    )
    direct = tg.drift_delay(_noise(), candidates=cands, n_events=5, seed=3)
    assert isinstance(via_search, tg.DriftReport)
    assert via_search.delays == direct.delays
    assert via_search.best() == direct.best()


def test_search_target_drift_turns_events_into_exclude():
    X = _noise(2000)
    X[1500, :] += 50.0
    exclude = np.zeros(2000, dtype=bool)
    exclude[1500] = True
    cands = [tg.WindowStats(window=16, stats=("mean",))]
    via_search = tg.search(
        X,
        events=[(1500, 1501)],
        candidates=cands,
        seed=0,
        target="drift",
        drift_options={"n_events": 10},
    )
    direct = tg.drift_delay(X, candidates=cands, n_events=10, seed=0, exclude=exclude)
    assert via_search.delays == direct.delays


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": "drift", "kinds": ["spike"]},
        {"target": "drift", "n_events": 7},
        {"target": "drift", "length": 20},
        {"target": "drift", "drift_options": {"seed": 1}},
        {"target": "drift", "drift_options": {"exclude": None}},
        {"drift_options": {"persist": 2}},
        {"target": "slow"},
    ],
)
def test_search_target_refuses_mixed_arguments(kwargs):
    with pytest.raises(ValueError):
        tg.search(_noise(300), candidates=[tg.Raw()], **kwargs)


def test_search_default_target_is_unchanged():
    report = tg.search(_noise(600), candidates=[tg.Raw()], seed=0)
    assert isinstance(report, tg.SearchReport)


def test_event_ranges_are_clipped_to_the_data():
    from tingescan.search import _event_mask

    mask = _event_mask([(-10, -5), (-3, 2), (8, 50)], 10)
    assert mask.tolist() == [True, True] + [False] * 6 + [True, True]


def test_search_target_drift_passes_drift_options_and_refuses_odd_strengths():
    cands = [tg.Raw(), tg.WindowStats(window=16, stats=("mean",))]
    report = tg.search(
        _noise(),
        candidates=cands,
        seed=0,
        target="drift",
        drift_options={"n_events": 4, "persist": 3, "horizon": 200},
    )
    assert report.horizon == 200
    assert all(len(v) == 4 for row in report.delays.values() for v in row.values())
    with pytest.raises(ValueError):
        tg.search(_noise(300), candidates=[tg.Raw()], target="drift", strengths=0.5)
    with pytest.raises(ValueError):
        tg.search(_noise(300), candidates=[tg.Raw()], target="drift", strengths=np.ones((2, 2)))


def test_search_events_outside_the_data_are_clipped():
    X = _noise(1200)
    a = tg.search(X, candidates=[tg.Raw()], events=[(300, 320), (-50, -40)], seed=0)
    b = tg.search(X, candidates=[tg.Raw()], events=[(300, 320)], seed=0)
    assert a.known == b.known
