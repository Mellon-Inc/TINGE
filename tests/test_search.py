import math

import numpy as np
import pytest

import tingescan as tg


def _periodic(n=4000, seed=0):
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    a = np.sin(2 * np.pi * t / 80) + 0.05 * rng.normal(size=n)
    b = 0.5 * np.sin(2 * np.pi * t / 80 + 1.0) + 0.05 * rng.normal(size=n)
    return np.c_[a, b]


def test_search_ranks_transforms_per_kind():
    X = _periodic()
    report = tg.search(
        X,
        candidates=[tg.Raw(), tg.BandPower(window=80), tg.CycleAligner(period=80)],
        kinds=["spike", "frequency"],
        strengths=(1.0,),
    )
    sens = report.sensitivity
    assert set(sens) == {"Raw()", "BandPower(window=80)", "CycleAligner(period=80)"}
    assert sens["Raw()"]["spike"] > 0.9
    # same amplitude, faster: raw values do not show it, the transforms do
    assert sens["Raw()"]["frequency"] < 0.7
    assert (
        max(sens["BandPower(window=80)"]["frequency"], sens["CycleAligner(period=80)"]["frequency"])
        > 0.9
    )
    assert set(report.false_alarm) == set(sens)
    assert report.ranking[0] != "Raw()"
    assert "| candidate | spike | frequency |" in report.table()
    picks = report.recommended()
    assert picks["frequency"] != "Raw()"
    # the recipe in the docstring of recommended() and docs/parts.md
    labels = list(dict.fromkeys(picks.values())) or report.ranking[:1]
    pipe = tg.Pipeline([report.candidates[label] for label in labels])
    scores = pipe.fit(X[:2000]).score(X)
    assert scores.shape == (len(X),)


def test_smaller_anomalies_are_harder_to_see():
    def raw_spike(strength):
        report = tg.search(
            _periodic(), candidates=[tg.Raw()], kinds=["spike"], strengths=(strength,)
        )
        return report.sensitivity["Raw()"]["spike"]

    assert raw_spike(0.25) < raw_spike(1.0)


def test_default_candidates_follow_the_data():
    rng = np.random.default_rng(1)
    walk = np.cumsum(rng.normal(size=3000))
    names = {type(c).__name__ for c in tg.default_candidates(walk)}
    assert "RollingCorr" not in names  # one series
    assert "CycleAligner" not in names and "ForecastResidual" not in names  # no cycle
    names = {type(c).__name__ for c in tg.default_candidates(_periodic())}
    assert {"RollingCorr", "CycleAligner", "ForecastResidual", "Chain"} <= names


def test_default_search_runs_and_skips_what_cannot_fit():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(2500, 1))
    report = tg.search(
        X, candidates=[tg.Raw(), tg.WindowStats(window=30), tg.CycleAligner()], repeats=1
    )
    assert "CycleAligner()" in report.skipped  # white noise has no cycle
    assert "decouple" not in report.kinds  # one series
    assert set(report.sensitivity) == {"Raw()", "WindowStats(window=30)"}


def test_known_events_come_first_in_the_ranking():
    X = _periodic(seed=3)
    events = []
    t = np.arange(len(X))
    for a in (1200, 2600, 3400):  # real anomalies: the cycle runs faster
        X[a : a + 80, 0] = np.sin(2 * np.pi * t[a : a + 80] / 40)
        events.append((a, a + 80))
    report = tg.search(
        X,
        events=events,
        candidates=[tg.Raw(), tg.BandPower(window=80)],
        kinds=["spike"],
        repeats=1,
    )
    assert report.known["BandPower(window=80)"] > report.known["Raw()"]
    assert report.ranking[0] == "BandPower(window=80)"
    assert "known" in report.table()


def test_duplicate_candidates_rejected():
    with pytest.raises(ValueError):
        tg.search(_periodic(), candidates=[tg.Raw(), tg.Raw()])


def test_short_data_uses_fewer_then_shorter_events():
    from tingescan.search import _fit_events

    assert _fit_events(2000, 5, 100) == (5, 100)
    assert _fit_events(700, 5, 100) == (3, 100)
    assert _fit_events(300, 5, 100) == (2, 74)
    with pytest.raises(ValueError):
        _fit_events(20, 5, 100)
    # 2000 samples with a period of 100: the check part is short for 5 one-period events
    t = np.arange(2000)
    x = np.sign(np.sin(2 * np.pi * t / 100)) + 0.1 * np.random.default_rng(4).normal(size=t.size)
    report = tg.search(x, candidates=[tg.Raw(), tg.WindowStats(window=100)], kinds=["level"])
    assert 2 <= report.n_events < 5 or report.length < 100


@pytest.mark.parametrize("n", [150, 300, 800, 1000])
def test_default_search_on_short_two_series_data(n):
    # windows capped to the data used to come out identical, or too small for BandPower
    t = np.arange(n)
    rng = np.random.default_rng(5)
    X = np.c_[np.sin(2 * np.pi * t / 80), np.cos(2 * np.pi * t / 80)] + 0.1 * rng.normal(
        size=(n, 2)
    )
    labels = [repr(c) for c in tg.default_candidates(X[: int(0.6 * n)])]
    assert len(labels) == len(set(labels))
    report = tg.search(X, kinds=["spike", "level"])
    assert report.sensitivity


def test_a_long_window_keeps_the_events_full_length_on_short_data():
    # the checked part continues the fitted one, so a window's warm-up is spent
    # there, and only the events and their margins need room: the events keep
    # their length, and the long window is measured
    x = np.random.default_rng(6).normal(size=600)
    report = tg.search(x, candidates=[tg.Raw(), tg.WindowStats(window=230)], kinds=["level"])
    assert set(report.sensitivity) == {"Raw()", "WindowStats(window=230)"}
    assert (report.n_events, report.length) == (5, 12)  # 2 % of the data


def test_a_long_window_is_not_penalised_for_its_lingering_reaction():
    # a spike keeps WindowStats(400, ptp) high for 400 samples after it; those
    # samples must not count as normal stretches it fails to beat
    x = np.random.default_rng(7).normal(size=6000)
    cands = [tg.Raw(), tg.WindowStats(window=400, stats=("ptp",))]
    report = tg.search(x, candidates=cands, kinds=["spike"], strengths=(4.0,), length=120)
    assert report.sensitivity["WindowStats(window=400, stats=('ptp',))"]["spike"] > 0.95


def test_known_events_order_the_ranking_over_overall():
    from dataclasses import replace

    from tingescan.search import SearchReport

    report = SearchReport(
        candidates={"Raw()": tg.Raw(), "BandPower(window=80)": tg.BandPower(window=80)},
        kinds=["spike"],
        sensitivity={"Raw()": {"spike": 0.95}, "BandPower(window=80)": {"spike": 0.6}},
        false_alarm={"Raw()": 0.005, "BandPower(window=80)": 0.005},
        known={"Raw()": 0.5, "BandPower(window=80)": 0.9},
        skipped={},
    )
    assert max(report.sensitivity, key=report.overall) == "Raw()"
    assert report.ranking == ["BandPower(window=80)", "Raw()"]
    assert report.table().splitlines()[0].endswith("| known |")
    assert replace(report, known=None).ranking == ["Raw()", "BandPower(window=80)"]


def test_score_window_counts_the_samples_scores_share():
    from tingescan.search import score_window

    assert score_window(tg.Raw()) == 1
    assert score_window(tg.ForecastResidual(horizon=5)) == 1
    assert score_window(tg.CycleAligner(period=100)) == 1
    assert score_window(tg.WindowStats(window=50)) == 50
    # rows held for step - 1 more samples
    assert score_window(tg.WindowStats(window=50, step=10)) == 59
    # a later window counts in the rows of the step before: 1 + 9 + 3 * 5, held for 4
    chain = tg.Chain(tg.WindowStats(window=10, step=5), tg.WindowStats(window=4))
    assert score_window(chain) == 29


def test_chance_alarm_rate_grows_with_the_window():
    from tingescan.search import chance_alarm_rate

    rates = [chance_alarm_rate(w, 3600, 2400) for w in (1, 16, 64, 200)]
    assert rates == sorted(rates)
    assert rates[0] < 0.01
    assert rates[-1] > 0.05
    assert chance_alarm_rate(200, 3600, 2400) == rates[-1]  # deterministic
    # long data is simulated scaled down; raw scores still get a narrow allowance
    assert chance_alarm_rate(1, 600_000, 400_000) <= rates[0]
    assert chance_alarm_rate(5, 0, 100) == 0.0


def test_stability_counts_only_false_alarms_beyond_chance():
    from tingescan.search import SearchReport

    report = SearchReport({}, [], {}, {"a": 0.03, "b": 0.03}, None, {}, chance_alarm={"a": 0.04})
    assert report.stability("a") == 1.0
    assert report.stability("b") == pytest.approx(1 - 10 * 0.025 / 0.995)


def test_a_long_window_is_not_penalised_for_chance_on_white_noise():
    # without the allowance for chance, these seeds gave the 200-sample window
    # 4 to 8 % false alarms and a stability of 0.21 to 0.63
    cand = tg.WindowStats(window=200, stats=("std",))
    for seed in (8, 11, 12, 16):
        X = np.random.default_rng(seed).normal(size=(6000, 1))
        report = tg.search(X, candidates=[tg.Raw(), cand], kinds=["spike"], strengths=(1.0,))
        assert report.stability(repr(cand)) >= 0.8, seed


def test_a_real_change_in_normal_data_is_still_penalised():
    X = np.random.default_rng(0).normal(size=(6000, 1))
    X[3600:] *= 2.0  # the data after the fitted part is noisier
    cand = tg.WindowStats(window=50, stats=("std",))
    report = tg.search(X, candidates=[cand], kinds=["spike"], strengths=(1.0,))
    assert report.stability(repr(cand)) < 0.2


def test_score_context_covers_the_warm_up_and_two_cycles():
    from test_align import make_cycles

    from tingescan.search import score_context

    assert score_context(tg.Raw(), 0) == 0
    assert score_context(tg.WindowStats(window=50), 49) == 49
    x, _, _ = make_cycles(n_cycles=20)
    aligner = tg.CycleAligner().fit(x[:, None])
    assert score_context(aligner, 0) == math.ceil(2 * aligner.cycle_length_)
    chain = tg.Chain(tg.CycleAligner(), tg.WindowStats(window=10)).fit(x[:, None])
    assert score_context(chain, 9) >= 9 + 2 * 150


def test_checked_part_is_scored_as_a_continuation_of_the_fitted_part():
    from test_align import make_cycles

    x, _, _ = make_cycles(n_cycles=40)
    rng = np.random.default_rng(0)
    X = np.c_[x[:4000], 0.5 * x[:4000] + 0.01 * rng.normal(size=4000)]
    cand = tg.CycleAligner(period=196)
    report = tg.search(X, candidates=[cand], kinds=["spike"], strengths=(1.0,))
    # the split falls inside a cycle; scored on its own, the checked part began
    # with a partial cycle and drew 6.2 % false alarms, most of them there
    assert report.false_alarm[repr(cand)] < 0.01


def test_cycle_aligner_reach_covers_how_far_a_change_moves_its_scores():
    # cycles of 190 to 210 samples; a short change inside a cycle moves the start
    # found for it, and with it the scores of the cycles on both sides
    rng = np.random.default_rng(0)
    parts = []
    for n in 200 + rng.integers(-10, 11, size=40):
        u = np.arange(n) / n
        parts.append(np.interp(u, [0, 0.2, 0.35, 0.7, 0.85, 1], [0, 0, 1, 1, 0, 0]))
    x = np.concatenate(parts) + 0.03 * rng.normal(size=sum(len(p) for p in parts))
    pipe = tg.Pipeline([tg.CycleAligner()]).fit(x[:4000])
    before, after = pipe.steps_[0][1].reach()
    base = pipe.score(x)
    widest = (0, 0)
    for a in range(5000, 5200, 20):
        y = x.copy()
        y[a : a + 10] += 0.9
        moved = np.flatnonzero(np.abs(pipe.score(y) - base) > 1e-6)
        widest = (max(widest[0], a - moved.min()), max(widest[1], moved.max() - (a + 9)))
    assert widest[0] > 100 and widest[1] > 100  # more than the old quarter cycle
    assert widest[0] <= before and widest[1] <= after


def test_score_window_counts_a_window_that_is_not_a_number_as_one():
    class Auto(tg.Raw):
        window = None  # e.g. a transform that picks its window when fitted

    from tingescan.search import score_window

    assert score_window(Auto()) == 1
    # the search does not stop on such a candidate
    report = tg.search(_periodic(n=1200), candidates=[tg.Raw(), Auto()], kinds=["level"])
    assert len(report.sensitivity) == 2


def _varying_cycles(seed, n_cycles=15, base_len=100):
    """Cycles whose length and amplitude vary a little from one to the next."""
    rng = np.random.default_rng(seed)
    parts = []
    for n in base_len + rng.integers(-7, 8, size=n_cycles):
        u = np.arange(n) / n
        parts.append(
            (1 + 0.05 * rng.normal())
            * np.interp(u, [0, 0.2, 0.35, 0.7, 0.85, 1], [0, 0, 1, 1, 0, 0])
        )
    x = np.concatenate(parts)
    return x + 0.03 * rng.normal(size=len(x))


def test_autocorrelation_time_of_the_white_noise_reference():
    from tingescan.search import autocorrelation_time

    rng = np.random.default_rng(0)
    for w in (1, 16, 100):  # about 0.6 w, so twice it is a little over w
        sums = np.abs(np.convolve(rng.normal(size=20000), np.ones(w), mode="valid"))
        assert 0.3 * w <= autocorrelation_time(sums) <= max(1.2, 0.9 * w)


def test_autocorrelation_time_of_ar1_and_of_a_half_flat_stretch():
    from tingescan.search import autocorrelation_time

    rng = np.random.default_rng(1)
    e = rng.normal(size=20300)
    x = np.zeros_like(e)
    for i in range(1, len(e)):
        x[i] = 0.9 * x[i - 1] + e[i]
    tau = autocorrelation_time(x[300:])  # (1 + 0.9) / (1 - 0.9) = 19
    assert 14 <= tau <= 24
    # a flat half carries no information about how the scores move
    assert autocorrelation_time(np.r_[np.zeros(10000), x[300:10300]]) >= 0.8 * tau


def test_chance_counts_how_the_scores_move_not_only_the_window():
    # forecast residuals of cycles that vary from one to the next move in long
    # stretches without any window; keyed to the window alone, chance allowed
    # them 0.5 % and this seed lost a quarter of its stability on normal data
    from tingescan.search import chance_alarm_rate

    x = _varying_cycles(seed=21)
    label = "ForecastResidual(horizon=25)"
    report = tg.search(x, candidates=[tg.ForecastResidual(horizon=25)], kinds=["level"])
    n_fit = int(0.6 * len(x))
    assert report.chance_alarm[label] > 2 * chance_alarm_rate(1, n_fit, len(x) - n_fit)
    assert report.false_alarm[label] > 0.03
    assert report.stability(label) == 1.0


def test_a_level_shift_still_costs_raw_values_their_stability():
    x = _varying_cycles(seed=21)
    n_fit = int(0.6 * len(x))
    x[n_fit:] += 0.5 * x[:n_fit].std()
    report = tg.search(x, candidates=[tg.Raw()], kinds=["level"])
    assert report.stability("Raw()") == 0.0


def test_events_that_a_reaction_could_join_go_into_separate_copies():
    from tingescan.search import _copies, _draw_events

    check = np.random.default_rng(0).normal(size=(2400, 1))
    made = _draw_events(check, "level", 5, 50, 1.0, (0, 2400), np.random.default_rng(1))
    far = _copies(check, made, 450)
    near = _copies(check, made, 10)
    assert len(near) == 1 and len(near[0][1]) == 5
    assert sum(len(spans) for _, spans in far) == 5 and len(far) > 1
    for X, spans in far + near:
        assert all(a2 >= b1 for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False))
        changed = np.flatnonzero((X != check).any(axis=1))
        inside = np.zeros(len(check), dtype=bool)
        for a, b in spans:
            inside[a:b] = True
        assert inside[changed].all()  # each copy differs from check only at its events
    for _, spans in far:
        assert all(a2 - b1 >= 450 for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False))


def test_a_long_window_gains_nothing_from_neighbouring_events():
    # a long window's reaction to one injected event used to lift the next
    # event's peak: 5 events per injection scored higher than 1
    cand = tg.WindowStats(window=400, stats=("mean",))
    diffs = []
    for seed in range(10):
        x = np.random.default_rng(1000 + seed).normal(size=6000)
        kw = dict(
            candidates=[tg.Raw(), cand], kinds=["level"], strengths=(0.25,), length=120, seed=seed
        )
        five = tg.search(x, n_events=5, repeats=2, **kw).sensitivity[repr(cand)]["level"]
        one = tg.search(x, n_events=1, repeats=10, **kw).sensitivity[repr(cand)]["level"]
        diffs.append(five - one)
    assert abs(np.mean(diffs)) < 0.03
