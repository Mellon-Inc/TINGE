import numpy as np
import pytest
from scipy.stats import rankdata

import tingescan as tg

RAMP = 0.275  # where the generated cycle rises fastest, as a fraction of the cycle


def make_cycles(n_cycles=40, base_len=200, jitter=15, seed=0, noise=0.03):
    """Idle, ramp up, rippled plateau, ramp down, idle; each cycle stretched to its own length."""
    rng = np.random.default_rng(seed)
    lengths = base_len + rng.integers(-jitter, jitter + 1, size=n_cycles)
    parts = []
    for n in lengths:
        u = np.arange(n) / n
        y = np.interp(u, [0, 0.2, 0.35, 0.7, 0.85, 1], [0, 0, 1, 1, 0, 0])
        y = y + 0.2 * np.sin(2 * np.pi * u * 6) * ((u > 0.35) & (u < 0.7))
        parts.append(y)
    x = np.concatenate(parts) + noise * rng.normal(size=lengths.sum())
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    return x, starts, lengths


def _auc(scores, labels):
    ok = ~np.isnan(scores)
    s, y = scores[ok], labels[ok]
    ranks = rankdata(s)
    n_pos, n_neg = y.sum(), (~y).sum()
    return (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@pytest.mark.parametrize("seed,jitter", [(0, 15), (1, 30), (2, 0)])
def test_find_cycles_lands_on_the_same_point_of_every_cycle(seed, jitter):
    x, true_starts, lengths = make_cycles(seed=seed, jitter=jitter)
    found = tg.find_cycles(x)
    assert len(found) >= len(true_starts) - 1
    ramp = true_starts + RAMP * lengths  # the same point of every true cycle
    err = np.array([s - ramp[np.argmin(np.abs(ramp - s))] for s in found])
    assert np.abs(err - np.median(err)).max() <= 4  # 2 % of a cycle


def test_find_cycles_rejects_noise():
    with pytest.raises(ValueError):
        tg.find_cycles(np.random.default_rng(0).normal(size=2000))


def test_trigger_starts():
    sig = np.zeros(100)
    for s in (10, 40, 70):
        sig[s : s + 5] = 1.0
    sig[41] = 0.0  # chatter inside a pulse
    assert tg.trigger_starts(sig).tolist() == [10, 40, 70]


def test_trigger_starts_when_every_pulse_chatters():
    sig = np.zeros(400)
    for s in range(10, 400, 40):
        sig[s : s + 6] = 1.0
        sig[s + 1] = 0.0  # every pulse bounces once
    assert tg.trigger_starts(sig).tolist() == list(range(10, 400, 40))


def _bouncing_trigger(starts, n, bounces, spacing):
    """Pulses of 5 samples at ``starts``, each followed by 1-sample bounces ``spacing`` apart."""
    trig = np.zeros(n)
    for s in starts:
        trig[s : s + 5] = 1.0
        for b in range(1, bounces + 1):
            trig[s + 4 + spacing * b] = 1.0
    return trig


@pytest.mark.parametrize("n_cycles", [4, 5, 40])
@pytest.mark.parametrize("bounces", [2, 3])
def test_bounces_closer_than_a_cycle_can_be_are_chatter(n_cycles, bounces):
    x, starts, lengths = make_cycles(n_cycles=n_cycles, seed=5)
    starts = starts + 50  # idle first, so that the first pulse rises too
    X = np.c_[np.r_[np.zeros(50), x], _bouncing_trigger(starts, len(x) + 50, bounces, 3)]
    assert tg.trigger_starts(X[:, 1]).tolist() == starts.tolist()
    aligner = tg.CycleAligner(trigger=1).fit(X)
    assert abs(aligner.cycle_length_ - np.median(lengths[:-1])) <= 2
    assert aligner.cycle_starts(X).tolist() == starts.tolist()


def test_longer_bounces_need_enough_cycles_when_every_pulse_bounces_twice():
    x, starts, _ = make_cycles(n_cycles=6, seed=5)
    starts = starts + 50
    trig = _bouncing_trigger(starts, len(x) + 50, 2, 8)  # bounce gaps of 8 samples
    assert tg.trigger_starts(trig).tolist() == starts.tolist()


def _switch_off_bounce(seed=5, n_cycles=40):
    """ON for 80 % of each cycle, then one 1-sample bounce 3 samples after it switches off."""
    x, starts, lengths = make_cycles(n_cycles=n_cycles, seed=seed)
    starts = starts + 50
    X = np.c_[np.r_[np.zeros(50), x], np.zeros(len(x) + 50)]
    for s, n in zip(starts, lengths, strict=True):
        X[s : s + int(0.8 * n), 1] = 1.0
        X[s + int(0.8 * n) + 3, 1] = 1.0
    return X, starts, lengths


def test_min_off_handles_a_bounce_when_the_trigger_switches_off():
    X, starts, lengths = _switch_off_bounce()
    aligner = tg.CycleAligner(trigger=1, min_off=10).fit(X)
    assert aligner.min_gap_ == 0
    assert aligner.cycle_starts(X).tolist() == starts.tolist()
    assert abs(aligner.cycle_length_ - np.median(lengths[:-1])) <= 2
    assert np.median(np.abs(aligner.transform(X)[:, 0])) < 2
    assert "min_off=10" in repr(aligner)


def _low_before(trig, t):
    """Samples ``trig`` stays below 0.5 just before time ``t``."""
    run = 0
    while run < t and trig[t - 1 - run] < 0.5:
        run += 1
    return run


@pytest.mark.parametrize("cut", ["start", 7, 60, 120, "off", "dip", "bounce", "low"])
def test_min_off_does_not_depend_on_where_the_data_begins(cut):
    X, starts, lengths = _switch_off_bounce()
    off = int(0.8 * lengths[5])  # where the trigger of cycle 5 switches off
    at = {"start": 0, "off": off, "dip": off + 1, "bounce": off + 3, "low": off + 6}
    begin = starts[5] + at.get(cut, cut)  # in a pulse, in the dip before the bounce, ...
    trig = X[begin:, 1]
    later = (starts[starts > begin] - begin).tolist()
    expected = later if _low_before(trig, later[0]) >= 10 else later[1:]
    assert tg.trigger_starts(trig, min_off=10).tolist() == expected
    aligner = tg.CycleAligner(trigger=1, min_off=10).fit(X[begin:])
    assert aligner.cycle_starts(X[begin:]).tolist() == expected
    assert np.median(np.abs(aligner.transform(X[begin:])[:, 0])) < 2


def test_min_off_counts_the_low_samples_just_before_each_rise():
    pulse = [1.0] * 5
    trig = np.r_[[0.0] * 10, pulse, [0.0] * 9, pulse, [0.0] * 10, pulse]
    assert tg.trigger_starts(trig, min_off=10).tolist() == [10, 39]  # 9 low samples: dropped
    assert tg.trigger_starts(trig[1:], min_off=10).tolist() == [38]  # 9 at the start: dropped
    assert tg.trigger_starts(trig, min_off=9).tolist() == [10, 24, 39]
    with_nan = trig.copy()
    with_nan[30] = np.nan  # neither low nor high: no rise, and the low stretch goes on
    assert tg.trigger_starts(with_nan, level=0.5, min_off=10).tolist() == [10, 39]
    assert tg.trigger_starts(with_nan, level=0.5, min_gap=0).tolist() == [10, 24, 39]


def test_min_off_drops_bounces_on_switching_on_and_keeps_a_glitch_to_one_cycle():
    x, starts, _ = make_cycles(n_cycles=20, seed=3)
    starts = starts + 50
    trig = np.zeros(len(x) + 50)
    for s in starts:
        trig[s : s + 30] = 1.0
        trig[s + 1] = 0.0  # on, off, on again as the contact closes
        trig[s + 3] = 0.0
    assert tg.trigger_starts(trig, min_off=5).tolist() == starts.tolist()
    glitch = trig.copy()
    glitch[starts[10] - 80] = 1.0  # one stray sample while the trigger is low
    found = tg.trigger_starts(glitch, min_off=5).tolist()
    assert found == sorted([*starts.tolist(), starts[10] - 80])  # one extra cycle, no more
    X = np.c_[np.r_[np.zeros(50), x], glitch]
    aligner = tg.CycleAligner(trigger=1, min_off=5).fit(X)
    assert aligner.cycle_starts(X).tolist() == found


def test_min_off_needs_a_trigger_and_at_least_one_sample():
    with pytest.raises(ValueError, match="pass trigger"):
        tg.CycleAligner(min_off=10)
    for bad in (0, -1, True, float("nan")):
        with pytest.raises(ValueError, match="min_off"):
            tg.CycleAligner(trigger=1, min_off=bad)
        with pytest.raises(ValueError, match="min_off"):
            tg.trigger_starts(np.r_[0.0, 1.0, 0.0, 1.0], min_off=bad)


def test_a_trigger_that_rises_every_few_samples_is_refused():
    X = np.c_[np.random.default_rng(0).normal(size=600), np.tile([0.0, 1.0, 1.0], 200)]
    with pytest.raises(ValueError, match="too short"):
        tg.CycleAligner(trigger=1).fit(X)


@pytest.mark.parametrize("pause", [0, 400, 2000])
def test_a_pause_between_cycles_does_not_merge_cycles(pause):
    x, starts, lengths = make_cycles(n_cycles=40, seed=4)
    trig = np.zeros_like(x)
    for s in starts:
        trig[s : s + 5] = 1.0
    cut = starts[20]  # the machine idles for `pause` samples before cycle 20
    X = np.r_[np.c_[x[:cut], trig[:cut]], np.zeros((pause, 2)), np.c_[x[cut:], trig[cut:]]]
    rises = np.where(starts >= cut, starts + pause, starts)[1:]  # the first pulse is no rise
    assert tg.trigger_starts(X[:, 1]).tolist() == rises.tolist()
    aligner = tg.CycleAligner(trigger=1).fit(X)
    assert abs(aligner.cycle_length_ - np.median(lengths)) <= 2
    assert aligner.cycle_starts(X).tolist() == rises.tolist()


def test_trigger_spacing_is_learned_in_fit():
    x, starts, lengths = make_cycles(n_cycles=20)
    trig = np.zeros_like(x)
    for s in starts:
        trig[s : s + 5] = 1.0
        trig[s + 1] = 0.0
    X = np.c_[x, trig]
    aligner = tg.CycleAligner(trigger=1).fit(X[150:])  # recording starts mid-cycle
    assert abs(aligner.cycle_length_ - np.median(lengths)) <= 2
    found = aligner.cycle_starts(X[150:])
    assert np.diff(found).min() > 100  # no start on a bounce
    # the trigger only marks the cycles; its jittering edges are not scored
    out = aligner.transform(X)
    assert np.all(out[:, 1] == 0)
    assert np.all(aligner.deviation(X).values[:, :, 1] == 0)


def test_the_last_incomplete_cycle_gets_its_start():
    x, starts, lengths = make_cycles(n_cycles=30, jitter=15, seed=3)
    aligner = tg.CycleAligner().fit(x[: starts[20]])
    ramp = starts + RAMP * lengths
    for k in range(22, 29):
        # data stops 0.6 to 0.8 of a cycle after a rise; past 0.7 the next
        # start's search range used to be cut by the data end
        for f in (0.6, 0.7, 0.75, 0.8):
            end = int(ramp[k] + f * lengths[k])
            found = aligner.cycle_starts(x[:end])
            offset = np.median(found[:-1] - ramp[: len(found) - 1])  # where in the ramp starts sit
            assert abs(found[-1] - ramp[k] - offset) <= 4, (k, f)


def test_period_is_found_under_a_drift():
    x, starts, lengths = make_cycles(n_cycles=40, jitter=0)
    drifted = x + np.linspace(0, 2.0, len(x))
    assert abs(tg.CycleAligner().fit(drifted).cycle_length_ - 200) <= 2


def test_input_shorter_than_a_cycle():
    x, starts, lengths = make_cycles(n_cycles=20)
    aligner = tg.CycleAligner().fit(x)
    with pytest.raises(ValueError, match="no cycle found"):
        aligner.transform(x[:150])
    with pytest.raises(ValueError, match="no cycle found"):
        aligner.locate(10, x[:150])
    assert len(aligner.cycles(x[:150])) == 0


def _with_local_bump(x, starts, lengths, cycle, lo=0.88, hi=0.95, size=0.3):
    x = x.copy()
    a = starts[cycle] + int(lo * lengths[cycle])
    b = starts[cycle] + int(hi * lengths[cycle])
    x[a:b] += size  # stays inside the signal's overall range
    return x, a, b


def test_deviation_points_to_the_cycle_and_position():
    x, starts, lengths = make_cycles()
    x, a, b = _with_local_bump(x, starts, lengths, cycle=30)
    aligner = tg.CycleAligner().fit(x[: starts[20]])
    dev = aligner.deviation(x)
    k, j = np.unravel_index(np.abs(dev.values[:, :, 0]).argmax(), dev.values.shape[:2])
    assert dev.starts[k] <= (a + b) // 2 < dev.ends[k]
    cycle, position = aligner.locate((a + b) // 2, x)
    assert cycle[0] == k
    assert abs(position[0] - j / aligner.n_points) < 0.05
    assert np.abs(dev.values[k, :, 0]).max() > 5


def test_alignment_reveals_a_local_change_that_raw_values_hide():
    x, starts, lengths = make_cycles()
    x, a, b = _with_local_bump(x, starts, lengths, cycle=30)
    labels = np.zeros(len(x), dtype=bool)
    labels[a:b] = True
    train = x[: starts[20]]
    raw = tg.Pipeline([tg.Raw()]).fit(train).score(x)
    whole_cycle = tg.Pipeline([tg.WindowStats(window=200)]).fit(train).score(x)
    aligned = tg.Pipeline([tg.Raw()], align=tg.CycleAligner()).fit(train).score(x)
    assert _auc(aligned, labels) > 0.95
    assert _auc(aligned, labels) > _auc(raw, labels) + 0.2
    assert _auc(aligned, labels) > _auc(whole_cycle, labels) + 0.1  # statistics dilute it


def test_trigger_column_gives_exact_starts():
    x, starts, lengths = make_cycles(n_cycles=10)
    trig = np.zeros_like(x)
    for s in starts:
        trig[s : s + 5] = 1.0
    X = np.c_[x, trig]
    aligner = tg.CycleAligner(trigger=1).fit(X)
    assert aligner.cycle_starts(X).tolist() == starts[1:].tolist()  # no rise at t = 0
    assert aligner.cycles(X).values.shape == (8, 100, 2)


def test_transform_shape_and_pipeline_metadata():
    x, starts, lengths = make_cycles(n_cycles=15)
    X = np.c_[x, 0.5 * x + 0.01 * np.random.default_rng(1).normal(size=len(x))]
    aligner = tg.CycleAligner()
    out = aligner.fit_transform(X)
    assert out.shape == X.shape
    assert np.isfinite(out).all()
    ripple = np.sin(2 * np.pi * np.arange(len(x)) / 20)  # a stronger, faster rhythm
    assert tg.CycleAligner().fit(np.c_[x, ripple]).cycle_length_ == pytest.approx(20, abs=1)
    assert tg.CycleAligner(reference=0).fit(np.c_[x, ripple]).cycle_length_ > 150
    pipe = tg.Pipeline(
        [tg.Raw(), tg.RollingCorr(window=40, pairs=False)], align=tg.CycleAligner()
    ).fit(X, series_names=["pos", "torque"])
    assert pipe.feature_names_ == [
        "raw/pos",
        "raw/torque",
        "rollingcorr/pos:corr_shift",
        "rollingcorr/torque:corr_shift",
    ]
    scores = pipe.score(X)
    exp = pipe.explain(int(np.nanargmax(scores)))
    assert set(exp.by_series()) == {"pos", "torque"}


def test_errors():
    x, starts, lengths = make_cycles(n_cycles=3)
    with pytest.raises(ValueError, match="no repeating cycle"):
        tg.CycleAligner(period=200).fit(x[: starts[2]])  # shorter than 3 periods
    with pytest.raises(ValueError, match="complete cycles"):
        tg.CycleAligner(period=200).fit(x)  # 3 periods long, fewer than 3 complete cycles
    with pytest.raises(RuntimeError):
        tg.CycleAligner().transform(x)
    with pytest.raises(ValueError):
        tg.CycleAligner(n_points=1)
    with pytest.raises(TypeError):
        tg.Pipeline([tg.Raw()], align="cycles")
