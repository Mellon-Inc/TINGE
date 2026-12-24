import numpy as np

from tingescan._metrics import event_auc


def test_event_auc_perfect_and_chance():
    s = np.zeros(1000)
    s[500] = 5.0
    assert event_auc(s, [(500, 501)], margin=20) == 1.0
    rng = np.random.default_rng(0)
    values = [
        event_auc(rng.normal(size=3000), [(1000, 1001), (2000, 2001)], margin=30)
        for _ in range(200)
    ]
    assert abs(np.mean(values) - 0.5) < 0.05


def test_event_auc_ties_nan_and_exclude():
    assert event_auc(np.ones(500), [(200, 210)], margin=5) == 0.5
    s = np.zeros(500)
    s[:50] = np.nan  # warm-up
    s[300] = 1.0
    excluded = np.zeros(500, dtype=bool)
    excluded[100] = True
    s[100] = 9.0  # a known anomaly elsewhere, kept out of the normal windows
    assert event_auc(s, [(300, 301)], margin=10, exclude=excluded) == 1.0
    assert np.isnan(event_auc(np.full(100, np.nan), [(10, 20)], margin=2))


def test_event_auc_with_clean_scores_and_reach():
    s = np.zeros(1000)
    s[300:700] = 5.0  # an event at 300 and the reaction it leaves behind (like ptp)
    clean = np.zeros(1000)
    # from the same scores, the lingering reaction counts as normal stretches
    assert event_auc(s, [(300, 301)], margin=10) < 0.8
    # keeping the reaction out, or comparing with the clean run, fixes that
    assert event_auc(s, [(300, 301)], margin=10, reach=(0, 400)) == 1.0
    assert event_auc(s, [(300, 301)], margin=10, normal=clean) == 1.0
