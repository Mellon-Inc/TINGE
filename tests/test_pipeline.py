import numpy as np
import pytest
from scipy.stats import rankdata

import tingescan as tg

RNG = np.random.default_rng(7)


def _auc(scores, labels):
    """Area under the ROC curve via ranks, ignoring NaN scores."""
    ok = ~np.isnan(scores)
    s, y = scores[ok], labels[ok].astype(bool)
    ranks = rankdata(s)
    n_pos, n_neg = y.sum(), (~y).sum()
    return (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _three_sensors(n=1200, start=800, stop=900):
    base = np.cumsum(RNG.normal(size=n))
    X = base[:, None] + 0.3 * RNG.normal(size=(n, 3))
    X[start:stop, 2] = X[start - 100 : stop - 100, 2]  # c replays old values: in range, out of step
    return X


def test_scores_cover_input_with_nan_warmup():
    X = RNG.normal(size=(400, 2))
    pipe = tg.Pipeline([tg.Slope(window=11), tg.BandPower(window=32, step=4)]).fit(X)
    scores = pipe.score(X)
    assert scores.shape == (400,)
    assert np.isnan(scores[:31]).all()
    assert np.isfinite(scores[31:]).all()


def test_windowed_output_is_held_until_next_window():
    X = RNG.normal(size=(300, 1))
    pipe = tg.Pipeline([tg.BandPower(window=32, step=4)]).fit(X)
    pipe.score(X)
    # windows end at 31, 35, 39...; times 32-34 reuse the window ending at 31
    assert np.array_equal(pipe.explain(31).deviation, pipe.explain(34).deviation)
    assert not np.array_equal(pipe.explain(34).deviation, pipe.explain(35).deviation)


def test_transform_reveals_what_raw_misses():
    n = 2000
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 50) + 0.05 * RNG.normal(size=n)
    x[1500:1600] = np.sin(2 * np.pi * t[1500:1600] / 12)  # faster, same amplitude
    labels = np.zeros(n, dtype=bool)
    labels[1500:1600] = True
    train = x[:1000]
    raw = tg.Pipeline([tg.Raw()]).fit(train).score(x)
    band = tg.Pipeline([tg.BandPower(window=48)]).fit(train).score(x)
    assert _auc(band, labels) > 0.9
    assert _auc(band, labels) > _auc(raw, labels) + 0.2


def test_explain_names_the_series_and_transform():
    X = _three_sensors()
    pipe = tg.Pipeline(
        [tg.Slope(window=21, orders=(1,)), tg.RollingCorr(window=50, pairs=False)]
    ).fit(X[:600], series_names=["a", "b", "c"])
    scores = pipe.score(X)
    t = int(np.nanargmax(scores))
    assert 800 <= t < 950
    exp = pipe.explain(t)
    assert next(iter(exp.by_series())) == "c"
    assert next(iter(exp.by_transform())) == "rollingcorr"
    assert exp.top(1)[0]["feature"] == "rollingcorr/c:corr_shift"


def test_explanation_tables_are_consistent():
    X = RNG.normal(size=(300, 2))
    pipe = tg.Pipeline([tg.Slope(window=11), tg.WindowStats(window=20)]).fit(X)
    pipe.score(X)
    exp = pipe.explain(150)
    n_feat = len(pipe.feature_names_)
    assert len(exp.contribution) == len(exp.deviation) == n_feat
    assert set(exp.by_transform()) == {"slope", "windowstats"}
    assert set(exp.by_series()) == {"x0", "x1"}
    assert np.isclose(sum(exp.by_series().values()), exp.contribution.sum())
    assert {len(v) for v in exp.as_dict().values()} == {n_feat}
    # with the default max-aggregating ZScore, the top feature is the most deviant one
    assert exp.top(1)[0]["feature"] == exp.top(1, by="deviation")[0]["feature"]
    assert str(exp).startswith("time 150, score")


def test_explain_errors():
    X = RNG.normal(size=(200, 1))
    pipe = tg.Pipeline([tg.WindowStats(window=20)]).fit(X)
    with pytest.raises(RuntimeError):
        pipe.explain(100)
    pipe.score(X)
    with pytest.raises(ValueError):
        pipe.explain(5)  # warm-up
    assert pipe.explain(100, X=X).time == 100


class NearestTrainDistance:
    """A minimal scikit-learn style detector: distance to the nearest training row."""

    def fit(self, X, y=None):
        self.train_ = np.asarray(X)[::5]
        return self

    def decision_function(self, X):
        d = ((np.asarray(X)[:, None, :] - self.train_[None]) ** 2).sum(axis=-1)
        return np.sqrt(d.min(axis=1))


def test_any_fit_decision_function_detector_works():
    X = _three_sensors()
    pipe = tg.Pipeline([tg.RollingCorr(window=50)], detector=NearestTrainDistance())
    scores = pipe.fit(X[:600]).score(X)
    assert 800 <= np.nanargmax(scores) < 950
    assert not hasattr(pipe.detector, "train_")  # the detector passed in stays unfitted


def test_pyod_detector():
    pytest.importorskip("pyod")
    from pyod.models.iforest import IForest

    X = _three_sensors()
    pipe = tg.Pipeline([tg.RollingCorr(window=50)], detector=IForest(random_state=0))
    scores = pipe.fit(X[:600]).score(X)
    labels = np.zeros(len(X), dtype=bool)
    labels[800:900] = True
    assert _auc(scores, labels) > 0.8


def test_fit_leaves_given_transforms_unfitted():
    rc = tg.RollingCorr(window=20)
    tg.Pipeline([rc]).fit(RNG.normal(size=(200, 2)))
    assert not hasattr(rc, "reference_")


def test_series_names_from_dataframe_like_input():
    class Frame:
        columns = ["temp", "pressure"]

        def __init__(self, values):
            self.values = values

        def __array__(self, dtype=None, copy=None):
            return self.values.astype(dtype or float)

    pipe = tg.Pipeline([tg.Raw()]).fit(Frame(RNG.normal(size=(50, 2))))
    assert pipe.feature_names_ == ["raw/temp", "raw/pressure"]


def test_step_names():
    pipe = tg.Pipeline([tg.Slope(), tg.Slope(window=11), ("slope_2", tg.Raw())])
    assert [name for name, _ in pipe._named] == ["slope", "slope_3", "slope_2"]
    with pytest.raises(ValueError):
        tg.Pipeline([("a", tg.Raw()), ("a", tg.Slope())])
    with pytest.raises(TypeError):
        tg.Pipeline([object()])


def test_input_checks():
    pipe = tg.Pipeline([tg.Raw()]).fit(RNG.normal(size=(50, 2)))
    with pytest.raises(ValueError):
        pipe.score(RNG.normal(size=(50, 3)))
    bad = RNG.normal(size=(50, 2))
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        pipe.score(bad)
    with pytest.raises(ValueError):
        tg.Pipeline([])


def test_detector_must_return_one_score_per_row():
    class Broken:
        def fit(self, X, y=None):
            return self

        def decision_function(self, X):
            return np.zeros(1)

    pipe = tg.Pipeline([tg.Raw()], detector=Broken()).fit(RNG.normal(size=(50, 1)))
    with pytest.raises(ValueError):
        pipe.score(RNG.normal(size=(50, 1)))


def test_refit_forgets_the_last_scored_features():
    X = RNG.normal(size=(300, 2))
    pipe = tg.Pipeline([tg.RollingCorr(window=30)]).fit(X)
    pipe.score(X)
    pipe.fit(RNG.normal(size=(300, 2)))
    with pytest.raises(RuntimeError, match="call score"):
        pipe.explain(200)
    assert pipe.explain(200, X=X).score == pytest.approx(pipe.score(X)[200])
