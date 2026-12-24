import numpy as np
import pytest

pytest.importorskip("flaircast")

from tingescan import ForecastResidual, flair_forecaster  # noqa: E402


def test_flair_residual_runs_and_flags_missing_cycle():
    t = np.arange(480)
    x = 10 + np.sin(2 * np.pi * t / 24) + 0.05 * np.random.default_rng(0).normal(size=t.size)
    x[408:432] = 10.0
    fr = ForecastResidual(flair_forecaster("H", n_samples=30), context=240, horizon=24)
    out = fr.fit(x).transform(x)
    times = fr.output_times(len(x))
    resid = np.abs(out[:, 0])
    assert resid[(times >= 408) & (times < 432)].mean() > 2 * resid[times < 400].mean()
