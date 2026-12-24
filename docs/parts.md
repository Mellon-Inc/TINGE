# The parts: transforms and detectors

The pieces underneath can be used on their own. Transforms turn raw signals into
representations where anomalies are easier to see (slopes, frequency bands, cross-series
relationships, window statistics, forecast residuals, aligned cycles), and a pipeline hands
them to a detector for one score per time:

```python
# X_normal, X: arrays (or DataFrames) of shape (n_times, n_series)
pipe = tg.Pipeline().fit(X_normal)  # the default transforms and the ZScore detector
scores = pipe.score(X)  # one score per input time, NaN during the warm-up
print(pipe.explain(int(np.nanargmax(scores))))  # which transforms and series drive that score
```

The default transforms are the slopes, band powers and window statistics of every series,
and with two or more series how their correlations move. One window length, estimated
from the data passed to `fit` with TSB-AD's autocorrelation rule, sizes them all
(`pipe.window_`). On the TSB-AD benchmark they scored about as well as the same transforms
sized by TSB-AD's window of the whole series (`benchmarks/tsb_ad/`).

To choose the transforms yourself, or to start from the defaults and add to them:

```python
pipe = tg.Pipeline(
    [tg.Slope(window=31), tg.BandPower(window=64), tg.RollingCorr(window=60)],  # two+ series
    detector=None,  # default ZScore; any fit/decision_function detector works, e.g. PyOD's IForest()
).fit(X_normal)
# or: the transforms tg.Pipeline() would use, plus one more
ts = tg.default_transforms(X_normal)
pipe = tg.Pipeline(ts + [tg.ForecastResidual(horizon=12)]).fit(X_normal)
```

`tg.Spectrum` does not settle on one window length: it looks at every time through window
statistics and slopes at lengths 16 to 512 (as far as the training part allows), compares
each with the training windows by nearest neighbours, and reports which view and length
lit up:

```python
sp = tg.Spectrum().fit(X_normal)  # placement="end": each window's score sits at its last sample
scores = sp.score(X)  # NaN until the shortest window fills (15 times by default)
print(sp.explain(int(np.nanargmax(scores))))  # e.g. {"slope@64": 41.2, "stats@64": 9.8, ...}
# for recorded data, placement="cover" gives each time the largest score of the windows containing it
```

Scores are made comparable by a robust z over the batch passed to `score`: the window
distances themselves use no later data with `placement="end"`, but the scale of the scores
depends on the whole batch, so score the whole stretch you want to rank in one call.

For machines that repeat a cycle, align the cycles first so that each position of the
cycle has its own normal range:

```python
# CycleAligner finds cycles from the waveform; CycleAligner(trigger=<column>) uses a control signal
pipe = tg.Pipeline([tg.Raw()], align=tg.CycleAligner()).fit(X_normal)
scores = pipe.score(X)
dev = pipe.align_.deviation(X)  # values: (cycles, positions 0-99 %, series), in spreads
```

Aligning uses later data: a time is placed in its cycle once the cycle can be found, up to
about one cycle later with a trigger and about two cycles later when the cycles are found
from the waveform. So the score of a time can change as more data arrive, unlike the other
transforms.

To see which transforms reveal which kinds of anomaly in your data, let TINGE inject
synthetic anomalies (spikes, level shifts, drifts, noise, frequency changes, decoupled
series) into normal data and score every candidate transform:

```python
report = tg.search(X_normal)  # add events=[(start, end), ...] for anomalies you already know
print(report.table())
```

The table has one row per candidate transform that the search could score (the others,
with the reason, are in `report.skipped`). For each anomaly kind it gives an AUC (0.5 is
chance, 1 means every injected anomaly scores above every normal stretch of the same
width), then the share of false alarms on normal data and an overall value: the mean AUC,
lowered by excess false alarms. The alarm threshold is the 99.5th percentile of the fitted
part, so the nominal share of false alarms is 0.5 %. By chance alone the share can exceed
0.5 %, more so for scores that move in long stretches, so each candidate gets an allowance
(`report.chance_alarm`), wider for those; only false alarms beyond 0.5 % plus that
allowance lower the overall value. Rows are in order of the overall value, or of the AUC
on your known anomalies when you give them.

Without `candidates`, the search tries `tg.default_candidates` of the part it fits on (the
first 60 % of `X_normal`, `fit_fraction`): `Raw()`, slopes and window statistics at a short
and a long window, band powers, correlations for two or more series, and for repeating
data cycle alignment and a seasonal forecast residual. To see what the default pipeline's
transforms react to, pass them, with `Raw()` as the baseline of no transform:

```python
defaults_report = tg.search(X_normal, candidates=[tg.Raw(), *tg.default_transforms(X_normal)])
print(defaults_report.table())
```

Building a pipeline from the search's picks is experimental. With another `seed` (an
argument of `tg.search` that places the injected anomalies) the search often picks other
transforms. On TSB-AD the search picked transforms with ZScore, its default detector, and
pipelines of those picks were scored with three detectors, ZScore and the benchmark's
IForest and PCA (scikit-learn), on TSB-AD-U and TSB-AD-M. That makes six comparisons with
the default transforms sized by TSB-AD's window of the whole series. By VUS-PR per series
(Wilcoxon signed-rank test, Holm's correction over the six), none scored significantly
higher. Four scored significantly lower: all three detectors on TSB-AD-M (corrected
p < 0.01) and PCA on TSB-AD-U (corrected p = 0.032). With ZScore and IForest on TSB-AD-U the
differences were not significant (corrected p = 0.36 and 0.87). To try such a pipeline
anyway, take the candidate recommended for each anomaly kind from `report` above, with the
detector the search used:

```python
labels = list(dict.fromkeys(report.recommended().values())) or report.ranking[:1]
transforms = [report.candidates[label] for label in labels]
pipe = tg.Pipeline(transforms, detector=report.detector).fit(X_normal)
```

For precursors that creep up slowly inside the normal range rather than jump out of it,
`target="drift"` (experimental) ranks transforms by how soon they notice an injected slow
drift at an equal false alarm rate, and returns a `DriftReport` (see `tg.drift_delay`).
On NASA C-MAPSS turbofans it warned earlier than raw scores; on the IMS bearings it did not,
so check it on your own data first (`benchmarks/early_warning/`).

```python
report = tg.search(X_normal, target="drift", drift_options={"persist": 3})
print(report.table())  # detection rate and median delay per drift speed, chance, overall
best = report.candidates[report.best()]  # Raw() when nothing beats chance
pipe = tg.Pipeline([best]).fit(X_normal)
```
