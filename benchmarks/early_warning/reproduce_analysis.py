"""Early warning of slow degradation: lead time before failure at an equal
false alarm rate.

Anomaly benchmarks such as TSB-AD reward a score that peaks inside a labelled
event. Predictive maintenance asks something else: how long before a failure
the score first crosses its alarm threshold, given that the threshold raises
about as many false alarms on healthy data for every method. This script
measures that on two public run-to-failure data sets and with synthetic drift
(:func:`tingescan.drift_delay`).

Conditions (the same detector, TINGE's ZScore, behind all of them)
--------------------------------------------------------------------
raw            the signal values at each time
fixed          a fixed set of TINGE transforms: slope, window statistics and
               rolling correlation (as in benchmarks/tsb_ad, without band
               power, whose 32-sample window is too long for this data)
searched       the top candidate of tingescan.search() (short synthetic events,
               scored by event AUC) on the healthy training data
drift_searched the top candidate of tingescan.drift_delay() (slow synthetic
               drift, scored by delay at an equal false alarm rate) on the
               same healthy training data

Both searches choose from the same candidate grid (``candidate_grid``).
drift_delay's thresholds let no drift-free score alarm by default
(``--drift-false-alarm 0``). On long training streams, such as the hundred
or more engines of FD002 and FD004 joined end to end, the highest of many
scores sits so high that hardly any drift is caught and every candidate
scores near chance; ``--drift-false-alarm 0.01`` lets 1 % of the drift-free
scores alarm instead (for IMS too). The default was fixed before any run;
0.01 was tried after seeing the default results, so it is a sensitivity
check, not a tuned setting. ``--drift-false-alarm auto`` sets the rate from
the training data's length (``auto_false_alarm``: about one drift-free score
above the threshold per ten units); it too was written after both C-MAPSS
runs were seen, and is meant to be judged on data run after it.
``fallback_folds`` in cmapss_summary.csv counts the folds where a pick is a
fallback rather than a choice: searched when
every synthetic score is undefined (with a hundred or more joins the search
finds no room to inject its events and takes the first candidate, Raw()),
drift_searched when no candidate beats chance (Raw()).

NASA C-MAPSS (simulated turbofan engines run to failure)
--------------------------------------------------------
All four training subsets: FD001 (100 engines, one operating condition, one
fault mode), FD002 (260, six conditions, one fault), FD003 (100, one
condition, two faults) and FD004 (249, six conditions, two faults); each is
evaluated on its own. In FD002 and FD004 each sensor is first standardised per
operating condition (the altitude setting rounded to a whole number), with the
mean and standard deviation of the training fold's healthy cycles
(``normalise_by_condition``). The 14 sensors that vary in FD001 are used.
Engines are split into two folds by odd and even id; each fold is scored by
pipelines fitted on the other. For each engine, the median of its first 30
cycles is subtracted, as if every engine were installed with its own baseline
(in FD001, for the 11 engines that live 155 cycles or less, those cycles
already include some with 125 or fewer left). The training data is the healthy
part of every engine in the other fold, joined end to end: cycles with more
than 125 cycles of life left, the usual convention for C-MAPSS (Heimes 2008),
treated as healthy. The scores the joins disturb are left out of both
searches. Each engine in the scored fold is scored over its whole life on its
own. An engine's first alarm from cycle 30 on gives the lead time, the cycles
left at the alarm (0 when it never alarms); an alarm while more than 125
cycles are left is a false (early) alarm.

The threshold is set per condition so that the same number of engines raise
a false alarm: round(``early_share`` x n) of the n engines with healthy
cycles after cycle 30 cross it there (halfway between the peaks either side
of it, or as near that count as tied peaks allow). ``threshold_from=scored``
counts the scored fold's own engines, which uses their failure times,
unknown in practice, but equalises false alarms as closely as ties allow;
``threshold_from=training`` counts the training fold's engines instead, as
one would in practice, so the scored fold's false alarms are only roughly
equal. Equal false alarms per engine, not per cycle, is what keeps the
comparison fair: at the same share of alarming cycles, raw scores scatter
their alarms over many engines while smoothed scores bunch them in a few,
and every false alarm counts as an early warning in the lead time. Lead
times are reported for early_share 5, 10 and 20 %; the main table uses 10 %.
Per-engine lead differences to ``raw`` are summarised with their median, a
bootstrap 95 % interval and the Wilcoxon signed-rank test. The share of
healthy cycles above the threshold (``false_alarm_cycles``) is reported too:
equal engines with a false alarm can still mean very different numbers of
alarming cycles.

The synthetic yardstick is also checked against reality here: for every
candidate of the grid, its drift_delay score on the training fold is compared
with its median real lead time on the scored fold (Spearman rank correlation).

IMS bearings (NASA / University of Cincinnati, 3 run-to-failure tests)
-----------------------------------------------------------------------
Each one-second snapshot (20,480 samples at 20 kHz, every 10 minutes) is
reduced to the RMS of each channel, giving one multichannel series per test
(8 channels in test 1, 4 in tests 2 and 3). Failures at the end of each test,
from the data set's readme: test 1, bearings 3 and 4; test 2, bearing 1; test
3, bearing 3. Pipelines are fitted on the first 25 % of a test; the threshold
is the highest score in 25-50 % (no false alarm there, for every
condition); the first alarm after 50 % gives the lead time in hours before
the last snapshot. An alarm needs 6 snapshots (an hour) in a row above the threshold, set on
the running minimum of 6 scores; ``held_after`` is the share of snapshots
after 50 % that stay in alarm. Because a passing alarm would otherwise count
as a long warning, the headline lead time is that of the first *lasting*
alarm: the first alarm after which the score stays in alarm for at least
half of the remaining snapshots (``lasting_lead_hours``, NaN without one;
the first alarm of any kind is kept as ``lead_hours``). Test 1 has 24 gaps
longer than 15 minutes (one of 6 days, inside the fitted part); windows run
across them as if the snapshots were adjacent, while lead times use clock
time. The searches see the first 50 %. With four failed bearings in three
tests this is a case study, not a statistic.

Synthetic drift on real healthy data
------------------------------------
tingescan.drift_delay() on the C-MAPSS training streams and on the first half
of each IMS test, for every candidate of the grid (the reports behind
``drift_searched``).

How to run
----------
From the repository root::

    uv run --group bench python benchmarks/early_warning/reproduce_analysis.py

The first run downloads, into ``--data-dir`` (default ``data/early_warning``),
the two archives from NASA's open data portal and checks them against their
SHA-256:

* https://data.nasa.gov/docs/legacy/CMAPSSData.zip (12 MB)
* https://data.nasa.gov/docs/legacy/IMS.zip (1.06 GB; ``unar`` or ``bsdtar``
  must be installed to unpack its RAR files, about 6 GB unpacked)

The IMS RMS features are cached in ``--data-dir`` (ims_rms_test{1,2,3}.csv)
after the first run. ``--skip-ims`` runs C-MAPSS only.

``--cmapss PHM08`` runs the training set of the PHM 2008 challenge instead
(https://data.nasa.gov/docs/legacy/Challenge_Data.zip, 6 MB; 218 engines run
to failure under six operating conditions, from the same simulator). It was
added after every setting above had been fixed, to check them on engines they
were not chosen on::

    uv run --group bench python benchmarks/early_warning/reproduce_analysis.py \
        --cmapss PHM08 --skip-ims --drift-false-alarm auto

Outputs (in ``--out``, default ``benchmarks/early_warning/results``)
---------------------------------------------------------------------
cmapss_*.csv files have a ``subset`` column (FD001-FD004 or PHM08;
``--cmapss`` picks which to run, default FD001-FD004).
cmapss_per_engine.csv   engine x condition x early_share: fold, life, first alarm
                        cycle, lead time, early alarm, chosen transform
cmapss_paired.csv       threshold source x early_share x condition: per-engine
                        lead difference to raw (median, 95 % bootstrap
                        interval, better/same/worse, Wilcoxon p)
cmapss_summary.csv      threshold source x condition x early_share: engines
                        with an alarm before failure, early-alarm share (of
                        engines with healthy cycles), median and quartiles of
                        lead time, share of healthy cycles above threshold
cmapss_yardstick.csv    fold x candidate: drift_delay and search scores on the
                        training fold, median real lead time on the scored fold
ims_lead.csv            test x condition: first alarm and first lasting alarm,
                        their lead times in hours, share held in alarm after
                        50 %, chosen transform
synthetic_drift.csv     data x candidate x duration: median delay, detection
                        rate, chance detections, overall score
fig_cmapss_lead.png     median lead time against early_share, per condition and subset
fig_cmapss_scores.png   scores of three engines of the first subset, per condition
fig_ims_scores.png      scores of the IMS tests, per condition
fig_yardstick.png       drift_delay score against real median lead time (first subset)
run_config.json         arguments, versions, archive hashes, code fingerprint

Requirements
------------
Python >= 3.11, tingescan (this repository), numpy, scipy, pandas, matplotlib
(all in the ``bench`` dependency group). Japanese figure labels use Hiragino
Sans, or Noto Sans CJK JP where Hiragino is absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import tingescan as tg

ARCHIVES = {
    "CMAPSSData.zip": (
        "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
        "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f",
    ),
    "Challenge_Data.zip": (
        "https://data.nasa.gov/docs/legacy/Challenge_Data.zip",
        "59bedd0ffcb33b4ab89dca84d24856c6e7c801b8ba32b0579a98384b544c9f53",
    ),
    "IMS.zip": (
        "https://data.nasa.gov/docs/legacy/IMS.zip",
        "6cb42c263b0281c725abf99f4b9fcf49915c949f31dbd2333877dc2e06ce9ec2",
    ),
}
CONDITIONS = ("raw", "fixed", "searched", "drift_searched")
EARLY_SHARES = (0.05, 0.1, 0.2)
MAIN_SHARE = 0.1
BASELINE = 30  # C-MAPSS cycles that set each engine's baseline
HEALTHY_RUL = 125  # C-MAPSS cycles with more life left than this count as healthy
CMAPSS_HORIZON = HEALTHY_RUL  # drift_delay horizon on C-MAPSS: the span degradation shows in
CMAPSS_SENSORS = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
CMAPSS_SUBSETS = ("FD001", "FD002", "FD003", "FD004")
# PHM08: the PHM 2008 challenge's training set (218 engines run to failure, six
# operating conditions), same simulator and columns; held out to test rules that
# were settled on FD001-FD004. Not run unless named with --cmapss.
CMAPSS_EXTRA = ("PHM08",)
CMAPSS_MULTI_CONDITION = {"FD002", "FD004", "PHM08"}  # six operating conditions each
IMS_FAILED = {1: "軸受3・4", 2: "軸受1", 3: "軸受3"}
IMS_DIRS = {1: "1st_test", 2: "2nd_test", 3: "4th_test/txt"}  # test 3 unpacks as 4th_test
IMS_FILES = {1: 2156, 2: 984, 3: 6324}  # snapshots per test, from the data set's readme
IMS_PERSIST = 6  # an IMS alarm must hold for 6 snapshots (an hour) in a row
LASTING_SHARE = 0.5  # a lasting IMS alarm stays on for at least this share of the rest
SEED = 0
LABELS = {
    "raw": "生信号",
    "fixed": "固定の変換",
    "searched": "探索（短い事象）",
    "drift_searched": "探索（ドリフト）",
}


# --------------------------------------------------------------------------- setup


def download(name: str, data_dir: Path) -> Path:
    """Download an archive with resumes (the connection may drop) and check its hash."""
    url, sha = ARCHIVES[name]
    dest = data_dir / name
    data_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(60):
        if dest.exists() and _sha256(dest) == sha:
            return dest
        have = dest.stat().st_size if dest.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(request, timeout=120) as resp, dest.open("ab") as out:
                if have and resp.status != 206:  # the server ignored the range
                    out.truncate(0)
                shutil.copyfileobj(resp, out, length=1 << 20)
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # complete but wrong: start again
                dest.unlink()
                continue
            print(f"  download of {name} failed ({exc}); retrying")
            time.sleep(3)
        except OSError as exc:
            print(f"  download of {name} interrupted ({exc}); resuming")
            time.sleep(3)
    if not dest.exists() or _sha256(dest) != sha:
        raise RuntimeError(f"could not download {url} intact to {dest}; delete it and rerun")
    return dest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    package = Path(tg.__file__).parent
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()[:12]


def set_japanese_font() -> str | None:
    import matplotlib
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Hiragino Sans", "Noto Sans CJK JP"):
        if name in available:
            matplotlib.rcParams["font.family"] = name
            return name
    warnings.warn("neither Hiragino Sans nor Noto Sans CJK JP is installed", stacklevel=2)
    return None


# ---------------------------------------------------------------------- transforms


def candidate_grid(n_series: int) -> list[tg.Transform]:
    """The transforms both searches choose from (windows suit 30-cycle baselines)."""
    grid: list[tg.Transform] = [
        tg.Raw(),
        tg.WindowStats(window=5, stats=("mean",)),
        tg.WindowStats(window=10, stats=("mean",)),
        tg.WindowStats(window=20, stats=("mean",)),
        tg.WindowStats(window=10, stats=("mean", "std", "ptp")),
        tg.Slope(window=11, orders=(1,)),
        tg.Slope(window=21, orders=(1,)),
    ]
    if n_series >= 2:
        grid.append(tg.RollingCorr(window=20, pairs=n_series <= 8))
    return grid


def fixed_transforms(n_series: int, window: int = 10) -> list[tg.Transform]:
    transforms: list[tg.Transform] = [
        tg.Slope(window=window | 1, orders=(1, 2)),
        tg.WindowStats(window=window),
    ]
    if n_series >= 2:
        transforms.append(tg.RollingCorr(window=2 * window, pairs=n_series <= 8))
    return transforms


def auto_false_alarm(n_rows: int, n_units: int) -> float:
    """drift_delay's false_alarm from the length of the training data alone.

    With ``false_alarm=0`` the threshold is the maximum of the drift-free
    scores, and the maximum of a longer stream is higher: on C-MAPSS FD002
    and FD004, where 130 engines are joined, every candidate then stayed
    near chance. This rule sets the rate to ``MAIN_SHARE / mean healthy
    length per unit``, so the number of drift-free scores above the
    threshold grows with the number of units joined. drift_delay applies it
    only to its checked part (the stream after ``fit_fraction``, less the
    scored stretch): about one score per ten units' worth of that part, the
    2nd to 4th highest score on C-MAPSS and PHM08. The tenth is an analogy
    to the lead-time budget (a tenth of engines may alarm early), not the
    same budget. On a single recording (IMS) the rate is below one score in
    the checked part, and ``equal_rate_threshold`` (quantile, method
    "higher") then returns the maximum: auto is the same as 0 there.

    It was written after the default (0) and 0.01 had been seen on C-MAPSS,
    so C-MAPSS results with it are not a clean test; it is fixed here before
    any other data are run.
    """
    if n_rows <= 0 or n_units <= 0:
        raise ValueError("n_rows and n_units must be positive")
    return min(MAIN_SHARE * n_units / n_rows, 0.5)


def choose(
    healthy: np.ndarray,
    grid: list[tg.Transform],
    horizon: int | None = None,
    joins: list[int] | None = None,
    false_alarm: float | str = 0.0,
) -> dict:
    """Both searches on the same healthy data; their picks and per-candidate scores.

    ``false_alarm`` is drift_delay's, or ``"auto"`` for :func:`auto_false_alarm`.

    ``horizon`` is drift_delay's (default: half the checked part); its drift
    durations are a quarter, a half and all of it. ``joins`` are the first
    rows of recordings put end to end: the scores they disturb are left out
    of both searches (passed to search as known events, whose own score is
    then ignored, and to drift_delay as ``exclude``).
    """
    joins = joins or []
    report = tg.search(
        healthy, events=[(j, j + 1) for j in joins] or None, candidates=grid, seed=SEED
    )
    exclude = np.zeros(len(healthy), dtype=bool)
    exclude[joins] = True
    if false_alarm == "auto":
        false_alarm = auto_false_alarm(len(healthy), len(joins) + 1)
    drift = tg.drift_delay(
        healthy,
        candidates=grid,
        horizon=horizon,
        seed=SEED,
        exclude=exclude,
        false_alarm=false_alarm,
    )
    best = max(report.sensitivity, key=report.overall)  # not ranking: it puts known events first
    return {
        "searched": [report.candidates[best]],
        "drift_searched": [drift.candidates[drift.best()]],  # Raw() if nothing beats chance
        "search_overall": {lb: report.overall(lb) for lb in report.sensitivity},
        "drift_overall": {lb: drift.overall(lb) for lb in drift.delays},
        "drift_report": drift,
        "drift_false_alarm": float(false_alarm),
        # the picks above are fallbacks, not findings, when these hold
        "search_failed": bool(np.all(np.isnan([report.overall(lb) for lb in report.sensitivity]))),
        "drift_fell_back": not any(drift.overall(lb) > 0 for lb in drift.delays),
    }


def label_of(transforms: list[tg.Transform]) -> str:
    return " + ".join(repr(t) for t in transforms)


# -------------------------------------------------------------------------- C-MAPSS


def load_cmapss(data_dir: Path, subset: str = "FD001") -> tuple[dict, dict]:
    """Sensors and operating condition of every engine in ``train_<subset>.txt``
    (``train.txt`` of Challenge_Data.zip for PHM08).

    The operating condition is the altitude setting rounded to a whole number
    (0, 10, 20, 25, 35 or 42 in FD002, FD004 and PHM08, one value in FD001 and FD003),
    which separates the six conditions of the data set exactly.
    """
    if subset == "PHM08":
        archive, member = download("Challenge_Data.zip", data_dir), "train.txt"
    else:
        archive, member = download("CMAPSSData.zip", data_dir), f"train_{subset}.txt"
    with zipfile.ZipFile(archive) as z, z.open(member) as f:
        cols = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
        df = pd.read_csv(f, sep=r"\s+", header=None, names=cols)
    engines, conds = {}, {}
    for u, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        engines[int(u)] = g[CMAPSS_SENSORS].to_numpy(float)
        conds[int(u)] = np.round(g["set1"].to_numpy(float)).astype(int)
    return engines, conds


def normalise_by_condition(engines: dict, conds: dict, train: list[int]) -> dict:
    """Standardise each sensor per operating condition with the training engines' healthy
    cycles (mean and standard deviation), so the six conditions of FD002, FD004 and PHM08 share
    one scale. Engines of the scored fold are only transformed, never used for the fit."""
    stats = {}
    for c in np.unique(np.concatenate([conds[u] for u in engines])):
        rows = []
        for u in train:
            h = healthy_end(len(engines[u]))
            rows.append(engines[u][:h][conds[u][:h] == c])
        x = np.vstack([r for r in rows if len(r)])
        sd = x.std(axis=0)
        stats[c] = (x.mean(axis=0), np.where(sd > 0, sd, 1.0))
    out = {}
    for u, x in engines.items():
        mu = np.stack([stats[c][0] for c in conds[u]])
        sd = np.stack([stats[c][1] for c in conds[u]])
        out[u] = (x - mu) / sd
    return out


def centred(x: np.ndarray) -> np.ndarray:
    return x - np.median(x[:BASELINE], axis=0)


def healthy_end(life: int) -> int:
    """First index with at most HEALTHY_RUL cycles left (cycle index i has life - i - 1 left)."""
    return max(0, life - HEALTHY_RUL - 1)


def first_alarm_from(
    scores: np.ndarray, threshold: float, start: int, persist: int = 1
) -> int | None:
    hit = tg.early.first_alarm(scores, threshold, start, len(scores) - start, persist)
    return None if hit is None else start + hit


def share_threshold(peaks: np.ndarray, share: float) -> float:
    """A threshold that as close to round(share * n) of the ``peaks`` exceed as ties allow.

    It lies halfway between neighbouring distinct peaks. Peaks equal to 12
    significant digits count as tied (scores that saturate repeat a value
    with rounding noise); a tied block lies wholly above or below the
    threshold, whichever leaves the count closer to the target (the lower
    count when both are as close).
    """
    p = np.asarray(peaks, dtype=float)
    p = p[~np.isnan(p)]
    if p.size == 0:
        raise ValueError("no peaks to set a threshold on")
    p = np.array([float(f"{v:.12g}") for v in p])  # 12 significant digits
    scale = float(np.max(np.abs(p))) or 1.0
    target = int(round(share * len(p)))
    values = np.unique(p)[::-1]  # distinct peaks, highest first
    eps = 1e-9 * scale
    cuts = [values[0] + eps]
    cuts += [0.5 * (hi + lo) for hi, lo in zip(values[:-1], values[1:], strict=True)]
    cuts += [values[-1] - eps]
    counts = np.array([np.sum(p > c) for c in cuts])
    return float(cuts[int(np.argmin(np.abs(counts - target)))])


def run_cmapss(
    data_dir: Path, subset: str = "FD001", drift_false_alarm: float | str = 0.0
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw_engines, conds = load_cmapss(data_dir, subset)
    folds = {0: [u for u in raw_engines if u % 2 == 1], 1: [u for u in raw_engines if u % 2 == 0]}
    n_series = len(CMAPSS_SENSORS)
    grid = candidate_grid(n_series)
    rows, yard_rows, keep = [], [], {}
    for fold, scored in folds.items():
        train = [u for u in raw_engines if u not in scored]
        engines = (
            normalise_by_condition(raw_engines, conds, train)
            if subset in CMAPSS_MULTI_CONDITION
            else raw_engines
        )
        parts = [centred(engines[u])[: healthy_end(len(engines[u]))] for u in train]
        parts = [p for p in parts if len(p)]
        joins = list(np.cumsum([len(p) for p in parts])[:-1])
        healthy = np.vstack(parts)
        picks = choose(
            healthy, grid, horizon=CMAPSS_HORIZON, joins=joins, false_alarm=drift_false_alarm
        )
        conditions = {
            "raw": [tg.Raw()],
            "fixed": fixed_transforms(n_series),
            "searched": picks["searched"],
            "drift_searched": picks["drift_searched"],
        }
        grid_conditions = {repr(t): [t] for t in grid}
        scores_of: dict[str, dict[int, np.ndarray]] = {}
        for name, transforms in {**conditions, **grid_conditions}.items():
            pipe = tg.Pipeline(transforms).fit(healthy)
            scores_of[name] = {u: pipe.score(centred(engines[u])) for u in engines}
        lead_of: dict[str, float] = {}
        for name in [*conditions, *grid_conditions]:
            peaks_of = {
                group: np.array(
                    [
                        np.nanmax(scores_of[name][u][BASELINE : healthy_end(len(engines[u]))])
                        for u in members
                        if healthy_end(len(engines[u])) > BASELINE
                    ]
                )
                for group, members in (("scored", scored), ("training", train))
            }
            healthy_scores = np.concatenate(
                [scores_of[name][u][BASELINE : healthy_end(len(engines[u]))] for u in scored]
            )
            for source, share in [
                (src, sh) for src in ("scored", "training") for sh in EARLY_SHARES
            ]:
                threshold = share_threshold(peaks_of[source], share)
                leads = []
                for u in scored:
                    life = len(engines[u])
                    alarm = first_alarm_from(scores_of[name][u], threshold, BASELINE)
                    lead = 0 if alarm is None else life - alarm - 1  # cycles left at the alarm
                    leads.append(lead)
                    if name in conditions:
                        rows.append(
                            {
                                "subset": subset,
                                "engine": u,
                                "fold": fold,
                                "condition": name,
                                "threshold_from": source,
                                "early_share": share,
                                "life": life,
                                "has_healthy": healthy_end(life) > BASELINE,
                                "alarm_cycle": alarm,
                                "lead": lead,
                                "early_alarm": bool(alarm is not None and lead > HEALTHY_RUL),
                                "false_alarm_cycles": float(np.mean(healthy_scores > threshold)),
                                "transforms": label_of(conditions[name]),
                                "search_failed": picks["search_failed"],
                                "drift_fell_back": picks["drift_fell_back"],
                                "drift_false_alarm": picks["drift_false_alarm"],
                            }
                        )
                if source == "scored" and share == MAIN_SHARE and name in grid_conditions:
                    lead_of[name] = float(np.median(leads))
        for label in grid_conditions:
            yard_rows.append(
                {
                    "subset": subset,
                    "fold": fold,
                    "candidate": label,
                    "drift_overall": picks["drift_overall"].get(label, np.nan),
                    "search_overall": picks["search_overall"].get(label, np.nan),
                    "median_lead": lead_of[label],
                }
            )
        keep[fold] = {
            "scores": {name: {u: scores_of[name][u] for u in scored} for name in conditions},
            "engines": {u: engines[u] for u in scored},
            "drift_report": picks["drift_report"],
        }
    return pd.DataFrame(rows), pd.DataFrame(yard_rows), keep


def summarise_cmapss(per_engine: pd.DataFrame) -> pd.DataFrame:
    out = []
    keys = ["subset", "threshold_from", "condition", "early_share"]
    for (subset, source, cond, share), g in per_engine.groupby(keys, sort=False):
        out.append(
            {
                "subset": subset,
                "threshold_from": source,
                "condition": cond,
                "early_share": share,
                "engines": len(g),
                "alarmed_before_failure": int(g["alarm_cycle"].notna().sum()),
                "early_alarm_share": float(g.loc[g["has_healthy"], "early_alarm"].mean()),
                "lead_median": float(g["lead"].median()),
                "lead_q25": float(g["lead"].quantile(0.25)),
                "lead_q75": float(g["lead"].quantile(0.75)),
                "false_alarm_cycles": float(g.groupby("fold")["false_alarm_cycles"].first().mean()),
                "transforms": " | ".join(sorted(set(g["transforms"]))),
                # folds whose pick is a fallback (searched: no synthetic score at all;
                # drift_searched: no candidate above chance), so the row is not a finding
                "fallback_folds": int(
                    g.groupby("fold")[
                        {"searched": "search_failed", "drift_searched": "drift_fell_back"}.get(
                            cond, "search_failed"
                        )
                    ]
                    .first()
                    .sum()
                )
                if cond in ("searched", "drift_searched")
                else 0,
            }
        )
    return pd.DataFrame(out)


def paired_against_raw(per_engine: pd.DataFrame, n_boot: int = 10_000) -> pd.DataFrame:
    """Per-engine lead difference to raw: median, bootstrap 95 % CI, Wilcoxon signed-rank p."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(SEED)
    out = []
    keys = ["subset", "threshold_from", "early_share"]
    for (subset, source, share), g in per_engine.groupby(keys, sort=False):
        wide = g.pivot(index="engine", columns="condition", values="lead")
        for cond in CONDITIONS[1:]:
            diff = (wide[cond] - wide["raw"]).to_numpy(float)
            boot = np.median(rng.choice(diff, size=(n_boot, len(diff))), axis=1)
            nonzero = diff[diff != 0]
            p = float(wilcoxon(nonzero).pvalue) if len(nonzero) else float("nan")
            out.append(
                {
                    "subset": subset,
                    "threshold_from": source,
                    "early_share": share,
                    "condition": cond,
                    "median_diff": float(np.median(diff)),
                    "ci_low": float(np.quantile(boot, 0.025)),
                    "ci_high": float(np.quantile(boot, 0.975)),
                    "better": int((diff > 0).sum()),
                    "same": int((diff == 0).sum()),
                    "worse": int((diff < 0).sum()),
                    "wilcoxon_p": p,
                }
            )
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ IMS


def _rms_of_file(path: str) -> np.ndarray:
    x = pd.read_csv(path, sep="\t", header=None, dtype=np.float64, engine="c").to_numpy()
    return np.sqrt(np.mean(x**2, axis=0))


def unpack_ims(data_dir: Path) -> Path:
    root = data_dir / "ims"
    if all(_count_files(root / d) == IMS_FILES[t] for t, d in IMS_DIRS.items()):
        return root
    archive = download("IMS.zip", data_dir)
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if member.startswith("IMS/") and member.endswith(".rar"):
                z.extract(member, root)
    tool = shutil.which("unar") or shutil.which("bsdtar")
    if tool is None:
        raise RuntimeError("install unar or bsdtar to unpack the IMS RAR files")
    for rar in sorted((root / "IMS").glob("*.rar")):
        cmd = (
            [tool, "-q", "-f", "-o", str(root), str(rar)]
            if "unar" in tool
            else [tool, "-xf", str(rar), "-C", str(root)]
        )
        subprocess.run(cmd, check=True)
    for test, sub in IMS_DIRS.items():
        if _count_files(root / sub) != IMS_FILES[test]:
            raise RuntimeError(
                f"{root / sub} has {_count_files(root / sub)} files, not {IMS_FILES[test]}"
            )
    return root


def _count_files(path: Path) -> int:
    return sum(1 for p in path.iterdir() if p.is_file()) if path.is_dir() else -1


def load_ims(data_dir: Path, jobs: int) -> dict[int, pd.DataFrame]:
    out = {}
    root = None
    for test, sub in IMS_DIRS.items():
        cache = data_dir / f"ims_rms_test{test}.csv"
        if cache.exists():
            out[test] = pd.read_csv(cache, index_col=0, parse_dates=True)
            continue
        root = root or unpack_ims(data_dir)
        files = sorted(p for p in (root / sub).iterdir() if p.is_file())
        with ProcessPoolExecutor(jobs) as pool:
            rms = list(pool.map(_rms_of_file, [str(p) for p in files], chunksize=16))
        times = [datetime.strptime(p.name, "%Y.%m.%d.%H.%M.%S") for p in files]
        df = pd.DataFrame(np.vstack(rms), index=pd.DatetimeIndex(times, name="time"))
        df.columns = [f"ch{i + 1}" for i in range(df.shape[1])]
        df.to_csv(cache)
        out[test] = df
    return out


def lasting_alarm(held: np.ndarray, threshold: float, start: int) -> int | None:
    """The first alarm from ``start`` on after which the alarm holds at least half the time.

    ``held`` is the running minimum the alarm rule uses. A passing alarm that
    the score drops back from for most of the rest of the test is skipped.
    """
    on = np.nan_to_num(held, nan=-np.inf) > threshold
    rest_share = np.cumsum(on[::-1])[::-1] / np.arange(len(on), 0, -1)
    hits = np.flatnonzero(on[start:] & (rest_share[start:] >= LASTING_SHARE))
    return None if hits.size == 0 else start + int(hits[0])


def run_ims(
    data: dict[int, pd.DataFrame], drift_false_alarm: float | str = 0.0
) -> tuple[pd.DataFrame, dict]:
    rows, keep = [], {}
    for test, df in data.items():
        X = df.to_numpy(float)
        n, n_series = X.shape
        fit_end, cal_end = n // 4, n // 2
        grid = candidate_grid(n_series)
        # IMS tests are single recordings: no joins
        picks = choose(X[:cal_end], grid, false_alarm=drift_false_alarm)
        conditions = {
            "raw": [tg.Raw()],
            "fixed": fixed_transforms(n_series),
            "searched": picks["searched"],
            "drift_searched": picks["drift_searched"],
        }
        hours = (df.index[-1] - df.index).total_seconds().to_numpy() / 3600
        keep[test] = {"scores": {}, "time": df.index, "drift_report": picks["drift_report"]}
        for name, transforms in conditions.items():
            scores = tg.Pipeline(transforms).fit(X[:fit_end]).score(X)
            keep[test]["scores"][name] = scores
            held = tg.early.running_min(scores, IMS_PERSIST)
            threshold = tg.early.equal_rate_threshold(held[fit_end:cal_end], 0.0)
            alarm = first_alarm_from(scores, threshold, cal_end, IMS_PERSIST)
            lasting = lasting_alarm(held, threshold, cal_end)
            rows.append(
                {
                    "test": test,
                    "failed": IMS_FAILED[test],
                    "condition": name,
                    "snapshots": n,
                    "alarm_index": alarm,
                    "alarm_time": None if alarm is None else df.index[alarm],
                    "lead_hours": 0.0 if alarm is None else float(hours[alarm]),
                    "held_after": float(np.nanmean(held[cal_end:] > threshold)),
                    "lasting_index": lasting,
                    "lasting_lead_hours": np.nan if lasting is None else float(hours[lasting]),
                    "transforms": label_of(transforms),
                    "drift_false_alarm": picks["drift_false_alarm"],
                }
            )
    return pd.DataFrame(rows), keep


# ------------------------------------------------------------------------ synthetic


def drift_rows(name: str, report: tg.DriftReport) -> list[dict]:
    rows = []
    for label in report.ranking:
        for d in report.durations:
            rows.append(
                {
                    "data": name,
                    "candidate": label,
                    "duration": d,
                    "horizon": report.horizon,
                    "median_delay": report.median_delay(label, d),
                    "detection_rate": report.detection_rate(label, d),
                    "chance": report.chance[label],
                    "overall": report.overall(label),
                }
            )
    return rows


# ---------------------------------------------------------------------------- plots


def plot_cmapss_lead(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    summary = summary[summary["threshold_from"] == "scored"]
    subsets = list(dict.fromkeys(summary["subset"]))
    fig, axes = plt.subplots(1, len(subsets), figsize=(4.2 * len(subsets), 4.0), squeeze=False)
    for ax, subset in zip(axes[0], subsets, strict=True):
        part = summary[summary["subset"] == subset]
        for cond in CONDITIONS:
            g = part[part["condition"] == cond].sort_values("early_share")
            ax.plot(100 * g["early_share"], g["lead_median"], marker="o", label=LABELS[cond])
        ax.set_xlabel("健全な期間に誤報を出すエンジンの割合（%）", fontsize=8)
        ax.set_title(f"C-MAPSS {subset}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("故障前に警報を出せたサイクル数（中央値）")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("誤報率をそろえたときのリードタイム")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cmapss_scores(keep: dict, path: Path, subset: str = "FD001") -> None:
    import matplotlib.pyplot as plt

    fold = keep[0]
    units = sorted(fold["engines"])[:3]
    fig, axes = plt.subplots(len(units), 1, figsize=(7.5, 2.4 * len(units)), sharex=False)
    for ax, u in zip(np.atleast_1d(axes), units, strict=True):
        life = len(fold["engines"][u])
        for cond in CONDITIONS:
            s = fold["scores"][cond][u]
            ax.plot(np.arange(life) - life, s / np.nanmax(s), label=LABELS[cond], lw=1)
        ax.axvline(-HEALTHY_RUL, color="0.5", ls="--", lw=0.8)
        ax.set_title(
            f"{subset} エンジン {u}（寿命 {life} サイクル、破線＝残り125サイクル）", fontsize=9
        )
        ax.set_ylabel("スコア（最大で正規化）", fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel("故障までのサイクル")
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ims_scores(keep: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(keep), 1, figsize=(7.5, 2.4 * len(keep)))
    for ax, (test, k) in zip(np.atleast_1d(axes), keep.items(), strict=True):
        n = len(k["time"])
        for cond in CONDITIONS:
            s = k["scores"][cond]
            ax.plot(k["time"], s / np.nanmax(s), label=LABELS[cond], lw=0.8)
        ax.axvline(k["time"][n // 2], color="0.5", ls="--", lw=0.8)
        ax.set_title(f"IMS 試験{test}（故障：{IMS_FAILED[test]}、破線＝評価の開始）", fontsize=9)
        ax.set_ylabel("スコア（最大で正規化）", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_yardstick(yard: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for fold, g in yard.groupby("fold"):
        ax.scatter(g["drift_overall"], g["median_lead"], label=f"評価フォールド {fold}")
    ax.set_xlabel("drift_delay の総合点（学習フォールドの健全データ）")
    ax.set_ylabel("実際のリードタイム中央値（サイクル）")
    ax.set_title("人工ドリフトの物差しと実際のリードタイム（候補ごと）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main


def _json_safe(d: dict[str, float]) -> dict[str, float | None]:
    """NaN (a constant yardstick has no rank correlation) as null, which JSON allows."""
    return {k: (None if np.isnan(v) else v) for k, v in d.items()}


def _false_alarm_arg(text: str) -> float | str:
    if text == "auto":
        return text
    value = float(text)
    if not 0.0 <= value < 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1) or 'auto'")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/early_warning"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/early_warning/results"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--skip-ims", action="store_true")
    parser.add_argument(
        "--cmapss",
        nargs="+",
        default=list(CMAPSS_SUBSETS),
        choices=CMAPSS_SUBSETS + CMAPSS_EXTRA,
        help="C-MAPSS subsets to run (default: all four)",
    )
    parser.add_argument(
        "--drift-false-alarm",
        type=_false_alarm_arg,
        default=0.0,
        help=(
            "drift_delay false_alarm for drift_searched, C-MAPSS and IMS: a rate"
            " in [0, 1) or 'auto' (MAIN_SHARE / mean healthy length per unit; default 0)"
        ),
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    font = set_japanese_font()
    started = time.time()

    parts, yards, keep_by_subset = [], [], {}
    for subset in args.cmapss:
        print(f"C-MAPSS {subset} ...")
        p_, y_, keep_by_subset[subset] = run_cmapss(args.data_dir, subset, args.drift_false_alarm)
        parts.append(p_)
        yards.append(y_)
    per_engine, yard = pd.concat(parts, ignore_index=True), pd.concat(yards, ignore_index=True)
    summary = summarise_cmapss(per_engine)
    per_engine.to_csv(args.out / "cmapss_per_engine.csv", index=False)
    summary.to_csv(args.out / "cmapss_summary.csv", index=False)
    yard.to_csv(args.out / "cmapss_yardstick.csv", index=False)
    paired = paired_against_raw(per_engine)
    paired.to_csv(args.out / "cmapss_paired.csv", index=False)

    def spearman(column: str, only_reacting: bool = False) -> dict[str, float]:
        out = {}
        for (subset, f), g in yard.groupby(["subset", "fold"]):
            if only_reacting:  # leave out candidates the drift yardstick scores at its floor
                g = g[g[column] > g[column].min()]
            out[f"{subset}_fold{int(f)}"] = float(spearmanr(g[column], g["median_lead"]).statistic)
        return out

    rho, rho_reacting = spearman("drift_overall"), spearman("drift_overall", True)
    rho_search = spearman("search_overall")
    pd.set_option("display.width", 250)
    print(
        summary[summary["early_share"] == MAIN_SHARE]
        .drop(columns="transforms")
        .to_string(index=False)
    )
    print(paired[paired["early_share"] == MAIN_SHARE].to_string(index=False))
    print("Spearman (drift_delay score vs real median lead), per fold:", rho)
    print("  same, without candidates at the yardstick's floor:", rho_reacting)
    print("Spearman (search score vs real median lead), per fold:", rho_search)
    plot_cmapss_lead(summary, args.out / "fig_cmapss_lead.png")
    first = args.cmapss[0]
    plot_cmapss_scores(keep_by_subset[first], args.out / "fig_cmapss_scores.png", first)
    plot_yardstick(yard[yard["subset"] == first], args.out / "fig_yardstick.png")

    synth = []
    for subset, keep_c in keep_by_subset.items():
        for fold, k in keep_c.items():
            synth += drift_rows(f"cmapss_{subset}_train_for_fold{fold}", k["drift_report"])

    ims = None
    if not args.skip_ims:
        print("IMS bearings ...")
        ims_data = load_ims(args.data_dir, args.jobs)
        ims, keep_i = run_ims(ims_data, args.drift_false_alarm)
        ims.to_csv(args.out / "ims_lead.csv", index=False)
        print(ims.to_string(index=False))
        plot_ims_scores(keep_i, args.out / "fig_ims_scores.png")
        for test, k in keep_i.items():
            synth += drift_rows(f"ims_test{test}_first_half", k["drift_report"])
    pd.DataFrame(synth).to_csv(args.out / "synthetic_drift.csv", index=False)

    config = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "early_shares": EARLY_SHARES,
        "main_early_share": MAIN_SHARE,
        "baseline_cycles": BASELINE,
        "healthy_rul": HEALTHY_RUL,
        "archives": {name: sha for name, (_, sha) in ARCHIVES.items()},
        "spearman_drift_vs_lead": _json_safe(rho),
        "spearman_drift_vs_lead_without_floor": _json_safe(rho_reacting),
        "ims_persist": IMS_PERSIST,
        "spearman_search_vs_lead": _json_safe(rho_search),
        "code_fingerprint": code_fingerprint(),
        "tingescan": tg.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "font": font,
        "seconds": round(time.time() - started, 1),
    }
    (args.out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"done in {config['seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()
