"""Compare raw signals, fixed, default and searched transforms on TSB-AD.

The same detector is run under six conditions on every series of a TSB-AD
suite, and scored with VUS-PR, the metric TSB-AD recommends (no point-adjust):

    raw             the raw values at each time
    raw_window      the last `w` raw values at each time, w = TSB-AD's window
                    for the series (the subsequence features of TSB-AD's "Sub-"
                    methods, but not those methods themselves: see below)
    fixed           a fixed set of TINGE transforms (slope, band power, window
                    statistics, and rolling correlation for multivariate
                    series) sized by TSB-AD's window `w`
    default_period  the same set as tingescan.default_transforms() builds it,
                    sized by a window estimated from the training part alone
                    with rule "period": its clearest period, or 64 without one
    default_acf     the same with rule "acf", TINGE's default: TSB-AD's
                    window rule applied to the training part alone instead of
                    the whole series, with 64 where TSB-AD falls back to 125
    searched        the transforms tingescan.search() recommends from the training
                    part, one for each anomaly kind (see searched_labels)

Both default windows are raised to at least 8 and capped at an eighth of the
training part (8 when that is shorter than 64 samples). With several channels
both default rules read the channel whose period is clearest (default_acf: the
first channel when none repeats clearly), whereas ``fixed`` uses TSB-AD's
window of the first channel; on TSB-AD-M the default conditions can therefore
differ from ``fixed`` in the channel too.

Every pipeline is fitted on the training part given in the file name
(``..._tr_<train_end>_1st_<first_anomaly>.csv``) and scores the whole series.
The transform search uses the built-in ZScore detector to pick transforms
(fast); the chosen transforms are then evaluated with every detector.

``raw``, ``raw_window``, ``fixed`` and the two ``default`` conditions are
causal: a window's score sits at its last sample, as in TINGE. ``searched``
is causal too unless the search picks cycle alignment (``CycleAligner``, alone
or in a chain), which locates each cycle from data up to about two cycles
ahead; ``per_series.csv`` flags those series (``looks_ahead``) and the run
prints how many there are. TSB-AD's own Sub-PCA and Sub-IForest differ on
purpose: they are fitted on the whole series and centre each window's score,
which looks half a window ahead, so their published numbers are not directly
comparable with ``raw_window`` here. As in TSB-AD, the window ``w`` is
estimated from the whole (unlabelled) series, while the transform search and
the default windows see only the training part.
Mean and median VUS-PR are taken over the series where raw, raw_window, fixed
and searched all have a value (those of them in the results), so a condition
that fails on some series is not averaged over others; a default condition is
averaged over those of them where it has a value too. A summary of a run with
only some conditions is therefore not comparable with one of all conditions.

How to run
----------
From the repository root::

    uv run --group bench python benchmarks/tsb_ad/reproduce_analysis.py --suite U

The first run downloads, into ``--data-dir`` (default ``data/tsb-ad``):

* the TSB-AD data, ``https://www.thedatum.org/datasets/TSB-AD-{U,M}.zip``
* the TSB-AD 1.5 wheel from PyPI (Apache-2.0), checked against its SHA-256,
  for the official VUS-PR code and window-length estimate. Only its metric and
  window modules are imported, so PyTorch is not needed.

Useful options: ``--file-list`` (a CSV whose first column lists file names,
e.g. TSB-AD's ``TSB-AD-U-Eva.csv``), ``--limit N``, ``--max-length N``,
``--jobs N``, ``--detectors iforest pca zscore``, ``--conditions fixed
default_acf``. Finished results are kept in
``per_series.csv`` with a fingerprint of the code that produced them (a hash
of the TINGE sources and this script). A rerun skips the series, detectors
and conditions already there with the current fingerprint and reruns those
from other code; ``--fresh`` reruns them all. Results of other series,
detectors and conditions are kept as they are, whatever code produced them,
and the summary covers only the series and detectors it was asked for, with
every condition they have. ``--reuse raw raw_window`` keeps the results of
those conditions from other code too when they are run, for when only the
transforms or the search changed; the reused rows keep their own fingerprint.

Outputs (in ``--out``/<suite>, default ``benchmarks/tsb_ad/results``)
--------------------------------------------------------------------
per_series.csv         one row per series x detector x condition: VUS-PR,
                       AUC-PR, seconds, chosen transforms, whether they look
                       ahead, errors, code fingerprint
summary.csv            per detector x condition: series with a value, the
                       paired series (see above), mean and median VUS-PR
                       over the latter (also without the series where the
                       search picked cycle alignment: "_causal"), and for
                       "searched": wins/ties/losses and the Wilcoxon
                       signed-rank p-value against each other condition
chosen_transforms.csv  how often the search picked each transform type
default_vs_fixed.csv   per detector, window rule and group of series: the
                       mean per-series difference default - fixed, its 95 %
                       bootstrap interval (series resampled), wins/ties/
                       losses, and for ZScore whether the lower end is above
                       -0.02 (the pass mark, set beforehand, for the defaults)
                       with no series where the default failed or was not
                       run. Both rules are compared on the same series: those
                       where fixed and every default condition run on all of
                       them have a value; failures of each are counted
                       (missing_default, missing_fixed), so are the series a
                       default was not run on (not_run), and mixed_code flags
                       pairs from different code. Not written without fixed
                       and a default condition.
                       Groups: all series, and by how the training part's
                       period (TINGE's estimate) compares with TSB-AD's
                       window: within 25 %, further off, or no period found
fig_vus_pr.png         VUS-PR of every series, per condition and detector
fig_raw_window_vs_searched.png
                       per-series VUS-PR, raw_window against searched
run_config.json        arguments, versions, the TSB-AD wheel hash, the code
                       fingerprint and how many results came from other code

Requirements
------------
Python >= 3.11, tingescan (this repository), numpy, scipy, pandas, scikit-learn,
statsmodels, matplotlib (all in the ``bench`` dependency group). Japanese
figure labels use Hiragino Sans, or Noto Sans CJK JP where Hiragino is absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import wilcoxon

import tingescan as tg
from tingescan._period import data_period
from tingescan._windows import window_end_times
from tingescan.defaults import default_window

DATA_URL = "https://www.thedatum.org/datasets/TSB-AD-{suite}.zip"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/2c/96/"
    "c82d82c21802035a09af7e0b933c69ff5613295dd6a3489d9256120cd02a/TSB_AD-1.5-py3-none-any.whl"
)
WHEEL_SHA256 = "4db218b330e8daf845447a714e5367d934d41b67bba4d2310dc41225d962127f"
FILE_PATTERN = re.compile(r"_tr_(\d+)_1st_(\d+)\.csv$")
CONDITIONS = ("raw", "raw_window", "fixed", "default_period", "default_acf", "searched")
DEFAULT_RULES = {"default_period": "period", "default_acf": "acf"}
BASE_CONDITIONS = tuple(c for c in CONDITIONS if c not in DEFAULT_RULES)
PASS_DETECTOR, TOLERATED_DROP = "zscore", 0.02  # default may lose at most this much on average
BOOTSTRAP_REPS = 10_000
MAX_WINDOW_FEATURES = 2000  # cap on raw_window features (series x lags)
USER_AGENT = "Mozilla/5.0 (compatible; tingescan-benchmark)"  # the data host refuses urllib's
SEED = 0


# --------------------------------------------------------------------------- setup


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless it is there; both files here are zips."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request) as response, open(tmp, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as exc:
        curl = shutil.which("curl")
        # bot checks answer 403, 429 or 503; curl's own user agent gets through
        if exc.code not in (403, 429, 503) or curl is None:
            raise
        print(f"refused with {exc.code}, retrying with {curl}", flush=True)
        subprocess.run([curl, "-fsSL", "-o", str(tmp), url], check=True)
    if not zipfile.is_zipfile(tmp):
        # e.g. a challenge page served with 200; keeping it would fail every later run
        tmp.unlink()
        raise RuntimeError(f"{url} did not return a zip file; download it by hand to {dest}")
    tmp.rename(dest)
    return dest


def load_tsb_ad_code(data_dir: Path) -> Path:
    """Fetch the TSB-AD wheel, check its hash, unpack the metric modules, import path."""
    wheel = download(WHEEL_URL, data_dir / "TSB_AD-1.5-py3-none-any.whl")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != WHEEL_SHA256:
        wheel.unlink()  # so that the next run downloads it again
        raise RuntimeError(f"TSB-AD wheel hash mismatch: {digest}")
    target = data_dir / "tsb_ad_code"
    wanted = ("TSB_AD/__init__.py", "TSB_AD/evaluation/", "TSB_AD/utils/__init__.py")
    wanted += ("TSB_AD/utils/slidingWindows.py",)
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith(wanted) or name in wanted:
                z.extract(name, target)
    return target


def find_files(data_dir: Path, suite: str) -> list[Path]:
    root = data_dir / f"TSB-AD-{suite}"
    if not root.exists() or not any(root.rglob("*.csv")):
        archive = download(DATA_URL.format(suite=suite), data_dir / f"TSB-AD-{suite}.zip")
        if not zipfile.is_zipfile(archive):
            raise RuntimeError(f"{archive} is not a zip file; delete it and run again")
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
    files = sorted(p for p in root.rglob("*.csv") if FILE_PATTERN.search(p.name))
    if not files:
        raise RuntimeError(f"no TSB-AD files found under {root}")
    return files


def code_fingerprint() -> str:
    """Short hash of the TINGE sources and this script, stored with every result."""
    digest = hashlib.sha256()
    package = Path(tg.__file__).parent
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()[:12]


def searched_labels(report: tg.SearchReport) -> list[str]:
    """The candidates of the searched pipeline: the recommended one for each anomaly
    kind, in the order of the kinds and without repeats, or the top-ranked one when
    no kind reaches the recommended AUC. docs/parts.md shows the same recipe; it is the
    rule ``SearchReport.best_pipeline()`` followed without known events before it
    was removed."""
    return list(dict.fromkeys(report.recommended().values())) or report.ranking[:1]


def looks_ahead(chosen: str) -> bool:
    """Whether the chosen transforms use data after a time to score it (cycle alignment)."""
    return "CycleAligner(" in chosen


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


# ------------------------------------------------------------------ models & features


class Lags(tg.Transform):
    """The last ``window`` values of each series (every ``stride``-th) as features."""

    def __init__(self, window: int = 100, stride: int = 1):
        self.window = window
        self.stride = stride

    def _positions(self):
        # positions inside the window, oldest first, always keeping the newest value
        return np.arange(self.window - 1, -1, -self.stride)[::-1]

    def _transform(self, X):
        frames = sliding_window_view(X, self.window, axis=0)  # (F, S, window)
        return frames[:, :, self._positions()].reshape(len(frames), -1)

    def output_times(self, n_times):
        return window_end_times(n_times, self.window, 1)

    def reach(self):
        return (0, self.window - 1)

    def feature_names(self, series_names):
        lags = self.window - 1 - self._positions()
        return [f"{s}:lag{k}" for s in series_names for k in lags]

    def feature_series(self, n_series):
        return [(j,) for j in range(n_series) for _ in self._positions()]


class IForestDetector:
    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, X, y=None):
        from sklearn.ensemble import IsolationForest

        self.model_ = IsolationForest(n_estimators=100, random_state=self.seed).fit(X)
        return self

    def decision_function(self, X):
        return -self.model_.score_samples(X)


class PCADetector:
    """Squared reconstruction error with the components explaining 90 % of the variance.

    At most ``n_features - 1`` components are kept, so there is always a part of
    the data left to reconstruct; keeping all of them makes every score
    rounding noise. A single feature has nothing to reconstruct, so its score
    is the squared deviation from the training mean.
    """

    def fit(self, X, y=None):
        from sklearn.decomposition import PCA

        X = np.asarray(X)
        self.mean_ = X.mean(axis=0)
        if X.shape[1] < 2:
            self.model_ = None
            return self
        limit = min(X.shape[0], X.shape[1] - 1, 50)
        solver = "full" if X.shape[1] <= 300 else "randomized"
        probe = PCA(n_components=limit, svd_solver=solver, random_state=SEED).fit(X)
        k = int(np.searchsorted(np.cumsum(probe.explained_variance_ratio_), 0.9) + 1)
        self.model_ = PCA(n_components=min(k, limit), svd_solver=solver, random_state=SEED)
        self.model_.fit(X)
        return self

    def decision_function(self, X):
        X = np.asarray(X)
        if self.model_ is None:
            return ((X - self.mean_) ** 2).sum(axis=1)
        back = self.model_.inverse_transform(self.model_.transform(X))
        return ((X - back) ** 2).sum(axis=1)


DETECTORS = {"iforest": IForestDetector, "pca": PCADetector, "zscore": tg.ZScore}


def fixed_transforms(n_series: int, window: int) -> list[tg.Transform]:
    w = max(8, window)
    transforms = [
        tg.Slope(window=max(5, (w // 4) | 1), orders=(1, 2)),
        tg.BandPower(window=max(32, w)),
        tg.WindowStats(window=w),
    ]
    if n_series >= 2:
        transforms.append(tg.RollingCorr(window=max(20, w), pairs=n_series <= 8))
    return transforms


# -------------------------------------------------------------------------- one series


def evaluate_file(path: str, wanted: list[tuple[str, str]], code_dir: str, code: str) -> list[dict]:
    """Rows for the (detector, condition) pairs in ``wanted`` on one series."""
    sys.path.insert(0, code_dir)
    from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank

    warnings.filterwarnings("ignore")
    name = Path(path).name
    df = pd.read_csv(path).dropna()
    data = df.iloc[:, :-1].to_numpy(dtype=float)
    labels = df["Label"].to_numpy(dtype=int)
    train_end = int(FILE_PATTERN.search(name).group(1))
    n, n_series = data.shape
    window = int(find_length_rank(data[:, :1], rank=1)) or 1
    train = data[:train_end]

    lag_stride = max(1, math.ceil(n_series * max(window, 2) / MAX_WINDOW_FEATURES))
    pipelines = {
        "raw": [tg.Raw()],
        "raw_window": [Lags(window=max(window, 2), stride=lag_stride)],
        "fixed": fixed_transforms(n_series, window),
    }
    default_windows = {}
    for condition, rule in DEFAULT_RULES.items():
        if any(c == condition for _, c in wanted):
            try:
                default_windows[condition] = default_window(train, rule=rule)
                pipelines[condition] = tg.default_transforms(
                    train, window=default_windows[condition]
                )
            except Exception as exc:  # noqa: BLE001 - recorded on the condition's rows
                pipelines[condition] = exc
    try:
        train_period = data_period(train)
    except Exception:  # noqa: BLE001 - only used to group series
        train_period = np.nan
    chosen, search_error, search_seconds = "", "", 0.0
    if any(condition == "searched" for _, condition in wanted):
        start = time.perf_counter()
        try:
            report = tg.search(train, seed=SEED)
            pipelines["searched"] = [report.candidates[label] for label in searched_labels(report)]
            chosen = "; ".join(repr(t) for t in pipelines["searched"])
        except Exception as exc:  # noqa: BLE001 - recorded; the series leaves the paired means
            search_error = f"{type(exc).__name__}: {exc}"
            pipelines["searched"] = None
        search_seconds = time.perf_counter() - start

    rows = []
    for det_name in DETECTORS:
        for condition in CONDITIONS:
            if (det_name, condition) not in wanted:
                continue
            row = {
                "file": name,
                "n_times": n,
                "n_series": n_series,
                "train_end": train_end,
                "window": window,
                "train_period": train_period,
                "default_window": default_windows.get(condition, np.nan),
                "detector": det_name,
                "condition": condition,
                "vus_pr": np.nan,
                "auc_pr": np.nan,
                "seconds": np.nan,
                "chosen": chosen if condition == "searched" else "",
                "looks_ahead": condition == "searched" and looks_ahead(chosen),
                "error": "",
                "code": code,
            }
            transforms = pipelines[condition]
            if transforms is None:
                row["error"] = f"search failed: {search_error}"
                rows.append(row)
                continue
            if isinstance(transforms, Exception):
                row["error"] = f"{type(transforms).__name__}: {transforms}"
                rows.append(row)
                continue
            start = time.perf_counter()
            try:
                pipe = tg.Pipeline(transforms, detector=DETECTORS[det_name]())
                scores = pipe.fit(train).score(data)
                scores = np.where(np.isnan(scores), np.nanmin(scores), scores)
                lo, hi = scores.min(), scores.max()
                scores = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
                row["vus_pr"] = float(generate_curve(labels, scores, window, "opt", 250)[7])
                row["auc_pr"] = float(basic_metricor().metric_PR(labels, scores))
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the run
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["seconds"] = time.perf_counter() - start
            if condition == "searched":
                row["seconds"] += search_seconds
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------- summary


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ahead_files = set(results.loc[_looks_ahead_rows(results), "file"])
    for det, group in results.groupby("detector"):
        wide = _wide(group)
        for condition in CONDITIONS:
            if condition not in wide:
                continue
            complete = wide.loc[_paired(wide, condition)]
            causal = complete[~complete.index.isin(ahead_files)]  # searched did not look ahead
            row = {
                "detector": det,
                "condition": condition,
                "series": int(wide[condition].notna().sum()),
                "paired_series": len(complete),
                "mean_vus_pr": complete[condition].mean(),
                "median_vus_pr": complete[condition].median(),
                "paired_series_causal": len(causal),
                "mean_vus_pr_causal": causal[condition].mean(),
                "median_vus_pr_causal": causal[condition].median(),
            }
            if condition == "searched":
                for other in CONDITIONS[:-1]:
                    if other not in wide:
                        continue
                    pair = wide[["searched", other]].dropna()
                    diff = pair["searched"] - pair[other]
                    row[f"wins_vs_{other}"] = int((diff > 1e-9).sum())
                    row[f"ties_vs_{other}"] = int((diff.abs() <= 1e-9).sum())
                    row[f"losses_vs_{other}"] = int((diff < -1e-9).sum())
                    nonzero = diff[diff.abs() > 1e-9]
                    row[f"wilcoxon_p_vs_{other}"] = (
                        float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else np.nan
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def _wide(results: pd.DataFrame) -> pd.DataFrame:
    """VUS-PR per series x condition; a condition that failed everywhere keeps its column."""
    rows = results.drop_duplicates(["file", "condition"], keep="last")
    return rows.pivot(index="file", columns="condition", values="vus_pr")


def _paired(wide: pd.DataFrame, condition: str) -> pd.Index:
    """The series a condition is averaged over: those where raw, raw_window, fixed
    and searched all have a value, as before the default conditions were added, so
    that a failed default leaves the other means as they were; for a default
    condition, those of them where it has a value too."""
    base = wide[[c for c in BASE_CONDITIONS if c in wide]].dropna()
    if condition in DEFAULT_RULES:
        base = base[wide.loc[base.index, condition].notna()]
    return base.index


def period_group(results: pd.DataFrame) -> pd.Series:
    """How TINGE's period of the training part compares with TSB-AD's window."""
    period = results["train_period"].astype(float)
    ratio = period / results["window"].astype(float)
    near = np.where(abs(ratio - 1) <= 0.25, "within 25%", "off")
    group = pd.Series(np.where(period <= 1, "no period", near), index=results.index)
    return group.where(period.notna())  # rows from before train_period was kept


def bootstrap_interval(diff: np.ndarray, reps: int = BOOTSTRAP_REPS) -> tuple[float, float]:
    """95 % interval of the mean of ``diff``, resampling the series."""
    rng = np.random.default_rng(SEED)
    means = np.empty(reps)
    for start in range(0, reps, 1000):  # in blocks to keep memory small
        idx = rng.integers(0, len(diff), size=(min(1000, reps - start), len(diff)))
        means[start : start + len(idx)] = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def default_vs_fixed(results: pd.DataFrame) -> pd.DataFrame:
    """Per-series default - fixed, per detector, window rule and group of series.

    Both rules are compared on the same series, those where ``fixed`` and every
    default condition in ``results`` have a value. A condition that failed on
    every series, or was not run on some series where ``fixed`` has a value
    (``not_run``, e.g. after ``--conditions``), is left out of that choice and
    compared on those of the series it has. A default that failed on a series
    where ``fixed`` did not counts in ``missing_default``; ``missing_fixed``
    counts the reverse. Either a failure or a series not run fails the pass
    mark.
    """
    if "train_period" not in results:
        return pd.DataFrame()
    known = results.dropna(subset=["train_period"]).drop_duplicates("file")
    series_group = period_group(known).set_axis(known["file"]).dropna()
    rows = []
    for det, part in results.groupby("detector"):
        part = part[part["condition"].isin(["fixed", *DEFAULT_RULES])]
        part = part.drop_duplicates(["file", "condition"], keep="last")
        # pivot rather than pivot_table: a condition that failed everywhere keeps its column
        wide = part.pivot(index="file", columns="condition", values="vus_pr")
        codes = part.pivot(index="file", columns="condition", values="code")
        ran = part.pivot(index="file", columns="condition", values="detector").notna()
        rules = [c for c in DEFAULT_RULES if c in wide]
        if "fixed" not in wide or not rules:
            continue
        has_fixed = wide["fixed"].notna()
        # a rule that failed everywhere, or was not run on some series, would
        # narrow the series the other is compared on
        full = [
            c for c in rules if ran.loc[has_fixed, c].all() and wide.loc[has_fixed, c].notna().any()
        ]
        common = wide[["fixed", *full]].dropna().index
        for condition in rules:
            rule = DEFAULT_RULES[condition]
            not_run = int((has_fixed & ~ran[condition]).sum())
            missing_default = int((has_fixed & ran[condition] & wide[condition].isna()).sum())
            failed_fixed = ran["fixed"] & wide["fixed"].isna()
            missing_fixed = int((failed_fixed & wide[condition].notna()).sum())
            diff_all = (wide.loc[common, condition] - wide.loc[common, "fixed"]).dropna()
            on = diff_all.index
            mixed = bool((codes.loc[on, condition] != codes.loc[on, "fixed"]).any())
            for name in ["all", "within 25%", "off", "no period"]:
                in_group = series_group.reindex(diff_all.index) == name
                diff = diff_all if name == "all" else diff_all[in_group]
                if diff.empty and name != "all":
                    continue
                lo, hi = bootstrap_interval(diff.to_numpy()) if len(diff) >= 2 else (np.nan, np.nan)
                row = {
                    "detector": det,
                    "rule": rule,
                    "group": name,
                    "series": len(diff),
                    "missing_default": missing_default if name == "all" else np.nan,
                    "missing_fixed": missing_fixed if name == "all" else np.nan,
                    "not_run": not_run if name == "all" else np.nan,
                    "mixed_code": mixed,
                    "mean_fixed": wide.loc[diff.index, "fixed"].mean(),
                    "mean_default": wide.loc[diff.index, condition].mean(),
                    "mean_diff": diff.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "wins": int((diff > 1e-9).sum()),
                    "ties": int((diff.abs() <= 1e-9).sum()),
                    "losses": int((diff < -1e-9).sum()),
                }
                if det == PASS_DETECTOR and name == "all":
                    complete = missing_default == 0 and not_run == 0
                    row["passes"] = bool(lo > -TOLERATED_DROP) and complete
                rows.append(row)
    return pd.DataFrame(rows)


def _looks_ahead_rows(results: pd.DataFrame) -> pd.Series:
    """Searched rows whose chosen transforms look ahead, read from ``chosen`` so
    that rows from runs before the ``looks_ahead`` column are flagged too."""
    chosen = results["chosen"].astype("string").fillna("")
    return (results["condition"] == "searched") & chosen.map(looks_ahead).astype(bool)


def chosen_counts(results: pd.DataFrame) -> pd.DataFrame:
    picks = results.loc[results["condition"] == "searched", ["file", "chosen"]]
    picks = picks.drop_duplicates("file")["chosen"].astype("string").fillna("")
    counter: dict[str, int] = {}
    for line in picks:
        for item in filter(None, (s.strip() for s in line.split(";"))):
            kind = " > ".join(step.strip().split("(")[0] for step in item.split(" > "))
            counter[kind] = counter.get(kind, 0) + 1
    return pd.DataFrame(
        sorted(counter.items(), key=lambda kv: -kv[1]), columns=["transform", "series"]
    )


# ---------------------------------------------------------------------------- figures

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
HIGHLIGHT, NEUTRAL = "#257de0", "#9c9c9c"  # categorical slot 1, neutral gray
LABELS = {
    "raw": "生の値",
    "raw_window": "生の部分列",
    "fixed": "固定の変換",
    "default_period": "既定（周期）",
    "default_acf": "既定（ACF）",
    "searched": "探索した変換",
}


def plot_conditions(results: pd.DataFrame, path: Path, suite: str) -> None:
    import matplotlib.pyplot as plt

    dets = sorted(results["detector"].unique())
    fig, axes = plt.subplots(1, len(dets), figsize=(3.6 * len(dets), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(SEED)
    for ax, det in zip(axes, dets, strict=True):
        wide = _wide(results[results["detector"] == det])
        for i, condition in enumerate(CONDITIONS):
            if condition not in wide:
                continue
            values = wide.loc[_paired(wide, condition), condition].to_numpy()
            if len(values) == 0:
                continue
            color = HIGHLIGHT if condition == "searched" else NEUTRAL
            x = i + rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(x, values, s=9, color=color, alpha=0.45, linewidths=0)
            ax.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color=INK, lw=2)
        ax.set_xticks(range(len(CONDITIONS)), [LABELS[c] for c in CONDITIONS], fontsize=9)
        ax.set_title(det, fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("VUS-PR（全条件がそろう系列、横線は中央値）", color=INK)
    fig.suptitle(f"TSB-AD-{suite}：同じ検知器での条件比較", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pairs(results: pd.DataFrame, path: Path, suite: str) -> None:
    import matplotlib.pyplot as plt

    dets = sorted(results["detector"].unique())
    fig, axes = plt.subplots(1, len(dets), figsize=(3.4 * len(dets), 3.6))
    axes = np.atleast_1d(axes)
    for ax, det in zip(axes, dets, strict=True):
        wide = results[results["detector"] == det].pivot_table(
            index="file", columns="condition", values="vus_pr"
        )
        if not {"raw_window", "searched"} <= set(wide):
            continue
        pair = wide[["raw_window", "searched"]].dropna()
        ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, zorder=1)
        ax.scatter(
            pair["raw_window"],
            pair["searched"],
            s=12,
            color=HIGHLIGHT,
            alpha=0.6,
            linewidths=0,
            zorder=2,
        )
        above = int((pair["searched"] > pair["raw_window"] + 1e-9).sum())
        below = int((pair["searched"] < pair["raw_window"] - 1e-9).sum())
        ax.text(
            0.03,
            0.97,
            f"探索が上 {above} 系列",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            color=MUTED,
        )
        ax.text(
            0.97,
            0.03,
            f"生の部分列が上 {below} 系列",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
            color=MUTED,
        )
        ax.set_xlim(-0.02, 1.02)  # keep points at 0 and 1 clear of the axes
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel("生の部分列の VUS-PR", color=INK, fontsize=9)
        ax.set_ylabel("探索した変換の VUS-PR", color=INK, fontsize=9)
        ax.set_title(det, fontsize=10, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.suptitle(
        f"TSB-AD-{suite}：系列ごとの比較（対角線より上なら探索が良い）", color=INK, fontsize=11
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", choices=["U", "M"], default="U")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tsb-ad"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/tsb_ad/results"))
    parser.add_argument("--file-list", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument(
        "--detectors", nargs="+", default=["iforest", "pca", "zscore"], choices=sorted(DETECTORS)
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="rerun the series, detectors and conditions asked for even if results exist",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(CONDITIONS),
        choices=CONDITIONS,
        help="run only these conditions; results of the others are kept as they are, "
        "whatever code produced them",
    )
    parser.add_argument(
        "--reuse",
        nargs="+",
        default=[],
        choices=CONDITIONS,
        help="keep earlier results of these conditions even if other code produced them",
    )
    args = parser.parse_args(argv)

    out = args.out / args.suite
    out.mkdir(parents=True, exist_ok=True)
    code_dir = load_tsb_ad_code(args.data_dir)
    files = find_files(args.data_dir, args.suite)
    if args.file_list is not None:
        wanted = set(pd.read_csv(args.file_list).iloc[:, 0].astype(str))
        files = [f for f in files if f.name in wanted]
    if args.max_length is not None:
        files = [f for f in files if sum(1 for _ in open(f)) - 1 <= args.max_length]
    if args.limit is not None:
        files = files[: args.limit]

    code = code_fingerprint()
    per_series = out / "per_series.csv"
    done = None
    if per_series.exists():
        try:  # a fingerprint can look like a number ("012345678901", "12e456789012")
            done = pd.read_csv(per_series, dtype={"code": str})
        except pd.errors.EmptyDataError:
            done = None
    rows: list[dict] = []
    if done is not None:
        if "code" not in done:
            done["code"] = ""  # results from before fingerprints were kept
        done["code"] = done["code"].fillna("").astype(str)
        # results of series, detectors and conditions this run does not cover stay
        # as they are, --fresh or not
        in_run = (
            done["file"].isin({f.name for f in files})
            & done["detector"].isin(args.detectors)
            & done["condition"].isin(args.conditions)
        )
        if args.fresh:
            keep = ~in_run
        else:
            keep = ~in_run | (done["code"] == code) | done["condition"].isin(args.reuse)
        stale = int((~keep).sum())
        if stale:
            why = "--fresh" if args.fresh else "they came from other code"
            print(f"{stale} earlier results are rerun ({why})", flush=True)
        rows = done[keep].to_dict("records")  # kept results stay in per_series.csv
    have = {(r["file"], r["detector"], r["condition"]) for r in rows}
    todo = []
    for f in files:
        wanted = [
            (d, c) for d in args.detectors for c in args.conditions if (f.name, d, c) not in have
        ]
        if wanted:
            todo.append((f, wanted))
    print(f"{len(files)} series, {len(todo)} to run, {args.jobs} jobs", flush=True)

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(evaluate_file, str(f), wanted, str(code_dir), code): f for f, wanted in todo
        }
        for i, future in enumerate(as_completed(futures), 1):
            f = futures[future]
            try:
                rows.extend(future.result())
            except Exception:  # noqa: BLE001
                print(f"{f.name} failed:\n{traceback.format_exc()}", flush=True)
                continue
            if i % 10 == 0 or i == len(todo):
                pd.DataFrame(rows).to_csv(per_series, index=False)
                print(f"{i}/{len(todo)} done", flush=True)

    if not rows:
        sys.exit("no results: every series failed (see the messages above)")
    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(per_series, index=False)
    # summarise only what this run was asked for
    wanted = all_rows["file"].isin({f.name for f in files}) & all_rows["detector"].isin(
        args.detectors
    )
    results = all_rows[wanted]
    summarise(results).to_csv(out / "summary.csv", index=False)
    comparison = default_vs_fixed(results)
    if comparison.empty:  # no fixed or no default condition: no stale table either
        (out / "default_vs_fixed.csv").unlink(missing_ok=True)
        print("no default_vs_fixed.csv: it needs fixed and a default condition", flush=True)
    else:
        comparison.to_csv(out / "default_vs_fixed.csv", index=False)
    if "mixed_code" in comparison and comparison["mixed_code"].any():
        print("default_vs_fixed pairs rows from different code (mixed_code)", flush=True)
    chosen_counts(results).to_csv(out / "chosen_transforms.csv", index=False)
    font = set_japanese_font()
    plot_conditions(results, out / "fig_vus_pr.png", args.suite)
    plot_pairs(results, out / "fig_raw_window_vs_searched.png", args.suite)
    searched = results[results["condition"] == "searched"].drop_duplicates("file")
    failed = int(
        searched["error"].astype("string").fillna("").str.startswith("search failed").sum()
    )
    ahead = int(_looks_ahead_rows(searched).sum())
    other_code = int((results["code"] != code).sum())
    print(f"search failed on {failed} series; picked cycle alignment on {ahead}", flush=True)
    if other_code:
        kept = ", ".join(sorted(results.loc[results["code"] != code, "condition"].unique()))
        print(
            f"{other_code} results from other code are kept (--reuse, or their condition "
            f"was not run): {kept}",
            flush=True,
        )
    config = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "series": len(files),
        "code": code,
        "results_from_other_code": other_code,
        "search_failed_series": failed,
        "searched_looks_ahead_series": ahead,
        "tingescan": tg.__version__,
        "tsb_ad_wheel_sha256": WHEEL_SHA256,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "font": font,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"results in {out}", flush=True)


if __name__ == "__main__":
    main()
