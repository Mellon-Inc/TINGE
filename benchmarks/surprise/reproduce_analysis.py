"""Surprise spectrum prototype on TSB-AD: calibrated per-feature tail probabilities.

Compares, on the same series and with the same training part, the TSB-AD
"fixed" transforms (window from TSB-AD's period estimate) and a window ladder
that needs no period estimate, each scored by IForest, ZScore and the
``Surprise`` detector (Cauchy combination of per-feature tail probabilities).

Conditions (``<transforms>|<detector>``)
    fixed|iforest     the reference every condition is compared with in
                      summary.csv (TSB-AD fixed + IForest)
    fixed|zscore      the dependency-free baseline
    fixed|surprise    fixed transforms, Cauchy-combined tail probabilities
    fixed|surprise_min  same probabilities, smallest one alone
    ladder|*          the same transforms at windows 16, 32, 64, 128, 256
                      (those that fit in a third of the training part), no
                      period estimate
    ladder+|*         the ladder plus resilience (rolling lag-1
                      autocorrelation of the level and of the differences) and, for multivariate
                      series, the residual from the other series

How to run (from the repository root)::

    uv run --group bench python benchmarks/surprise/reproduce_analysis.py \
        --file-list data/tsb-ad/TSB-AD-U-Eva.csv --max-length 20000 --sample 60

Outputs (``--out``, default ``benchmarks/surprise/results``)
    per_series.csv   one row per series x condition: VUS-PR, AUC-PR, seconds
    summary.csv      per condition: mean/median VUS-PR, and the paired mean
                     difference to fixed|iforest with a bootstrap 95 % interval
    run_config.json  arguments, code fingerprint

Requirements: the ``bench`` dependency group (numpy, scipy, pandas,
scikit-learn); TSB-AD data and metric code as in benchmarks/tsb_ad.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location(
    "tsb_ad_eval", HERE.parent / "tsb_ad" / "reproduce_analysis.py"
)
tsb = importlib.util.module_from_spec(_spec)
sys.modules["tsb_ad_eval"] = tsb
_spec.loader.exec_module(tsb)
from extra_transforms import PeerResidual, Resilience  # noqa: E402
from surprise import Surprise  # noqa: E402

import tingescan as tg  # noqa: E402

LADDER = (16, 32, 64, 128, 256)
DETECTORS = {
    "iforest": tsb.IForestDetector,
    "zscore": tg.ZScore,
    "surprise": Surprise,
    "surprise_min": lambda: Surprise(combine="min"),
    "surprise_t30": lambda: Surprise(tail=0.3),
    "zcauchy": lambda: Surprise(reference="gaussian"),
    "zcauchy_min": lambda: Surprise(reference="gaussian", combine="min"),
}
CONDITIONS = [
    "fixed|iforest",
    "fixed|zscore",
    "fixed|surprise",
    "fixed|surprise_min",
    "ladder|iforest",
    "ladder|zscore",
    "ladder|surprise",
    "ladder+|iforest",
    "ladder+|zscore",
    "ladder+|surprise",
]
BASELINE = "fixed|iforest"


def ladder_windows(train_len: int) -> list[int]:
    fit = [w for w in LADDER if w <= train_len // 3]
    return fit or [max(8, min(LADDER[0], train_len // 3))]


def ladder_transforms(n_series: int, train_len: int, extra: bool) -> list:
    steps = []
    for w in ladder_windows(train_len):
        steps.append((f"slope{w}", tg.Slope(window=max(5, (w // 4) | 1), orders=(1, 2))))
        steps.append((f"band{w}", tg.BandPower(window=max(16, w), n_bands=min(8, max(16, w) // 2))))
        steps.append((f"stats{w}", tg.WindowStats(window=w)))
        if n_series >= 2:
            steps.append((f"corr{w}", tg.RollingCorr(window=max(20, w), pairs=n_series <= 8)))
        if extra:
            steps.append((f"resil{w}", Resilience(window=max(16, w))))
    if extra and n_series >= 2:
        steps.append(("peer", PeerResidual()))
    return steps


def evaluate_file(path: str, conditions: list[str], code_dir: str) -> list[dict]:
    sys.path.insert(0, code_dir)
    from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank

    warnings.filterwarnings("ignore")
    name = Path(path).name
    df = pd.read_csv(path).dropna()
    data = df.iloc[:, :-1].to_numpy(dtype=float)
    labels = df["Label"].to_numpy(dtype=int)
    train_end = int(tsb.FILE_PATTERN.search(name).group(1))
    n, n_series = data.shape
    window = int(find_length_rank(data[:, :1], rank=1)) or 1
    train = data[:train_end]
    sets = {
        "fixed": lambda: tsb.fixed_transforms(n_series, window),
        "ladder": lambda: ladder_transforms(n_series, train_end, extra=False),
        "ladder+": lambda: ladder_transforms(n_series, train_end, extra=True),
    }
    rows = []
    for cond in conditions:
        tset, det = cond.split("|")
        row = {
            "file": name,
            "n_times": n,
            "n_series": n_series,
            "train_end": train_end,
            "window": window,
            "condition": cond,
            "vus_pr": np.nan,
            "auc_pr": np.nan,
            "seconds": np.nan,
            "error": "",
        }
        start = time.perf_counter()
        try:
            pipe = tg.Pipeline(sets[tset](), detector=DETECTORS[det]())
            scores = pipe.fit(train).score(data)
            scores = np.where(np.isnan(scores), np.nanmin(scores), scores)
            scores = np.where(np.isfinite(scores), scores, np.nanmax(scores[np.isfinite(scores)]))
            lo, hi = scores.min(), scores.max()
            scores = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
            row["vus_pr"] = float(generate_curve(labels, scores, window, "opt", 250)[7])
            row["auc_pr"] = float(basic_metricor().metric_PR(labels, scores))
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
    return rows


def summarise(res: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    wide = res.pivot_table(index="file", columns="condition", values="vus_pr")
    wide = wide.dropna()
    rng = np.random.default_rng(seed)
    out = []
    for cond in wide.columns:
        diff = (wide[cond] - wide[BASELINE]).to_numpy()
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        out.append(
            {
                "condition": cond,
                "series": len(wide),
                "mean_vus_pr": wide[cond].mean(),
                "median_vus_pr": wide[cond].median(),
                f"diff_vs_{BASELINE}": diff.mean(),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
                "wins": int((diff > 1e-9).sum()),
                "losses": int((diff < -1e-9).sum()),
            }
        )
    return pd.DataFrame(out).sort_values("mean_vus_pr", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="U")
    ap.add_argument("--data-dir", type=Path, default=Path("data/tsb-ad"))
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--file-list", type=Path)
    ap.add_argument("--max-length", type=int)
    ap.add_argument("--sample", type=int, help="random sample of this many series (seed 0)")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    args = ap.parse_args()

    code_dir = str(tsb.load_tsb_ad_code(args.data_dir))
    files = tsb.find_files(args.data_dir, args.suite)
    if args.file_list:
        keep = set(pd.read_csv(args.file_list).iloc[:, 0])
        files = [f for f in files if f.name in keep]
    if args.max_length:
        files = [f for f in files if sum(1 for _ in open(f)) - 1 <= args.max_length]
    if args.sample and args.sample < len(files):
        idx = np.random.default_rng(0).choice(len(files), args.sample, replace=False)
        files = [files[i] for i in sorted(idx)]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} series, {len(args.conditions)} conditions", flush=True)

    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(evaluate_file, str(f), args.conditions, code_dir): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            rows += fut.result()
            if i % 10 == 0:
                print(f"{i}/{len(files)}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "per_series.csv", index=False)
    summ = summarise(res[res.error == ""])
    summ.to_csv(args.out / "summary.csv", index=False)
    (args.out / "run_config.json").write_text(
        json.dumps(
            {k: str(v) for k, v in vars(args).items()}
            | {"code": tsb.code_fingerprint(), "n_series": len(files)},
            indent=2,
        )
    )
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print("errors:", (res.error != "").sum())


if __name__ == "__main__":
    main()
