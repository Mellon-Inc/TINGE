"""Why does tingescan.search() pick different transforms from one seed to the next?

Two parts, both rerun from scratch by one call:

1. Built-in signals (no download). Ten deterministic test signals; the search
   runs with seeds 0..N-1 on each. Records how often two seeds recommend the
   same pipeline; for each anomaly kind, what the search picks in each seed by
   its own rule and why the pick changes (no candidate reaches the minimum AUC,
   a tie decided by the candidate order, or another candidate scoring higher);
   and, on fresh injected events that no search saw (drawn as the search draws
   them, with other seeds), how the recommended pipeline (the per-kind winners
   side by side) compares with its best member (picked on those same events,
   so a favourable comparison for the member), the single top-ranked candidate
   and the raw values.
2. TSB-AD-U (optional; skipped when the data is not there). The first
   ``--per-family`` series (by file id) of each dataset family, among those of
   the file list with at most ``--max-length`` samples. Every default candidate
   is scored alone with each detector against the real labels (VUS-PR), and the
   search runs with every seed, and once more with all seeds' events pooled, on
   the training part. Records whether the search's ranking of candidates on
   injected anomalies follows their ranking on the real anomalies, and what the
   recommended pipelines (scored in the order the search gives them), the single
   top-ranked candidates and the raw values reach.

Run from the repository root::

    uv run --group bench python benchmarks/search_study/reproduce_analysis.py \\
        --data-dir data/tsb-ad --file-list data/tsb-ad/TSB-AD-U-Eva.csv

The TSB-AD data and metric code are found as ``benchmarks/tsb_ad`` leaves them
(``TSB-AD-U/`` and ``TSB_AD-1.5-py3-none-any.whl`` under ``--data-dir``, which
that script downloads); this script downloads nothing. Without them only part 1
runs.

Options: ``--seeds N`` (default 10; part 2 uses ``--tsbad-seeds``, default 5),
``--per-family K`` (TSB-AD series per dataset family, default 2),
``--max-length`` (default 20000), ``--detectors`` (default zscore iforest),
``--skip-synthetic``, ``--jobs``, ``--out``.

Output files (under ``--out``, default ``benchmarks/search_study/results``):

synthetic_runs.csv       signal x seed x candidate: AUC per kind, stability,
                         overall; whether it is top-ranked / recommended
synthetic_kinds.csv      signal x kind: the search's most common pick and its
                         share of seeds, distinct picks, pair agreement, seeds
                         with no pick, seeds whose best value is 1, and the
                         cause when the pick changes (threshold/ceiling/close)
synthetic_fresh.csv      signal x seed x pipeline (recommended, its members,
                         top-ranked, raw): AUC per kind on fresh events; false
                         alarms on the clean check part (the data the search used)
tsbad_candidates.csv     series x detector x pipeline (each candidate alone and
                         each recommended pipeline, in each order the search
                         gave it): VUS-PR, AUC-PR
tsbad_search.csv         series x seed x candidate: overall, top-ranked,
                         recommended, the recommended pipeline in its order;
                         seed -1 is the search with all seeds' events pooled
tsbad_per_series_DET.csv per series, for detector DET: VUS-PR of raw values, the
                         best single candidate (chosen after seeing the labels),
                         top-ranked and recommended (mean and SD over seeds),
                         pooled; rank correlation; predicted and actual leads
summary.json             the numbers quoted in the report, with the code
                         fingerprint and the arguments of each part
fig_seed_agreement.png   per signal, how often two seeds pick the same pipeline,
                         recommended pipeline against the single top-ranked candidate
fig_tsbad_prediction.png per series, the search's lead of each seed's top
                         candidate over raw values (injected anomalies) against
                         the VUS-PR lead it reaches on the real anomalies

Requires the ``bench`` dependency group (pandas, scikit-learn, matplotlib) and,
for the figures, Hiragino Sans or Noto Sans CJK JP.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import itertools
import json
import os
import re
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import tingescan as tg

search_mod = importlib.import_module("tingescan.search")  # the module, not the function
_metrics = importlib.import_module("tingescan._metrics")
KINDS = importlib.import_module("tingescan.inject").KINDS

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "tsb_ad_bench", HERE.parent / "tsb_ad" / "reproduce_analysis.py"
)
tsb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tsb)

STRENGTHS = (0.25, 0.5, 1.0)  # as tg.search's default
FRESH_SEED = 10_000  # fresh events for part 1 use seeds from here on, never searched
N = 3000  # length of the built-in signals


# ------------------------------------------------------------------ built-in signals

SIGNALS = (
    "sine_noise",
    "sine_amp",
    "ar1",
    "random_walk",
    "square",
    "pulses",
    "white",
    "saw_trend",
    "multi_sine",
    "multi_ar",
)


def make_signal(name: str) -> np.ndarray:
    """A deterministic test signal of ``N`` samples, shape (N, n_series)."""
    rng = np.random.default_rng(sum(map(ord, name)))
    t = np.arange(N, dtype=float)
    if name == "sine_noise":
        x = np.sin(2 * np.pi * t / 100) + 0.2 * rng.standard_normal(N)
    elif name == "sine_amp":
        x = (1 + 0.3 * np.sin(2 * np.pi * t / 1300)) * np.sin(2 * np.pi * t / 70)
        x += 0.1 * rng.standard_normal(N)
    elif name == "ar1":
        e = rng.standard_normal(N)
        x = np.zeros(N)
        for i in range(1, N):
            x[i] = 0.9 * x[i - 1] + e[i]
    elif name == "random_walk":
        x = np.cumsum(rng.standard_normal(N)) * 0.1 + 0.3 * rng.standard_normal(N)
    elif name == "square":
        x = np.sign(np.sin(2 * np.pi * t / 80)) + 0.15 * rng.standard_normal(N)
    elif name == "pulses":
        x = 0.05 * rng.standard_normal(N)
        c = 30.0
        while c < N:
            x += np.exp(-0.5 * ((t - c) / 3.0) ** 2)
            c += 60 + rng.integers(-5, 6)
    elif name == "white":
        x = rng.standard_normal(N)
    elif name == "saw_trend":
        x = (t % 120) / 120 + t / N + 0.05 * rng.standard_normal(N)
    elif name == "multi_sine":
        a = np.sin(2 * np.pi * t / 90)
        b = np.sin(2 * np.pi * t / 90 + 1.0)
        return np.c_[a, b, a + b] + 0.15 * rng.standard_normal((N, 3))
    elif name == "multi_ar":
        e = rng.standard_normal((N, 4))
        mix = np.array([[1, 0.8, 0.5, 0.2], [0, 0.6, 0.5, 0.3], [0, 0, 0.7, 0.4], [0, 0, 0, 0.8]])
        z = np.zeros((N, 4))
        for i in range(1, N):
            z[i] = 0.8 * z[i - 1] + e[i] @ mix
        return z
    else:
        raise KeyError(name)
    return x[:, None]


# ------------------------------------------------------------------------- helpers


def candidate_map(train: np.ndarray, fit_fraction: float = 0.6) -> dict[str, tg.Transform]:
    """The default candidates exactly as tg.search builds them, by label."""
    fit_part = train[: int(len(train) * fit_fraction)]
    period = search_mod.data_period(fit_part)
    return {repr(c): c for c in search_mod.default_candidates(fit_part, period=period)}


def report_rows(rep, **ids) -> list[dict]:
    """One row per candidate of a SearchReport."""
    top = rep.ranking[0]
    best = set(tsb.searched_labels(rep))
    rows = []
    for label in rep.sensitivity:
        aucs = rep.sensitivity[label]
        rows.append(
            {
                **ids,
                "candidate": label,
                **{f"auc_{k}": v for k, v in aucs.items()},
                "mean_auc": float(np.nanmean(list(aucs.values()))),
                "false_alarm": rep.false_alarm[label],
                "stability": rep.stability(label),
                "overall": rep.overall(label),
                "top": label == top,
                "recommended": label in best,
            }
        )
    return rows


def fingerprint() -> str:
    """Short hash of the TINGE sources, this script and the TSB-AD script it reuses."""
    import hashlib

    digest = hashlib.sha256()
    package = Path(tg.__file__).parent
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update((HERE.parent / "tsb_ad" / "reproduce_analysis.py").read_bytes())
    return digest.hexdigest()[:12]


POOLED = -1  # the seed column's value for the report pooled over all seeds


def pooled_report(reports):
    """One SearchReport whose sensitivities are the mean over ``reports`` (same data, other seeds).

    Only the injected events depend on the seed; the false alarms, and so the
    stability, are the same in every report.
    """
    pooled = copy.copy(reports[0])
    pooled.sensitivity = {
        label: {
            kind: float(np.nanmean([r.sensitivity[label][kind] for r in reports])) for kind in row
        }
        for label, row in reports[0].sensitivity.items()
    }
    return pooled


def pipeline_key(labels) -> str:
    """The same name for the same set of transforms, whatever their order."""
    return " + ".join(sorted(labels))


def ordered_key(labels) -> str:
    """The name of a pipeline with its transforms in this order.

    Scores can depend on the order of the feature columns (IsolationForest
    does), so a pipeline is scored in the order the search gave it.
    """
    return " + ".join(labels)


# ------------------------------------------------------- part 1: built-in signals


def run_synthetic_one(name: str, seed: int) -> list[dict]:
    rep = tg.search(make_signal(name), seed=seed)
    return report_rows(rep, signal=name, seed=seed)


def run_fresh_one(name: str, seed: int, best: list[str], top: str) -> list[dict]:
    """Score the recommended pipeline, its members, the top candidate and raw values
    on events the search never saw.

    The events are laid out and drawn as tg.search does (``_fit_events``,
    ``_draw_events``), with the seed ``FRESH_SEED + seed``; every pipeline sees
    the same events, one event per copy of the clean check part. The false
    alarms are on the clean check part, the same data the search used.
    """
    X = make_signal(name)
    n_fit = int(len(X) * 0.6)
    fit_part, check = X[:n_fit], X[n_fit:]
    cands = candidate_map(X)
    period = search_mod.data_period(fit_part)
    length = period if period > 1 else max(10, len(X) // 50)
    margin = max(1, length // 2)
    kinds = [k for k in KINDS if X.shape[1] >= 2 or k != "decouple"]
    sets = {"recommended": best, "top": [top], "raw": ["Raw()"]}
    sets.update({f"member {m}": [m] for m in best})

    def after(pipe, c):
        return pipe.score(np.vstack([fit_part, c]))[n_fit:]

    fitted = {}
    for role, labels in sets.items():
        pipe = tg.Pipeline([copy.deepcopy(cands[lb]) for lb in labels]).fit(fit_part)
        threshold = np.nanquantile(pipe.score(fit_part), 1 - search_mod.NOMINAL_ALARM_RATE)
        clean = after(pipe, check)
        ok = ~np.isnan(clean)
        fitted[role] = (pipe, clean, float(np.mean(clean[ok] > threshold)), int(np.argmax(ok)))

    read_ahead = 1.0 + 0.5 * max(STRENGTHS)  # as tg.search
    # the search starts the region after the warm-up of every candidate; with the
    # whole fit part as context the warm-up on the check part is 0 here, as there
    region = (max(w for *_, w in fitted.values()) + 1, len(check) - margin - 1)
    n_events, length = search_mod._fit_events(region[1] - region[0], 5, length, read_ahead)
    margin = max(1, length // 2)
    rng = np.random.default_rng(FRESH_SEED + seed)
    events = {
        (kind, strength): search_mod._draw_events(
            check, kind, n_events, length, strength, region, rng
        )
        for kind in kinds
        for strength in STRENGTHS
    }

    rows = []
    for role, (pipe, clean, false_alarm, _) in fitted.items():
        per_kind = {}
        for kind in kinds:
            shares: list[float] = []
            for strength in STRENGTHS:
                for a, b, s, values in events[kind, strength]:
                    injected = check.copy()
                    injected[a:b, s] = values
                    shares += _metrics.event_shares(
                        after(pipe, injected), [(a, b)], margin, normal=clean
                    )
            per_kind[kind] = float(np.mean(shares)) if shares else float("nan")
        labels = sets[role]
        rows.append(
            {
                "signal": name,
                "seed": seed,
                "role": role,
                "pipeline": pipeline_key(labels),
                "size": len(labels),
                **{f"auc_{k}": v for k, v in per_kind.items()},
                "mean_auc": float(np.nanmean(list(per_kind.values()))),
                "false_alarm": false_alarm,
            }
        )
    return rows


MIN_AUC = 0.7  # SearchReport.recommended's default


def kind_picks(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the search picks for each kind in each seed, and how the pick changes.

    The pick follows SearchReport.recommended: the largest AUC x stability among
    the candidates with an AUC of at least MIN_AUC, a tie going to the earlier
    candidate; "none" when no candidate reaches MIN_AUC. Returns one row per
    signal and kind, and the picks (signal, seed, kind, pick). When the pick
    changes from seed to seed, ``cause`` says how:

    threshold  in some seeds no candidate reaches MIN_AUC
    ceiling    the best value is 1 in every seed, so the pick is the earliest
               candidate at 1, and which candidates reach 1 changes
    close      anything else: in some seed the best value is below 1, and the
               candidate that leads changes (in a few kinds the pick also
               flips by candidate order among seeds whose best value is 1)
    """
    kinds = [c[4:] for c in runs.columns if c.startswith("auc_")]
    rows, long = [], []
    for signal, g in runs.groupby("signal", sort=False):
        order = list(dict.fromkeys(g["candidate"]))  # the search's candidate order
        for kind in kinds:
            auc = g[f"auc_{kind}"]
            if auc.isna().all():
                continue
            value = (auc * g["stability"]).where(auc >= MIN_AUC)
            wide = g.assign(value=value).pivot(index="seed", columns="candidate", values="value")
            wide = wide[order]
            best_value = wide.max(axis=1)  # NaN when no candidate reaches MIN_AUC
            picks = pd.Series(
                [
                    row.index[(row == row.max()).to_numpy()][0] if row.notna().any() else "none"
                    for _, row in wide.iterrows()
                ],
                index=wide.index,
            )
            long += [
                {"signal": signal, "seed": seed, "kind": kind, "pick": pick}
                for seed, pick in picks.items()
            ]
            none = int((picks == "none").sum())
            at_one = int((best_value >= 1 - 1e-12).sum())
            if picks.nunique() == 1:
                cause = ""
            elif none:
                cause = "threshold"
            elif at_one == len(picks):
                cause = "ceiling"
            else:
                cause = "close"
            counts = picks.value_counts()
            rows.append(
                {
                    "signal": signal,
                    "kind": kind,
                    "modal_pick": counts.index[0],
                    "modal_pick_share": float(counts.iloc[0] / len(picks)),
                    "distinct_picks": int(picks.nunique()),
                    "pick_agreement": agreement(picks),
                    "seeds_without_pick": none,
                    "seeds_best_value_one": at_one,
                    "cause": cause,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(long)


def agreement(values) -> float:
    """Share of pairs of seeds that pick the same thing."""
    pairs = list(itertools.combinations(list(values), 2))
    return float(np.mean([a == b for a, b in pairs])) if pairs else float("nan")


def pipelines_by_seed(runs: pd.DataFrame) -> pd.DataFrame:
    """Per signal and seed: the recommended transforms and the top candidate."""
    return (
        runs.groupby(["signal", "seed"], sort=False)
        .apply(
            lambda g: pd.Series(
                {
                    "recommended": pipeline_key(g.loc[g["recommended"], "candidate"]),
                    # in candidate order, not tsb.searched_labels'; the ZScore detector
                    # of part 1 takes the max over columns, so order does not matter
                    "best": list(g.loc[g["recommended"], "candidate"]),
                    "top": g.loc[g["top"], "candidate"].iloc[0],
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )


def part_synthetic(n_seeds: int, jobs: int, out: Path) -> dict:
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(run_synthetic_one, s, k) for s in SIGNALS for k in range(n_seeds)]
        runs = pd.DataFrame([row for f in futures for row in f.result()])
    runs.to_csv(out / "synthetic_runs.csv", index=False)
    picks = pipelines_by_seed(runs)
    with ProcessPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(run_fresh_one, r.signal, r.seed, r.best, r.top) for r in picks.itertuples()
        ]
        fresh = pd.DataFrame([row for f in futures for row in f.result()])
    fresh.to_csv(out / "synthetic_fresh.csv", index=False)
    return summarise_synthetic(runs, fresh, out)


def summarise_synthetic(runs: pd.DataFrame, fresh: pd.DataFrame, out: Path) -> dict:
    n_seeds = int(runs["seed"].nunique())
    picks = pipelines_by_seed(runs)
    kinds, kind_long = kind_picks(runs)
    kinds.to_csv(out / "synthetic_kinds.csv", index=False)

    # pairs of seeds: does a change in some kind's pick change the pipeline?
    by_seed = kind_long.pivot_table(
        index=["signal", "seed"], columns="kind", values="pick", aggfunc="first"
    )
    recommended = picks.set_index(["signal", "seed"])["recommended"]
    pairs = kind_differs = pipeline_differs = pipeline_differs_too = 0
    for _, g in by_seed.groupby(level="signal"):
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            pairs += 1
            other = recommended[a.name] != recommended[b.name]
            pipeline_differs += other  # also by the fallback when no kind is picked
            if not a.equals(b):
                kind_differs += 1
                pipeline_differs_too += other

    per_signal = picks.groupby("signal").agg(
        recommended_agreement=("recommended", agreement),
        top_agreement=("top", agreement),
        recommended_distinct=("recommended", "nunique"),
        top_distinct=("top", "nunique"),
        recommended_size=("best", lambda s: float(np.mean([len(b) for b in s]))),
    )
    main_roles = fresh[fresh["role"].isin(["recommended", "top", "raw"])]
    wide = main_roles.pivot_table(index=["signal", "seed"], columns="role", values="mean_auc")
    sizes = picks.set_index(["signal", "seed"])["best"].map(len)
    multi = wide.loc[sizes[sizes > 1].index]  # recommended pipelines of several transforms
    members = fresh[fresh["role"].str.startswith("member ")].assign(
        candidate=lambda d: d["role"].str.removeprefix("member ")
    )
    # the member the search itself ranks highest (overall), and, after the fact,
    # the member that does best on the fresh events (favours the member)
    overall = runs.set_index(["signal", "seed", "candidate"])["overall"]
    members = members.assign(
        overall=[overall[(r.signal, r.seed, r.candidate)] for r in members.itertuples()]
    )
    searchs_member = members.loc[members.groupby(["signal", "seed"])["overall"].idxmax()]
    searchs_member = searchs_member.set_index(["signal", "seed"])["mean_auc"]
    best_member = members.groupby(["signal", "seed"])["mean_auc"].max()
    fa = main_roles.pivot_table(index=["signal", "seed"], columns="role", values="false_alarm")
    changing = kinds[kinds["cause"] != ""]

    def lead(other):
        d = multi["recommended"] - other.loc[multi.index]
        return {"mean_diff": float(d.mean()), "below_share": float((d < 0).mean())}

    return {
        "signals": len(SIGNALS),
        "per_signal": per_signal.round(3).reset_index().to_dict("records"),
        "recommended_agreement_mean": float(per_signal["recommended_agreement"].mean()),
        "top_agreement_mean": float(per_signal["top_agreement"].mean()),
        "kind_decisions": int(len(kinds)),
        "kind_never_picked": int((kinds["seeds_without_pick"] == n_seeds).sum()),
        "kind_pick_changes": int(len(changing)),
        "kind_pick_changes_by_cause": changing["cause"].value_counts().to_dict(),
        "seed_pairs": pairs,
        "seed_pairs_some_kind_differs": kind_differs,
        "seed_pairs_pipeline_differs": int(pipeline_differs),
        "seed_pairs_pipeline_differs_too": int(pipeline_differs_too),
        "fresh_mean_auc": wide.mean().round(3).to_dict(),
        # on the clean check part, the data the search itself used (not fresh)
        "false_alarm_check_part": fa.mean().round(4).to_dict(),
        "fresh_recommended_vs_searchs_best_member": lead(searchs_member),
        "fresh_recommended_vs_best_member_after_the_fact": lead(best_member),
        "fresh_recommended_minus_top": float((wide["recommended"] - wide["top"]).mean()),
        "fresh_top_minus_raw": float((wide["top"] - wide["raw"]).mean()),
    }


# ------------------------------------------------------------------ part 2: TSB-AD


def family(name: str) -> str:
    m = re.match(r"\d+_([^_]+)_id_", name)
    return m.group(1) if m else name


def pick_series(files: list[Path], per_family: int) -> list[Path]:
    by_family: dict[str, list[Path]] = {}
    for f in sorted(files):
        by_family.setdefault(family(f.name), []).append(f)
    return [f for group in by_family.values() for f in group[:per_family]]


def tsbad_one(path: str, seeds: int, detectors: list[str], code_dir: str) -> tuple[list, list]:
    sys.path.insert(0, code_dir)
    from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank

    warnings.filterwarnings("ignore")
    name = Path(path).name
    df = pd.read_csv(path).dropna()
    data = df.iloc[:, :-1].to_numpy(dtype=float)
    labels = df["Label"].to_numpy(dtype=int)
    train = data[: int(tsb.FILE_PATTERN.search(name).group(1))]
    window = int(find_length_rank(data[:, :1], rank=1)) or 1

    search_rows, recommended, reports = [], {}, []
    for seed in range(seeds):
        start = time.perf_counter()
        try:
            rep = tg.search(train, seed=seed)
        except Exception as exc:  # noqa: BLE001 - recorded
            search_rows.append(
                {"file": name, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
            )
            continue
        best = tsb.searched_labels(rep)
        rows = report_rows(rep, file=name, seed=seed)
        for r in rows:
            r["seconds"] = time.perf_counter() - start
            r["pipeline"] = ordered_key(best)  # the recommended pipeline, in its own order
        search_rows += rows
        recommended[ordered_key(best)] = best
        reports.append(rep)
    if len(reports) > 1:
        # all seeds' events pooled: as if the search had injected seeds x as many events
        pooled = pooled_report(reports)
        best = tsb.searched_labels(pooled)
        rows = report_rows(pooled, file=name, seed=POOLED)
        for r in rows:
            r["pipeline"] = ordered_key(best)
        search_rows += rows
        recommended[ordered_key(best)] = best

    cands = candidate_map(train)
    to_score = {label: [label] for label in cands}
    to_score.update({k: v for k, v in recommended.items() if len(v) > 1})
    score_rows = []
    for det in detectors:
        for key, members in to_score.items():
            row = {"file": name, "family": family(name), "n_times": len(data), "window": window}
            row.update({"detector": det, "pipeline": key, "size": len(members), "error": ""})
            start = time.perf_counter()
            try:
                pipe = tg.Pipeline(
                    [copy.deepcopy(cands[m]) for m in members], detector=tsb.DETECTORS[det]()
                )
                scores = pipe.fit(train).score(data)
                scores = np.where(np.isnan(scores), np.nanmin(scores), scores)
                lo, hi = scores.min(), scores.max()
                scores = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
                row["vus_pr"] = float(generate_curve(labels, scores, window, "opt", 250)[7])
                row["auc_pr"] = float(basic_metricor().metric_PR(labels, scores))
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the run
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["seconds"] = time.perf_counter() - start
            score_rows.append(row)
    return search_rows, score_rows


def part_tsbad(args, out: Path) -> dict | None:
    root = args.data_dir / "TSB-AD-U"
    wheel = args.data_dir / "TSB_AD-1.5-py3-none-any.whl"
    if not root.exists() or not wheel.exists():
        print(f"TSB-AD data or wheel not under {args.data_dir}; skipping part 2", flush=True)
        return None
    code_dir = tsb.load_tsb_ad_code(args.data_dir)  # checks the wheel's hash, no download
    files = sorted(p for p in root.rglob("*.csv") if tsb.FILE_PATTERN.search(p.name))
    if args.file_list is not None:
        wanted = set(pd.read_csv(args.file_list).iloc[:, 0].astype(str))
        files = [f for f in files if f.name in wanted]
    files = [f for f in files if sum(1 for _ in open(f)) - 1 <= args.max_length]
    files = pick_series(files, args.per_family)
    print(f"part 2: {len(files)} TSB-AD series", flush=True)

    search_rows, score_rows = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(tsbad_one, str(f), args.tsbad_seeds, args.detectors, str(code_dir)): f
            for f in files
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                s, c = future.result()
            except Exception:  # noqa: BLE001
                print(f"{futures[future].name} failed:\n{traceback.format_exc()}", flush=True)
                continue
            search_rows += s
            score_rows += c
            if i % 5 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} series", flush=True)
                pd.DataFrame(search_rows).to_csv(out / "tsbad_search.csv", index=False)
                pd.DataFrame(score_rows).to_csv(out / "tsbad_candidates.csv", index=False)
    search = pd.DataFrame(search_rows)
    scores = pd.DataFrame(score_rows)
    search.to_csv(out / "tsbad_search.csv", index=False)
    scores.to_csv(out / "tsbad_candidates.csv", index=False)
    return summarise_tsbad(search, scores, out)


def _as_set(key: str) -> str:
    return pipeline_key(key.split(" + "))


def _mean(values: np.ndarray) -> float:
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def _sd(values: np.ndarray) -> float:
    """Sample standard deviation over seeds (ddof=1)."""
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if len(values) >= 2 else float("nan")


def summarise_tsbad(search: pd.DataFrame, scores: pd.DataFrame, out: Path) -> dict:
    from scipy.stats import spearmanr, wilcoxon

    warnings.filterwarnings("ignore", message="An input array is constant")

    found = search.dropna(subset=["candidate"])  # rows of searches that failed have none
    ok = found[found["seed"] != POOLED]
    pool = found[found["seed"] == POOLED]
    mean_overall = ok.groupby(["file", "candidate"])["overall"].mean()
    summary: dict = {
        "series": int(scores["file"].nunique()),
        "series_without_search": int(scores["file"].nunique() - ok["file"].nunique()),
    }
    for det, g in scores[scores["error"].fillna("") == ""].groupby("detector"):
        vus = g.set_index(["file", "pipeline"])["vus_pr"]
        singles = g[g["size"] == 1].pivot_table(index="file", columns="pipeline", values="vus_pr")
        rows = []
        for file in singles.index:
            if "Raw()" not in singles.columns or np.isnan(singles.loc[file, "Raw()"]):
                continue
            raw = singles.loc[file, "Raw()"]
            cand = singles.loc[file].dropna()
            seeds = ok[ok["file"] == file]
            if seeds.empty:  # every seed's search failed on this series
                continue
            tops = seeds[seeds["top"]].groupby("seed")["candidate"].first()
            recs = seeds.groupby("seed")["pipeline"].first()
            top_vus = np.array([cand.get(t, np.nan) for t in tops])
            rec_vus = np.array([vus.get((file, r), np.nan) for r in recs])
            p = pool[pool["file"] == file]
            pooled_top = p.loc[p["top"], "candidate"]
            pooled_rec = p["pipeline"].iloc[0] if len(p) else None
            pred = mean_overall.loc[file].reindex(cand.index)
            rho = spearmanr(pred, cand, nan_policy="omit").statistic if len(cand) >= 4 else np.nan
            # per seed, the search's own estimate of how far its top pick leads the raw
            # values (overall, injected anomalies) and the lead it reaches (VUS-PR);
            # both are about the same pick, then averaged over seeds. The estimate is
            # never negative (a seed's top beats Raw on that seed's events unless Raw is
            # the top), so it is positive exactly when some seed's top is not Raw
            overall = seeds.set_index(["seed", "candidate"])["overall"]
            lead_pred = [
                overall.get((s, t), np.nan) - overall.get((s, "Raw()"), np.nan)
                for s, t in tops.items()
            ]
            rows.append(
                {
                    "file": file,
                    "raw": raw,
                    # the best single candidate, chosen after seeing the labels;
                    # a pipeline of several can beat it
                    "best_single": cand.max(),
                    "top": _mean(top_vus),
                    "top_sd": _sd(top_vus),
                    "recommended": _mean(rec_vus),
                    "recommended_sd": _sd(rec_vus),
                    "pooled_top": cand.get(pooled_top.iloc[0], np.nan) if len(p) else np.nan,
                    "pooled_recommended": vus.get((file, pooled_rec), np.nan),
                    "rank_correlation": rho,
                    "predicted_lead": _mean(np.array(lead_pred)),
                    "actual_lead": _mean(top_vus - raw),
                    "top_distinct": int(tops.nunique()),
                    "recommended_distinct": int(recs.map(_as_set).nunique()),
                }
            )
        per = pd.DataFrame(rows).dropna(subset=["top", "recommended"])
        per.to_csv(out / f"tsbad_per_series_{det}.csv", index=False)

        def test(a, b, per=per):
            d = (per[a] - per[b]).to_numpy()
            d = d[~np.isnan(d)]
            # wilcoxon drops exact zeros; count wins and losses the same way
            p = float(wilcoxon(d).pvalue) if np.count_nonzero(d) >= 6 else float("nan")
            return {
                "mean_diff": float(d.mean()),
                "wins": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
                "wilcoxon_p": p,
            }

        summary[det] = {
            "series": int(len(per)),
            "mean_vus_pr": per[
                ["raw", "best_single", "top", "recommended", "pooled_top", "pooled_recommended"]
            ]
            .mean()
            .round(4)
            .to_dict(),
            "top_vs_raw": test("top", "raw"),
            "recommended_vs_raw": test("recommended", "raw"),
            "recommended_vs_top": test("recommended", "top"),
            "pooled_recommended_vs_recommended": test("pooled_recommended", "recommended"),
            "pooled_recommended_vs_raw": test("pooled_recommended", "raw"),
            "best_single_beats_raw_by_0.05": int((per["best_single"] - per["raw"] > 0.05).sum()),
            "recommended_beats_best_single": int((per["recommended"] > per["best_single"]).sum()),
            "rank_correlation_median": float(per["rank_correlation"].median()),
            # series where the correlation is defined (constant columns give NaN)
            "rank_correlation_series": int(per["rank_correlation"].notna().sum()),
            "rank_correlation_positive": int((per["rank_correlation"] > 0).sum()),
            # series where some seed's top is not Raw (see predicted_lead above)
            "predicted_lead_positive": int((per["predicted_lead"] > 0).sum()),
            "actual_lead_positive_when_predicted": int(
                ((per["predicted_lead"] > 0) & (per["actual_lead"] > 0)).sum()
            ),
            "seed_sd_top_mean": float(per["top_sd"].mean()),
            "seed_sd_recommended_mean": float(per["recommended_sd"].mean()),
        }
    return summary


# -------------------------------------------------------------------------- figures


def plot_agreement(per_signal: pd.DataFrame, path: Path, n_seeds: int) -> None:
    import matplotlib.pyplot as plt

    tsb.set_japanese_font()
    order = per_signal.sort_values("recommended_agreement")
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    h = 0.38
    ax.barh(
        y + h / 2,
        order["recommended_agreement"],
        h,
        color=tsb.NEUTRAL,
        label="今の推奨（種類ごとの最良を並べたもの）",
    )
    ax.barh(y - h / 2, order["top_agreement"], h, color=tsb.HIGHLIGHT, label="総合1位の変換1つ")
    ax.set_yticks(y, order["signal"], fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"同じパイプラインを選ぶ seed の組の割合（{n_seeds} seed）", color=tsb.INK)
    ax.grid(axis="x", color=tsb.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=tsb.MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.suptitle(
        "seed を変えたときに選ぶ変換がそろう割合（手元で作った信号）", color=tsb.INK, fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_prediction(out: Path, detectors: list[str], path: Path) -> None:
    import matplotlib.pyplot as plt

    tsb.set_japanese_font()
    frames = {d: out / f"tsbad_per_series_{d}.csv" for d in detectors}
    frames = {d: pd.read_csv(p) for d, p in frames.items() if p.exists()}
    if not frames:
        return
    fig, axes = plt.subplots(1, len(frames), figsize=(3.6 * len(frames), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (det, per) in zip(axes, frames.items(), strict=True):
        ax.axhline(0, color=tsb.NEUTRAL, lw=1, zorder=1)
        ax.axvline(0, color=tsb.NEUTRAL, lw=1, zorder=1)
        ax.scatter(
            per["predicted_lead"],
            per["actual_lead"],
            s=14,
            color=tsb.HIGHLIGHT,
            alpha=0.6,
            linewidths=0,
            zorder=2,
        )
        ax.set_title(det, fontsize=10, color=tsb.INK)
        ax.set_xlabel(
            "探索が見積もった生の値との差\n（注入した異常の総合点。0 以上になる）",
            color=tsb.INK,
            fontsize=8,
        )
        ax.grid(color=tsb.GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=tsb.MUTED)
    axes[0].set_ylabel("実際の異常での生の値との差（VUS-PR）", color=tsb.INK, fontsize=8)
    fig.suptitle(
        "TSB-AD：探索の見積もりと実際の差（各 seed の総合1位、seed 平均）",
        color=tsb.INK,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--data-dir", type=Path, default=Path("data/tsb-ad"))
    parser.add_argument("--file-list", type=Path, default=None)
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=20_000)
    parser.add_argument("--tsbad-seeds", type=int, default=5)
    parser.add_argument(
        "--detectors", nargs="+", default=["zscore", "iforest"], choices=sorted(tsb.DETECTORS)
    )
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    # each part records the code and the arguments it was made with, so that a
    # part kept from an earlier run (--skip-synthetic, or no TSB-AD data) says so
    code = fingerprint()
    summary: dict = {}
    if not args.skip_synthetic:
        t0 = time.perf_counter()
        summary["synthetic"] = {
            "code": code,
            "args": {"seeds": args.seeds},
            **part_synthetic(args.seeds, args.jobs, args.out),
        }
        print(f"part 1 done in {time.perf_counter() - t0:.0f} s", flush=True)
        plot_agreement(
            pd.DataFrame(summary["synthetic"]["per_signal"]),
            args.out / "fig_seed_agreement.png",
            args.seeds,
        )
    t0 = time.perf_counter()
    tsbad = part_tsbad(args, args.out)
    if tsbad is not None:
        summary["tsbad"] = {
            "code": code,
            "args": {
                "data_dir": str(args.data_dir),
                "file_list": str(args.file_list) if args.file_list else None,
                "per_family": args.per_family,
                "max_length": args.max_length,
                "tsbad_seeds": args.tsbad_seeds,
                "detectors": args.detectors,
            },
            **tsbad,
        }
        print(f"part 2 done in {time.perf_counter() - t0:.0f} s", flush=True)
        plot_prediction(args.out, args.detectors, args.out / "fig_tsbad_prediction.png")
    path = args.out / "summary.json"
    if path.exists() and (args.skip_synthetic or tsbad is None):
        old = json.loads(path.read_text())  # keep the part this run skipped, with its code
        code_of_both = old.pop("code", None)  # older files kept one fingerprint for both
        for part in ("synthetic", "tsbad"):
            if code_of_both and isinstance(old.get(part), dict):
                old[part].setdefault("code", code_of_both)
        summary = {**old, **summary}
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float)[:4000])


if __name__ == "__main__":
    main()
