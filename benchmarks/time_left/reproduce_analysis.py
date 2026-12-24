"""How close is ``tingescan.experimental.TimeLeft`` on NASA C-MAPSS (simulated engines)?

Run it (the data are downloaded by hand)::

    # unzip https://data.nasa.gov/docs/legacy/CMAPSSData.zip into CMAPSS_DIR
    uv run --group bench python benchmarks/time_left/reproduce_analysis.py CMAPSS_DIR OUT_DIR

It gives ``TimeLeft`` 3, 10, 30 or 100 of the training engines, which ran to
failure, and asks for the time left of the official test engines (100 each in
FD001 and FD003, 259 in FD002, 248 in FD004). Fewer engines are drawn at random, 10, 5
and 3 times. FD001 and FD003 run under one operating condition, FD002 and FD004
switch between six. Compared with:

- ``age``: the median life of the given engines that lived longer than this one,
  minus its age.
- ``boosting``: gradient boosting on the level and spread of every sensor and
  the age, trained on the time left, capped at 125 cycles as is usual on these data.
  Without the cap it is less close.

The settings of ``TimeLeft`` were chosen on training engines of FD001 and FD003. To change them, use
``--develop``, which leaves the test engines closed: it splits the training engines
in two and asks for the time left at a random moment of each engine of the second half.

Writes to OUT_DIR:

- ``predictions.csv``: one row per answer
- ``summary.csv``: median errors in cycles, for all engines and for those with at
  most 50 cycles left, how often the answer was later than the truth, how often the range
  held the truth, how often the answer was clear
- ``near.png``, ``far.png``: a test engine close to its failure and one far from it

Needs numpy, scipy, matplotlib, pandas and scikit-learn.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

import tingescan as tg
from tingescan.experimental import TimeLeft

WINDOW = 10  # cycles in a record
USUAL = 39  # cycles learned as usual: the first 30 records
DRAWS = {3: 10, 10: 5, 30: 3, 100: 1}
CAP = 125


def engines(path: Path) -> list[pd.DataFrame]:
    table = pd.read_csv(path, sep=r"\s+", header=None)
    names = [f"s{i}" for i in range(1, 22)]
    return [
        g.iloc[:, 5:26].reset_index(drop=True).set_axis(names, axis=1) for _, g in table.groupby(0)
    ]


def scan(engine: pd.DataFrame) -> tg.Scan:
    usual = min(USUAL, len(engine))
    cycles = np.arange(len(engine))
    return tg.scan(engine, usual, window=WINDOW, step=1, smooth=5, time=cycles, unit="cycles")


def flat(s: tg.Scan) -> np.ndarray:
    age = s.time[:, None]
    return np.hstack([age, s.features["level"][..., 0], s.features["spread"][..., 0]])


def judge(
    fd: str, past: list[tg.Scan], now: list[tuple[tg.Scan, int, float]], draws: dict[int, int]
) -> list[dict[str, object]]:
    """One row for every engine of ``now`` (scan, record, true time left) and draw of ``past``."""
    rows = []
    for n, repeats in draws.items():
        for draw in range(repeats):
            chosen = np.random.default_rng(1000 + draw).choice(len(past), n, replace=False)
            given = [past[i] for i in chosen]
            left = TimeLeft().fit(given)
            life = np.array([s.time[-1] + 1 for s in given])
            boosting = GradientBoostingRegressor(
                random_state=0, subsample=0.5, min_samples_leaf=10
            ).fit(
                np.concatenate([flat(s) for s in given]),
                np.concatenate([np.minimum(s.time[-1] - s.time, CAP) for s in given]),
            )
            for engine, (s, at, truth) in enumerate(now):
                p = left.predict(s, at)
                age = s.time[at] + 1
                longer = life[life > age] - age
                rows.append(
                    {
                        "data": fd,
                        "past runs": n,
                        "draw": draw,
                        "engine": engine + 1,
                        "truth": truth,
                        "TimeLeft": p.mid,
                        "low": p.low,
                        "high": p.high,
                        "clear": p.clear,
                        "age": float(np.median(longer)) if len(longer) else 0.0,
                        "boosting": float(boosting.predict(flat(s)[[at]])[0]),
                    }
                )
    return rows


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    methods = ["TimeLeft", "age", "boosting"]
    error = rows[methods].sub(rows["truth"], axis=0).abs()
    by = [rows["data"], rows["past runs"]]
    near = rows["truth"] <= 50
    inside = (rows["truth"] >= rows["low"]) & (rows["truth"] <= rows["high"])
    out = {
        **{f"{m}, all": error[m].groupby(by).median() for m in methods},
        **{f"{m}, near": error[m][near].groupby([b[near] for b in by]).median() for m in methods},
        "late": (rows["TimeLeft"] > rows["truth"]).groupby(by).mean(),
        "in range": inside.groupby(by).mean(),
        "clear": rows["clear"].groupby(by).mean(),
    }
    return pd.DataFrame(out).round(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--develop", action="store_true", help="use training engines only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fd in ("FD001", "FD003") if args.develop else ("FD001", "FD002", "FD003", "FD004"):
        train = engines(args.data / f"train_{fd}.txt")
        spread = pd.concat(train).std()
        moving = list(spread.index[spread > 1e-6])
        past = [scan(e[moving]) for e in train]
        if args.develop:
            order = np.random.default_rng(0).permutation(len(past))
            now = []
            for i in order[50:]:
                at = int(np.random.default_rng(i).integers(30, len(past[i].time)))
                now.append((past[i], at, float(past[i].time[-1] - past[i].time[at])))
            rows += judge(fd, [past[i] for i in order[:50]], now, {3: 10, 10: 5, 30: 3})
            continue
        truth = np.loadtxt(args.data / f"RUL_{fd}.txt")
        test = [scan(e[moving]) for e in engines(args.data / f"test_{fd}.txt")]
        rows += judge(
            fd, past, [(s, -1, float(t)) for s, t in zip(test, truth, strict=True)], DRAWS
        )
        if fd == "FD001":
            left = TimeLeft().fit(past[:30])
            print(left.precursors()[:4])
            for engine, name in ((35, "near"), (1, "far")):
                print(f"engine {engine}, true answer {truth[engine - 1]:.0f} cycles")
                print(left.predict(test[engine - 1]))
                left.plot(test[engine - 1]).savefig(args.out / f"{name}.png")
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "predictions.csv", index=False)
    result = summary(table)
    result.to_csv(args.out / "summary.csv")
    print(result.to_string())


if __name__ == "__main__":
    main()
