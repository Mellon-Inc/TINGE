"""Development runs toward the TSB-AD leaderboard (tuning series only).

Scores a series with per-scale kNN against the training windows, in the style
of the statistical part of the top TSB-AD entries (Syntropic's WSK, CHARM's
statistics detector), and adds TINGE-style views of each window. Every
configuration is a name in CONFIGS; all are run on the same series.

Per scale w:
    window features (see VIEWS) for every window start, standardised by the
    training windows' mean and std; mean distance to the k nearest training
    windows; spread to every point the window covers (max over covering
    windows); robust z over the series (median, IQR). A configuration either
    concatenates its views into one kNN ("joint") or runs one kNN per view and
    takes the max of the robust z ("split"). Scales are combined by max.

Run (from the repository root)::

    uv run --group bench python benchmarks/leaderboard/dev.py --suite U \
        --file-list data/tsb-ad/TSB-AD-U-Tuning.csv --out benchmarks/leaderboard/results/dev_U
"""

from __future__ import annotations

import argparse
import hashlib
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
from scipy.ndimage import maximum_filter1d
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "tsb_ad_eval", HERE.parent / "tsb_ad" / "reproduce_analysis.py"
)
tsb = importlib.util.module_from_spec(_spec)
sys.modules["tsb_ad_eval"] = tsb
_spec.loader.exec_module(tsb)

EPS = 1e-8
LADDER = (16, 32, 64, 128, 256, 512)


# ------------------------------------------------------------------ window views
# each returns (n - w + 1, n_series * k): one row per window start


def _cumwin(x, w):
    c = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    return c[w:] - c[:-w]


def view_stats(X, w):
    """std, range, max, min, mean of each series (Syntropic / CHARM statistics)."""
    sh = X.mean(0)
    Y = X - sh
    m = _cumwin(Y, w) / w
    v = np.maximum(_cumwin(Y * Y, w) / w - m * m, 0)
    mx = maximum_filter1d(X, w, axis=0, mode="nearest")[w // 2 : w // 2 + len(X) - w + 1]
    mn = -maximum_filter1d(-X, w, axis=0, mode="nearest")[w // 2 : w // 2 + len(X) - w + 1]
    return np.concatenate([np.sqrt(v), mx - mn, mx, mn, m + sh], axis=1)


def view_slope(X, w):
    """Least-squares slope of each series over the window, and the std of first differences."""
    t = np.arange(len(X), dtype=float)[:, None]
    sh = X.mean(0)
    Y = X - sh
    sx = _cumwin(np.repeat(t, X.shape[1], 1) - t.mean(), w)
    sy = _cumwin(Y, w)
    sxy = _cumwin((t - t.mean()) * Y, w)
    sxx = _cumwin((t - t.mean()) ** 2 * np.ones_like(Y), w)
    slope = (w * sxy - sx * sy) / np.maximum(w * sxx - sx * sx, EPS)
    d = np.diff(X, axis=0, prepend=X[:1])
    dm = _cumwin(d, w) / w
    dv = np.maximum(_cumwin(d * d, w) / w - dm * dm, 0)
    return np.concatenate([slope, np.sqrt(dv)], axis=1)


def view_band(X, w):
    """Share of power in 4 frequency bands (log), per series."""
    from numpy.lib.stride_tricks import sliding_window_view

    nb = 4
    out = []
    for j in range(X.shape[1]):
        fr = sliding_window_view(X[:, j], w)
        res = []
        for i in range(0, len(fr), 4096):
            f = fr[i : i + 4096]
            f = f - f.mean(1, keepdims=True)
            p = np.abs(np.fft.rfft(f * np.hanning(w), axis=1)) ** 2
            p = p[:, 1:]
            edges = np.linspace(0, p.shape[1], nb + 1).astype(int)
            bands = np.stack(
                [p[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:], strict=True)], 1
            )
            tot = bands.sum(1, keepdims=True)
            res.append(np.log((bands + EPS) / (tot + nb * EPS)))
        out.append(np.concatenate(res))
    return np.concatenate(out, axis=1)


def view_resil(X, w):
    """Lag-1 autocorrelation of the demeaned window (critical slowing down)."""
    from numpy.lib.stride_tricks import sliding_window_view

    out = []
    for j in range(X.shape[1]):
        fr = sliding_window_view(X[:, j], w)
        res = []
        for i in range(0, len(fr), 8192):
            f = fr[i : i + 8192]
            f = f - f.mean(1, keepdims=True)
            num = (f[:, 1:] * f[:, :-1]).sum(1)
            den = (f * f).sum(1)
            res.append(np.divide(num, den, out=np.zeros_like(num), where=den > EPS))
        out.append(np.concatenate(res))
    return np.stack(out, axis=1)


def view_peer(X, w, train_len):
    """Window mean of the residual of each series predicted from the others (ridge)."""
    if X.shape[1] < 2:
        return None
    Z = (X - X[:train_len].mean(0)) / (X[:train_len].std(0) + EPS)
    T = Z[:train_len]
    s = Z.shape[1]
    R = np.empty_like(Z)
    for j in range(s):
        o = [k for k in range(s) if k != j]
        A = T[:, o]
        coef = np.linalg.solve(A.T @ A / len(A) + 1e-2 * np.eye(s - 1), A.T @ T[:, j] / len(A))
        R[:, j] = Z[:, j] - Z[:, o] @ coef
    m = _cumwin(R, w) / w
    v = np.maximum(_cumwin(R * R, w) / w - m * m, 0)
    return np.concatenate([m, np.sqrt(v)], axis=1)


_VAR_CACHE: dict = {}


def var_residual(X, train_len, lags=5, max_in=32, ridge=1e-1):
    """One-step residual of a ridge VAR fitted on the training part (all channels' lags)."""
    key = (X.ctypes.data, X.shape, train_len)
    if key in _VAR_CACHE:
        return _VAR_CACHE[key]
    _VAR_CACHE.clear()
    mu, sd = X[:train_len].mean(0), X[:train_len].std(0) + EPS
    Z = (X - mu) / sd
    if Z.shape[1] > max_in:
        _, _, vt = np.linalg.svd(Z[:train_len], full_matrices=False)
        U = Z @ vt[:max_in].T
    else:
        U = Z
    n = len(Z)
    lagged = np.concatenate(
        [np.vstack([np.zeros((k, U.shape[1])), U[: n - k]]) for k in range(1, lags + 1)], 1
    )
    A = np.hstack([lagged, np.ones((n, 1))])
    At, Zt = A[lags:train_len], Z[lags:train_len]
    G = At.T @ At / len(At) + ridge * np.eye(A.shape[1])
    W = np.linalg.solve(G, At.T @ Zt / len(At))
    R = Z - A @ W
    R[:lags] = 0.0
    _VAR_CACHE[key] = R
    return R


def view_var(X, w, train_len):
    """Window RMS and mean of each channel's VAR one-step residual."""
    R = var_residual(X, train_len)
    m = _cumwin(R, w) / w
    ms = _cumwin(R * R, w) / w
    return np.concatenate([np.sqrt(ms), m], axis=1)


VIEWS = {"stats": view_stats, "slope": view_slope, "band": view_band, "resil": view_resil}

CONFIGS = {
    # name: (views, mode, scales, diffz)
    "wsk_p": (["stats"], "joint", "p", False),  # Syntropic WSK as published
    "wsk_ladder": (["stats"], "joint", "ladder", False),
    "wsk_p+diffz": (["stats"], "joint", "p", True),  # Syntropic without Time-RCD
    "joint_all": (["stats", "slope", "band", "resil", "peer"], "joint", "ladder", False),
    "split_all": (["stats", "slope", "band", "resil", "peer"], "split", "ladder", False),
    "split_all+diffz": (["stats", "slope", "band", "resil", "peer"], "split", "ladder", True),
    "split_sslope": (["stats", "slope"], "split", "ladder", False),
    "split_sband": (["stats", "band"], "split", "ladder", False),
    "split_sresil": (["stats", "resil"], "split", "ladder", False),
    "split_sslope+diffz": (["stats", "slope"], "split", "ladder", True),
    "split_ssp+diffz": (["stats", "slope", "peer"], "split", "ladder", True),
    "pc_max": (["stats", "slope"], "pc_max", "ladder", False),
    "pc_mean": (["stats", "slope"], "pc_mean", "ladder", False),
    "pc_top3": (["stats", "slope"], "pc_top3", "ladder", False),
    "hybrid": (["stats", "slope"], "hybrid", "ladder", False),
    "split_ssvar": (["stats", "slope", "var"], "split", "ladder", False),
    "joint_ssvar": (["stats", "slope", "var"], "joint", "ladder", False),
    "blend": (["stats", "slope"], "hybrid_blend", "ladder", False),
    "pkg_cover": (None, "pkg_cover", None, False),
    "pkg_end": (None, "pkg_end", None, False),
    "cal_stats": (["stats"], "cal", "ladder", False),
    "cal_sslope": (["stats", "slope"], "cal", "ladder", False),
    "cal_all": (["stats", "slope", "band", "resil", "peer"], "cal", "ladder", False),
}


def robust_z(s):
    med = np.median(s)
    iqr = np.subtract(*np.percentile(s, [75, 25]))
    return (s - med) / (iqr + EPS)


def cover(win_score, w, n):
    padded = np.concatenate([np.full(w - 1, -np.inf), win_score, np.full(w - 1, -np.inf)])
    return maximum_filter1d(padded, w)[w // 2 : w // 2 + n]


MAX_DIM = 32  # wider views are projected on their first principal axes (training windows)


def knn_score(F, n_train, k=3, cap=20000):
    tr = F[:n_train]
    mu, sd = tr.mean(0), tr.std(0) + EPS
    F = (F - mu) / sd
    tr = F[:n_train]
    if len(tr) > cap:
        tr = tr[np.linspace(0, len(tr) - 1, cap).astype(int)]
    if F.shape[1] > MAX_DIM:
        _, _, vt = np.linalg.svd(tr - tr.mean(0), full_matrices=False)
        F = F @ vt[:MAX_DIM].T
        tr = tr @ vt[:MAX_DIM].T
    nn = NearestNeighbors(n_neighbors=min(k, len(tr))).fit(tr)
    d, _ = nn.kneighbors(F)
    return d.mean(1)


def tail_logp(cal, x, tail=0.1):
    """log tail probability of x among calibration scores (empirical, exponential beyond)."""
    cal = np.sort(cal)
    n = len(cal)
    at_least = n - np.searchsorted(cal, x, side="left")
    logp = np.log((1.0 + at_least) / (n + 1.0))
    k = max(1, int(round(tail * n)))
    u = cal[n - k]
    beta = max((cal[n - k :] - u).mean(), 1e-12 * max(1.0, abs(u)))
    ext = np.log(k / (n + 1.0)) - (x - u) / beta
    return np.where(x > u, np.minimum(logp, ext), logp)


def cal_surprise(F, n_train, w, k=3, cap=20000, min_cal=30):
    """Split-conformal surprise: -log p of each window's kNN distance.

    The first part of the training windows is the reference; windows starting
    at least ``w`` later (so they do not overlap it) calibrate the distances.
    Returns None when the training part is too short to calibrate.
    """
    h = n_train // 2
    lo = h + w
    if n_train - lo < min_cal:
        return None
    tr = F[:n_train]
    mu, sd = tr.mean(0), tr.std(0) + EPS
    F = (F - mu) / sd
    ref = F[:h]
    if len(ref) > cap:
        ref = ref[np.linspace(0, len(ref) - 1, cap).astype(int)]
    nn = NearestNeighbors(n_neighbors=min(k, len(ref))).fit(ref)
    d = nn.kneighbors(F)[0].mean(1)
    return -tail_logp(d[lo:n_train], d)


def scales(kind, p, train_len):
    cap = max(8, train_len // 4)
    cands = {max(8, p // 2), p, 2 * p, 16, 64, 256} if kind == "p" else set(LADDER)
    out = sorted(w for w in cands if 4 <= w <= cap)
    return out or [max(4, min(16, cap))]


def diffz(X, train_len, p):
    d = np.abs(np.diff(X, axis=0, prepend=X[:1]))
    tr = d[:train_len]
    med = np.median(tr, 0)
    mad = np.median(np.abs(tr - med), 0) * 1.4826
    z = ((d - med) / (mad + EPS)).max(1)
    return maximum_filter1d(z, max(p, 1))


_CHANNEL_CACHE: dict = {}


def channel_scores(X, train_len, p, views, sc):
    """Score each channel on its own (split views, max over scales); shape (n, n_channels)."""
    key = (X.ctypes.data, X.shape, tuple(views), sc)
    if key not in _CHANNEL_CACHE:
        _CHANNEL_CACHE.clear()
        cols = [
            score_series(X[:, [j]], train_len, p, (views, "split", sc, False))
            for j in range(X.shape[1])
        ]
        _CHANNEL_CACHE[key] = np.stack([robust_z(c) for c in cols], axis=1)
    return _CHANNEL_CACHE[key]


def score_series(X, train_len, p, cfg):
    views, mode, sc, use_diffz = cfg
    n = len(X)
    if mode.startswith("pkg_"):  # the packaged tingescan.Spectrum with its defaults
        import tingescan as tg

        sp = tg.Spectrum(placement=mode[4:]).fit(X[:train_len])
        s = sp.score(X)
        return np.where(np.isnan(s), np.nanmin(s), s)
    if mode.startswith(("pc_", "hybrid")):
        C = channel_scores(X, train_len, p, views, sc)
        if mode == "pc_max":
            return C.max(1)
        if mode == "pc_mean":
            return C.mean(1)
        if mode == "pc_top3":
            k = min(3, C.shape[1])
            return np.sort(C, axis=1)[:, -k:].mean(1)
        joint = score_series(X, train_len, p, (views, "split", sc, False))
        if mode == "hybrid_blend":  # joint view and the channel average, equal weight
            return robust_z(joint) + robust_z(C.mean(1))
        return np.maximum(robust_z(joint), robust_z(C.max(1)))
    per = []
    for w in scales(sc, p, train_len):
        feats = []
        for v in views:
            if v == "peer":
                f = view_peer(X, w, train_len)
            elif v == "var":
                f = view_var(X, w, train_len)
            else:
                f = VIEWS[v](X, w)
            if f is not None:
                feats.append(np.nan_to_num(f))
        nt = max(train_len - w + 1, 1)
        if mode == "cal":
            for f in feats:
                sp = cal_surprise(f, nt, w)
                if sp is None:  # too short to calibrate: fall back to the robust z
                    sp = robust_z(knn_score(f, nt))
                per.append(cover(sp, w, n))
            continue
        if mode == "joint":
            per.append(robust_z(cover(knn_score(np.concatenate(feats, 1), nt), w, n)))
        else:
            for f in feats:
                per.append(robust_z(cover(knn_score(f, nt), w, n)))
    if mode == "cal":
        from scipy.special import logsumexp

        s = logsumexp(np.array(per), axis=0) - np.log(len(per))
    else:
        s = np.max(per, axis=0)
    if use_diffz:
        s = (2 * robust_z(s) + robust_z(diffz(X, train_len, p))) / 3
    return s


def evaluate_file(path, configs, code_dir):
    _CHANNEL_CACHE.clear()  # keyed by memory address: never carry over between files
    _VAR_CACHE.clear()
    sys.path.insert(0, code_dir)
    from TSB_AD.evaluation.basic_metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank

    warnings.filterwarnings("ignore")
    name = Path(path).name
    df = pd.read_csv(path).dropna()
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    labels = df["Label"].to_numpy(dtype=int)
    train_len = int(tsb.FILE_PATTERN.search(name).group(1))
    p = int(find_length_rank(X[:, :1], rank=1)) or 1
    rows = []
    for c in configs:
        row = {
            "file": name,
            "n": len(X),
            "n_series": X.shape[1],
            "train": train_len,
            "config": c,
            "vus_pr": np.nan,
            "seconds": np.nan,
            "error": "",
        }
        t0 = time.perf_counter()
        try:
            s = score_series(X, train_len, p, CONFIGS[c])
            s = np.nan_to_num(s, nan=np.nanmin(s), posinf=np.nanmax(s[np.isfinite(s)]))
            lo, hi = s.min(), s.max()
            s = (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)
            row["vus_pr"] = float(generate_curve(labels, s, p, "opt", 250)[7])
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        row["seconds"] = time.perf_counter() - t0
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="U")
    ap.add_argument("--data-dir", type=Path, default=Path("data/tsb-ad"))
    ap.add_argument("--file-list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--max-length", type=int)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    code_dir = str(tsb.load_tsb_ad_code(a.data_dir))
    keep = set(pd.read_csv(a.file_list).iloc[:, 0])
    files = [f for f in tsb.find_files(a.data_dir, a.suite) if f.name in keep]
    if a.max_length:
        files = [f for f in files if sum(1 for _ in open(f)) - 1 <= a.max_length]
    a.out.mkdir(parents=True, exist_ok=True)
    print(len(files), "series", flush=True)
    code = tsb.code_fingerprint()[:6] + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:6]
    partial = a.out / "partial.csv"  # finished series, kept across interrupted runs
    rows = []
    if partial.exists():  # resume: keep only successful rows from this exact code
        old = pd.read_csv(partial, keep_default_na=False, na_values=[""])
        old["error"] = old["error"].astype(object).where(old["error"].notna(), "")
        old = old[(old["error"] == "") & (old["code"] == code)]
        rows = old.drop_duplicates(["file", "config"], keep="last").to_dict("records")
    done = {(r["file"], r["config"]) for r in rows}
    todo = [f for f in files if any((f.name, c) not in done for c in a.configs)]
    print(len(files) - len(todo), "series already done", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [
            ex.submit(
                evaluate_file, str(f), [c for c in a.configs if (f.name, c) not in done], code_dir
            )
            for f in todo
        ]
        for i, fu in enumerate(as_completed(futs), 1):
            new = [r | {"code": code} for r in fu.result() if (r["file"], r["config"]) not in done]
            rows += new
            pd.DataFrame(new).to_csv(partial, mode="a", header=not partial.exists(), index=False)
            if i % 10 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    r = pd.DataFrame(rows)
    r = r[r.config.isin(a.configs) & r.file.isin({f.name for f in files})]
    r.to_csv(a.out / "per_series.csv", index=False)
    r["error"] = r["error"].fillna("")
    ok = r[r.error == ""].pivot_table(index="file", columns="config", values="vus_pr").dropna()
    summ = ok.agg(["mean", "median"]).T.sort_values("mean", ascending=False)
    summ["series"] = len(ok)
    summ.to_csv(a.out / "summary.csv")
    (a.out / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}))
    print(summ.to_string())
    print("errors:", (r.error != "").sum())


if __name__ == "__main__":
    main()
