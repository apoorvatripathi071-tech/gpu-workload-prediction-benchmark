"""
Computes every result table in the paper from the stored predictions
(run_experiments.py, baseline_arima.py) and the classical baselines, which are
fitted here. Writes results/summary.json, which make_tables.py turns into the
manuscript tables.

Usage:
    python src/summarize_results.py             # everything
    python src/summarize_results.py util lag    # selected parts
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from run_experiments import MODELS, PRED_DIR, SEEDS, name_of
from train import DATA_DIR, RESULTS_DIR, Scaler, chronological_split, load_npz

LOG_CAP = np.log1p(90 * 86400)
SPLITS = ("in_distribution", "transfer")


def metrics(pred, true, util):
    err = np.abs(pred - true)
    ratio = np.maximum(pred, 1e-6) / np.maximum(true, 1e-6)
    out = {"rmse": np.sqrt(np.mean(err ** 2)), "mae": err.mean(), "median_ae": np.median(err),
           "rmsle": np.sqrt(np.mean((np.log1p(np.clip(pred, 0, None)) - np.log1p(true)) ** 2)),
           "within_2x_pct": 100 * np.mean((ratio >= 0.5) & (ratio <= 2))}
    if util:
        out["rmse_clipped"] = np.sqrt(np.mean((np.clip(pred, 0, 100) - true) ** 2))
        out["pct_out_of_range"] = 100 * np.mean((pred < 0) | (pred > 100))
    return {k: float(v) for k, v in out.items()}


def ci(values, n_boot=10000):
    v = np.asarray(values, float)
    means = np.random.default_rng(0).choice(v, (n_boot, len(v))).mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "values": v.tolist()}


def tree(seed=42):
    return XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, random_state=seed, n_jobs=4)


def classical(source, target, y, fit_idx, test_idx):
    log = y == "y_completion"
    flat = lambda d: np.hstack([d["X_window"], d["X_static"]])
    X = flat(source)
    sc = Scaler().fit(X[fit_idx])
    ys = np.log1p(source[y]) if log else source[y]
    inv = (lambda p: np.expm1(np.clip(p, 0, LOG_CAP))) if log else (lambda p: p)
    A, B, T = (sc.transform(m) for m in (X[fit_idx], X[test_idx], flat(target)))
    med = np.median(source[y][fit_idx])
    out = {"constant": (np.full(len(B), med), np.full(len(T), med))}
    if not log:
        out["naive"] = (source["X_window"][test_idx, -1], target["X_window"][:, -1])
    for nm, m in (("ridge", Ridge(alpha=1.0)), ("xgboost", tree())):
        m.fit(A, ys[fit_idx])
        out[nm] = (inv(m.predict(B)), inv(m.predict(T)))
    return {k: dict(zip(SPLITS, v)) for k, v in out.items()}


def experiment(exp, y, source, target, w=10, models=MODELS, tests=("constant", "naive", "xgboost")):
    util = y != "y_completion"
    train, val, test = chronological_split(len(source["job_id"]))
    truth = {"in_distribution": source[y][test], "transfer": target[y]}
    base = classical(source, target, y, np.concatenate([train, val]), test)
    out = {"n": {s: len(truth[s]) for s in SPLITS},
           "baselines": {k: {s: metrics(v[s], truth[s], util) for s in SPLITS} for k, v in base.items()},
           "deep": {}, "wilcoxon": {}}
    deep = {m: [np.load(PRED_DIR / f"{name_of(exp, m, s, w)}.npz") for s in SEEDS] for m in models}
    for m, runs in deep.items():
        out["deep"][m] = {}
        for sp in SPLITS:
            per = [metrics(r[sp].astype(np.float64), truth[sp], util) for r in runs]
            out["deep"][m][sp] = {k: ci([p[k] for p in per]) for k in per[0]}
    for m, runs in deep.items():
        for b in tests:
            if b not in base:
                continue
            for sp in SPLITS:
                be = np.abs(base[b][sp] - truth[sp])
                res = []
                for r in runs:
                    de = np.abs(r[sp] - truth[sp])
                    d = de - be
                    w_ = wilcoxon(d[d != 0])
                    res.append({"p": float(w_.pvalue), "deep_lower_median": bool(np.median(de) < np.median(be))})
                out["wilcoxon"][f"{m}|{b}|{sp}"] = {
                    "wins": sum(x["p"] < .05 and x["deep_lower_median"] for x in res),
                    "losses": sum(x["p"] < .05 and not x["deep_lower_median"] for x in res),
                    "max_p": max(x["p"] for x in res)}
    f = PRED_DIR / f"arima_{y[2:]}.npz"
    if exp in ("util", "util_machine", "completion") and f.exists():
        a = np.load(f)
        half = json.loads(str(a["meta"]))["alibaba_eval_start"]
        cut = {"in_distribution": slice(None), "transfer": slice(half, None)}
        same = {"arima": {s: metrics(a[s], truth[s][cut[s]], util) for s in SPLITS}}
        for k, v in base.items():
            same[k] = {s: metrics(v[s][cut[s]], truth[s][cut[s]], util) for s in SPLITS}
        out["same_instances_as_arima"] = {"order": json.loads(str(a["meta"]))["order"],
                                          "n": {s: len(a[s]) for s in SPLITS}, **same}
    return out


def lag_experiment(source, target):
    """Section 7.3: durations of the 10 most recently COMPLETED jobs as features."""
    out, data = {}, {}
    for nm, d in (("philly", source), ("alibaba", target)):
        z = np.load(DATA_DIR / f"{nm}_lag_features.npz", allow_pickle=True)
        pos = {j: i for i, j in enumerate(z["job_id"])}
        data[nm] = (z["X"][[pos[j] for j in d["job_id"]]], d["y_completion"], list(z["feature_names"]))
    X, y, names = data["philly"]
    T, yt, _ = data["alibaba"]
    train, val, test = chronological_split(len(y))
    fit = np.concatenate([train, val])
    sc = Scaler().fit(X[fit])
    inv = lambda p: np.expm1(np.clip(p, 0, LOG_CAP))
    preds = {"last10_median": (inv(X[test, names.index("roll_median")]), inv(T[:, names.index("roll_median")]))}
    for nm, m in (("ridge", Ridge(alpha=1.0)), ("xgboost", tree())):
        m.fit(sc.transform(X[fit]), np.log1p(y[fit]))
        preds[nm] = tuple(inv(m.predict(sc.transform(A))) for A in (X[test], T))
    half = len(yt) // 2
    for nm, (a, b) in preds.items():
        out[nm] = {"in_distribution": metrics(a, y[test], False), "transfer": metrics(b, yt, False),
                   "transfer_second_half": metrics(b[half:], yt[half:], False)}
    return out



def availability_experiment(source, target):
    """Which privilege of the ARIMA reference matters? 2x2 on the second half of
    Alibaba, same Ridge/XGBoost and the same 16 features throughout:
      information: last 10 COMPLETED jobs (known at start) vs last 10 STARTED jobs
                   (what the ARIMA recursion conditions on; may still be running)
      training:    Philly train+val vs the first half of Alibaba"""
    def started_features(d):
        logs = np.log1p(d["y_completion"])
        lags = np.stack([np.concatenate([np.full(k, np.nan), logs[:-k]]) for k in range(1, 11)], 1)
        lags[:10] = np.where(np.isnan(lags[:10]), np.median(logs[:1000]), lags[:10])
        return np.column_stack([lags, lags.mean(1), np.median(lags, 1), lags.std(1), lags.min(1), lags.max(1),
                                np.full(len(lags), 10.0)])

    def completed_features(d, nm):
        z = np.load(DATA_DIR / f"{nm}_lag_features.npz", allow_pickle=True)
        pos = {j: i for i, j in enumerate(z["job_id"])}
        return z["X"][[pos[j] for j in d["job_id"]]]

    y, yt = source["y_completion"], target["y_completion"]
    train, val, _ = chronological_split(len(y))
    fit, half = np.concatenate([train, val]), len(yt) // 2
    out = {}
    for info, X, T in (("completed", completed_features(source, "philly"), completed_features(target, "alibaba")),
                       ("started", started_features(source), started_features(target))):
        for dom, A, ya in (("philly", X[fit], y[fit]), ("alibaba", T[:half], yt[:half])):
            sc = Scaler().fit(A)
            for nm, m in (("ridge", Ridge(alpha=1.0)), ("xgboost", tree())):
                m.fit(sc.transform(A), np.log1p(ya))
                p = np.expm1(np.clip(m.predict(sc.transform(T[half:])), 0, LOG_CAP))
                out[f"{info}|{dom}|{nm}"] = metrics(p, yt[half:], False)
    return out


def compute(part):
    data = lambda w=None: [load_npz(DATA_DIR / f"{t}_{f'w{w}' if w else 'processed'}.npz") for t in ("philly", "alibaba")]
    if part.startswith("window_"):
        w = int(part[7:])
        return experiment("window", "y_util_machine", *data(w), w, ("hybrid",), ())
    ph, al = data()
    if part == "reverse":
        return experiment("reverse", "y_util_machine", al, ph)
    if part == "lag":
        return lag_experiment(ph, al)
    if part == "availability":
        return availability_experiment(ph, al)
    return experiment(part, f"y_{part}", ph, al)


PARTS = ["util_machine", "util", "completion", "reverse", "window_5", "window_15", "window_20", "lag", "availability"]


def main():
    parts = sys.argv[1:] or PARTS
    path = RESULTS_DIR / "summary.json"
    S = json.loads(path.read_text()) if path.exists() else {}
    with ProcessPoolExecutor(5) as ex:
        S.update(zip(parts, ex.map(compute, parts)))
    path.write_text(json.dumps({k: S[k] for k in PARTS if k in S}, indent=1))
    print("Updated", ", ".join(parts), "in", path)


if __name__ == "__main__":
    main()
