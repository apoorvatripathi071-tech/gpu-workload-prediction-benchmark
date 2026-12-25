"""
Renders every result table of the paper from results/summary.json into
results/tables.md, and (with a manuscript path) replaces the blocks between
<!-- table:NAME --> and <!-- /table --> markers in that file.

Usage:
    python src/make_tables.py [manuscript.md]
"""

import json
import re
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
S = json.loads((RESULTS_DIR / "summary.json").read_text())
R = json.loads((RESULTS_DIR / "retention_analysis.json").read_text())
IN, TR = "in_distribution", "transfer"
NAMES = {"constant": "Constant (training median)", "naive": "Naive persistence", "ridge": "Ridge", "xgboost": "XGBoost",
         "cnn": "CNN", "lstm": "LSTM", "hybrid": "Hybrid CNN-LSTM", "arima": "ARIMA (target-history reference)"}
FMT = {"rmse": "{:.2f}", "rmse_clipped": "{:.2f}", "median_ae": "{:.2f}", "within_2x_pct": "{:.1f}%", "rmsle": "{:.3f}"}


def fmt(metric, v, seconds=False):
    if seconds and metric in ("rmse", "median_ae"):
        return f"{v:,.0f}"
    return FMT[metric].format(v)


def table(header, rows, bold=()):
    """bold: column indices whose minimum (or, for %, maximum) is set in bold."""
    for c in bold:
        num = [float(re.sub(r"[^\d.\-].*", "", r[c].replace(",", ""))) for r in rows]
        best = max(num) if "%" in rows[0][c] else min(num)
        for r, n in zip(rows, num):
            if n == best:
                head, *rest = r[c].split(" ", 1)
                r[c] = f"**{head}**" + (" " + rest[0] if rest else "")
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def main_rows(e, cols, seconds=False, models=("cnn", "lstm", "hybrid")):
    rows = [[NAMES[b]] + [fmt(m, v[sp][m], seconds) for sp, m, _ in cols] for b, v in e["baselines"].items()]
    for d in models:
        r = [NAMES[d]]
        for sp, m, with_ci in cols:
            c = e["deep"][d][sp][m]
            r.append(fmt(m, c["mean"], seconds) + (f" [{fmt(m, c['lo'], seconds)}, {fmt(m, c['hi'], seconds)}]" if with_ci else ""))
        rows.append(r)
    return rows


def build():
    T = {}
    p, a = R["philly"], R["alibaba"]
    g = [p["retained"], p["dropped"], a["retained"], a["dropped"]]
    T["retention"] = table(["", "Philly retained", "Philly dropped", "Alibaba retained", "Alibaba dropped"], [
        ["Instances"] + [f"{x['duration_sec']['n']:,}" for x in g],
        ["Median duration"] + [f"{x['duration_sec']['median']:,.0f} s" for x in g],
        ["Mean GPUs requested"] + [f"{x['num_gpus']['mean']:.2f}" for x in g],
        ["Requesting at most one GPU"] + [f"{100 * x['num_gpus']['share_at_most_1']:.1f}%" for x in g],
        ["Median position in trace (0% = start)"] + [f"{x['trace_position_pct']['median']:.0f}%" for x in g]])

    util = [(IN, "rmse", 0), (IN, "within_2x_pct", 0), (TR, "rmse", 1), (TR, "median_ae", 0), (TR, "within_2x_pct", 0)]
    uh = ["Model", "Philly RMSE", "Philly within-2x", "Alibaba RMSE [95% CI]", "Alibaba MedianAE", "Alibaba within-2x"]
    T["util"] = table(uh, main_rows(S["util_machine"], util), bold=(1, 2, 3, 4, 5))
    T["util_own"] = table(uh, main_rows(S["util"], util), bold=(1, 2, 3, 4, 5))

    rows = []
    for exp, lab in (("util_machine", "machine-level"), ("util", "own-GPU")):
        for d in ("cnn", "lstm", "hybrid"):
            v = S[exp]["deep"][d][TR]["rmse"]["values"]
            w = S[exp]["wilcoxon"]
            c = lambda b, s: "{wins}/{losses}".format(**w[f"{d}|{b}|{s}"])
            rows.append([NAMES[d], lab, ", ".join(f"{x:.2f}" for x in v), c("naive", IN), c("naive", TR), c("xgboost", IN), c("xgboost", TR)])
    T["seeds"] = table(["Model", "Philly target", "Transfer RMSE, seeds 42–46", "vs. persistence, Philly", "vs. persistence, Alibaba",
                        "vs. XGBoost, Philly", "vs. XGBoost, Alibaba"], rows)

    comp = [(IN, "rmsle", 0), (IN, "median_ae", 0), (TR, "rmsle", 1), (TR, "median_ae", 0), (TR, "rmse", 0)]
    T["completion"] = table(["Model", "Philly RMSLE", "Philly MedianAE (s)", "Alibaba RMSLE [95% CI]", "Alibaba MedianAE (s)", "Alibaba RMSE (s)"],
                            main_rows(S["completion"], comp, True), bold=(1, 2, 3, 4, 5))

    u, c = S["util_machine"]["same_instances_as_arima"], S["completion"]["same_instances_as_arima"]
    rows = [[NAMES[k], fmt("rmse", u[k][TR]["rmse"]), fmt("median_ae", u[k][TR]["median_ae"]), fmt("rmsle", c[k][TR]["rmsle"]) if k in c else "n/a",
             fmt("median_ae", c[k][TR]["median_ae"], True) if k in c else "n/a", fmt("rmse", c[k][TR]["rmse"], True) if k in c else "n/a"]
            for k in ("arima", "constant", "naive", "ridge", "xgboost")]
    T["arima"] = table(["Model", "Utilization RMSE", "Utilization MedianAE", "Completion RMSLE", "Completion MedianAE (s)", "Completion RMSE (s)"], rows)

    L, B = S["lag"], S["completion"]["baselines"]["constant"]
    rows = [["Constant (training median)"] + [fmt(m, B[s][m], True) for s, m, _ in comp]]
    for k, lab in (("last10_median", "Median of last 10 completed (no training)"), ("ridge", "Ridge on lag features"), ("xgboost", "XGBoost on lag features")):
        rows.append([lab] + [fmt(m, L[k][s][m], True) for s, m, _ in comp])
    T["lag"] = table(["Model", "Philly RMSLE", "Philly MedianAE (s)", "Alibaba RMSLE", "Alibaba MedianAE (s)", "Alibaba RMSE (s)"], rows, bold=(1, 2, 3, 4, 5))

    V, rows = S["availability"], []
    for info, il in (("completed", "Completed jobs only (knowable at start)"), ("started", "All earlier-started jobs (may still be running)")):
        for dom, dl in (("philly", "Philly"), ("alibaba", "Alibaba, first half")):
            r, x = V[f"{info}|{dom}|ridge"], V[f"{info}|{dom}|xgboost"]
            rows.append([il, dl, f"{r['rmsle']:.3f}", f"{r['median_ae']:,.0f}", f"{x['rmsle']:.3f}", f"{x['median_ae']:,.0f}"])
    T["availability"] = table(["Durations used as features", "Trained on", "Ridge RMSLE", "Ridge MedianAE (s)", "XGBoost RMSLE", "XGBoost MedianAE (s)"], rows)

    rows = []
    for w in (5, 10, 15, 20):
        e = S["util_machine" if w == 10 else f"window_{w}"]
        d = e["deep"]["hybrid"]
        cc = lambda s: "{mean:.2f} [{lo:.2f}, {hi:.2f}]".format(**d[s]["rmse"])
        rows.append([str(w), f"{e['n'][TR]:,}", cc(IN), cc(TR), fmt("rmse", e["baselines"]["naive"][IN]["rmse"]), fmt("rmse", e["baselines"]["naive"][TR]["rmse"])])
    T["window"] = table(["Window length *L*", "Alibaba instances", "Hybrid, Philly RMSE", "Hybrid, Alibaba RMSE", "Persistence, Philly RMSE", "Persistence, Alibaba RMSE"], rows)

    rows, f, r = [], S["util_machine"], S["reverse"]
    for k in ("naive", "ridge", "xgboost", "cnn", "lstm", "hybrid"):
        def g2(e, s):
            if k in e["baselines"]:
                return fmt("rmse", e["baselines"][k][s]["rmse"])
            c = e["deep"][k][s]["rmse"]
            return f"{c['mean']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"
        rows.append([NAMES[k], g2(f, IN), g2(f, TR), g2(r, IN), g2(r, TR)])
    T["reverse"] = table(["Model", "Philly → Philly", "Philly → Alibaba", "Alibaba → Alibaba", "Alibaba → Philly"], rows, bold=(1, 2, 3, 4))
    return T


if __name__ == "__main__":
    T = build()
    (RESULTS_DIR / "tables.md").write_text("\n\n".join(f"### {k}\n\n{v}" for k, v in T.items()) + "\n", encoding="utf-8")
    print("Wrote", RESULTS_DIR / "tables.md")
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        text = path.read_text(encoding="utf-8")
        used = []

        def put(m):
            used.append(m[1])
            return f"<!-- table:{m[1]} -->\n{T[m[1]]}\n<!-- /table -->"
        text = re.sub(r"<!-- table:(\w+) -->\n.*?<!-- /table -->", put, text, flags=re.S)
        path.write_text(text, encoding="utf-8")
        print(f"Filled {len(used)} tables in {path.name}; unused: {sorted(set(T) - set(used))}")
