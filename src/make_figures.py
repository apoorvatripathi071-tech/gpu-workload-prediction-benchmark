"""
The paper's four figures. Figures 3-4 plot the stored Hybrid predictions
(seed 42) that also feed the tables.

Usage:
    python src/make_figures.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_experiments import PRED_DIR, name_of
from train import DATA_DIR, RESULTS_DIR, chronological_split, load_npz

FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
COLORS = {"Philly": "#2a6fbb", "Alibaba": "#d9730d"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=300)
    plt.close(fig)
    print("Wrote", FIG_DIR / name)


def completion_time_ccdf(data):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for label, d in data.items():
        y = np.sort(d["y_completion"])
        ax.plot(y, 1 - np.arange(len(y)) / len(y), label=label, color=COLORS[label])
    ax.set(xscale="log", yscale="log", xlabel="Completion time x (seconds)", ylabel="P(X ≥ x)")
    ax.legend(frameon=False)
    save(fig, "completion_time_ccdf.png")


def utilization_distribution(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    bins = np.linspace(0, 100, 51)
    for ax, key, title in ((axes[0], "y_util_machine", "(a) Machine-level target (both traces)"),
                           (axes[1], "y_util", "(b) Philly target on the job's own GPUs")):
        for label, d in data.items():
            ax.hist(d[key], bins=bins, alpha=0.55, label=label, color=COLORS[label], density=True)
        ax.set(xlabel="GPU utilization (%)", title=title)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Density")
    save(fig, "utilization_distribution.png")


def predicted_vs_actual(data, exp, key, log, name, unit):
    ph, al = data["Philly"], data["Alibaba"]
    test = chronological_split(len(ph["job_id"]))[2]
    p = np.load(PRED_DIR / f"{name_of(exp, 'hybrid', 42, 10)}.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, pred, true, title in ((axes[0], p["in_distribution"], ph[key][test], "(a) In-distribution (Philly test)"),
                                  (axes[1], p["transfer"], al[key], "(b) Zero-shot transfer (Alibaba)")):
        lo, hi = min(pred.min(), true.min()), max(pred.max(), true.max())
        scale = "log" if log else "linear"
        hb = ax.hexbin(true, pred, gridsize=70, bins="log", mincnt=1, cmap="viridis_r", linewidths=0,
                       xscale=scale, yscale=scale)
        fig.colorbar(hb, ax=ax, label="Instances per cell")
        lo = max(lo, 1) if log else lo
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Perfect prediction")
        ax.set(xlabel=f"Actual ({unit})", ylabel=f"Predicted ({unit})", title=title)
        ax.legend(frameon=False)
    save(fig, name)


if __name__ == "__main__":
    data = {"Philly": load_npz(DATA_DIR / "philly_processed.npz"), "Alibaba": load_npz(DATA_DIR / "alibaba_processed.npz")}
    completion_time_ccdf(data)
    utilization_distribution(data)
    predicted_vs_actual(data, "util_machine", "y_util_machine", False, "predicted_vs_actual_util.png", "%")
    predicted_vs_actual(data, "completion", "y_completion", True, "predicted_vs_actual_completion.png", "seconds")
