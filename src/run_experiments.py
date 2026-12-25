"""
Trains every deep model used in the paper and stores per-sample predictions,
so that all tables, confidence intervals and significance tests are computed
from ONE set of runs (summarize_results.py) with one training recipe.

Experiments (seeds 42-46 each):
  util          Philly -> Alibaba, Philly target = the job's own GPUs
  util_machine  Philly -> Alibaba, Philly target = whole machine (same scope as Alibaba)
  completion    Philly -> Alibaba, completion time
  reverse       Alibaba -> Philly, util_machine target
  window        util_machine, Hybrid only, L in {5, 15, 20} (L=10 is util_machine)

Usage:
    python src/run_experiments.py --jobs 10
    python src/run_experiments.py --only util completion
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "data" / "predictions"
SEEDS = [42, 43, 44, 45, 46]
MODELS = ["cnn", "lstm", "hybrid"]
EPOCHS, BATCH = 50, 256


def all_configs():
    # Short runs first; the Alibaba-trained runs (8x the data) go last.
    cfgs = [(exp, m, s, 10) for exp in ("util_machine", "util", "completion") for m in MODELS for s in SEEDS]
    cfgs += [("window", "hybrid", s, w) for w in (5, 15, 20) for s in SEEDS]
    return cfgs + [("reverse", m, s, 10) for m in reversed(MODELS) for s in SEEDS]


def name_of(exp, model, seed, w):
    return f"{exp}_{model}_s{seed}_w{w}"


def train_one(exp, model, seed, w, threads):
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    from train import run, DATA_DIR

    suffix = "processed" if w == 10 else f"w{w}"
    source, target = DATA_DIR / f"philly_{suffix}.npz", DATA_DIR / f"alibaba_{suffix}.npz"
    if exp == "reverse":
        source, target = target, source
    y = {"util": "util", "completion": "completion"}.get(exp, "util_machine")
    t0 = time.time()
    r = run(y, EPOCHS, BATCH, "cpu", seed=seed, philly_path=source, alibaba_path=target,
            save=False, verbose=False, models_to_run=(model,), return_arrays=True)[model]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PRED_DIR / f"{name_of(exp, model, seed, w)}.npz",
             in_distribution=r["in_distribution"]["_preds"].astype(np.float32),
             transfer=r["transfer"]["_preds"].astype(np.float32),
             meta=json.dumps({"train_time_sec": r["train_time_sec"], "epochs": r["epochs"]}))
    print(f"{name_of(exp, model, seed, w)}: in={r['in_distribution']['rmse']:.3f} "
          f"transfer={r['transfer']['rmse']:.3f} epochs={r['epochs']} {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only", nargs="+")
    p.add_argument("--one", nargs=4, metavar=("EXP", "MODEL", "SEED", "WINDOW"))
    a = p.parse_args()
    if a.one:
        train_one(a.one[0], a.one[1], int(a.one[2]), int(a.one[3]), a.threads)
        return
    todo = [c for c in all_configs() if (not a.only or c[0] in a.only)
            and not (PRED_DIR / f"{name_of(*c)}.npz").exists()]
    print(f"{len(todo)} runs to do, {a.jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))

    def go(c):
        return subprocess.run([sys.executable, "-u", __file__, "--threads", str(a.threads),
                               "--one", *map(str, c)], env=env).returncode

    with ThreadPoolExecutor(a.jobs) as ex:
        failed = [c for c, rc in zip(todo, ex.map(go, todo)) if rc]
    print("FAILED:" if failed else "all runs finished", failed or "")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
