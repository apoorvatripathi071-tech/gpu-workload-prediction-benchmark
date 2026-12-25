"""
Alibaba PAI GPU trace (v2020) -> one record per task, same schema as
preprocess_philly.py: job_id, X_window, X_static, y_completion, y_util,
y_util_machine.

Input window: the last `window_len` utilization readings COMPLETED on the
task's machine before the task started. pai_machine_metric holds one averaged
reading per worker lifetime, so a reading exists only once that worker's metric
interval has ENDED; filtering on the worker's start time would admit averages
that extend past the focal task's start.

Notes:
- machine_gpu is a SUM over the machine's GPUs and is divided by the physical
  GPU count (cap_gpu in pai_machine_spec).
- num_gpus is plan_gpu / 100: GPUs requested per instance.
- Timestamps are seconds since an unspecified origin, so the hour/weekday
  features carry an unknown phase offset relative to Philly's.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "clusterdata" / "cluster-trace-gpu-v2020" / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASK_COLS = ["job_name", "task_name", "inst_num", "status", "start_time", "end_time",
             "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"]
INSTANCE_COLS = ["job_name", "task_name", "inst_name", "worker_name", "inst_id",
                  "status", "start_time", "end_time", "machine"]
METRIC_COLS = ["worker_name", "machine", "start_time", "end_time",
               "machine_cpu_iowait", "machine_cpu_kernel", "machine_cpu_usr",
               "machine_gpu", "machine_load_1", "machine_net_receive",
               "machine_num_worker", "machine_cpu"]

WINDOW_LEN = 10  # matches preprocess_philly.py -- required for cross-dataset transfer


def load_task_table() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "pai_task_table.csv", names=TASK_COLS, header=None,
                      na_values=[""])
    df = df.dropna(subset=["start_time", "end_time"])
    df["completion_time_sec"] = df["end_time"] - df["start_time"]
    df = df[(df["completion_time_sec"] > 0) & (df["completion_time_sec"] < 60 * 60 * 24 * 30)]
    # GPUs requested per instance, i.e. on one machine -- the counterpart of
    # Philly's num_gpus. plan_gpu is in percent of a GPU; missing = CPU-only task.
    # (inst_num counts instances, not GPUs, and reaches 1,050.)
    df["num_gpus"] = pd.to_numeric(df["plan_gpu"], errors="coerce").fillna(0) / 100
    return df.reset_index(drop=True)


def load_machine_gpu_capacity() -> dict:
    """machine -> physical GPU count (cap_gpu): the correct normalization
    divisor for machine_gpu, verified against actual machine specs rather
    than assumed from a task's requested GPU count."""
    spec = pd.read_csv(DATA_DIR / "pai_machine_spec.csv",
                        names=["machine", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu"],
                        header=None)
    return spec.set_index("machine")["cap_gpu"].to_dict()


def add_approx_cyclical_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """See module docstring: Alibaba timestamps are relative seconds since
    trace start, not wall-clock time, so this is an approximation."""
    df = df.copy()
    sec_of_day = df[time_col] % 86400
    sec_of_week = df[time_col] % (86400 * 7)
    df["submit_hour_sin"] = np.sin(2 * np.pi * sec_of_day / 86400)
    df["submit_hour_cos"] = np.cos(2 * np.pi * sec_of_day / 86400)
    df["submit_dow_sin"] = np.sin(2 * np.pi * sec_of_week / (86400 * 7))
    df["submit_dow_cos"] = np.cos(2 * np.pi * sec_of_week / (86400 * 7))
    return df


def build_machine_history(instances_broad: pd.DataFrame, metrics_broad: pd.DataFrame,
                           gpu_capacity: dict) -> dict:
    """Per machine, two views of the same worker-lifetime utilization snapshots
    (normalized by physical GPU count):
      done_*:    one entry per worker, sorted by when its metric interval ENDED
                 (the only ordering under which a reading is available as input)
      started_*: one entry per instance, sorted by instance start time (used only
                 to compute the prediction target)"""
    worker_util = (
        metrics_broad.dropna(subset=["machine_gpu", "end_time"])
        .groupby("worker_name").agg(machine_gpu=("machine_gpu", "mean"), metric_end=("end_time", "max"))
        .reset_index()
    )
    merged = instances_broad.dropna(subset=["start_time"]).merge(worker_util, on="worker_name", how="inner")
    merged["n_gpus"] = merged["machine"].map(gpu_capacity)
    merged = merged[merged["n_gpus"] > 0]
    merged["util_norm"] = merged["machine_gpu"] / merged["n_gpus"]

    history = {}
    for machine, g in merged.groupby("machine"):
        started = g.sort_values("start_time")
        done = g.drop_duplicates("worker_name").sort_values("metric_end")
        history[machine] = {
            "started_t": started["start_time"].to_numpy(), "started_u": started["util_norm"].to_numpy(),
            "done_t": done["metric_end"].to_numpy(), "done_u": done["util_norm"].to_numpy(),
        }
    return history


def build_dataset(tasks: pd.DataFrame, own_machine: pd.DataFrame, machine_history: dict,
                   window_len: int = WINDOW_LEN) -> dict:
    tasks = tasks.merge(own_machine[["job_name", "task_name", "machine"]],
                         on=["job_name", "task_name"], how="inner")
    job_ids, windows, y_util, y_completion, static_rows = [], [], [], [], []
    for row in tasks.itertuples(index=False):
        h = machine_history.get(row.machine)
        if h is None:
            continue
        n_done = np.searchsorted(h["done_t"], row.start_time, side="left")
        if n_done < window_len:
            continue
        lo = np.searchsorted(h["started_t"], row.start_time, side="left")
        hi = np.searchsorted(h["started_t"], row.end_time, side="right")
        if hi <= lo:
            continue
        job_ids.append(f"{row.job_name}_{row.task_name}")
        windows.append(h["done_u"][n_done - window_len: n_done])
        y_util.append(h["started_u"][lo:hi].mean())
        y_completion.append(row.completion_time_sec)
        static_rows.append([
            row.num_gpus, row.submit_hour_sin, row.submit_hour_cos,
            row.submit_dow_sin, row.submit_dow_cos,
        ])

    y_util = np.array(y_util, dtype=np.float64)
    return {
        "job_id": np.array(job_ids),
        "X_window": np.vstack(windows),
        "X_static": np.array(static_rows, dtype=np.float64),
        "y_completion": np.array(y_completion, dtype=np.float64),
        "y_util": y_util,
        # Alibaba telemetry is machine-level only, so the two target scopes coincide.
        "y_util_machine": y_util,
    }


def main(window_lens=(WINDOW_LEN,)):
    print("Loading Alibaba task table ...")
    tasks = load_task_table()
    print(f"  {len(tasks)} valid tasks after cleaning")
    tasks = add_approx_cyclical_time_features(tasks, "start_time")

    print("Loading instance table ...")
    instances = pd.concat(
        [c.dropna(subset=["machine"]) for c in pd.read_csv(
            DATA_DIR / "pai_instance_table.csv", names=INSTANCE_COLS, header=None,
            usecols=[0, 1, 3, 6, 8], chunksize=1_000_000)], ignore_index=True)
    keys = tasks[["job_name", "task_name"]].drop_duplicates()
    own_machine = instances.merge(keys, on=["job_name", "task_name"], how="inner")
    own_machine = own_machine.drop_duplicates(subset=["job_name", "task_name"], keep="first")
    print(f"  {len(instances)} instances; {len(own_machine)} tasks mapped to a machine")

    metrics = pd.read_csv(DATA_DIR / "pai_machine_metric.csv", names=METRIC_COLS, header=None,
                          usecols=[0, 1, 2, 3, 7])
    history = build_machine_history(instances, metrics, load_machine_gpu_capacity())
    print(f"  history built for {len(history)} machines")

    task_start = tasks.set_index(tasks["job_name"] + "_" + tasks["task_name"])["start_time"]
    for w in window_lens:
        data = build_dataset(tasks, own_machine, history, window_len=w)
        order = np.argsort(task_start.loc[data["job_id"]].to_numpy(), kind="stable")
        data = {k: v[order] for k, v in data.items()}
        out_path = OUT_DIR / ("alibaba_processed.npz" if w == WINDOW_LEN else f"alibaba_w{w}.npz")
        np.savez(out_path, **data)
        print(f"Wrote {out_path} ({len(data['job_id'])}/{len(tasks)} tasks retained, window_len={w})", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-lens", type=int, nargs="+", default=[WINDOW_LEN])
    main(parser.parse_args().window_lens)
