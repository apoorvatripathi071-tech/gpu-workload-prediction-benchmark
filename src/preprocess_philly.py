"""
Microsoft Philly trace -> one record per job: job_id, X_window, X_static,
y_completion, y_util (the job's own GPUs), y_util_machine (whole machine).

Each job is represented by its last scheduling attempt and, for the 3% of jobs
spanning several machines, by the first machine listed.
"""

import json
import io
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "philly-traces" / "trace-data"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_job_log() -> pd.DataFrame:
    with open(DATA_DIR / "cluster_job_log", encoding="utf-8") as f:
        jobs = json.load(f)

    records = []
    for job in jobs:
        attempts = job.get("attempts") or []
        if not attempts:
            continue
        # Use the last attempt as the "real" run (earlier attempts may have
        # been preempted/failed reschedules -- matches how Jeon et al. treat
        # multi-attempt jobs in the original ATC'19 analysis).
        last = attempts[-1]
        start_time = last.get("start_time")
        end_time = last.get("end_time")
        if start_time is None or end_time is None:
            continue
        detail = last.get("detail") or []
        if not detail:
            continue
        machine = detail[0].get("ip")
        gpus = detail[0].get("gpus") or []
        if machine is None or not gpus:
            continue

        submitted = job.get("submitted_time")
        if submitted is None:
            continue

        records.append({
            "job_id": job["jobid"],
            "status": job.get("status"),
            "submitted_time": submitted,
            "start_time": start_time,
            "end_time": end_time,
            "machine": machine,
            "gpu_indices": [int(g.replace("gpu", "")) for g in gpus],
            "num_gpus": len(gpus),
        })

    df = pd.DataFrame.from_records(records)
    for col in ("submitted_time", "start_time", "end_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df = df.dropna(subset=["submitted_time", "start_time", "end_time"])

    df["completion_time_sec"] = (df["end_time"] - df["start_time"]).dt.total_seconds()
    df["queue_delay_sec"] = (df["start_time"] - df["submitted_time"]).dt.total_seconds()
    # Drop clearly corrupt records (negative duration, zero-length, or absurd
    # multi-year durations that indicate a logging error per the trace README).
    df = df[(df["completion_time_sec"] > 0) & (df["completion_time_sec"] < 60 * 60 * 24 * 30)]
    df = df[df["queue_delay_sec"] >= 0]
    return df.reset_index(drop=True)


GPU_UTIL_COLS = ["time", "machineId"] + [f"gpu{i}_util" for i in range(8)]


def load_gpu_util(machines_filter: set[str] | None = None) -> pd.DataFrame:
    """Reads cluster_gpu_util (3GB / 44.7M lines) in chunks. A few lines carry
    more fields than the 10-column header declares; the surplus is ignored."""
    chunks = []
    f = open(DATA_DIR / "cluster_gpu_util", encoding="utf-8", errors="replace")
    next(f)  # header
    while lines := list(itertools.islice(f, 3_000_000)):
        trimmed = "\n".join(",".join(p[:10]) for p in (ln.rstrip("\n").split(",", 10) for ln in lines) if len(p) >= 10)
        c = pd.read_csv(io.StringIO(trimmed), header=None, dtype=str)
        c.columns = GPU_UTIL_COLS
        if machines_filter is not None:
            c = c[c["machineId"].isin(machines_filter)]
        for col in GPU_UTIL_COLS[2:]:
            c[col] = pd.to_numeric(c[col], errors="coerce").astype(np.float32)
        c["machineId"] = c["machineId"].astype("category")
        chunks.append(c)
    f.close()
    df = pd.concat(chunks, ignore_index=True)
    df["machineId"] = df["machineId"].astype(str)
    # Timestamps carry a trailing tz abbreviation (e.g. "PDT"/"PST") that
    # pandas can't parse directly; both zones are US Pacific (observed only
    # ~1hr apart across DST), and job windows are short relative to that, so
    # the tz suffix is stripped and times are treated as naive/local for the
    # purposes of the completion-time and utilization-window joins.
    df["time"] = pd.to_datetime(df["time"].str.replace(r" P[SD]T$", "", regex=True), errors="coerce")
    df = df.dropna(subset=["time"])
    return df


WINDOW_LEN = 10  # matches preprocess_alibaba.py -- required for cross-dataset transfer


def attach_gpu_utilization_windowed(jobs: pd.DataFrame, gpu_util: pd.DataFrame, window_len: int = WINDOW_LEN):
    """Input window: the last `window_len` per-minute readings on the job's
    machine (mean over its GPUs) strictly before the job starts. Targets: mean
    utilization during the job, on its own GPUs and on the whole machine."""
    # Precompute per-machine sorted numpy arrays (times as int64 ns, and both
    # the all-GPU mean used for the history window and the raw 8-column
    # matrix used for the job's own target) ONCE, so each job's lookup is a
    # pair of np.searchsorted calls (O(log n)) instead of re-filtering the
    # full per-machine DataFrame with a boolean mask (O(n)) 111k times --
    # the latter does not scale to Alibaba's 911k-task full run.
    all_gpu_cols = [f"gpu{i}_util" for i in range(8)]
    machine_arrays = {}
    for m, g in gpu_util.groupby("machineId"):
        g = g.sort_values("time")
        machine_arrays[m] = {
            "times": g["time"].to_numpy(dtype="datetime64[ns]"),
            "gpu_matrix": g[all_gpu_cols].to_numpy(dtype=np.float32),
            "mean_all": g[all_gpu_cols].mean(axis=1).to_numpy(dtype=np.float32),
        }

    job_ids, windows, y_util, y_util_machine, y_completion, static_rows = [], [], [], [], [], []
    for row in jobs.itertuples(index=False):
        arrs = machine_arrays.get(row.machine)
        if arrs is None:
            continue

        start_ns = np.datetime64(row.start_time, "ns")
        end_ns = np.datetime64(row.end_time, "ns")
        idx_start = np.searchsorted(arrs["times"], start_ns, side="left")
        if idx_start < window_len:
            continue
        window = arrs["mean_all"][idx_start - window_len: idx_start]
        if np.isnan(window).all():
            continue

        idx_end = np.searchsorted(arrs["times"], end_ns, side="right")
        if idx_end <= idx_start:
            continue
        own_col_idx = [i for i in row.gpu_indices if 0 <= i < 8]
        if not own_col_idx:
            continue
        own_slice = arrs["gpu_matrix"][idx_start:idx_end][:, own_col_idx]
        target_util = np.nanmean(own_slice)
        if np.isnan(target_util):
            continue

        job_ids.append(row.job_id)
        windows.append(np.nan_to_num(window, nan=0.0))
        y_util.append(target_util)
        y_util_machine.append(np.nanmean(arrs["mean_all"][idx_start:idx_end]))
        y_completion.append(row.completion_time_sec)
        static_rows.append([
            row.num_gpus, row.submit_hour_sin, row.submit_hour_cos,
            row.submit_dow_sin, row.submit_dow_cos,
        ])

    return {
        "job_id": np.array(job_ids),
        "X_window": np.nan_to_num(np.vstack(windows), nan=0.0) if windows else np.empty((0, window_len)),
        "X_static": np.array(static_rows, dtype=np.float64),
        "y_completion": np.array(y_completion, dtype=np.float64),
        # Two target scopes: the job's own GPUs, and the whole machine (the only
        # scope Alibaba's telemetry offers).
        "y_util": np.array(y_util, dtype=np.float64),
        "y_util_machine": np.array(y_util_machine, dtype=np.float64),
    }


def add_cyclical_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df = df.copy()
    hour = df[time_col].dt.hour + df[time_col].dt.minute / 60.0
    dow = df[time_col].dt.dayofweek
    df["submit_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["submit_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["submit_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["submit_dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df


def main(window_lens=(WINDOW_LEN,)):
    print("Loading Philly job log ...")
    jobs = add_cyclical_time_features(load_job_log(), "submitted_time")
    print(f"  {len(jobs)} valid jobs after cleaning")
    gpu_util = load_gpu_util(machines_filter=set(jobs["machine"].unique()))
    print(f"  {len(gpu_util)} utilization records read", flush=True)

    submitted = jobs.set_index("job_id")["submitted_time"]
    for w in window_lens:
        data = attach_gpu_utilization_windowed(jobs, gpu_util, window_len=w)
        order = submitted.loc[data["job_id"]].argsort().to_numpy()
        data = {k: v[order] for k, v in data.items()}
        out_path = OUT_DIR / ("philly_processed.npz" if w == WINDOW_LEN else f"philly_w{w}.npz")
        np.savez(out_path, **data)
        print(f"Wrote {out_path} ({len(data['job_id'])}/{len(jobs)} jobs retained, window_len={w})", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-lens", type=int, nargs="+", default=[WINDOW_LEN])
    main(parser.parse_args().window_lens)
