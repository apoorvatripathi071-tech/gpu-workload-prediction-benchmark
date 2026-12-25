"""
Numbers quoted in the running text that do not come from a table.
Writes results/text_numbers.json.

Usage:
    python src/text_numbers.py
"""

import json

import numpy as np
import pandas as pd

import preprocess_alibaba as pa
import preprocess_philly as pp
from train import DATA_DIR, RESULTS_DIR, chronological_split, load_npz

ph, al = (load_npz(DATA_DIR / f"{t}_processed.npz") for t in ("philly", "alibaba"))
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
out = {}

test = chronological_split(len(ph["job_id"]))[2]
out["corr_last_reading_target"] = {"philly_test": corr(ph["X_window"][test, -1], ph["y_util_machine"][test]),
                                   "alibaba": corr(al["X_window"][:, -1], al["y_util"])}
out["alibaba_pct_targets_above_100"] = float(100 * np.mean(al["y_util"] > 100))
out["philly_completion_sec"] = {"median": float(np.median(ph["y_completion"])), "max": float(ph["y_completion"].max())}

y = np.log1p(al["y_completion"])
z = np.load(DATA_DIR / "alibaba_lag_features.npz", allow_pickle=True)
pos = {j: i for i, j in enumerate(z["job_id"])}
out["alibaba_log_duration_corr"] = {"previously_started": corr(y[1:], y[:-1]),
                                    "last_completed": corr(y, z["X"][[pos[j] for j in al["job_id"]], 0])}

tasks = pa.load_task_table()
tasks["job_id"] = tasks["job_name"] + "_" + tasks["task_name"]
t = tasks.set_index("job_id").loc[al["job_id"]]
s, e, half = t["start_time"].to_numpy(), t["end_time"].to_numpy(), len(t) // 2
running = np.stack([e[half - k:len(e) - k] >= s[half:] for k in range(1, 11)], 1)
out["alibaba_pct_last10_started_still_running_second_half"] = float(100 * running.mean())
out["alibaba_inst_num_max"] = float(t["inst_num"].max())

metric = pd.read_csv(pa.DATA_DIR / "pai_machine_metric.csv", names=pa.METRIC_COLS, header=None, usecols=[0, 2, 3, 7])
out["alibaba_metric_rows"], out["alibaba_metric_workers"] = len(metric), int(metric["worker_name"].nunique())
out["alibaba_reading_length_median_sec"] = float((metric["end_time"] - metric["start_time"]).median())

inst = pd.concat([c.dropna(subset=["machine"]) for c in pd.read_csv(
    pa.DATA_DIR / "pai_instance_table.csv", names=pa.INSTANCE_COLS, header=None, usecols=[0, 1, 3, 6, 8], chunksize=1_000_000)])
own = inst.merge(tasks[["job_name", "task_name"]], on=["job_name", "task_name"]).drop_duplicates(["job_name", "task_name"])
machine = (own.set_index(own["job_name"] + "_" + own["task_name"])["machine"]).loc[al["job_id"]].to_numpy()
r = inst.dropna(subset=["start_time"]).merge(metric.dropna(subset=["machine_gpu", "end_time"]).groupby("worker_name")["end_time"].max().rename("done"), on="worker_name")
r = r[r["machine"].map(pa.load_machine_gpu_capacity()) > 0].sort_values("start_time")
q = pd.DataFrame({"start_time": s, "machine": machine}).sort_values("start_time")
q["s"] = q["start_time"]
last = pd.merge_asof(q, r[["start_time", "machine", "done"]], on="start_time", by="machine", allow_exact_matches=False)
out["alibaba_pct_latest_started_reading_unfinished"] = float(100 * (last["done"] >= last["s"]).mean())

jobs = [j for j in json.load(open(pp.DATA_DIR / "cluster_job_log", encoding="utf-8")) if j.get("attempts")]
out["philly_pct_multi_machine"] = 100 * sum(len(j["attempts"][-1].get("detail") or []) > 1 for j in jobs) / len(jobs)

(RESULTS_DIR / "text_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
