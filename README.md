# Leakage-Aware Cross-Dataset Evaluation of GPU Workload Prediction

Code and generated results for the paper *"Leakage-Aware Cross-Dataset Evaluation of GPU Workload Prediction: When Do Deep Sequence Models Actually Beat Simple Baselines?"* (Apoorva Tripathi).

CNN, LSTM and Hybrid CNN-LSTM models are compared with persistence, Ridge, XGBoost and an ARIMA target-history reference on two public production traces (Microsoft Philly, Alibaba PAI GPU v2020), in-distribution and under zero-shot transfer.

## Changes in v1.1.0

v1.1.0 corrects errors in v1.0.0. **Results from v1.0.0 should not be used.**

- **Alibaba GPU request:** v1.0.0 used `inst_num` (number of instances) as the GPU count. It now uses `plan_gpu / 100`. The old input was far outside the Philly training range and caused the very large completion-time errors reported for Ridge and the deep models.
- **Alibaba utilization window:** readings are averages over a worker's lifetime and are now selected by the time they were *complete*, not by the time the worker started.
- **Utilization target:** both traces now use a machine-level target. The previous Philly target (the job's own GPUs) is kept as a robustness check.
- **ARIMA:** scored on the full evaluation period (v1.0.0 used 300 points) and compared with other models on identical instances.
- All deep models use one training recipe and five seeds, and all tables are generated from stored results.

## Data (not in the repository)

```
python src/download_data.py
```

This clones both trace repositories into `data/`. Then:

1. Philly: extract `data/philly-traces/trace-data.tar.gz` in place.
2. Alibaba: run `download_data.sh` in `data/clusterdata/cluster-trace-gpu-v2020/data/` and extract the archives there.

MD5 checksums of the files used are listed in Section 11 of the paper.

## Reproducing the results

```
pip install -r requirements.txt
python src/preprocess_philly.py  --window-lens 10 5 15 20
python src/preprocess_alibaba.py --window-lens 10 5 15 20
python src/retention_analysis.py                 # Table 3
python src/lag_features.py                       # features of Section 7.3
python src/run_experiments.py --jobs 11 --threads 2   # 75 deep-model runs, resumable
python src/baseline_arima.py --target util
python src/baseline_arima.py --target util_machine
python src/baseline_arima.py --target completion
python src/summarize_results.py                  # all metrics, intervals, tests
python src/text_numbers.py                       # numbers quoted in the text
python src/make_tables.py                        # Tables 3-12 -> results/tables.md
python src/make_figures.py                       # Figures 1-4
```

Environment used: Python 3.13.3 on Windows 11, CPU only, 32 GB RAM; package versions in `requirements.txt`. Seeds 42 to 46.
