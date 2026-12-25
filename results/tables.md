### retention

|  | Philly retained | Philly dropped | Alibaba retained | Alibaba dropped |
|---|---|---|---|---|
| Instances | 62,593 | 48,988 | 520,617 | 390,754 |
| Median duration | 1,515 s | 313 s | 638 s | 602 s |
| Mean GPUs requested | 1.64 | 1.34 | 0.65 | 0.42 |
| Requesting at most one GPU | 85.8% | 88.5% | 97.8% | 98.4% |
| Median position in trace (0% = start) | 49% | 52% | 63% | 21% |

### util

| Model | Philly RMSE | Philly within-2x | Alibaba RMSE [95% CI] | Alibaba MedianAE | Alibaba within-2x |
|---|---|---|---|---|---|
| Constant (training median) | 22.95 | 80.7% | 22.06 | 19.96 | 53.3% |
| Naive persistence | 14.82 | **90.8%** | **3.46** | **0.44** | **98.1%** |
| Ridge | **10.92** | 90.6% | 5.52 | 3.15 | 92.9% |
| XGBoost | 11.19 | 90.6% | 5.84 | 2.38 | 93.2% |
| CNN | 10.96 | 90.7% | 5.56 [5.48, 5.64] | 2.83 | 93.0% |
| LSTM | 11.04 | 90.6% | 5.77 [5.66, 5.88] | 3.10 | 93.1% |
| Hybrid CNN-LSTM | 11.08 | 90.6% | 5.58 [5.36, 5.85] | 2.60 | 93.2% |

### util_own

| Model | Philly RMSE | Philly within-2x | Alibaba RMSE [95% CI] | Alibaba MedianAE | Alibaba within-2x |
|---|---|---|---|---|---|
| Constant (training median) | 36.33 | 20.1% | 13.18 | 7.03 | 81.1% |
| Naive persistence | 32.96 | **49.4%** | **3.46** | **0.44** | **98.1%** |
| Ridge | 28.70 | 46.0% | 8.66 | 6.20 | 85.1% |
| XGBoost | 28.69 | 44.7% | 10.84 | 6.15 | 77.1% |
| CNN | **28.54** | 45.1% | 10.61 [10.05, 11.10] | 6.61 | 76.0% |
| LSTM | 28.80 | 45.1% | 9.35 [8.78, 9.91] | 5.74 | 83.9% |
| Hybrid CNN-LSTM | 28.63 | 45.2% | 10.17 [9.42, 10.66] | 6.20 | 78.8% |

### seeds

| Model | Philly target | Transfer RMSE, seeds 42–46 | vs. persistence, Philly | vs. persistence, Alibaba | vs. XGBoost, Philly | vs. XGBoost, Alibaba |
|---|---|---|---|---|---|---|
| CNN | machine-level | 5.55, 5.44, 5.49, 5.70, 5.61 | 5/0 | 0/5 | 1/2 | 0/5 |
| LSTM | machine-level | 5.94, 5.91, 5.66, 5.70, 5.64 | 5/0 | 0/5 | 2/1 | 0/5 |
| Hybrid CNN-LSTM | machine-level | 5.21, 5.47, 5.46, 5.75, 6.02 | 5/0 | 0/5 | 4/1 | 3/2 |
| CNN | own-GPU | 11.17, 10.74, 10.31, 11.22, 9.60 | 5/0 | 0/5 | 2/1 | 0/5 |
| LSTM | own-GPU | 9.07, 10.41, 8.38, 9.17, 9.72 | 5/0 | 0/5 | 1/3 | 4/1 |
| Hybrid CNN-LSTM | own-GPU | 10.52, 10.24, 10.71, 8.69, 10.69 | 5/0 | 0/5 | 0/2 | 2/3 |

### completion

| Model | Philly RMSLE | Philly MedianAE (s) | Alibaba RMSLE [95% CI] | Alibaba MedianAE (s) | Alibaba RMSE (s) |
|---|---|---|---|---|---|
| Constant (training median) | 2.573 | 1,443 | 2.228 | 1,401 | **19,237** |
| Ridge | **2.508** | **1,431** | 2.155 | 997 | 19,306 |
| XGBoost | 2.548 | 1,921 | 2.233 | 1,264 | 19,283 |
| CNN | 2.522 | 1,533 | **2.142** [2.132, 2.153] | **909** | 19,363 |
| LSTM | 2.523 | 1,534 | 2.155 [2.139, 2.175] | 942 | 19,326 |
| Hybrid CNN-LSTM | 2.528 | 1,526 | 2.152 [2.142, 2.163] | 977 | 19,317 |

### arima

| Model | Utilization RMSE | Utilization MedianAE | Completion RMSLE | Completion MedianAE (s) | Completion RMSE (s) |
|---|---|---|---|---|---|
| ARIMA (target-history reference) | 12.17 | 6.65 | 1.799 | 614 | 17,962 |
| Constant (training median) | 21.86 | 20.07 | 2.215 | 1,397 | 18,285 |
| Naive persistence | 3.37 | 0.42 | n/a | n/a | n/a |
| Ridge | 5.38 | 3.10 | 2.138 | 989 | 18,351 |
| XGBoost | 5.67 | 2.33 | 2.223 | 1,255 | 18,330 |

### lag

| Model | Philly RMSLE | Philly MedianAE (s) | Alibaba RMSLE | Alibaba MedianAE (s) | Alibaba RMSE (s) |
|---|---|---|---|---|---|
| Constant (training median) | 2.573 | **1,443** | 2.228 | 1,401 | **19,237** |
| Median of last 10 completed (no training) | 3.253 | 1,472 | 2.312 | **1,068** | 19,339 |
| Ridge on lag features | 2.588 | 2,001 | **2.155** | 1,220 | 19,252 |
| XGBoost on lag features | **2.532** | 1,861 | 2.164 | 1,203 | 19,262 |

### availability

| Durations used as features | Trained on | Ridge RMSLE | Ridge MedianAE (s) | XGBoost RMSLE | XGBoost MedianAE (s) |
|---|---|---|---|---|---|
| Completed jobs only (knowable at start) | Philly | 2.132 | 1,201 | 2.139 | 1,179 |
| Completed jobs only (knowable at start) | Alibaba, first half | 2.054 | 716 | 2.048 | 737 |
| All earlier-started jobs (may still be running) | Philly | 1.786 | 644 | 1.819 | 705 |
| All earlier-started jobs (may still be running) | Alibaba, first half | 1.781 | 598 | 1.765 | 556 |

### window

| Window length *L* | Alibaba instances | Hybrid, Philly RMSE | Hybrid, Alibaba RMSE | Persistence, Philly RMSE | Persistence, Alibaba RMSE |
|---|---|---|---|---|---|
| 5 | 523,044 | 11.35 [11.32, 11.40] | 5.47 [5.22, 5.66] | 14.82 | 3.50 |
| 10 | 520,617 | 11.08 [11.06, 11.10] | 5.58 [5.36, 5.85] | 14.82 | 3.46 |
| 15 | 518,391 | 10.95 [10.92, 10.99] | 5.92 [5.76, 6.06] | 14.82 | 3.42 |
| 20 | 516,117 | 10.84 [10.82, 10.85] | 5.93 [5.72, 6.14] | 14.82 | 3.39 |

### reverse

| Model | Philly → Philly | Philly → Alibaba | Alibaba → Alibaba | Alibaba → Philly |
|---|---|---|---|---|
| Naive persistence | 14.82 | **3.46** | 3.24 | 14.32 |
| Ridge | **10.92** | 5.52 | 3.20 | 13.90 |
| XGBoost | 11.19 | 5.84 | 3.36 | 16.03 |
| CNN | 10.96 [10.93, 10.99] | 5.56 [5.48, 5.64] | **3.09** [3.08, 3.09] | **13.39** [13.35, 13.45] |
| LSTM | 11.04 [10.97, 11.08] | 5.77 [5.66, 5.88] | **3.09** [3.08, 3.10] | 13.81 [13.67, 13.96] |
| Hybrid CNN-LSTM | 11.08 [11.06, 11.10] | 5.58 [5.36, 5.85] | 3.11 [3.08, 3.12] | 13.42 [13.23, 13.62] |
