"""
ARIMA target-history reference (Section 5.2). NOT a zero-shot baseline: its
parameters are estimated on the evaluated trace's own history, and each
one-step-ahead forecast conditions on the true values of all earlier
instances in start order.

The order (p, d, q) is chosen by AIC on the last 2,000 Philly training
instances. For each trace the parameters are then estimated once, on the 2,000
instances preceding the evaluation period, and held fixed while the Kalman
filter produces one-step-ahead forecasts for EVERY instance of that period
(the Philly test split; the second half of Alibaba). summarize_results.py
scores all other models on exactly the same instances.

Completion time is modelled as log1p(seconds), as for every other model.

Usage:
    python src/baseline_arima.py --target util
    python src/baseline_arima.py --target completion
"""

import argparse
import itertools
import json
import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from train import DATA_DIR, chronological_split, load_npz

warnings.filterwarnings("ignore")
HISTORY = 2000
PRED_DIR = DATA_DIR.parent / "predictions"


def select_order(series, max_p=3, max_d=1, max_q=3):
    best = (np.inf, (1, 0, 0))
    for p, d, q in itertools.product(range(max_p + 1), range(max_d + 1), range(max_q + 1)):
        if p == q == 0:
            continue
        try:
            best = min(best, (ARIMA(series, order=(p, d, q)).fit().aic, (p, d, q)))
        except Exception:
            continue
    return best[1]


def one_step_forecasts(series, start, order):
    params = ARIMA(series[start - HISTORY:start], order=order).fit().params
    segment = series[start - HISTORY:]
    return ARIMA(segment, order=order).filter(params).predict()[HISTORY:]


def main(target):
    key = f"y_{target}"
    philly, alibaba = load_npz(DATA_DIR / "philly_processed.npz")[key], load_npz(DATA_DIR / "alibaba_processed.npz")[key]
    log = target == "completion"
    f, inv = (np.log1p, lambda x: np.expm1(np.clip(x, 0, np.log1p(90 * 86400)))) if log else (np.asarray, np.asarray)
    train, _, test = chronological_split(len(philly))
    order = select_order(f(philly)[train][-HISTORY:])
    half = len(alibaba) // 2
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PRED_DIR / f"arima_{target}.npz",
             in_distribution=inv(one_step_forecasts(f(philly), test[0], order)),
             transfer=inv(one_step_forecasts(f(alibaba), half, order)),
             meta=json.dumps({"order": order, "alibaba_eval_start": half}))
    print(f"{target}: order={order}, scored {len(test)} Philly and {len(alibaba) - half} Alibaba instances")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["completion", "util", "util_machine"], required=True)
    main(p.parse_args().target)
