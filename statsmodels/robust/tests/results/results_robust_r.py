"""
Results from R, written to results_robust_r.csv by generate_results_robust_r.R
"""

from pathlib import Path

import pandas as pd


def _load():
    data = pd.read_csv(Path(__file__).parent / "results_robust_r.csv")
    res = {}
    for (case, stat), values in data.groupby(["case", "stat"])["value"]:
        values = values.to_numpy()
        res.setdefault(case, {})[stat] = values if len(values) > 1 else values[0]
    return res


# dict of case to dict of statistic to value
results_r = _load()
