"""Reference values from R, created by generate_results_diagnostics.R"""
from pathlib import Path

import pandas as pd


def r_values(func):
    """Statistic and p-value of the cases of a function, a dict of tuples"""
    path = Path(__file__).parent / "results_diagnostics_R.csv"
    data = pd.read_csv(path, float_precision="round_trip")
    data = data[data["func"] == func]
    values = zip(data["statistic"], data["pvalue"], strict=True)
    return dict(zip(data["case"], values, strict=True))
