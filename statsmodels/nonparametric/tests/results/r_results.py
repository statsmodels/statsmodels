"""
Reference values from R in results_np.csv and results_nonparametric.csv

The files are written by generate_results_np.R and
generate_results_nonparametric.R.
"""

from pathlib import Path

import pandas as pd


def _load(file_name):
    table = pd.read_csv(Path(__file__).parent / file_name)
    groups = table.groupby("name", sort=False)["value"]
    return {name: values.to_numpy() for name, values in groups}


NP = _load("results_np.csv")
NONPARAMETRIC = _load("results_nonparametric.csv")
