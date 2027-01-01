"""Load the reference values written by the generate_results_*.R scripts."""

import functools
import json
from pathlib import Path

import pandas as pd


@functools.cache
def _load(topic):
    path = Path(__file__).parent
    # the regularized fits use the data of the other topics
    data_topic = "discrete" if topic == "l1" else topic
    data = pd.read_csv(path / f"results_{data_topic}_data.csv")
    results = json.loads((path / f"results_{topic}_r.json").read_text())
    return data, results


def load_results_r(topic):
    """
    Data and results of generate_results_<topic>.R.

    Returns
    -------
    data : DataFrame
        The data, a copy.
    results : dict
        The values by case and name.
    """
    data, results = _load(topic)
    return data.copy(), results
