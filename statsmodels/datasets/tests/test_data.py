from contextlib import nullcontext
import importlib
from pathlib import Path

import pandas as pd
import pytest

import statsmodels.datasets
from statsmodels.datasets.utils import Dataset

exclude = ["check_internet", "clear_data_home", "get_data_home",
           "get_rdataset", "tests", "utils", "webuse", "PytestTester",
           "test"]
datasets = []
for dataset_name in dir(statsmodels.datasets):
    if not dataset_name.startswith("_") and dataset_name not in exclude:
        datasets.append(dataset_name)


def test_all_datasets_exported():
    # Every directory with a data.py is a dataset that statsmodels.datasets
    # imports and lists in __all__
    root = Path(statsmodels.datasets.__file__).parent
    names = {path.parent.name for path in root.glob("*/data.py")}
    assert names == set(statsmodels.datasets.__all__) - set(exclude)


@pytest.mark.parametrize("dataset_name", datasets)
def test_dataset(dataset_name):
    dataset = importlib.import_module("statsmodels.datasets." + dataset_name)
    # Reading endog or exog of engel warns, they will be swapped after 0.18
    swapped = dataset_name == "engel"
    ds = dataset.load()
    assert isinstance(ds, Dataset)
    assert isinstance(ds.data, pd.DataFrame)
    with pytest.warns(FutureWarning) if swapped else nullcontext():
        if hasattr(ds, "exog"):
            assert isinstance(ds.exog, (pd.DataFrame, pd.Series))
        if hasattr(ds, "endog"):
            assert isinstance(ds.endog, (pd.DataFrame, pd.Series))

    ds = dataset.load_pandas()
    assert isinstance(ds, Dataset)
    assert isinstance(ds.data, pd.DataFrame)
    with pytest.warns(FutureWarning) if swapped else nullcontext():
        if hasattr(ds, "exog"):
            assert isinstance(ds.exog, (pd.DataFrame, pd.Series))
        if hasattr(ds, "endog"):
            assert isinstance(ds.endog, (pd.DataFrame, pd.Series))
