"""Danish Money Demand Data"""
import pandas as pd

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """This is public domain."""
TITLE = __doc__
SOURCE = """
Danish data used in S. Johansen and K. Juselius for estimating
a money demand function::

    [1] Johansen, S. and Juselius, K. (1990), Maximum Likelihood Estimation
        and Inference on Cointegration - with Applications to the Demand
        for Money, Oxford Bulletin of Economics and Statistics, 52, 2,
        169-210.
"""

DESCRSHORT = """Danish Money Demand Data"""

DESCRLONG = DESCRSHORT

NOTE = """::

    Number of Observations - 55 (quarterly, 1974Q1 - 1987Q3)

    Number of Variables - 5

    Variable name definitions::

        lrm - Log real money
        lry - Log real income
        lpy - Log prices
        ibo - Bond rate
        ide - Deposit rate
"""


def load_pandas():
    """
    Load the Danish money demand data and return a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``names`` attributes.

    Notes
    -----
    The Dataset instance does not contain endog and exog attributes.
    """
    data = _get_data()
    data.index.freq = "QS-JAN"
    return du.Dataset(data=data, names=list(data.columns))


def load():
    """
    Load the Danish money demand data and return a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``names`` attributes.

    Notes
    -----
    The Dataset instance does not contain endog and exog attributes.
    """
    return load_pandas()


def _get_data():
    data = du.load_csv(__file__, "data.csv")
    for i, val in enumerate(data.period):
        parts = val.split("Q")
        month = (int(parts[1]) - 1) * 3 + 1

        data.loc[data.index[i], "period"] = f"{parts[0]}-{month:02d}-01"
    data["period"] = pd.to_datetime(data.period)
    return data.set_index("period").astype(float)


# Constants of statsmodels 0.15, deprecated
_variable_names = ["lrm", "lry", "lpy", "ibo", "ide"]

# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "variable_names": (
            "statsmodels.datasets.danish_data.data:_variable_names",
            "Use the names attribute of the dataset that load_pandas returns instead.",
        ),
    },
)
