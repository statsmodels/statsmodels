"""Euro area 18 - Total Turnover Index, Manufacture of electrical equipment"""
from pathlib import Path

import pandas as pd

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """This is public domain."""
TITLE = __doc__
SOURCE = """
Data are from the Statistical Office of the European Commission (Eurostat)
"""

DESCRSHORT = """EU Manufacture of electrical equipment"""

DESCRLONG = DESCRSHORT

NOTE = """::

    Number of Observations - 257 (monthly, January 1995 - May 2016)

    Number of Variables - 2

    Variable name definitions::

        date      - Date in format MMM-1-YYYY (the index of data)

        STS.M.I7.W.TOVT.NS0016.4.000   - Euro area 18 (fixed composition) -
            Total Turnover Index, NACE 26-27; Treatment and coating of metals;
            machining; Manufacture of electrical equipment - NACE Rev2;
            Eurostat; Working day adjusted, not seasonally adjusted
"""


def load_pandas():
    """
    Load the EU Electrical Equipment manufacturing data into a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``names`` attributes.

    Notes
    -----
    The Dataset instance does not contain endog and exog attributes.
    """
    data = _get_data()
    return du.Dataset(data=data, names=list(data.columns))


def load():
    """
    Load the EU Electrical Equipment manufacturing data into a Dataset class.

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
    curr_dir = Path(__file__).resolve().parent
    data = pd.read_csv(curr_dir / "elec_equip.csv")
    data.index = pd.to_datetime(data.pop("DATE"))
    return data


# Constants of statsmodels 0.15, deprecated
_variable_names = ["elec_equip"]

# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "variable_names": (
            "statsmodels.datasets.elec_equip.data:_variable_names",
            'Use ["elec_equip"] instead.',
        ),
    },
)
