"""(West) German interest and inflation rate 1972-1998"""
from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """..."""  # TODO
TITLE = __doc__
SOURCE = """
http://www.jmulti.de/download/datasets/e6.dat
"""

DESCRSHORT = """(West) German interest and inflation rate 1972Q2 - 1998Q4"""

DESCRLONG = """West German (until 1990) / German (afterwards) interest and
inflation rate 1972Q2 - 1998Q4
"""


NOTE = """::

    Number of Observations - 107

    Number of Variables - 4

    Variable name definitions::

        year      - 1972q2 - 1998q4
        quarter   - 1-4
        Dp        - Delta log gdp deflator
        R         - nominal long term interest rate
"""


def load():
    """
    Load the West German interest/inflation data and return a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``names`` attributes.

        .. versionchanged:: 0.16.0

           ``names`` is a list of str, as for the other datasets. It was a
           pandas Index.

    Notes
    -----
    The interest_inflation Dataset instance does not contain endog and exog
    attributes.
    """
    return load_pandas()


def load_pandas():
    """
    Load the West German interest/inflation data and return a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``names`` attributes.

        .. versionchanged:: 0.16.0

           ``names`` is a list of str, as for the other datasets. It was a
           pandas Index.

    Notes
    -----
    The interest_inflation Dataset instance does not contain endog and exog
    attributes.
    """
    data = _get_data()
    names = list(data.columns)
    dataset = du.Dataset(data=data, names=names)
    return dataset


def _get_data():
    return du.load_csv(__file__, "E6.csv", convert_float=True)


def __str__():
    return "e6"


# Constants of statsmodels 0.15, deprecated
_variable_names = ["Dp", "R"]
# 1 for a first observation in the second quarter, 0 for the first
_first_season = 1

# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "first_season": (
            "statsmodels.datasets.interest_inflation.data:_first_season",
            "Use 1, the second quarter in which the data start, instead.",
        ),
        "variable_names": (
            "statsmodels.datasets.interest_inflation.data:_variable_names",
            'Use ["Dp", "R"] instead.',
        ),
    },
)
