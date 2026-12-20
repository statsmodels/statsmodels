"""Yearly sunspots data 1700-2008"""
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """This data is public domain."""
TITLE = __doc__
SOURCE = """
http://www.ngdc.noaa.gov/stp/solar/solarda3.html

The original dataset contains yearly data on sunspot activity in the file
./src/sunspots_yearly.dat.  There is also monthly data in sunspots_monthly.dat.
"""

DESCRSHORT = """Yearly (1700-2008) data on sunspots from the National
Geophysical Data Center."""

DESCRLONG = DESCRSHORT

NOTE = """::

    Number of Observations - 309 (Annual 1700 - 2008)
    Number of Variables - 2
    Variable name definitions::

        YEAR        - The year
        SUNACTIVITY - Number of sunspots for each year

    endog is SUNACTIVITY with YEAR as its index.
"""


def load_pandas():
    """
    Load the yearly sunspot data and returns a data class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog`` and ``endog_name``
        attributes.

    Notes
    -----
    endog is the SUNACTIVITY column of data with YEAR as its index. There
    is no exog attribute defined.
    """
    data = _get_data()
    # TODO: time series
    endog = data.set_index("YEAR")["SUNACTIVITY"]
    dataset = du.Dataset(data=data, names=list(data.columns),
                         endog=endog, endog_name="SUNACTIVITY")
    return dataset


def load():
    """
    Load the yearly sunspot data and returns a data class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog`` and ``endog_name``
        attributes.

    Notes
    -----
    endog is the SUNACTIVITY column of data with YEAR as its index. There
    is no exog attribute defined.
    """
    return load_pandas()


def _get_data():
    return du.load_csv(__file__, "sunspots.csv").astype(float)
