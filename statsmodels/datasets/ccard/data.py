"""Bill Greene's credit scoring data"""
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """Used with express permission of the original author, who
retains all rights."""
TITLE = __doc__
SOURCE = """
William Greene's *Econometric Analysis*

More information can be found at the web site of the text:
http://pages.stern.nyu.edu/~wgreene/Text/econometricanalysis.htm
"""

DESCRSHORT = """William Greene's credit scoring data"""

DESCRLONG = """More information on this data can be found on the
homepage for Greene's *Econometric Analysis*. See source.
"""

NOTE = """::

    Number of observations - 72
    Number of variables - 5
    Variable name definitions::

        AVGEXP   - Average monthly credit card expenditure
        AGE      - Age in years plus twelfths of a year
        INCOME   - Income divided by 10,000
        INCOMESQ - INCOME squared
        OWNRENT  - 1 if the individual owns their home, 0 if they rent

    The 72 observations are the applicants whose application was accepted
    and who have a positive expenditure, out of the 100 applicants in the
    source data. See Source for more information on the variables.
"""


def load_pandas():
    """
    Load the credit card data and returns a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name`` and ``exog_name`` attributes.
    """
    data = _get_data()
    return du.process_pandas(data, endog_idx=0)


def load():
    """
    Load the credit card data and returns a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name`` and ``exog_name`` attributes.
    """
    return load_pandas()


def _get_data():
    return du.load_csv(__file__, "ccard.csv", convert_float=True)
