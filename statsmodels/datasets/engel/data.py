"""Engel (1857) food expenditure data"""
import warnings

from statsmodels.datasets import utils as du
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

__docformat__ = "restructuredtext"

COPYRIGHT = """This is public domain."""
TITLE = """Engel (1857) food expenditure data"""
SOURCE = """
This dataset was used in Koenker and Bassett (1982) and distributed alongside
the ``quantreg`` package for R.

Koenker, R. and Bassett, G (1982) Robust Tests of Heteroscedasticity based on
Regression Quantiles; Econometrica 50, 43-61.

Roger Koenker (2012). quantreg: Quantile Regression. R package version 4.94.
http://CRAN.R-project.org/package=quantreg
"""

DESCRSHORT = """Engel food expenditure data."""

DESCRLONG = """Data on income and food expenditure for 235 working class households in 1857 Belgium."""

# suggested notes
NOTE = """::

    Number of observations: 235
    Number of variables: 2
    Variable name definitions:
        income - annual household income (Belgian francs)
        foodexp - annual household food expenditure (Belgian francs)

.. deprecated:: 0.16.0

   ``endog`` is income and ``exog`` is foodexp, the reverse of the Engel
   curve. Reading them warns. After statsmodels 0.18 is released, ``endog``
   will be foodexp and ``exog`` income. Use ``data["foodexp"]`` and
   ``data[["income"]]`` to get them now.
"""

_SWAP_MESSAGE = (
    "The endog of the engel dataset is income and its exog is foodexp. After "
    "statsmodels 0.18 is released, endog will be foodexp and exog income, "
    "the Engel curve of food expenditure on income, and endog_name and "
    'exog_name will change to match. Use dataset.data["foodexp"] and '
    'dataset.data[["income"]] to get them now.'
)
_SWAPPED = frozenset({"endog", "exog", "endog_name", "exog_name"})


class _EngelDataset(du.Dataset):
    # Warns when endog, exog, endog_name or exog_name is read, as an
    # attribute or a key, since they will be swapped

    def __getattribute__(self, name):
        if name in _SWAPPED:
            warnings.warn(
                _SWAP_MESSAGE,
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return super().__getattribute__(name)

    def __getitem__(self, key):
        if key in _SWAPPED:
            warnings.warn(
                _SWAP_MESSAGE,
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return super().__getitem__(key)


def load():
    """
    Load the data and return a Dataset class instance.

    .. deprecated:: 0.16.0

       ``endog`` is income and ``exog`` is foodexp, the reverse of the Engel
       curve. Reading ``endog``, ``exog``, ``endog_name`` or ``exog_name``
       warns. After statsmodels 0.18 is released, ``endog`` will be foodexp
       and ``exog`` income. Use ``data["foodexp"]`` and ``data[["income"]]``
       to get them now.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name`` and ``exog_name`` attributes.
    """
    return load_pandas()


def load_pandas():
    """
    Load the data and return a Dataset class instance.

    .. deprecated:: 0.16.0

       ``endog`` is income and ``exog`` is foodexp, the reverse of the Engel
       curve. Reading ``endog``, ``exog``, ``endog_name`` or ``exog_name``
       warns. After statsmodels 0.18 is released, ``endog`` will be foodexp
       and ``exog`` income. Use ``data["foodexp"]`` and ``data[["income"]]``
       to get them now.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name`` and ``exog_name`` attributes.
    """
    data = _get_data()
    dataset = du.process_pandas(data, endog_idx=0, exog_idx=None)
    return _EngelDataset(**dataset)


def _get_data():
    return du.load_csv(__file__, "engel.csv")
