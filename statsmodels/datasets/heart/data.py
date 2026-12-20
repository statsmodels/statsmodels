"""Heart Transplant Data, Miller 1976"""
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """???"""

TITLE = """Transplant Survival Data"""

SOURCE = """Miller, R. (1976). Least squares regression with censored data. *Biometrika*, 63 (3). 449-464.

"""

DESCRSHORT = """Survival times after receiving a heart transplant"""

DESCRLONG = """This data contains the survival time after receiving a heart transplant, the age of the patient and whether or not the survival time was censored.
"""

NOTE = """::

    Number of Observations - 69

    Number of Variables - 3

    Variable name definitions::

        survival - Days after surgery until death or censoring
        censors  - 1 if the patient died (uncensored), 0 if censored
        age      - Age in years at the time of surgery
"""


def load():
    """
    Load the data and return a Dataset class instance.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name``, ``exog_name`` and ``censors`` attributes.

        .. versionchanged:: 0.16.0

           ``exog_name`` is "age", the name of ``exog``. It was
           ``["censors", "age"]``.
    """
    return load_pandas()


def load_pandas():
    """
    Load the data and return a Dataset class instance.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name``, ``exog_name`` and ``censors`` attributes.

        .. versionchanged:: 0.16.0

           ``exog_name`` is "age", the name of ``exog``. It was
           ``["censors", "age"]``.
    """
    data = _get_data()
    dataset = du.process_pandas(data, endog_idx=0, exog_idx=None)
    dataset.censors = dataset.exog.iloc[:, 0]
    dataset.exog = dataset.exog.iloc[:, 1]
    dataset.exog_name = dataset.exog.name
    return dataset


def _get_data():
    return du.load_csv(__file__, "heart.csv")
