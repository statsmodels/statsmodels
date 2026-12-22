"""Smoking and lung cancer in eight cities in China"""
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """Intern. J. Epidemiol. (1992)"""
TITLE = __doc__
SOURCE = """
Transcribed from Z. Liu, Smoking and Lung Cancer Incidence in China,
Intern. J. Epidemiol., 21:197-201, (1992).
"""

DESCRSHORT = """Co-occurrence of lung cancer and smoking in 8 Chinese cities."""

DESCRLONG = """This is a series of 8 2x2 contingency tables showing the co-occurrence
of lung cancer and smoking in 8 Chinese cities.
"""

NOTE = """::

    Number of Observations - 8 (one 2x2 table for each city)
    Number of Variables - 5
    Variable name definitions::

        Location               - name of the city (the index of data)
        smoking_yes_cancer_yes - number of smokers with lung cancer
        smoking_yes_cancer_no  - number of smokers without lung cancer
        smoking_no_cancer_yes  - number of nonsmokers with lung cancer
        smoking_no_cancer_no   - number of nonsmokers without lung cancer

    The people with lung cancer are the cases and the people without lung
    cancer are the controls of the eight case-control studies.
"""


def load_pandas():
    """
    Load the China smoking/lung cancer data and return a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``title`` attributes.

    Notes
    -----
    The Dataset instance does not contain endog and exog attributes.
    """
    raw_data = du.load_csv(__file__, "china_smoking.csv")
    data = raw_data.set_index("Location")
    dset = du.Dataset(data=data, title="Smoking and lung cancer in Chinese regions")
    dset.raw_data = raw_data
    return dset


def load():
    """
    Load the China smoking/lung cancer data and return a Dataset class.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data`` and ``title`` attributes.

    Notes
    -----
    The Dataset instance does not contain endog and exog attributes.
    """
    return load_pandas()
