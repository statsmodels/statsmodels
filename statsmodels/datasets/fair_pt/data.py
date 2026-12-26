"""Fair's Extramarital Affairs Data, Psychology Today survey"""
from statsmodels.datasets import utils as du

__docformat__ = "restructuredtext"

COPYRIGHT = """Included with permission of the author."""
TITLE = """Affairs dataset, Psychology Today survey"""
SOURCE = """
Fair, Ray. 1978. "A Theory of Extramarital Affairs," *Journal of Political
Economy*, February, 45-61.

The data is available at http://fairmodel.econ.yale.edu/rayfair/pdf/2011b.htm
"""

DESCRSHORT = """Extramarital affair data, Psychology Today survey."""

DESCRLONG = """Extramarital affairs of the 601 respondents of the 1969
Psychology Today survey that Fair (1978) used, with their sex, age, marriage,
religiousness, education and occupation. The number of affairs in the past
year is a count, so the data are an example for count data models. The
fair dataset holds the data of the Redbook survey of women in the same
article."""

# suggested notes
NOTE = """::

    Number of observations: 601
    Number of variables: 11
    Variable name definitions:

        identifier    : Identifier of the respondent
        constant      : 1 for every respondent
        sex           : 0 = female, 1 = male
        age           : Age in years, 17.5 = under 20, 22 = 20-24,
                        27 = 25-29, 32 = 30-34, 37 = 35-39, 42 = 40-44,
                        47 = 45-49, 52 = 50-54, 57 = 55 or over
        nmarried      : Number of years married, 0.125 = 3 months or less,
                        0.417 = 4-6 months, 0.75 = 6 months to 1 year,
                        1.5 = 1-2 years, 4 = 3-5 years, 7 = 6-8 years,
                        10 = 9-11 years, 15 = 12 or more years
        nchildren     : 1 = children in the marriage, 0 = no children
        religious     : How religious, 1 = anti, 2 = not at all,
                        3 = slightly, 4 = somewhat, 5 = very
        education     : Level of education, 9 = grade school, 12 = high
                        school graduate, 14 = some college, 16 = college
                        graduate, 17 = some graduate work, 18 = master's
                        degree, 20 = Ph.D., M.D. or other advanced degree
        occupation    : 1 - 7, the Hollingshead classification in reverse
                        order (7 is the highest)
        rate_marriage : Rating of the marriage, 1 = very unhappy,
                        2 = somewhat unhappy, 3 = average, 4 = happier
                        than average, 5 = very happy
        naffairs      : Number of affairs in the past year, 0 = none,
                        1 = once, 2 = twice, 3 = 3 times, 7 = 4-10 times,
                        12 = monthly, weekly or daily

    These are the PT data of fair/src/1978ADAT.asc, without its unused
    columns. The fair dataset holds the RB data of the same file.

.. versionadded:: 0.16.0
"""


def load():
    """
    Load the data and return a Dataset class instance.

    .. versionadded:: 0.16.0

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

    .. versionadded:: 0.16.0

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``, ``exog``,
        ``endog_name`` and ``exog_name`` attributes.
    """
    data = _get_data()
    return du.process_pandas(
        data, endog_idx=10, exog_idx=[2, 3, 4, 5, 6, 7, 8, 9]
    )


def _get_data():
    return du.load_csv(__file__, "fair_pt.csv", convert_float=True)
