"""
Inter Rater Agreement

Created on Thu Dec 06 22:57:56 2012
Author: Josef Perktold
License: BSD-3

Notes
-----
Contains fleiss_kappa, cohens_kappa, krippendorff_alpha and
krippendorff_alpha_bootstrap.

aggregate_raters:
    helper function to get data into fleiss_kappa format
to_table:
    helper function to create contingency table, can be used for cohens_kappa

TODO:
standard errors and hypothesis tests for fleiss_kappa
other statistics and tests,
   SAS has more
inconsistent internal naming, changed variable names as I added more
   functionality
convenience functions to create required data format from raw data
   DONE

References
----------
Wikipedia: kappa's initially based on these two pages
    https://en.wikipedia.org/wiki/Fleiss%27_kappa
    https://en.wikipedia.org/wiki/Cohen's_kappa
SAS-Manual : formulas for cohens_kappa, especially variances
"""

from dataclasses import dataclass
from typing import ClassVar
import warnings

import numpy as np
from scipy import stats  # get rid of this? need only norm.sf

from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class ResultsBunch(dict):

    template = "%r"

    def __init__(self, **kwds):
        dict.__init__(self, kwds)
        self.__dict__ = self
        self._initialize()

    def _initialize(self):
        pass

    def __str__(self):
        return self.template % self


@dataclass(frozen=True, slots=True)
class FleissKappaResults:
    """Results for Fleiss' kappa test of kappa = 0.

    .. versionadded:: 0.16.0

    Attributes
    ----------
    statistic : float
        Fleiss' kappa.
    std_error_null : float
        Large sample standard error under the null hypothesis kappa = 0.
        This is not the general standard error and should not be used to
        form a confidence interval for kappa.
    var_null : float
        Large sample variance under the null hypothesis kappa = 0.
    zvalue : float
        Signed z statistic, ``statistic / std_error_null``.
    pvalue_two_sided : float
        Two sided p value for kappa = 0, from the standard normal
        tail of ``zvalue`` (large sample approximation of Fleiss,
        Nee and Landis, 1979).
    pvalue_one_sided : float
        One sided p value for kappa > 0, the upper tail
        ``P(Z >= zvalue)`` under the null. It is above 0.5 when
        kappa is negative.
    n_subjects : int
        Number of subjects.
    n_raters : int
        Number of ratings per subject.
    method : str
        Method used, currently ``"fleiss"``.
    """

    statistic: float
    std_error_null: float
    var_null: float
    zvalue: float
    pvalue_two_sided: float
    pvalue_one_sided: float
    n_subjects: int
    n_raters: int
    method: str = "fleiss"

    @property
    def kappa(self):
        """Fleiss' kappa, alias for ``statistic``."""
        return self.statistic


def _int_ifclose(x, dec=1, width=4):
    """
    Create a result string for an int or float

    Only dec=1 and width=4 is implemented.

    Parameters
    ----------
    x : int or float
        Value to format.
    dec : int, optional
        Number of decimals to print if x is not an integer.
    width : int, optional
        Width of string.

    Returns
    -------
    xint : int or float
        x is converted to int if it is within 1e-14 of an integer.
    x_string : str
        x formatted as string, either '%4d' or '%4.1f'.
    """
    xint = round(x)
    if np.max(np.abs(xint - x)) < 1e-14:
        return xint, f"{xint:4d}"
    else:
        return x, f"{x:4.1f}"


def aggregate_raters(data, n_cat=None):
    """
    Convert raw data with shape (subject, rater) to (subject, cat_counts)

    Brings data into correct format for fleiss_kappa.

    bincount will raise exception if data cannot be converted to integer.

    Parameters
    ----------
    data : array_like, 2-Dim
        Data containing category assignment with subjects in rows and raters
        in columns.

        .. deprecated:: 0.16.0

           ``nan`` in `data` gives a FutureWarning and will raise a ValueError
           after statsmodels 0.18 is released, see Notes.

        .. versionchanged:: 0.16.0

           An object array with ``nan`` raises a ValueError if a rating would
           be split into several categories, as with NumPy 2.0.
    n_cat : None or int, optional
        If None, then the data is converted to integer categories,
        0,1,2,...,n_cat-1. Because of the relabeling only category levels
        with non-zero counts are included.
        If this is an integer, then the category levels in the data are
        already assumed to be in integers, 0,1,2,...,n_cat-1. In this case,
        the returned array may contain columns with zero count, if no
        subject has been categorized with this level.

    Returns
    -------
    arr : ndarray, (n_rows, n_cat)
        Contains counts of raters that assigned a category level to
        individuals. Subjects are in rows, category levels in columns.
    categories : ndarray, (n_category_levels,)
        Contains the category levels.

    Notes
    -----
    Do not use ``nan`` for a missing rating. It is not left out: it is counted
    as a rating category of its own, so that agreement statistics, such as
    :func:`fleiss_kappa`, treat a missing rating as a rating. To leave missing
    ratings out, replace ``nan`` by a value that is not a rating and drop the
    column of that category, see Examples. :func:`krippendorff_alpha` takes
    the ratings themselves and leaves ``nan`` out.

    Examples
    --------
    The second subject was not rated by the second rater. Code the missing
    rating as -1 and drop the column of that code:

    >>> import numpy as np
    >>> from statsmodels.stats.inter_rater import aggregate_raters
    >>> ratings = np.array([[1, 2, 2], [2, np.nan, 2]])
    >>> ratings = np.where(np.isnan(ratings), -1, ratings)
    >>> table, categories = aggregate_raters(ratings)
    >>> table[:, categories != -1]
    array([[1, 2],
           [0, 2]])
    """
    data = array_like(data, "data", dtype=None)
    n_rows = data.shape[0]
    if n_cat is None:
        # I could add int conversion (reverse_index) to np.unique
        cat_uni, cat_int = np.unique(data.ravel(), return_inverse=True)
        # also finds nan in object arrays
        is_nan = [isinstance(c, (float, np.floating)) and np.isnan(c) for c in cat_uni]
        if any(is_nan):
            ratings = [c for c, nan in zip(cat_uni, is_nan, strict=True) if not nan]
            # np.unique cannot sort an object array with nan in all NumPy versions
            if len(set(ratings)) < len(ratings):
                raise ValueError(
                    "data is an object array with nan, and a rating was split "
                    "into several categories, so that the table would be wrong. "
                    "Convert data to a float array, or replace nan by a value "
                    "that is not a rating."
                )
            warnings.warn(
                "nan in data is deprecated and will raise a ValueError after "
                "statsmodels 0.18 is released. nan is counted as a rating "
                "category of its own, so that agreement statistics, such as "
                "fleiss_kappa, treat a missing rating as a rating. To leave "
                "missing ratings out, replace nan by a value that is not a "
                "rating, for example -1, and drop the column of that category "
                "from the returned table.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        n_cat = len(cat_uni)
        data_ = cat_int.reshape(data.shape)
    else:
        cat_uni = np.arange(n_cat)  # for return only, assumed cat levels
        data_ = data

    tt = np.zeros((n_rows, n_cat), int)
    for idx, row in enumerate(data_):
        ro = np.bincount(row)
        tt[idx, :len(ro)] = ro

    return tt, cat_uni


def to_table(data, bins=None):
    """
    Convert raw data with shape (subject, rater) to (rater1, rater2)

    Brings data into correct format for cohens_kappa.

    Parameters
    ----------
    data : array_like, 2-Dim
        Data containing category assignment with subjects in rows and raters
        in columns.

        .. deprecated:: 0.16.0

           ``nan`` in `data` with ``bins=None`` gives a FutureWarning and will
           raise a ValueError after statsmodels 0.18 is released, see Notes.

        .. versionchanged:: 0.16.0

           An object array with ``nan`` raises a ValueError if a rating would
           be split into several categories.
    bins : None, int, array_like or sequence of array_like, optional
        If None, then the data is converted to integer categories,
        0,1,2,...,n_cat-1. Because of the relabeling only category levels
        with non-zero counts are included.
        If this is an integer, then the category levels in the data are
        already assumed to be in integers, 0,1,2,...,n_cat-1. In this case,
        the returned array may contain columns with zero count, if no
        subject has been categorized with this level.
        If bins are a 1-D array_like, then the same bin edges are used for
        every rater. A sequence with one array_like of bin edges per rater
        can be used to specify different edges. The bins are directly used
        by ``numpy.histogramdd``. This is useful if we want to merge
        categories.

        .. versionchanged:: 0.16.0
           A sequence with one array_like of bin edges per rater raised an
           error before.

    Returns
    -------
    arr : ndarray, (n_cat, n_cat)
        Contingency table that contains counts of category level with rater1
        in rows and rater2 in columns.
    bins : ndarray or sequence of array_like
        The bin edges used to construct the contingency table. For a single
        shared set of edges, this is the object passed by the user.

    Notes
    -----
    Delete rows with missing values. With ``bins=None``, ``nan`` is not left
    out: it is counted as a category of its own, so that agreement statistics,
    such as :func:`cohens_kappa`, treat a missing rating as a rating.

    This works also for more than two raters. In that case the dimension of
    the resulting contingency table is the same as the number of raters
    instead of 2-dimensional.
    """

    data = array_like(data, "data", dtype=None, shape=(None, None))
    n_rows, n_cols = data.shape
    if bins is None:
        # I could add int conversion (reverse_index) to np.unique
        cat_uni, cat_int = np.unique(data.ravel(), return_inverse=True)
        # also finds nan in object arrays
        is_nan = [isinstance(c, (float, np.floating)) and np.isnan(c) for c in cat_uni]
        if any(is_nan):
            ratings = [c for c, nan in zip(cat_uni, is_nan, strict=True) if not nan]
            # np.unique cannot sort an object array with nan
            if len(set(ratings)) < len(ratings):
                raise ValueError(
                    "data is an object array with nan, and a rating was split "
                    "into several categories, so that the table would be wrong. "
                    "Delete the rows with missing ratings."
                )
            warnings.warn(
                "nan in data is deprecated and will raise a ValueError after "
                "statsmodels 0.18 is released. nan is counted as a rating "
                "category of its own, so that agreement statistics, such as "
                "cohens_kappa, treat a missing rating as a rating. Delete the "
                "rows with missing ratings.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        n_cat = len(cat_uni)
        data_ = cat_int.reshape(data.shape)
        bins_ = np.arange(n_cat+1) - 0.5
        bins_hist = (bins_,) * n_cols
        # alternative implementation with double loop
        # tt = np.asarray([[(x == [i,j]).all(1).sum() for j in cat_uni]
        #                 for i in cat_uni] )
        # other altervative: unique rows and bincount
    elif np.isscalar(bins):
        bins_ = np.arange(bins+1) - 0.5
        bins_hist = (bins_,) * n_cols
        data_ = data
    else:
        bins_ = bins
        data_ = data
        first_bin = bins.iloc[0] if hasattr(bins, "iloc") else bins[0]
        if np.ndim(first_bin) == 0:
            bins_hist = (bins,) * n_cols
        else:
            bins_hist = bins

    tt = np.histogramdd(data_, bins_hist)

    return tt[0], bins_


def _fleiss_standard_error_null(p_cat, n_subjects, n_raters):
    """Large sample SE of Fleiss' kappa under kappa = 0.

    Fleiss, Nee and Landis (1979): with category proportions
    ``p_j``, ``q = sum(p_j (1 - p_j))`` and ``N`` subjects each
    rated by ``n`` raters, the null variance is
    ``2 (q**2 - sum(p_j (1 - p_j) (1 - 2 p_j))) /
    (q**2 N n (n - 1))``.
    """
    p_complement = 1 - p_cat
    q = p_cat.dot(p_complement)
    if q <= 0:
        raise ValueError(
            "null standard error is undefined when all ratings are in "
            "one category"
        )
    term = q**2 - np.sum(p_cat * p_complement * (p_complement - p_cat))
    if term <= 0:
        raise ValueError("null standard error is undefined for this table")
    return np.sqrt(2 * term) / (
        q * np.sqrt(n_subjects * n_raters * (n_raters - 1))
    )


@_returns_python_scalars
def fleiss_kappa(table, method="fleiss", return_results=False):
    r"""
    Fleiss' and Randolph's kappa multi-rater agreement measure

    Parameters
    ----------
    table : array_like, 2-D
        Assumes subjects in rows, and categories in columns. Each element is
        the number of raters that assigned the subject to the category.
        Convert raw data into this format by using
        :func:`statsmodels.stats.inter_rater.aggregate_raters`. The subjects
        can have different numbers of ratings, each of them at least two,
        see Notes.

        .. versionchanged:: 0.16.0

           A table with no subject or no rating raises a ValueError. The
           subjects can have different numbers of ratings. Before, this
           raised an error.
    method : str, optional
        Method 'fleiss' returns Fleiss' kappa which uses the sample margin
        to define the chance outcome.
        Method 'randolph' or 'uniform' returns Randolph's (2005) multirater
        kappa which assumes a uniform distribution of the categories to
        define the chance outcome.
        The value is case-insensitive. An unknown value raises a
        ValueError and a value that is not a string raises a TypeError.

        .. versionchanged:: 0.16.0

           The value is case-insensitive, and an unknown value or a value
           that is not a string raises a ValueError or a TypeError. Before,
           these failed with UnboundLocalError or AttributeError.

        .. deprecated:: 0.16.0

           Any value that starts with 'rand' or 'unif' is currently
           accepted as 'randolph' or 'uniform'. It still is, with a
           ``FutureWarning``, and will raise a ValueError after statsmodels
           0.18 is released. Use the full name 'randolph' or 'uniform'.

    return_results : bool, optional
        If False (the default), return only the kappa statistic as a
        float, as before. If True, return a :class:`FleissKappaResults`
        with the large sample
        standard error, z statistic, and p values for testing kappa = 0.
        Only supported for ``method="fleiss"``. Every subject must have
        the same number of ratings. The standard error is under
        the null hypothesis, not the general standard error, so it should
        not be used to form a confidence interval. The one-sided p value
        is for kappa > 0, the upper tail ``P(Z >= zvalue)``.

        .. versionadded:: 0.16.0

    Returns
    -------
    kappa : float or FleissKappaResults
        Fleiss's or Randolph's kappa statistic for inter rater agreement,
        or a results object if ``return_results`` is True.

    Raises
    ------
    ValueError
        If the table is not 2-d, if it has no subject or no rating, or if
        the method is not known. If the subjects do not all have the same
        number of ratings, also if a subject has fewer than two ratings or
        if ``return_results`` is True.
    TypeError
        If the method is not a string.

    See Also
    --------
    FleissKappaResults
    cohens_kappa

    Notes
    -----
    Variance and hypothesis tests are only available for Fleiss kappa
    with ``return_results=True``.

    Let subject i have :math:`n_i` ratings, :math:`n_{ij}` of them in
    category j. The observed agreement is the mean over subjects of the
    proportion of agreeing pairs of ratings,
    :math:`\sum_j n_{ij} (n_{ij} - 1) / (n_i (n_i - 1))`. The proportion
    :math:`p_j` of category j, which defines the chance agreement of Fleiss'
    kappa, is the mean over subjects of :math:`n_{ij} / n_i`, so that every
    subject has the same weight, whatever its number of ratings (Gwet 2014).
    If all subjects have the same number of ratings, this is the proportion
    of all ratings that are in category j.

    A subject with a single rating raises a ValueError if the numbers of
    ratings differ; remove such rows first. The function
    ``irrCAC::fleiss.kappa.raw`` in R keeps these subjects and uses them for
    the chance agreement only, so that its result differs from the one of the
    table without them.

    :func:`aggregate_raters` counts a missing rating that is coded as ``nan``
    as a category of its own. Drop the column of that category to treat the
    rating as missing, see Examples.

    Interrater agreement measures like Fleiss's kappa measure agreement
    relative to chance agreement. Different authors have proposed ways of
    defining these chance agreements. Fleiss' is based on the marginal
    sample distribution of categories, while Randolph uses a uniform
    distribution of categories as benchmark. Warrens (2010) showed that
    Randolph's kappa is always larger or equal to Fleiss' kappa. Under some
    commonly observed condition, Fleiss' and Randolph's kappa provide lower
    and upper bounds for two similar kappa_like measures by Light (1971) and
    Hubert (1977).

    References
    ----------
    Wikipedia https://en.wikipedia.org/wiki/Fleiss%27_kappa

    Gwet, Kilem L. 2014. Handbook of Inter-Rater Reliability. 4th ed.
    Advanced Analytics.

    Fleiss, Joseph L. 1971. "Measuring Nominal Scale Agreement among Many
    Raters." Psychological Bulletin 76 (5): 378-82.
    https://doi.org/10.1037/h0031619.

    Fleiss, Joseph L., John C. Nee, and J. Richard Landis. 1979.
    "Large Sample Variance of Kappa in the Case of Different Sets of
    Raters." Psychological Bulletin 86 (5): 974-77.
    https://doi.org/10.1037/0033-2909.86.5.974

    Randolph, Justus J. 2005 "Free-Marginal Multirater Kappa (multirater
    K [free]): An Alternative to Fleiss' Fixed-Marginal Multirater Kappa."
    Presented at the Joensuu Learning and Instruction Symposium, vol. 2005
    https://eric.ed.gov/?id=ED490661

    Warrens, Matthijs J. 2010. "Inequalities between Multi-Rater Kappas."
    Advances in Data Analysis and Classification 4 (4): 271-86.
    https://doi.org/10.1007/s11634-010-0073-4.

    Examples
    --------
    Four raters, some of which did not rate every subject:

    >>> import numpy as np
    >>> from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
    >>> nan = np.nan
    >>> ratings = [[1, 1, 1, 1], [1, 2, 2, nan], [2, 2, 2, 2],
    ...            [1, 1, nan, nan], [2, 1, 1, 1]]
    >>> table, categories = aggregate_raters(ratings)
    >>> counts = table[:, ~np.isnan(categories)]
    >>> round(fleiss_kappa(counts), 4)
    0.5065
    """

    method = string_like(method, "method")
    table = array_like(table, "table", dtype=np.floating, mindim=0)
    if table.ndim != 2:
        # without the 2-d check a 1-d table crashed with a bare
        # "not enough values to unpack" from the shape assignment
        raise ValueError(
            f"table must be a 2-d array of subjects by categories, got a "
            f"{table.ndim}-d array"
        )
    n_sub, n_cat = table.shape
    if return_results and method != "fleiss":
        raise ValueError(
            "return_results is only supported for method='fleiss', "
            f"got method={method!r}"
        )
    if n_sub < 1:
        raise ValueError("table must contain at least one subject")
    n_total = table.sum()
    if n_total <= 0:
        raise ValueError("table must contain at least one rating")
    n_rater = table.sum(1)
    n_rat = n_rater.max()
    if np.any(n_rater != n_rat):
        if return_results:
            raise ValueError(
                "every subject (row of table) must have the same number of "
                "ratings if return_results is True, got between "
                f"{n_rater.min():g} and {n_rat:g}"
            )
        # also raises for nan counts
        if not np.all(n_rater >= 2):
            raise ValueError(
                "every subject (row of table) must have the same number of "
                "ratings, or at least two ratings, got between "
                f"{n_rater.min():g} and {n_rat:g}"
            )
        # every subject has the same weight, whatever its number of ratings
        p_cat = (table / n_rater[:, None]).mean(0)
        n_rat = n_rater
    else:
        # marginal frequency  of categories
        p_cat = table.sum(0) / n_total

    # method is "fleiss" here when return_results is True (checked
    # above), n_sub >= 1 (checked above), and the one category case is
    # raised by _fleiss_standard_error_null via q <= 0.
    if return_results and n_rat < 2:
        raise ValueError(
            "null standard error requires at least two ratings per subject"
        )

    table2 = table * table
    p_rat = (table2.sum(1) - n_rat) / (n_rat * (n_rat - 1.))
    p_mean = p_rat.mean()

    if method == "fleiss":
        p_mean_exp = (p_cat*p_cat).sum()
    elif method in ("randolph", "uniform"):
        p_mean_exp = 1 / n_cat
    elif method.startswith(("rand", "unif")):
        # matching on the first 4 letters is deprecated, only the full name
        # will be accepted
        full_name = "randolph" if method.startswith("rand") else "uniform"
        warnings.warn(
            f"method={method!r} is accepted as method={full_name!r} because "
            "it starts with the same 4 letters. Matching on the first 4 "
            "letters is deprecated and will raise a ValueError after "
            f"statsmodels 0.18 is released. Use method={full_name!r}.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        p_mean_exp = 1 / n_cat
    else:
        # without this an unknown method failed with UnboundLocalError
        raise ValueError(
            f"method must be 'fleiss', 'randolph' or 'uniform', got {method!r}"
        )

    if return_results:
        std_error_null = _fleiss_standard_error_null(
            p_cat, n_sub, int(n_rat)
        )
    kappa = (p_mean - p_mean_exp) / (1 - p_mean_exp)
    if not return_results:
        return kappa
    zvalue = kappa / std_error_null
    return FleissKappaResults(
        statistic=float(kappa),
        std_error_null=float(std_error_null),
        var_null=float(std_error_null**2),
        zvalue=float(zvalue),
        pvalue_two_sided=float(2 * stats.norm.sf(abs(zvalue))),
        pvalue_one_sided=float(stats.norm.sf(zvalue)),
        n_subjects=int(n_sub),
        n_raters=int(n_rat),
    )


def _krippendorff_prepare(data, level):
    """
    Validate the ratings and count them by subject and value.

    Returns ``(counts, n_ratings, values)`` for the subjects with at least
    two ratings, or None if alpha is undefined because there are no such
    subjects or their ratings take a single value.
    """
    data = array_like(data, "data", maxdim=2)
    if data.ndim != 2:
        raise ValueError(
            f"data must be a 2-d array of subjects by raters, got a {data.ndim}-d array"
        )
    if np.isinf(data).any():
        raise ValueError("data must not contain inf; code missing ratings as nan")
    if level == "ratio" and (data < 0).any():
        raise ValueError("ratings must be nonnegative for level='ratio'")

    observed = ~np.isnan(data)
    n_ratings = observed.sum(1)
    # a subject with fewer than two ratings has no pair of ratings to compare
    pairable = n_ratings >= 2
    data = data[pairable]
    observed = observed[pairable]
    n_ratings = n_ratings[pairable]
    if data.shape[0] == 0:
        return None

    values, codes = np.unique(data[observed], return_inverse=True)
    if len(values) < 2:
        return None
    # counts[u, c]: number of ratings of subject u equal to values[c]
    counts = np.zeros((data.shape[0], len(values)))
    np.add.at(counts, (np.nonzero(observed)[0], codes), 1)
    return counts, n_ratings, values


def _krippendorff_from_counts(counts, n_ratings, values, level, freq=None):
    """
    Krippendorff's alpha from the counts of ``_krippendorff_prepare``.

    ``freq`` gives the number of times each subject is used, as in a
    bootstrap sample of the subjects. The default uses each subject once.
    """
    # coincidence matrix: sum over subjects of
    # (n_uc * n_uk - [c == k] * n_uc) / (m_u - 1)
    weights = counts / (n_ratings - 1)[:, None]
    if freq is not None:
        weights = weights * freq[:, None]
    coincidence = counts.T @ weights - np.diag(weights.sum(0))
    n_c = coincidence.sum(1)
    n = n_c.sum()

    if level == "nominal":
        delta2 = 1.0 - np.eye(len(values))
    elif level == "ordinal":
        # with midpoints cumsum(n)_c - n_c / 2, the difference of two
        # midpoints is sum_{g=c}^{k} n_g - (n_c + n_k) / 2
        midpoint = np.cumsum(n_c) - n_c / 2
        delta2 = np.subtract.outer(midpoint, midpoint) ** 2
    elif level == "interval":
        delta2 = np.subtract.outer(values, values) ** 2
    else:
        diff = np.subtract.outer(values, values)
        total = np.add.outer(values, values)
        # c + k is 0 only for c = k = 0, where the difference is 0
        ratio = np.divide(diff, total, out=np.zeros_like(diff), where=total > 0)
        delta2 = ratio**2

    d_observed = (coincidence * delta2).sum()
    d_expected = (np.outer(n_c, n_c) * delta2).sum()
    if d_expected == 0:
        # a bootstrap sample can contain a single value
        return np.nan
    return float(1.0 - (n - 1) * d_observed / d_expected)


def krippendorff_alpha(data, level="nominal"):
    r"""
    Compute Krippendorff's alpha reliability coefficient.

    Agreement among any number of raters, for nominal, ordinal, interval or
    ratio data, with any number of missing ratings.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    data : array_like
        Numeric ratings in a 2-D array with subjects in rows and raters in
        columns, the layout used by
        :func:`statsmodels.stats.inter_rater.aggregate_raters`. Missing
        ratings are coded as ``nan``. Nominal categories can be any numeric
        codes. See examples.
    level : {"nominal", "ordinal", "interval", "ratio"}, optional
        Level of measurement of the ratings. It defines the squared difference
        :math:`\delta^2_{ck}` between two ratings :math:`c` and :math:`k`.
        The default is "nominal".

        - "nominal": 0 if :math:`c = k` and 1 otherwise.
        - "ordinal": :math:`(\sum_{g=c}^{k} n_g - (n_c + n_k) / 2)^2`, which
          depends on how often the ratings between :math:`c` and :math:`k`
          are used, not on their numeric distance.
        - "interval": :math:`(c - k)^2`.
        - "ratio": :math:`((c - k) / (c + k))^2`. The ratings must be
          nonnegative.

    Returns
    -------
    float
        Krippendorff's alpha. It is 1 for perfect agreement and 0 for
        agreement at the level of chance. It is ``nan`` if no subject has two
        or more ratings, or if all those ratings are equal, because alpha is
        0 / 0 then.

    See Also
    --------
    fleiss_kappa : Fleiss' kappa for nominal ratings, from their counts.
    cohens_kappa : Cohen's kappa for two raters.

    Notes
    -----
    Only subjects with at least two ratings are used. Following Krippendorff
    (2011), the ratings within each subject :math:`u` with :math:`m_u`
    ratings are tabulated in the coincidence matrix :math:`o_{ck}`: each of
    the :math:`m_u (m_u - 1)` ordered pairs of ratings adds
    :math:`1 / (m_u - 1)` to the cell of its two values. With the margins
    :math:`n_c = \sum_k o_{ck}` and :math:`n = \sum_c n_c`,

    .. math::

       \alpha = 1 - (n - 1)
       \frac{\sum_c \sum_k o_{ck} \delta^2_{ck}}
       {\sum_c \sum_k n_c n_k \delta^2_{ck}}

    For nominal data without missing ratings, alpha is a function of
    Fleiss' kappa, :math:`\alpha = 1 - (1 - \kappa) (n - 1) / n` (see
    :func:`fleiss_kappa`). For two raters, Fleiss' kappa is Scott's pi, so
    nominal alpha is 1 - (1 - pi) (n - 1) / n, which is Scott's pi with a
    correction for the finite number n of ratings.

    If all ratings of the subjects with at least two ratings have the same
    value, the agreement is perfect but alpha is 0 / 0 and ``nan`` is
    returned, for example for ``[[1, 1], [1, 1]]``, while ``[[1, 1], [2, 2]]``
    gives 1. R's ``irr::kripp.alpha`` returns 1 in that case.

    The ratings are held in a matrix of subjects by distinct values and in
    matrices of distinct values by distinct values. Memory and time therefore
    grow with the number of subjects times the number of distinct ratings
    plus the square of the number of distinct ratings. This is small for
    ratings on a scale with a few levels but large for continuous ratings.

    References
    ----------
    Krippendorff, Klaus. 2011. "Computing Krippendorff's Alpha-Reliability."
    Annenberg School for Communication, University of Pennsylvania.
    https://repository.upenn.edu/asc_papers/43

    Hayes, Andrew F., and Klaus Krippendorff. 2007. "Answering the Call for a
    Standard Reliability Measure for Coding Data." Communication Methods and
    Measures 1 (1): 77-89. https://doi.org/10.1080/19312450709336664

    Examples
    --------
    The example of Krippendorff (2011): 12 subjects rated by 4 raters, with
    7 missing ratings.

    >>> import numpy as np
    >>> from statsmodels.stats.inter_rater import krippendorff_alpha
    >>> nan = np.nan
    >>> data = [[1, 1, nan, 1], [2, 2, 3, 2], [3, 3, 3, 3], [3, 3, 3, 3],
    ...         [2, 2, 2, 2], [1, 2, 3, 4], [4, 4, 4, 4], [1, 1, 2, 1],
    ...         [2, 2, 2, 2], [nan, 5, 5, 5], [nan, nan, 1, 1],
    ...         [nan, 3, nan, nan]]
    >>> round(krippendorff_alpha(data), 3)
    0.743
    >>> round(krippendorff_alpha(data, level="interval"), 3)
    0.849

    Subjects are in rows. Data with raters in rows, as used by R, has to be
    transposed. Here 6 subjects are rated by 3 raters. The transposed matrix
    is accepted as 3 subjects with 6 ratings each and gives a different alpha
    without an error.

    >>> ratings = np.array([[1, 1, 2], [2, 2, 2], [3, 3, 1],
    ...                     [1, 2, 1], [3, 3, 3], [2, 2, 3]])
    >>> round(krippendorff_alpha(ratings), 3)
    0.364
    >>> round(krippendorff_alpha(ratings.T), 3)
    -0.112
    """
    level = string_like(
        level, "level", options=("nominal", "ordinal", "interval", "ratio")
    )
    prepared = _krippendorff_prepare(data, level)
    if prepared is None:
        return np.nan
    return _krippendorff_from_counts(*prepared, level=level)


@dataclass(frozen=True, slots=True)
class KrippendorffAlphaBootstrapResult(LimitedIterationMixin[float]):
    """
    Result of :func:`krippendorff_alpha_bootstrap`.

    Parameters
    ----------
    statistic : float
        Krippendorff's alpha of the data, as returned by
        :func:`krippendorff_alpha`.
    ci_low : float
        Lower limit of the percentile bootstrap confidence interval.
    ci_upp : float
        Upper limit of the percentile bootstrap confidence interval.
    bootstrap : ndarray
        Alpha of each bootstrap sample. It is ``nan`` for a sample in which
        alpha is undefined, for example because all its ratings are equal.
    nboot_valid : int
        Number of bootstrap samples with a defined alpha, which are the ones
        used for the confidence interval.
    alpha : float
        Significance level; the coverage of the interval is ``1 - alpha``.

    Notes
    -----
    Unpacks as ``statistic, ci_low, ci_upp = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "ci_low", "ci_upp")

    statistic: float
    ci_low: float
    ci_upp: float
    bootstrap: np.ndarray
    nboot_valid: int
    alpha: float


def krippendorff_alpha_bootstrap(
    data, level="nominal", nboot=1000, alpha=0.05, rng=None
):
    r"""
    Krippendorff's alpha with a bootstrap confidence interval.

    The subjects are resampled with replacement, keeping all ratings of a
    subject together, and alpha is computed for each sample. The interval
    is given by the ``alpha / 2`` and ``1 - alpha / 2`` quantiles of these
    values.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    data : array_like
        Numeric ratings in a 2-D array with subjects in rows and raters in
        columns, with missing ratings coded as ``nan``, as in
        :func:`krippendorff_alpha`.
    level : {"nominal", "ordinal", "interval", "ratio"}, optional
        Level of measurement of the ratings, as in :func:`krippendorff_alpha`.
        The default is "nominal".
    nboot : int, optional
        Number of bootstrap samples. The default is 1000.
    alpha : float, optional
        Significance level of the confidence interval, which has coverage
        ``1 - alpha``. The default 0.05 gives a 95% interval. This is not
        Krippendorff's alpha, which is the attribute ``statistic`` of the
        result.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        Random number generator or seed for the bootstrap samples, passed to
        :func:`statsmodels.tools.rng_qrng.check_random_state`. If None, a new
        generator is seeded from the operating system, so the interval
        differs between calls.

    Returns
    -------
    KrippendorffAlphaBootstrapResult
        Krippendorff's alpha, the limits of the confidence interval and the
        bootstrap values. Unpacks as ``statistic, ci_low, ci_upp``.

    See Also
    --------
    krippendorff_alpha : Krippendorff's alpha without a confidence interval.

    Notes
    -----
    Only the subjects with at least two ratings are resampled, because the
    others do not enter alpha. The units of the bootstrap are the subjects,
    so the interval reflects the variation from the sample of subjects for
    the given raters. This is the interval that Zapf et al. (2016) studied
    and recommend for Krippendorff's alpha. In their simulations for
    nominal data its coverage was close to the nominal level.

    Bootstrap samples in which alpha is undefined are left out of the
    interval; their number is ``nboot - nboot_valid``. If there is no valid
    sample, or alpha of the data is undefined, the limits are ``nan``.

    With few subjects the percentile interval is too narrow, and the values
    of alpha in the bootstrap samples are discrete. The interval is
    approximate and depends on the random samples; increase ``nboot`` for
    stable limits.

    Hayes and Krippendorff (2007) describe a different bootstrap, which
    draws from the coincidence matrix instead of the subjects and keeps the
    expected disagreement fixed. This function does not implement it. In
    the simulations of Zapf et al. (2016) its coverage was far below the
    nominal level, which is why they resampled the subjects instead.

    References
    ----------
    Zapf, Antonia, Stefanie Castell, Lars Morawietz, and André Karch. 2016.
    "Measuring Inter-Rater Reliability for Nominal Data -- Which Coefficients
    and Confidence Intervals Are Appropriate?" BMC Medical Research
    Methodology 16: 93. https://doi.org/10.1186/s12874-016-0200-9

    Hayes, Andrew F., and Klaus Krippendorff. 2007. "Answering the Call for a
    Standard Reliability Measure for Coding Data." Communication Methods and
    Measures 1 (1): 77-89. https://doi.org/10.1080/19312450709336664

    Examples
    --------
    The example of Krippendorff (2011), see :func:`krippendorff_alpha`.

    >>> import numpy as np
    >>> from statsmodels.stats.inter_rater import krippendorff_alpha_bootstrap
    >>> nan = np.nan
    >>> data = [[1, 1, nan, 1], [2, 2, 3, 2], [3, 3, 3, 3], [3, 3, 3, 3],
    ...         [2, 2, 2, 2], [1, 2, 3, 4], [4, 4, 4, 4], [1, 1, 2, 1],
    ...         [2, 2, 2, 2], [nan, 5, 5, 5], [nan, nan, 1, 1],
    ...         [nan, 3, nan, nan]]
    >>> res = krippendorff_alpha_bootstrap(data, nboot=2000, rng=0)
    >>> round(res.statistic, 3)
    0.743
    >>> res.ci_low < res.statistic < res.ci_upp
    True
    """
    level = string_like(
        level, "level", options=("nominal", "ordinal", "interval", "ratio")
    )
    nboot = int_like(nboot, "nboot")
    if nboot < 1:
        raise ValueError(f"nboot must be a positive integer, got {nboot}")
    alpha = float_like(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    rng = check_random_state(rng)

    prepared = _krippendorff_prepare(data, level)
    if prepared is None:
        nan_boot = np.full(nboot, np.nan)
        return KrippendorffAlphaBootstrapResult(
            np.nan, np.nan, np.nan, nan_boot, 0, alpha
        )
    statistic = _krippendorff_from_counts(*prepared, level=level)

    n_subjects = prepared[0].shape[0]
    # check_random_state returns a RandomState unchanged, which has randint
    # instead of integers
    draw = rng.integers if isinstance(rng, np.random.Generator) else rng.randint
    bootstrap = np.empty(nboot)
    for i in range(nboot):
        sample = draw(n_subjects, size=n_subjects)
        # the draws are int64, which bincount rejects where intp is 32 bit
        freq = np.bincount(sample.astype(np.intp), minlength=n_subjects)
        bootstrap[i] = _krippendorff_from_counts(*prepared, level=level, freq=freq)

    valid = bootstrap[~np.isnan(bootstrap)]
    if valid.size == 0:
        ci_low = ci_upp = np.nan
    else:
        ci_low, ci_upp = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    return KrippendorffAlphaBootstrapResult(
        statistic, float(ci_low), float(ci_upp), bootstrap, int(valid.size), alpha
    )


@_returns_python_scalars
def cohens_kappa(table, weights=None, return_results=True, wt=None):
    '''
    Compute Cohen's kappa with variance and equal-zero test

    Parameters
    ----------
    table : array_like, 2-Dim
        Square array with results of two raters, one rater in rows, second
        rater in columns.

        .. deprecated:: 0.16.0

           A table with a single row or column, such as the cross table if one
           rater used a single category, gives kappa 0 with a
           ``FutureWarning`` if `return_results` is False, `weights` and `wt`
           are None and the other rater used several categories. It will
           raise a ``ValueError`` in statsmodels 0.18.
    weights : array_like, optional
        The interpretation of weights depends on the wt argument.
        If both are None, then the simple kappa is computed.
        See wt for the case when wt is not None.
        If weights is two dimensional, then it is directly used as a matrix
        of disagreement weights, which is zero on the diagonal and larger for
        pairs of categories that disagree more, and wt is ignored. See Notes
        for agreement weights. Kappa and its variances do not depend on the
        scale of the weights: weights multiplied by a nonzero number give the
        same results.
        One dimensional weights have one value for each category, so their
        length is the number of rows and columns of table. Two dimensional
        weights have the shape of table.

        .. versionchanged:: 0.16.0

           One dimensional weights of another length raise a ValueError.
           Weights of length 1 were broadcast and gave nan, or a kappa of
           zero up to rounding with ``wt="toeplitz"``. Linear and quadratic
           weights are scaled by the range of the scores, max - min, so they
           lie between 0 and 1. They were scaled by the last minus the first
           score, so the weights in the results exceeded 1 for scores that
           are not monotone and were negative for decreasing linear scores;
           kappa and its variances are the same. Scores whose first and last
           values are equal but that are not all equal, such as [0, 1, 0],
           give a weighted kappa. They gave nan with a RuntimeWarning.
           Scores that are all equal raise a ValueError. A 1 x 1 table with
           these weights gives nan, as with other weights, without the
           RuntimeWarning. Weights that are not finite raise a ValueError.
           They gave a kappa of nan.
    return_results : bool, optional
        If True (default), then an instance of KappaResults is returned.
        If False, then only kappa is computed and returned.

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.
    wt : {None, 'ca', 'linear', 'fc', 'quadratic', 'toeplitz'}, optional
        If wt and weights are None, then the simple kappa is computed.
        If wt is given, but weights is None, then the weights are set to
        be [0, 1, 2, ..., k].
        If weights is a one-dimensional array, then it is used to construct
        the weight matrix given the following options.

        wt in ['linear', 'ca' or None] : use linear weights, Cicchetti-Allison
            actual weights are linear in the score "weights" difference
        wt in ['quadratic', 'fc'] : use quadratic weights, Fleiss-Cohen
            actual weights are squared in the score "weights" difference
        wt = 'toeplitz' : weight matrix is constructed as a toeplitz matrix
            from the one dimensional weights.

    Returns
    -------
    results or kappa
        If return_results is True (default), then a results instance with
        all statistics is returned.
        If return_results is False, then only kappa is calculated and
        returned.

    Notes
    -----
    There are two conventions for the weight matrix. This function and the
    ``weights`` of its results use disagreement weights, as in Wikipedia: the
    weight is 0 if the raters agree. The SAS manual uses agreement weights,
    where the weight is 1 if the raters agree. For a matrix ``W`` of agreement
    weights use ``weights=1 - W``. Passing ``W`` itself gives a different,
    wrong, kappa.

    Weights for 'linear' and 'quadratic' are interpreted as scores for the
    categories, the weights in the computation are based on the pairwise
    difference between the scores, divided by the range of the scores, the
    largest minus the smallest, so that the scores must not all be equal.
    For increasing scores, the range is the last minus the first score.
    Weights for 'toeplitz' are interpreted as weighted distance. The
    distance only depends on how many levels apart two entries in the table
    are but not on the levels themselves.

    example:

    weights = '0, 1, 2, 3' and wt is either linear or toeplitz means that the
    weighting only depends on the simple distance of levels.

    weights = '0, 0, 1, 1' and wt = 'linear' means that the first two levels
    are zero distance apart and the same for the last two levels. This is
    the same as forming two aggregated levels by merging the first two and
    the last two levels, respectively.

    weights = [0, 1, 2, 3] and wt = 'quadratic' is the same as squaring these
    weights and using wt = 'toeplitz'.

    If one rater uses a single category, then kappa is 0, its standard
    errors and confidence limits are 0, and the z statistic and the p-values
    are nan. If both raters use the same single category, which includes a
    table with a single row and column, then kappa and all other statistics
    are nan.

    .. versionchanged:: 0.16.0

       The results if a rater uses a single category are set explicitly.
       Before, they depended on rounding errors, and NumPy emitted a
       ``RuntimeWarning``.

    .. versionchanged:: 0.16.0

       ``kappa_max`` in the results is now the maximum of the weighted
       kappa given the observed margins. It was computed with the
       unweighted formula, so for weighted kappa it could be below the
       kappa of the table itself.

    Kappa depends on the prevalence of the categories, not only on the
    accuracy of the raters. Chance agreement is computed from the margins of
    the table. If one category is rare, both raters mostly assign the common
    category, chance agreement is close to the observed agreement, and kappa
    is small even if raw agreement is high. See the example below.

    References
    ----------
    Wikipedia
    SAS Manual

    Examples
    --------
    Two raters each have sensitivity and specificity of 0.9, and their errors
    are independent given the true class. The expected tables for 10000
    subjects (rows: rater 1 positive, negative; columns: rater 2) differ only
    in the proportion of positive subjects.

    >>> from statsmodels.stats.inter_rater import cohens_kappa

    With 50% positive subjects, observed agreement is 0.82 and chance
    agreement is 0.50.

    >>> table_balanced = [[4100, 900], [900, 4100]]
    >>> print(f"{cohens_kappa(table_balanced, return_results=False):.4f}")
    0.6400

    With 1% positive subjects, observed agreement is still 0.82, but chance
    agreement from the margins is 0.8073, so kappa is much smaller.

    >>> table_rare = [[180, 900], [900, 8020]]
    >>> print(f"{cohens_kappa(table_rare, return_results=False):.4f}")
    0.0658
    '''
    return_results = bool_like(return_results, "return_results")
    if not return_results and weights is None and wt is None:
        counts = np.asarray(table)
        if (
            counts.ndim == 2
            and min(counts.shape) == 1
            and counts.dtype.kind in "biuf"
            and np.all((counts >= 0) & (counts < np.inf))
            and np.count_nonzero(counts) > 1
        ):
            # one rater is constant and the other one is not: kappa is 0
            warnings.warn(
                "A table with a single row or column is deprecated and will "
                "raise a ValueError in statsmodels 0.18. Kappa is 0. Pass the "
                "square table with zeros for the unused categories instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return 0.0

    # the columns (the categories of the second rater) are paired with the
    # rows, and the weights with both
    m = match_by_labels(
        table, table, names=["table", "table"], func="cohens_kappa", axis=[0, 1]
    )
    by_rows, by_columns = m.arrays
    table = by_rows if by_rows is not table else by_columns
    if weights is not None and m.labels is not None:
        axis = (0, 1) if np.ndim(weights) == 2 else 0
        weights = match_by_labels(
            weights,
            names=["weights"],
            func="cohens_kappa",
            reference=m.labels,
            reference_name="the categories of table",
            axis=axis,
        ).arrays[0]
    table = array_like(table, "table", shape=(None, None))  # avoid integer division
    if table.shape[0] != table.shape[1]:
        raise ValueError(
            f"table must be a square 2-d array, got shape {table.shape}"
        )
    if not np.isfinite(table).all():
        raise ValueError("table must contain only finite counts")
    agree = np.diag(table).sum()
    nobs = table.sum()
    if not np.isfinite(nobs):
        raise ValueError("the sum of the table must be finite")
    if nobs == 0:
        raise ValueError("table must have a positive number of observations")
    probs = table / nobs
    freqs = probs  # TODO: rename to use freqs instead of probs for observed
    probs_diag = np.diag(probs)
    freq_row = table.sum(1) / nobs
    freq_col = table.sum(0) / nobs
    prob_exp = freq_col * freq_row[:, None]
    agree_exp = np.diag(prob_exp).sum()  # need for kappa_max
    # If a rater uses a single category, then kappa and its variances are 0,
    # and if both raters use the same single category, then they are 0 / 0.
    # The computation below gives rounding errors or 0 / 0 in these cases.
    rows_used = np.flatnonzero(table.sum(1))
    cols_used = np.flatnonzero(table.sum(0))
    one_category = len(rows_used) == 1 or len(cols_used) == 1
    same_category = (
        len(rows_used) == 1 and len(cols_used) == 1 and rows_used[0] == cols_used[0]
    )
    one_category_value = np.nan if same_category else 0.0
    if weights is None and wt is None:
        kind = "Simple"
        if one_category:
            kappa = one_category_value
        else:
            kappa = (agree / nobs - agree_exp) / (1 - agree_exp)

        if one_category:
            kappa_max = one_category_value
        else:
            kappa_max = (np.minimum(freq_row, freq_col).sum() - agree_exp) / \
                        (1 - agree_exp)

        if return_results and one_category:
            var_kappa = var_kappa0 = one_category_value
        elif return_results:
            # variance
            term_a = probs_diag * (1 - (freq_row + freq_col) * (1 - kappa))**2
            term_a = term_a.sum()
            term_b = probs * (freq_col[:, None] + freq_row)**2
            d_idx = np.arange(table.shape[0])
            term_b[d_idx, d_idx] = 0   # set diagonal to zero
            term_b = (1 - kappa)**2 * term_b.sum()
            term_c = (kappa - agree_exp * (1-kappa))**2
            var_kappa = (term_a + term_b - term_c) / (1 - agree_exp)**2 / nobs
            # term_c = freq_col * freq_row[:, None] * (freq_col + freq_row[:,None])
            term_c = freq_col * freq_row * (freq_col + freq_row)
            var_kappa0 = (agree_exp + agree_exp**2 - term_c.sum())
            var_kappa0 /= (1 - agree_exp)**2 * nobs

    else:
        if weights is None:
            weights = np.arange(table.shape[0])
        # weights follows the Wikipedia definition, not the SAS, which is 1 -
        kind = "Weighted"
        weights = np.asarray(weights, float)
        if not np.isfinite(weights).all():
            raise ValueError("weights must be finite")
        if weights.ndim == 1:
            if weights.shape[0] != table.shape[0]:
                raise ValueError(
                    f"1-d weights must have length {table.shape[0]}, the number "
                    f"of categories in table, but they have length "
                    f"{weights.shape[0]}"
                )
            # Linear and quadratic weights divide the score differences by the
            # range of the scores, so that the largest weight is 1. The last
            # minus the first score gave weights above 1 for scores that are
            # not monotone, and negative linear weights for decreasing scores
            scale = np.ptp(weights)
            if scale == 0 and weights.shape[0] == 1:
                # A table with one category has no differences to scale
                scale = 1.0
            elif scale == 0 and wt in ["ca", "linear", "fc", "quadratic", None]:
                raise ValueError(
                    "1-d weights must not all be equal with linear or quadratic "
                    "weights, since the differences between the weights are "
                    "divided by their range, max - min, but they are all "
                    f"{weights[0]}"
                )
            if wt in ["ca", "linear", None]:
                weights = np.abs(weights[:, None] - weights) / scale
            elif wt in ["fc", "quadratic"]:
                weights = (weights[:, None] - weights)**2 / scale**2
            elif wt == "toeplitz":
                # assume toeplitz structure
                from scipy.linalg import toeplitz

                # weights = toeplitz(np.arange(table.shape[0]))
                weights = toeplitz(weights)
            else:
                raise ValueError("wt option is not known")
        else:
            rows, cols = table.shape
            if (table.shape != weights.shape):
                raise ValueError(
                    "weights must be 1-d with one value for each category or "
                    f"have the shape of table, {table.shape}, but they have "
                    f"shape {weights.shape}"
                )
        # this is formula from Wikipedia
        if one_category:
            kappa = one_category_value
        else:
            kappa = 1 - (weights * table).sum() / nobs / (weights * prob_exp).sum()
        if one_category:
            kappa_max = one_category_value
        elif return_results:
            # Weighted kappa is 1 - D / D_exp, where D is the weighted
            # disagreement and D_exp its expectation under independence.
            # D_exp is fixed by the margins, so kappa is largest when D is
            # smallest over all tables with the observed margins. That
            # minimum is a transportation problem with the disagreement
            # weights as costs.
            from scipy.optimize import linprog

            ncat = table.shape[0]
            d_exp = (weights * prob_exp).sum()
            if d_exp == 0:
                kappa_max = np.nan
            else:
                a_eq = np.zeros((2 * ncat, ncat * ncat))
                for i in range(ncat):
                    a_eq[i, i * ncat:(i + 1) * ncat] = 1
                    a_eq[ncat + i, i::ncat] = 1
                res_lp = linprog(
                    weights.ravel(),
                    A_eq=a_eq,
                    b_eq=np.concatenate([freq_row, freq_col]),
                    bounds=(0, None),
                    method="highs",
                )
                kappa_max = 1 - res_lp.fun / d_exp
        else:
            kappa_max = np.nan

        # TODO: add var_kappa for weighted version
        if return_results and one_category:
            var_kappa = var_kappa0 = one_category_value
        elif return_results:
            var_kappa = np.nan
            var_kappa0 = np.nan
            # switch to SAS manual weights, problem if user specifies weights
            # w is negative in some examples,
            # but weights is scale invariant in examples and rough check of source
            w = 1. - weights
            w_row = (freq_col * w).sum(1)
            w_col = (freq_row[:, None] * w).sum(0)
            agree_wexp = (w * freq_col * freq_row[:, None]).sum()
            term_a = freqs * (w - (w_col + w_row[:, None]) * (1 - kappa))**2
            fac = 1. / ((1 - agree_wexp)**2 * nobs)
            var_kappa = term_a.sum() - (kappa - agree_wexp * (1 - kappa))**2
            var_kappa *= fac

            freqse = freq_col * freq_row[:, None]
            var_kappa0 = (freqse * (w - (w_col + w_row[:, None]))**2).sum()
            var_kappa0 -= agree_wexp**2
            var_kappa0 *= fac

    if return_results:
        res = KappaResults(
            kind=kind,
            kappa=kappa,
            kappa_max=kappa_max,
            weights=weights,
            var_kappa=var_kappa,
            var_kappa0=var_kappa0
        )
        return res
    else:
        return kappa


_kappa_template = """\
                  %(kind)s Kappa Coefficient
              --------------------------------
              Kappa                     %(kappa)6.4f
              ASE                       %(std_kappa)6.4f
            %(alpha_ci)s%% Lower Conf Limit      %(kappa_low)6.4f
            %(alpha_ci)s%% Upper Conf Limit      %(kappa_upp)6.4f

                 Test of H0: %(kind)s Kappa = 0

              ASE under H0              %(std_kappa0)6.4f
              Z                         %(z_value)6.4f
              One-sided Pr >  Z         %(pvalue_one_sided)6.4f
              Two-sided Pr > |Z|        %(pvalue_two_sided)6.4f
"""

"""
                   Weighted Kappa Coefficient
              --------------------------------
              Weighted Kappa            0.4701
              ASE                       0.1457
              95% Lower Conf Limit      0.1845
              95% Upper Conf Limit      0.7558

               Test of H0: Weighted Kappa = 0

              ASE under H0              0.1426
              Z                         3.2971
              One-sided Pr >  Z         0.0005
              Two-sided Pr > |Z|        0.0010
"""


class KappaResults(ResultsBunch):
    """
    Results for Cohen's kappa

    Attributes
    ----------
    kind : str
        "Simple" for the unweighted kappa, or "Weighted" if a weight
        matrix was used.
    kappa : float
        Cohen's kappa.
    kappa_max : float
        Maximum value that kappa can attain given the observed marginal
        frequencies.

        .. versionchanged:: 0.16.0

           For weighted kappa, this is now the maximum of the weighted
           kappa given the margins. It was computed with the unweighted
           formula and could be below ``kappa``.
    weights : ndarray or None
        The matrix of disagreement weights used to compute the weighted
        kappa. ``None`` for the simple, unweighted kappa.
    var_kappa : float
        Variance of kappa.
    std_kappa : float
        Standard deviation of kappa.
    alpha : float
        One-sided probability for confidence interval. The default is 0.025,
        for a 95% interval. Another value can be given when the results are
        created.
    kappa_low : float
        Lower (1-alpha) confidence limit.
    kappa_upp : float
        Upper (1-alpha) confidence limit.
    var_kappa0 : float
        Variance of kappa under H0: kappa=0.
    std_kappa0 : float
        Standard deviation of kappa under H0: kappa=0.
    z_value : float
        Test statistic for H0: kappa=0, is standard normal distributed.
    pvalue_one_sided : float
        One sided p-value for H0: kappa=0 and H1: kappa>0.
    pvalue_two_sided : float
        Two sided p-value for H0: kappa=0 and H1: kappa!=0.
    distribution_kappa : scipy.stats.norm
        Asymptotic normal distribution of kappa.
    distribution_zero_null : scipy.stats.norm
        Asymptotic normal distribution of kappa under H0: kappa=0.

    Notes
    -----
    The confidence interval for kappa and the statistics for the test of
    H0: kappa=0 are based on the asymptotic normal distribution of kappa.
    """

    template = _kappa_template

    def _initialize(self):
        if "alpha" not in self:
            self["alpha"] = 0.025
        # the coverage in percent of the interval, printed by __str__
        self["alpha_ci"] = _int_ifclose(100 - self["alpha"] * 200)[1]
        self["std_kappa"] = np.sqrt(self["var_kappa"])
        self["std_kappa0"] = np.sqrt(self["var_kappa0"])

        if self["std_kappa0"] > 0:
            self["z_value"] = self["kappa"] / self["std_kappa0"]
        else:
            # kappa is 0 or nan if its variance under H0 is 0 or nan
            self["z_value"] = np.nan

        self["pvalue_one_sided"] = stats.norm.sf(self["z_value"])
        self["pvalue_two_sided"] = stats.norm.sf(np.abs(self["z_value"])) * 2

        delta = stats.norm.isf(self["alpha"]) * self["std_kappa"]
        self["kappa_low"] = self["kappa"] - delta
        self["kappa_upp"] = self["kappa"] + delta
        self["distribution_kappa"] = stats.norm(
            loc=self["kappa"], scale=self["std_kappa"]
        )
        self["distribution_zero_null"] = stats.norm(loc=0, scale=self["std_kappa0"])

    def __str__(self):
        return self.template % self
