"""
Methods for analyzing two-way contingency tables (i.e., frequency
tables for observations that are cross-classified with respect to two
categorical variables).

The main classes are:

  * Table : implements methods that can be applied to any two-way
  contingency table.

  * SquareTable : implements methods that can be applied to a square
  two-way contingency table.

  * Table2x2 : implements methods that can be applied to a 2x2
  contingency table.

  * StratifiedTable : implements methods that can be applied to a
  collection of 2x2 contingency tables.

Also contains functions for conducting McNemar's test and Cochran's q
test.

Note that the inference procedures may depend on how the data were
sampled.  In general the observed units are independent and
identically distributed.
"""

from math import fsum
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels import iolib
from statsmodels.stats._fast_dist import chi2_sf, norm_cdf, norm_ppf
from statsmodels.tools import sm_exceptions
from statsmodels.tools._decorators import (
    _python_scalar,
    _returns_python_scalars,
    cache_readonly,
)
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _make_df_square(table):
    """
    Reindex a pandas DataFrame so that it becomes square

    The row and column indices contain the same values, in the same
    order.  The row and column index are extended to achieve this. The
    union of the labels is sorted, or, if the labels cannot be sorted, in
    the order of first appearance: the row labels, then the column labels
    that are not row labels.

    Parameters
    ----------
    table : array_like
        A contingency table. If not a DataFrame, it is returned
        unchanged.

    Returns
    -------
    table : array_like
        The reindexed, square DataFrame, or the original `table` if it
        is not a DataFrame.
    """

    if not isinstance(table, pd.DataFrame):
        return table

    # If the table is not square, make it square
    if not table.index.equals(table.columns):
        # the order of first appearance does not depend on hashing
        ix = list(dict.fromkeys([*table.index, *table.columns]))
        try:
            ix = sorted(ix)
        except TypeError:
            # for example strings and integers
            pass
        table = table.reindex(index=ix, columns=ix, fill_value=0)

    # Ensures that the rows and columns are in the same order.
    table = table.reindex(table.columns)

    return table


def _check_cell_counts(table):
    """
    Check that the cell counts of a contingency table are valid

    Parameters
    ----------
    table : ndarray
        The cell counts, with a float dtype.

    Raises
    ------
    ValueError
        If any cell count is not finite or is negative.
    """
    # NaN is not negative, so that it has to be checked first
    if not np.isfinite(table).all():
        raise ValueError("contingency table cell counts must be finite")
    if table.min() < 0:
        raise ValueError(
            "contingency table cell counts must be non-negative, got "
            f"minimum {table.min()}"
        )


def _check_confint_alpha(alpha, estimate, se):
    """
    Check the alpha of a confidence interval based on the normal distribution

    Parameters
    ----------
    alpha : float or ndarray
        `1 - alpha` is the nominal coverage probability of the interval.
    estimate : float
        The estimate that the interval is built around.
    se : float
        The standard error of the estimate.

    Raises
    ------
    ValueError
        If alpha is not in (0, 1). A scalar 0 or 1 is deprecated and gives a
        FutureWarning instead, if the limits are defined.
    """
    if np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        return
    # the limits are nan without a finite estimate and positive standard error
    if not (
        np.ndim(alpha) == 0
        and np.asarray(alpha).dtype.kind != "b"
        and alpha in (0, 1)
        and np.isfinite(estimate)
        and 0 < se < np.inf
    ):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    warnings.warn(
        f"alpha={alpha} is deprecated and will raise a ValueError in "
        "statsmodels 0.18. The limiting interval is returned, which is the "
        "whole range for 0 and has zero width for 1. Pass alpha in (0, 1).",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


class _Bunch:

    def __setattr__(self, name, value):
        super().__setattr__(name, _python_scalar(value))

    def __repr__(self):
        return "<bunch containing results, print to see contents>"

    def __str__(self):
        ky = [k for k, _ in self.__dict__.items()]
        ky.sort()
        m = max([len(k) for k in ky])
        f = "{:" + str(m) + "}   {}"
        tab = [f.format(k, self.__dict__[k]) for k in ky]
        return "\n".join(tab)


class Table:
    """
    A two-way contingency table

    Parameters
    ----------
    table : array_like
        A contingency table.
    shift_zeros : bool, optional
        If True, cells with a count of zero are set to 0.5. The other
        cells are not changed. This also changes the tests of association,
        pass False for those of the observed counts, as ``chisq.test`` in R
        computes them.

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.

    Attributes
    ----------
    table_orig : array_like
        The original table is cached as `table_orig`.

    Raises
    ------
    ValueError
        If any cell of the table is negative or not finite.

    See Also
    --------
    statsmodels.graphics.mosaicplot.mosaic
    scipy.stats.chi2_contingency

    Notes
    -----
    The inference procedures used here are all based on a sampling
    model in which the units are independent and identically
    distributed, with each unit being classified with respect to two
    categorical variables.

    .. versionchanged:: 0.16.0

       Complex ``table`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    Definitions of residuals:
        https://onlinecourses.science.psu.edu/stat504/node/86
    """

    def __init__(self, table, shift_zeros=True):

        shift_zeros = bool_like(shift_zeros, "shift_zeros")
        table = _check_complex(table, "table")
        self.table_orig = table
        self.table = array_like(table, "table")

        _check_cell_counts(self.table)

        if shift_zeros and (self.table.min() == 0):
            self.table = self.table.copy()
            self.table[self.table == 0] = 0.5

    def __str__(self):
        s = "A {:d}x{:d} contingency table with counts:\n".format(
            *tuple(self.table.shape)
        )
        s += np.array_str(self.table)
        return s

    @classmethod
    def from_data(cls, data, shift_zeros=True):
        """
        Construct a Table object from data

        Parameters
        ----------
        data : array_like
            The raw data, from which a contingency table is constructed
            using the first two columns.
        shift_zeros : bool, optional
            If True, cells with a count of zero are set to 0.5. The other
            cells are not changed.

        Returns
        -------
        Table
            A Table instance.
        """

        if isinstance(data, pd.DataFrame):
            table = pd.crosstab(data.iloc[:, 0], data.iloc[:, 1])
        else:
            data = np.asarray(data)
            table = pd.crosstab(data[:, 0], data[:, 1])

        return cls(table, shift_zeros)

    def test_nominal_association(self):
        """
        Assess independence for nominal factors

        Assessment of independence between rows and columns using
        chi^2 testing.  The rows and columns are treated as nominal
        (unordered) categorical variables.

        Returns
        -------
        Bunch
            A bunch with attributes

            * statistic : float
                The chi^2 test statistic.
            * df : int
                The degrees of freedom of the reference distribution.
            * pvalue : float
                The p-value for the test.
        """

        statistic = np.asarray(self.chi2_contribs).sum()
        df = np.prod(np.asarray(self.table.shape) - 1)
        # 1 - stats.chi2.cdf(statistic, df) loses the upper tail
        pvalue = chi2_sf(statistic, df)
        b = _Bunch()
        b.statistic = statistic
        b.df = df
        b.pvalue = pvalue
        return b

    def test_ordinal_association(self, row_scores=None, col_scores=None):
        """
        Assess independence between two ordinal variables

        This is the 'linear by linear' association test, which uses
        weights or scores to target the test to have more power
        against ordered alternatives.

        Parameters
        ----------
        row_scores : array_like, optional
            An array of numeric row scores
        col_scores : array_like, optional
            An array of numeric column scores

        Returns
        -------
        Bunch
            A bunch with attributes

            * statistic : float
                The test statistic.
            * null_mean : float
                The expected value of the test statistic under the null
                hypothesis.
            * null_sd : float
                The standard deviation of the test statistic under the
                null hypothesis.
            * zscore : float
                The Z-score for the test statistic.
            * pvalue : float
                The p-value for the test.

        Notes
        -----
        The scores define the trend to which the test is most sensitive.

        Using the default row and column scores gives the Cochran-Armitage
        trend test for a table with two rows or two columns. The null standard
        deviation is that of random pairings of the row and column scores, so
        that the squared z-score is (n - 1) r**2 for n observations and the
        correlation r of the scores. ``DescTools::CochranArmitageTest`` in R
        uses n r**2, its z-score is larger by a factor of sqrt(n / (n - 1)).
        """

        if row_scores is None:
            row_scores = np.arange(self.table.shape[0])

        if col_scores is None:
            col_scores = np.arange(self.table.shape[1])
        # the scores are paired with the rows and columns of the table
        if isinstance(self.table_orig, pd.DataFrame):
            func = f"{type(self).__name__}.test_ordinal_association"
            row_scores = match_by_labels(
                row_scores,
                names=["row_scores"],
                func=func,
                reference=self.table_orig.index,
                reference_name="the rows of the table",
            ).arrays[0]
            col_scores = match_by_labels(
                col_scores,
                names=["col_scores"],
                func=func,
                reference=self.table_orig.columns,
                reference_name="the columns of the table",
            ).arrays[0]
        row_scores = np.asarray(row_scores)
        col_scores = np.asarray(col_scores)

        if len(row_scores) != self.table.shape[0]:
            msg = (
                "The length of `row_scores` must match the first dimension of `table`."
            )
            raise ValueError(msg)

        if len(col_scores) != self.table.shape[1]:
            msg = (
                "The length of `col_scores` must match the second dimension of `table`."
            )
            raise ValueError(msg)

        # the squares of small integer scores wrap around
        row_scores = array_like(row_scores, "row_scores", dtype=np.floating)
        col_scores = array_like(col_scores, "col_scores", dtype=np.floating)

        # The test statistic
        statistic = np.dot(row_scores, np.dot(self.table, col_scores))

        # Some needed quantities
        n_obs = self.table.sum()
        rtot = self.table.sum(1)
        um = np.dot(row_scores, rtot)
        u2m = np.dot(row_scores**2, rtot)
        ctot = self.table.sum(0)
        vn = np.dot(col_scores, ctot)
        v2n = np.dot(col_scores**2, ctot)

        # The null mean and variance of the test statistic
        e_stat = um * vn / n_obs
        v_stat = (u2m - um**2 / n_obs) * (v2n - vn**2 / n_obs) / (n_obs - 1)
        sd_stat = np.sqrt(v_stat)

        zscore = (statistic - e_stat) / sd_stat
        pvalue = 2 * norm_cdf(-np.abs(zscore))

        b = _Bunch()
        b.statistic = statistic
        b.null_mean = e_stat
        b.null_sd = sd_stat
        b.zscore = zscore
        b.pvalue = pvalue
        return b

    @cache_readonly
    def marginal_probabilities(self):
        """
        Estimate marginal probability distributions for the rows and columns

        Returns
        -------
        row : ndarray or Series
            Marginal row probabilities. A Series if `table_orig` is a
            DataFrame, otherwise an ndarray.
        col : ndarray or Series
            Marginal column probabilities. A Series if `table_orig` is a
            DataFrame, otherwise an ndarray.
        """

        n = self.table.sum()
        row = self.table.sum(1) / n
        col = self.table.sum(0) / n

        if isinstance(self.table_orig, pd.DataFrame):
            row = pd.Series(row, self.table_orig.index)
            col = pd.Series(col, self.table_orig.columns)

        return row, col

    @cache_readonly
    def independence_probabilities(self):
        """
        Returns fitted joint probabilities under independence

        The returned table is outer(row, column), where row and
        column are the estimated marginal distributions
        of the rows and columns.
        """

        row, col = self.marginal_probabilities
        itab = np.outer(row, col)

        if isinstance(self.table_orig, pd.DataFrame):
            itab = pd.DataFrame(itab, self.table_orig.index, self.table_orig.columns)

        return itab

    @cache_readonly
    def fittedvalues(self):
        """
        Returns fitted cell counts under independence

        The returned cell counts are estimates under a model
        where the rows and columns of the table are independent.
        """

        probs = self.independence_probabilities
        fit = self.table.sum() * probs
        return fit

    @cache_readonly
    def resid_pearson(self):
        """
        Returns Pearson residuals

        The Pearson residuals are calculated under a model where
        the rows and columns of the table are independent.
        """

        fit = self.fittedvalues
        resids = (self.table - fit) / np.sqrt(fit)
        return resids

    @cache_readonly
    def standardized_resids(self):
        """Returns standardized residuals under independence"""

        row, col = self.marginal_probabilities
        sresids = self.resid_pearson / np.sqrt(np.outer(1 - row, 1 - col))
        return sresids

    @cache_readonly
    def chi2_contribs(self):
        """
        Returns the contributions to the chi^2 statistic for independence

        The returned table contains the contribution of each cell to the chi^2
        test statistic for the null hypothesis that the rows and columns
        are independent.
        """

        return self.resid_pearson**2

    @cache_readonly
    def local_log_oddsratios(self):
        """
        Returns local log odds ratios

        The local log odds ratios are the log odds ratios
        calculated for contiguous 2x2 sub-tables.
        """

        ta = self.table.copy()
        a = ta[0:-1, 0:-1]
        b = ta[0:-1, 1:]
        c = ta[1:, 0:-1]
        d = ta[1:, 1:]
        tab = np.log(a) + np.log(d) - np.log(b) - np.log(c)
        rslt = np.empty(self.table.shape, np.float64)
        rslt *= np.nan
        rslt[0:-1, 0:-1] = tab

        if isinstance(self.table_orig, pd.DataFrame):
            rslt = pd.DataFrame(
                rslt, index=self.table_orig.index, columns=self.table_orig.columns
            )

        return rslt

    @cache_readonly
    def local_oddsratios(self):
        """
        Returns local odds ratios

        See documentation for local_log_oddsratios.
        """

        return np.exp(self.local_log_oddsratios)

    @cache_readonly
    def cumulative_log_oddsratios(self):
        """
        Returns cumulative log odds ratios

        The cumulative log odds ratios for a contingency table
        with ordered rows and columns are calculated by collapsing
        all cells to the left/right and above/below a given point,
        to obtain a 2x2 table from which a log odds ratio can be
        calculated.
        """

        ta = self.table.cumsum(0).cumsum(1)

        a = ta[0:-1, 0:-1]
        b = ta[0:-1, -1:] - a
        c = ta[-1:, 0:-1] - a
        d = ta[-1, -1] - (a + b + c)

        tab = np.log(a) + np.log(d) - np.log(b) - np.log(c)
        rslt = np.empty(self.table.shape, np.float64)
        rslt *= np.nan
        rslt[0:-1, 0:-1] = tab

        if isinstance(self.table_orig, pd.DataFrame):
            rslt = pd.DataFrame(
                rslt, index=self.table_orig.index, columns=self.table_orig.columns
            )

        return rslt

    @cache_readonly
    def cumulative_oddsratios(self):
        """
        Returns the cumulative odds ratios for a contingency table

        See documentation for cumulative_log_oddsratios.
        """

        return np.exp(self.cumulative_log_oddsratios)


class SquareTable(Table):
    """
    Methods for analyzing a square contingency table

    Parameters
    ----------
    table : array_like
        A square contingency table, or DataFrame that is converted
        to a square form.
    shift_zeros : bool, optional
        If True, cells with a count of zero are set to 0.5. The other
        cells are not changed.

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.

    Notes
    -----
    These methods should only be used when the rows and columns of the
    table have the same categories.  If `table` is provided as a
    Pandas DataFrame, the row and column indices will be extended to
    create a square table, inserting zeros where a row or column is
    missing.  Otherwise the table should be provided in a square form,
    with the (implicit) row and column categories appearing in the
    same order.

    If the row and column labels differ, the categories of the square
    table are their union, sorted, or, if the labels cannot be sorted, in
    the order of first appearance: the row labels, then the column labels
    that are not row labels.

    The default ``shift_zeros=True`` also affects :meth:`symmetry` and
    :meth:`homogeneity`. Use ``shift_zeros=False`` to test the observed
    counts, as ``mcnemar.test`` and ``DescTools::StuartMaxwellTest`` in R do.
    A pair of cells (i, j) and (j, i) that are both zero adds nothing to the
    statistic of :meth:`symmetry` but counts for its degrees of freedom, where
    ``mcnemar.test`` returns NaN.

    .. versionchanged:: 0.16.0

       Labels that cannot be sorted, such as strings and integers, raised
       a TypeError.
    """

    def __init__(self, table, shift_zeros=True):
        table = _make_df_square(table)  # Non-pandas passes through
        if not isinstance(table, pd.DataFrame):
            table = np.asarray(table)
        k1, k2 = table.shape
        if k1 != k2:
            raise ValueError("table must be square")

        super().__init__(table, shift_zeros)

    def symmetry(self, method="bowker"):
        """
        Test for symmetry of a joint distribution

        This procedure tests the null hypothesis that the joint
        distribution is symmetric around the main diagonal, that is

        .. math::

           p_{i, j} = p_{j, i}  for all i, j

        Parameters
        ----------
        method : {"bowker"}, optional
            The method for testing symmetry. Currently must be 'bowker'
            for Bowker's test.

        Returns
        -------
        Bunch
            A bunch with attributes

            * statistic : float
                chisquare test statistic
            * pvalue : float
                p-value of the test statistic based on chisquare distribution
            * df : int
                degrees of freedom of the chisquare distribution

        See Also
        --------
        mcnemar
        homogeneity

        Notes
        -----
        The implementation is based on the SAS documentation. A more
        direct generalization of the McNemar test to larger tables is
        provided by the homogeneity test (TableSymmetry.homogeneity).

        The p-value is based on the chi-square distribution which requires
        that the sample size is not very small to be a good approximation
        of the true distribution. For 2x2 contingency tables the exact
        distribution can be obtained with `mcnemar`
        """

        if method.lower() != "bowker":
            raise ValueError("method for symmetry testing must be 'bowker'")

        k = self.table.shape[0]
        upp_idx = np.triu_indices(k, 1)

        tril = self.table.T[upp_idx]  # lower triangle in column order
        triu = self.table[upp_idx]  # upper triangle in row order

        statistic = ((tril - triu) ** 2 / (tril + triu + 1e-20)).sum()
        df = k * (k - 1) / 2.0
        pvalue = chi2_sf(statistic, df)

        b = _Bunch()
        b.statistic = statistic
        b.pvalue = pvalue
        b.df = df

        return b

    def homogeneity(self, method="stuart_maxwell"):
        """
        Compare row and column marginal distributions

        Parameters
        ----------
        method : {"stuart_maxwell", "bhapkar"}, optional
            Either 'stuart_maxwell' or 'bhapkar', leading to two different
            estimates of the covariance matrix for the estimated
            difference between the row margins and the column margins.

        Returns
        -------
        Bunch
            A bunch with attributes:

            * statistic : float
                The chi^2 test statistic
            * pvalue : float
                The p-value of the test statistic
            * df : int
                The degrees of freedom of the reference distribution

        Notes
        -----
        For a 2x2 table this is equivalent to McNemar's test.  More
        generally the procedure tests the null hypothesis that the
        marginal distribution of the row factor is equal to the
        marginal distribution of the column factor.  For this to be
        meaningful, the two factors must have the same sample space
        (i.e., the same categories).
        """
        method = string_like(
            method, "method", options=("stuart_maxwell", "bhapkar"), lower=True
        )
        if self.table.shape[0] < 1:
            raise ValueError("table is empty")
        elif self.table.shape[0] == 1:
            b = _Bunch()
            b.statistic = 0
            b.pvalue = 1
            b.df = 0
            return b

        n_obs = self.table.sum()
        pr = self.table.astype(np.float64) / n_obs

        # Compute margins, eliminate last row/column so there is no
        # degeneracy
        row = pr.sum(1)[0:-1]
        col = pr.sum(0)[0:-1]
        pr = pr[0:-1, 0:-1]

        # The estimated difference between row and column margins.
        d = col - row

        # The degrees of freedom of the chi^2 reference distribution.
        df = pr.shape[0]

        if method == "bhapkar":
            vmat = -(pr + pr.T) - np.outer(d, d)
            dv = col + row - 2 * np.diag(pr) - d**2
            np.fill_diagonal(vmat, dv)
        elif method == "stuart_maxwell":
            vmat = -(pr + pr.T)
            dv = row + col - 2 * np.diag(pr)
            np.fill_diagonal(vmat, dv)

        try:
            statistic = n_obs * np.dot(d, np.linalg.solve(vmat, d))
        except np.linalg.LinAlgError:
            warnings.warn(
                "Unable to invert covariance matrix",
                sm_exceptions.SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            b = _Bunch()
            b.statistic = np.nan
            b.pvalue = np.nan
            b.df = df
            return b

        # 1 - stats.chi2.cdf(statistic, df) loses the upper tail
        pvalue = chi2_sf(statistic, df)

        b = _Bunch()
        b.statistic = statistic
        b.pvalue = pvalue
        b.df = df

        return b

    def summary(self, alpha=0.05, float_format="%.3f"):
        """
        Produce a summary of the analysis

        Parameters
        ----------
        alpha : float, optional
            Not used, the summary has no confidence intervals.
        float_format : str, optional
            Used to format numeric values in the table.
        """

        fmt = float_format

        headers = ["Statistic", "P-value", "DF"]
        stubs = ["Symmetry", "Homogeneity"]
        sy = self.symmetry()
        hm = self.homogeneity()
        data = [
            [fmt % sy.statistic, fmt % sy.pvalue, f"{int(sy.df):d}"],
            [fmt % hm.statistic, fmt % hm.pvalue, f"{int(hm.df):d}"],
        ]
        tab = iolib.SimpleTable(
            data, headers, stubs, data_aligns="r", table_dec_above=""
        )

        return tab


class Table2x2(SquareTable):
    """
    Analyses that can be performed on a 2x2 contingency table

    Parameters
    ----------
    table : array_like
        A 2x2 contingency table
    shift_zeros : bool, optional
        If True, cells with a count of zero are set to 0.5. The other
        cells are not changed.

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.

    Notes
    -----
    The inference procedures used here are all based on a sampling
    model in which the units are independent and identically
    distributed, with each unit being classified with respect to two
    categorical variables.

    Note that for the risk ratio, the analysis is not symmetric with
    respect to the rows and columns of the contingency table.  The two
    rows define population subgroups, column 0 is the number of
    'events', and column 1 is the number of 'non-events'.
    """

    def __init__(self, table, shift_zeros=True):

        if not isinstance(table, pd.DataFrame):
            table = np.asarray(table)

        if (table.ndim != 2) or (table.shape[0] != 2) or (table.shape[1] != 2):
            raise ValueError("Table2x2 takes a 2x2 table as input.")

        super().__init__(table, shift_zeros)

    @classmethod
    def from_data(cls, data, shift_zeros=True):
        """
        Construct a Table object from data

        Parameters
        ----------
        data : array_like
            The raw data, the first column defines the rows and the
            second column defines the columns.
        shift_zeros : bool, optional
            If True, cells with a count of zero are set to 0.5. The other
            cells are not changed.

        Returns
        -------
        Table2x2
            A Table2x2 instance.
        """

        if isinstance(data, pd.DataFrame):
            table = pd.crosstab(data.iloc[:, 0], data.iloc[:, 1])
        else:
            data = np.asarray(data)
            table = pd.crosstab(data[:, 0], data[:, 1])
        return cls(table, shift_zeros)

    @cache_readonly
    def log_oddsratio(self):
        """Returns the log odds ratio for a 2x2 table"""

        f = self.table.flatten()
        return np.dot(np.log(f), np.r_[1, -1, -1, 1])

    @cache_readonly
    def oddsratio(self):
        """Returns the odds ratio for a 2x2 table"""

        return (
            self.table[0, 0] * self.table[1, 1] / (self.table[0, 1] * self.table[1, 0])
        )

    @cache_readonly
    def log_oddsratio_se(self):
        """Returns the standard error for the log odds ratio"""

        return np.sqrt(np.sum(1 / self.table))

    def oddsratio_pvalue(self, null=1):
        """
        P-value for a hypothesis test about the odds ratio

        Parameters
        ----------
        null : float, optional
            The null value of the odds ratio.
        """

        return self.log_oddsratio_pvalue(np.log(null))

    @_returns_python_scalars
    def log_oddsratio_pvalue(self, null=0):
        """
        P-value for a hypothesis test about the log odds ratio

        Parameters
        ----------
        null : float, optional
            The null value of the log odds ratio.
        """

        zscore = np.divide(self.log_oddsratio - null, self.log_oddsratio_se)
        pvalue = 2 * norm_cdf(-np.abs(zscore))
        return pvalue

    @_returns_python_scalars
    def log_oddsratio_confint(self, alpha=0.05, method="normal"):
        """
        A confidence level for the log odds ratio

        Parameters
        ----------
        alpha : float or array_like, optional
            `1 - alpha` is the nominal coverage probability of the
            confidence interval.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.

        .. deprecated:: 0.16.0

           A scalar `alpha` of 0 or 1 gives a ``FutureWarning`` and will
           raise a ``ValueError`` in statsmodels 0.18.
        """
        _ = string_like(method, "method", options=("normal",))
        _check_confint_alpha(alpha, self.log_oddsratio, self.log_oddsratio_se)
        f = -norm_ppf(np.divide(alpha, 2))
        lor = self.log_oddsratio
        se = self.log_oddsratio_se
        lcb = lor - f * se
        ucb = lor + f * se
        return lcb, ucb

    @_returns_python_scalars
    def oddsratio_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the odds ratio

        Parameters
        ----------
        alpha : float or array_like, optional
            `1 - alpha` is the nominal coverage probability of the
            confidence interval.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.
        """
        _ = string_like(method, "method", options=("normal",))
        lcb, ucb = self.log_oddsratio_confint(alpha, method=method)
        return np.exp(lcb), np.exp(ucb)

    @cache_readonly
    def riskratio(self):
        """
        Returns the risk ratio for a 2x2 table

        The risk ratio is calculated with respect to the rows.
        """

        p = self.table[:, 0] / self.table.sum(1)
        return p[0] / p[1]

    @cache_readonly
    def log_riskratio(self):
        """Returns the log of the risk ratio"""

        return np.log(self.riskratio)

    @cache_readonly
    def log_riskratio_se(self):
        """Returns the standard error of the log of the risk ratio"""

        n = self.table.sum(1)
        p = self.table[:, 0] / n
        va = np.sum((1 - p) / (n * p))
        return np.sqrt(va)

    def riskratio_pvalue(self, null=1):
        """
        p-value for a hypothesis test about the risk ratio

        Parameters
        ----------
        null : float, optional
            The null value of the risk ratio.
        """

        return self.log_riskratio_pvalue(np.log(null))

    @_returns_python_scalars
    def log_riskratio_pvalue(self, null=0):
        """
        p-value for a hypothesis test about the log risk ratio

        Parameters
        ----------
        null : float, optional
            The null value of the log risk ratio.
        """

        zscore = np.divide(self.log_riskratio - null, self.log_riskratio_se)
        pvalue = 2 * norm_cdf(-np.abs(zscore))
        return pvalue

    @_returns_python_scalars
    def log_riskratio_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the log risk ratio

        Parameters
        ----------
        alpha : float or array_like, optional
            `1 - alpha` is the nominal coverage probability of the
            confidence interval.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.

        .. deprecated:: 0.16.0

           A scalar `alpha` of 0 or 1 gives a ``FutureWarning`` and will
           raise a ``ValueError`` in statsmodels 0.18.
        """
        _ = string_like(method, "method", options=("normal",))
        _check_confint_alpha(alpha, self.log_riskratio, self.log_riskratio_se)
        f = -norm_ppf(np.divide(alpha, 2))
        lrr = self.log_riskratio
        se = self.log_riskratio_se
        lcb = lrr - f * se
        ucb = lrr + f * se
        return lcb, ucb

    @_returns_python_scalars
    def riskratio_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the risk ratio

        Parameters
        ----------
        alpha : float or array_like, optional
            `1 - alpha` is the nominal coverage probability of the
            confidence interval.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.
        """
        _ = string_like(method, "method", options=("normal",))
        lcb, ucb = self.log_riskratio_confint(alpha, method=method)
        return np.exp(lcb), np.exp(ucb)

    def summary(self, alpha=0.05, float_format="%.3f", method="normal"):
        """
        Summarizes results for a 2x2 table analysis

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the confidence
            intervals.
        float_format : str, optional
            Used to format the numeric values in the table.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.
        """
        _ = string_like(method, "method", options=("normal",))

        def fmt(x):
            if isinstance(x, str):
                return x
            return float_format % x

        headers = ["Estimate", "SE", "LCB", "UCB", "p-value"]
        stubs = ["Odds ratio", "Log odds ratio", "Risk ratio", "Log risk ratio"]

        lcb1, ucb1 = self.oddsratio_confint(alpha, method)
        lcb2, ucb2 = self.log_oddsratio_confint(alpha, method)
        lcb3, ucb3 = self.riskratio_confint(alpha, method)
        lcb4, ucb4 = self.log_riskratio_confint(alpha, method)
        data = [
            [fmt(x) for x in [self.oddsratio, "", lcb1, ucb1, self.oddsratio_pvalue()]],
            [
                fmt(x)
                for x in [
                    self.log_oddsratio,
                    self.log_oddsratio_se,
                    lcb2,
                    ucb2,
                    self.oddsratio_pvalue(),
                ]
            ],
            [fmt(x) for x in [self.riskratio, "", lcb3, ucb3, self.riskratio_pvalue()]],
            [
                fmt(x)
                for x in [
                    self.log_riskratio,
                    self.log_riskratio_se,
                    lcb4,
                    ucb4,
                    self.riskratio_pvalue(),
                ]
            ],
        ]
        tab = iolib.SimpleTable(
            data, headers, stubs, data_aligns="r", table_dec_above=""
        )
        return tab


def _breslow_day_statistic(table, odds, adjust):
    """Stable finite-OR calculation, or None to retain the legacy path."""
    if table.shape[2] == 0 or not (np.isfinite(odds) and odds > 0):
        return None
    observed = table.reshape(4, -1)
    a, b, c, d = observed

    # Fit each cell directly: subtracting large fitted cells can erase a
    # small cell. All four quadratics share this nonnegative discriminant.
    # Unsupported overflow/underflow falls back to the unchanged method.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore",
                     under="ignore"):
        row, col = a + b, a + c
        row2, col2 = c + d, b + d
        margins = np.array([row, col, row2, col2])
        if not (np.all(np.isfinite(margins)) and np.all(margins > 0)):
            return None
        root = np.sqrt((d - a + odds * (b - c)) ** 2
                       + 4 * odds * col * col2)
        quadratic = np.array([1 - odds, odds - 1, odds - 1, 1 - odds])[:, None]
        linear = np.array([
            d - a + odds * (row + col),
            odds * (c - b) + row + col2,
            odds * (b - c) + row2 + col,
            a - d + odds * (row2 + col2),
        ])
        product = np.array([odds * row * col, row * col2,
                            row2 * col, odds * row2 * col2])
        positive = linear >= 0
        roots = np.broadcast_to(root, linear.shape)
        quadratic = np.broadcast_to(quadratic, linear.shape)
        fitted = np.empty_like(linear)
        # Rationalization includes the linear odds == 1 case. The other
        # branch cannot have zero quadratic coefficient for positive odds.
        fitted[positive] = 2 * product[positive] / (
            linear[positive] + roots[positive]
        )
        fitted[~positive] = (-linear[~positive] + roots[~positive]) / (
            2 * quadratic[~positive]
        )
        if not (np.all(np.isfinite(fitted)) and np.all(fitted > 0)):
            return None
        # All four terms are positive, so the plain sum is accurate to a few
        # ulp. Only the sums over strata, which can cancel, use fsum.
        variance = 1 / np.sum(1 / fitted, axis=0)
        if not (np.all(np.isfinite(variance)) and np.all(variance > 0)):
            return None

        # Fixed margins give residual signs (+, -, -, +). Select the
        # smallest subtraction scale, not necessarily the first cell.
        corner = np.argmin(np.maximum(observed, fitted), axis=0)
        residual = (observed - fitted) * np.array([1, -1, -1, 1])[:, None]
        delta = residual[corner, np.arange(table.shape[2])]
        try:
            if adjust:
                # Algebraically identical to Tarone's subtraction, without
                # subtracting two large, nearly equal sums of squares.
                delta = delta - (
                    fsum(delta.tolist()) / fsum(variance.tolist())
                ) * variance
            # tolist is faster than iterating over the array in fsum
            statistic = np.float64(fsum((delta * delta / variance).tolist()))
        except OverflowError:
            return None
        return statistic if np.isfinite(statistic) else None


class StratifiedTable:
    """
    Analyses for a collection of 2x2 contingency tables.

    Such a collection may arise by stratifying a single 2x2 table with
    respect to another factor.  This class implements the
    'Cochran-Mantel-Haenszel' and 'Breslow-Day' procedures for
    analyzing collections of 2x2 contingency tables.

    Parameters
    ----------
    tables : list or ndarray
        Either a list containing several 2x2 contingency tables, or
        a 2x2xk ndarray in which each slice along the third axis is a
        2x2 contingency table.
    shift_zeros : bool, optional
        If True and any cell count is zero, add 0.5 to all cells of the
        affected table(s).

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.

    Raises
    ------
    ValueError
        If the tables are not 2x2 or if any cell count is negative or not
        finite.

    Notes
    -----
    These results are based on a sampling model in which the units are
    independent both within and between strata.

    The input tables are interpreted as follows:
    * row 0 represents the compared group,
    * row 1 represents the reference group,
    * column 0 represents the event,
    * column 1 represents the non-event.

    The pooled risk ratio and odds ratio compare the risk and odds,
    respectively, in row 0 with those in row 1. The pooled risk
    difference is the Mantel-Haenszel estimate of a common risk
    difference, with the within-stratum differences defined as the
    risk in row 0 minus the risk in row 1.

    When events are absent from one group across all strata, the pooled
    odds ratio and risk ratio may be zero or infinite. When events are
    absent from both groups across all strata, these ratios are
    undefined. Their logarithms, standard errors, and confidence
    intervals may consequently contain infinite or undefined values.
    These calculations may also generate NumPy RuntimeWarnings.

    .. versionchanged:: 0.16.0

       Complex ``tables`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    def __init__(self, tables, shift_zeros=False):

        if isinstance(tables, np.ndarray):
            tables = _check_complex(tables, "tables")
        else:
            # a list of 2x2 tables, which as an array would be read as 2x2xn
            tables = list(_check_complex(tables, "tables"))
        if isinstance(tables, np.ndarray):
            sp = tables.shape
            if (len(sp) != 3) or (sp[0] != 2) or (sp[1] != 2):
                raise ValueError("If an ndarray, argument must be 2x2xn")
            table = tables * 1.0  # use atleast float dtype
        else:
            if any(np.asarray(x).shape != (2, 2) for x in tables):
                m = "If `tables` is a list, all of its elements should be 2x2"
                raise ValueError(m)
            # the rows and the columns of the tables are paired
            names = [f"tables[{i}]" for i in range(len(tables))]
            for axis in (1, 0):
                tables = match_by_labels(
                    *tables, names=names, func="StratifiedTable", axis=axis
                ).arrays

            # Create a data cube
            table = np.dstack(tables).astype(np.float64)

        shift_zeros = bool_like(shift_zeros, "shift_zeros")
        if shift_zeros:
            zx = (table == 0).sum(0).sum(0)
            ix = np.flatnonzero(zx > 0)
            if len(ix) > 0:
                table = table.copy()
                table[:, :, ix] += 0.5

        _check_cell_counts(table)

        self.table = table

        self._cache = {}

        # Quantities to precompute.  Table entries are [[a, b], [c,
        # d]], 'ad' is 'a * d', 'apb' is 'a + b', 'dma' is 'd - a',
        # etc.
        self._apb = table[0, 0, :] + table[0, 1, :]
        self._apc = table[0, 0, :] + table[1, 0, :]
        self._bpd = table[0, 1, :] + table[1, 1, :]
        self._cpd = table[1, 0, :] + table[1, 1, :]
        self._ad = table[0, 0, :] * table[1, 1, :]
        self._bc = table[0, 1, :] * table[1, 0, :]
        self._apd = table[0, 0, :] + table[1, 1, :]
        self._dma = table[1, 1, :] - table[0, 0, :]
        self._n = table.sum(0).sum(0)

    @classmethod
    def from_data(cls, var1, var2, strata, data):
        """
        Construct a StratifiedTable object from data

        Parameters
        ----------
        var1 : int or str
            The column index or name of `data` specifying the variable
            defining the rows of the contingency table.  The variable
            must have only two distinct values.
        var2 : int or str
            The column index or name of `data` specifying the variable
            defining the columns of the contingency table.  The variable
            must have only two distinct values.
        strata : int or str
            The column index or name of `data` specifying the variable
            defining the strata.
        data : array_like
            The raw data. The table of each stratum is the cross-table of
            the columns `var1` and `var2`. If `data` is a DataFrame, then
            `var1`, `var2` and `strata` are column names, otherwise they
            are column positions.

            .. versionchanged:: 0.16.0

               Data that is not a DataFrame uses the columns at the positions
               `var1`, `var2` and `strata`. Before, only the positions
               0, 1 and 2 in this order were used correctly. Other positions
               gave the tables of the wrong columns, for example transposed
               tables for ``var1=1, var2=0``, or raised an error. Lists are
               accepted.

        Returns
        -------
        StratifiedTable
        """

        if not isinstance(data, pd.DataFrame):
            data = np.asarray(data)
            data1 = pd.DataFrame(
                {var1: data[:, var1], var2: data[:, var2], strata: data[:, strata]}
            )
        else:
            data1 = data[[var1, var2, strata]]

        gb = data1.groupby(strata).groups
        tables = []
        for g in gb:
            ii = gb[g]
            tab = pd.crosstab(data1.loc[ii, var1], data1.loc[ii, var2])
            if (tab.shape != np.r_[2, 2]).any():
                msg = "Invalid table dimensions"
                raise ValueError(msg)
            tables.append(np.asarray(tab))

        return cls(tables)

    def test_null_odds(self, correction=False):
        """
        Test that all tables have odds ratio equal to 1

        This is the 'Mantel-Haenszel' test.

        Parameters
        ----------
        correction : bool, optional
            If True, use the continuity correction when calculating the
            test statistic. The correction of
            0.5 is applied only if ``|sum(a - E(a))| >= 0.5``, where the sum
            is over the strata and ``E(a)`` is the expected count of the
            upper left cell under the null hypothesis. Otherwise the
            statistic is not corrected.

            .. versionchanged:: 0.16.0

               The correction is no longer applied if ``|sum(a - E(a))|`` is
               smaller than 0.5. Previously ``min(0.5, |sum(a - E(a))|)`` was
               subtracted, which changed the statistic and p-value in this
               case. If the variance is zero, the statistic and p-value
               are now nan instead of inf and 0 when the correction is used.

            .. deprecated:: 0.16.0

               A value that is not a bool, such as "False", which counts as True,
               gives a ``FutureWarning`` and will raise a ``TypeError`` in
               statsmodels 0.18.

        Returns
        -------
        Bunch
            A bunch containing the chi^2 test statistic and p-value.
        """

        statistic = np.sum(self.table[0, 0, :] - self._apb * self._apc / self._n)
        statistic = np.abs(statistic)
        # The continuity correction must not overshoot zero; as in R's
        # mantelhaen.test it is only applied if |sum(a - E(a))| >= 0.5
        correction = bool_like(correction, "correction")
        if correction and statistic >= 0.5:
            statistic -= 0.5
        statistic = statistic**2
        denom = self._apb * self._apc * self._bpd * self._cpd
        denom /= self._n**2 * (self._n - 1)
        denom = np.sum(denom)
        statistic /= denom

        # df is always 1
        # 1 - stats.chi2.cdf(statistic, 1) loses the upper tail
        pvalue = chi2_sf(statistic, 1)

        b = _Bunch()
        b.statistic = statistic
        b.pvalue = pvalue

        return b

    @cache_readonly
    def oddsratio_pooled(self):
        """
        The pooled odds ratio

        The value is an estimate of a common odds ratio across all of the
        stratified tables.
        """
        odds_ratio = np.sum(self._ad / self._n) / np.sum(self._bc / self._n)
        return odds_ratio

    @cache_readonly
    def logodds_pooled(self):
        """
        Returns the logarithm of the pooled odds ratio

        See oddsratio_pooled for more information.
        """
        return np.log(self.oddsratio_pooled)

    @cache_readonly
    def riskratio_pooled(self):
        """Estimate of the pooled risk ratio"""

        acd = self.table[0, 0, :] * self._cpd
        cab = self.table[1, 0, :] * self._apb

        rr = np.sum(acd / self._n) / np.sum(cab / self._n)
        return rr

    @cache_readonly
    def logriskratio_pooled(self):
        """
        Returns the logarithm of the pooled risk ratio.

        Notes
        -----
        .. versionadded:: 0.16.0
        """
        return np.log(self.riskratio_pooled)

    @cache_readonly
    def riskdiff_pooled(self):
        """
        Estimate of the pooled risk difference.

        The estimate is the Mantel-Haenszel estimate of the common
        risk difference across the stratified tables.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        rd = (
            np.sum((self._ad - self._bc) / self._n)
            / np.sum(self._apb * self._cpd / self._n)
        )
        return rd

    @cache_readonly
    def logodds_pooled_se(self):
        """
        Estimated standard error of the pooled log odds ratio.

        Based on work by:

        J. Robins, N. Breslow, S. Greenland. "Estimators of the
        Mantel-Haenszel Variance Consistent in Both Sparse Data and
        Large-Strata Limiting Models." Biometrics 42, no. 2 (1986): 311-23.
        """

        adns = np.sum(self._ad / self._n)
        bcns = np.sum(self._bc / self._n)
        lor_va = np.sum(self._apd * self._ad / self._n**2) / adns**2
        mid = self._apd * self._bc / self._n**2
        mid += (1 - self._apd / self._n) * self._ad / self._n
        mid = np.sum(mid)
        mid /= adns * bcns
        lor_va += mid
        lor_va += np.sum((1 - self._apd / self._n) * self._bc / self._n) / bcns**2
        lor_va /= 2
        lor_se = np.sqrt(lor_va)
        return lor_se

    @_returns_python_scalars
    def logodds_pooled_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the pooled log odds ratio.

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the
            interval.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.

        Returns
        -------
        lcb : float
            The lower confidence limit.
        ucb : float
            The upper confidence limit.

        Notes
        -----
        .. versionchanged:: 0.16.0
           The `alpha` argument must satisfy ``0 < alpha < 1``. Values
           outside of [0, 1] now raise ``ValueError``.

        .. deprecated:: 0.16.0

           0 and 1, and an array of several `alpha` values, give a
           ``FutureWarning``. They will raise in statsmodels 0.18.
        """

        _ = string_like(method, "method", options=("normal",))
        if (
            isinstance(alpha, (np.ndarray, pd.Series))
            and alpha.size > 1
            and alpha.dtype.kind == "f"
            and np.all((alpha > 0) & (alpha < 1))
        ):
            warnings.warn(
                "An array of alpha values is deprecated and will raise a "
                "TypeError in statsmodels 0.18. One interval is returned for "
                "each value. Call the method once for each alpha.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            alpha = np.asarray(alpha)
        else:
            alpha = float_like(alpha, "alpha")

        lor = np.log(self.oddsratio_pooled)
        lor_se = self.logodds_pooled_se
        _check_confint_alpha(alpha, lor, lor_se)

        f = -norm_ppf(alpha / 2)

        lcb = lor - f * lor_se
        ucb = lor + f * lor_se

        return lcb, ucb

    @_returns_python_scalars
    def oddsratio_pooled_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the pooled odds ratio.

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the
            interval.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.

        Returns
        -------
        lcb : float
            The lower confidence limit.
        ucb : float
            The upper confidence limit.

        Notes
        -----
        .. versionchanged:: 0.16.0
           The `alpha` argument must satisfy ``0 < alpha < 1``. Values
           outside of [0, 1] now raise ``ValueError``.

        .. deprecated:: 0.16.0

           0 and 1, and an array of several `alpha` values, give a
           ``FutureWarning``. They will raise in statsmodels 0.18.
        """

        _ = string_like(method, "method", options=("normal",))
        lcb, ucb = self.logodds_pooled_confint(alpha, method=method)
        lcb = np.exp(lcb)
        ucb = np.exp(ucb)
        return lcb, ucb

    def test_equal_odds(self, adjust=False):
        """
        Test that all odds ratios are identical.

        This is the 'Breslow-Day' testing procedure.

        Parameters
        ----------
        adjust : bool, optional
            Use the 'Tarone' adjustment to achieve the chi^2
            asymptotic distribution.

            .. deprecated:: 0.16.0

               A value that is not a bool, such as "False", which counts as True,
               gives a ``FutureWarning`` and will raise a ``TypeError`` in
               statsmodels 0.18.

        Returns
        -------
        Bunch
            A bunch with attributes

            * statistic : float
                The chi^2 test statistic.
            * pvalue : float
                The p-value for the test.

        Notes
        -----
        The statistic is computed from the fitted cell counts of each stratum
        given the pooled (Mantel-Haenszel) odds ratio.

        If a stratum has a row or column total of zero, the statistic and the
        p-value are NaN.

        .. versionchanged:: 0.16.0

           The test can be computed if the pooled odds ratio is exactly 1,
           where it was NaN before. The fitted counts are computed in a way
           that avoids a loss of precision if the pooled odds ratio is close
           to 1 or some fitted counts are small. Results can differ from
           those of earlier versions by a relative amount of about 1e-12, and
           by more for tables where the earlier calculation lost precision.
        """

        adjust = bool_like(adjust, "adjust")
        table = self.table

        r = self.oddsratio_pooled
        statistic = _breslow_day_statistic(table, r, adjust)
        if statistic is None:
            # Preserve existing behavior outside the finite computable domain.
            a = 1 - r
            b = r * (self._apb + self._apc) + self._dma
            c = -r * self._apb * self._apc

            # Expected value of first cell
            dr = np.sqrt(b**2 - 4 * a * c)
            e11 = (-b + dr) / (2 * a)

            # Variance of the first cell
            v11 = (
                1 / e11
                + 1 / (self._apc - e11)
                + 1 / (self._apb - e11)
                + 1 / (self._dma + e11)
            )
            v11 = 1 / v11

            statistic = np.sum((table[0, 0, :] - e11) ** 2 / v11)

            if adjust:
                adj = table[0, 0, :].sum() - e11.sum()
                adj = adj**2
                adj /= np.sum(v11)
                statistic -= adj

        # 1 - stats.chi2.cdf(statistic, df) loses the upper tail
        pvalue = chi2_sf(statistic, table.shape[2] - 1)

        b = _Bunch()
        b.statistic = statistic
        b.pvalue = pvalue

        return b

    @cache_readonly
    def logriskratio_pooled_se(self):
        """
        Estimated standard error of the pooled log risk ratio.

        The standard error is based on the Greenland-Robins variance
        estimator:
        S. Greenland, J.M. Robins "Estimation of a Common Effect Parameter
        from Sparse Follow-Up Data". Biometrics 41, no. 1 (1985): 55-68.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        acdns = np.sum(self.table[0, 0, :] * self._cpd / self._n)
        cabns = np.sum(self.table[1, 0, :] * self._apb / self._n)

        rr_va = (
            self._apb * self._cpd * self._apc
            - self.table[0, 0, :] * self.table[1, 0, :] * self._n
        )
        rr_va = np.sum(rr_va / self._n**2)
        rr_va /= acdns * cabns

        return np.sqrt(rr_va)

    @_returns_python_scalars
    def logriskratio_pooled_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the pooled log risk ratio.

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the
            interval.
        method : {"normal"}, optional
            The method for producing the confidence interval. Currently
            must be 'normal' which uses the normal approximation.

        Returns
        -------
        lcb : float
            The lower confidence limit.
        ucb : float
            The upper confidence limit.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        _ = string_like(method, "method", options=("normal",))
        alpha = float_like(alpha, "alpha")

        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

        f = -norm_ppf(alpha / 2)

        lcb = self.logriskratio_pooled - f * self.logriskratio_pooled_se
        ucb = self.logriskratio_pooled + f * self.logriskratio_pooled_se

        return lcb, ucb

    @_returns_python_scalars
    def riskratio_pooled_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the pooled risk ratio.

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the
            interval.
        method : {"normal"}, optional
            The method for producing the confidence interval. Currently
            must be 'normal' which uses the normal approximation.

        Returns
        -------
        lcb : float
            The lower confidence limit.
        ucb : float
            The upper confidence limit.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        lcb, ucb = self.logriskratio_pooled_confint(alpha, method=method)
        lcb = np.exp(lcb)
        ucb = np.exp(ucb)
        return lcb, ucb

    @cache_readonly
    def riskdiff_pooled_se(self):
        """
        Estimated standard error of the pooled risk difference.

        The variance is estimated using the Sato variance estimator
        for the Mantel-Haenszel common risk difference:
        T. Sato. "On the variance estimator for the Mantel-Haenszel
        risk difference". Biometrics, 45, no. 4 (1989): 1323-1324.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        w = self._apb * self._cpd / self._n

        ph = (
            self._apb**2 * self.table[1, 0, :]
            - self._cpd**2 * self.table[0, 0, :]
            + self._apb * self._cpd * (self._cpd - self._apb) / 2
        ) / self._n**2

        qh = (self._ad + self._bc) / (2 * self._n)

        rd_var = (
            self.riskdiff_pooled * np.sum(ph) + np.sum(qh)
        ) / np.sum(w)**2

        return np.sqrt(rd_var)

    @_returns_python_scalars
    def riskdiff_pooled_confint(self, alpha=0.05, method="normal"):
        """
        A confidence interval for the pooled risk difference.

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the
            interval.
        method : {"normal"}, optional
            The method for producing the confidence interval. Currently
            must be 'normal', which uses the normal approximation.

        Returns
        -------
        lcb : float
            The lower confidence limit.
        ucb : float
            The upper confidence limit.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        _ = string_like(method, "method", options=("normal",))
        alpha = float_like(alpha, "alpha")

        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

        f = -norm_ppf(alpha / 2)

        rd = self.riskdiff_pooled
        rd_se = self.riskdiff_pooled_se

        lcb = rd - f * rd_se
        ucb = rd + f * rd_se

        return lcb, ucb

    def test_riskdiff_pooled(self):
        """
        Test that the pooled risk difference is equal to 0.

        This is the Mantel-Haenszel test for the common risk difference.

        Returns
        -------
        Bunch
            A bunch containing the z test statistic and p-value.

        Notes
        -----
        .. versionadded:: 0.16.0
        """

        statistic = np.divide(self.riskdiff_pooled, self.riskdiff_pooled_se)
        pvalue = 2 * norm_cdf(-np.abs(statistic))

        b = _Bunch()
        b.statistic = statistic
        b.pvalue = pvalue

        return b

    def summary(self, alpha=0.05, float_format="%.3f", method="normal"):
        """
        A summary of all the main results

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the nominal coverage probability of the
            confidence intervals.
        float_format : str, optional
            Used for formatting numeric values in the summary.
        method : {"normal"}, optional
            The method for producing the confidence interval.  Currently
            must be 'normal' which uses the normal approximation.

        Notes
        -----
        .. versionchanged:: 0.16.0
           Added rows for the pooled risk ratio, pooled log risk ratio, and
           pooled risk difference. The `alpha` argument must satisfy
           ``0 < alpha < 1``. Values equal to 0 or 1, as well as values
           outside this interval, now raise ``ValueError``.
        """

        _ = string_like(method, "method", options=("normal",))

        def fmt(x):
            if isinstance(x, str):
                return x
            return float_format % x

        co_lcb, co_ucb = self.oddsratio_pooled_confint(alpha=alpha, method=method)
        clo_lcb, clo_ucb = self.logodds_pooled_confint(alpha=alpha, method=method)
        cr_lcb, cr_ucb = self.riskratio_pooled_confint(alpha=alpha, method=method)
        clr_lcb, clr_ucb = self.logriskratio_pooled_confint(alpha=alpha, method=method)
        cd_lcb, cd_ucb = self.riskdiff_pooled_confint(alpha=alpha, method=method)
        headers = ["Estimate", "LCB", "UCB"]
        stubs = [
            "Pooled odds",
            "Pooled log odds",
            "Pooled risk ratio",
            "Pooled log risk ratio",
            "Pooled risk difference",
            "",
        ]
        data = [
            [fmt(x) for x in [self.oddsratio_pooled, co_lcb, co_ucb]],
            [fmt(x) for x in [self.logodds_pooled, clo_lcb, clo_ucb]],
            [fmt(x) for x in [self.riskratio_pooled, cr_lcb, cr_ucb]],
            [fmt(x) for x in [self.logriskratio_pooled, clr_lcb, clr_ucb]],
            [fmt(x) for x in [self.riskdiff_pooled, cd_lcb, cd_ucb]],
            ["", "", ""],
        ]
        tab1 = iolib.SimpleTable(
            data, headers, stubs, data_aligns="r", table_dec_above=""
        )

        headers = ["Statistic", "P-value", "   "]
        stubs = ["Test of OR=1", "Test constant OR", "Test of risk_diff=0"]
        rslt1 = self.test_null_odds()
        rslt2 = self.test_equal_odds()
        rslt3 = self.test_riskdiff_pooled()
        data = [
            [fmt(x) for x in [rslt1.statistic, rslt1.pvalue, "    "]],
            [fmt(x) for x in [rslt2.statistic, rslt2.pvalue, "    "]],
            [fmt(x) for x in [rslt3.statistic, rslt3.pvalue, "    "]]
        ]
        tab2 = iolib.SimpleTable(data, headers, stubs, data_aligns="r")
        tab1.extend(tab2)

        headers = [" ", " ", " "]
        stubs = ["Number of tables", "Min n", "Max n", "Avg n", "Total n"]
        ss = self.table.sum(0).sum(0)
        data = [
            [f"{self.table.shape[2]:d}", "", ""],
            [f"{int(min(ss)):d}", "", ""],
            [f"{int(max(ss)):d}", "", ""],
            [f"{np.mean(ss):.0f}", "", ""],
            [f"{int(sum(ss)):d}", "", ""],
        ]
        tab3 = iolib.SimpleTable(data, headers, stubs, data_aligns="r")
        tab1.extend(tab3)

        return tab1


def mcnemar(table, exact=True, correction=True):
    """
    McNemar test of homogeneity

    Parameters
    ----------
    table : array_like
        A 2x2 contingency table.
    exact : bool, optional
        If exact is True, then the binomial distribution will be used.
        If exact is False, then the chisquare distribution will be
        used, which is the approximation to the distribution of the
        test statistic for large sample sizes.

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.
    correction : bool, optional
        If True, then a continuity correction is used for the chisquare
        distribution (if exact is False.) The
        correction is not applied if the two off-diagonal counts are equal.

        .. versionchanged:: 0.16.0

           The correction is no longer applied if the two off-diagonal counts
           are equal. Previously the statistic was ``1 / (n1 + n2)`` for
           equal counts, and ``inf`` with a p-value of 0 if both are 0.

        .. deprecated:: 0.16.0

           A value that is not a bool, such as "False", which counts as True,
           gives a ``FutureWarning`` and will raise a ``TypeError`` in
           statsmodels 0.18.

    Returns
    -------
    Bunch
        A bunch with attributes

        * statistic : float
            The test statistic is the chisquare statistic if exact is
            False. If the exact binomial distribution is used, then this
            contains the min(n1, n2), where n1, n2 are cases that are zero
            in one sample but one in the other sample.
        * pvalue : float
            p-value of the null hypothesis of equal marginal distributions.

    Raises
    ------
    ValueError
        If the table is not a 2x2 table, if any cell count is negative or not
        finite, or if ``exact`` is True and the off-diagonal counts do not
        add up to an integer.

    Notes
    -----
    This is a special case of Cochran's Q test, and of the homogeneity
    test. The results when the chisquare distribution is used are
    identical, except for continuity correction.

    If both off-diagonal counts are 0, there is nothing to test. The
    statistic and the p-value are nan (0 / 0) if exact is False,
    with or without the correction, and the p-value is 1 if exact is True.

    The test does not use the diagonal cells.

    .. deprecated:: 0.16.0

       nan in a diagonal cell gives a ``FutureWarning`` and will raise a
       ``ValueError`` in statsmodels 0.18.
    """

    exact = bool_like(exact, "exact")
    correction = bool_like(correction, "correction")
    table = _make_df_square(table)
    table = array_like(table, "table", shape=(None, None))
    if table.shape != (2, 2):
        raise ValueError(
            "mcnemar requires a 2x2 contingency table, but the input has "
            f"shape {table.shape}. For a larger square table, use "
            "SquareTable.symmetry (Bowker's test of symmetry), which "
            "generalizes McNemar's test to k x k tables."
        )
    # the test does not use the diagonal, nan there is still accepted
    nan_diagonal = np.isnan(table) & np.eye(2, dtype=bool)
    _check_cell_counts(table[~nan_diagonal])
    if nan_diagonal.any():
        warnings.warn(
            "nan in a diagonal cell is deprecated and will raise a ValueError "
            "in statsmodels 0.18. The test does not use the diagonal. Replace "
            "the nan with 0.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    n1, n2 = table[0, 1], table[1, 0]

    if exact:
        statistic = np.minimum(n1, n2)
        # binom is symmetric with p=0.5
        # SciPy 1.7+ requires int arguments
        int_sum = int(n1 + n2)
        if int_sum != (n1 + n2):
            raise ValueError("exact can only be used with tables containing integers.")
        pvalue = stats.binom.cdf(statistic, int_sum, 0.5) * 2
        pvalue = np.minimum(pvalue, 1)  # limit to 1 if n1==n2
    else:
        # no correction for equal counts, |n1 - n2| - 1 would be negative
        corr = int(correction and n1 != n2)  # convert bool to 0 or 1
        statistic = (np.abs(n1 - n2) - corr) ** 2 / (1.0 * (n1 + n2))
        df = 1
        pvalue = chi2_sf(statistic, df)

    b = _Bunch()
    b.statistic = statistic
    b.pvalue = pvalue
    return b


class CochransQResult(NamedTuple):
    """
    Result of :func:`cochrans_q`.

    Parameters
    ----------
    statistic : float
        Test statistic.
    pvalue : float
        p-value from the chisquare distribution.
    df : int
        Degrees of freedom of the chisquare distribution.
    """

    statistic: float
    pvalue: float
    df: int


@_returns_python_scalars
def cochrans_q(x, return_object=None):
    """
    Cochran's Q test for identical binomial proportions

    Parameters
    ----------
    x : array_like, 2d (N, k)
        data with N cases and k variables
    return_object : bool, optional
        No longer used. ``cochrans_q`` always returns a
        ``CochransQResult``, which supports both the attribute access of the
        bunch that ``return_object=True`` used to produce and the positional
        unpacking of the ``(statistic, pvalue, df)`` tuple that
        ``return_object=False`` used to produce.

        .. deprecated:: 0.15.0

            ``return_object`` no longer affects the return value and will be
            removed in statsmodels 0.17.0. Passing it raises a
            ``FutureWarning``; simply stop passing it.

    Returns
    -------
    CochransQResult
        A NamedTuple with fields:

        statistic : float
            test statistic
        pvalue : float
            pvalue from the chisquare distribution
        df : int
            degrees of freedom of the chisquare distribution

        ``CochransQResult`` unpacks and indexes exactly like the
        ``(statistic, pvalue, df)`` tuple that ``return_object=False``
        returned, and exposes the same ``statistic``, ``pvalue`` and ``df``
        attributes as the bunch that ``return_object=True`` returned. See
        :class:`~statsmodels.stats.contingency_tables.CochransQResult`.

    Raises
    ------
    ValueError
        If `x` has fewer than 2 columns.

        .. versionchanged:: 0.16.0

           Before, a single column gave a statistic and p-value of nan
           with a RuntimeWarning.

    Notes
    -----
    Cochran's Q is a k-sample extension of the McNemar test. If there
    are only two groups, then Cochran's Q test and the McNemar test
    are equivalent.

    The procedure tests that the probability of success is the same
    for every group.  The alternative hypothesis is that at least two
    groups have a different probability of success.

    In Wikipedia terminology, rows are blocks and columns are
    treatments.  The number of rows N, should be large for the
    chisquare distribution to be a good approximation.

    The Null hypothesis of the test is that all treatments have the
    same effect.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    https://en.wikipedia.org/wiki/Cochran_test
    SAS Manual for NPAR TESTS
    """
    if return_object is not None:
        warnings.warn(
            "The return_object keyword of cochrans_q no longer changes the "
            "return value and will be removed in statsmodels 0.17.0. "
            "cochrans_q now always returns a CochransQResult, which unpacks "
            "as (statistic, pvalue, df) and also exposes .statistic, "
            ".pvalue and .df. Stop passing return_object to silence this "
            "warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    x = array_like(x, "x")
    gruni = np.unique(x)
    N, k = x.shape
    if k < 2:
        raise ValueError(
            "Cochran's Q test compares the proportions of at least 2 "
            f"variables, x must have at least 2 columns, got {k}"
        )
    count_row_success = (x == gruni[-1]).sum(1, float)
    count_col_success = (x == gruni[-1]).sum(0, float)
    count_row_ss = count_row_success.sum()
    count_col_ss = count_col_success.sum()
    assert count_row_ss == count_col_ss  # just a calculation check

    # From the SAS manual
    q_stat = (
        (k - 1)
        * (k * np.sum(count_col_success**2) - count_col_ss**2)
        / (k * count_row_ss - np.sum(count_row_success**2))
    )

    # Note: the denominator looks just like k times the variance of
    # the columns
    # Wikipedia uses a different, but equivalent expression
    # q_stat = (k-1) * (k *  np.sum(count_row_success**2) - count_row_ss**2)
    #         / (k * count_col_ss - np.sum(count_col_success**2))

    df = k - 1
    pvalue = chi2_sf(q_stat, df)

    # CochransQResult replaces both legacy return paths at once: it unpacks
    # as the (statistic, pvalue, df) tuple that return_object=False produced
    # and carries the same attributes as the bunch that return_object=True
    # produced, so a single return covers every caller.
    return CochransQResult(q_stat, pvalue, df)
