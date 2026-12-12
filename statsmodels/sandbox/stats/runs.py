"""runstest

formulas for mean and var of runs taken from SAS manual NPAR tests, also idea
for runstest_1samp and runstest_2samp

Description in NIST handbook and dataplot does not explain their expected
values, or variance

Note:
There are (at least) two definitions of runs used in literature. The classical
definition which is also used here, is that runs are sequences of identical
observations separated by observations with different realizations.
The second definition allows for overlapping runs, or runs where counting a
run is also started after a run of a fixed length of the same kind.


TODO
* add one-sided tests where possible or where it makes sense

"""


import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb

from statsmodels.tools.sm_exceptions import HypothesisTestWarning
from statsmodels.tools.validation import (
    array_like,
    bool_like,
    float_like,
    string_like,
)


class Runs:
    """
    Runs in a binary sequence and the runs test for randomness

    A run is a maximal sequence of equal values, for example ``[0, 0, 1, 0]``
    has the three runs ``[0, 0]``, ``[1]`` and ``[0]``.

    Parameters
    ----------
    x : array_like
        1-dimensional sequence of the values 0 and 1 (or False and True).

    Attributes
    ----------
    x : ndarray
        The sequence, as a float array.
    runstart : ndarray
        The index of the first element of each run, followed by ``len(x)``.
    runs : ndarray
        The length of each run, in the order of the runs.
    runs_sign : ndarray
        The value (0 or 1) of each run.
    runs_pos : ndarray
        The lengths of the runs of ones.
    runs_neg : ndarray
        The lengths of the runs of zeros.
    runs_freqs : ndarray
        The number of runs of each length: ``runs_freqs[k]`` is the number of
        runs of length k.
    n_runs : int
        The number of runs.
    n_pos : int
        The number of ones.
    npo : int
        The number of ones, set by :meth:`runs_test`.
    nne : int
        The number of zeros, set by :meth:`runs_test`.

    See Also
    --------
    runstest_1samp
        Runs test of the values above and below a cutoff.
    runstest_2samp
        Wald-Wolfowitz runs test for two samples.

    Notes
    -----
    This is the classical definition of runs. Other definitions, not used
    here, count overlapping runs, or start counting a new run after a run of
    a fixed length.

    .. versionchanged:: 0.16.0

       ``x`` can be any array_like, for example a list, a pandas Series or a
       one-column DataFrame; a list used to raise a ``TypeError``. An empty
       ``x`` and an ``x`` with values other than 0 and 1 (including NaN)
       raise a ``ValueError``; they used to give a meaningless result.

    """

    def __init__(self, x):
        x = array_like(x, "x", ndim=1)
        if x.shape[0] == 0:
            raise ValueError("x must not be empty")
        if not ((x == 0) | (x == 1)).all():
            raise ValueError("x must contain only the values 0 and 1")
        self.x = x

        self.runstart = runstart = np.nonzero(np.diff(np.r_[[-np.inf], x, [np.inf]]))[0]
        self.runs = runs = np.diff(runstart)
        self.runs_sign = runs_sign = x[runstart[:-1]]
        self.runs_pos = runs[runs_sign == 1]
        self.runs_neg = runs[runs_sign == 0]
        self.runs_freqs = np.bincount(runs)
        self.n_runs = len(self.runs)
        self.n_pos = (x == 1).sum()

    def runs_test(self, correction=True):
        """
        Runs test for randomness of the sequence

        Tests the null hypothesis that, given the number of zeros and ones,
        every ordering of the sequence is equally likely, against too few or
        too many runs (two-sided).

        Parameters
        ----------
        correction : bool, optional
            If True (default) and the sequence has fewer than 50 elements,
            the continuity correction moves the difference between the
            number of runs and its mean 0.5 towards zero, or to zero if it
            is at most 0.5 in absolute value. If False, no correction is
            used.

            .. versionchanged:: 0.16.0

               A difference smaller than 0.5 in absolute value gives a test
               statistic of 0 and a p-value of 1. 0.5 used to be added to
               it, which gave a nonzero statistic and a p-value below 1.

        Returns
        -------
        z_stat : float
            The test statistic, asymptotically standard normal under the null
            hypothesis.
        pvalue : float
            The two-sided p-value from the standard normal distribution.

        Notes
        -----
        With :math:`n_0` zeros, :math:`n_1` ones and :math:`n = n_0 + n_1`,
        the number of runs :math:`R` has under the null hypothesis the mean
        and variance

        .. math::

           \\mu = 1 + \\frac{2 n_0 n_1}{n}, \\qquad
           \\sigma^2 = \\frac{2 n_0 n_1 (2 n_0 n_1 - n)}{n^2 (n - 1)},

        and the test statistic is :math:`z = (R - \\mu) / \\sigma`, with the
        continuity correction applied to :math:`R - \\mu` if it is used.

        If the sequence is a single run (all values are equal), the variance
        is zero. The p-value is then twice the probability ``0.5 ** (n - 1)``
        that n independent fair Bernoulli trials form a single run, and z is
        the standard normal quantile of half of the p-value.

        .. versionchanged:: 0.16.0

           A ``correction`` that is not a bool (or the integer 0 or 1) is
           deprecated.

        """
        correction = bool_like(correction, "correction")
        self.npo = npo = (self.runs_pos).sum()
        self.nne = nne = (self.runs_neg).sum()

        n_r = self.n_runs
        n = npo + nne
        if n_r == 1:
            pval = 1 / (2.0 ** (min(n, 1024) - 1))
            z = -stats.norm.isf(pval)
            return z, pval * 2
        npn = npo * nne
        rmean = 2.0 * npn / n + 1
        rvar = 2.0 * npn * (2.0 * npn - n) / n**2.0 / (n - 1.0)
        rstd = np.sqrt(rvar)
        rdemean = n_r - rmean
        if n >= 50 or not correction:
            z = rdemean
        elif rdemean > 0.5:
            z = rdemean - 0.5
        elif rdemean < -0.5:
            z = rdemean + 0.5
        else:
            z = 0.0

        z /= rstd
        pval = 2 * stats.norm.sf(np.abs(z))
        return z, pval


def runstest_1samp(x, cutoff="mean", correction=True):
    """
    Runs test for randomness of the values above and below a cutoff

    Parameters
    ----------
    x : array_like
        1-dimensional numeric data. Must not contain NaN.
    cutoff : {"mean", "median"} or float, optional
        The cutoff that splits the data into large and small values: the mean
        (default) or the median of x, or a number.
    correction : bool, optional
        If True (default) and x has fewer than 50 elements, the continuity
        correction moves the difference between the number of runs and its
        mean 0.5 towards zero, or to zero if it is at most 0.5 in absolute
        value. If False, no correction is used.

        .. versionchanged:: 0.16.0

           A difference smaller than 0.5 in absolute value gives a test
           statistic of 0 and a p-value of 1. 0.5 used to be added to it,
           which gave a nonzero statistic and a p-value below 1.

    Returns
    -------
    z_stat : float
        The test statistic, asymptotically standard normal under the null
        hypothesis.
    pvalue : float
        The two-sided p-value from the standard normal distribution.

    See Also
    --------
    Runs
        Runs in a binary sequence and the runs test.
    runstest_2samp
        Wald-Wolfowitz runs test for two samples.

    Notes
    -----
    The values at or above the cutoff are coded as 1 and the values below it
    as 0, and :meth:`Runs.runs_test` tests the null hypothesis that every
    ordering of this binary sequence is equally likely. Too few runs
    indicate positive dependence (for example, a trend or positive
    autocorrelation), too many runs negative dependence.

    .. versionchanged:: 0.16.0

       The arguments are validated. ``x`` can be a one-column DataFrame or
       an array of shape (n, 1). An empty ``x`` and NaN in ``x`` raise a
       ``ValueError`` instead of returning a meaningless result, and a bool
       ``cutoff`` raises a ``TypeError``. A ``correction`` that is not a
       bool (or the integer 0 or 1) is deprecated.

    """

    x = array_like(x, "x")
    if x.shape[0] == 0:
        raise ValueError("x must not be empty")
    if np.isnan(x).any():
        raise ValueError("x must not contain missing values (NaN)")
    if isinstance(cutoff, str):
        cutoff = string_like(cutoff, "cutoff", options=("mean", "median"), lower=False)
    if cutoff == "mean":
        cutoff = np.mean(x)
    elif cutoff == "median":
        cutoff = np.median(x)
    else:
        cutoff = float_like(cutoff, "cutoff")
    xindicator = (x >= cutoff).astype(int)
    return Runs(xindicator).runs_test(correction=correction)


def runstest_2samp(x, y=None, groups=None, correction=True):
    """
    Wald-Wolfowitz runs test for two samples

    This tests whether two samples come from the same distribution.

    Parameters
    ----------
    x : array_like
        1-dimensional numeric data: the first sample if y is given, otherwise
        the observations of both samples, with their group labels in groups.
        Must not contain NaN.
    y : array_like, optional
        1-dimensional numeric data, the second sample. Must not contain NaN.
    groups : array_like, optional
        The group label of each observation in x, if the data of both samples
        are in x. It must have exactly two distinct values, the same length as
        x and no missing values. It is not used if y is given.

        .. versionchanged:: 0.16.0

           Any two distinct labels are accepted, for example 1 and 2, or
           strings. Labels other than 0 and 1 used to give a wrong result
           or raise an error.
    correction : bool, optional
        If True (default) and there are fewer than 50 observations in the two
        samples together, the continuity correction moves the difference
        between the number of runs and its mean 0.5 towards zero, or to zero
        if it is at most 0.5 in absolute value. If False, no correction is
        used.

        .. versionchanged:: 0.16.0

           A difference smaller than 0.5 in absolute value gives a test
           statistic of 0 and a p-value of 1. 0.5 used to be added to it,
           which gave a nonzero statistic and a p-value below 1.

    Returns
    -------
    z_stat : float
        The test statistic, asymptotically standard normal under the null
        hypothesis.
    pvalue : float
        The two-sided p-value from the standard normal distribution.

    Warns
    -----
    HypothesisTestWarning
        If the observations have ties. See the Notes for how they are
        handled.

    See Also
    --------
    runstest_1samp
        Runs test of the values above and below a cutoff.
    Runs
        Runs in a binary sequence and the runs test.

    Notes
    -----
    The observations of the two samples are sorted together, and
    :meth:`Runs.runs_test` is applied to the sequence of their group labels.
    Too few runs indicate that the distributions differ, for example in
    location or in scale. The test is two-sided.

    The test is intended for continuous distributions. If there are ties,
    the test is computed twice, once with the tied observations of the
    first group sorted after those of the second group and once the other
    way round, and the result with the larger p-value is reported. Both
    orderings keep the tied observations of each group together, so the
    number of runs is close to the smallest number that the ties allow.

    .. versionchanged:: 0.16.0

       Ties issue a ``HypothesisTestWarning``. They used to print
       "ties detected".

    In a short Monte Carlo simulation with normally distributed samples,
    the test was correctly sized with 30 or more observations in each
    group, and conservative (it rejected less often than the nominal level)
    with 10 observations in each group.

    .. versionchanged:: 0.16.0

       The arguments are validated. A ``groups`` that does not have the same
       length as ``x``, NaN in ``x``, ``y`` or ``groups`` and an empty ``y``
       now raise a ``ValueError`` instead of returning a meaningless result
       or raising an unrelated error. Integer data with ties is accepted.
    """
    x = array_like(x, "x", ndim=1)
    correction = bool_like(correction, "correction")
    if y is not None:
        y = array_like(y, "y", ndim=1)
        if x.shape[0] == 0 or y.shape[0] == 0:
            raise ValueError("x and y must not be empty")
        groups = np.concatenate((np.zeros(len(x)), np.ones(len(y))))
        # note reassigning x
        x = np.concatenate((x, y))
        gruni = np.arange(2)
    elif groups is not None:
        groups = array_like(groups, "groups", dtype=None, ndim=1)
        if groups.shape[0] != x.shape[0]:
            raise ValueError("groups must have the same length as x")
        if pd.isna(groups).any():
            raise ValueError("groups must not contain missing values (NaN)")
        gruni = np.unique(groups)
        if gruni.size != 2:  # pylint: disable=E1103
            raise ValueError("not exactly two groups specified")
    else:
        raise ValueError("either y or groups is necessary")
    if np.isnan(x).any():
        raise ValueError("x and y must not contain missing values (NaN)")

    # Runs encodes the two samples as 0 and 1, so map the two actual group
    # labels onto those codes. This also handles non-numeric labels and
    # python lists of labels.
    groups = np.where(groups == gruni[1], 1, 0)
    gruni = np.arange(2)

    xargsort = np.argsort(x)
    # check for ties
    x_sorted = x[xargsort]
    x_diff = np.diff(x_sorted)  # used for detecting and handling ties
    if x_diff.min() == 0:
        warnings.warn(
            "ties detected. The test statistic and p-value are those of the "
            "ordering of the tied observations with the larger p-value.",
            HypothesisTestWarning,
            stacklevel=2,
        )
        x_mindiff = x_diff[x_diff > 0].min()
        eps = x_mindiff / 2.0
        xx = x.copy()  # do not change original, just in case

        xx[groups == gruni[0]] += eps
        xargsort = np.argsort(xx)
        xindicator = groups[xargsort]
        z0, p0 = Runs(xindicator).runs_test(correction=correction)

        xx[groups == gruni[0]] -= eps  # restore xx = x
        xx[groups == gruni[1]] += eps
        xargsort = np.argsort(xx)
        xindicator = groups[xargsort]
        z1, p1 = Runs(xindicator).runs_test(correction=correction)

        idx = np.argmax([p0, p1])
        return [z0, z1][idx], [p0, p1][idx]

    else:
        xindicator = groups[xargsort]
        return Runs(xindicator).runs_test(correction=correction)


def _warn_deprecated(name, replacement=None):
    """Warn that name is deprecated, at the line that calls the caller"""
    if replacement is None:
        msg = (
            f"statsmodels.sandbox.stats.runs.{name} is not used by statsmodels "
            "and is deprecated. It will be removed after statsmodels 0.18 is "
            "released."
        )
    else:
        msg = (
            f"statsmodels.sandbox.stats.runs.{name} is deprecated and will be "
            f"removed after statsmodels 0.18 is released. Use {replacement} "
            "instead."
        )
    warnings.warn(msg, FutureWarning, stacklevel=3)


class TotalRunsProb:
    """class for the probability distribution of total runs

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.runs.TotalRunsProb is not used by
       statsmodels and is deprecated. It will be removed after statsmodels
       0.18 is released.

    This is the exact probability distribution for the (Wald-Wolfowitz)
    runs test. The random variable is the total number of runs if the
    sample has (n0, n1) observations of groups 0 and 1.


    Notes
    -----
    Written as a class so I can store temporary calculations, but I do not
    think it matters much.

    Formulas taken from SAS manual for one-sided significance level.

    Could be converted to a full univariate distribution, subclassing
    scipy.stats.distributions.

    *Status*
    Not verified yet except for mean.



    """

    def __init__(self, n0, n1):
        _warn_deprecated(type(self).__name__)
        self.n0 = n0
        self.n1 = n1
        self.n = n = n0 + n1
        self.comball = comb(n, n1)

    def runs_prob_even(self, r):
        n0, n1 = self.n0, self.n1
        tmp0 = comb(n0 - 1, r // 2 - 1)
        tmp1 = comb(n1 - 1, r // 2 - 1)
        return tmp0 * tmp1 * 2.0 / self.comball

    def runs_prob_odd(self, r):
        n0, n1 = self.n0, self.n1
        k = (r + 1) // 2
        tmp0 = comb(n0 - 1, k - 1)
        tmp1 = comb(n1 - 1, k - 2)
        tmp3 = comb(n0 - 1, k - 2)
        tmp4 = comb(n1 - 1, k - 1)
        return (tmp0 * tmp1 + tmp3 * tmp4) / self.comball

    def pdf(self, r):
        r = np.asarray(r)
        r_isodd = np.mod(r, 2) > 0
        r_odd = r[r_isodd]
        r_even = r[~r_isodd]
        runs_pdf = np.zeros(r.shape)
        runs_pdf[r_isodd] = self.runs_prob_odd(r_odd)
        runs_pdf[~r_isodd] = self.runs_prob_even(r_even)
        return runs_pdf

    def cdf(self, r):
        r_ = np.arange(2, r + 1)
        cdfval = self.runs_prob_even(r_[::2]).sum()
        cdfval += self.runs_prob_odd(r_[1::2]).sum()
        return cdfval


class RunsProb:
    """distribution of success runs of length k or more (classical definition)

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.runs.RunsProb is not used by statsmodels
       and is deprecated. It will be removed after statsmodels 0.18 is
       released. Its method ``pdf_nb`` is a stub that returns None.

    The underlying process is assumed to be a sequence of Bernoulli trials
    of a given length n.

    not sure yet, how to interpret or use the distribution for runs
    of length k or more.

    Musseli also has longest success run, and waiting time distribution
    negative binomial of order k and geometric of order k

    need to compare with Godpole

    need a MonteCarlo function to do some quick tests before doing more


    """

    def __init__(self):
        _warn_deprecated(type(self).__name__)

    def pdf(self, x, k, n, p):
        """distribution of success runs of length k or more

        Parameters
        ----------
        x : float
            count of runs of length n
        k : int
            length of runs
        n : int
            total number of observations or trials
        p : float
            probability of success in each Bernoulli trial

        Returns
        -------
        pdf : float
            probability that x runs of length of k are observed

        Notes
        -----
        not yet vectorized

        References
        ----------
        Muselli 1996, theorem 3
        """

        q = 1 - p
        m = np.arange(x, (n + 1) // (k + 1) + 1)[:, None]
        terms = (
            (-1) ** (m - x)
            * comb(m, x)
            * p ** (m * k)
            * q ** (m - 1)
            * (comb(n - m * k, m - 1) + q * comb(n - m * k, m))
        )
        return terms.sum(0)

    def pdf_nb(self, x, k, n, p):
        pass
        # y = np.arange(m-1, n-mk+1


def median_test_ksample(x, groups):
    """chisquare test for equality of median/location

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.runs.median_test_ksample is deprecated and
       will be removed after statsmodels 0.18 is released. Use
       scipy.stats.median_test(..., correction=False) instead. It is known
       to compute the p-value with the wrong degrees of freedom, 2k - 2
       instead of k - 1 for k groups; the statistic is correct.

    This tests whether all groups have the same fraction of observations
    above the median.

    Parameters
    ----------
    x : array_like
        data values stacked for all groups
    groups : array_like
        group labels or indicator

    Returns
    -------
    stat : float
       test statistic
    pvalue : float
       pvalue from the chisquare distribution
    others ????
       currently some test output, table and expected

    """
    _warn_deprecated(
        "median_test_ksample", "scipy.stats.median_test(..., correction=False)"
    )
    x = np.asarray(x)
    gruni = np.unique(groups)
    xli = [x[groups == group] for group in gruni]
    xmedian = np.median(x)
    counts_larger = np.array([(xg > xmedian).sum() for xg in xli])
    counts = np.array([len(xg) for xg in xli])
    counts_smaller = counts - counts_larger
    nobs = counts.sum()
    n_larger = (x > xmedian).sum()
    n_smaller = nobs - n_larger
    table = np.vstack((counts_smaller, counts_larger))

    # the following should be replaced by chisquare_contingency table
    expected = np.vstack(
        (counts * 1.0 / nobs * n_smaller, counts * 1.0 / nobs * n_larger)
    )

    if (expected < 5).any():
        print(
            "Warning: There are cells with less than 5 expected "
            "observations. The chisquare distribution might not be a good "
            "approximation for the true distribution."
        )

    # check ddof
    return stats.chisquare(table.ravel(), expected.ravel(), ddof=1), table, expected
