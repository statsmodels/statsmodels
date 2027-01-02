"""
Deprecated location of the runs tests

.. deprecated:: 0.16.0

   Runs, runstest_1samp and runstest_2samp have moved to statsmodels.stats.runs.
   Importing them from here is deprecated and stops working in statsmodels 0.18.0.
   TotalRunsProb, RunsProb and median_test_ksample are deprecated. All of these
   names warn when they are accessed here.
"""

import warnings

import numpy as np
from scipy import stats
from scipy.special import comb

from statsmodels._deprecated_names import NO_PUBLIC_VALIDATION, deprecated_getattr
from statsmodels.stats import runs as _runs
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

_MOVED = ("Runs", "runstest_1samp", "runstest_2samp")


class TotalRunsProb:
    """class for the probability distribution of total runs

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.runs.TotalRunsProb is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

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
       and is deprecated. It will be removed in statsmodels 0.18.0.
       Its method ``pdf_nb`` is a stub that returns None.

    The underlying process is assumed to be a sequence of Bernoulli trials
    of a given length n.

    not sure yet, how to interpret or use the distribution for runs
    of length k or more.

    Musseli also has longest success run, and waiting time distribution
    negative binomial of order k and geometric of order k

    need to compare with Godpole

    need a MonteCarlo function to do some quick tests before doing more


    """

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
       will be removed in statsmodels 0.18.0. Use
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


# name: (object, replacement); no replacement for the unused names
_DEPRECATED = {
    "TotalRunsProb": (TotalRunsProb, None),
    "RunsProb": (RunsProb, None),
    "median_test_ksample": (
        median_test_ksample,
        "scipy.stats.median_test(..., correction=False)",
    ),
}
# Not module attributes, so that accessing them goes through __getattr__,
# which warns
del TotalRunsProb, RunsProb, median_test_ksample


# Names that statsmodels 0.15 had, deprecated until 0.18
_removed_name = deprecated_getattr(
    __name__,
    {
        "array_like": (
            "statsmodels.tools._validation.validation:array_like",
            NO_PUBLIC_VALIDATION,
        ),
        "string_like": (
            "statsmodels.tools._validation.validation:string_like",
            NO_PUBLIC_VALIDATION,
        ),
    },
)


def __getattr__(name):
    if name in _MOVED:
        obj = getattr(_runs, name)
        msg = (
            f"statsmodels.sandbox.stats.runs.{name} has moved to "
            f"statsmodels.stats.runs.{name}. The old location is deprecated and "
            "will be removed in statsmodels 0.18.0."
        )
    elif name in _DEPRECATED:
        obj, replacement = _DEPRECATED[name]
        if replacement is None:
            msg = (
                f"statsmodels.sandbox.stats.runs.{name} is not used by "
                "statsmodels and is deprecated. It will be removed in "
                "statsmodels 0.18.0. It has no replacement."
            )
        else:
            msg = (
                f"statsmodels.sandbox.stats.runs.{name} is deprecated and will "
                "be removed in statsmodels 0.18.0. Use "
                f"{replacement} instead."
            )
    else:
        return _removed_name(name)
    warnings.warn(msg, FutureWarning, stacklevel=_stacklevel_outside_statsmodels())
    return obj
