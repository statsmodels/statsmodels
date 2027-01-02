"""
Deprecated location of the multiple comparison code

MultiComparison, TukeyHSDResults and tukeyhsd have moved to
statsmodels.stats.multicomp. Importing them from
statsmodels.sandbox.stats.multicomp is deprecated and stops working in
statsmodels 0.18.0. The other names of this module are deprecated and will
be removed in statsmodels 0.18.0.
"""

from statsmodels.compat.python import lrange

import copy
import math
import warnings

import numpy as np
from scipy import interpolate, stats
from scipy.stats import studentized_range

from statsmodels._deprecated_names import NO_PUBLIC_VALIDATION, deprecated_getattr
from statsmodels.stats import _multicomp
from statsmodels.stats._multicomp import (
    _GroupsStats,
    _simultaneous_ci,
    _varcorrection_pairs_unbalanced,
    _varcorrection_pairs_unequal,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

_MOVED = ("MultiComparison", "TukeyHSDResults", "tukeyhsd")


# Names that statsmodels 0.15 had, deprecated until 0.18
_removed_name = deprecated_getattr(
    __name__,
    {
        "SimpleTable": "statsmodels.iolib.table:SimpleTable",
        "ValueWarning": "statsmodels.tools.sm_exceptions:ValueWarning",
        "c": (
            "statsmodels.sandbox.stats.multicomp:_c",
            "It has no replacement.",
        ),
        "lzip": "statsmodels.compat.python:lzip",
        "res": (
            "statsmodels.sandbox.stats.multicomp:_res",
            "It has no replacement.",
        ),
        "string_like": (
            "statsmodels.tools._validation.validation:string_like",
            NO_PUBLIC_VALIDATION,
        ),
        "utils": "statsmodels.graphics.utils",
    },
)


def __getattr__(name):
    if name in _MOVED:
        warnings.warn(
            f"statsmodels.sandbox.stats.multicomp.{name} has moved to "
            f"statsmodels.stats.multicomp.{name}. The old location is "
            "deprecated and will be removed in statsmodels 0.18.0.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return getattr(_multicomp, name)
    if name in _DEPRECATED_TABLE:
        _warn_deprecated(name, _STUDENTIZED_RANGE_PPF)
        return _DEPRECATED_TABLE[name]
    return _removed_name(name)


def _warn_deprecated(name, replacement=None, module=None):
    if module is None:
        module = "statsmodels.sandbox.stats.multicomp"
    if replacement is None:
        msg = (
            f"{module}.{name} is not used by statsmodels and is deprecated. It "
            "will be removed in statsmodels 0.18.0."
        )
    else:
        msg = (
            f"{module}.{name} is deprecated and will be removed in "
            f"statsmodels 0.18.0. Use {replacement} instead."
        )
    warnings.warn(msg, FutureWarning, stacklevel=_stacklevel_outside_statsmodels())


_STUDENTIZED_RANGE_PPF = "scipy.stats.studentized_range.ppf"

# Table of the studentized range, deprecated
_qcrit = """
  2     3     4     5     6     7     8     9     10
5   3.64 5.70   4.60 6.98   5.22 7.80   5.67 8.42   6.03 8.91   6.33 9.32   6.58 9.67   6.80 9.97   6.99 10.24
6   3.46 5.24   4.34 6.33   4.90 7.03   5.30 7.56   5.63 7.97   5.90 8.32   6.12 8.61   6.32 8.87   6.49 9.10
7   3.34 4.95   4.16 5.92   4.68 6.54   5.06 7.01   5.36 7.37   5.61 7.68   5.82 7.94   6.00 8.17   6.16 8.37
8   3.26 4.75   4.04 5.64   4.53 6.20   4.89 6.62   5.17 6.96   5.40 7.24       5.60 7.47   5.77 7.68   5.92 7.86
9   3.20 4.60   3.95 5.43   4.41 5.96   4.76 6.35   5.02 6.66   5.24 6.91       5.43 7.13   5.59 7.33   5.74 7.49
10  3.15 4.48   3.88 5.27   4.33 5.77   4.65 6.14   4.91 6.43   5.12 6.67       5.30 6.87   5.46 7.05   5.60 7.21
11  3.11 4.39   3.82 5.15   4.26 5.62   4.57 5.97   4.82 6.25   5.03 6.48 5.20 6.67   5.35 6.84   5.49 6.99
12  3.08 4.32   3.77 5.05   4.20 5.50   4.51 5.84   4.75 6.10   4.95 6.32 5.12 6.51   5.27 6.67   5.39 6.81
13  3.06 4.26   3.73 4.96   4.15 5.40   4.45 5.73   4.69 5.98   4.88 6.19 5.05 6.37   5.19 6.53   5.32 6.67
14  3.03 4.21   3.70 4.89   4.11 5.32   4.41 5.63   4.64 5.88   4.83 6.08 4.99 6.26   5.13 6.41   5.25 6.54
15  3.01 4.17   3.67 4.84   4.08 5.25   4.37 5.56   4.59 5.80   4.78 5.99 4.94 6.16   5.08 6.31   5.20 6.44
16  3.00 4.13   3.65 4.79   4.05 5.19   4.33 5.49   4.56 5.72   4.74 5.92 4.90 6.08   5.03 6.22   5.15 6.35
17  2.98 4.10   3.63 4.74   4.02 5.14   4.30 5.43   4.52 5.66   4.70 5.85 4.86 6.01   4.99 6.15   5.11 6.27
18  2.97 4.07   3.61 4.70   4.00 5.09   4.28 5.38   4.49 5.60   4.67 5.79 4.82 5.94   4.96 6.08   5.07 6.20
19  2.96 4.05   3.59 4.67   3.98 5.05   4.25 5.33   4.47 5.55   4.65 5.73 4.79 5.89   4.92 6.02   5.04 6.14
20  2.95 4.02   3.58 4.64   3.96 5.02   4.23 5.29   4.45 5.51   4.62 5.69 4.77 5.84   4.90 5.97   5.01 6.09
24  2.92 3.96   3.53 4.55   3.90 4.91   4.17 5.17   4.37 5.37   4.54 5.54 4.68 5.69   4.81 5.81   4.92 5.92
30  2.89 3.89   3.49 4.45   3.85 4.80   4.10 5.05   4.30 5.24   4.46 5.40 4.60 5.54   4.72 5.65   4.82 5.76
40  2.86 3.82   3.44 4.37   3.79 4.70   4.04 4.93   4.23 5.11   4.39 5.26 4.52 5.39   4.63 5.50   4.73 5.60
60  2.83 3.76   3.40 4.28   3.74 4.59   3.98 4.82   4.16 4.99   4.31 5.13 4.44 5.25   4.55 5.36   4.65 5.45
120   2.80 3.70   3.36 4.20   3.68 4.50   3.92 4.71   4.10 4.87   4.24 5.01 4.36 5.12   4.47 5.21   4.56 5.30
infinity  2.77 3.64   3.31 4.12   3.63 4.40   3.86 4.60   4.03 4.76   4.17 4.88   4.29 4.99   4.39 5.08   4.47 5.16
"""

# The res and c of statsmodels 0.15, deprecated
_res = [line.split() for line in _qcrit.replace("infinity", "9999").split("\n")]
_c = np.array(_res[2:-1]).astype(float)
_ccols = np.arange(2, 11)
_crows = _c[:, 0]
_cv005 = _c[:, 1::2]
_cv001 = _c[:, 2::2]

_DEPRECATED_TABLE = {
    "qcrit": _qcrit,
    "ccols": _ccols,
    "crows": _crows,
    "cv005": _cv005,
    "cv001": _cv001,
}


def _get_tukeyQcrit(k, df, alpha=0.05):
    """interpolated critical values of the table, see get_tukeyQcrit"""
    if alpha == 0.05:
        intp = interpolate.interp1d(_crows, _cv005[:, k - 2])
    elif alpha == 0.01:
        intp = interpolate.interp1d(_crows, _cv001[:, k - 2])
    else:
        raise ValueError("only implemented for alpha equal to 0.01 and 0.05")
    return intp(df)


def get_tukeyQcrit(k, df, alpha=0.05):
    """
    return critical values for Tukey's HSD (Q)

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.get_tukeyQcrit is deprecated and
       will be removed in statsmodels 0.18.0. Use
       scipy.stats.studentized_range.ppf(1 - alpha, k, df) instead. It is
       known to use the last column for k < 2 and to interpolate linearly
       between the 2 decimal values of a table.

    Parameters
    ----------
    k : int in {2, ..., 10}
        number of tests
    df : int
        degrees of freedom of error term
    alpha : {0.05, 0.01}
        type 1 error, 1-confidence level



    not enough error checking for limitations
    """
    _warn_deprecated("get_tukeyQcrit", f"{_STUDENTIZED_RANGE_PPF}(1 - alpha, k, df)")
    return _get_tukeyQcrit(k, df, alpha=alpha)


def get_tukeyQcrit2(k, df, alpha=0.05):
    """
    return critical values for Tukey's HSD (Q)

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.get_tukeyQcrit2 is deprecated and
       will be removed in statsmodels 0.18.0. Use
       scipy.stats.studentized_range.ppf(1 - alpha, k, df) instead.

    Parameters
    ----------
    k : int in {2, ..., 10}
        number of tests
    df : int
        degrees of freedom of error term
    alpha : {0.05, 0.01}
        type 1 error, 1-confidence level



    not enough error checking for limitations
    """
    _warn_deprecated("get_tukeyQcrit2", f"{_STUDENTIZED_RANGE_PPF}(1 - alpha, k, df)")
    return studentized_range.ppf(1 - alpha, k, df)


def get_tukey_pvalue(k, df, q):
    """
    return adjusted p-values for Tukey's HSD

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.get_tukey_pvalue is deprecated and
       will be removed in statsmodels 0.18.0. Use
       scipy.stats.studentized_range.sf(q, k, df) instead.

    Parameters
    ----------
    k : int in {2, ..., 10}
        number of tests
    df : int
        degrees of freedom of error term
    q : scalar, array_like; q >= 0
        quantile value of Studentized Range

    """
    _warn_deprecated("get_tukey_pvalue", "scipy.stats.studentized_range.sf(q, k, df)")
    return studentized_range.sf(q, k, df)


def Tukeythreegene(first, second, third):
    """
    Tukey HSD for three samples

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.Tukeythreegene is deprecated and
       will be removed in statsmodels 0.18.0. Use
       statsmodels.stats.multicomp.pairwise_tukeyhsd instead. It is known to
       give wrong results: the mean squared error and the degrees of freedom
       are wrong and the labels of the decisions are swapped.
    """
    _warn_deprecated("Tukeythreegene", "statsmodels.stats.multicomp.pairwise_tukeyhsd")
    # Performing the Tukey HSD post-hoc test for three genes
    # qwb = xlrd.open_workbook('F:/Lab/bioinformatics/qcrittable.xls')
    # # opening the workbook containing the q crit table
    # qwb.sheet_names()
    # qcrittable = qwb.sheet_by_name(u'Sheet1')

    # means of the three arrays
    firstmean = np.mean(first)
    secondmean = np.mean(second)
    thirdmean = np.mean(third)

    # standard deviations of the threearrays
    firststd = np.std(first)
    secondstd = np.std(second)
    thirdstd = np.std(third)

    # standard deviation squared of the three arrays
    firsts2 = math.pow(firststd, 2)
    seconds2 = math.pow(secondstd, 2)
    thirds2 = math.pow(thirdstd, 2)

    # numerator for mean square error
    mserrornum = firsts2 * 2 + seconds2 * 2 + thirds2 * 2
    # denominator for mean square error
    mserrorden = (len(first) + len(second) + len(third)) - 3
    mserror = mserrornum / mserrorden  # mean square error

    standarderror = math.sqrt(mserror / len(first))
    # standard error, which is square root of mserror and
    # the number of samples in a group

    # various degrees of freedom
    dftotal = len(first) + len(second) + len(third) - 1
    dfgroups = 2
    dferror = dftotal - dfgroups  # noqa: F841

    qcrit = 0.5  # fix arbitrary#qcrittable.cell(dftotal, 3).value
    qcrit = _get_tukeyQcrit(3, dftotal, alpha=0.05)
    # getting the q critical value, for degrees of freedom total and 3 groups

    qtest3to1 = (math.fabs(thirdmean - firstmean)) / standarderror
    # calculating q test statistic values
    qtest3to2 = (math.fabs(thirdmean - secondmean)) / standarderror
    qtest2to1 = (math.fabs(secondmean - firstmean)) / standarderror

    conclusion = []

    # print(qcrit
    print(qtest3to1)
    print(qtest3to2)
    print(qtest2to1)

    # testing all q test statistic values to q critical values
    if qtest3to1 > qcrit:
        conclusion.append("3to1null")
    else:
        conclusion.append("3to1alt")
    if qtest3to2 > qcrit:
        conclusion.append("3to2null")
    else:
        conclusion.append("3to2alt")
    if qtest2to1 > qcrit:
        conclusion.append("2to1null")
    else:
        conclusion.append("2to1alt")

    return conclusion


def catstack(args):
    """
    stack samples and create group labels

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.catstack is deprecated and will be
       removed in statsmodels 0.18.0. Use numpy.concatenate and
       numpy.repeat instead.
    """
    _warn_deprecated("catstack", "numpy.concatenate and numpy.repeat")
    x = np.hstack(args)
    labels = np.hstack([k * np.ones(len(arr)) for k, arr in enumerate(args)])
    return x, labels


def maxzero(x):
    """find all up zero crossings and return the index of the highest

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.maxzero is deprecated and will be
       removed in statsmodels 0.18.0. Use numpy.nonzero instead.

    Not used anymore


    >>> import numpy as np
    >>> from statsmodels.sandbox.stats.multicomp import maxzero
    >>> x = np.array([-0.20470766, 0.47894334, -0.51943872, -0.5557303,
    ...               1.96578057, 1.39340583, 0.09290788, 0.28174615])
    >>> maxzero(x)
    (np.int64(4), array([1, 4]))


    no up-zero-crossing at end

    >>> x = np.array([1.76405235, 0.40015721, 0.97873798, 2.2408932,
    ...               1.86755799, -0.97727788, 0.95008842, -0.15135721])
    >>> maxzero(x)
    (None, array([6]))
    """
    _warn_deprecated("maxzero", "numpy.nonzero")
    x = np.asarray(x)
    cond1 = x[:-1] < 0
    cond2 = x[1:] > 0
    # allzeros = np.nonzero(np.sign(x[:-1])*np.sign(x[1:]) <= 0)[0] + 1
    allzeros = np.nonzero((cond1 & cond2) | (x[1:] == 0))[0] + 1
    if x[-1] >= 0:
        maxz = max(allzeros)
    else:
        maxz = None
    return maxz, allzeros


def maxzerodown(x):
    """find all down zero crossings and return the index of the highest

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.maxzerodown is deprecated and will
       be removed in statsmodels 0.18.0. Use numpy.nonzero
       instead.

    Not used anymore

    no down-zero-crossing at end

    >>> import numpy as np
    >>> from statsmodels.sandbox.stats.multicomp import maxzerodown
    >>> x = np.array([-0.20470766, 0.47894334, -0.51943872, -0.5557303,
    ...               1.96578057, 1.39340583, 0.09290788, 0.28174615])
    >>> maxzerodown(x)
    (None, array([2]))


    down-zero-crossing at end

    >>> x = np.array([1.76405235, 0.40015721, 0.97873798, 2.2408932,
    ...               1.86755799, -0.97727788, 0.95008842, -0.15135721])
    >>> maxzerodown(x)
    (np.int64(7), array([5, 7]))
    """
    _warn_deprecated("maxzerodown", "numpy.nonzero")
    x = np.asarray(x)
    cond1 = x[:-1] > 0
    cond2 = x[1:] < 0
    # allzeros = np.nonzero(np.sign(x[:-1])*np.sign(x[1:]) <= 0)[0] + 1
    allzeros = np.nonzero((cond1 & cond2) | (x[1:] == 0))[0] + 1
    if x[-1] <= 0:
        maxz = max(allzeros)
    else:
        maxz = None
    return maxz, allzeros


def rejectionline(n, alpha=0.5):
    """reference line for rejection in multiple tests

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.rejectionline is deprecated and
       will be removed in statsmodels 0.18.0. Use
       statsmodels.stats.multitest.fdrcorrection instead.

    Not used anymore

    from: section 3.2, page 60
    """
    _warn_deprecated("rejectionline", "statsmodels.stats.multitest.fdrcorrection")
    t = np.arange(n) / float(n)
    frej = t / (t * (1 - alpha) + alpha)
    return frej


# I do not remember what I changed or why 2 versions,
# this follows german diss ???  with rline
# this might be useful if the null hypothesis is not "all effects are zero"
# rename to _bak and working again on fdrcorrection0
def fdrcorrection_bak(pvals, alpha=0.05, method="indep"):
    """Reject False discovery rate correction for pvalues

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.fdrcorrection_bak is deprecated
       and will be removed in statsmodels 0.18.0. Use
       statsmodels.stats.multitest.fdrcorrection instead. It is known to
       give wrong decisions with method="n", the sum of the correction
       misses its last term.

    Old version, to be deleted


    missing: methods that estimate fraction of true hypotheses

    """
    _warn_deprecated("fdrcorrection_bak", "statsmodels.stats.multitest.fdrcorrection")
    return _fdrcorrection_bak(pvals, alpha=alpha, method=method)


def _fdrcorrection_bak(pvals, alpha=0.05, method="indep"):
    """fdrcorrection_bak without the deprecation warning"""
    from statsmodels.stats.multitest import _ecdf as ecdf

    pvals = np.asarray(pvals)

    pvals_sortind = np.argsort(pvals)
    pvals_sorted = pvals[pvals_sortind]
    pecdf = ecdf(pvals_sorted)
    if method in ["i", "indep", "p", "poscorr"]:
        rline = pvals_sorted / alpha
    elif method in ["n", "negcorr"]:
        cm = np.sum(1.0 / np.arange(1, len(pvals)))
        rline = pvals_sorted / alpha * cm
    elif method in ["g", "onegcorr"]:  # what's this ? german diss
        rline = pvals_sorted / (pvals_sorted * (1 - alpha) + alpha)
    elif method in ["oth", "o2negcorr"]:  # other invalid, cut-paste
        cm = np.sum(np.arange(len(pvals)))
        rline = pvals_sorted / alpha / cm
    else:
        raise ValueError("method not available")

    reject = pecdf >= rline
    if reject.any():
        rejectmax = max(np.nonzero(reject)[0])
    else:
        rejectmax = 0
    reject[:rejectmax] = True
    return reject[pvals_sortind.argsort()]


def mcfdr(nrepl=100, nobs=50, ntests=10, ntrue=6, mu=0.5, alpha=0.05, rho=0.0):
    """MonteCarlo to test fdrcorrection

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.mcfdr is not used by statsmodels
       and is deprecated. It will be removed in statsmodels 0.18.0.
    """
    _warn_deprecated("mcfdr")
    from statsmodels.stats.multitest import fdrcorrection as fdrcorrection0

    # Unused result, commented out
    # ntests - ntrue
    locs = np.array([0.0] * ntrue + [mu] * (ntests - ntrue))
    results = []
    for _ in range(nrepl):
        # rvs = locs + stats.norm.rvs(size=(nobs, ntests))
        rvs = locs + _randmvn(rho, size=(nobs, ntests))
        tt, tpval = stats.ttest_1samp(rvs, 0)
        res = _fdrcorrection_bak(np.abs(tpval), alpha=alpha, method="i")
        res0 = fdrcorrection0(np.abs(tpval), alpha=alpha)
        # res and res0 give the same results
        results.append(
            [np.sum(res[:ntrue]), np.sum(res[ntrue:])]
            + [np.sum(res0[:ntrue]), np.sum(res0[ntrue:])]
            + res.tolist()
            + np.sort(tpval).tolist()
            + [np.sum(tpval[:ntrue] < alpha), np.sum(tpval[ntrue:] < alpha)]
            + [
                np.sum(tpval[:ntrue] < alpha / ntests),
                np.sum(tpval[ntrue:] < alpha / ntests),
            ]
        )
    return np.array(results)


def randmvn(rho, size=(1, 2), standardize=False):
    """create random draws from equi-correlated multivariate normal distribution

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.randmvn is deprecated and will be
       removed in statsmodels 0.18.0. Use
       numpy.random.Generator.multivariate_normal instead.

    Parameters
    ----------
    rho : float
        correlation coefficient
    size : tuple of int
        size is interpreted (nobs, nvars) where each row
    standardize : bool
        If True, then the returned draws are standardized to have unit
        variance using `scipy.stats.zscore`. Default is False.

    Returns
    -------
    rvs : ndarray
        nobs by nvars where each row is a independent random draw of nvars-
        dimensional correlated rvs

    """
    _warn_deprecated("randmvn", "numpy.random.Generator.multivariate_normal")
    return _randmvn(rho, size=size, standardize=standardize)


def _randmvn(rho, size=(1, 2), standardize=False):
    """randmvn without the deprecation warning"""
    nobs, nvars = size
    if 0 < rho < 1:
        rvs = np.random.randn(nobs, nvars + 1)
        rvs2 = rvs[:, :-1] * np.sqrt(1 - rho) + rvs[:, -1:] * np.sqrt(rho)
    elif rho == 0:
        rvs2 = np.random.randn(nobs, nvars)
    elif rho < 0:
        if rho < -1.0 / (nvars - 1):
            raise ValueError("rho has to be larger than -1./(nvars-1)")
        elif rho == -1.0 / (nvars - 1):
            rho = -1.0 / (nvars - 1 + 1e-10)  # barely positive definite
        # use Cholesky
        A = rho * np.ones((nvars, nvars)) + (1 - rho) * np.eye(nvars)
        rvs2 = np.dot(np.random.randn(nobs, nvars), np.linalg.cholesky(A).T)
    if standardize:
        rvs2 = stats.zscore(rvs2)
    return rvs2


# ============================
#
# Part 2: Multiple comparisons and independent samples tests
#
# ============================


def tiecorrect(xranks):
    """

    should be equivalent of scipy.stats.tiecorrect

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.tiecorrect is deprecated and will
       be removed in statsmodels 0.18.0. Use the tie correction
       1 - (t**3 - t).sum() / (n**3 - n), with
       t = numpy.unique(xranks, return_counts=True)[1] and n = len(xranks),
       instead. scipy.stats.tiecorrect is deprecated in SciPy 2.0.
    """
    _warn_deprecated(
        "tiecorrect",
        "the tie correction 1 - (t**3 - t).sum() / (n**3 - n), with "
        "t = numpy.unique(xranks, return_counts=True)[1] and n = len(xranks),",
    )
    # casting to int rounds down, but not relevant for this case
    rankbincount = np.bincount(np.asarray(xranks, dtype=int))
    nties = rankbincount[rankbincount > 1]
    ntot = float(len(xranks))
    tiecorrection = 1 - (nties**3 - nties).sum() / (ntot**3 - ntot)
    return tiecorrection


class GroupsStats(_GroupsStats):
    """
    statistics by groups (another version)

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.GroupsStats is deprecated and will
       be removed in statsmodels 0.18.0. Use
       pandas.Series.groupby instead.

    Parameters
    ----------
    x : ndarray, 2d
        first column data, second column group labels
    useranks : bool
        if true, then use ranks as data corresponding to the
        scipy.stats.rankdata definition (start at 1, ties get mean)
    uni, intlab : arrays (optional)
        to avoid call to unique, these can be given as inputs
    """

    def __init__(self, x, useranks=False, uni=None, intlab=None):
        _warn_deprecated(type(self).__name__, "pandas.Series.groupby")
        super().__init__(x, useranks=useranks, uni=uni, intlab=intlab)

    def runbasic_old(self, useranks=False):
        """runbasic_old"""
        # check: refactoring screwed up case useranks=True

        # groupxsum = np.bincount(intlab, weights=X[:,0])
        # groupxmean = groupxsum * 1.0 / groupnobs
        x = self.x
        if useranks:
            self.xx = x[:, 1].argsort().argsort() + 1  # rankraw
        else:
            self.xx = x[:, 0]
        self.groupsum = groupranksum = np.bincount(self.intlab, weights=self.xx)
        # print('groupranksum', groupranksum, groupranksum.shape, self.groupnobs.shape
        # start at 1 for stats.rankdata :
        self.groupmean = grouprankmean = groupranksum * 1.0 / self.groupnobs  # + 1
        self.groupmeanfilter = grouprankmean[self.intlab]


def rankdata(x):
    """rankdata, equivalent to scipy.stats.rankdata

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.rankdata is deprecated and will be
       removed in statsmodels 0.18.0. Use scipy.stats.rankdata
       instead.

    just a different implementation, I have not yet compared speed

    """
    _warn_deprecated("rankdata", "scipy.stats.rankdata")
    uni, intlab = np.unique(x[:, 0], return_inverse=True)
    groupnobs = np.bincount(intlab)
    # Unused result, commented out
    # groupxsum = np.bincount(intlab, weights=X[:, 0])
    # groupxsum * 1.0 / groupnobs

    rankraw = x[:, 0].argsort().argsort()
    groupranksum = np.bincount(intlab, weights=rankraw)
    # start at 1 for stats.rankdata :
    grouprankmean = groupranksum * 1.0 / groupnobs + 1
    return grouprankmean[intlab]


# new


def compare_ordered(vals, alpha):
    """simple ordered sequential comparison of means

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.compare_ordered is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    vals : array_like
        means or rankmeans for independent groups

    incomplete, no return, not used yet
    """
    _warn_deprecated("compare_ordered")
    vals = np.asarray(vals)
    sortind = np.argsort(vals)
    sortind.argsort()
    ntests = len(vals)
    # alphacSidak = 1 - np.power((1. - alphaf), 1./ntests)
    # alphacBonf = alphaf / float(ntests)
    v1, v2 = np.triu_indices(ntests, 1)
    # v1,v2 have wrong sequence
    for i in range(4):
        for j in range(4, i, -1):
            print(i, j)


def varcorrection_unbalanced(nobs_all, srange=False):
    """correction factor for variance with unequal sample sizes

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.varcorrection_unbalanced is
       deprecated and will be removed in statsmodels 0.18.0. Use
       numpy.sum(1 / nobs_all) instead.

    this is just a harmonic mean

    Parameters
    ----------
    nobs_all : array_like
        The number of observations for each sample
    srange : bool
        if true, then the correction is divided by the number of samples
        for the variance of the studentized range statistic

    Returns
    -------
    correction : float
        Correction factor for variance.


    Notes
    -----

    variance correction factor is

    1/k * sum_i 1/n_i

    where k is the number of samples and summation is over i=0,...,k-1.
    If all n_i are the same, then the correction factor is 1.

    This needs to be multiplied by the joint variance estimate, means square
    error, MSE. To obtain the correction factor for the standard deviation,
    square root needs to be taken.

    """
    _warn_deprecated("varcorrection_unbalanced", "numpy.sum(1 / nobs_all)")
    nobs_all = np.asarray(nobs_all)
    if not srange:
        return (1.0 / nobs_all).sum()
    else:
        return (1.0 / nobs_all).sum() / len(nobs_all)


def varcorrection_pairs_unbalanced(nobs_all, srange=False):
    """correction factor for variance with unequal sample sizes for all pairs

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.varcorrection_pairs_unbalanced is
       deprecated and will be removed in statsmodels 0.18.0. Use
       1 / nobs_all[:, None] + 1 / nobs_all instead.

    Parameters
    ----------
    nobs_all : array_like
        The number of observations for each sample
    srange : bool
        if true, then the correction is divided by 2 for the variance of
        the studentized range statistic

    Returns
    -------
    correction : ndarray
        Correction factor for variance, square with one row and column for
        each sample.
    """
    _warn_deprecated(
        "varcorrection_pairs_unbalanced", "1 / nobs_all[:, None] + 1 / nobs_all"
    )
    return _varcorrection_pairs_unbalanced(nobs_all, srange=srange)


def varcorrection_unequal(var_all, nobs_all, df_all):
    """return joint variance from samples with unequal variances and unequal
    sample sizes

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.varcorrection_unequal is
       deprecated and will be removed in statsmodels 0.18.0. Use
       statsmodels.stats.weightstats.CompareMeans.ttest_ind with
       usevar="unequal" instead. It is known to return wrong degrees of
       freedom.

    something is wrong

    Parameters
    ----------
    var_all : array_like
        The variance for each sample
    nobs_all : array_like
        The number of observations for each sample
    df_all : array_like
        degrees of freedom for each sample

    Returns
    -------
    varjoint : float
        joint variance.
    dfjoint : float
        joint Satterthwait's degrees of freedom


    Notes
    -----
    (copy, paste not correct)
    variance is

    1/k * sum_i 1/n_i

    where k is the number of samples and summation is over i=0,...,k-1.
    If all n_i are the same, then the correction factor is 1/n.

    This needs to be multiplies by the joint variance estimate, means square
    error, MSE. To obtain the correction factor for the standard deviation,
    square root needs to be taken.

    This is for variance of mean difference not of studentized range.
    """
    _warn_deprecated(
        "varcorrection_unequal",
        'statsmodels.stats.weightstats.CompareMeans.ttest_ind with usevar="unequal"',
    )
    var_all = np.asarray(var_all)
    var_over_n = var_all * 1.0 / nobs_all  # avoid integer division
    varjoint = var_over_n.sum()

    dfjoint = varjoint**2 / (var_over_n**2 * df_all).sum()

    return varjoint, dfjoint


def varcorrection_pairs_unequal(var_all, nobs_all, df_all):
    """return joint variance from samples with unequal variances and unequal
    sample sizes for all pairs

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.varcorrection_pairs_unequal is
       deprecated and will be removed in statsmodels 0.18.0. Use
       statsmodels.stats.weightstats.CompareMeans.ttest_ind with
       usevar="unequal" instead.

    Parameters
    ----------
    var_all : array_like
        The variance for each sample
    nobs_all : array_like
        The number of observations for each sample
    df_all : array_like
        degrees of freedom for each sample

    Returns
    -------
    varjoint : ndarray
        joint variance, square with one row and column for each sample.
    dfjoint : ndarray
        joint Satterthwait's degrees of freedom, square with one row and
        column for each sample.
    """
    _warn_deprecated(
        "varcorrection_pairs_unequal",
        'statsmodels.stats.weightstats.CompareMeans.ttest_ind with usevar="unequal"',
    )
    return _varcorrection_pairs_unequal(var_all, nobs_all, df_all)


def simultaneous_ci(q_crit, var, groupnobs, pairindices=None):
    """Compute simultaneous confidence intervals for comparison of means.

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.simultaneous_ci is deprecated and
       will be removed in statsmodels 0.18.0. Use
       statsmodels.stats.multicomp.TukeyHSDResults.plot_simultaneous instead,
       it attaches the half widths as halfwidths.

    Parameters
    ----------
    q_crit : float
        The Q critical value studentized range statistic from Tukey's HSD
    var : float or ndarray
        The pooled variance, or the variance of each group.
    groupnobs : ndarray
        Number of observations contained in each group.
    pairindices : tuple of lists, optional
        Indices corresponding to the upper triangle of matrix. Computed
        here if not supplied

    Returns
    -------
    halfwidths : ndarray
        Half the width of each confidence interval for each group given in
        groupnobs
    """
    _warn_deprecated(
        "simultaneous_ci",
        "statsmodels.stats.multicomp.TukeyHSDResults.plot_simultaneous",
    )
    return _simultaneous_ci(q_crit, var, groupnobs, pairindices=pairindices)


def distance_st_range(mean_all, nobs_all, var_all, df=None, triu=False):
    """pairwise distance matrix, outsourced from tukeyhsd

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.distance_st_range is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0. It is known to fail with triu=True.

    CHANGED: meandiffs are with sign, studentized range uses abs

    q_crit added for testing

    TODO: error in variance calculation when nobs_all is scalar, missing 1/n

    """
    _warn_deprecated("distance_st_range")
    return _distance_st_range(mean_all, nobs_all, var_all, df=df, triu=triu)


def _distance_st_range(mean_all, nobs_all, var_all, df=None, triu=False):
    """distance_st_range without the deprecation warning"""
    mean_all = np.asarray(mean_all)
    # check if or when other ones need to be arrays

    n_means = len(mean_all)

    if df is None:
        df = nobs_all - 1

    if (np.size(nobs_all) == 1) and (np.size(var_all) == 1):
        # balanced sample sizes and homogenous variance
        var_pairs = 1.0 * var_all / nobs_all * np.ones((n_means, n_means))

    elif np.size(var_all) == 1:
        # unequal sample sizes and homogenous variance
        var_pairs = var_all * _varcorrection_pairs_unbalanced(nobs_all, srange=True)
    elif np.size(var_all) > 1:
        var_pairs, df_sum = _varcorrection_pairs_unequal(var_all, nobs_all, df)
        var_pairs /= 2.0
        # check division by two for studentized range
    else:
        raise ValueError("not supposed to be here")

    # meandiffs_ = mean_all[:,None] - mean_all
    meandiffs = mean_all - mean_all[:, None]  # reverse sign, check with R example
    std_pairs = np.sqrt(var_pairs)

    idx1, idx2 = np.triu_indices(n_means, 1)
    if triu:
        # select all pairs from upper triangle of matrix
        meandiffs = meandiffs_[idx1, idx2]  # noqa: F821  See GH#5756
        std_pairs = std_pairs_[idx1, idx2]  # noqa: F821  See GH#5756

    st_range = np.abs(meandiffs) / std_pairs  # studentized range statistic

    return st_range, meandiffs, std_pairs, (idx1, idx2)  # return square arrays


def contrast_allpairs(nm):
    """contrast or restriction matrix for all pairs of nm variables

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.contrast_allpairs is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    Parameters
    ----------
    nm : int

    Returns
    -------
    contr : ndarray, 2d, (nm*(nm-1)/2, nm)
       contrast matrix for all pairwise comparisons

    """
    _warn_deprecated("contrast_allpairs")
    return _contrast_allpairs(nm)


def _contrast_allpairs(nm):
    """contrast_allpairs without the deprecation warning"""
    contr = []
    for i in range(nm):
        for j in range(i + 1, nm):
            contr_row = np.zeros(nm)
            contr_row[i] = 1
            contr_row[j] = -1
            contr.append(contr_row)
    return np.array(contr)


def contrast_all_one(nm):
    """contrast or restriction matrix for all against first comparison

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.contrast_all_one is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    Parameters
    ----------
    nm : int

    Returns
    -------
    contr : ndarray, 2d, (nm-1, nm)
       contrast matrix for all against first comparisons

    """
    _warn_deprecated("contrast_all_one")
    contr = np.column_stack((np.ones(nm - 1), -np.eye(nm - 1)))
    return contr


def contrast_diff_mean(nm):
    """contrast or restriction matrix for all against mean comparison

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.contrast_diff_mean is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    Parameters
    ----------
    nm : int

    Returns
    -------
    contr : ndarray, 2d, (nm-1, nm)
       contrast matrix for all against mean comparisons

    """
    _warn_deprecated("contrast_diff_mean")
    return np.eye(nm) - np.ones((nm, nm)) / nm


def tukey_pvalues(std_range, nm, df):
    """compute tukey p-values by numerical integration of multivariate-t distribution

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.tukey_pvalues is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.
       scipy.stats.studentized_range.sf computes the p-value of the
       studentized range.
    """
    _warn_deprecated("tukey_pvalues")
    # corrected but very slow with warnings about integration
    # need to increase maxiter or similar
    # nm = len(std_range)
    contr = _contrast_allpairs(nm)
    corr = np.dot(contr, contr.T) / 2.0
    tstat = std_range / np.sqrt(2) * np.ones(corr.shape[0])  # need len of all pairs
    return _multicontrast_pvalues(tstat, corr, df=df)


def multicontrast_pvalues(tstat, tcorr, df=None, dist="t", alternative="two-sided"):
    """pvalues for simultaneous tests

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.multicontrast_pvalues is not used
       by statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0. It is known to return the global p-value for each contrast.

    currently only for t distribution, normal distribution not added yet
    alternative is ignored
    """
    _warn_deprecated("multicontrast_pvalues")
    return _multicontrast_pvalues(
        tstat, tcorr, df=df, dist=dist, alternative=alternative
    )


def _multicontrast_pvalues(tstat, tcorr, df=None, dist="t", alternative="two-sided"):
    """multicontrast_pvalues without the deprecation warning"""
    from statsmodels.sandbox.distributions.multivariate import (
        _mvstdtprob as mvstdtprob,
    )

    if (df is None) and (dist == "t"):
        raise ValueError("df has to be specified for the t-distribution")
    tstat = np.asarray(tstat)
    ntests = len(tstat)
    cc = np.abs(tstat)
    pval_global = 1 - mvstdtprob(-cc, cc, tcorr, df)
    pvals = []
    for ti in cc:
        ti * np.ones(ntests)
        pvals.append(1 - mvstdtprob(-cc, cc, tcorr, df))

    return pval_global, np.asarray(pvals)


class StepDown:
    """a class for step down methods

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.StepDown is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    This is currently for simple tree subset descend, similar to homogeneous_subsets,
    but checks all leave-one-out subsets instead of assuming an ordered set.
    Comment in SAS manual:
    SAS only uses interval subsets of the sorted list, which is sufficient for range
    tests (maybe also equal variance and balanced sample sizes are required).
    For F-test based critical distances, the restriction to intervals is not sufficient.

    This version uses a single critical value of the studentized range distribution
    for all comparisons, and is therefore a step-down version of Tukey HSD.
    The class is written so it can be subclassed, where the get_distance_matrix and
    get_crit are overwritten to obtain other step-down procedures such as REGW.

    iter_subsets can be overwritten, to get a recursion as in the many to one comparison
    with a control such as in Dunnet's test.


    A one-sided right tail test is not covered because the direction of the inequality
    is hard coded in check_set.  Also Peritz's check of partitions is not possible, but
    I have not seen it mentioned in any more recent references.
    I have only partially read the step-down procedure for closed tests by Westfall.

    One change to make it more flexible, is to separate out the decision on a subset,
    also because the F-based tests, FREGW in SPSS, take information from all elements of
    a set and not just pairwise comparisons. I have not looked at the details of
    the F-based tests such as Sheffe yet. It looks like running an F-test on equality
    of means in each subset. This would also outsource how pairwise conditions are
    combined, any larger or max. This would also imply that the distance matrix cannot
    be calculated in advance for tests like the F-based ones.
    """

    def __init__(self, vals, nobs_all, var_all, df=None):
        _warn_deprecated(type(self).__name__)
        self.vals = vals
        self.n_vals = len(vals)
        self.nobs_all = nobs_all
        self.var_all = var_all
        self.df = df
        # the following has been moved to run
        # self.cache_result = {}
        # self.crit = self.getcrit(0.5)   # decide where to set alpha, moved to run
        # self.accepted = []  # store accepted sets, not unique

    def get_crit(self, alpha):
        """
        get_tukeyQcrit

        currently tukey Q, add others
        """
        q_crit = _get_tukeyQcrit(self.n_vals, self.df, alpha=alpha)
        return q_crit * np.ones(self.n_vals)

    def get_distance_matrix(self):
        """studentized range statistic"""
        # make into property, decorate
        dres = _distance_st_range(self.vals, self.nobs_all, self.var_all, df=self.df)
        self.distance_matrix = dres[0]

    def iter_subsets(self, indices):
        """Iterate substeps"""
        for ii in range(len(indices)):
            idxsub = copy.copy(indices)
            idxsub.pop(ii)
            yield idxsub

    def check_set(self, indices):
        """check whether pairwise distances of indices satisfy condition"""
        indtup = tuple(indices)
        if indtup in self.cache_result:
            return self.cache_result[indtup]
        else:
            set_distance_matrix = self.distance_matrix[
                np.asarray(indices)[:, None], indices
            ]
            n_elements = len(indices)
            if np.any(set_distance_matrix > self.crit[n_elements - 1]):
                res = True
            else:
                res = False
            self.cache_result[indtup] = res
            return res

    def stepdown(self, indices):
        """stepdown"""
        print(indices)
        if self.check_set(indices):  # larger than critical distance
            if len(indices) > 2:  # step down into subsets if more than 2 elements
                for subs in self.iter_subsets(indices):
                    self.stepdown(subs)
            else:
                self.rejected.append(tuple(indices))
        else:
            self.accepted.append(tuple(indices))
            return indices

    def run(self, alpha):
        """main function to run the test,

        could be done in __call__ instead
        this could have all the initialization code

        """
        self.cache_result = {}
        self.crit = self.get_crit(alpha)  # decide where to set alpha, moved to run
        self.accepted = []  # store accepted sets, not unique
        self.rejected = []
        self.get_distance_matrix()
        self.stepdown(lrange(self.n_vals))

        return list(set(self.accepted)), list(set(self.rejected))


def homogeneous_subsets(vals, dcrit):
    """recursively check all pairs of vals for minimum distance

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.homogeneous_subsets is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    step down method as in Newman-Keuls and Ryan procedures. This is not a
    closed procedure since not all partitions are checked.

    Parameters
    ----------
    vals : array_like
        values that are pairwise compared
    dcrit : array_like or float
        critical distance for rejecting, either float, or 2-dimensional array
        with distances on the upper triangle.

    Returns
    -------
    rejs : list of pairs
        list of pair-indices with (strictly) larger than critical difference
    nrejs : list of pairs
        list of pair-indices with smaller than critical difference
    lli : list of tuples
        list of subsets with smaller than critical difference
    res : tree
        result of all comparisons (for checking)


    this follows description in SPSS notes on Post-Hoc Tests

    Because of the recursive structure, some comparisons are made several
    times, but only unique pairs or sets are returned.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.sandbox.stats.multicomp import (
    ...     homogeneous_subsets, set_partition)
    >>> m = [0, 2, 2.5, 3, 6, 8, 9, 9.5,10 ]
    >>> rej, nrej, ssli, res = homogeneous_subsets(m, 2)
    >>> set_partition(ssli)
    ([(5, 6, 7, 8), (1, 2, 3), (4,)], [0])
    >>> [np.array(m)[list(pp)] for pp in set_partition(ssli)[0]]
    [array([ 8. ,  9. ,  9.5, 10. ]), array([2. , 2.5, 3. ]), array([6.])]
    """
    _warn_deprecated("homogeneous_subsets")
    nvals = len(vals)
    indices_ = lrange(nvals)
    rejected = []
    subsetsli = []
    if np.size(dcrit) == 1:
        dcrit = dcrit * np.ones((nvals, nvals))  # example numbers for experimenting

    def subsets(vals, indices_):
        """recursive function for constructing homogeneous subset

        registers rejected and subsetli in outer scope
        """
        i, j = (indices_[0], indices_[-1])
        if vals[-1] - vals[0] > dcrit[i, j]:
            rejected.append((indices_[0], indices_[-1]))
            return [
                subsets(vals[:-1], indices_[:-1]),
                subsets(vals[1:], indices_[1:]),
                (indices_[0], indices_[-1]),
            ]
        else:
            subsetsli.append(tuple(indices_))
            return indices_

    res = subsets(vals, indices_)

    all_pairs = [(i, j) for i in range(nvals) for j in range(nvals - 1, i, -1)]
    rejs = set(rejected)
    not_rejected = list(set(all_pairs) - rejs)

    return list(rejs), not_rejected, list(set(subsetsli)), res


def set_partition(ssli):
    """extract a partition from a list of tuples

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.set_partition is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    this should be correctly called select largest disjoint sets.
    Begun and Gabriel 1981 do not seem to be bothered by sets of accepted
    hypothesis with joint elements,
    e.g., maximal_accepted_sets = { {1,2,3}, {2,3,4} }

    This creates a set partition from a list of sets given as tuples.
    It tries to find the partition with the largest sets. That is, sets are
    included after being sorted by length.

    If the list does not include the singletons, then it will be only a
    partial partition. Missing items are singletons (I think).

    Examples
    --------
    >>> from statsmodels.sandbox.stats.multicomp import set_partition
    >>> li = [(5, 6, 7, 8), (1, 2, 3), (4, 5), (0, 1)]
    >>> set_partition(li)
    ([(5, 6, 7, 8), (1, 2, 3)], [0, 4])
    """
    _warn_deprecated("set_partition")
    part = []
    for s in sorted(set(ssli), key=len)[::-1]:
        # print(s,
        s_ = set(s).copy()
        if not any(set(s_).intersection(set(t)) for t in part):
            # print('inside:', s
            part.append(s)
        # else: print(part

    missing = list({i for ll in ssli for i in ll} - {i for ll in part for i in ll})
    return part, missing


def set_remove_subs(ssli):
    """remove sets that are subsets of another set from a list of tuples

    .. deprecated:: 0.16.0

       statsmodels.sandbox.stats.multicomp.set_remove_subs is not used by
       statsmodels and is deprecated. It will be removed in statsmodels
       0.18.0.

    Parameters
    ----------
    ssli : list of tuples
        each tuple is considered as a set

    Returns
    -------
    part : list of tuples
        new list with subset tuples removed, it is sorted by set-length of tuples. The
        list contains original tuples, duplicate elements are not removed.

    Examples
    --------
    >>> from statsmodels.sandbox.stats.multicomp import set_remove_subs
    >>> set_remove_subs([(0, 1), (1, 2), (1, 2, 3), (0,)])
    [(1, 2, 3), (0, 1)]
    >>> set_remove_subs([(0, 1), (1, 2), (1,1, 1, 2, 3), (0,)])
    [(1, 1, 1, 2, 3), (0, 1)]
    """
    _warn_deprecated("set_remove_subs")
    # TODO: maybe convert all tuples to sets immediately, but I do not need the extra efficiency
    part = []
    for s in sorted(set(ssli), key=lambda x: len(set(x)))[::-1]:
        # print(s,
        # s_ = set(s).copy()
        if not any(set(s).issubset(set(t)) for t in part):
            # print('inside:', s
            part.append(s)
        # else: print(part

    #    missing = list(set(i for ll in ssli for i in ll)
    #                   - set(i for ll in part for i in ll))
    return part
