"""
Created on Tue Oct  6 12:42:11 2020

Author: Josef Perktold
License: BSD-3

"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import stats

from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.stats.effect_size import (
    NoncentralityChisquareResult,
    _noncentrality_chisquare,
)
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import (
    ModelWarning,
    _stacklevel_outside_statsmodels,
)


@dataclass(frozen=True, slots=True)
class ChisquareBinningResult(LimitedIterationMixin[float]):
    """
    Result of :func:`test_chisquare_binning`.

    Parameters
    ----------
    statistic : float
        Chisquare statistic of the goodness-of-fit test.
    pvalue : float
        p-value of the chisquare test.
    df : int
        Degrees of freedom of the test.
    freqs : ndarray
        Observed frequencies summed within each bin.
    probs : ndarray
        Expected frequencies summed within each bin.
    noncentrality : NoncentralityChisquareResult
        Estimate of the noncentrality parameter and its confidence
        interval for the chisquare statistic.
    resid_pearson : ndarray
        Pearson residuals for each bin, ``(freqs - probs) / sqrt(probs)``.
    chi2_stat_groups : ndarray
        Chisquare contribution of each bin, before summing across bins.
    indices : list of ndarray
        Indices of the original observations included in each bin.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    df: int
    freqs: np.ndarray
    probs: np.ndarray
    noncentrality: NoncentralityChisquareResult
    resid_pearson: np.ndarray
    chi2_stat_groups: np.ndarray
    indices: list


def test_chisquare_binning(
    counts,
    expected,
    sort_var=None,
    bins=10,
    df=None,
    ordered=False,
    sort_method="quicksort",
    alpha_nc=0.05,
):
    """
    chisquare gof test with binning of data, Hosmer-Lemeshow type

    ``observed`` and ``expected`` are observation specific and should have
    observations in rows and choices in columns

    Parameters
    ----------
    counts : array_like, 2-D (nobs, k_choices)
        Observed frequency, i.e., counts for all choices
    expected : array_like, 2-D (nobs, k_choices)
        Expected counts or probability. If expected are counts, then they
        need to sum to the same total count as the sum of observed.
        If those sums are unequal and all expected values are smaller or equal
        to 1, then they are interpreted as probabilities and will be rescaled
        to match counts.
    sort_var : array_like, optional
        1-dimensional array for binning. Groups will be formed according to
        quantiles of the sorted array ``sort_var``, so that group sizes have
        equal or approximately equal sizes. If None, the original order of
        ``counts`` and ``expected`` is used for binning instead.
    bins : int, optional
        Number of bins or groups to use for binning the data based on
        ``sort_var``. Default is 10. It must not be larger than the number
        of observations.

        .. versionchanged:: 0.16.0

           A ``bins`` larger than the number of observations raises
           ValueError. Before, the empty bins gave a nan statistic.
    df : int, optional
        Degrees of freedom of the chisquare distribution used to compute
        the p-value of the test. If None, then the degrees of freedom are
        computed from the number of groups and choices, depending on
        whether ``ordered`` is True or False.
    ordered : bool, optional
        If True, the degrees of freedom for the ordinal case are used when
        ``df`` is not provided. Default is False, i.e., the multinomial
        (unordered) case.

        .. versionchanged:: 0.16.0

           Any true value, for example ``numpy.True_``, selects the ordinal
           case. Before, only ``True`` did.
    sort_method : str, optional
        Sorting method used by ``numpy.argsort`` when binning by
        ``sort_var``. Default is "quicksort".
    alpha_nc : float, optional
        Significance level used in the computation of the noncentrality
        parameter confidence interval. Default is 0.05.

    Returns
    -------
    ChisquareBinningResult
        See :class:`ChisquareBinningResult` for a description of the
        attributes.

    Notes
    -----
    Degrees of freedom for Hosmer-Lemeshow tests are given by

    g groups, c choices

    - binary: `df = (g - 2)` for insample,
         Stata uses `df = g` for outsample
    - multinomial: `df = (g−2) *(c−1)`, reduces to (g-2) for binary c=2,
         (Fagerland, Hosmer, Bofin SIM 2008)
    - ordinal: `df = (g - 2) * (c - 1) + (c - 2)`, reduces to (g-2) for c=2,
         (Hosmer, ... ?)

    Note: If there are ties in the ``sort_var`` array, then the split of
    observations into groups will depend on the sort algorithm.

    .. versionchanged:: 0.16.0

       Complex ``counts`` or ``expected`` with a nonzero imaginary part is deprecated
       and gives a ``FutureWarning``. It will raise a ``TypeError`` after statsmodels
       0.18 is released.
    """

    observed = array_like(counts, "counts", dtype=np.floating, allow_complex=False)
    expected = array_like(expected, "expected", dtype=np.floating, allow_complex=False)
    nobs = observed.shape[0]
    # a scalar is the number of bins, an array the indices that split the
    # observations as in np.array_split
    if np.ndim(bins) == 0 and bins > nobs:
        raise ValueError(
            f"bins={bins} is larger than the number of observations, {nobs}. "
            "bins must be at most nobs, so that no bin is empty."
        )
    n_observed = observed.sum()
    n_expected = expected.sum()
    if not np.allclose(n_observed, n_expected, atol=1e-13):
        if np.max(expected) < 1 + 1e-13:
            # expected seems to be probability, warn and rescale
            import warnings

            warnings.warn(
                "sum of expected and of observed differ, rescaling ``expected``",
                ModelWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            expected = expected / n_expected * n_observed
        else:
            # expected doesn't look like fractions or probabilities
            raise ValueError("total counts of expected and observed differ")

    # k = 1 if observed.ndim == 1 else observed.shape[1]
    if sort_var is not None:
        # an (nobs, 1) sort_var is one variable, argsort of a 2-dim array
        # would sort each row
        sort_var = array_like(sort_var, "sort_var", dtype=None, ndim=1)
        argsort = np.argsort(sort_var, kind=sort_method)
    else:
        argsort = np.arange(observed.shape[0])
    # indices = [arr for arr in np.array_split(argsort, bins, axis=0)]
    indices = np.array_split(argsort, bins, axis=0)
    # in one loop, observed expected in last dimension, too messy,
    # freqs_probs = np.array([np.vstack([observed[idx].mean(0),
    #                                    expected[idx].mean(0)]).T
    #                         for idx in indices])
    freqs = np.array([observed[idx].sum(0) for idx in indices])
    probs = np.array([expected[idx].sum(0) for idx in indices])

    # chisquare test
    resid_pearson = (freqs - probs) / np.sqrt(probs)
    chi2_stat_groups = ((freqs - probs) ** 2 / probs).sum(1)
    chi2_stat = chi2_stat_groups.sum()
    if df is None:
        g, c = freqs.shape
        if ordered:
            df = (g - 2) * (c - 1) + (c - 2)
        else:
            df = (g - 2) * (c - 1)
    pvalue = stats.chi2.sf(chi2_stat, df)
    noncentrality = _noncentrality_chisquare(chi2_stat, df, alpha=alpha_nc)

    res = ChisquareBinningResult(
        statistic=chi2_stat,
        pvalue=pvalue,
        df=df,
        freqs=freqs,
        probs=probs,
        noncentrality=noncentrality,
        resid_pearson=resid_pearson,
        chi2_stat_groups=chi2_stat_groups,
        indices=indices,
    )
    return res


def prob_larger_ordinal_choice(prob):
    """
    probability that observed category is larger than distribution prob

    This is a helper function for Ordinal models, where endog is a 1-dim
    categorical variable and predicted probabilities are 2-dimensional with
    observations in rows and choices in columns.

    Parameters
    ----------
    prob : array_like
        Expected probabilities for ordinal choices, e.g., from prediction of
        an ordinal model with observations in rows and choices in columns.
        The choices are along the last axis.

    Returns
    -------
    cdf_mid : ndarray
        mid cdf, i.e., ``P(x < y) + 0.5 P(x=y)``, where ``x`` is a random
        variable with distribution ``prob`` and ``y`` is the observed choice,
        for all possible choices ``y``.
    r : ndarray
        Probability residual ``P(x < y) - P(x > y)`` for all possible choices.
        Computed as ``r = cdf_mid * 2 - 1``

    See Also
    --------
    statsmodels.stats.nonparametric.rank_compare_2ordinal

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``prob`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Li, Chun, and Bryan E. Shepherd. 2012. “A New Residual for Ordinal
       Outcomes.” Biometrika 99 (2): 473-80.
    """
    # similar to `nonparametric rank_compare_2ordinal`

    prob = array_like(prob, "prob", dtype=np.floating, allow_complex=False)
    cdf = prob.cumsum(-1)
    # cdf of zero before the first choice
    cdf_ = np.concatenate((np.zeros((*cdf.shape[:-1], 1)), cdf), axis=-1)
    # r_1 = cdf_[..., 1:] + cdf_[..., :-1] - 1
    cdf_mid = (cdf_[..., 1:] + cdf_[..., :-1]) / 2
    r = cdf_mid * 2 - 1
    return cdf_mid, r


@_returns_python_scalars
def prob_larger_2ordinal(probs1, probs2):
    """
    Stochastically large probability for two ordinal distributions

    Computes Pr(x1 > x2) + 0.5 * Pr(x1 = x2) for two ordered multinomial
    (ordinal) distributed random variables x1 and x2.

    This is vectorized with choices along last axis.
    Broadcasting if freq2 is 1-dim also seems to work correctly.

    Parameters
    ----------
    probs1 : array_like
        Probabilities of the choices for the first ordinal random variable
        x1, with choices along the last axis.
    probs2 : array_like
        Probabilities of the choices for the second ordinal random variable
        x2, with choices along the last axis.

    Returns
    -------
    prob1 : float or ndarray
        Probability that random draw from distribution 1 is larger than a
        random draw from distribution 2. Pr(x1 > x2) + 0.5 * Pr(x1 = x2)
        An ndarray with the broadcast shape of the inputs without the last
        axis if either input has more than one dimension.
    prob2 : float or ndarray
        prob2 = 1 - prob1 = Pr(x1 < x2) + 0.5 * Pr(x1 = x2)

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``probs1`` and ``probs2`` with a nonzero imaginary part are deprecated
       and give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
       0.18 is released.
    """
    #    count1 = np.asarray(count1)
    #    count2 = np.asarray(count2)
    #    nobs1, nobs2 = count1.sum(), count2.sum()
    #    freq1 = count1 / nobs1
    #    freq2 = count2 / nobs2

    #     if freq1.ndim == 1:
    #         freq1_ = np.concatenate(([0], freq1))
    #     elif freq1.ndim == 2:
    #         freq1_ = np.concatenate((np.zeros((len(freq1), 1)), freq1), axis=1)

    #     if freq2.ndim == 1:
    #         freq2_ = np.concatenate(([0], freq2))
    #     elif freq2.ndim == 2:
    #         freq2_ = np.concatenate((np.zeros((len(freq2), 1)), freq2), axis=1)

    freq1 = array_like(probs1, "probs1", dtype=np.floating, allow_complex=False)
    freq2 = array_like(probs2, "probs2", dtype=np.floating, allow_complex=False)
    # add zero at beginning of choices for cdf computation
    freq1_ = np.concatenate((np.zeros((*freq1.shape[:-1], 1)), freq1), axis=-1)
    freq2_ = np.concatenate((np.zeros((*freq2.shape[:-1], 1)), freq2), axis=-1)

    cdf1 = freq1_.cumsum(axis=-1)
    cdf2 = freq2_.cumsum(axis=-1)

    # mid rank cdf
    cdfm1 = (cdf1[..., 1:] + cdf1[..., :-1]) / 2
    cdfm2 = (cdf2[..., 1:] + cdf2[..., :-1]) / 2
    prob1 = (cdfm2 * freq1).sum(-1)
    prob2 = (cdfm1 * freq2).sum(-1)
    return prob1, prob2


def cov_multinomial(probs):
    """
    covariance matrix of multinomial distribution

    This is vectorized with choices along last axis.

    cov = diag(probs) - outer(probs, probs)

    Parameters
    ----------
    probs : array_like
        Probabilities of the choices, with choices along the last axis.

    Returns
    -------
    ndarray
        Covariance matrix of the multinomial distribution, with choices
        along the last two axes.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `probs` are converted to double. Unsigned integer
       probabilities raised an OverflowError.

       Complex ``probs`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    probs = array_like(probs, "probs", dtype=np.floating, mindim=0, allow_complex=False)
    k = probs.shape[-1]
    di = np.diag_indices(k, 2)
    cov = probs[..., None] * probs[..., None, :]
    cov *= -1
    cov[..., di[0], di[1]] += probs
    return cov


@_returns_python_scalars
def var_multinomial(probs):
    """
    variance of multinomial distribution

    var = probs * (1 - probs)

    Parameters
    ----------
    probs : array_like
        Probabilities of the choices.

    Returns
    -------
    ndarray, Series or DataFrame
        Variance of the multinomial distribution for each choice, a Series
        or DataFrame if `probs` is one.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``probs`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    probs = _check_complex(probs, "probs")
    # the ufuncs convert a list and keep a pandas input as pandas
    var = np.multiply(probs, np.subtract(1, probs))
    return var
