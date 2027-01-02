"""
Implements Lilliefors corrected Kolmogorov-Smirnov tests for normal and
exponential distributions.

`kstest_fit` is provided as a top-level function to access both tests.
`kstest_normal` and `kstest_exponential` are provided as convenience functions
with the appropriate test as the default.
`lilliefors` is provided as an alias for `kstest_fit`.

Created on Sat Oct 01 13:16:49 2011

Author: Josef Perktold
License: BSD-3

pvalues for Lilliefors test are based on formula and table in

An Analytic Approximation to the Distribution of Lilliefors's Test Statistic
for Normality
Author(s): Gerard E. Dallal and Leland Wilkinson
Source: The American Statistician, Vol. 40, No. 4 (Nov., 1986), pp. 294-296
Published by: American Statistical Association
Stable URL: http://www.jstor.org/stable/2684607.

On the Kolmogorov-Smirnov Test for Normality with Mean and Variance Unknown
Hubert W. Lilliefors
Journal of the American Statistical Association, Vol. 62, No. 318.
(Jun., 1967), pp. 399-402.

---

Updated 2017-07-23
Jacob C. Kimmel

Ref:
Lilliefors, H.W.
On the Kolmogorov-Smirnov test for the exponential distribution with mean
unknown. Journal of the American Statistical Association, Vol 64, No. 325.
(1969), pp. 387-389.
"""

from functools import cache, partial

import numpy as np
from scipy import stats
from scipy.interpolate import interp1d

from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._validation import array_like, string_like

from .tabledist import TableDist


class _LillieforsTable(TableDist):
    """
    TableDist that interpolates the log critical values linearly in log(size)

    The critical values are close to proportional to 1 / sqrt(size), so linear
    interpolation in size gives values that are too large between the sizes in
    the table.
    """

    @cache_readonly
    def polyn(self):
        log_size = np.log(self.size)

        def interpolator(crit):
            log_crit = interp1d(log_size, np.log(crit))
            return lambda n: np.exp(log_crit(np.log(n)))

        return [interpolator(crit) for crit in self.crit_table.T]


def _make_asymptotic_function(params):
    """
    Generate an asymptotic distribution callable from a param matrix

    Polynomial is a[0] * x**(-1/2) + a[1] * x**(-1) + a[2] * x**(-3/2)

    Parameters
    ----------
    params : ndarray
        Array with shape (nalpha, 3) where nalpha is the number of
        significance levels.

    Returns
    -------
    callable
        Function of the sample size that evaluates the asymptotic
        critical value approximation.
    """

    def f(n):
        poly = np.array([1, np.log(n), np.log(n) ** 2])
        return np.exp(poly.dot(params.T))

    return f


@_returns_python_scalars
def ksstat(x, cdf, alternative="two-sided", args=()):
    """
    Calculate statistic for the Kolmogorov-Smirnov test for goodness of fit

    This calculates the test statistic for a test of the distribution G(x) of
    an observed variable against a given distribution F(x). Under the null
    hypothesis the two distributions are identical, G(x)=F(x). The
    alternative hypothesis can be either 'two-sided' (default), 'lower'
    or 'upper'. The KS test is only valid for continuous distributions.

    Parameters
    ----------
    x : array_like, 1d
        Array of observations.
    cdf : str or callable
        String: name of a distribution in scipy.stats.
        Callable: function to evaluate cdf.
    alternative : {'two-sided', 'lower', 'upper'}, optional
        Defines the alternative hypothesis (see explanation). Default is
        'two-sided'.
    args : tuple, optional
        Distribution parameters for call to cdf.

    Returns
    -------
    D : float
        KS test statistic, either D, D+ or D-.

    See Also
    --------
    scipy.stats.kstest

    Notes
    -----
    In the one-sided test, the alternative is that the empirical
    cumulative distribution function of the random variable is "lower"
    or "upper" than the cumulative distribution function F(x) of the
    hypothesis, G(x)<=F(x), resp. G(x)>=F(x).

    In contrast to scipy.stats.kstest, this function only calculates the
    statistic which can be used either as distance measure or to implement
    case specific p-values.
    """
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "lower", "upper"),
        deprecated={"two_sided": "two-sided", "less": "lower", "greater": "upper"},
        removed_after="0.17",
    )
    nobs = float(len(x))

    if isinstance(cdf, str):
        cdf = getattr(stats.distributions, cdf).cdf
    elif hasattr(cdf, "cdf"):
        cdf = cdf.cdf

    x = np.sort(x)
    cdfvals = cdf(x, *args)

    d_plus = (np.arange(1.0, nobs + 1) / nobs - cdfvals).max()
    d_min = (cdfvals - np.arange(0.0, nobs) / nobs).max()
    if alternative == "upper":
        return d_plus
    elif alternative == "lower":
        return d_min

    return np.max([d_plus, d_min])


@cache
def get_lilliefors_table(dist="norm"):
    """
    Generates tables for significance levels of Lilliefors test statistics

    Tables for available normal and exponential distribution testing,
    as specified in Lilliefors references above

    Parameters
    ----------
    dist : str, optional
        Distribution being tested, one of {'norm', 'exp'}.

    Returns
    -------
    lf : TableDist
        Table of critical values.
    """
    # function just to keep things together
    # for this test alpha is sf probability, i.e., right tail probability

    # deferred import: this table is a large, generated module (~380 lines
    # of literal arrays) that is only needed when a Lilliefors test is
    # actually run, so import it lazily and cache the resulting TableDist
    # (via lru_cache on this function) rather than paying the parsing cost
    # at package import time.
    from ._lilliefors_critical_values import (
        PERCENTILES,
        asymp_critical_values,
        critical_values,
    )

    alpha = 1 - np.array(PERCENTILES) / 100.0
    alpha = alpha[::-1]
    dist = "normal" if dist == "norm" else dist
    if dist not in critical_values:
        raise ValueError("Invalid dist parameter. Must be 'norm' or 'exp'")
    cv_data = critical_values[dist]
    acv_data = asymp_critical_values[dist]

    size = np.array(sorted(cv_data), dtype=float)
    crit_lf = np.array([cv_data[key] for key in sorted(cv_data)])
    crit_lf = crit_lf[:, ::-1]

    asym_params = np.array([acv_data[key] for key in sorted(acv_data)])
    asymp_fn = _make_asymptotic_function(asym_params[::-1])

    lf = _LillieforsTable(alpha, size, crit_lf, asymptotic=asymp_fn)
    return lf


@_returns_python_scalars
def pval_lf(d_max, n):
    """
    Approximate pvalues for Lilliefors test

    This is only valid for pvalues smaller than 0.1 which is not checked in
    this function.

    Parameters
    ----------
    d_max : float or ndarray
        two-sided Kolmogorov-Smirnov test statistic
    n : int or float
        sample size

    Returns
    -------
    p-value : float or ndarray
        pvalue according to approximation formula of Dallal and Wilkinson.

    Notes
    -----
    This is mainly a helper function where the calling code should dispatch
    on bound violations. Therefore it does not check whether the pvalue is in
    the valid range.

    Precision for the pvalues is around 2 to 3 decimals. This approximation is
    also used by other statistical packages but might not be
    the most precise available.

    References
    ----------
    DallalWilkinson1986
    """
    # todo: check boundaries, valid range for n and Dmax
    if n > 100:
        # not in place, an array of the caller must not change
        d_max = d_max * (n / 100.0) ** 0.49
        n = 100
    pval = np.exp(
        -7.01256 * d_max**2 * (n + 2.78019)
        + 2.99587 * d_max * np.sqrt(n + 2.78019)
        - 0.122119
        + 0.974598 / np.sqrt(n)
        + 1.67997 / n
    )
    return pval


@_returns_python_scalars
def kstest_fit(x, dist="norm", pvalmethod="table"):
    """
    Test assumed normal or exponential distribution using Lilliefors' test

    Lilliefors' test is a Kolmogorov-Smirnov test with estimated parameters.

    Parameters
    ----------
    x : array_like, 1d
        Data to test.
    dist : {'norm', 'exp'}, optional
        The assumed distribution.
    pvalmethod : {'approx', 'table'}, optional
        The method used to compute the p-value of the test statistic. In
        general, 'table' is preferred and makes use of a very large simulation.
        'approx' is only valid for normality. If `dist = 'exp'`, `table` is
        always used. 'approx' uses the approximation formula of Dalal and
        Wilkinson, valid for pvalues < 0.1. If the pvalue is larger than 0.1,
        then the result of `table` is returned.

    Returns
    -------
    ksstat : float
        Kolmogorov-Smirnov test statistic with estimated mean and variance.
    pvalue : float
        If the pvalue is lower than some threshold, e.g., 0.05, then we can
        reject the Null hypothesis that the sample comes from a normal
        distribution.

    Notes
    -----
    'table' uses an improved table based on 10,000,000 simulations. The
    critical values are approximated using
    log(cv_alpha) = b_alpha + c[0] log(n) + c[1] log(n)**2
    where cv_alpha is the critical value for a test with size alpha,
    b_alpha is an alpha-specific intercept term and c[1] and c[2] are
    coefficients that are shared across all alphas.
    Between the sample sizes in the table, the logs of the critical values
    are linearly interpolated in log(n). The pvalue is then linearly
    interpolated between the critical values. Values outside the range are
    returned as bounds, 0.990 for large and 0.001 for small pvalues.

    For implementation details, see lilliefors_critical_value_simulation.py in
    the test directory.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The critical values are interpolated in logs between the sample sizes
       in the table. They were interpolated linearly in the sample size, which
       gave pvalues that were too large, for example about 0.07 instead of
       0.05 for 150 observations.

    .. versionchanged:: 0.16.0

       ``dist="exp"`` raises a ``ValueError`` if the mean of ``x`` is negative.
       ``-x`` gave the same result as ``x``.
    """
    dist = string_like(dist, "dist", options=("norm", "exp"))
    pvalmethod = string_like(pvalmethod, "pvalmethod", options=("approx", "table"))
    x = array_like(x, "x", dtype=np.floating, mindim=0, allow_complex=False)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    elif x.ndim != 1:
        raise ValueError(
            "Invalid parameter `x`: must be a one-dimensional"
            " array-like or a single-column DataFrame"
        )

    nobs = len(x)

    dist = string_like(dist, "dist", options=("norm", "exp"), lower=False)
    if dist == "norm":
        z = (x - x.mean()) / x.std(ddof=1)
        test_d = stats.norm.cdf
    else:  # dist == "exp"
        if x.mean() < 0:
            # x and -x would give the same statistic
            raise ValueError(
                "The mean of x must be positive if dist is 'exp', it is the "
                "estimate of the scale of the exponential distribution"
            )
        z = x / x.mean()
        test_d = stats.expon.cdf
        pvalmethod = "table"
    # deferred/cached: only builds (and imports) the critical-value table
    # for the distribution actually requested
    lilliefors_table = get_lilliefors_table(dist=dist)

    min_nobs = 4 if dist == "norm" else 3
    if nobs < min_nobs:
        raise ValueError(
            f"Test for distribution {dist} requires at least {min_nobs} observations"
        )

    d_ks = ksstat(z, test_d, alternative="two-sided")

    if pvalmethod == "approx":
        pval = pval_lf(d_ks, nobs)
        # check pval is in desired range
        if pval > 0.1:
            pval = lilliefors_table.prob(d_ks, nobs)
    else:  # pvalmethod == 'table'
        pval = lilliefors_table.prob(d_ks, nobs)

    return d_ks, pval


lilliefors = kstest_fit
kstest_normal = kstest_fit
kstest_exponential = partial(kstest_fit, dist="exp")
