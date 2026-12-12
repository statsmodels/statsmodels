"""Multivariate Distribution

Probability of a multivariate t distribution

.. deprecated:: 0.16.0

   Everything in this module is deprecated and will be removed after
   statsmodels 0.18 is released. Use ``scipy.stats.multivariate_t`` for the
   multivariate t distribution and ``scipy.stats.chi2`` and
   ``scipy.stats.chi`` for the chi-square and chi distributions.

Author: Josef Perktold
License: BSD (3-clause)

Reference:
Genz and Bretz for formula

"""

from statsmodels.compat.pandas import deprecate_kwarg

import warnings

import numpy as np
from numpy import exp as np_exp, log as np_log
from scipy import integrate, special
from scipy.special import gamma as sps_gamma, gammaln as sps_gammaln
from scipy.stats import chi

from statsmodels.tools.rng_qrng import check_random_state

# mvstdnormcdf was importable from this module
from .extras import _mvstdnormcdf, mvstdnormcdf  # noqa: F401


def _deprecated(name, replacement=None, stacklevel=3):
    # stacklevel 3: the caller of the deprecated function (4 when decorated)
    if replacement is None:
        msg = (
            f"statsmodels.sandbox.distributions.multivariate.{name} is not used "
            "by statsmodels and is deprecated. It will be removed after "
            "statsmodels 0.18 is released."
        )
    else:
        msg = (
            f"statsmodels.sandbox.distributions.multivariate.{name} is "
            "deprecated and will be removed after statsmodels 0.18 is "
            f"released. Use {replacement} instead."
        )
    warnings.warn(msg, FutureWarning, stacklevel=stacklevel)


def chi2_pdf(x, df):
    """pdf of chi-square distribution

    .. deprecated:: 0.16.0

       ``chi2_pdf`` is deprecated and will be removed after statsmodels 0.18
       is released. Use ``scipy.stats.chi2.pdf`` instead. It is known to
       return a complex number or nan instead of 0 for negative x.
    """
    _deprecated("chi2_pdf", "scipy.stats.chi2.pdf")
    # from scipy.stats.distributions
    Px = x ** (df / 2.0 - 1) * np.exp(-x / 2.0)
    Px /= special.gamma(df / 2.0) * 2 ** (df / 2.0)
    return Px


def chi_pdf(x, df):
    """pdf of chi distribution

    .. deprecated:: 0.16.0

       ``chi_pdf`` is deprecated and will be removed after statsmodels 0.18
       is released. Use ``scipy.stats.chi.pdf`` instead. It is known to
       return nan instead of the density for x <= 0.
    """
    _deprecated("chi_pdf", "scipy.stats.chi.pdf")
    tmp = (
        (df - 1.0) * np_log(x)
        + (-x * x * 0.5)
        - (df * 0.5 - 1) * np_log(2.0)
        - sps_gammaln(df * 0.5)
    )
    return np_exp(tmp)


def chi_logpdf(x, df):
    """logpdf of chi distribution

    .. deprecated:: 0.16.0

       ``chi_logpdf`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.chi.logpdf`` instead. It is known
       to return nan instead of the log density for x <= 0.
    """
    _deprecated("chi_logpdf", "scipy.stats.chi.logpdf")
    return _chi_logpdf(x, df)


def _chi_logpdf(x, df):
    tmp = (
        (df - 1.0) * np_log(x)
        + (-x * x * 0.5)
        - (df * 0.5 - 1) * np_log(2.0)
        - sps_gammaln(df * 0.5)
    )
    return tmp


def funbgh(s, a, b, R, df):
    """integrand of the chi mixture for the multivariate t probability

    .. deprecated:: 0.16.0

       ``funbgh`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released. It is known to scale the
       limits by ``sqrt(df + 0.5)`` instead of ``sqrt(df)`` and to raise
       ImportError with SciPy >= 1.16.
    """
    _deprecated("funbgh")
    sqrt_df = np.sqrt(df + 0.5)
    ret = _chi_logpdf(s, df)
    ret += np_log(
        _mvstdnormcdf(
            s * a / sqrt_df, s * b / sqrt_df, R, maxpts=1000000, abseps=1e-6
        )
    )
    ret = np_exp(ret)
    return ret


def funbgh2(s, a, b, R, df):
    """integrand of the chi mixture for the multivariate t probability

    .. deprecated:: 0.16.0

       ``funbgh2`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released. It is known to raise
       ImportError with SciPy >= 1.16.
    """
    _deprecated("funbgh2")
    return _funbgh2(s, a, b, R, df)


def _funbgh2(s, a, b, R, df):
    n = len(a)
    sqrt_df = np.sqrt(df)
    return np_exp((df - 1) * np_log(s) - s * s * 0.5) * _mvstdnormcdf(
        s * a / sqrt_df,
        s * b / sqrt_df,
        R[np.tril_indices(n, -1)],
        maxpts=1000000,
        abseps=1e-4,
    )


def bghfactor(df):
    """normalizing constant of the chi density

    .. deprecated:: 0.16.0

       ``bghfactor`` is not used by statsmodels and is deprecated. It will be
       removed after statsmodels 0.18 is released.
    """
    _deprecated("bghfactor")
    return _bghfactor(df)


def _bghfactor(df):
    return np.power(2.0, 1 - df * 0.5) / sps_gamma(df * 0.5)


def mvstdtprob(a, b, R, df, ieps=1e-5, quadkwds=None):
    """
    Probability of rectangular area of standard t distribution

    assumes mean is zero and R is correlation matrix

    .. deprecated:: 0.16.0

       ``mvstdtprob`` is deprecated and will be removed after statsmodels
       0.18 is released. Use ``scipy.stats.multivariate_t.cdf`` with
       ``lower_limit`` and a positive definite shape matrix instead. It is
       known to raise ImportError with SciPy >= 1.16.

    Parameters
    ----------
    a : array_like
        Lower integration limits.
    b : array_like
        Upper integration limits.
    R : array_like
        Correlation matrix.
    df : int or float
        Degrees of freedom.
    ieps : float
        Tail probability used to set the integration limits over the
        chi distribution.
    quadkwds : dict, optional
        Keyword arguments passed to `scipy.integrate.quad`.

    Notes
    -----
    This function does not calculate the estimate of the combined error
    between the underlying multivariate normal probability calculations
    and the integration.
    """
    _deprecated(
        "mvstdtprob",
        "scipy.stats.multivariate_t.cdf with a positive definite shape matrix",
    )
    return _mvstdtprob(a, b, R, df, ieps=ieps, quadkwds=quadkwds)


def _mvstdtprob(a, b, R, df, ieps=1e-5, quadkwds=None):
    kwds = dict(args=(a, b, R, df), epsabs=1e-4, epsrel=1e-2, limit=150)
    if quadkwds is not None:
        kwds.update(quadkwds)
    lower, upper = chi.ppf([ieps, 1 - ieps], df)
    res, err = integrate.quad(_funbgh2, lower, upper, **kwds)
    prob = res * _bghfactor(df)
    return prob


# written by Enzo Michelangeli, style changes by josef-pktd
# Student's T random variable
@deprecate_kwarg("random_state", "rng")
def multivariate_t_rvs(m, S, df=np.inf, n=1, rng=None):
    """generate random variables of multivariate t distribution

    .. deprecated:: 0.16.0

       ``multivariate_t_rvs`` is deprecated and will be removed after
       statsmodels 0.18 is released. Use ``scipy.stats.multivariate_t.rvs``
       instead.

    Parameters
    ----------
    m : array_like
        mean of random variable, length determines dimension of random variable
    S : array_like
        square array of covariance matrix
    df : int or float
        degrees of freedom
    n : int
        number of observations, return random array will be (n, len(m))
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        .. deprecated:: 0.15

           random_state has been deprecated. In-line with SPEC-007, use
           rng for passing a random number generator or seed.

    Returns
    -------
    rvs : ndarray, (n, len(m))
        each row is an independent draw of a multivariate t distributed
        random variable


    """
    _deprecated("multivariate_t_rvs", "scipy.stats.multivariate_t.rvs", stacklevel=4)
    return _multivariate_t_rvs(m, S, df=df, n=n, rng=rng)


def _multivariate_t_rvs(m, S, df=np.inf, n=1, rng=None):
    rng = check_random_state(rng)
    m = np.asarray(m)
    d = len(m)
    if df == np.inf:
        x = np.ones(n)
    else:
        x = rng.chisquare(df, n) / df
    z = rng.multivariate_normal(np.zeros(d), S, (n,))
    return (
        m + z / np.sqrt(x)[:, None]
    )  # same output format as random.multivariate_normal
