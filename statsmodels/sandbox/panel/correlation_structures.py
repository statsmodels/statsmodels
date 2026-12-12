"""Correlation and Covariance Structures

Created on Sat Dec 17 20:46:05 2011

Author: Josef Perktold
License: BSD-3


References
----------
quick reading of some section on mixed effects models in S-plus and of
outline for GEE.

"""

import warnings

import numpy as np

from statsmodels.regression.linear_model import yule_walker
from statsmodels.stats.moment_helpers import cov2corr


def _warn_deprecated(name, replacement=None, stacklevel=3):
    prefix = f"statsmodels.sandbox.panel.correlation_structures.{name}"
    if replacement is None:
        msg = (
            f"{prefix} is not used by statsmodels and is deprecated. It will "
            "be removed after statsmodels 0.18 is released."
        )
    else:
        msg = (
            f"{prefix} is deprecated and will be removed after statsmodels "
            f"0.18 is released. Use {replacement} instead."
        )
    warnings.warn(msg, FutureWarning, stacklevel=stacklevel)


def corr_equi(k_vars, rho):
    """create equicorrelated correlation matrix with rho on off diagonal

    .. deprecated:: 0.16.0

       ``corr_equi`` is deprecated and will be removed after statsmodels 0.18
       is released. Use ``(1 - rho) * np.eye(k_vars) + rho`` instead.

    Parameters
    ----------
    k_vars : int
        number of variables, correlation matrix will be (k_vars, k_vars)
    rho : float
        correlation between any two random variables

    Returns
    -------
    corr : ndarray (k_vars, k_vars)
        correlation matrix

    """
    _warn_deprecated("corr_equi", "(1 - rho) * np.eye(k_vars) + rho")
    corr = np.empty((k_vars, k_vars))
    corr.fill(rho)
    corr[np.diag_indices_from(corr)] = 1
    return corr


def corr_ar(k_vars, ar):
    """create autoregressive correlation matrix

    .. deprecated:: 0.16.0

       ``corr_ar`` is deprecated and will be removed after statsmodels 0.18
       is released. Use
       ``scipy.linalg.toeplitz(statsmodels.tsa.arima_process.arma_acf(ar, [1],
       k_vars))`` instead. It is known to return the Toeplitz matrix of the
       lag polynomial, which is not the autocorrelation matrix of the AR
       process and need not be positive semidefinite.

    This might be MA, not AR, process if used for residual process - check

    Parameters
    ----------
    k_vars : int
        number of variables, correlation matrix will be (k_vars, k_vars)
    ar : array_like, 1d
        AR lag-polynomial including 1 for lag 0


    """
    _warn_deprecated(
        "corr_ar",
        "scipy.linalg.toeplitz(statsmodels.tsa.arima_process.arma_acf(ar, [1], "
        "k_vars))",
    )
    return _corr_ar(k_vars, ar)


def _corr_ar(k_vars, ar):
    from scipy.linalg import toeplitz

    if len(ar) < k_vars:
        ar_ = np.zeros(k_vars)
        ar_[: len(ar)] = ar
        ar = ar_

    return toeplitz(ar)


def corr_arma(k_vars, ar, ma):
    """create arma correlation matrix

    .. deprecated:: 0.16.0

       ``corr_arma`` is deprecated and will be removed after statsmodels 0.18
       is released. Use
       ``scipy.linalg.toeplitz(statsmodels.tsa.arima_process.arma_acf(ar, ma,
       k_vars))`` instead. It is known to return the Toeplitz matrix of the
       AR representation of the lag polynomials, which is not the
       autocorrelation matrix of the ARMA process and need not be positive
       semidefinite.

    converts arma to autoregressive lag-polynomial with k_var lags

    ar and arma might need to be switched for generating residual process

    Parameters
    ----------
    k_vars : int
        number of variables, correlation matrix will be (k_vars, k_vars)
    ar : array_like, 1d
        AR lag-polynomial including 1 for lag 0
    ma : array_like, 1d
        MA lag-polynomial

    """
    _warn_deprecated(
        "corr_arma",
        "scipy.linalg.toeplitz(statsmodels.tsa.arima_process.arma_acf(ar, ma, "
        "k_vars))",
    )
    from scipy.linalg import toeplitz

    from statsmodels.tsa.arima_process import arma2ar

    # TODO: flesh out the comment below about a bug in arma2ar
    ar = arma2ar(ar, ma, lags=k_vars)[:k_vars]  # bug in arma2ar

    return toeplitz(ar)


def corr2cov(corr, std):
    """convert correlation matrix to covariance matrix

    .. deprecated:: 0.16.0

       ``corr2cov`` is deprecated and will be removed after statsmodels 0.18
       is released. Use ``statsmodels.stats.moment_helpers.corr2cov``
       instead.

    Parameters
    ----------
    corr : ndarray, (k_vars, k_vars)
        correlation matrix
    std : ndarray, (k_vars,) or scalar
        standard deviation for the vector of random variables. If scalar, then
        it is assumed that all variables have the same scale given by std.

    """
    _warn_deprecated("corr2cov", "statsmodels.stats.moment_helpers.corr2cov")
    return _corr2cov(corr, std)


def _corr2cov(corr, std):
    if np.size(std) == 1:
        std = std * np.ones(corr.shape[0])
    cov = corr * std[:, None] * std[None, :]  # same as outer product
    return cov


def whiten_ar(x, ar_coefs, order):
    """
    Whiten a series of columns according to an AR(p) covariance structure.

    .. deprecated:: 0.16.0

       ``whiten_ar`` is deprecated and will be removed after statsmodels 0.18
       is released. Use
       ``scipy.signal.lfilter(np.r_[1, -ar_coefs], 1, x, axis=0)[order:]``
       instead.

    This drops the initial conditions (Cochran-Orcut ?)
    Uses loop, so for short ar polynomials only, use lfilter otherwise

    This needs to improve, option on method, full additional to conditional

    Parameters
    ----------
    x : array_like, (nobs,) or (nobs, k_vars)
        The data to be whitened along axis 0
    ar_coefs : ndarray
        coefficients of AR lag- polynomial,   TODO: ar or ar_coefs?
    order : int

    Returns
    -------
    x_new : ndarray
        transformed array
    """
    _warn_deprecated(
        "whiten_ar", "scipy.signal.lfilter(np.r_[1, -ar_coefs], 1, x, axis=0)[order:]"
    )
    return _whiten_ar(x, ar_coefs, order)


def _whiten_ar(x, ar_coefs, order):
    rho = ar_coefs

    x = np.array(x, np.float64)
    _x = x.copy()
    # TODO: dimension handling is not DRY
    # I think previous code worked for 2d because of single index rows in np
    if x.ndim == 2:
        rho = rho[:, None]
    for i in range(order):
        _x[(i + 1) :] = _x[(i + 1) :] - rho[i] * x[0 : -(i + 1)]

    return _x[order:]


def yule_walker_acov(acov, order=1, method="unbiased", df=None, inv=False):
    """
    Estimate AR(p) parameters from acovf using Yule-Walker equation.

    .. deprecated:: 0.16.0

       ``yule_walker_acov`` is deprecated and will be removed after
       statsmodels 0.18 is released. Use
       ``statsmodels.tsa.stattools.levinson_durbin(acov, nlags=order,
       isacov=True)`` instead. It is known to give wrong estimates, because
       it passes the autocovariances to ``yule_walker`` as if they were
       data, and its default ``method`` raises ValueError.

    Parameters
    ----------
    acov : array_like, 1d
        auto-covariance
    order : int, optional
        The order of the autoregressive process.  Default is 1.
    method : str, optional
        Method to use in estimating the coefficients. See
        ``statsmodels.regression.linear_model.yule_walker`` for details.
        Default is 'unbiased'.
    df : int, optional
        Degrees of freedom correction. See
        ``statsmodels.regression.linear_model.yule_walker`` for details.
        Default is None.
    inv : bool
        If inv is True the inverse of R is also returned.  Default is False.

    Returns
    -------
    rho : ndarray
        The estimated autoregressive coefficients
    sigma
        TODO
    Rinv : ndarray
        inverse of the Toepliz matrix
    """
    _warn_deprecated(
        "yule_walker_acov",
        "statsmodels.tsa.stattools.levinson_durbin(acov, nlags=order, isacov=True)",
    )
    return _yule_walker_acov(acov, order=order, method=method, df=df, inv=inv)


def _yule_walker_acov(acov, order=1, method="unbiased", df=None, inv=False):
    return yule_walker(
        acov, order=order, method=method, df=df, inv=inv, demean=False,
        result_object=False,
    )


class ARCovariance:
    """
    experimental class for Covariance of AR process
    classmethod? staticmethods?

    .. deprecated:: 0.16.0

       ``ARCovariance`` is not used by statsmodels and is deprecated. It will
       be removed after statsmodels 0.18 is released. It is known to give
       the wrong sign in ``corr`` and wrong estimates in ``fit``, and
       ``whiten`` and ``cov`` raise AttributeError. For GEE, see
       ``statsmodels.genmod.cov_struct.Autoregressive``.
    """

    def __init__(self, ar=None, ar_coefs=None, sigma=1.0):
        _warn_deprecated(type(self).__name__)
        self._init(ar, ar_coefs)

    def _init(self, ar, ar_coefs):
        if ar is not None:
            self.ar = ar
            self.ar_coefs = -ar[1:]
            self.k_lags = len(ar)
        elif ar_coefs is not None:
            self.arcoefs = ar_coefs
            self.ar = np.hstack(([1], -ar_coefs))
            self.k_lags = len(self.ar)

    @classmethod
    def fit(cls, cov, order, **kwds):
        _warn_deprecated(cls.__name__)
        rho, sigma = _yule_walker_acov(cov, order=order, **kwds)
        # not cls(...), which would warn a second time
        res = cls.__new__(cls)
        res._init(None, rho)
        return res

    def whiten(self, x):
        return _whiten_ar(x, self.ar_coefs, order=self.order)

    def corr(self, k_vars=None):
        if k_vars is None:
            k_vars = len(self.ar)  # TODO: this could move into corr_arr
        return _corr_ar(k_vars, self.ar)

    def cov(self, k_vars=None):
        return cov2corr(self.corr(k_vars=None), self.sigma)
