"""
Multivariate Normal Model with full covariance matrix

toeplitz structure is not exploited, need cholesky or inv for toeplitz

Author: josef-pktd
"""

import warnings

import numpy as np
from scipy import linalg
from scipy.linalg import toeplitz

from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.tools._validation import int_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tsa.arima_process import (
    ArmaProcess,
    arma_acovf,
)


def _warn_deprecated(name, alternative):
    warnings.warn(
        f"{name} is deprecated and will be removed after statsmodels 0.18 is "
        f"released. {alternative}",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def mvn_loglike_sum(x, sigma):
    """
    Loglikelihood of multivariate normal, concentrated version

    .. deprecated:: 0.16.0

       mvn_loglike_sum is deprecated and will be removed after statsmodels
       0.18 is released. The log-likelihood of OLS and GLS results is
       ``llf``.

    Copied from GLS and adjusted names. Not sure why this differs from
    `mvn_loglike`.

    Parameters
    ----------
    x : ndarray
        1-d array of residuals or observations, shape (nobs,).
    sigma : ndarray
        Covariance matrix, shape (nobs, nobs), or a scalar/array
        indicating a diagonal or scalar covariance.

    Returns
    -------
    float
        The concentrated log likelihood.
    """
    _warn_deprecated(
        "mvn_loglike_sum",
        "Use the llf of the OLS or GLS results instead.",
    )
    nobs = len(x)
    nobs2 = nobs / 2.0
    SSR = (x**2).sum()
    llf = -np.log(SSR) * nobs2      # concentrated likelihood
    llf -= (1+np.log(np.pi/nobs2))*nobs2  # with likelihood constant
    if np.any(sigma) and sigma.ndim == 2:
        # FIXME: robust-enough check?  unneeded if _det_sigma gets defined
        llf -= .5*np.log(np.linalg.det(sigma))
    return llf


def mvn_loglike(x, sigma):
    """
    Loglikelihood of multivariate normal

    Assumes x is 1d, (nobs,) and sigma is 2d (nobs, nobs).

    Brute force from formula, no checking of correct inputs. Use of inv
    and log-det should be replaced with something more efficient.

    Parameters
    ----------
    x : ndarray
        1-d array of residuals or observations, shape (nobs,).
    sigma : ndarray
        Covariance matrix, shape (nobs, nobs).

    Returns
    -------
    float
        The log likelihood.
    """
    # see numpy thread
    # Sturla: sqmahal = (cx*cho_solve(cho_factor(S),cx.T).T).sum(axis=1)
    sigmainv = linalg.inv(sigma)
    logdetsigma = np.log(np.linalg.det(sigma))
    nobs = len(x)

    llf = - np.dot(x, np.dot(sigmainv, x))
    llf -= nobs * np.log(2 * np.pi)
    llf -= logdetsigma
    llf *= 0.5
    return llf


def mvn_loglike_chol(x, sigma):
    """
    Loglikelihood of multivariate normal, using a Cholesky factor

    .. deprecated:: 0.16.0

       mvn_loglike_chol is deprecated and will be removed after statsmodels
       0.18 is released. Use
       ``scipy.stats.multivariate_normal(cov=sigma).logpdf(x)``.

    Assumes x is 1d, (nobs,) and sigma is 2d (nobs, nobs).

    Brute force from formula, no checking of correct inputs. Use of inv
    and log-det should be replaced with something more efficient.

    Parameters
    ----------
    x : ndarray
        1-d array of residuals or observations, shape (nobs,).
    sigma : ndarray
        Covariance matrix, shape (nobs, nobs).

    Returns
    -------
    llf : float
        The log likelihood.
    logdetsigma : float
        The log of the determinant of `sigma`.
    logdet_cholsigmainv : float
        Twice the sum of the log of the diagonal of the Cholesky factor
        of the inverse of `sigma`.
    """
    # see numpy thread
    # Sturla: sqmahal = (cx*cho_solve(cho_factor(S),cx.T).T).sum(axis=1)
    _warn_deprecated(
        "mvn_loglike_chol",
        "Use scipy.stats.multivariate_normal(cov=sigma).logpdf(x) instead.",
    )
    sigmainv = np.linalg.inv(sigma)
    cholsigmainv = np.linalg.cholesky(sigmainv).T
    x_whitened = np.dot(cholsigmainv, x)

    logdetsigma = np.log(np.linalg.det(sigma))
    nobs = len(x)
    from scipy import stats
    print("scipy.stats")
    print(np.log(stats.norm.pdf(x_whitened)).sum())

    llf = - np.dot(x_whitened.T, x_whitened)
    llf -= nobs * np.log(2 * np.pi)
    llf -= logdetsigma
    llf *= 0.5
    return llf, logdetsigma, 2 * np.sum(np.log(np.diagonal(cholsigmainv)))
    # 0.5 * np.dot(x_whitened.T, x_whitened) + nobs * np.log(2 * np.pi) + logdetsigma)


def mvn_nloglike_obs(x, sigma):
    """
    Negative loglikelihood of multivariate normal for each observation

    .. deprecated:: 0.16.0

       mvn_nloglike_obs is deprecated and will be removed after statsmodels
       0.18 is released. The sum is
       ``-scipy.stats.multivariate_normal(cov=sigma).logpdf(x)``.

    Assumes x is 1d, (nobs,) and sigma is 2d (nobs, nobs).

    Brute force from formula, no checking of correct inputs. Use of inv
    and log-det should be replaced with something more efficient.

    Parameters
    ----------
    x : ndarray
        1-d array of residuals or observations, shape (nobs,).
    sigma : ndarray
        Covariance matrix, shape (nobs, nobs).

    Returns
    -------
    ndarray
        The negative log likelihood contribution of each observation,
        shape (nobs,).
    """
    _warn_deprecated(
        "mvn_nloglike_obs",
        "The sum is -scipy.stats.multivariate_normal(cov=sigma).logpdf(x).",
    )
    # see numpy thread
    # Sturla: sqmahal = (cx*cho_solve(cho_factor(S),cx.T).T).sum(axis=1)

    # Still wasteful to calculate pinv first
    sigmainv = np.linalg.inv(sigma)
    cholsigmainv = np.linalg.cholesky(sigmainv).T
    # 2 * np.sum(np.log(np.diagonal(np.linalg.cholesky(A)))) # Dag mailinglist
    # logdet not needed ???
    # logdetsigma = 2 * np.sum(np.log(np.diagonal(cholsigmainv)))
    x_whitened = np.dot(cholsigmainv, x)

    # Unused, commented out
    # sigmainv = linalg.cholesky(sigma)
    # logdetsigma = np.log(np.linalg.det(sigma))

    sigma2 = 1.0  # error variance is included in sigma

    llike = 0.5 * (
            np.log(sigma2)
            - 2.0 * np.log(np.diagonal(cholsigmainv))
            + (x_whitened**2) / sigma2
            + np.log(2 * np.pi)
    )

    return llike


def invertibleroots(ma):
    """
    Return an invertible MA polynomial and whether the input was invertible

    Parameters
    ----------
    ma : array_like
        Moving average lag polynomial coefficients.

    Returns
    -------
    ndarray
        The invertible MA lag polynomial coefficients.
    bool
        Whether the original `ma` polynomial was already invertible.
    """
    proc = ArmaProcess(ma=ma)
    return proc.invertroots(retnew=False)


def getpoly(self, params):
    """
    Return the AR and MA lag polynomials for a model instance

    .. deprecated:: 0.16.0

       getpoly is deprecated and will be removed after statsmodels 0.18 is
       released. Use ``numpy.polynomial.Polynomial`` with the lag polynomial
       coefficients.

    Parameters
    ----------
    self : MLEGLS
        A model instance (or object) with `nar` and `nma` attributes
        giving the AR and MA order.
    params : ndarray
        The AR and MA parameters, with the AR parameters first.

    Returns
    -------
    numpy.polynomial.Polynomial
        The AR lag polynomial.
    numpy.polynomial.Polynomial
        The MA lag polynomial.
    """
    _warn_deprecated(
        "getpoly",
        "Use numpy.polynomial.Polynomial with the lag polynomial coefficients.",
    )
    ar = np.r_[[1], -params[:self.nar]]
    ma = np.r_[[1], params[-self.nma:]]
    import numpy.polynomial as poly
    return poly.Polynomial(ar), poly.Polynomial(ma)


class MLEGLS(GenericLikelihoodModel):
    """
    ARMA model with exact loglikelihood for short time series

    .. deprecated:: 0.15.0

       ``MLEGLS`` is deprecated and will be removed after statsmodels 0.17 is
       released. Use :class:`~statsmodels.tsa.arima.model.ARIMA` with
       ``trend="n"``, which estimates the variance, not the standard
       deviation, of the errors.

    Inverts (nobs, nobs) matrix, use only for nobs <= 200 or so.

    This class is a pattern for small sample GLS-like models. Intended use
    for loglikelihood of initial observations for ARMA.

    The keyword arguments ``nar`` and ``nma``, the AR and MA orders, are
    needed to evaluate the model. The parameters are the AR coefficients,
    the MA coefficients and the standard deviation of the errors, named
    ``ar.L1``, ..., ``ma.L1``, ... and ``sigma``.

    Notes
    -----
    This might be missing the error variance. Does it assume error is
    distributed N(0,1)? Maybe extend to mean handling, or assume it is
    already removed.

    .. versionchanged:: 0.16.0

       The parameters are named, so that refitting a model does not warn
       about df_model and df_resid.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "MLEGLS is deprecated and is not exported from any public "
            "statsmodels API; it has had no test coverage and its behavior "
            "is not guaranteed. It will be removed after statsmodels 0.17 "
            'is released. Use statsmodels.tsa.arima.model.ARIMA with trend="n" '
            "instead, which estimates the variance, not the standard "
            "deviation, of the errors. If you rely on this class, please open "
            "an issue at https://github.com/statsmodels/statsmodels/issues.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        nar = int_like(kwargs.get("nar"), "nar", optional=True, bool_deprecated=True)
        nma = int_like(kwargs.get("nma"), "nma", optional=True, bool_deprecated=True)
        if nar is not None and nma is not None:
            # the names give the number of parameters, so that fit does not
            # add names and change df_resid after the first fit
            kwargs.update(nar=nar, nma=nma)
            names = [f"ar.L{i}" for i in range(1, nar + 1)]
            names += [f"ma.L{i}" for i in range(1, nma + 1)]
            kwargs.setdefault("extra_params_names", names + ["sigma"])
        super().__init__(*args, **kwargs)
        # number of observations, the size of the covariance matrix in loglike
        self.nobs = self.endog.shape[0]

    def _params2cov(self, params, nobs):
        """
        Get autocovariance matrix from ARMA regression parameter

        AR parameters are assumed to have rhs parameterization.

        Parameters
        ----------
        params : ndarray
            The AR and MA parameters, with the AR parameters first.
        nobs : int
            Number of observations, used to determine the size of the
            autocovariance matrix.

        Returns
        -------
        ndarray
            The (nobs, nobs) Toeplitz autocovariance matrix.
        """
        ar = np.r_[[1], -params[:self.nar]]
        ma = np.r_[[1], params[-self.nma:]]
        # print('ar', ar
        # print('ma', ma
        # print('nobs', nobs
        autocov = arma_acovf(ar, ma, nobs=nobs)
        # print('arma_acovf(%r, %r, nobs=%d)' % (ar, ma, nobs)
        # print(autocov.shape
        # something is strange  fixed in aram_acovf
        autocov = autocov[:nobs]
        sigma = toeplitz(autocov)
        return sigma

    def loglike(self, params):
        """
        Loglikelihood evaluated at params

        Parameters
        ----------
        params : ndarray
            The AR and MA parameters, followed by the error standard
            deviation as the last element.

        Returns
        -------
        float
            The log likelihood of the model evaluated at `params`.
        """
        sig = self._params2cov(params[:-1], self.nobs)
        sig = sig * params[-1]**2
        loglik = mvn_loglike(self.endog, sig)
        return loglik

    def fit_invertible(self, *args, **kwds):
        """
        Fit the model, re-fitting with invertible MA starting values if needed

        Parameters
        ----------
        *args
            Positional arguments passed to `fit`.
        **kwds
            Keyword arguments passed to `fit`.

        Returns
        -------
        GenericLikelihoodModelResults
            The fitted model results, refit with an invertible MA
            polynomial as starting values if the initial fit was not
            invertible.
        """
        res = self.fit(*args, **kwds)
        ma = np.r_[[1], res.params[self.nar: self.nar+self.nma]]
        mainv, wasinvertible = invertibleroots(ma)
        if not wasinvertible:
            start_params = res.params.copy()
            start_params[self.nar: self.nar+self.nma] = mainv[1:]
            # need to add args kwds
            res = self.fit(start_params=start_params)
        return res
