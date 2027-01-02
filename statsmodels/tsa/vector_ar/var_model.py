"""
Vector Autoregression (VAR) processes

References
----------
Lütkepohl (2005) New Introduction to Multiple Time Series Analysis
"""

from __future__ import annotations

from statsmodels.compat.pandas import deprecate_kwarg
from statsmodels.compat.python import lrange

from collections import defaultdict
from copy import copy
from io import StringIO
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import statsmodels.base.wrapper as wrap
from statsmodels.graphics.utils import _import_mpl
from statsmodels.iolib.table import SimpleTable
from statsmodels.tools._decorators import (
    _python_scalars,
    _returns_python_scalars,
    cache_readonly,
)
from statsmodels.tools._lstsq import default_rcond
from statsmodels.tools._validation import (
    array_like,
    float_like,
    int_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.linalg import logdet_symm
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    OutputWarning,
    SingularMatrixWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tsa._lagselect import nested_lag_ols
from statsmodels.tsa.base.tsa_model import (
    TimeSeriesModel,
    TimeSeriesResultsWrapper,
)
import statsmodels.tsa.tsatools as tsa
from statsmodels.tsa.tsatools import duplication_matrix, unvec, vec
from statsmodels.tsa.vector_ar import output, plotting, util
from statsmodels.tsa.vector_ar.hypothesis_test_results import (
    CausalityTestResults,
    ErrorBand,
    ForecastInterval,
    NormalityTestResults,
    WhitenessTestResults,
)
from statsmodels.tsa.vector_ar.irf import IRAnalysis
from statsmodels.tsa.vector_ar.output import VARSummary

# -------------------------------------------------------------------------------
# VAR process routines


def ma_rep(coefs, maxn=10):
    r"""
    MA(\infty) representation of VAR(p) process

    Parameters
    ----------
    coefs : ndarray (p x k x k)
    maxn : int, optional
        Number of MA matrices to compute

    Returns
    -------
    phis : ndarray (maxn + 1 x k x k)

    Notes
    -----
    VAR(p) process as

    .. math:: y_t = A_1 y_{t-1} + \ldots + A_p y_{t-p} + u_t

    can be equivalently represented as

    .. math:: y_t = \mu + \sum_{i=0}^\infty \Phi_i u_{t-i}

    e.g., can recursively compute the \Phi_i matrices with \Phi_0 = I_k
    """
    p, k, _ = coefs.shape
    phis = np.zeros((maxn + 1, k, k))
    phis[0] = np.eye(k)

    # recursively compute Phi matrices
    for i in range(1, maxn + 1):
        for j in range(1, i + 1):
            if j > p:
                break

            phis[i] += np.dot(phis[i - j], coefs[j - 1])

    return phis


def is_stable(coefs, verbose=False):
    """
    Determine stability of VAR(p) system by examining the eigenvalues of the
    VAR(1) representation

    Parameters
    ----------
    coefs : ndarray (p x k x k)
    verbose : bool, optional
        Print eigenvalues of the VAR(1) representation

    Returns
    -------
    is_stable : bool
        True if all eigenvalues of the VAR(1) representation are inside the
        unit circle.

        .. versionchanged:: 0.16.0

           An eigenvalue on the unit circle (a unit root) makes the process
           not stable. It counted as stable.
    """
    A_var1 = util.comp_matrix(coefs)
    eigs = np.linalg.eigvals(A_var1)

    if verbose:
        print("Eigenvalues of VAR(1) rep")
        for val in np.abs(eigs):
            print(val)

    return bool((np.abs(eigs) < 1).all())


def var_acf(coefs, sig_u, nlags=None):
    """
    Compute autocovariance function ACF_y(h) up to nlags of stable VAR(p)
    process

    Parameters
    ----------
    coefs : ndarray (p x k x k)
        Coefficient matrices A_i
    sig_u : ndarray (k x k)
        Covariance of white noise process u_t
    nlags : int, optional
        Defaults to order p of system

    Returns
    -------
    acf : ndarray, (nlags + 1, k, k)
        The autocovariances for the lags 0, 1, ..., nlags.

    Notes
    -----
    Ref: Lütkepohl p.28-29
    """
    p, k, _ = coefs.shape
    if nlags is None:
        nlags = p

    # p x k x k, ACF for lags 0, ..., p-1
    result = np.zeros((nlags + 1, k, k))
    result[:p] = _var_acf(coefs, sig_u)

    # yule-walker equations
    for h in range(p, nlags + 1):
        # compute ACF for lag=h
        # G(h) = A_1 G(h-1) + ... + A_p G(h-p)

        for j in range(p):
            result[h] += np.dot(coefs[j], result[h - j - 1])

    return result


def _var_acf(coefs, sig_u):
    """
    Compute autocovariance function ACF_y(h) for h=1,...,p

    Parameters
    ----------
    coefs : ndarray (p x k x k)
    sig_u : ndarray (k x k)

    Notes
    -----
    Lütkepohl (2005) p.29
    """
    p, k, k2 = coefs.shape
    assert k == k2

    A = util.comp_matrix(coefs)
    # construct VAR(1) noise covariance
    SigU = np.zeros((k * p, k * p))
    SigU[:k, :k] = sig_u

    # vec(ACF) = (I_(kp)^2 - kron(A, A))^-1 vec(Sigma_U)
    vecACF = np.linalg.solve(np.eye((k * p) ** 2) - np.kron(A, A), vec(SigU))

    acf = unvec(vecACF)
    acf = [acf[:k, k * i : k * (i + 1)] for i in range(p)]
    acf = np.array(acf)

    return acf


def forecast_cov(ma_coefs, sigma_u, steps):
    r"""
    Compute theoretical forecast error variance matrices

    Parameters
    ----------
    ma_coefs : ndarray (steps x neqs x neqs)
        Moving average coefficient matrices.
    sigma_u : ndarray (neqs x neqs)
        Covariance of white noise process u_t.
    steps : int
        Number of steps ahead

    Returns
    -------
    forc_covs : ndarray (steps x neqs x neqs)

    Notes
    -----
    .. math:: \mathrm{MSE}(h) = \sum_{i=0}^{h-1} \Phi_i \Sigma_u \Phi_i^T
    """
    neqs = len(sigma_u)
    forc_covs = np.zeros((steps, neqs, neqs))

    prior = np.zeros((neqs, neqs))
    for h in range(steps):
        # Sigma(h) = Sigma(h-1) + Phi Sig_u Phi'
        phi = ma_coefs[h]
        var = phi @ sigma_u @ phi.T
        forc_covs[h] = prior = prior + var

    return forc_covs


mse = forecast_cov


def forecast(y, coefs, trend_coefs, steps, exog=None):
    """
    Produce linear minimum MSE forecast

    Parameters
    ----------
    y : ndarray (k_ar x neqs)
    coefs : array_like (k_ar x neqs x neqs)
    trend_coefs : ndarray (k_exog x neqs) or (1 x neqs) or (neqs) or None
        Coefficients of the deterministic terms in `exog`. Without `exog`,
        the intercepts. None if there are no deterministic terms.
    steps : int
    exog : ndarray (steps x k_exog), optional
        Values of the deterministic terms in the forecast period.

    Returns
    -------
    forecasts : ndarray (steps x neqs)

    Notes
    -----
    Lütkepohl p. 37
    """
    coefs = array_like(coefs, "coefs", dtype=None, shape=(None, None, None))
    p, k = coefs.shape[:2]
    if y.shape[0] < p:
        raise ValueError(
            f"y must have at least order ({p}) observations. Got {y.shape[0]}."
        )
    steps = int_like(steps, "steps")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    # initial value
    forcs = np.zeros((steps, k))
    if exog is not None and trend_coefs is not None:
        forcs += np.dot(exog, trend_coefs)
    # to make existing code (with trend_coefs=intercept and without exog) work:
    elif exog is None and trend_coefs is not None:
        forcs += trend_coefs

    # h=0 forecast should be latest observation
    # forcs[0] = y[-1]

    # make indices easier to think about
    for h in range(1, steps + 1):
        # y_t(h) = intercept + sum_1^p A_i y_t_(h-i)
        f = forcs[h - 1]
        for i in range(1, p + 1):
            # slightly hackish
            if h - i <= 0:
                # e.g., when h=1, h-1 = 0, which is y[-1]
                prior_y = y[h - i - 1]
            else:
                # e.g., when h=2, h-1=1, which is forcs[0]
                prior_y = forcs[h - i - 1]

            # i=1 is coefs[0]
            f = f + np.dot(coefs[i - 1], prior_y)

        forcs[h - 1] = f

    return forcs


def _forecast_vars(steps, ma_coefs, sig_u):
    """
    _forecast_vars function used by VECMResults

    Note that the definition of the local variable covs is the same as in
    VARProcess and as such it differs from the one in VARResults!

    Parameters
    ----------
    steps : int
    ma_coefs : ndarray
    sig_u : ndarray (k x k)

    Returns
    -------
    covs : ndarray (steps x k)
        Diagonal entries of the forecast error covariance matrices.
    """
    covs = mse(ma_coefs, sig_u, steps)
    # Take diagonal for each cov
    neqs = len(sig_u)
    inds = np.arange(neqs)
    return covs[:, inds, inds]


def forecast_interval(y, coefs, trend_coefs, sig_u, steps=5, alpha=0.05, exog=1):
    """
    Construct forecast interval estimates assuming the y are Gaussian

    Parameters
    ----------
    y : ndarray (k_ar x neqs)
        Initial values used to seed the forecast.
    coefs : array_like (k_ar x neqs x neqs)
        Coefficient matrices A_i.
    trend_coefs : ndarray (1 x neqs) or (neqs)
        Coefficients for the deterministic terms.
    sig_u : ndarray (neqs x neqs)
        Covariance of white noise process u_t.
    steps : int, optional
        Number of steps ahead to forecast.
    alpha : float, optional
        The significance level for the confidence intervals.
    exog : ndarray, optional
        Exogenous variables to use in the forecast.

    Returns
    -------
    ForecastInterval
        A result object with fields ``point_forecast``, ``forc_lower``, and
        ``forc_upper``.
    """
    assert 0 < alpha < 1
    q = util.norm_signif_level(alpha)

    point_forecast = forecast(y, coefs, trend_coefs, steps, exog)
    ma_coefs = ma_rep(coefs, steps)
    sigma = np.sqrt(_forecast_vars(steps, ma_coefs, sig_u))

    forc_lower = point_forecast - q * sigma
    forc_upper = point_forecast + q * sigma

    return ForecastInterval(point_forecast, forc_lower, forc_upper)


@_returns_python_scalars
def var_loglike(resid, omega, nobs):
    r"""
    Returns the value of the VAR(p) log-likelihood

    Parameters
    ----------
    resid : ndarray (T x K)
        Not used.

        .. deprecated:: 0.16.0

           ``resid`` has no effect and will be removed after statsmodels
           0.18 is released. Passing any value other than None issues a
           FutureWarning.
    omega : ndarray
        Sigma hat matrix.  Each element i,j is the average product of the
        OLS residual for variable i and the OLS residual for variable j or
        np.dot(resid.T,resid)/nobs.  There should be no correction for the
        degrees of freedom.
    nobs : int

    Returns
    -------
    llf : float
        The value of the loglikelihood function for a VAR(p) model

    Notes
    -----
    The loglikelihood function for the VAR(p) is

    .. math::

        -\left(\frac{T}{2}\right)
        \left(\ln\left|\Omega\right|-K\ln\left(2\pi\right)-K\right)
    """
    if resid is not None:
        warnings.warn(
            "resid has no effect and will be removed after statsmodels 0.18 "
            "is released. Pass resid=None to silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    logdet = logdet_symm(np.asarray(omega))
    neqs = len(omega)
    part1 = -(nobs * neqs / 2) * np.log(2 * np.pi)
    part2 = -(nobs / 2) * (logdet + neqs)
    return part1 + part2


def _reordered(self, order):
    # Create new arrays to hold rearranged results from .fit()
    endog = self.endog
    endog_lagged = self.endog_lagged
    params = self.params
    sigma_u = self.sigma_u
    names = self.names
    k_ar = self.k_ar
    endog_new = np.zeros_like(endog)
    endog_lagged_new = np.zeros_like(endog_lagged)
    params_new_inc = np.zeros_like(params)
    params_new = np.zeros_like(params)
    sigma_u_new_inc = np.zeros_like(sigma_u)
    sigma_u_new = np.zeros_like(sigma_u)
    num_end = len(self.params[0])
    names_new = []

    # Rearrange elements and fill in new arrays
    # The deterministic terms, trend and exog, come first
    k = self.k_exog
    for i, c in enumerate(order):
        endog_new[:, i] = self.endog[:, c]
        if k > 0:
            params_new_inc[:k, i] = params[:k, i]
            endog_lagged_new[:, :k] = endog_lagged[:, :k]
        for j in range(k_ar):
            params_new_inc[i + j * num_end + k, :] = self.params[c + j * num_end + k, :]
            endog_lagged_new[:, i + j * num_end + k] = endog_lagged[
                :, c + j * num_end + k
            ]
        sigma_u_new_inc[i, :] = sigma_u[c, :]
        names_new.append(names[c])
    for i, c in enumerate(order):
        params_new[:, i] = params_new_inc[:, c]
        sigma_u_new[:, i] = sigma_u_new_inc[:, c]

    return VARResults(
        endog=endog_new,
        endog_lagged=endog_lagged_new,
        params=params_new,
        sigma_u=sigma_u_new,
        lag_order=self.k_ar,
        model=self.model,
        trend=self.trend,
        names=names_new,
        dates=self.dates,
        exog=self.exog,
    )


def _mc_error_band(sims, signif):
    # The band between the signif / 2 and 1 - signif / 2 quantiles of the
    # simulated impulse responses, whose first dimension is the replication
    repl = len(sims)
    sims = np.sort(sims, axis=0)
    # With few replications, round(signif / 2 * repl) is 0 and the lower
    # band is the smallest value (-1 would select the largest)
    lower = max(int(round(signif / 2 * repl) - 1), 0)
    upper = int(round((1 - signif / 2) * repl) - 1)
    return ErrorBand(sims[lower], sims[upper])


def orth_ma_rep(results, maxn=10, P=None):
    r"""
    Compute Orthogonalized MA coefficient matrices using P matrix such
    that :math:`\Sigma_u = PP^\prime`. P defaults to the Cholesky
    decomposition of :math:`\Sigma_u`

    Parameters
    ----------
    results : VARResults or VECMResults
    maxn : int, optional
        Number of coefficient matrices to compute
    P : ndarray (neqs x neqs), optional
        Matrix such that Sigma_u = PP', defaults to the Cholesky decomposition.

    Returns
    -------
    coefs : ndarray (maxn + 1 x neqs x neqs)
        The matrices for the horizons 0, 1, ..., maxn.
    """
    if P is None:
        P = results._chol_sigma_u

    ma_mats = results.ma_rep(maxn=maxn)
    return np.array([np.dot(coefs, P) for coefs in ma_mats])


def test_normality(results, signif=0.05):
    """
    Test assumption of normal-distributed errors using Jarque-Bera-style
    omnibus Chi^2 test

    Parameters
    ----------
    results : VARResults or statsmodels.tsa.vector_ar.vecm.VECMResults
    signif : float, optional
        The test's significance level.

    Returns
    -------
    result : NormalityTestResults

    Notes
    -----
    H0 (null) : data are generated by a Gaussian-distributed process

    References
    ----------
    .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series*
       *Analysis*. Springer.

    .. [2] Kilian, L. & Demiroglu, U. (2000). "Residual-Based Tests for
       Normality in Autoregressions: Asymptotic Theory and Simulation
       Evidence." Journal of Business & Economic Statistics
    """
    resid_c = results.resid - results.resid.mean(0)
    sig = np.dot(resid_c.T, resid_c) / results.nobs
    Pinv = np.linalg.inv(np.linalg.cholesky(sig))

    w = np.dot(Pinv, resid_c.T)
    b1 = (w**3).sum(1)[:, None] / results.nobs
    b2 = (w**4).sum(1)[:, None] / results.nobs - 3

    lam_skew = results.nobs * np.dot(b1.T, b1) / 6
    lam_kurt = results.nobs * np.dot(b2.T, b2) / 24

    lam_omni = float(np.squeeze(lam_skew + lam_kurt))
    omni_dist = stats.chi2(results.neqs * 2)
    omni_pvalue = float(omni_dist.sf(lam_omni))
    crit_omni = float(omni_dist.ppf(1 - signif))

    return NormalityTestResults(
        lam_omni, crit_omni, omni_pvalue, results.neqs * 2, signif
    )


def _var_order_ics(endog, exog, maxlags, trend, p_min):
    """
    Information criteria of all VAR lag orders from a single QR decomposition

    Parameters
    ----------
    endog : ndarray
        The endogenous variables, of shape (n_totobs, neqs).
    exog : ndarray or None
        The exogenous variables, of shape (n_totobs, k_exog_user).
    maxlags : int
        The largest lag order considered.
    trend : {"n", "c", "ct", "ctt"}
        The deterministic terms.
    p_min : int
        The smallest lag order considered.

    Returns
    -------
    dict of str to ndarray or None
        The arrays of "aic", "bic", "hqic" and "fpe" for lag orders
        ``p_min, ..., maxlags``. None if the regressors are close to singular,
        a lag column is constant, a residual covariance is close to singular,
        or any value is not finite. ``VAR.select_order`` then estimates each
        lag order separately.

    Notes
    -----
    Gives the same result as estimating ``VAR(p)`` for each ``p`` on the
    sample used by the largest model, which is what ``VAR.select_order``
    does. The regressors of order ``p`` are the first
    ``k_det + neqs * p`` columns of ``Z = [trend, exog, lag 1, ...,
    lag maxlags]``, so ``nested_lag_ols`` gives the residual cross products,
    and ``sigma_u_mle``, of all lag orders. The time trend of a smaller
    order is shifted, which does not change the space spanned with the
    constant.
    """
    endog = np.asarray(endog, dtype=float)
    n_totobs, neqs = endog.shape
    nobs = n_totobs - maxlags
    k_trend = util.get_trendorder(trend)
    if exog is not None:
        exog = np.asarray(exog, dtype=float)
    k_exog_user = 0 if exog is None else exog.shape[1]
    k_det = k_trend + k_exog_user
    k = k_det + neqs * maxlags
    if k == 0:
        return None

    if "c" in trend and maxlags:
        # add_trend refuses to add a constant to a constant lag column. All
        # lag columns of a variable contain endog[maxlags - 1 : nobs], so
        # none of them is constant if this part is not.
        if np.any(np.ptp(endog[maxlags - 1 : nobs], axis=0) == 0):
            return None

    # Same deterministic terms as VAR(maxlags), see _estimate_var
    det = np.empty((nobs, k_det))
    trend_vals = np.arange(maxlags + 1.0, n_totobs + 1)
    det[:, :k_trend] = np.vander(trend_vals, k_trend, increasing=True)
    if k_exog_user:
        det[:, k_trend:] = exog[maxlags:]
    lags = [endog[maxlags - lag : n_totobs - lag] for lag in range(1, maxlags + 1)]
    # lstsq treats singular values below 1e-15 times the largest one as zero.
    # The time trend of a smaller order is shifted by at most maxlags, which
    # barely changes the singular values. The cutoff k * eps is a margin for
    # this.
    res = nested_lag_ols(endog[maxlags:], lags, det, rcond=k * np.finfo(float).eps)
    if res is None:
        return None
    sse = res.ssr[p_min:]
    try:
        chol = np.linalg.cholesky(sse / nobs)
    except np.linalg.LinAlgError:
        return None
    ld = 2 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)

    # Same expressions as VARResults.info_criteria, Lütkepohl pp. 146-150
    lag_order = np.arange(p_min, maxlags + 1)
    free_params = lag_order * neqs**2 + neqs * k_det
    df_model = neqs * lag_order + k_det
    df_resid = nobs - df_model
    ics = {
        "aic": ld + (2.0 / nobs) * free_params,
        "bic": ld + (np.log(nobs) / nobs) * free_params,
        "hqic": ld + (2.0 * np.log(np.log(nobs)) / nobs) * free_params,
        "fpe": ((nobs + df_model) / df_resid) ** neqs * np.exp(ld),
    }
    if not all(np.all(np.isfinite(v)) for v in ics.values()):
        return None
    return ics


class LagOrderResults:
    """
    Results class for choosing a model's lag order

    Parameters
    ----------
    ics : dict
        The keys are the strings ``"aic"``, ``"bic"``, ``"hqic"``, and
        ``"fpe"``. A corresponding value is a list of information criteria for
        various numbers of lags.
    selected_orders : dict
        The keys are the strings ``"aic"``, ``"bic"``, ``"hqic"``, and
        ``"fpe"``. The corresponding value is an integer specifying the number
        of lags chosen according to a given criterion (key).
    vecm : bool, optional
        `True` indicates that the model is a VECM. In case of a VAR model
        this argument must be `False`. The default is False.

    Notes
    -----
    In case of a VECM the shown lags are lagged differences.
    """

    def __init__(self, ics, selected_orders, vecm=False):
        self.title = ("VECM" if vecm else "VAR") + " Order Selection"
        self.title += " (* highlights the minimums)"
        self.ics = {key: _python_scalars(list(val)) for key, val in ics.items()}
        selected_orders = {key: int(val) for key, val in selected_orders.items()}
        self.selected_orders = selected_orders
        self.vecm = vecm
        self.aic = selected_orders["aic"]
        self.bic = selected_orders["bic"]
        self.hqic = selected_orders["hqic"]
        self.fpe = selected_orders["fpe"]

    def summary(self):  # basically copied from (now deleted) print_ic_table()
        """
        Table of the information criteria for each lag order

        Returns
        -------
        SimpleTable
            The information criteria, with one row per lag order and one
            column per criterion. The minimum of each criterion is marked
            with an asterisk.
        """
        cols = sorted(self.ics)  # ["aic", "bic", "hqic", "fpe"]
        str_data = np.array(
            [[f"{v:#10.4g}" for v in self.ics[c]] for c in cols], dtype=object
        ).T
        # mark minimum with an asterisk
        for i, col in enumerate(cols):
            idx = int(self.selected_orders[col]), i
            str_data[idx] += "*"
        return SimpleTable(
            str_data,
            [col.upper() for col in cols],
            lrange(len(str_data)),
            title=self.title,
        )

    def __str__(self):
        return (
            f"<{self.__module__}.{self.__class__.__name__} object. Selected "
            f"orders are: AIC -> {self.aic}, BIC -> {self.bic}, "
            f"FPE -> {self.fpe}, HQIC ->  {self.hqic}>"
        )


# -------------------------------------------------------------------------------
# VARProcess class: for known or unknown VAR process


class VAR(TimeSeriesModel):
    r"""
    Fit VAR(p) process and do lag order selection

    .. math:: y_t = A_1 y_{t-1} + \ldots + A_p y_{t-p} + u_t

    Parameters
    ----------
    endog : array_like
        2-d endogenous response variables, with at least two columns.
    exog : array_like, optional
        2-d exogenous variable.
    dates : array_like, optional
        must match number of rows of endog
    freq : str, optional
        See :class:`statsmodels.tsa.base.tsa_model.TimeSeriesModel` for more
        information.
    missing : {"none", "drop", "raise"}, optional
        See :class:`statsmodels.base.model.Model` for more information.

    Notes
    -----
    .. versionchanged:: 0.16.0

       With ``missing="drop"``, the number of observations is that after
       dropping. It was the number before, so ``nobs`` was too large and a
       model with exog could not be fit.

    References
    ----------
    Lütkepohl (2005) New Introduction to Multiple Time Series Analysis
    """

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_orig_exog_names" not in state:
            # Pickled by statsmodels 0.15, where fit added the names of the
            # exog to data.xnames, after the trend terms
            names = None
            if self.exog is not None:
                names = self.data.xnames
                if self.k_trend is not None:
                    names = names[self.k_trend : self.k_trend + self.exog.shape[1]]
            self._orig_exog_names = names

    def __init__(self, endog, exog=None, dates=None, freq=None, missing="none"):
        super().__init__(endog, exog, dates, freq, missing=missing)
        if self.endog.ndim == 1:
            raise ValueError("Only gave one variable to VAR")
        self.neqs = self.endog.shape[1]
        self.n_totobs = self.endog.shape[0]
        # Set by fit()/_estimate_var(), once the lag order is known
        self.nobs = None
        self.k_trend = None
        # fit replaces exog_names with the names of all regressors
        self._orig_exog_names = self.exog_names

    def predict(self, params, start=None, end=None, lags=1, trend="c"):
        """
        Returns in-sample predictions or forecasts

        Parameters
        ----------
        params : array_like
            The parameters/coefficients of the VAR model, in the same format
            as ``VARResults.params``.
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting,
            i.e., the last forecast is end.
        lags : int, optional
            The number of lags used in the model.
        trend : {"n", "c", "ct", "ctt"}, optional
            The deterministic trend used in the model.

        Returns
        -------
        ndarray
            Array of in-sample predicted values and/or out-of-sample
            forecasts.

        Notes
        -----
        The deterministic terms are those of ``fit``: the time trend of the
        zero-indexed observation t is t + 1. Out-of-sample forecasts are not
        available for a model with exog, since predict has no future values
        of exog; use ``VARResults.forecast`` instead.

        .. versionchanged:: 0.16.0

           Out-of-sample forecasts work with every trend and with a start
           after the sample, and in-sample predictions work with exog;
           these raised errors. Some ranges that end out of sample returned
           an empty array (``end - start`` twice the number of out-of-sample
           observations), in-sample predictions with trend "ct" or "ctt"
           could use a wrong time trend, and a start below lags could
           return copies of one prediction. Such a start raises a
           ValueError.
        """
        params = np.array(params)

        if start is None:
            start = lags

        # Handle start, end
        (
            start,
            end,
            out_of_sample,
            prediction_index,
        ) = self._get_prediction_index(start, end)

        if start < lags:
            raise ValueError(
                f"start must be at least lags ({lags}), the first observation "
                f"that has a prediction, got {start}"
            )

        k_trend = util.get_trendorder(trend)
        k = self.neqs
        k_ar = lags
        y = self.endog
        n_totobs = y.shape[0]

        # The regressors of fit for the observations k_ar, ..., n_totobs - 1:
        # the trend terms (1, t + 1, (t + 1) ** 2), exog and the lags
        time = np.arange(k_ar + 1.0, n_totobs + 1)
        x = np.vander(time, k_trend, increasing=True)
        if self.exog is not None:
            x = np.column_stack((x, self.exog[k_ar:]))
        x = np.column_stack((x, util.get_var_endog(y, k_ar, trend="n")))
        predictedvalues = np.dot(x, params)[start - k_ar : end - k_ar + 1]

        if not out_of_sample:
            return predictedvalues
        if self.exog is not None:
            raise ValueError(
                "predict cannot forecast out of sample with exog. Use the "
                "forecast method of the results with exog_future."
            )

        # Forecasts of the observations n_totobs, ..., end + out_of_sample, with
        # the trend terms built as in VARProcess.forecast
        time = np.arange(n_totobs + 1.0, n_totobs + 1 + out_of_sample)
        exog_future = np.vander(time, k_trend, increasing=True)
        coefs = params[k_trend:].reshape((k_ar, k, k)).swapaxes(1, 2)
        forecasts = forecast(
            y[-k_ar:], coefs, params[:k_trend], out_of_sample, exog_future
        )
        # A start after the sample skips the first forecasts
        return np.vstack((predictedvalues, forecasts[max(start - n_totobs, 0) :]))

    def fit(
        self,
        maxlags: int | None = None,
        method="ols",
        ic=None,
        trend="c",
        verbose=False,
    ):
        # todo: this code is only supporting deterministic terms as exog.
        # This means that all exog-variables have lag 0. If dealing with
        # different exogs is necessary, a `lags_exog`-parameter might make
        # sense (e.g., a sequence of ints specifying lags).
        # Alternatively, leading zeros for exog-variables with smaller number
        # of lags than the maximum number of exog-lags might work.
        """
        Fit the VAR model

        Parameters
        ----------
        maxlags : int, optional
            If ic is None, the lag order of the model, which defaults to 1.
            Otherwise the maximum number of lags to check for order
            selection, which defaults to round(12 * (nobs / 100) ** (1 / 4)),
            reduced to the largest lag order that can be estimated. See
            select_order.

            .. versionchanged:: 0.16.0

               A value that is not an integer, for example True or 2.5, raises a
               TypeError. A float with an integral value, for example 2.0, is
               used as an integer.
        method : {'ols'}, optional
            Estimation method to use

            .. deprecated:: 0.16.0

               Other values were ignored and the model was estimated by OLS.
               They issue a FutureWarning and will raise a ValueError after
               statsmodels 0.18 is released.
        ic : {'aic', 'fpe', 'hqic', 'bic', None}, optional
            Information criterion to use for VAR order selection.
            aic : Akaike
            fpe : Final prediction error
            hqic : Hannan-Quinn
            bic : Bayesian a.k.a. Schwarz
        trend : {"c", "ct", "ctt", "n"}, optional
            "c" - add constant
            "ct" - constant and trend
            "ctt" - constant, linear and quadratic trend
            "n" - no constant, no trend
            Note that these are prepended to the columns of the dataset.
        verbose : bool, optional
            Print order selection output to the screen. The default is
            False.

        Returns
        -------
        VARResults
            Estimation results

        Warns
        -----
        SingularMatrixWarning
            If the lagged regressors are collinear so that the design
            matrix is rank-deficient, the fitted parameters are not
            uniquely determined. This also happens if a column of ``exog``
            duplicates the constant that ``trend`` adds. With ``ic`` the
            warning is raised for the selected lag order only.

        Notes
        -----
        See Lütkepohl pp. 146-153 for implementation details.

        .. versionchanged:: 0.16.0

           Fitting a model with exog more than once gives the names of the
           first fit. Each fit added the regressor names again, which made
           the model's ``exog_names`` wrong and pandas results raise an
           error.

        .. versionchanged:: 0.16.0

           The ``model`` of the results is a copy, which shares the data
           arrays with this model. It was this model, whose regressor names
           each fit replaces, so that a later fit with another lag order or
           trend gave the pandas ``params``, ``bse`` and other results of an
           earlier fit wrong labels or made them raise an error.
        """
        # A NumPy integer such as int8 keeps its dtype in the lag arithmetic
        # and overflows there
        maxlags = int_like(maxlags, "maxlags", optional=True)
        lags = maxlags
        trend = string_like(
            trend, "trend", options=("c", "ct", "ctt", "n"), lower=False
        )
        if method is not None and not (
            isinstance(method, str) and method.lower() == "ols"
        ):
            warnings.warn(
                f'method={method!r} is ignored and the model is estimated by '
                'OLS. Values other than "ols" are deprecated and will raise a '
                "ValueError after statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if maxlags is not None:
            if maxlags < 0:
                raise ValueError(f"maxlags must be non-negative, got {maxlags}")
            if maxlags >= self.n_totobs:
                raise ValueError(
                    "maxlags must be smaller than the number of observations "
                    f"({self.n_totobs}), got {maxlags}"
                )

        if ic is not None:
            # The final _estimate_var call below already warns if the
            # chosen lag order is singular, so do not also warn here for
            # the other lag orders select_order considers internally.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", category=SingularMatrixWarning
                )
                selections = self.select_order(maxlags=maxlags, trend=trend)
            if not hasattr(selections, ic):
                raise ValueError(
                    f"{ic} not recognized, must be among {sorted(selections.ics)}"
                )
            lags = getattr(selections, ic)
            if verbose:
                print(selections)
                print(f"Using {lags:d} based on {ic} criterion")
        elif lags is None:
            lags = 1

        k_trend = util.get_trendorder(trend)
        orig_exog_names = self._orig_exog_names
        self.exog_names = util.make_lag_names(self.endog_names, lags, k_trend)
        self.nobs = self.n_totobs - lags

        # add exog to data.xnames (necessary because the length of xnames also
        # determines the allowed size of VARResults.params)
        if self.exog is not None:
            if orig_exog_names:
                x_names_to_add = orig_exog_names
            else:
                x_names_to_add = [(f"exog{i:d}") for i in range(self.exog.shape[1])]
            self.data.xnames = (
                self.data.xnames[:k_trend] + x_names_to_add + self.data.xnames[k_trend:]
            )
        self.data.cov_names = pd.MultiIndex.from_product(
            (self.data.xnames, self.data.ynames)
        )
        return self._estimate_var(lags, trend=trend)

    def _copy_for_results(self):
        # fit changes nobs, k_trend and the names in the data of the model.
        # The results need those of their own fit, so they get a copy that
        # shares the arrays. The names are in the cache of the data.
        model = copy(self)
        model.data = copy(self.data)
        model.data._cache = self.data._cache.copy()
        return model

    def _estimate_var(self, lags, offset=0, trend="c", warn_singular=True):
        """
        Estimate a VAR model with a given number of lags

        Parameters
        ----------
        lags : int
            Lags of the endogenous variable.
        offset : int, optional
            Periods to drop from beginning-- for order selection so it's an
            apples-to-apples comparison
        trend : {"n", "c", "ct", "ctt"}, optional
            As per above
        warn_singular : bool, optional
            Whether to warn immediately if the design matrix is
            rank-deficient. Callers that estimate many lag orders in a loop
            (e.g. ``select_order``) should pass False and instead check
            ``result._rank_deficient`` once per call, so that a single
            warning can be raised for the whole loop instead of one per lag.
        """
        # have to do this again because select_order does not call fit
        self.k_trend = k_trend = util.get_trendorder(trend)

        if offset < 0:  # pragma: no cover
            raise ValueError("offset must be >= 0")

        nobs = self.n_totobs - lags - offset
        endog = self.endog[offset:]
        exog = None if self.exog is None else self.exog[offset:]
        z = util.get_var_endog(endog, lags, trend=trend, has_constant="raise")
        if exog is not None:
            # TODO: currently only deterministic terms supported (exoglags==0)
            # and since exoglags==0, x will be an array of size 0.
            x = util.get_var_endog(exog[-nobs:], 0, trend="n", has_constant="raise")
            x_inst = exog[-nobs:]
            x = np.column_stack((x, x_inst))
            temp_z = z
            z = np.empty((x.shape[0], x.shape[1] + z.shape[1]))
            z[:, : self.k_trend] = temp_z[:, : self.k_trend]
            z[:, self.k_trend : self.k_trend + x.shape[1]] = x
            z[:, self.k_trend + x.shape[1] :] = temp_z[:, self.k_trend :]
            del temp_z, x  # free memory
        # the following modification of z is necessary to get the same results
        # as JMulTi for the constant-term-parameter...
        for i in range(self.k_trend):
            if (np.diff(z[:, i]) == 1).all():  # modify the trend-column
                z[:, i] += lags
            # make the same adjustment for the quadratic term
            if (np.diff(np.sqrt(z[:, i])) == 1).all():
                z[:, i] = (np.sqrt(z[:, i]) + lags) ** 2

        y_sample = endog[lags:]
        # Lütkepohl p75, about 5x faster than stated formula. Same rank
        # rule as OLS (statsmodels.tools._lstsq): rcond scales with nobs,
        # not just the number of columns, or the cutoff misses designs
        # that are exactly rank-deficient at a few thousand observations.
        rcond = default_rcond(*z.shape)
        params, _, rank, _ = np.linalg.lstsq(z, y_sample, rcond=rcond)
        rank_deficient = rank < z.shape[1]
        if rank_deficient and warn_singular:
            warnings.warn(
                "The design matrix is rank-deficient. "
                "The VAR parameters are not uniquely determined.",
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        resid = y_sample - np.dot(z, params)

        # Unbiased estimate of covariance matrix $\Sigma_u$ of the white noise
        # process $u$
        # equivalent definition
        # .. math:: \frac{1}{T - Kp - 1} Y^\prime (I_T - Z (Z^\prime Z)^{-1}
        # Z^\prime) Y
        # Ref: Lütkepohl p.75
        # df_resid right now is T - Kp - 1, which is a suggested correction

        avobs = len(y_sample)
        if exog is not None:
            k_trend += exog.shape[1]
        df_resid = avobs - (self.neqs * lags + k_trend)

        sse = np.dot(resid.T, resid)
        if df_resid:
            omega = sse / df_resid
        else:
            omega = np.full_like(sse, np.nan)

        varfit = VARResults(
            endog,
            z,
            params,
            omega,
            lags,
            names=self.endog_names,
            trend=trend,
            dates=self.data.dates,
            model=self._copy_for_results(),
            exog=self.exog,
        )
        varfit._rank_deficient = rank_deficient
        return VARResultsWrapper(varfit)

    def select_order(self, maxlags=None, trend="c"):
        """
        Compute lag order selections based on each of the available information
        criteria

        Parameters
        ----------
        maxlags : int, optional
            if None, defaults to 12 * (nobs/100.)**(1./4). Must be at least
            1 with trend "n" and no exog, otherwise a ValueError is raised.

            .. versionchanged:: 0.16.0

               maxlags=0 with trend "n" and no exog raises a ValueError. It
               raised a KeyError. A value that is not an integer, for
               example True or 2.5, raises a TypeError.
        trend : {"n", "c", "ct", "ctt"}, optional
            * "n" - no deterministic terms
            * "c" - constant term
            * "ct" - constant and linear term
            * "ctt" - constant, linear, and quadratic term

        Returns
        -------
        selections : LagOrderResults

        Warns
        -----
        SingularMatrixWarning
            If the design matrix is rank-deficient for at least one of the
            lag orders considered, at most one warning is raised for the
            whole call, rather than one per affected lag order.
        """
        # A NumPy integer such as int8 keeps its dtype in the lag arithmetic
        # and overflows there
        maxlags = int_like(maxlags, "maxlags", optional=True)
        ntrend = len(trend) if trend.startswith("c") else 0
        max_estimable = (self.n_totobs - self.neqs - ntrend) // (1 + self.neqs)
        if maxlags is None:
            maxlags = round(12 * (len(self.endog) / 100.0) ** (1 / 4.0))
            # TODO: This expression shows up in a bunch of places, but
            #  in some it is `int` and in others `np.ceil`.  Also in some
            #  it multiplies by 4 instead of 12.  Let's put these all in
            #  one place and document when to use which variant.

            # Ensure enough obs to estimate model with maxlags
            maxlags = min(maxlags, max_estimable)
        elif maxlags > max_estimable:
            raise ValueError(
                "maxlags is too large for the number of observations and "
                "the number of equations. The largest model cannot be "
                "estimated."
            )

        ics = defaultdict(list)
        p_min = 0 if self.exog is not None or trend != "n" else 1
        if maxlags < p_min:
            # VAR(0) without deterministic terms or exog has no parameters
            raise ValueError(
                'maxlags must be at least 1 with trend="n" and no exog, got '
                f"{maxlags}"
            )
        fast_ics = None
        if trend in ("n", "c", "ct", "ctt"):
            fast_ics = _var_order_ics(self.endog, self.exog, maxlags, trend, p_min)
        if fast_ics is not None:
            self.k_trend = util.get_trendorder(trend)
            for k, v in fast_ics.items():
                ics[k].extend(v)
        else:
            singular = False
            for p in range(p_min, maxlags + 1):
                # exclude some periods to same amount of data used for each
                # lag order
                result = self._estimate_var(
                    p, offset=maxlags - p, trend=trend, warn_singular=False
                )
                singular = singular or result._rank_deficient

                for k, v in result.info_criteria.items():
                    ics[k].append(v)

            if singular:
                warnings.warn(
                    "The design matrix is rank-deficient for at least one "
                    "lag order considered by select_order. The VAR "
                    "parameters are not uniquely determined for those "
                    "models.",
                    SingularMatrixWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

        selected_orders = {k: np.array(v).argmin() + p_min for k, v in ics.items()}

        return LagOrderResults(ics, selected_orders, vecm=False)

    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):
        """Not implemented. Formulas are not supported for VAR models"""
        raise NotImplementedError("formulas are not supported for VAR models.")


class VARProcess:
    """
    Class represents a known VAR(p) process

    Parameters
    ----------
    coefs : ndarray (p x k x k)
        coefficients for lags of endog, part or params reshaped
    coefs_exog : ndarray (k x k_exog) or (k,) or None
        parameters for trend and user provided exog
    sigma_u : ndarray (k x k)
        residual covariance
    names : sequence of str, optional
        length k
    _params_info : dict, optional
        internal dict to provide information about the composition of `params`,
        specifically `k_trend` (trend order) and `k_exog_user` (the number of
        exog variables provided by the user).
        If it is None, then coefs_exog are assumed to be for the intercept and
        trend.
    """

    def __init__(self, coefs, coefs_exog, sigma_u, names=None, _params_info=None):
        self.k_ar = len(coefs)
        self.neqs = coefs.shape[1]
        self.coefs = coefs
        self.coefs_exog = coefs_exog
        # Note reshaping 1-D coefs_exog to 2_D makes unit tests fail
        self.sigma_u = sigma_u
        self.names = names

        if _params_info is None:
            _params_info = {}
        self.k_exog_user = _params_info.get("k_exog_user", 0)
        if self.coefs_exog is not None:
            # coefs_exog has shape (neqs, k_exog), or (neqs,) for the intercept
            k_ex = self.coefs_exog.shape[1] if self.coefs_exog.ndim != 1 else 1
            k_c = k_ex - self.k_exog_user
        else:
            k_c = 0
        self.k_trend = _params_info.get("k_trend", k_c)
        self.k_exog = self.k_trend + self.k_exog_user

        if self.k_trend > 0:
            if coefs_exog.ndim == 2:
                self.intercept = coefs_exog[:, 0]
            else:
                self.intercept = coefs_exog
        else:
            self.intercept = np.zeros(self.neqs)

    def get_eq_index(self, name):
        """Return integer position of requested equation name"""
        return util.get_index(self.names, name)

    def __str__(self):
        output = f"VAR({self.k_ar:d}) process for {self.neqs:d}-dimensional response y_t"
        output += f"\nstable: {self.is_stable()}"
        output += f"\nmean: {self.mean()}"

        return output

    def is_stable(self, verbose=False):
        """
        Determine stability based on model coefficients

        Parameters
        ----------
        verbose : bool, optional
            Print eigenvalues of the VAR(1) companion

        Returns
        -------
        bool
            True if the process is stable, False otherwise.

        Notes
        -----
        Checks if det(I - Az) = 0 for any mod(z) <= 1, so all the eigenvalues of
        the companion matrix must lie inside the unit circle
        """
        return is_stable(self.coefs, verbose=verbose)

    @deprecate_kwarg("seed", "rng")
    def simulate_var(
        self, steps=None, offset=None, rng=None, initial_values=None, nsimulations=None
    ):
        """
        Simulate the VAR(p) process for the desired number of steps

        Parameters
        ----------
        steps : int, optional
            number of observations to simulate, this includes the initial
            observations to start the autoregressive process.
            If offset is not None, then exog of the model are used if they were
            provided in the model
        offset : array_like or None, optional
            If not None, then offset is added as an observation specific
            intercept to the autoregression. If it is None and either trend
            (including intercept) or exog were used in the VAR model, then
            the linear predictor of those components will be used as offset.
            This should have the same number of rows as steps, and the same
            number of columns as endogenous variables (neqs).

            .. versionchanged:: 0.16.0

               A DataFrame or a list is accepted. They raised an error.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Source of random numbers used for the simulation. If `rng` is
            None, a new ``Generator`` is created using fresh entropy from
            the operating system. If `rng` is an int, a new
            ``RandomState`` instance is created, seeded with `rng`; this
            integer-seeding behavior is deprecated and will change to
            creating a ``Generator`` in a future release. If `rng` is
            already a ``Generator`` or ``RandomState`` instance, that
            instance is used.
        seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               seed has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.
        initial_values : array_like, optional
            Initial values for use in the simulation. Shape should be
            (nlags, neqs) or (neqs,). Values should be ordered from less to
            most recent. Note that this values will be returned by the
            simulation as the first values of `endog_simulated` and they
            will count for the total number of steps.
        nsimulations : int, optional
            Number of simulations to perform. If `nsimulations` is None it will
            perform one simulation and return value will have shape (steps, neqs).

        Returns
        -------
        endog_simulated : ndarray
            Endog of the simulated VAR process. Shape will be (nsimulations, steps, neqs)
            or (steps, neqs) if `nsimulations` is None.
        """
        steps_ = None
        if offset is None:
            if self.k_exog_user > 0 or self.k_trend > 1:
                if getattr(self, "endog_lagged", None) is None:
                    raise ValueError(
                        "offset is required to simulate a VARProcess that "
                        "includes a trend beyond the constant or exog"
                    )
                # if more than intercept
                # endog_lagged contains all regressors, trend, exog_user
                # and lagged endog, trimmed initial observations
                offset = self.endog_lagged[:, : self.k_exog].dot(self.coefs_exog.T)
                steps_ = self.endog_lagged.shape[0]
            else:
                offset = self.intercept
        else:
            offset = array_like(offset, "offset", dtype=np.floating)
            steps_ = offset.shape[0]

        # default, but over written if exog or offset are used
        if steps is None:
            if steps_ is None:
                steps = 1000
            else:
                steps = steps_
        elif steps_ is not None and steps != steps_:
            raise ValueError(
                "if exog or offset are used, then steps must "
                "be equal to their length or None"
            )
        rng = check_random_state(rng, deprecated=True)
        y = util.varsim(
            self.coefs,
            offset,
            self.sigma_u,
            steps=steps,
            rng=rng,
            initial_values=initial_values,
            nsimulations=nsimulations,
        )
        return y

    @deprecate_kwarg("seed", "rng")
    def plotsim(self, steps=None, offset=None, rng=None):
        """Plot a simulation from the VAR(p) process for the desired number of steps"""
        y = self.simulate_var(steps=steps, offset=offset, rng=rng)
        return plotting.plot_mts(y)

    def intercept_longrun(self):
        r"""
        Long run intercept of stable VAR process

        Lütkepohl eq. 2.1.23

        .. math:: \mu = (I - A_1 - \dots - A_p)^{-1} \alpha

        where \alpha is the intercept (parameter of the constant)
        """
        return np.linalg.solve(self._char_mat, self.intercept)

    def mean(self):
        r"""
        Long run intercept of stable VAR process

        Warning: trend and exog except for intercept are ignored for this.
        This might change in future versions.

        Lütkepohl eq. 2.1.23

        .. math:: \mu = (I - A_1 - \dots - A_p)^{-1} \alpha

        where \alpha is the intercept (parameter of the constant)
        """
        return self.intercept_longrun()

    def ma_rep(self, maxn=10):
        r"""
        Compute MA(:math:`\infty`) coefficient matrices

        Parameters
        ----------
        maxn : int, optional
            Number of coefficient matrices to compute

        Returns
        -------
        coefs : ndarray (maxn + 1 x k x k)
            The matrices for the horizons 0, 1, ..., maxn, starting with the
            identity matrix.
        """
        return ma_rep(self.coefs, maxn=maxn)

    def orth_ma_rep(self, maxn=10, P=None):
        r"""
        Compute orthogonalized MA coefficient matrices using P matrix such
        that :math:`\Sigma_u = PP^\prime`. P defaults to the Cholesky
        decomposition of :math:`\Sigma_u`

        Parameters
        ----------
        maxn : int, optional
            Number of coefficient matrices to compute
        P : ndarray (k x k), optional
            Matrix such that Sigma_u = PP', defaults to Cholesky decomposition

        Returns
        -------
        coefs : ndarray (maxn + 1 x k x k)
            The matrices for the horizons 0, 1, ..., maxn, starting with P.
        """
        return orth_ma_rep(self, maxn, P)

    def long_run_effects(self):
        r"""
        Compute long-run effect of unit impulse

        .. math::

            \Psi_\infty = \sum_{i=0}^\infty \Phi_i
        """
        return np.linalg.inv(self._char_mat)

    @cache_readonly
    def _chol_sigma_u(self):
        return np.linalg.cholesky(self.sigma_u)

    @cache_readonly
    def _char_mat(self):
        """Characteristic matrix of the VAR"""
        return np.eye(self.neqs) - self.coefs.sum(0)

    def acf(self, nlags=None):
        """
        Compute theoretical autocovariance function

        Parameters
        ----------
        nlags : int, optional
            The number of lags to include in the autocovariance function. The
            default is the number of lags included in the model.

        Returns
        -------
        acf : ndarray (nlags + 1 x k x k)
            The autocovariances for the lags 0, 1, ..., nlags.
        """
        return var_acf(self.coefs, self.sigma_u, nlags=nlags)

    def acorr(self, nlags=None):
        """
        Autocorrelation function

        Parameters
        ----------
        nlags : int, optional
            The number of lags to include in the autocovariance function. The
            default is the number of lags included in the model.

        Returns
        -------
        acorr : ndarray
            Autocorrelation and cross correlations (nlags + 1, neqs, neqs)
            for the lags 0, 1, ..., nlags.
        """
        return util.acf_to_acorr(self.acf(nlags=nlags))

    def plot_acorr(self, nlags=10, linewidth=8):
        """
        Plot theoretical autocorrelation function

        Parameters
        ----------
        nlags : int, optional
            The number of lags to include in the plot.
        linewidth : int, optional
            The linewidth for the plots.

        Returns
        -------
        Figure
            Figure instance containing the plot.
        """
        fig = plotting.plot_full_acorr(self.acorr(nlags=nlags), linewidth=linewidth)
        return fig

    def forecast(self, y, steps, exog_future=None):
        """
        Produce linear minimum MSE forecasts for desired number of steps
        ahead, using prior values y

        Parameters
        ----------
        y : array_like (p x k)
            The observations before the forecast period, from the oldest to
            the most recent. At least p rows; the last p are used.

            .. versionchanged:: 0.16.0

               A DataFrame or a list is accepted. They raised an error.
        steps : int
        exog_future : array_like, optional
            Future values of the exogenous variables, including any trend
            and constant terms, needed to produce forecasts of `steps`
            periods ahead.

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired with the periods after the
               sample and with the exog of the model by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the forecasts. After statsmodels 0.18 is released, its index
               is matched to the index of these periods (if the model has a
               date or range index) and the columns of a DataFrame to the
               exog names of the model, as they are now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        Returns
        -------
        forecasts : ndarray (steps x neqs)

        Notes
        -----
        Lütkepohl pp 37-38

        A VARProcess that is not estimation results has no values of the
        trend or exog in the forecast period. Its only deterministic term
        can be the intercept, and `exog_future` must be None.

        .. versionchanged:: 0.16.0

           Forecasts of a VARProcess with at most an intercept work. They
           raised an AttributeError.
        """
        y = array_like(y, "y", dtype=np.floating, ndim=2)
        if not isinstance(self, VARResults):
            if exog_future is not None or self.k_trend > 1 or self.k_exog_user:
                raise ValueError(
                    "A VARProcess can only forecast with an intercept as the "
                    "only deterministic term and exog_future=None."
                )
            # The intercept is zero without a constant
            return forecast(y, self.coefs, self.intercept, steps)
        if self.exog is None and exog_future is not None:
            raise ValueError(
                "No exog in model, so no exog_future supported in forecast method."
            )
        steps = int_like(steps, "steps")
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        if self.exog is not None and exog_future is None:
            raise ValueError(
                "Please provide an exog_future argument to the forecast method."
            )

        if exog_future is not None and steps > 0:
            # The rows of exog_future are the periods after the sample
            exog_future = self.model._match_new_exog(
                exog_future, steps, "exog_future", self.k_exog_user
            )
        exog_future = array_like(exog_future, "exog_future", optional=True, ndim=2)
        if exog_future is not None:
            if exog_future.shape[0] != steps:
                err_msg = f"""\
exog_future only has {exog_future.shape[0]} observations. It must have \
steps ({steps}) observations.
"""
                raise ValueError(err_msg)
        trend_coefs = None if self.coefs_exog.size == 0 else self.coefs_exog.T

        exogs = []
        if self.trend.startswith("c"):  # constant term
            exogs.append(np.ones(steps))
        exog_lin_trend = np.arange(self.n_totobs + 1, self.n_totobs + 1 + steps)
        if "t" in self.trend:
            exogs.append(exog_lin_trend)
        if "tt" in self.trend:
            exogs.append(exog_lin_trend**2)
        if exog_future is not None:
            exogs.append(exog_future)

        if not exogs:
            exog_future = None
        else:
            exog_future = np.column_stack(exogs)
        return forecast(y, self.coefs, trend_coefs, steps, exog_future)

    def mse(self, steps):
        r"""
        Compute theoretical forecast error variance matrices

        Parameters
        ----------
        steps : int
            Number of steps ahead

        Returns
        -------
        forc_covs : ndarray (steps x neqs x neqs)

        Notes
        -----
        .. math:: \mathrm{MSE}(h) = \sum_{i=0}^{h-1} \Phi_i \Sigma_u \Phi_i^T
        """
        return forecast_cov(self.ma_rep(steps), self.sigma_u, steps)

    forecast_cov = mse

    def _forecast_vars(self, steps):
        covs = self.forecast_cov(steps)

        # Take diagonal for each cov
        inds = np.arange(self.neqs)
        return covs[:, inds, inds]

    def forecast_interval(self, y, steps, alpha=0.05, exog_future=None):
        """
        Construct forecast interval estimates assuming the y are Gaussian

        Parameters
        ----------
        y : array_like or None
            The initial values to use for the forecasts. If None,
            the last k_ar values of the original endogenous variables are
            used. A VARProcess that is not estimation results needs y.

            .. versionchanged:: 0.16.0

               None uses the last k_ar observations. It raised an
               AttributeError. A DataFrame or a list is accepted. They
               raised an error.
        steps : int
            Number of steps ahead to forecast
        alpha : float, optional
            The significance level for the confidence intervals.
        exog_future : array_like, optional
            Forecast values of the exogenous variables. Should include
            constant, trend, etc. as needed, including extrapolating out
            of sample.

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired with the periods after the
               sample and with the exog of the model by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the forecasts. After statsmodels 0.18 is released, its index
               is matched to the index of these periods (if the model has a
               date or range index) and the columns of a DataFrame to the
               exog names of the model, as they are now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        Returns
        -------
        ForecastInterval
            A result object with fields:

            point_forecast : ndarray
                Mean value of forecast
            forc_lower : ndarray
                Lower bound of confidence interval
            forc_upper : ndarray
                Upper bound of confidence interval

        Notes
        -----
        Lütkepohl pp. 39-40
        """
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        q = util.norm_signif_level(alpha)
        if y is None:
            if getattr(self, "endog", None) is None:
                raise ValueError(
                    "y is required, since a VARProcess that is not estimation "
                    "results has no observations."
                )
            y = self.endog[-self.k_ar :]

        point_forecast = self.forecast(y, steps, exog_future=exog_future)
        sigma = np.sqrt(self._forecast_vars(steps))

        forc_lower = point_forecast - q * sigma
        forc_upper = point_forecast + q * sigma

        return ForecastInterval(point_forecast, forc_lower, forc_upper)

    def to_vecm(self):
        """
        Convert the VAR(p) representation to a VECM error-correction form

        Returns
        -------
        dict
            A dict with keys ``"Gamma"`` and ``"Pi"`` holding the
            error-correction coefficient matrices.
        """
        k = self.coefs.shape[1]
        p = self.coefs.shape[0]
        A = self.coefs
        pi = -(np.identity(k) - np.sum(A, 0))
        gamma = np.zeros((p - 1, k, k))
        for i in range(p - 1):
            gamma[i] = -(np.sum(A[i + 1 :], 0))
        gamma = np.concatenate(gamma, 1)
        return {"Gamma": gamma, "Pi": pi}


# ----------------------------------------------------------------------------
# VARResults class


class VARResults(VARProcess):
    """
    Estimate VAR(p) process with fixed number of lags

    Parameters
    ----------
    endog : ndarray
    endog_lagged : ndarray
    params : ndarray
    sigma_u : ndarray
    lag_order : int
    model : VAR, optional
        The VAR model instance used to produce the results.
    trend : {"n", "c", "ct", "ctt"}, optional
    names : sequence of str, optional
        List of names of the endogenous variables in order of appearance in
        `endog`.
    dates : array_like, optional
    exog : ndarray, optional

    Attributes
    ----------
    coefs : ndarray (p x K x K)
        Estimated A_i matrices, A_i = coefs[i-1]
    dates : array_like
    endog : ndarray
    endog_lagged : ndarray
    k_ar : int
        Order of VAR process
    k_trend : int
    model : VAR
        A copy of the model that was fit, with the regressor names of this
        fit.
    names : list of str
        variable names
    neqs : int
        Number of variables (equations)
    nobs : int
    n_totobs : int
    params : ndarray ((Kp + 1) x K)
        A_i matrices and intercept in stacked form [int A_1 ... A_p]
    sigma_u : ndarray (K x K)
        Estimate of white noise process variance Var[u_t]
    """

    _model_type = "VAR"

    def __init__(
        self,
        endog,
        endog_lagged,
        params,
        sigma_u,
        lag_order,
        model=None,
        trend="c",
        names=None,
        dates=None,
        exog=None,
    ):

        self.model = model
        self.endog = endog
        self.endog_lagged = endog_lagged
        self.dates = dates

        self.n_totobs, neqs = self.endog.shape
        self.nobs = self.n_totobs - lag_order
        self.trend = trend
        k_trend = util.get_trendorder(trend)
        self.exog_names = util.make_lag_names(
            names, lag_order, k_trend, model.data.orig_exog
        )
        self.params = params
        self.exog = exog

        # Initialize VARProcess parent class
        # construct coefficient matrices
        # Each matrix needs to be transposed
        endog_start = k_trend
        if exog is not None:
            k_exog_user = exog.shape[1]
            endog_start += k_exog_user
        else:
            k_exog_user = 0
        reshaped = self.params[endog_start:]
        reshaped = reshaped.reshape((lag_order, neqs, neqs))
        # Need to transpose each coefficient matrix
        coefs = reshaped.swapaxes(1, 2).copy()

        self.coefs_exog = params[:endog_start].T
        self.k_exog = self.coefs_exog.shape[1]
        self.k_exog_user = k_exog_user

        # maybe change to params class, distinguish exog_all versus exog_user
        # see issue #4535
        _params_info = {
            "k_trend": k_trend,
            "k_exog_user": k_exog_user,
            "k_ar": lag_order,
        }
        super().__init__(
            coefs,
            self.coefs_exog,
            sigma_u,
            names=names,
            _params_info=_params_info,
        )

    def plot(self):
        """Plot input time series"""
        return plotting.plot_mts(self.endog, names=self.names, index=self.dates)

    @property
    def df_model(self):
        """
        Number of estimated parameters per equation, including the
        intercept / trends

        Each equation in the VAR is estimated by OLS, so this counts the
        number of free parameters entering each individual equation:
        ``neqs * k_ar`` lagged terms plus ``k_exog`` deterministic terms.
        It is not the total number of estimated coefficients across all
        equations.
        """
        return self.neqs * self.k_ar + self.k_exog

    @property
    def df_resid(self):
        """Number of observations minus number of estimated parameters"""
        return self.nobs - self.df_model

    @cache_readonly
    def fittedvalues(self):
        """The predicted insample values of the response variables of the model"""
        return np.dot(self.endog_lagged, self.params)

    @cache_readonly
    def resid(self):
        """Residuals of response variable resulting from estimated coefficients"""
        return self.endog[self.k_ar :] - self.fittedvalues

    def sample_acov(self, nlags=1):
        """
        Compute sample autocovariance (including lag 0)

        Parameters
        ----------
        nlags : int, optional
            The number of lags to include, not counting the zero lag.

        Returns
        -------
        acov : ndarray
            Autocovariances of the endogenous variables, shape
            (nlags + 1, neqs, neqs).
        """
        return _compute_acov(self.endog[self.k_ar :], nlags=nlags)

    def sample_acorr(self, nlags=1):
        """
        Compute sample autocorrelation (including lag 0)

        Parameters
        ----------
        nlags : int, optional
            The number of lags to include, not counting the zero lag.

        Returns
        -------
        acorr : ndarray
            Autocorrelations of the endogenous variables, shape
            (nlags + 1, neqs, neqs).
        """
        acovs = self.sample_acov(nlags=nlags)
        return _acovs_to_acorrs(acovs)

    def plot_sample_acorr(self, nlags=10, linewidth=8):
        """
        Plot sample autocorrelation function

        Parameters
        ----------
        nlags : int, optional
            The number of lags to use in compute the autocorrelation. Does
            not count the zero lag, which will be returned.
        linewidth : int, optional
            The linewidth for the plots.

        Returns
        -------
        Figure
            The figure that contains the plot axes.
        """
        fig = plotting.plot_full_acorr(
            self.sample_acorr(nlags=nlags), linewidth=linewidth
        )
        return fig

    def resid_acov(self, nlags=1):
        """
        Compute centered sample autocovariance (including lag 0)

        Parameters
        ----------
        nlags : int, optional

        Returns
        -------
        acov : ndarray
            Autocovariances of the residuals, shape (nlags + 1, neqs, neqs).
        """
        return _compute_acov(self.resid, nlags=nlags)

    def resid_acorr(self, nlags=1):
        """
        Compute sample autocorrelation (including lag 0)

        Parameters
        ----------
        nlags : int, optional

        Returns
        -------
        acorr : ndarray
            Autocorrelations of the residuals, shape (nlags + 1, neqs, neqs).
        """
        acovs = self.resid_acov(nlags=nlags)
        return _acovs_to_acorrs(acovs)

    @cache_readonly
    def resid_corr(self):
        """
        Centered residual correlation matrix

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        return self.resid_acorr(0)[0]

    @cache_readonly
    def sigma_u_mle(self):
        """(Biased) maximum likelihood estimate of noise process covariance"""
        if not self.df_resid:
            return np.zeros_like(self.sigma_u)
        return self.sigma_u * self.df_resid / self.nobs

    def cov_params(self):
        """Estimated variance-covariance of model coefficients

        Notes
        -----
        Covariance of vec(B), where B is the matrix
        [params_for_deterministic_terms, A_1, ..., A_p] with the shape
        (K x (Kp + number_of_deterministic_terms))
        Adjusted to be an unbiased estimator
        Ref: Lütkepohl p.74-75
        """
        z = self.endog_lagged
        return np.kron(np.linalg.inv(z.T @ z), self.sigma_u)

    def cov_ybar(self):
        r"""Asymptotically consistent estimate of covariance of the sample mean

        .. math::

            \sqrt(T) (\bar{y} - \mu) \rightarrow
                  {\cal N}(0, \Sigma_{\bar{y}}) \\

            \Sigma_{\bar{y}} = B \Sigma_u B^\prime, \text{where }
                  B = (I_K - A_1 - \cdots - A_p)^{-1}

        Notes
        -----
        Lütkepohl Proposition 3.3
        """

        Ainv = np.linalg.inv(np.eye(self.neqs) - self.coefs.sum(0))
        return Ainv @ self.sigma_u @ Ainv.T

    # ------------------------------------------------------------
    # Estimation-related things

    @cache_readonly
    def _zz(self):
        # Z'Z
        return np.dot(self.endog_lagged.T, self.endog_lagged)

    @property
    def _cov_alpha(self):
        """
        Estimated covariance matrix of model coefficients w/o exog
        """
        # drop exog
        kn = self.k_exog * self.neqs
        return self.cov_params()[kn:, kn:]

    @cache_readonly
    def _cov_sigma(self):
        """
        Estimated covariance matrix of vech(sigma_u)
        """
        D_K = tsa.duplication_matrix(self.neqs)
        D_Kinv = np.linalg.pinv(D_K)

        sigxsig = np.kron(self.sigma_u, self.sigma_u)
        return 2 * D_Kinv @ sigxsig @ D_Kinv.T

    @cache_readonly
    def llf(self):
        "Compute VAR(p) loglikelihood"
        return var_loglike(None, self.sigma_u_mle, self.nobs)

    @cache_readonly
    def stderr(self):
        """Standard errors of coefficients, reshaped to match in size"""
        stderr = np.sqrt(np.diag(self.cov_params()))
        return stderr.reshape((self.df_model, self.neqs), order="C")

    bse = stderr  # statsmodels interface?

    @cache_readonly
    def stderr_endog_lagged(self):
        """
        Standard errors of the lagged endogenous variables

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        start = self.k_exog
        return self.stderr[start:]

    @cache_readonly
    def stderr_dt(self):
        """
        Standard errors of the deterministic terms and exogenous variables

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        end = self.k_exog
        return self.stderr[:end]

    @cache_readonly
    def tvalues(self):
        """
        Compute t-statistics. Use Student-t(T - Kp - 1) = t(df_resid) to
        test significance.
        """
        return self.params / self.stderr

    @cache_readonly
    def tvalues_endog_lagged(self):
        """
        t-statistics of the lagged endogenous variables

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        start = self.k_exog
        return self.tvalues[start:]

    @cache_readonly
    def tvalues_dt(self):
        """
        t-statistics of the deterministic terms and exogenous variables

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        end = self.k_exog
        return self.tvalues[:end]

    @cache_readonly
    def pvalues(self):
        """
        Two-sided p-values for model coefficients from Student t-distribution
        """
        # return stats.t.sf(np.abs(self.tvalues), self.df_resid)*2
        return 2 * stats.norm.sf(np.abs(self.tvalues))

    @cache_readonly
    def pvalues_endog_lagged(self):
        """
        p-values of the lagged endogenous variables

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        start = self.k_exog
        return self.pvalues[start:]

    @cache_readonly
    def pvalues_dt(self):
        """
        p-values of the deterministic terms and exogenous variables

        .. versionchanged:: 0.16.0

           This is a DataFrame for pandas data. It was always an ndarray.
        """
        end = self.k_exog
        return self.pvalues[:end]

    # todo: ------------------------------------------------------------------

    def plot_forecast(self, steps, alpha=0.05, plot_stderr=True):
        """
        Plot forecast

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast.
        alpha : float, optional
            The significance level for the confidence intervals.
        plot_stderr : bool, optional
            If True, plot the confidence interval around the forecast.

        Returns
        -------
        Figure
            The figure that contains the plot.
        """
        _forecast_result = self.forecast_interval(
            self.endog[-self.k_ar :], steps, alpha=alpha
        )
        mid = _forecast_result.point_forecast
        lower = _forecast_result.forc_lower
        upper = _forecast_result.forc_upper
        fig = plotting.plot_var_forc(
            self.endog,
            mid,
            upper,
            lower,
            names=self.names,
            plot_stderr=plot_stderr,
        )
        return fig

    # Forecast error covariance functions

    def forecast_cov(self, steps=1, method="mse"):
        r"""Compute forecast covariance matrices for desired number of steps

        Parameters
        ----------
        steps : int, optional
            Number of steps ahead to compute forecast covariances for.
        method : {"mse", "auto"}, optional
            If "mse", use the forecast MSE, ignoring parameter uncertainty.
            If "auto", also take parameter uncertainty into account by adding
            the forecast error covariance due to parameter uncertainty; this
            is currently only supported if there is no exogenous data and the
            trend is one of "n" or "c".

            .. versionchanged:: 0.16.0

               "auto" adds the parameter uncertainty for trend "n". It
               returned the MSE. With trend "n" and one exog variable that
               is not constant, "auto" raises a ValueError. It treated the
               variable as a constant.

            .. deprecated:: 0.16.0

               "auto" with another trend or with exog returns the MSE and
               issues a FutureWarning. It will raise a ValueError after
               statsmodels 0.18 is released.

        Returns
        -------
        covs : ndarray (steps x k x k)

        Notes
        -----
        .. math:: \Sigma_{\hat y}(h) = \Sigma_y(h) + \Omega(h) / T

        Ref: Lütkepohl pp. 96-97
        """
        fc_cov = self.mse(steps)
        if method == "mse":
            pass
        elif method == "auto":
            # Supported: trend "n" or "c" without exog, and trend "n" with a
            # constant exog column, which is the same model as trend "c"
            const_exog = (
                self.k_trend == 0
                and self.k_exog_user == 1
                and np.ptp(self.endog_lagged[:, 0]) == 0
            )
            if (self.k_exog_user == 0 and self.k_trend < 2) or const_exog:
                fc_cov += self._omega_forc_cov(steps) / self.nobs
                warnings.warn(
                    "forecast cov takes parameter uncertainty into account",
                    OutputWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            elif self.k_trend == 0 and self.k_exog_user == 1:
                raise ValueError(
                    'method="auto" does not support exog. With trend="n" and '
                    "one exog variable, it was treated as a constant."
                )
            else:
                warnings.warn(
                    'method="auto" supports only trend "n" or "c" without exog '
                    "and returns the forecast MSE in other cases. This is "
                    "deprecated and will raise a ValueError after statsmodels "
                    '0.18 is released. Use method="mse" instead.',
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        else:
            raise ValueError("method has to be either 'mse' or 'auto'")

        return fc_cov

    # Monte Carlo irf standard errors
    @deprecate_kwarg("seed", "rng")
    def irf_errband_mc(
        self,
        orth=False,
        repl=1000,
        steps=10,
        signif=0.05,
        rng=None,
        burn=100,
        cum=False,
    ):
        """
        Compute Monte Carlo integrated error bands assuming normally
        distributed for impulse response functions

        Parameters
        ----------
        orth : bool, optional
            Compute orthogonalized impulse response error bands. The default
            is False.
        repl : int, optional
            number of Monte Carlo replications to perform. The default is
            1000. If ``round(signif / 2 * repl)`` is 0, the lower band is the
            smallest of the simulated values. For ``signif=0.05`` this is the
            case for 20 or fewer replications, and the band is then the range
            of the simulated values.

            .. versionchanged:: 0.16.0

               The lower band of so few replications was the largest of the
               simulated values, so that for ``signif=0.05`` the band had
               zero width.
        steps : int, optional
            number of impulse response periods. The default is 10.
        signif : float, optional
            Significance level for error bars, must be between 0 and 1,
            defaults to 95% CI (0.05).
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Source of random numbers used for the Monte Carlo
            replications. If `rng` is None, a new ``Generator`` is
            created using fresh entropy from the operating system. If
            `rng` is an int, a new ``RandomState`` instance is created,
            seeded with `rng`; this integer-seeding behavior is
            deprecated and will change to creating a ``Generator`` in a
            future release. If `rng` is already a ``Generator`` or
            ``RandomState`` instance, that instance is used.
        seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               seed has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.
        burn : int, optional
            number of initial observations to discard for simulation. The
            default is 100.
        cum : bool, optional
            produce cumulative irf error bands. The default is False.

        Returns
        -------
        ErrorBand
            A result object with fields ``lower`` and ``upper``, the
            ``signif / 2`` and ``1 - signif / 2`` quantiles of the simulated
            impulse responses, each of shape (steps + 1, neqs, neqs).

        Notes
        -----
        Lütkepohl (2005) Appendix D

        The replications are those of `irf_resim`.

        .. versionchanged:: 0.16.0

           With exog, the simulated series contain the effect of the exog of
           the sample. They did not, so the simulated coefficients varied too
           much and the bands were too wide.
        """
        ma_coll = self.irf_resim(
            orth=orth, repl=repl, steps=steps, rng=rng, burn=burn, cum=cum
        )

        return _mc_error_band(ma_coll, signif)

    @deprecate_kwarg("seed", "rng")
    def irf_resim(self, orth=False, repl=1000, steps=10, rng=None, burn=100, cum=False):
        """
        Simulates impulse response function, returning an array of simulations.

        Used for Sims-Zha ([SimsZha1999]_) error band calculation.

        Parameters
        ----------
        orth : bool, optional
            Compute orthogonalized impulse response error bands. The default
            is False.
        repl : int, optional
            number of Monte Carlo replications to perform. The default is
            1000.
        steps : int, optional
            number of impulse response periods. The default is 10.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Source of random numbers used for the Monte Carlo
            replications. If `rng` is None, a new ``Generator`` is
            created using fresh entropy from the operating system. If
            `rng` is an int, a new ``RandomState`` instance is created,
            seeded with `rng`; this integer-seeding behavior is
            deprecated and will change to creating a ``Generator`` in a
            future release. If `rng` is already a ``Generator`` or
            ``RandomState`` instance, that instance is used.
        seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               seed has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.
        burn : int, optional
            number of initial observations to discard for simulation. The
            default is 100.
        cum : bool, optional
            produce cumulative irf error bands. The default is False.

        Returns
        -------
        ndarray
            Array of simulated impulse response functions.

        Notes
        -----
        Each replication simulates a sample of the size of the data from the
        estimated VAR with normal errors, after `burn` discarded values, and
        fits the VAR to it. With exog, the exog of the sample enters the
        simulated series and the burn periods repeat its first values.

        .. versionchanged:: 0.16.0

           With exog, the simulated series contain the effect of the exog of
           the sample. They did not, so the simulated coefficients varied too
           much and the bands were too wide.

        .. [SimsZha1999] Sims, Christoper A., and Tao Zha. 1999. "Error Bands
           for Impulse Responses". Econometrica 67: 1113-1155.
        """
        neqs = self.neqs
        k_ar = self.k_ar
        coefs = self.coefs
        sigma_u = self.sigma_u
        intercept = self.intercept
        nobs = self.nobs
        nobs_original = nobs + k_ar

        ma_coll = np.zeros((repl, steps + 1, neqs, neqs))

        # Normalize once so that the same generator instance is advanced
        # across replications instead of being re-seeded from the same
        # raw seed on every iteration, which would otherwise make every
        # replication identical.
        rng = check_random_state(rng, deprecated=True)

        if self.exog is not None:
            # the simulated series need the exog terms of the model
            time = np.arange(1.0, nobs_original + 1)
            det = np.column_stack(
                (np.vander(time, self.k_trend, increasing=True), self.exog)
            )
            offset = det @ self.coefs_exog.T
            intercept = np.concatenate((np.repeat(offset[:1], burn, 0), offset))

        def fill_coll(sim):
            ret = VAR(sim, exog=self.exog).fit(maxlags=k_ar, trend=self.trend)
            ret = ret.orth_ma_rep(maxn=steps) if orth else ret.ma_rep(maxn=steps)
            return ret.cumsum(axis=0) if cum else ret

        for i in range(repl):
            # discard first burn to eliminate correct for starting bias
            sim = util.varsim(
                coefs,
                intercept,
                sigma_u,
                rng=rng,
                steps=nobs_original + burn,
            )
            sim = sim[burn:]
            ma_coll[i, :, :, :] = fill_coll(sim)

        return ma_coll

    def _omega_forc_cov(self, steps):
        # Approximate MSE matrix \Omega(h) as defined in Lut p97
        G = self._zz
        Ginv = np.linalg.inv(G)

        # memoize powers of B for speedup
        # TODO: see if can memoize better
        # TODO: much lower-hanging fruit in caching `np.trace` below.
        B = self._bmat_forc_cov()
        _B = {}

        def bpow(i):
            if i not in _B:
                _B[i] = np.linalg.matrix_power(B, i)

            return _B[i]

        phis = self.ma_rep(steps)
        sig_u = self.sigma_u

        omegas = np.zeros((steps, self.neqs, self.neqs))
        for h in range(1, steps + 1):
            if h == 1:
                omegas[h - 1] = self.df_model * self.sigma_u
                continue

            om = omegas[h - 1]
            for i in range(h):
                for j in range(h):
                    Bi = bpow(h - 1 - i)
                    Bj = bpow(h - 1 - j)
                    mult = np.trace(Bi.T @ Ginv @ Bj @ G)
                    om += mult * phis[i] @ sig_u @ phis[j].T
            omegas[h - 1] = om

        return omegas

    def _bmat_forc_cov(self):
        # B as defined on p. 96 of Lut
        upper = np.zeros((self.k_exog, self.df_model))
        upper[:, : self.k_exog] = np.eye(self.k_exog)

        lower_dim = self.neqs * (self.k_ar - 1)
        eye = np.eye(lower_dim)
        lower = np.column_stack(
            (
                np.zeros((lower_dim, self.k_exog)),
                eye,
                np.zeros((lower_dim, self.neqs)),
            )
        )

        return np.vstack((upper, self.params.T, lower))

    def summary(self):
        """Compute console output summary of estimates

        Returns
        -------
        summary : VARSummary
        """
        return VARSummary(self)

    def irf(self, periods=10, var_decomp=None, var_order=None):
        """Analyze impulse responses to shocks in system

        Parameters
        ----------
        periods : int, optional
        var_decomp : ndarray (k x k), lower triangular, optional
            Must satisfy Omega = P P', where P is the passed matrix. Defaults
            to Cholesky decomposition of Omega
        var_order : sequence, optional
            Alternate variable order for Cholesky decomposition. Not
            implemented: any value other than None raises
            NotImplementedError. Use reorder to change the order.

        Returns
        -------
        irf : IRAnalysis
        """
        if var_order is not None:
            raise NotImplementedError("alternate variable order not implemented (yet)")

        periods = int_like(periods, "periods")
        if periods < 0:
            raise ValueError(f"periods must be non-negative, got {periods}")
        return IRAnalysis(self, P=var_decomp, periods=periods)

    def fevd(self, periods=10, var_decomp=None):
        """
        Compute forecast error variance decomposition ("fevd")

        Parameters
        ----------
        periods : int, optional
            Number of periods to compute the FEVD for.
        var_decomp : ndarray (k x k), lower triangular, optional
            Must satisfy Omega = P P', where P is the passed matrix. Defaults
            to Cholesky decomposition of Omega.

        Returns
        -------
        fevd : FEVD instance
        """
        return FEVD(self, P=var_decomp, periods=periods)

    def reorder(self, order):
        """
        Reorder variables for structural specification

        Parameters
        ----------
        order : sequence of int or str
            The new order of the variables, specified either by integer
            position or by variable name. Must contain all of the
            variables exactly once.

        Returns
        -------
        VARResults
            A new results instance with the variables reordered.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Results with any trend and with exog can be reordered. With
           ``trend="n"`` and one exog variable the coefficients of the
           reordered results were wrong; other trends than "c", and exog,
           raised an error.
        """
        if len(order) != len(self.params[0, :]):
            raise ValueError(
                "Reorder specification length should match "
                "number of endogenous variables"
            )
        # This converts order to list of integers if given as strings
        if isinstance(order[0], str):
            order_new = []
            for i, _ in enumerate(order):
                order_new.append(self.names.index(order[i]))
            order = order_new
        return _reordered(self, order)

    # -----------------------------------------------------------
    # VAR Diagnostics: Granger-causality, whiteness of residuals,
    #                  normality, etc

    def test_causality(self, caused, causing=None, kind="f", signif=0.05):
        """
        Test Granger causality

        Parameters
        ----------
        caused : int or str or sequence of int or str
            If int or str, test whether the variable specified via this index
            (int) or name (str) is Granger-caused by the variable(s) specified
            by `causing`.
            If a sequence of int or str, test whether the corresponding
            variables are Granger-caused by the variable(s) specified
            by `causing`.

            .. versionchanged:: 0.16.0

               A 0-d integer array is an index, as an int is, in `caused`
               and `causing`. It raised a TypeError. A bool in `caused` or a
               NumPy bool raises a TypeError.

            .. deprecated:: 0.16.0

               True and False in `causing`, which are the variables with
               index 1 and 0, emit a ``FutureWarning`` and will raise a
               ``TypeError`` in statsmodels 0.18.
        causing : int or str or sequence of int or str or None, optional
            If int or str, test whether the variable specified via this index
            (int) or name (str) is Granger-causing the variable(s) specified by
            `caused`.
            If a sequence of int or str, test whether the corresponding
            variables are Granger-causing the variable(s) specified by
            `caused`.
            If None, `causing` is assumed to be the complement of `caused`.

            .. versionchanged:: 0.16.0

               With None, the results name the complement of `caused` as
               `causing`; they named `caused`. Unless `caused` held half of
               the variables, the test raised an error.
        kind : {'f', 'wald'}, optional
            Perform F-test or Wald (chi-sq) test
        signif : float, optional
            Significance level for computing critical values for test,
            defaulting to standard 0.05 level

        Returns
        -------
        results : CausalityTestResults

        Notes
        -----
        Null hypothesis is that there is no Granger-causality for the indicated
        variables. The degrees of freedom in the F-test are based on the
        number of variables in the VAR system, that is, degrees of freedom
        are equal to the number of equations in the VAR times degree of freedom
        of a single equation.

        Test for Granger-causality as described in chapter 7.6.3 of [1]_.
        Test H0: "`causing` does not Granger-cause the remaining variables of
        the system" against  H1: "`causing` is Granger-causal for the
        remaining variables".

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series*
           *Analysis*. Springer.
        """
        if not (0 < signif < 1):
            raise ValueError("signif has to be between 0 and 1")

        # A variable is a name or an index (strict)
        if isinstance(caused, str) or is_int_like(caused, strict=True):
            caused = [caused]
        if not all(isinstance(c, str) or is_int_like(c, strict=True) for c in caused):
            raise TypeError(
                "caused has to be of type string or int (or a "
                "sequence of these types)."
            )
        caused = [
            self.names[int(c)] if is_int_like(c, strict=True) else c
            for c in caused
        ]
        caused_ind = [util.get_index(self.names, c) for c in caused]

        if causing is not None:

            causing = util._causing_bool_to_int(causing)
            if isinstance(causing, str) or is_int_like(causing, strict=True):
                causing = [causing]
            if not all(
                isinstance(c, str) or is_int_like(c, strict=True) for c in causing
            ):
                raise TypeError(
                    "causing has to be of type string or int (or "
                    "a sequence of these types) or None."
                )
            causing = [
                self.names[int(c)] if is_int_like(c, strict=True) else c
                for c in causing
            ]
            causing_ind = [util.get_index(self.names, c) for c in causing]
        else:
            causing_ind = [i for i in range(self.neqs) if i not in caused_ind]
            causing = [self.names[c] for c in causing_ind]

        k, p = self.neqs, self.k_ar
        if p == 0:
            err = "Cannot test Granger Causality in a model with 0 lags."
            raise RuntimeError(err)

        # number of restrictions
        num_restr = len(causing) * len(caused) * p
        num_det_terms = self.k_exog

        # Make restriction matrix
        C = np.zeros((num_restr, k * num_det_terms + k**2 * p), dtype=float)
        cols_det = k * num_det_terms
        row = 0
        for j in range(p):
            for ing_ind in causing_ind:
                for ed_ind in caused_ind:
                    C[row, cols_det + ed_ind + k * ing_ind + k**2 * j] = 1
                    row += 1

        # Lütkepohl 3.6.5
        Cb = np.dot(C, vec(self.params.T))
        middle = np.linalg.inv(C @ self.cov_params() @ C.T)

        # wald statistic
        lam_wald = statistic = Cb @ middle @ Cb

        if kind.lower() == "wald":
            df = num_restr
            dist = stats.chi2(df)
        elif kind.lower() == "f":
            statistic = lam_wald / num_restr
            df = (num_restr, k * self.df_resid)
            dist = stats.f(*df)
        else:
            raise ValueError(f"kind {kind} not recognized")

        pvalue = dist.sf(statistic)
        crit_value = dist.ppf(1 - signif)

        return CausalityTestResults(
            causing,
            caused,
            statistic,
            crit_value,
            pvalue,
            df,
            signif,
            test="granger",
            method=kind,
        )

    def test_inst_causality(self, causing, signif=0.05):
        """
        Test for instantaneous causality

        Parameters
        ----------
        causing : int or str or sequence of int or str
            If int or str, test whether the corresponding variable is causing
            the remaining variables of the system.
            If sequence of int or str, test whether the corresponding
            variables are causing the remaining variables of the system.

            .. versionchanged:: 0.16.0

               A 0-d integer array is an index, as an int is. It raised a
               TypeError. A bool is not an index and raises a TypeError:
               True was the variable with index 1.
        signif : float, optional
            Significance level, between 0 and 1, for computing critical
            values for test, defaulting to standard 0.05 level

        Returns
        -------
        results : CausalityTestResults
            The test results. Its attributes include ``test_statistic``,
            ``crit_value`` and ``pvalue`` of the Chi^2-distribution with
            ``df`` degrees of freedom, ``conclusion`` ("reject" or
            "fail to reject") and ``signif``.

        Notes
        -----
        Test for instantaneous causality as described in chapters 3.6.3 and
        7.6.4 of [1]_.
        Test H0: "No instantaneous causality between caused and causing"
        against H1: "Instantaneous causality between caused and causing
        exists".

        Instantaneous causality is a symmetric relation (i.e., if causing is
        "instantaneously causing" caused, then also caused is "instantaneously
        causing" causing), thus the naming of the parameters (which is chosen
        to be in accordance with test_granger_causality()) may be misleading.

        This method is not returning the same result as JMulTi. This is
        because the test is based on a VAR(k_ar) model in statsmodels
        (in accordance to pp. 104, 320-321 in [1]_) whereas JMulTi seems
        to be using a VAR(k_ar+1) model.

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series*
           *Analysis*. Springer.
        """
        if not (0 < signif < 1):
            raise ValueError("signif has to be between 0 and 1")

        # A variable is a name or an index (strict)
        if isinstance(causing, str) or is_int_like(causing, strict=True):
            causing = [causing]
        if not all(isinstance(c, str) or is_int_like(c, strict=True) for c in causing):
            raise TypeError(
                "causing has to be of type string or int (or a "
                "a sequence of these types)."
            )
        causing = [
            self.names[int(c)] if is_int_like(c, strict=True) else c
            for c in causing
        ]
        causing_ind = [util.get_index(self.names, c) for c in causing]

        caused_ind = [i for i in range(self.neqs) if i not in causing_ind]
        caused = [self.names[c] for c in caused_ind]

        # Note: JMulTi seems to be using k_ar+1 instead of k_ar
        k, t = self.neqs, self.nobs

        num_restr = len(causing) * len(caused)  # called N in Lütkepohl

        sigma_u = self.sigma_u
        vech_sigma_u = util.vech(sigma_u)
        sig_mask = np.zeros(sigma_u.shape)
        # set =1 twice to ensure, that all the ones needed are below the main
        # diagonal:
        sig_mask[np.ix_(causing_ind, caused_ind)] = 1
        sig_mask[np.ix_(caused_ind, causing_ind)] = 1
        vech_sig_mask = util.vech(sig_mask)
        inds = np.nonzero(vech_sig_mask)[0]

        # Make restriction matrix
        C = np.zeros((num_restr, len(vech_sigma_u)), dtype=float)
        for row in range(num_restr):
            C[row, inds[row]] = 1
        Cs = np.dot(C, vech_sigma_u)
        d = np.linalg.pinv(duplication_matrix(k))
        Cd = np.dot(C, d)
        middle = np.linalg.inv(Cd @ np.kron(sigma_u, sigma_u) @ Cd.T) / 2

        wald_statistic = t * (Cs.T @ middle @ Cs)
        df = num_restr
        dist = stats.chi2(df)

        pvalue = dist.sf(wald_statistic)
        crit_value = dist.ppf(1 - signif)

        return CausalityTestResults(
            causing,
            caused,
            wald_statistic,
            crit_value,
            pvalue,
            df,
            signif,
            test="inst",
            method="wald",
        )

    def test_whiteness(self, nlags=10, signif=0.05, adjusted=False):
        """
        Residual whiteness tests using Portmanteau test

        Parameters
        ----------
        nlags : int, optional
            The number of lags tested must be larger than the number of lags
            included in the VAR model.
        signif : float, optional
            The significance level of the test, between 0 and 1.

            .. deprecated:: 0.16.0

               signif=0 and signif=1, which give an infinite and a zero
               critical value, emit a ``FutureWarning`` and will raise a
               ``ValueError`` in statsmodels 0.18.
        adjusted : bool, optional
            Flag indicating to apply small-sample adjustments. The default
            is False.

        Returns
        -------
        WhitenessTestResults
            The test results.

        Notes
        -----
        Test the whiteness of the residuals using the Portmanteau test as
        described in [1]_, chapter 4.4.3.

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series*
           *Analysis*. Springer.
        """
        if nlags - self.k_ar <= 0:
            raise ValueError(
                "The whiteness test can only be used when nlags "
                "is larger than the number of lags included in "
                f"the model ({self.k_ar})."
            )
        statistic = 0
        u = np.asarray(self.resid)
        acov_list = _compute_acov(u, nlags)
        cov0_inv = np.linalg.inv(acov_list[0])
        for t in range(1, nlags + 1):
            ct = acov_list[t]
            to_add = np.trace(ct.T @ cov0_inv @ ct @ cov0_inv)
            if adjusted:
                to_add /= self.nobs - t
            statistic += to_add
        statistic *= self.nobs**2 if adjusted else self.nobs
        df = self.neqs**2 * (nlags - self.k_ar)
        signif = float_like(signif, "signif")
        if not 0 <= signif <= 1:
            raise ValueError(f"signif must be in the range (0, 1), got {signif}")
        if signif in (0, 1):
            warnings.warn(
                f"signif={signif:g} is deprecated and will raise a ValueError "
                "in statsmodels 0.18. The critical value is infinite for "
                "signif=0 and zero for signif=1. Pass signif in (0, 1).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        dist = stats.chi2(df)
        pvalue = dist.sf(statistic)
        crit_value = dist.ppf(1 - signif)

        return WhitenessTestResults(
            statistic, crit_value, pvalue, df, signif, nlags, adjusted
        )

    def plot_acorr(self, nlags=10, resid=True, linewidth=8):
        r"""
        Plot autocorrelation of sample (endog) or residuals

        Sample (Y) or Residual autocorrelations are plotted together with the
        standard :math:`2 / \sqrt{T}` bounds.

        Parameters
        ----------
        nlags : int, optional
            number of lags to display (excluding 0)
        resid : bool, optional
            If True, then the autocorrelation of the residuals is plotted
            If False, then the autocorrelation of endog is plotted.
        linewidth : int, optional
            width of vertical bars

        Returns
        -------
        Figure
            Figure instance containing the plot.
        """
        if resid:
            acorrs = self.resid_acorr(nlags)
        else:
            acorrs = self.sample_acorr(nlags)

        bound = 2 / np.sqrt(self.nobs)

        fig = plotting.plot_full_acorr(
            acorrs[1:],
            xlabel=np.arange(1, nlags + 1),
            err_bound=bound,
            linewidth=linewidth,
        )
        fig.suptitle(r"ACF plots for residuals with $2 / \sqrt{T}$ bounds ")
        return fig

    def test_normality(self, signif=0.05):
        """
        Test assumption of normal-distributed errors using Jarque-Bera-style
        omnibus Chi^2 test.

        Parameters
        ----------
        signif : float, optional
            Test significance level.

        Returns
        -------
        result : NormalityTestResults

        Notes
        -----
        H0 (null) : data are generated by a Gaussian-distributed process
        """
        return test_normality(self, signif=signif)

    @cache_readonly
    def detomega(self):
        r"""
        Return determinant of white noise covariance with degrees of freedom
        correction:

        .. math::

            \hat \Omega = \frac{T}{T - Kp - 1} \hat \Omega_{\mathrm{MLE}}
        """
        return np.linalg.det(self.sigma_u)

    @cache_readonly
    def info_criteria(self):
        "information criteria for lagorder selection"
        nobs = self.nobs
        neqs = self.neqs
        lag_order = self.k_ar
        free_params = lag_order * neqs**2 + neqs * self.k_exog
        if self.df_resid:
            ld = logdet_symm(self.sigma_u_mle)
        else:
            ld = -np.inf

        # See Lütkepohl pp. 146-150

        aic = ld + (2.0 / nobs) * free_params
        bic = ld + (np.log(nobs) / nobs) * free_params
        hqic = ld + (2.0 * np.log(np.log(nobs)) / nobs) * free_params
        if self.df_resid:
            fpe = ((nobs + self.df_model) / self.df_resid) ** neqs * np.exp(ld)
        else:
            fpe = np.inf

        return {
            "aic": float(aic),
            "bic": float(bic),
            "hqic": float(hqic),
            "fpe": float(fpe),
        }

    @property
    def aic(self):
        """Akaike information criterion"""
        return self.info_criteria["aic"]

    @property
    def fpe(self):
        """Final Prediction Error (FPE)

        Lütkepohl p. 147, see info_criteria
        """
        return self.info_criteria["fpe"]

    @property
    def hqic(self):
        """Hannan-Quinn criterion"""
        return self.info_criteria["hqic"]

    @property
    def bic(self):
        """Bayesian a.k.a. Schwarz info criterion"""
        return self.info_criteria["bic"]

    @cache_readonly
    def roots(self):
        """
        The roots of the VAR process are the solutions to
        det(I - coefs[0]*z - coefs[1]*z**2 ... - coefs[p-1]*z**k_ar) = 0.
        They are the reciprocals of the eigenvalues of the companion matrix
        and are sorted by decreasing modulus. Stability requires that the
        roots lie outside the unit circle.
        """
        neqs = self.neqs
        k_ar = self.k_ar
        p = neqs * k_ar
        arr = np.zeros((p, p))
        arr[:neqs, :] = np.column_stack(self.coefs)
        arr[neqs:, :-neqs] = np.eye(p - neqs)
        roots = np.linalg.eig(arr)[0] ** -1
        idx = np.argsort(np.abs(roots))[::-1]  # sort by reverse modulus
        return roots[idx]


class VARResultsWrapper(wrap.ResultsWrapper):
    _attrs = {
        "bse": "columns_eq",
        "cov_params": "cov",
        "params": "columns_eq",
        "pvalues": "columns_eq",
        "tvalues": "columns_eq",
        "resid_corr": "cov_eq",
        "sigma_u": "cov_eq",
        "sigma_u_mle": "cov_eq",
        "stderr": "columns_eq",
    }
    _wrap_attrs = wrap.union_dicts(TimeSeriesResultsWrapper._wrap_attrs, _attrs)
    _methods = {"conf_int": "multivariate_confint"}
    _wrap_methods = wrap.union_dicts(TimeSeriesResultsWrapper._wrap_methods, _methods)

    def __getattribute__(self, attr):
        # The parts of a labelled result have the labels of their rows
        name, _, part = attr.partition("_")
        if name in ("stderr", "tvalues", "pvalues") and part in ("dt", "endog_lagged"):
            value = super().__getattribute__(name)
            if isinstance(value, pd.DataFrame):
                k_exog = self.k_exog
                return value.iloc[:k_exog] if part == "dt" else value.iloc[k_exog:]
        return super().__getattribute__(attr)


wrap.populate_wrapper(VARResultsWrapper, VARResults)


class FEVD:
    """
    Compute and plot Forecast error variance decomposition and asymptotic
    standard errors

    Parameters
    ----------
    model : VARResults
        The VAR results used to compute the FEVD.
    P : ndarray, optional
        Matrix such that Sigma_u = PP', used to orthogonalize the impulse
        responses. Defaults to the Cholesky decomposition of Sigma_u.
    periods : int, optional
        Number of periods to compute the FEVD for. The default is 10.

        .. versionchanged:: 0.16.0

           None gives the default. It raised a TypeError.

    Attributes
    ----------
    decomp : ndarray
        The forecast error variance decomposition, with shape
        (neqs, periods, neqs). ``decomp[j, h - 1, k]`` is the share of the
        h-step ahead forecast error variance of variable j that is due to
        the orthogonalized shock to variable k, so the first step ahead is
        stored at position 0. The shares sum to one over the last axis.
    neqs : int
        Number of endogenous variables.
    names : list of str
        Names of the endogenous variables.
    """

    def __init__(self, model, P=None, periods=None):
        if periods is None:
            periods = 10
        self.periods = periods

        self.model = model
        self.neqs = model.neqs
        self.names = model.model.endog_names

        self.decomp = self._decompose(P)

    def _decompose(self, P):
        # The decomposition by the orthogonalized shocks, which sets irfobj.
        # The FEVD of the structural shocks of an SVAR overrides it.
        periods = self.periods
        self.irfobj = self.model.irf(var_decomp=P, periods=periods)
        self.orth_irfs = self.irfobj.orth_irfs

        # cumulative impulse responses
        irfs = (self.orth_irfs[:periods] ** 2).cumsum(axis=0)

        rng = lrange(self.neqs)
        mse = self.model.mse(periods)[:, rng, rng]

        # lag x equation x component
        fevd = np.empty_like(irfs)

        for i in range(periods):
            fevd[i] = (irfs[i].T / mse[i]).T

        # switch to equation x lag x component
        return fevd.swapaxes(0, 1)

    def summary(self):
        """
        Print the FEVD as one table per variable

        The rows of a table are the forecast horizons, starting with the
        first step ahead at 0, and the columns are the orthogonalized shocks.
        """
        buf = StringIO()

        rng = lrange(self.periods)
        for i in range(self.neqs):
            ppm = output.pprint_matrix(self.decomp[i], rng, self.names)

            buf.write(f"FEVD for {self.names[i]}\n")
            buf.write(ppm + "\n")

        print(buf.getvalue())

    def cov(self):
        """Compute asymptotic standard errors"""
        raise NotImplementedError

    def plot(self, periods=None, figsize=(10, 10), **plot_kwds):
        """Plot graphical display of FEVD

        Parameters
        ----------
        periods : int, optional
            Defaults to number originally specified. Can be at most that number.
            The first periods horizons are plotted.

            .. versionchanged:: 0.16.0

               A smaller number plots the first periods horizons. It raised
               a ValueError. 0 raises a ValueError. It plotted all horizons.
        figsize : tuple of float, optional
            Figure size (width, height in inches), passed to
            `matplotlib.pyplot.subplots`. The default is (10, 10).
        **plot_kwds
            Additional keyword arguments to pass to the bar plotting function.

        Returns
        -------
        Figure
            The figure that contains the plot.
        """
        plt = _import_mpl()

        k = self.neqs
        if periods is None:
            periods = self.periods
        periods = int_like(periods, "periods")
        if not 1 <= periods <= self.periods:
            raise ValueError(
                f"periods must be between 1 and {self.periods}, got {periods}"
            )

        fig, axes = plt.subplots(nrows=k, figsize=figsize)

        fig.suptitle("Forecast error variance decomposition (FEVD)")

        colors = [str(c) for c in np.arange(k, dtype=float) / k]
        ticks = np.arange(periods)

        limits = self.decomp[:, :periods].cumsum(2)
        ax = axes[0]
        for i in range(k):
            ax = axes[i]

            this_limits = limits[i].T

            handles = []

            for j in range(k):
                lower = this_limits[j - 1] if j > 0 else 0
                upper = this_limits[j]
                handle = ax.bar(
                    ticks,
                    upper - lower,
                    bottom=lower,
                    color=colors[j],
                    label=self.names[j],
                    **plot_kwds,
                )

                handles.append(handle)

            ax.set_title(self.names[i])

        # just use the last axis to get handles for plotting
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right")
        plotting.adjust_subplots(right=0.85)
        return fig


# -------------------------------------------------------------------------------


def _compute_acov(x, nlags=1):
    x = x - x.mean(0)

    result = []
    for lag in range(nlags + 1):
        if lag > 0:
            r = np.dot(x[lag:].T, x[:-lag])
        else:
            r = np.dot(x.T, x)

        result.append(r)

    return np.array(result) / len(x)


def _acovs_to_acorrs(acovs):
    sd = np.sqrt(np.diag(acovs[0]))
    return acovs / np.outer(sd, sd)
