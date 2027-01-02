"""
Sandwich covariance estimators


Created on Sun Nov 27 14:10:57 2011

Author: Josef Perktold
Author: Skipper Seabold for HCxxx in linear_model.RegressionResults
License: BSD-3

Notes
-----

for calculating it, we have two versions

version 1: use pinv
pinv(x) scale pinv(x)   used currently in linear_model, with scale is
1d (or diagonal matrix)
(x'x)^(-1) x' scale x (x'x)^(-1),  scale in general is (nobs, nobs) so
pretty large general formulas for scale in cluster case are in [4],
which can be found (as of 2017-05-20) at
http://www.tandfonline.com/doi/abs/10.1198/jbes.2010.07136
This paper also has the second version.

version 2:
(x'x)^(-1) S (x'x)^(-1)    with S = x' scale x,    S is (kvar,kvars),
(x'x)^(-1) is available as normalized_covparams.



S = sum (x*u) dot (x*u)' = sum x*u*u'*x'  where sum here can aggregate
over observations or groups. u is regression residual.

x is (nobs, k_var)
u is (nobs, 1)
x*u is (nobs, k_var)


For cluster robust standard errors, we first sum (x*w) over other groups
(including time) and then take the dot product (sum of outer products)

S = sum_g(x*u)' dot sum_g(x*u)
For HAC by clusters, we first sum over groups for each time period, and then
use HAC on the group sums of (x*w).
If we have several groups, we have to sum first over all relevant groups, and
then take the outer product sum. This can be done by summing using indicator
functions or matrices or with explicit loops. Alternatively we calculate
separate covariance matrices for each group, sum them and subtract the
duplicate counted intersection.

Not checked in details yet: degrees of freedom or small sample correction
factors, see (two) references (?)


This is the general case for MLE and GMM also

in MLE     hessian H, outerproduct of jacobian S,   cov_hjjh = HJJH,
which reduces to the above in the linear case, but can be used
generally, e.g., in discrete, and is misnomed in GenericLikelihoodModel

in GMM it's similar but I would have to look up the details, (it comes
out in sandwich form by default, it's in the sandbox), standard Newey
West or similar are on the covariance matrix of the moment conditions

quasi-MLE: MLE with mis-specified model where parameter estimates are
fine (consistent ?) but cov_params needs to be adjusted similar or
same as in sandwiches. (I did not go through any details yet.)

TODO
----
* HAC should maybe return the chosen nlags
* get consistent notation, varies by paper, S, scale, sigma?


References
----------
[1] John C. Driscoll and Aart C. Kraay, “Consistent Covariance Matrix Estimation
with Spatially Dependent Panel Data,” Review of Economics and Statistics 80,
no. 4 (1998): 549-560.

[2] Daniel Hoechle, "Robust Standard Errors for Panel Regressions with
Cross-Sectional Dependence", The Stata Journal

[3] Mitchell A. Petersen, “Estimating Standard Errors in Finance Panel Data
Sets: Comparing Approaches,” Review of Financial Studies 22, no. 1
(January 1, 2009): 435 -480.

[4] A. Colin Cameron, Jonah B. Gelbach, and Douglas L. Miller, “Robust Inference
With Multiway Clustering,” Journal of Business and Economic Statistics 29
(April 2011): 238-249.

[5] MacKinnon, Nielsen & Webb, "Fast and Reliable Jackknife and Bootstrap Methods
    for Cluster-Robust Inference", Queens University Working Paper No. 1485 (October 2022)


not used yet:
A.C. Cameron, J.B. Gelbach, and D.L. Miller, “Bootstrap-based improvements
for inference with clustered errors,” The Review of Economics and
Statistics 90, no. 3 (2008): 414-427.

"""
import warnings

import numpy as np
import pandas as pd
from scipy import linalg

from statsmodels.stats.moment_helpers import se_cov
from statsmodels.tools._validation import (
    array_like,
    float_like,
    int_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools.grouputils import combine_indices, group_sums
from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    _stacklevel_outside_statsmodels,
)

__all__ = [
    "cov_cluster",
    "cov_cluster_2groups",
    "cov_hac",
    "cov_hc0",
    "cov_hc1",
    "cov_hc2",
    "cov_hc3",
    "cov_nw_panel",
    "cov_white_simple",
    "se_cov",
    "weights_bartlett",
    "weights_quadratic_spectral",
    "weights_uniform",
]


# from linear_model.RegressionResults
"""
    HC0_se
        White's (1980) heteroskedasticity robust standard errors.
        Defined as sqrt(diag(X.T X)^(-1)X.T diag(e_i^(2)) X(X.T X)^(-1)
        where e_i = resid[i]
        HC0_se is a property.  It is not evaluated until it is called.
        When it is called the RegressionResults instance will then have
        another attribute cov_HC0, which is the full heteroskedasticity
        consistent covariance matrix and also `het_scale`, which is in
        this case just resid**2.  HCCM matrices are only appropriate for OLS.
    HC1_se
        MacKinnon and White's (1985) alternative heteroskedasticity robust
        standard errors.
        Defined as sqrt(diag(n/(n-p)*HC_0)
        HC1_se is a property.  It is not evaluated until it is called.
        When it is called the RegressionResults instance will then have
        another attribute cov_HC1, which is the full HCCM and also `het_scale`,
        which is in this case n/(n-p)*resid**2.  HCCM matrices are only
        appropriate for OLS.
    HC2_se
        MacKinnon and White's (1985) alternative heteroskedasticity robust
        standard errors.
        Defined as (X.T X)^(-1)X.T diag(e_i^(2)/(1-h_ii)) X(X.T X)^(-1)
        where h_ii = x_i(X.T X)^(-1)x_i.T
        HC2_se is a property.  It is not evaluated until it is called.
        When it is called the RegressionResults instance will then have
        another attribute cov_HC2, which is the full HCCM and also `het_scale`,
        which is in this case is resid^(2)/(1-h_ii).  HCCM matrices are only
        appropriate for OLS.
    HC3_se
        MacKinnon and White's (1985) alternative heteroskedasticity robust
        standard errors.
        Defined as (X.T X)^(-1)X.T diag(e_i^(2)/(1-h_ii)^(2)) X(X.T X)^(-1)
        where h_ii = x_i(X.T X)^(-1)x_i.T
        HC3_se is a property.  It is not evaluated until it is called.
        When it is called the RegressionResults instance will then have
        another attribute cov_HC3, which is the full HCCM and also `het_scale`,
        which is in this case is resid^(2)/(1-h_ii)^(2).  HCCM matrices are
        only appropriate for OLS.

"""

# Note: HCCM stands for Heteroskedasticity Consistent Covariance Matrix


def _HCCM(results, scale):
    """
    Sandwich with pinv(x) * diag(scale) * pinv(x).T

    where pinv(x) = (X'X)^(-1) X
    and scale is (nobs,)

    Parameters
    ----------
    results : result instance
        Regression results instance; uses ``results.model.pinv_wexog``.
    scale : array_like
        1-D array of scale values, treated as the diagonal of the middle
        matrix in the sandwich.

    Returns
    -------
    H : ndarray
        The sandwich covariance matrix.
    """
    # the residuals of results of pandas data are a Series
    scale = np.asarray(scale)
    H = np.dot(results.model.pinv_wexog, scale[:, None] * results.model.pinv_wexog.T)
    return H


_LEV_ONE_TOL = np.sqrt(np.finfo(float).eps)


def _hc_leverage(results):
    """
    Leverage for HC2 and HC3, with leverage-one observations set to zero

    Observations with leverage one have a residual of exactly zero, so
    ``e / (1 - h)`` is ``0 / 0``. Their leverage is set to zero so that they
    drop out of the sandwich, and a ``ValueWarning`` is issued, see #10659.

    Parameters
    ----------
    results : RegressionResults
        Regression results instance; uses ``results.model.wexog``.

    Returns
    -------
    h : ndarray
        The diagonal of the hat matrix, with zero for leverage-one
        observations.
    lev_one : ndarray
        Boolean array that is True for leverage-one observations.
    """
    from statsmodels.base.covtype import _stacklevel_outside_statsmodels

    wexog = np.asarray(results.model.wexog)
    # pivoted QR is accurate also for ill-conditioned designs, where
    # x_i (X'X)^{-1} x_i' can be off from one by much more than eps
    q, _, _ = linalg.qr(wexog, mode="economic", pivoting=True)
    h = (q[:, : results.model.rank] ** 2).sum(1)
    lev_one = h > 1 - _LEV_ONE_TOL
    if lev_one.any():
        warnings.warn(
            f"Observations {np.flatnonzero(lev_one).tolist()} have leverage "
            "one. The HC2/HC3 variance of parameters that depend on them is "
            "not identified and is set to nan.",
            ValueWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        h = np.where(lev_one, 0.0, h)
    return h, lev_one


def _nan_lev_one_params(results, cov, lev_one):
    """
    Set the covariance of parameters that use leverage-one observations to nan

    Parameters
    ----------
    results : RegressionResults
        Regression results instance; uses ``results.model.pinv_wexog``.
    cov : ndarray
        Covariance matrix of the parameters. It is changed in place.
    lev_one : ndarray
        Boolean array that is True for leverage-one observations.

    Returns
    -------
    ndarray
        ``cov`` with nan in the rows and columns of the parameters whose
        estimate depends on a leverage-one observation. All other parameters
        do not depend on these observations.
    """
    if lev_one.any():
        pinv = np.abs(results.model.pinv_wexog)
        affected = pinv[:, lev_one].max(1) > _LEV_ONE_TOL * pinv.max(1)
        cov[affected, :] = np.nan
        cov[:, affected] = np.nan
    return cov


def cov_hc0(results):
    """
    Heteroscedasticity robust covariance matrix, White's (1980) HC0

    Defined as (X.T X)^(-1)X.T diag(e_i^(2)) X(X.T X)^(-1) where
    e_i = resid[i]. See statsmodels.RegressionResults.

    .. versionchanged:: 0.16.0

       For WLS and GLS results the weighted residuals ``results.wresid`` are
       used, so that the covariance agrees with
       ``RegressionResults.cov_HC0``. Before, the unweighted residuals were
       used.

    Parameters
    ----------
    results : result instance
        Results instance from an OLS, WLS or GLS regression.

    Returns
    -------
    ndarray
        The HC0 heteroscedasticity robust covariance matrix for the
        parameter estimates.
    """

    het_scale = results.wresid**2
    cov_hc0 = _HCCM(results, het_scale)

    return cov_hc0


def cov_hc1(results):
    """
    Heteroscedasticity robust covariance matrix, MacKinnon-White's HC1

    Defined as n/(n-p)*HC_0. See statsmodels.RegressionResults.

    .. versionchanged:: 0.16.0

       For WLS and GLS results the weighted residuals ``results.wresid`` are
       used, so that the covariance agrees with
       ``RegressionResults.cov_HC1``. Before, the unweighted residuals were
       used.

    Parameters
    ----------
    results : result instance
        Results instance from an OLS, WLS or GLS regression.

    Returns
    -------
    ndarray
        The HC1 heteroscedasticity robust covariance matrix for the
        parameter estimates.
    """

    het_scale = results.nobs / results.df_resid * results.wresid**2
    cov_hc1 = _HCCM(results, het_scale)
    return cov_hc1


def cov_hc2(results):
    """
    Heteroscedasticity robust covariance matrix, MacKinnon-White's HC2

    Defined as (X.T X)^(-1)X.T diag(e_i^(2)/(1-h_ii)) X(X.T X)^(-1) where
    h_ii = x_i(X.T X)^(-1)x_i.T. See statsmodels.RegressionResults.

    .. versionchanged:: 0.16.0

       Observations with leverage one are dropped from the sandwich with a
       ``ValueWarning``, and the variance of the parameters that depend on
       them is ``nan``. Before, it depended on floating point rounding.
       For WLS and GLS results the weighted residuals ``results.wresid`` are
       used, so that the covariance agrees with
       ``RegressionResults.cov_HC2``. Before, the unweighted residuals were
       used.

    Parameters
    ----------
    results : result instance
        Results instance from an OLS, WLS or GLS regression.

    Returns
    -------
    ndarray
        The HC2 heteroscedasticity robust covariance matrix for the
        parameter estimates.
    """

    h, lev_one = _hc_leverage(results)
    het_scale = results.wresid**2 / (1 - h)
    cov_hc2_ = _nan_lev_one_params(results, _HCCM(results, het_scale), lev_one)
    return cov_hc2_


def cov_hc3(results):
    """
    Heteroscedasticity robust covariance matrix, MacKinnon-White's HC3

    Defined as (X.T X)^(-1)X.T diag(e_i^(2)/(1-h_ii)^(2)) X(X.T X)^(-1)
    where h_ii = x_i(X.T X)^(-1)x_i.T. See statsmodels.RegressionResults.

    .. versionchanged:: 0.16.0

       Observations with leverage one are dropped from the sandwich with a
       ``ValueWarning``, and the variance of the parameters that depend on
       them is ``nan``. Before, it depended on floating point rounding.
       For WLS and GLS results the weighted residuals ``results.wresid`` are
       used, so that the covariance agrees with
       ``RegressionResults.cov_HC3``. Before, the unweighted residuals were
       used.

    Parameters
    ----------
    results : result instance
        Results instance from an OLS, WLS or GLS regression.

    Returns
    -------
    ndarray
        The HC3 heteroscedasticity robust covariance matrix for the
        parameter estimates.
    """

    h, lev_one = _hc_leverage(results)
    het_scale = (results.wresid / (1 - h)) ** 2
    cov_hc3_ = _nan_lev_one_params(results, _HCCM(results, het_scale), lev_one)
    return cov_hc3_


def _hessian_inv(results):
    """
    Inverse Hessian of a model, without a dispersion parameter held at 0

    Parameters
    ----------
    results : result instance
        A results instance without wrapper. If its model defines
        ``_alpha_index``, the positions of the parameters that must not be
        negative, those that are exactly 0 are on the bound.

    Returns
    -------
    ndarray (k_params, k_params)
        The inverse of the Hessian of the parameters that are not on the
        bound. The rows and columns of the others are nan.
    """
    params = np.asarray(results.params)
    hessian = np.asarray(results.model.hessian(results.params))
    fixed = np.zeros(len(hessian), dtype=bool)
    if hasattr(results.model, "_alpha_index"):
        index = results.model._alpha_index()
        fixed[index] = params[index] == 0
    if not fixed.any():
        return np.linalg.inv(hessian)

    free = np.ix_(~fixed, ~fixed)
    hessian_inv = np.full_like(hessian, np.nan)
    hessian_inv[free] = np.linalg.inv(hessian[free])
    return hessian_inv


def _get_sandwich_arrays(results, cov_type=""):
    """
    Helper function to get scores from results

    Parameters
    ----------
    results : result instance or tuple
        A results instance, or a tuple of (jac, hessian_inv).
    cov_type : str, optional
        "clu" or "groupsum" for a covariance that sums the scores within
        clusters or time periods. Then the scores of a model with
        ``freq_weights`` are not rescaled, so that a row with weight ``w``
        adds ``w`` times its score to the sum, as its ``w`` copies in the
        same cluster or period do. Otherwise, the scores are divided by the
        square root of the frequency weights, so that the sum of their outer
        products is the one of the data with each row repeated by its weight.

    Returns
    -------
    xu : ndarray
        The observation-wise score/jacobian array.
    hessian_inv : ndarray
        The inverse Hessian, or an equivalent normalized covariance, used
        as the bread of the sandwich. The rows and columns of parameters
        that are held fixed on the bound of the parameter space are nan.
    nobs : float
        The number of observations used in the small sample correction
        factor. This is the number of rows of ``xu``, or, for a model fitted
        with frequency weights, the sum of the frequency weights, the number
        of rows of the data with each row repeated by its weight.
    df_resid : float
        The residual degrees of freedom used in the small sample correction
        factor. This is ``results.df_resid``, if the results instance defines
        it, but at most ``nobs - k_params``, where ``k_params`` is the number
        of moment conditions in ``xu``. Reducing ``df_resid``, e.g. to
        account for absorbed fixed effects, therefore increases the
        correction, GH 9253, while models with additional parameters, e.g.
        the dispersion parameter of ``NegativeBinomial``, keep the
        ``nobs - k_params`` based correction. The tuple form and models
        fitted with frequency weights also use ``nobs - k_params``.
    """

    nobs = df_resid = None
    if isinstance(results, tuple):
        # assume we have jac and hessian_inv
        jac, hessian_inv = results
        xu = jac = np.asarray(jac)
        hessian_inv = np.asarray(hessian_inv)
    elif hasattr(results, "model"):
        if not getattr(results.model, "_has_freq_weights", False):
            df_resid = getattr(results, "df_resid", None)
        else:
            # the number of rows of the data with each row repeated by its
            # frequency weight
            nobs = np.sum(results.model.freq_weights)
        if hasattr(results, "_results"):
            # remove wrapper
            results = results._results
        # assume we have a results instance
        if hasattr(results.model, "jac"):
            xu = results.model.jac(results.params)
            hessian_inv = _hessian_inv(results)
        elif hasattr(results.model, "score_obs"):
            xu = results.model.score_obs(results.params)
            hessian_inv = _hessian_inv(results)
        else:
            xu = results.model.wexog * results.wresid[:, None]

            hessian_inv = np.asarray(results.normalized_cov_params)

        # The copies of a row in the same cluster or period add up in the
        # group sums, so the weighted scores are used as they are there.
        # Elsewhere the outer products of the scores must not square the
        # weights. Assumes that freq_weights are incorporated in score_obs or
        # equivalent and that xu is 2D.
        if hasattr(results.model, "freq_weights") and cov_type not in (
            "clu",
            "groupsum",
        ):
            xu /= np.sqrt(np.asarray(results.model.freq_weights)[:, None])

    else:
        raise ValueError("need either tuple of (jac, hessian_inv) or results "
                         "instance")

    if nobs is None:
        nobs = xu.shape[0]
    if df_resid is None:
        df_resid = nobs - xu.shape[1]
    else:
        # results.df_resid is larger than nobs - k_params for models with
        # additional parameters, e.g. the dispersion parameter of
        # NegativeBinomial, or for rank deficient designs. In those cases the
        # number of moment conditions in xu is the relevant number of
        # parameters for the exactly identified sandwich.
        df_resid = min(df_resid, xu.shape[0] - xu.shape[1])

    return xu, hessian_inv, nobs, df_resid


def _hac_n_series(results, groupidx, needed_for=None):
    """
    Number of time series of a HAC covariance, counting frequency weights

    The HAC covariances take the rows of a time series, the whole data in
    `cov_hac_simple` or each panel unit in `cov_nw_panel`, as consecutive
    periods. A copy of a row is not a later period, so a frequency weight can
    only stand for identical copies of the whole series, each of them a series
    of its own, and it has to be the same in all rows of the series where the
    lags or the number of series are used. Without lags, the White covariance
    does not depend on the order of the rows and is defined for any weights.

    Parameters
    ----------
    results : result instance or tuple
        A results instance, or a tuple of (jac, hessian_inv), which has no
        frequency weights.
    groupidx : list of tuple
        The start and end index of each series.
    needed_for : str, optional
        What needs the frequency weights to be the same within each series,
        for the message of the error. If None, weights that differ within a
        series do not raise, and None is returned for them.

    Returns
    -------
    int, float or None
        The number of series, ``len(groupidx)``. For a model fitted with
        frequency weights that are the same in all rows of each series, the
        sum of the weights of the series, the number of series in the data
        with each series repeated by its weight. None if the frequency
        weights differ within a series and `needed_for` is None.

    Raises
    ------
    ValueError
        If the frequency weights differ within a series and `needed_for` is
        given.
    """
    model = getattr(results, "model", None)
    if not getattr(model, "_has_freq_weights", False):
        return len(groupidx)
    freq_weights = np.asarray(model.freq_weights)
    n_series = 0.0
    for lo, up in groupidx:
        if np.any(freq_weights[lo:up] != freq_weights[lo]):
            if needed_for is None:
                # the number of series is not defined
                return None
            raise ValueError(
                f"freq_weights differ within the time series in rows {lo} to "
                f"{up - 1}, so {needed_for} is not defined. The HAC "
                "covariances take the rows of a time series, or of a panel "
                "unit with 'hac-panel', as consecutive periods, so a "
                "frequency weight can only stand for identical copies of the "
                "whole series and has to be the same in all of its rows for "
                "the lags and for the number of series. For several "
                "observations in one period, use cov_type='hac-groupsum' with "
                "the period of each row as time, which sums their scores "
                "within periods."
            )
        n_series += freq_weights[lo]
    return n_series


def _HCCM1(results, scale):
    """
    sandwich with pinv(x) * scale * pinv(x).T

    where pinv(x) = (X'X)^(-1) X
    and scale is (nobs, nobs), or (nobs,) with diagonal matrix diag(scale)

    Parameters
    ----------
    results : result instance
       need to contain regression results, uses results.model.pinv_wexog
    scale : ndarray (nobs,) or (nobs, nobs)
       scale matrix, treated as diagonal matrix if scale is one-dimensional

    Returns
    -------
    H : ndarray (k_vars, k_vars)
        robust covariance matrix for the parameter estimates

    """
    if scale.ndim == 1:
        H = np.dot(results.model.pinv_wexog,
                   scale[:, None]*results.model.pinv_wexog.T)
    else:
        H = np.dot(results.model.pinv_wexog,
                   np.dot(scale, results.model.pinv_wexog.T))
    return H


def _HCCM2(hessian_inv, scale):
    """
    sandwich with (X'X)^(-1) * scale * (X'X)^(-1)

    scale is (kvars, kvars)
    this uses results.normalized_cov_params for (X'X)^(-1)

    Parameters
    ----------
    hessian_inv : ndarray (k_vars, k_vars)
       inverse Hessian, i.e., (X'X)^(-1), usually
       results.normalized_cov_params. Parameters with only nan in their
       row are held fixed. They do not affect the covariance of the others,
       and their own is nan.
    scale : ndarray (k_vars, k_vars)
       scale matrix

    Returns
    -------
    H : ndarray (k_vars, k_vars)
        robust covariance matrix for the parameter estimates

    """
    if scale.ndim == 1:
        scale = scale[:, None]

    xxi = hessian_inv
    fixed = np.isnan(xxi).all(axis=1)
    if fixed.any():
        free = np.ix_(~fixed, ~fixed)
        H = np.full_like(xxi, np.nan)
        H[free] = xxi[free] @ scale[free] @ xxi[free].T
        return H
    H = np.dot(np.dot(xxi, scale), xxi.T)
    return H


def _cluster_jackknife(results, group, center, hessian_inv):
    """
    Computes CRV3 Variance-Covariance Matrix Via a Cluster Jackknife.
    For reference, see "Fast and Reliable Jackknife and Bootstrap
    Methods for Cluster-Robust Inference", MacKinnon, Nielsen & Webb, Queens
    University Working Paper No. 1485

    Parameters
    ----------
    results : result instance
        need to contain regression results, uses results.model.wexog,
        results.model.wendog and results.params
    group : array_like of int
        Integer-valued index of clusters or groups, one entry per
        observation, already recoded to a dense range so that
        ``np.unique(group)`` visits every cluster.
    center : str
        character specifying how to center the coefficients from all jacknife samples
        (each dropping one cluster). By default the coefficients are
        centered by the original full-sample "estimate", or alternatively by their
        "mean" across the sample.
    hessian_inv : ndarray (k_vars, k_vars)
        Inverse of the full-sample ``X'X`` (e.g. ``results.normalized_cov_params``),
        reused instead of recomputing ``X'X`` from scratch.

    Returns
    -------
    H : ndarray (k_vars, k_vars)
        cluster jackknife estimate of a robust covariance matrix for the parameter estimates
    """
    model = results.model
    if not hasattr(model, "wexog") or not hasattr(model, "wendog"):
        raise TypeError(
            "crv_type='cluster-crv3'/'cluster-jk' require a linear "
            "regression model (e.g. OLS or WLS) exposing `wexog`/`wendog`; "
            f"got a {type(model).__name__} model instance."
        )
    X = np.asarray(model.wexog)
    Y = np.asarray(model.wendog)
    group = np.asarray(group)

    k_params = X.shape[1]

    tXX = np.linalg.inv(hessian_inv)
    tXy = np.transpose(X) @ Y
    beta_hat = np.asarray(results.params)

    clusters = np.unique(group)
    n_groups = len(clusters)

    beta_jack = np.zeros((n_groups, k_params))

    # compute leave-one-cluster-out regression coefficients (aka
    # clusterjacks'), masking each cluster by its own label, not by the
    # position of that label in `clusters`

    for ixg, g in enumerate(clusters):

        mask = group == g
        Xg = X[mask]
        Yg = Y[mask]
        tXgXg = np.transpose(Xg) @ Xg
        design_g = tXX - tXgXg
        rhs_g = tXy - np.transpose(Xg) @ Yg
        # Use an explicit (tolerance-based) rank check rather than relying
        # on np.linalg.solve to raise on singular input: design_g is a
        # difference of two independently-rounded sums, so a structurally
        # singular case (e.g. a column that is constant within cluster g)
        # generally shows up as *near*-zero pivots rather than an exact
        # zero, which LU-based solve can silently push through.

        if np.linalg.matrix_rank(design_g) < k_params:
            g_display = g.item() if hasattr(g, "item") else g
            raise ValueError(
                "Cannot compute the cluster jackknife/CRV3 covariance: "
                f"removing cluster {g_display!r} leaves a rank-deficient design "
                "matrix. This typically happens when a regressor (e.g. a "
                "fixed effect) is constant within, or perfectly collinear "
                "across, individual clusters, so the leave-one-cluster-out "
                "estimate is not identified for that cluster."
            )
        beta_jack[ixg, :] = np.linalg.solve(design_g, rhs_g).flatten()
    # optional: beta_bar in MNW (2022)

    if center == "estimate":
        beta_center = beta_hat
    else:
        beta_center = np.mean(beta_jack, axis=0)
    beta_centered = beta_jack - beta_center
    H = beta_centered.T @ beta_centered

    return H


# TODO: other kernels, move ?


def weights_bartlett(nlags):
    """
    Bartlett weights for HAC

    this will be moved to another module

    Parameters
    ----------
    nlags : int
       highest lag in the kernel window, this does not include the zero lag

    Returns
    -------
    kernel : ndarray, (nlags+1,)
        weights for Bartlett kernel

    """

    # with lag zero

    return 1 - np.arange(nlags + 1) / (nlags + 1.0)


def weights_uniform(nlags):
    """
    Uniform weights for HAC

    this will be moved to another module

    Parameters
    ----------
    nlags : int
       highest lag in the kernel window, this does not include the zero lag

    Returns
    -------
    kernel : ndarray, (nlags+1,)
        weights for uniform kernel

    """

    # with lag zero

    return np.ones(nlags + 1)


def weights_quadratic_spectral(nlags, bandwidth=None):
    """
    Quadratic Spectral weights for HAC

    .. versionadded:: 0.16.0

    Parameters
    ----------
    nlags : int
       Highest lag in the kernel window. Must be non-negative.
    bandwidth : float, optional
       Finite, positive kernel bandwidth. Default is ``nlags + 1``,
       the bandwidth of `weights_bartlett`.

    Returns
    -------
    kernel : ndarray, (nlags+1,)
        weights for Quadratic Spectral kernel

    Notes
    -----
    The weights do not become zero at the bandwidth, in contrast to Bartlett
    weights. The covariance is only guaranteed to be positive semidefinite if
    `nlags` includes all lags, ``nobs - 1``.

    References
    ----------
    Andrews, Donald W. K. "Heteroskedasticity and autocorrelation consistent
    covariance matrix estimation." Econometrica 59, no. 3 (1991): 817-858.
    """
    nlags = int_like(nlags, "nlags")
    if nlags < 0:
        raise ValueError("nlags must be non-negative")
    bandwidth = float_like(bandwidth, "bandwidth", optional=True)
    if bandwidth is None:
        bandwidth = nlags + 1.0
    elif not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    z = 6 * np.pi * np.arange(nlags + 1) / (5 * bandwidth)
    # the formula loses precision near 0, use its Taylor series there
    small = z < 0.1
    s = np.where(small, 1.0, z)
    return np.where(
        small,
        1 - z**2 / 10 + z**4 / 280 - z**6 / 15120,
        3 / s**2 * (np.sin(s) / s - np.cos(s)),
    )


def _bandwidth_quadratic_spectral(x):
    """
    Automatic bandwidth of Andrews (1991) for the Quadratic Spectral kernel

    Parameters
    ----------
    x : ndarray, (nobs,)
        The series, which is approximated by an AR(1) with a constant.

    Returns
    -------
    bandwidth : float
        The bandwidth.
    """
    lagged = x[:-1] - x[:-1].mean()
    rho = lagged @ x[1:] / (lagged @ lagged)
    alpha = 4 * rho**2 / (1 - rho) ** 4
    return float(1.3221 * (alpha * x.shape[0]) ** 0.2)


kernel_dict = {
    "bartlett": weights_bartlett,
    "uniform": weights_uniform,
    "quadratic_spectral": weights_quadratic_spectral,
}


def S_hac_simple(x, nlags=None, weights_func=weights_bartlett):
    """
    Inner covariance matrix for HAC (Newey, West) sandwich

    assumes we have a single time series with zero axis consecutive, equal
    spaced time periods

    Parameters
    ----------
    x : ndarray (nobs,) or (nobs, k_var)
        data, for HAC this is array of x_i * u_i
    nlags : int or None, optional
        highest lag to include in kernel window. If None, then
        nlags = floor(4(T/100)^(2/9)) is used.
    weights_func : callable, optional
        weights_func is called with nlags as argument to get the kernel
        weights. default are Bartlett weights

    Returns
    -------
    S : ndarray, (k_vars, k_vars)
        inner covariance matrix for sandwich

    Notes
    -----
    used by cov_hac_simple

    options might change when other kernels besides Bartlett are available.

    .. versionchanged:: 0.16.0

       Integer and boolean `x` are converted to double. The products of small integer
       scores, such as int8, overflowed.

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       A scalar ``x`` is used as a single observation, it raised an
       ``IndexError`` before.

    """

    x = array_like(x, "x", dtype=np.floating, mindim=2, allow_complex=False)
    n_periods = x.shape[0]
    nlags = int_like(nlags, "nlags", optional=True, bool_deprecated=True)
    if nlags is not None and nlags < 0:
        # a negative nlags used to build an empty weights array and leak a
        # bare IndexError from the kernel loop
        raise ValueError(f"nlags must be non-negative, got {nlags}")
    if nlags is None:
        nlags = int(np.floor(4 * (n_periods / 100.0) ** (2.0 / 9.0)))
    weights = weights_func(nlags)

    S = weights[0] * np.dot(x.T, x)  # weights[0] just for completeness, is 1

    for lag in range(1, nlags + 1):
        s = np.dot(x[lag:].T, x[:-lag])
        S += weights[lag] * (s + s.T)
    return S


def S_white_simple(x):
    """
    Inner covariance matrix for White heteroscedasticity sandwich

    Parameters
    ----------
    x : ndarray (nobs,) or (nobs, k_var)
        data, for HAC this is array of x_i * u_i

    Returns
    -------
    S : ndarray, (k_vars, k_vars)
        inner covariance matrix for sandwich

    Notes
    -----
    this is just dot(X.T, X)

    .. versionchanged:: 0.16.0

       Integer and boolean `x` are converted to double. The products of small integer
       scores, such as int8, overflowed.

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       A scalar ``x`` gives a (1, 1) array instead of a scalar.

    """
    x = array_like(x, "x", dtype=np.floating, mindim=2, allow_complex=False)
    return np.dot(x.T, x)


def S_hac_groupsum(x, time, nlags=None, weights_func=weights_bartlett):
    """
    Inner covariance matrix for HAC over group sums sandwich

    This assumes we have complete equal spaced time periods.
    The number of time periods per group need not be the same, but we need
    at least one observation for each time period

    For a single categorical group only, or a everything else but time
    dimension. This first aggregates x over groups for each time period, then
    applies HAC on the sum per period.

    Parameters
    ----------
    x : array_like (nobs,) or (nobs, k_var)
        data, for HAC this is array of x_i * u_i
    time : array_like of int, (nobs,)
        time index, assumed to be integers in range(n_periods)
    nlags : int or None, optional
        highest lag to include in kernel window. If None, then
        nlags = floor[4(T/100)^(2/9)] is used.
    weights_func : callable, optional
        weights_func is called with nlags as argument to get the kernel
        weights. default are Bartlett weights

    Returns
    -------
    S : ndarray, (k_vars, k_vars)
        inner covariance matrix for sandwich

    References
    ----------
    Daniel Hoechle, xtscc paper
    Driscoll and Kraay

    """
    # needs groupsums

    x_group_sums = group_sums(x, time)  # (n_groups, n_features)

    return S_hac_simple(x_group_sums, nlags=nlags, weights_func=weights_func)


def S_crosssection(x, group):
    """
    Inner covariance matrix for White on group sums sandwich

    I guess for a single categorical group only,
    categorical group, can also be the product/intersection of groups

    This is used by cov_cluster and indirectly verified

    Parameters
    ----------
    x : array_like (nobs,) or (nobs, k_var)
        data, for HAC this is array of x_i * u_i
    group : array_like of int, (nobs,)
        group or cluster indicator for each observation

    Returns
    -------
    S : ndarray, (k_vars, k_vars)
        inner covariance matrix for sandwich
    """
    x_group_sums = group_sums(x, group)  # (n_groups, n_features)

    return S_white_simple(x_group_sums)


def cov_crosssection_0(results, group):
    """
    Cluster robust covariance matrix, an early version that is not correct

    .. deprecated:: 0.16.0

       cov_crosssection_0 is deprecated and will be removed in statsmodels
       0.18.0. Use :func:`cov_cluster` instead.

    Parameters
    ----------
    results : result instance
       Result of a regression, uses ``results.model.pinv_wexog`` and
       ``results.resid``.
    group : array_like of int
        Integer-valued index of clusters or groups.

    Returns
    -------
    ndarray
        ``pinv_wexog @ pinv_wexog.T``, the inverse of X'X for OLS, scaled by
        the sum over the groups of the squared group sums of the residuals.
        This is not the cluster robust covariance matrix.
    """
    warnings.warn(
        "cov_crosssection_0 is deprecated and will be removed in statsmodels "
        "0.18.0. Use cov_cluster instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )

    # TODO: currently used version of groupsums requires 2d resid

    scale = S_crosssection(results.resid[:, None], group)
    scale = np.squeeze(scale)
    cov = _HCCM1(results, scale)
    return cov


def _check_no_missing(values, name):
    """
    Raise if labels of clusters, units or time periods have missing values
    """
    if np.any(pd.isna(values)):
        raise ValueError(
            f"{name} contains missing values, which would be counted as one label. "
            "Remove these observations from the data."
        )


def _match_rows(results, groups, names, func):
    """
    Pair group or time labels with the observations of the model of results

    The reference labels are the row labels of the model, if it was built
    from pandas data.
    """
    data = getattr(getattr(results, "model", None), "data", None)
    m = match_by_labels(
        *groups,
        names=names,
        func=func,
        reference=getattr(data, "row_labels", None),
        reference_name="the row labels of the model",
        stacklevel=None,
    )
    return m.arrays


def cov_cluster(results, group, use_correction=True, crv_type="cluster"):
    """
    Cluster robust covariance matrix

    Calculates sandwich covariance matrix for a single cluster, i.e., grouped
    variables.

    Parameters
    ----------
    results : result instance
       result of a regression, uses results.model.score_obs (or jac)
       and the Hessian if the model has them, otherwise
       results.model.wexog and results.wresid
    group : array_like
        Cluster or group label of each observation. Labels that are not
        integers, e.g. strings, are recoded to integers. A single column,
        with shape (nobs, 1), is used as the 1-d array of labels.

        .. versionchanged:: 0.16.0
           Negative integer labels are accepted with
           ``crv_type="cluster"``. They raised a ValueError.

        .. versionchanged:: 0.16.0
           Missing values raise a ValueError. The observations with a missing
           label were one cluster.
    use_correction : bool, optional
        If True (default), apply the small sample correction.

        .. versionchanged:: 0.16.0
           The CRV1 correction uses ``nobs - k_params`` unless
           ``results.df_resid`` is smaller. With frequency weights it
           always uses ``nobs - k_params``, and ``nobs`` is the sum of the
           frequency weights, not the number of rows, so that the
           correction is the one of the data with each row repeated by its
           weight.
    crv_type : {"cluster", "cluster-crv3", "cluster-jk"}, optional
       If 'cluster' (default), compute a CRV1 robust variance covariance matrix.
       If 'cluster-crv3', compute a CRV3 robust variance covariance matrix.
       If 'cluster-jk', compute a variance covariance matrix via the cluster jackknife.


    Returns
    -------
    cov : ndarray, (k_vars, k_vars)
        cluster robust covariance matrix for parameter estimates

    Notes
    -----
    same result as Stata in UCLA example and same as Peterson

    """
    crv_type = string_like(
        crv_type,
        "crv_type",
        options=("cluster", "cluster-crv3", "cluster-jk"),
        lower=False,
    )
    (group,) = _match_rows(results, [group], ["group"], "cov_cluster")
    _check_no_missing(group, "groups")

    xu, hessian_inv, nobs, df_resid = _get_sandwich_arrays(results, cov_type="clu")

    if np.ndim(group) == 2 and np.shape(group)[1] == 1:
        # a single column of labels; the jackknife needs a 1-d group
        group = np.asarray(group)[:, 0]
    if not hasattr(group, "dtype") or group.dtype != np.dtype("int"):
        clusters, group = np.unique(group, return_inverse=True)
    else:
        clusters = np.unique(group)
    n_groups = len(clusters)  # replace with stored group attributes if available
    if n_groups < 2:
        raise ValueError(
            f"crv_type={crv_type!r} requires at least 2 clusters, "
            f"found {n_groups}."
        )

    if crv_type == "cluster":
        if np.min(group) < 0:
            # the group sums count labels with bincount, which needs labels
            # that are not negative: use the codes of the sorted labels
            group = np.unique(group, return_inverse=True)[1]

        scale = S_crosssection(xu, group)
        cov_c = _HCCM2(hessian_inv, scale)

        if use_correction:
            cov_c *= (
                n_groups / (n_groups - 1.0) * ((nobs - 1.0) / float(df_resid))
            )
    else:
        if crv_type == "cluster-crv3":
            center = "estimate"
        # cluster-jk

        else:
            center = "mean"
        cov_c = _cluster_jackknife(results, group, center, hessian_inv)

        if use_correction:
            cov_c *= (n_groups - 1.0) / n_groups
    return cov_c


def _combine_groups(*groups):
    """
    Integer codes of the clusters formed by the intersection of groups

    combine_indices views the stacked groups as records, which fails for
    object arrays, e.g. a Series of strings. Each group enters by its integer
    codes, in the order of its sorted labels, which form the same clusters as
    the labels, in the same order.
    """
    codes = tuple(
        np.unique(np.asarray(g), return_inverse=True)[1].ravel() for g in groups
    )
    return combine_indices(codes)[0]


def cov_cluster_2groups(
    results, group, group2=None, use_correction=True, crv_type="cluster"
):
    """
    Cluster robust covariance matrix for two groups/clusters

    Parameters
    ----------
    results : result instance
       result of a regression, uses results.model.score_obs (or jac)
       and the Hessian if the model has them, otherwise
       results.model.wexog and results.wresid
    group : ndarray or DataFrame
       Group/cluster indicator for the first cluster dimension. If `group2`
       is not given, `group` must be a 2-D array or a DataFrame with two
       columns, one for each cluster dimension.

       .. versionchanged:: 0.16.0

          A DataFrame with two columns is accepted. It raised an error.
    group2 : ndarray, optional
       Group/cluster indicator for the second cluster dimension.

       .. versionchanged:: 0.16.0

          Labels in object arrays, e.g. a Series of strings or a DataFrame
          with a column of strings, are accepted in `group` and `group2`.
          They raised a TypeError.
    use_correction : bool, optional
       If true (default), then the small sample correction factor is used.
    crv_type : {"cluster"}, optional
       Only 'cluster' (default), computing the additive two-way CRV1
       combination ``cov0 + cov1 - cov01``, is supported here. Passing
       'cluster-crv3' or 'cluster-jk' raises ``ValueError``; use
       :func:`cov_cluster` directly with one-way clustering for those
       options.


    Returns
    -------
    cov_both : ndarray, (k_vars, k_vars)
        cluster robust covariance matrix for parameter estimates, for both
        clusters
    cov_0 : ndarray, (k_vars, k_vars)
        cluster robust covariance matrix for parameter estimates for first
        cluster
    cov_1 : ndarray, (k_vars, k_vars)
        cluster robust covariance matrix for parameter estimates for second
        cluster

    Notes
    -----

    verified against Peterson's table, (4 decimal print precision)
    """
    if crv_type != "cluster":
        raise NotImplementedError(
            "Two-way clustering is only supported for crv_type='cluster' "
            f"(CRV1); got crv_type={crv_type!r}. The additive two-way "
            "combination cov0 + cov1 - cov01 (Cameron, Gelbach and Miller, "
            "2011) is only valid for the CRV1 sandwich estimator -- "
            "applying it to the CRV3/cluster-jackknife estimator does not "
            "generally produce a positive semi-definite covariance matrix. "
            "Use one-way clustering (a single `groups` array) with "
            "crv_type='cluster-crv3' or 'cluster-jk'."
        )
    group, group2 = _match_rows(
        results, [group, group2], ["group", "group2"], "cov_cluster_2groups"
    )
    if group2 is None:
        if group.ndim != 2 or group.shape[1] != 2:
            raise ValueError(
                "if group2 is not given, then groups needs to be "
                "an array with two columns"
            )
        if isinstance(group, pd.DataFrame):
            # the columns as arrays with their own dtypes, as group and group2
            group = tuple(group.iloc[:, i].to_numpy() for i in range(2))
            group0, group1 = group
        else:
            group0 = group[:, 0]
            group1 = group[:, 1]
    else:
        # arrays, as they are paired, so that cov_cluster does not pair them
        group0 = np.asarray(group) if isinstance(group, pd.Series) else group
        group1 = np.asarray(group2) if isinstance(group2, pd.Series) else group2
        group = (group0, group1)
    cov0 = cov_cluster(
        results, group0, use_correction=use_correction, crv_type=crv_type
    )
    # [0] because we get still also returns bse

    cov1 = cov_cluster(
        results, group1, use_correction=use_correction, crv_type=crv_type
    )

    # cov of cluster formed by intersection of two groups

    cov01 = cov_cluster(
        results,
        _combine_groups(group0, group1),
        use_correction=use_correction,
        crv_type=crv_type,
    )

    # robust cov matrix for union of groups

    cov_both = cov0 + cov1 - cov01

    # return all three (for now?)

    return cov_both, cov0, cov1


def cov_white_simple(results, use_correction=True):
    """
    heteroscedasticity robust covariance matrix (White)

    Parameters
    ----------
    results : result instance
       result of a regression, uses results.model.score_obs (or jac)
       and the Hessian if the model has them, otherwise
       results.model.wexog and results.wresid
    use_correction : bool, optional
        If True (default), apply the small sample correction.

        .. versionchanged:: 0.16.0
           The correction uses ``nobs - k_params`` unless
           ``results.df_resid`` is smaller. With frequency weights it
           always uses ``nobs - k_params``, and ``nobs`` is the sum of the
           frequency weights, not the number of rows, so that the
           correction is the one of the data with each row repeated by its
           weight.

    Returns
    -------
    cov : ndarray, (k_vars, k_vars)
        heteroscedasticity robust covariance matrix for parameter estimates

    Notes
    -----
    For OLS, ``use_correction=False`` gives the same result as ``cov_hc0``.
    The default correction multiplies this covariance by ``nobs`` divided
    by the residual degrees of freedom described above.

    verified (against LinearRegressionResults and Peterson)

    See Also
    --------
    cov_hc1, cov_hc2, cov_hc3 : heteroscedasticity robust covariance matrices
        with small sample corrections

    """
    xu, hessian_inv, nobs, df_resid = _get_sandwich_arrays(results)
    sigma = S_white_simple(xu)

    cov_w = _HCCM2(hessian_inv, sigma)  # add bread to sandwich

    if use_correction:
        cov_w *= nobs / float(df_resid)

    return cov_w


def cov_hac_simple(results, nlags=None, weights_func=weights_bartlett,
                   use_correction=True):
    """
    heteroscedasticity and autocorrelation robust covariance matrix (Newey-West)

    Assumes we have a single time series with zero axis consecutive, equal
    spaced time periods


    Parameters
    ----------
    results : result instance
       result of a regression, uses results.model.score_obs (or jac)
       and the Hessian if the model has them, otherwise
       results.model.wexog and results.wresid
    nlags : int or None, optional
        highest lag to include in kernel window. If None, then
        nlags = floor[4(T/100)^(2/9)] is used.
    weights_func : callable, optional
        weights_func is called with nlags as argument to get the kernel
        weights. default are Bartlett weights
    use_correction : bool, optional
        If True (default), apply the small sample correction.

        .. versionchanged:: 0.16.0
           The correction uses ``nobs - k_params`` unless
           ``results.df_resid`` is smaller. With frequency weights it
           always uses ``nobs - k_params``, and ``nobs`` is the sum of the
           frequency weights, not the number of rows, so that the
           correction is the one of the data with each row repeated by its
           weight.

    Returns
    -------
    cov : ndarray, (k_vars, k_vars)
        HAC robust covariance matrix for parameter estimates

    Raises
    ------
    ValueError
        If the model was fitted with frequency weights that are not all
        equal and `nlags` is not 0.

    Notes
    -----
    verified only for nlags=0, which is just White
    just guessing on correction factor, need reference

    options might change when other kernels besides Bartlett are available.

    The rows are the consecutive periods of one time series. A copy of a row
    is not a later period, so with lags, frequency weights can only stand for
    identical copies of the whole series and have to be the same in all
    rows; the covariance is then the one of these copies as the units of a
    panel, see `cov_nw_panel`. Different frequency weights raise a
    ``ValueError``. With ``nlags=0`` the order of the rows does not matter,
    and the covariance is the White covariance of the data with each row
    repeated by its weight. For several observations in one period, use
    `cov_nw_groupsum` with the period of each row as ``time``.

    .. versionchanged:: 0.16.0

       With lags, frequency weights that are not all equal raise a
       ``ValueError``. The covariance was computed from the scores divided by
       the square root of the weights, which does not correspond to any data
       with repeated rows.
    """
    xu, hessian_inv, nobs, df_resid = _get_sandwich_arrays(results)
    if nlags != 0:
        # with lags, the order of the rows matters
        _hac_n_series(
            results, [(0, xu.shape[0])], "the HAC covariance with lags"
        )
    sigma = S_hac_simple(xu, nlags=nlags, weights_func=weights_func)

    cov_hac = _HCCM2(hessian_inv, sigma)

    if use_correction:
        cov_hac *= nobs / float(df_resid)

    return cov_hac


cov_hac = cov_hac_simple   # alias for users

# use time lags corrected for groups
# the following were copied from a different experimental script,
# groupidx is tuple, observations assumed to be stacked by group member and
# sorted by time, equal number of periods is not required, but equal spacing is.
# I think this is pure within group HAC: apply HAC to each group member
# separately


def lagged_groups(x, lag, groupidx):
    """
    Assumes sorted by time, groupidx is tuple of start and end values

    Not optimized, just to get a working version, loop over groups

    Parameters
    ----------
    x : ndarray
        Data array, sorted by time within each group.
    lag : int
        The lag length.
    groupidx : list of tuple
        Each tuple contains the start and end index for a group.

    Returns
    -------
    out0 : ndarray
        Stacked array of ``x`` values from index ``lo + lag`` to ``up`` for
        each group.
    out_lagged : ndarray
        Stacked array of ``x`` values from index ``lo`` to ``up - lag`` for
        each group, i.e., ``out0`` lagged by ``lag``.
    """
    out0 = []
    out_lagged = []
    for lo, up in groupidx:
        if lo+lag < up:  # group is longer than lag
            out0.append(x[lo+lag:up])
            out_lagged.append(x[lo:up-lag])

    if out0 == []:
        raise ValueError("all groups are empty taking lags")
    return np.vstack(out0), np.vstack(out_lagged)


def S_nw_panel(xw, weights, groupidx):
    """
    Inner covariance matrix for HAC for panel data

    no denominator nobs used

    no reference for this, just accounting for time indices

    Parameters
    ----------
    xw : ndarray
        Data array (x_i * u_i), sorted by time within each group.
    weights : ndarray
        Kernel weights, as returned by a ``weights_func`` such as
        `weights_bartlett`.
    groupidx : list of tuple
        Each tuple contains the start and end index for a group.

    Returns
    -------
    S : ndarray, (k_vars, k_vars)
        inner covariance matrix for sandwich

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `xw` are converted to double. The products of small integer
       scores, such as int8, overflowed.

       Complex ``xw`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    nlags = len(weights)-1

    xw = array_like(xw, "xw", dtype=np.floating, mindim=0, allow_complex=False)
    S = weights[0] * np.dot(xw.T, xw)  # weights just for completeness
    for lag in range(1, nlags+1):
        xw0, xwlag = lagged_groups(xw, lag, groupidx)
        s = np.dot(xw0.T, xwlag)
        S += weights[lag] * (s + s.T)
    return S


def _check_panel_use_correction(use_correction):
    # Other values than these, e.g. True, used to give no correction silently
    if use_correction and use_correction not in ("hac", "c", "clu", "cluster"):
        warnings.warn(
            f"use_correction={use_correction!r} is not recognized and gives no "
            "small sample correction. This is deprecated and will raise a "
            "ValueError in statsmodels 0.18.0. Use False for no correction, or "
            '"hac" or "cluster".',
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def cov_nw_panel(results, nlags, groupidx, weights_func=weights_bartlett,
                 use_correction="hac"):
    """
    Panel HAC robust covariance matrix

    Assumes we have a panel of time series with consecutive, equal spaced time
    periods. Data is assumed to be in long format with time series of each
    individual stacked into one array. Panel can be unbalanced.

    Parameters
    ----------
    results : result instance
       result of a regression, uses results.model.score_obs (or jac)
       and the Hessian if the model has them, otherwise
       results.model.wexog and results.wresid
    nlags : int
        Highest lag to include in kernel window. Currently, no default
        because the optimal length will depend on the number of observations
        per cross-sectional unit.
    groupidx : list of tuple
        each tuple should contain the start and end index for an individual.
        (groupidx might change in future).
    weights_func : callable, optional
        weights_func is called with nlags as argument to get the kernel
        weights. default are Bartlett weights
    use_correction : {"hac", "cluster", False}, optional
        If False, then no small sample correction is used.
        If 'cluster', then the same correction as in cov_cluster is
        used. "c" and "clu" are accepted for "cluster".
        If 'hac' (default), then the same correction as in single time
        series, cov_hac is used.

        .. versionchanged:: 0.16.0
           The correction uses ``nobs - k_params`` unless
           ``results.df_resid`` is smaller. With frequency weights it
           always uses ``nobs - k_params``, and ``nobs`` is the sum of the
           frequency weights, not the number of rows. The number of units
           of the 'cluster' correction is the sum of the frequency weights
           of the units, see Notes.

        .. deprecated:: 0.16.0

           Other values, e.g. True, give no small sample correction. They
           are deprecated and will raise a ValueError in statsmodels 0.18.0.

    Returns
    -------
    cov : ndarray, (k_vars, k_vars)
        HAC robust covariance matrix for parameter estimates

    Raises
    ------
    ValueError
        If the model was fitted with frequency weights that differ within a
        unit, and `nlags` is not 0 or `use_correction` is 'cluster'.

    Notes
    -----
    For nlags=0, this is just White covariance, cov_white.
    If kernel is uniform, `weights_uniform`, with nlags equal to the number
    of observations per unit in a balance panel, then cov_cluster and
    cov_hac_panel are identical.

    Tested against STATA `newey` command with same defaults.

    Options might change when other kernels besides Bartlett and uniform are
    available.

    The rows of a unit are its consecutive periods. A copy of a row is not a
    later period of the unit, so frequency weights can only stand for
    identical copies of a whole unit, each of them a unit of its own, and
    have to be the same in all rows of a unit. The covariance and both small
    sample corrections are then the ones of the data with each unit repeated
    by its weight as new units. Frequency weights that differ within a unit
    raise a ``ValueError`` with lags and with the 'cluster' correction,
    which counts the units. With ``nlags=0`` and without the 'cluster'
    correction, the order of the rows and the units are not used, and the
    covariance is the White covariance of the data with each row repeated by
    its weight for any weights. For several observations of a unit in one
    period, use `cov_nw_groupsum` or `cov_cluster`. With frequency weights,
    the identity with `cov_cluster` above does not hold, since `cov_cluster`
    keeps the copies of a row in its cluster.

    .. versionchanged:: 0.16.0

       With frequency weights, the corrections count the sum of the weights
       and the units repeated by their weights, and weights that differ
       within a unit raise a ``ValueError`` with lags or the 'cluster'
       correction. The covariance without correction is unchanged where the
       weights are the same within each unit or ``nlags=0``.
    """
    _check_panel_use_correction(use_correction)
    if nlags == 0:  # so we can reproduce HC0 White
        weights = [1, 0]  # to avoid the scalar check in hac_nw
    else:
        weights = weights_func(nlags)

    xu, hessian_inv, nobs, df_resid = _get_sandwich_arrays(results)
    if nlags != 0:
        # with lags, the order of the rows of a unit matters
        _hac_n_series(results, groupidx, "the 'hac-panel' covariance with lags")

    S_hac = S_nw_panel(xu, weights, groupidx)
    cov_hac = _HCCM2(hessian_inv, S_hac)
    if use_correction:
        if use_correction == "hac":
            cov_hac *= nobs / float(df_resid)
        elif use_correction in ["c", "clu", "cluster"]:
            # the number of units, each repeated by its frequency weight
            n_groups = _hac_n_series(
                results, groupidx, "the number of units of the 'cluster' correction"
            )
            cov_hac *= n_groups / (n_groups - 1.)
            cov_hac *= ((nobs-1.) / float(df_resid))

    return cov_hac


def cov_nw_groupsum(
        results,
        nlags,
        time,
        weights_func=weights_bartlett,
        use_correction=0
):
    """
    Driscoll and Kraay Panel robust covariance matrix

    Robust covariance matrix for panel data of Driscoll and Kraay.

    Assumes we have a panel of time series where the time index is available.
    The time index is assumed to represent equal spaced periods. At least one
    observation per period is required.

    Parameters
    ----------
    results : result instance
       result of a regression, uses results.model.score_obs (or jac)
       and the Hessian if the model has them, otherwise
       results.model.wexog and results.wresid
    nlags : int or None
        Highest lag to include in kernel window. Currently, no default
        because the optimal length will depend on the number of observations
        per cross-sectional unit.
    time : array_like of int
        this should contain the coding for the time period of each observation.
        time periods should be integers in range(maxT) where maxT is obs of i
    weights_func : callable, optional
        weights_func is called with nlags as argument to get the kernel
        weights. default are Bartlett weights
    use_correction : {"hac", "cluster", False}, optional
        If False (default), then no small sample correction is used.
        If 'hac', then the same correction as in single time series, cov_hac
        is used.
        If 'cluster', then the same correction as in cov_cluster is
        used. "c" and "clu" are accepted for "cluster", as in
        `cov_nw_panel`.

        .. versionchanged:: 0.16.0
           The correction uses ``nobs - k_params`` unless
           ``results.df_resid`` is smaller. With frequency weights it
           always uses ``nobs - k_params``, and ``nobs`` is the sum of the
           frequency weights, not the number of rows. "clu" was not
           recognized and gave no small sample correction.

        .. deprecated:: 0.16.0

           Other values, e.g. True, give no small sample correction. They
           are deprecated and will raise a ValueError in statsmodels 0.18.0.

    Returns
    -------
    cov : ndarray, (k_vars, k_vars)
        HAC robust covariance matrix for parameter estimates

    Notes
    -----
    Tested against STATA xtscc package, which uses no small sample correction

    This first averages relevant variables for each time period over all
    individuals/groups, and then applies the same kernel weighted averaging
    over time as in HAC.

    With frequency weights, the covariance and the corrections are the ones
    of the data with each row repeated by its weight, the copies in the same
    period as the row: the sum of a period adds the score of a row times its
    weight.

    .. versionchanged:: 0.16.0

       With frequency weights, the sum of a period adds the score of a row
       times its weight. It added the score times the square root of the
       weight, so that the standard errors differed from those of the data
       with repeated rows, also without lags and without correction.

    Warning:
    In the example with a short panel (few time periods and many individuals)
    with mainly across individual variation this estimator did not produce
    reasonable results.

    Options might change when other kernels besides Bartlett and uniform are
    available.

    References
    ----------
    Daniel Hoechle, xtscc paper
    Driscoll and Kraay

    """
    _check_panel_use_correction(use_correction)
    (time,) = _match_rows(results, [time], ["time"], "cov_nw_groupsum")

    # the copies of a row are in its period and add up in the period sums
    xu, hessian_inv, nobs, df_resid = _get_sandwich_arrays(
        results, cov_type="groupsum"
    )

    # S_hac = S_nw_panel(xw, weights, groupidx)
    S_hac = S_hac_groupsum(xu, time, nlags=nlags, weights_func=weights_func)
    cov_hac = _HCCM2(hessian_inv, S_hac)
    if use_correction:
        if use_correction == "hac":
            cov_hac *= nobs / float(df_resid)
        elif use_correction in ["c", "clu", "cluster"]:
            n_groups = len(np.unique(time))
            cov_hac *= n_groups / (n_groups - 1.)
            cov_hac *= ((nobs-1.) / float(df_resid))

    return cov_hac
