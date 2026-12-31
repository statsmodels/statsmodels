"""
Empirical Likelihood Linear Regression Inference

The script contains the function that is optimized over nuisance parameters to
conduct inference on linear regression parameters.  It is called by eltest
in OLSResults.

References
----------

Owen, A.B.(2001). Empirical Likelihood. Chapman and Hall

"""
import numpy as np
from scipy import optimize

from statsmodels.emplike.descriptive import (
    _concordance,
    _hull_margin,
    _OptFuncts,
)


def _constant_lp(endog, exog, param_nums, b0_vals):
    """
    The constant and the margin of weights that meet a hypothesis exactly

    Parameters
    ----------
    endog : ndarray
        The dependent variable, 1-d.
    exog : ndarray
        The regressors, 2-d, with a constant column first.
    param_nums : ndarray of int
        The positions of the tested parameters, every column but the first.
    b0_vals : array_like
        Their hypothesized values.

    Returns
    -------
    margin : float
        The largest smallest weight times nobs of weights that meet the
        hypothesis with regressors that are not stochastic, positive if
        positive weights meet it.
    const : float
        The coefficient of the constant column at these weights.

    Notes
    -----
    With ``r = endog - exog[:, param_nums] @ b0_vals`` and the constant
    ``a`` times the column ``c``, the estimating equations are that the
    weighted means of ``r - c * a`` and of ``x * (r - c * a)`` are 0 for
    each regressor ``x``.  The restrictions of regressors that are not
    stochastic fix the weighted means of ``x`` and ``x ** 2`` at the sample
    means, so that all are linear in the weights and ``a``.  A linear
    program maximizes the smallest weight.
    """
    nobs = exog.shape[0]
    const = exog[0, 0]
    resid = endog - exog[:, param_nums] @ np.asarray(b0_vals, dtype=float)
    # Each equation is a row times (u, s, a), with the weights times nobs
    # u = v + s, v >= 0, so that s is their smallest value
    rows = [np.r_[np.ones(nobs) / nobs, 1.0, 0.0]]
    rhs = [1.0]

    def add(coef, a_coef, value):
        # mean(coef * u) + a_coef * a = value, scaled
        scale = np.max(np.abs(np.r_[coef, a_coef, value])) or 1.0
        rows.append(np.r_[coef / nobs, coef.mean(), a_coef] / scale)
        rhs.append(value / scale)

    add(resid, -const, 0.0)
    for col in exog[:, 1:].T:
        add(col * resid, -const * col.mean(), 0.0)
        add(col, 0.0, col.mean())
        add(col**2, 0.0, np.mean(col**2))
    cost = np.zeros(nobs + 2)
    cost[nobs] = -1.0
    bounds = [(0, None)] * nobs + [(None, 1), (None, None)]
    res = optimize.linprog(
        cost, A_eq=np.array(rows), b_eq=np.array(rhs), bounds=bounds, method="highs"
    )
    if res.status != 0:
        return -np.inf, np.nan
    return -res.fun, res.x[-1]


def _subset_impossible(endog, exog, param_nums, b0_vals):
    """
    Whether no weights meet a hypothesis whose only nuisance is the constant

    Parameters
    ----------
    endog : ndarray
        The dependent variable, 1-d.
    exog : ndarray
        The regressors, 2-d.
    param_nums : array_like of int
        The positions of the tested parameters.
    b0_vals : array_like
        Their hypothesized values.

    Returns
    -------
    bool
        True if the parameters that are not tested are the coefficient of a
        constant column only, and no positive weights meet the hypothesis.
        False if they do, or if this is not known.

    Notes
    -----
    With the constant as the only nuisance parameter, positive weights meet
    the hypothesis if, and only if, their covariance of each tested
    regressor with ``endog - exog[:, param_nums] @ b0_vals`` is 0.  That
    covariance has the sign of the products of the differences of pairs of
    observations if these have a common sign, so that no weights meet the
    hypothesis then.  For a single tested regressor no weights meet it only
    then.  The restrictions on the moments of the regressors when they are
    not stochastic only add to these.
    """
    param_nums = np.asarray(param_nums, dtype=int)
    nuisance = np.delete(exog, param_nums, axis=1)
    if nuisance.shape[1] != 1 or np.ptp(nuisance) != 0 or nuisance[0, 0] == 0:
        return False
    resid = endog - exog[:, param_nums] @ np.asarray(b0_vals, dtype=float)
    return any(_concordance(exog[:, num], resid) != 0 for num in param_nums)


def _subset_starts(endog, exog, param_nums, b0_vals, stochastic_exog):
    """
    Constants at which positive weights meet a hypothesis on the slopes

    Parameters
    ----------
    endog : ndarray
        The dependent variable, 1-d.
    exog : ndarray
        The regressors, 2-d.
    param_nums : array_like of int
        The positions of the tested parameters.
    b0_vals : array_like
        Their hypothesized values.
    stochastic_exog : bool
        Whether the regressors are stochastic, as in ``el_test``.

    Returns
    -------
    values : ndarray
        Values of the coefficient of the constant column at which positive
        weights meet the hypothesis.  It is empty if the parameters that are
        not tested are not the coefficient of a constant column only, or if
        no such values are found.
    exact : bool
        True if no weights meet the hypothesis for any value of the constant
        when `values` is empty.

    Notes
    -----
    With the constant ``a`` as the only nuisance parameter and
    ``r = endog - exog[:, param_nums] @ b0_vals``, positive weights meet the
    hypothesis if the weighted mean of ``r`` is ``a`` times the constant
    and the weighted covariance of each tested regressor with ``r`` is 0.

    With regressors that are not stochastic and the constant column first,
    the equations are linear in the weights and ``a``, and a linear program
    finds them, if they exist.  The values of ``a`` at which weights meet
    the hypothesis are then an interval, over which the statistic is convex,
    so that one value suffices.

    With stochastic regressors, the estimating equations of an observation
    are its regressors times ``r - a``.  Whether positive weights solve them
    depends on their directions only, which do not change between two
    consecutive values of ``r``, so that it is enough to check one value of
    ``a`` between each pair, with a linear program that decides whether 0
    is inside the convex hull of the estimating equations.  This is done
    for every pair if there are at most 64, and for 64 pairs evenly spread
    over the sorted values otherwise, which can miss the pairs between
    which weights meet the hypothesis.  For a single tested regressor, a
    value is added from weights that mix equal weights with the two
    observations whose slope of ``r`` on the regressor is the largest or
    the smallest, as needed for a covariance of the other sign than the
    sample covariance.  These are neighbours in the order of the regressor,
    and a root finder chooses the share of the pair at which the covariance
    is 0.  Such a pair exists unless no weights meet the hypothesis.
    Regressors that are not stochastic, but with the constant column not
    first, are checked at the same values with the restrictions on their
    moments, and `exact` is False.
    """
    param_nums = np.asarray(param_nums, dtype=int)
    nobs, nvar = exog.shape
    nuisance = np.delete(np.arange(nvar), param_nums)
    # a margin below the precision of the solution counts as the boundary
    tol = np.sqrt(np.finfo(float).eps)
    if nuisance.size != 1 or np.ptp(exog[:, nuisance[0]]) != 0:
        return np.empty(0), False
    const = exog[0, nuisance[0]]
    if const == 0:
        return np.empty(0), False
    if not stochastic_exog and nuisance[0] == 0:
        margin, value = _constant_lp(endog, exog, param_nums, b0_vals)
        return (np.array([value]) if margin > tol else np.empty(0)), True
    resid = endog - exog[:, param_nums] @ np.asarray(b0_vals, dtype=float)
    values = []
    if stochastic_exog and param_nums.size == 1:
        values += _pair_start(resid, exog[:, param_nums[0]], const)

    def margin(value):
        est_vect = exog * (resid - const * value)[:, None]
        if not stochastic_exog:
            mom = exog[:, 1:]
            est_vect = np.column_stack(
                [est_vect, mom - mom.mean(0), mom**2 - np.mean(mom**2, 0)]
            )
        return _hull_margin(est_vect)

    ordered = np.unique(resid / const)
    middle = (ordered[1:] + ordered[:-1]) / 2
    exact = stochastic_exog and middle.size <= 64
    if not exact:
        spread = np.linspace(0, middle.size - 1, 64).round().astype(int)
        middle = middle[np.unique(spread)]
    values += [value for value in middle if margin(value) > tol]
    return np.array(values), exact and not values


def _pair_start(resid, x, const):
    """
    The constant of weights with a weighted covariance of 0, from a pair

    Parameters
    ----------
    resid : ndarray
        The dependent variable less the tested regressors times their
        hypothesized values.
    x : ndarray
        The tested regressor.
    const : float
        The value of the constant column.

    Returns
    -------
    list
        The weighted mean of `resid` divided by `const`, for weights that mix
        equal weights with the two observations whose slope of `resid` on
        `x` is the steepest of the sign that the covariance needs, and whose
        covariance of `x` and `resid` is 0.  Empty if there is no such pair,
        so that no positive weights have a covariance of 0.
    """
    nobs = x.shape[0]
    x_std = (x - x.mean()) / x.std()
    r_std = (resid - resid.mean()) / (resid.std() or 1.0)
    sign = np.sign(np.mean(x_std * r_std))
    if sign == 0:
        return [resid.mean() / const]
    # The pair with the extreme slope of the needed sign, between
    # neighbouring values of the regressor
    values, groups = np.unique(x_std, return_inverse=True)
    if values.size < 2:
        return []
    groups = groups.ravel()
    low = np.full(values.size, np.inf)
    high = np.full(values.size, -np.inf)
    np.minimum.at(low, groups, r_std)
    np.maximum.at(high, groups, r_std)
    if sign > 0:
        # a negative slope, from the largest r of a value to the smallest of
        # the next
        slopes = (low[1:] - high[:-1]) / np.diff(values)
        best = np.argmin(slopes)
        pair_r = (high[best], low[best + 1])
    else:
        slopes = (high[1:] - low[:-1]) / np.diff(values)
        best = np.argmax(slopes)
        pair_r = (low[best], high[best + 1])
    if not -sign * slopes[best] > 0:
        return []
    first = np.flatnonzero((groups == best) & (r_std == pair_r[0]))[0]
    second = np.flatnonzero((groups == best + 1) & (r_std == pair_r[1]))[0]

    def weights(share):
        w = np.full(nobs, (1 - share) / nobs)
        w[[first, second]] += share / 2
        return w

    def cov(share):
        w = weights(share)
        return w @ ((x_std - w @ x_std) * (r_std - w @ r_std))

    # the largest share of the pair, which keeps every weight positive
    largest = 1 - 1e-8
    if not sign * cov(largest) < 0:
        return []
    share = optimize.brentq(cov, 0.0, largest, xtol=1e-300)
    return [weights(share) @ resid / const]


def _param_units(endog, exog):
    """
    The scale of each regression coefficient in the units of the data

    Parameters
    ----------
    endog : ndarray
        The dependent variable.
    exog : ndarray
        The regressors, 2-d.

    Returns
    -------
    ndarray
        The standard errors of the least squares coefficients with the
        residual variance ``mean(resid ** 2)``, or with ``mean(endog ** 2)``
        if the fit is exact.  A unit that is 0, of a column of zeros, is 1.

    Notes
    -----
    Multiplying `endog` by ``c`` and a column of `exog` by ``d`` multiplies
    the coefficient of that column and its unit by ``c / d``.  The searches
    over nuisance parameters are run in these units, so that their steps and
    tolerances do not depend on the units of the data.
    """
    endog = np.ravel(endog)
    pinv = np.linalg.pinv(exog)
    resid = endog - exog @ (pinv @ endog)
    var = np.mean(resid**2) or np.mean(endog**2)
    # the diagonal of the inverse of exog.T @ exog
    units = np.sqrt(var * np.sum(pinv**2, axis=1))
    units[units == 0] = 1.0
    return units


class _ELRegOpts(_OptFuncts):
    """
    A class that holds functions to be optimized over when conducting
    hypothesis tests and calculating confidence intervals

    Notes
    -----
    Methods on this class operate on a fitted OLS result (an
    ``OLSResults`` instance) that is passed in through their own
    arguments; the constructor itself takes no arguments.
    """
    def __init__(self):
        pass

    def _opt_nuis_regress(
        self,
        nuisance_params,
        param_nums=None,
        endog=None,
        exog=None,
        nobs=None,
        nvar=None,
        params=None,
        b0_vals=None,
        stochastic_exog=None,
    ):
        """
        A function that is optimized over nuisance parameters to conduct a
        hypothesis test for the parameters of interest

        Parameters
        ----------
        nuisance_params : 1darray
            Parameters to be optimized over.
        param_nums : 1darray, optional
            The index locations of the parameters of interest in
            `params`.
        endog : ndarray, optional
            The endogenous (response) variable.
        exog : ndarray, optional
            The exogenous (regressor) variables.
        nobs : int, optional
            The number of observations.
        nvar : int, optional
            The number of exogenous regressors.
        params : ndarray, optional
            The full parameter vector, with the parameters of
            interest set to their hypothesized values and the
            remaining entries filled in with `nuisance_params`.
        b0_vals : 1darray, optional
            The hypothesized values for the parameters of interest.
        stochastic_exog : bool, optional
            If True, the exogenous variables are assumed to be
            stochastic and moment conditions are not placed on them.

        Returns
        -------
        llr : float
            -2 x the log-likelihood of the nuisance parameters and the
            hypothesized value of the parameter(s) of interest.
        """
        params[param_nums] = b0_vals
        nuis_param_index = np.int_(np.delete(np.arange(nvar), param_nums))
        params[nuis_param_index] = nuisance_params
        new_params = params.reshape(nvar, 1)
        self.new_params = new_params
        est_vect = exog * (endog - np.squeeze(np.dot(exog, new_params))).reshape(
            int(nobs), 1
        )
        if not stochastic_exog:
            exog_means = np.mean(exog, axis=0)[1:]
            exog_mom2 = (np.sum(exog * exog, axis=0))[1:] / nobs
            mean_est_vect = exog[:, 1:] - exog_means
            mom2_est_vect = (exog * exog)[:, 1:] - exog_mom2
            regressor_est_vect = np.concatenate((mean_est_vect, mom2_est_vect), axis=1)
            est_vect = np.concatenate((est_vect, regressor_est_vect), axis=1)

        wts = np.ones(int(nobs)) * (1.0 / nobs)
        x0 = np.zeros(est_vect.shape[1]).reshape(-1, 1)
        # kept to check whether the hypothesis is inside the convex hull
        self._est_vect = est_vect
        self._converged = False
        try:
            eta_star, self._converged = self._modif_newton(
                x0, est_vect, wts, return_converged=True
            )
            denom = 1.0 + np.dot(eta_star, est_vect.T)
            self.new_weights = 1.0 / nobs * 1.0 / denom
            # the following commented out code is to verify weights
            # see open issue #1845
            # self.new_weights /= self.new_weights.sum()
            # if not np.allclose(self.new_weights.sum(), 1., rtol=0, atol=1e-10):
            #    raise RuntimeError('weights do not sum to 1')
            llr = np.sum(np.log(nobs * self.new_weights))
            return -2 * llr
        except np.linalg.LinAlgError:
            return np.inf
