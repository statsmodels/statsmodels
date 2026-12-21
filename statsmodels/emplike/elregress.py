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

from statsmodels.emplike.descriptive import _concordance, _OptFuncts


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
