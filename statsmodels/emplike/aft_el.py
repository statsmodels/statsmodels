"""
Accelerated Failure Time (AFT) Model with empirical likelihood inference

AFT regression analysis is applicable when the researcher has access
to a randomly right censored dependent variable, a matrix of exogenous
variables and an indicator variable (delta) that takes a value of 0 if the
observation is censored and 1 otherwise.

References
----------
Stute, W. (1993). "Consistent Estimation Under Random Censorship when
Covariables are Present." Journal of Multivariate Analysis.
Vol. 45. Iss. 1. 89-103

Zhou, Kim And Bathke. "Empirical Likelihood Analysis for the Heteroskedastic
Accelerated Failure Time Model." Manuscript:
URL: www.ms.uky.edu/~mai/research/CasewiseEL20080724.pdf

Zhou, M. (2005). Empirical Likelihood Ratio with Arbitrarily Censored/
Truncated Data by EM Algorithm.  Journal of Computational and Graphical
Statistics. 14:3, 643-656.
"""

import warnings

import numpy as np
import pandas as pd

# from elregress import ElReg
from scipy import optimize
from scipy.stats import chi2

from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools import add_constant
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, float_like, int_like
from statsmodels.tools._validation.labels import _match_to_first
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    IterationLimitWarning,
    _stacklevel_outside_statsmodels,
)

from .descriptive import (
    _check_test_values,
    _legacy_arg,
    _legacy_number,
    _OptFuncts,
    _warn_newton,
)
from .elregress import _param_units


def _match_observations(endog, exog, censors):
    """
    Match the rows of exog and censors to the index of endog

    Only Series and DataFrames with one row for each row of exog are
    matched. Other forms are left to the checks of emplikeAFT.
    """
    try:
        nobs = len(exog)
    except TypeError:
        return exog, censors

    def fits(value):
        return isinstance(value, (pd.Series, pd.DataFrame)) and len(value) == nobs

    new_exog, new_censors = _match_to_first(
        endog if fits(endog) else None,
        exog if fits(exog) else None,
        censors if fits(censors) else None,
        names=["endog", "exog", "censors"],
        func="emplikeAFT",
    ).arrays
    return (
        new_exog if fits(exog) else exog,
        new_censors if fits(censors) else censors,
    )


def _legacy_float_array(value, kinds="biuf"):
    """
    Convert value to a float array if the kind of its dtype is in kinds

    Arrays of other kinds, such as strings, failed.
    """
    value = np.asarray(value)
    if value.dtype.kind not in kinds:
        raise TypeError(f"value has dtype {value.dtype}")
    return value.astype(float)


def _legacy_column(value, nobs, arrays_only=False, kinds="biuf"):
    """
    Reshape endog or censors with nobs values to 1-d, as reshape did

    endog had to be an ndarray, which was reshaped to (nobs, 1).  censors
    was converted with np.asarray first, and boolean censors failed.
    """
    if arrays_only and not isinstance(value, np.ndarray):
        raise TypeError("value is not an ndarray")
    return _legacy_float_array(value, kinds).reshape(nobs)


def _legacy_exog(exog):
    """
    Reshape an ndarray exog with more than 2 dimensions to (nobs, -1)

    nobs is the size of its first dimension, as reshape did.  Other objects
    have no reshape method.
    """
    if not isinstance(exog, np.ndarray):
        raise TypeError("exog is not an ndarray")
    return _legacy_float_array(exog).reshape(exog.shape[0], -1)


def _legacy_row(b0_vals):
    """
    Return a row of b0_vals, such as a (1, k) array, as a 1-d array

    The values were assigned to the tested parameters, which drops leading
    dimensions of size 1.
    """
    b0_vals = np.asarray(b0_vals, dtype=float)
    if any(size != 1 for size in b0_vals.shape[:-1]):
        raise ValueError("b0_vals is not a row")
    return b0_vals.reshape(-1)


def _legacy_maxiter(maxiter):
    """
    Return a positive maxiter that is not an integer, such as 30.5 or inf

    The EM ran while its iteration count was below maxiter.  Bools and
    one-element arrays were used as the number they hold.
    """
    maxiter = _legacy_number(maxiter, sequences=False)
    if not maxiter > 0:
        raise ValueError("maxiter is not positive")
    return maxiter


class _CallableParams(np.ndarray):
    """
    Parameter array that can also be called like the former params method
    """

    def __call__(self):
        warnings.warn(
            "AFTResults.params is an array.  Calling it is deprecated and will "
            "raise a TypeError after statsmodels 0.18 is released.  Use "
            "AFTResults.params instead of AFTResults.params().",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return self.view(np.ndarray)

    def __array_wrap__(self, array, context=None, return_scalar=False):
        # arrays computed from the parameters stay plain arrays
        return array[()] if return_scalar else array

    def __repr__(self):
        return repr(self.view(np.ndarray))


class OptAFT(_OptFuncts):
    """
    Provides optimization functions used in estimating and conducting
    inference in an AFT model

    Methods
    -------
    _opt_wtd_nuis_regress
        Function optimized over nuisance parameters to compute
        the profile likelihood

    _EM_test
        Uses the modified EM algorithm of Zhou 2005 to maximize the
        likelihood of a parameter vector.
    """

    def __init__(self):
        pass

    def _opt_wtd_nuis_regress(self, test_vals):
        """
        A function that is optimized over nuisance parameters to conduct a
        hypothesis test for the parameters of interest

        Parameters
        ----------
        test_vals : ndarray
            The regression coefficients of the model, as a 1d array.  This
            includes the nuisance and parameters of interest.

        Returns
        -------
        llr : float
            -2 times the log likelihood of the nuisance parameters and the
            hypothesized value of the parameter(s) of interest.
        """
        test_params = test_vals.reshape(self.model.nvar, 1)
        est_vect = self.model.uncens_exog * (
            self.model.uncens_endog - np.dot(self.model.uncens_exog, test_params)
        )
        eta_star, self._converged = self._modif_newton(
            np.zeros(self.model.nvar),
            est_vect,
            self.model._fit_weights,
            return_converged=True,
        )
        denom = np.sum(self.model._fit_weights) + np.dot(eta_star, est_vect.T)
        self.new_weights = self.model._fit_weights / denom
        return -1 * np.sum(np.log(self.new_weights))

    def _EM_test(
        self,
        nuisance_params,
        params=None,
        param_nums=None,
        b0_vals=None,
        F=None,
        survidx=None,
        uncens_nobs=None,
        numcensbelow=None,
        km=None,
        uncensored=None,
        censored=None,
        maxiter=None,
        ftol=None,
    ):
        """
        Uses EM algorithm to compute the maximum likelihood of a test

        Parameters
        ----------
        nuisance_params : ndarray
            Vector of values to be used as nuisance params.
        params : ndarray, optional
            Full vector of regression parameters.  The elements at
            ``param_nums`` are replaced by ``b0_vals`` and the remaining
            elements are replaced by ``nuisance_params``.
        param_nums : list, optional
            Indices of the parameters being tested at ``b0_vals``.
        b0_vals : list, optional
            Hypothesized values for the parameters at ``param_nums``.
        F : ndarray, optional
            Kaplan-Meier type weights for the uncensored observations used
            to initialize the E-step.
        survidx : ndarray, optional
            Index array used to select the survival probabilities that
            correspond to censored observations.
        uncens_nobs : int, optional
            Number of uncensored observations.
        numcensbelow : ndarray, optional
            Cumulative number of censored observations at or below each
            observation.
        km : ndarray, optional
            Kaplan-Meier estimator for all observations, used to compute the
            unconstrained (maximum) likelihood.
        uncensored : ndarray, optional
            Boolean array indicating which observations are uncensored.
        censored : ndarray, optional
            Boolean array indicating which observations are censored.
        maxiter : int, optional
            Number of iterations in the EM algorithm for a parameter vector.
        ftol : float, optional
            Function tolerance used to determine convergence of the EM
            algorithm.

        Returns
        -------
        llr : float
            -2 times the log likelihood ratio at the hypothesized values and
            nuisance params.

        Notes
        -----
        Optional parameters are provided by the test_beta function.
        """
        iters = 0
        params[param_nums] = b0_vals

        nuis_param_index = np.int_(np.delete(np.arange(self.model.nvar), param_nums))
        params[nuis_param_index] = nuisance_params
        to_test = params.reshape(self.model.nvar, 1)
        opt_res = np.inf
        diff = np.inf
        while iters < maxiter and diff > ftol:
            F = F.flatten()
            death = np.cumsum(F[::-1])
            survivalprob = death[::-1]
            surv_point_mat = np.dot(
                F.reshape(-1, 1), 1.0 / survivalprob[survidx].reshape(1, -1)
            )
            # the column of ones is prepended even if a column is constant, as
            # every column is for equal weights F
            surv_point_mat = add_constant(surv_point_mat, has_constant="add")
            summed_wts = np.cumsum(surv_point_mat, axis=1)
            wts = summed_wts[np.int_(np.arange(uncens_nobs)), numcensbelow[uncensored]]
            # ^E step
            # See Zhou 2005, section 3.
            self.model._fit_weights = wts
            new_opt_res = self._opt_wtd_nuis_regress(to_test)
            # ^ Uncensored weights' contribution to likelihood value.
            F = self.new_weights
            # ^ M step
            diff = np.abs(new_opt_res - opt_res)
            opt_res = new_opt_res
            iters = iters + 1
        death = np.cumsum(F.flatten()[::-1])
        survivalprob = death[::-1]
        llike = -opt_res + np.sum(np.log(survivalprob[survidx]))
        wtd_km = km.flatten() / np.sum(km)
        survivalmax = np.cumsum(wtd_km[::-1])[::-1]
        llikemax = np.sum(np.log(wtd_km[uncensored])) + np.sum(
            np.log(survivalmax[censored])
        )
        if iters == maxiter:
            warnings.warn(
                "The EM reached the maximum number of iterations",
                IterationLimitWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return -2 * (llike - llikemax)

    def _ci_limits_beta(self, b0, param_num=None):
        """
        Returns the difference between the log likelihood for a
        parameter and some critical value

        Parameters
        ----------
        b0 : float
            Value of a regression parameter
        param_num : int, optional
            Parameter index of b0

        Returns
        -------
        diff : float
            The difference between the log likelihood ratio at b0 and a
            pre-specified value.
        """
        return self.test_beta([b0], [param_num])[0] - self.r0


class emplikeAFT:
    """
    Class for estimating and conducting inference in an AFT model

    Parameters
    ----------
    endog : array_like
        Response variables that are subject to random censoring

    exog : array_like
        Matrix of covariates

    censors : array_like
        Array with entries 0 or 1.  0 indicates a response was
        censored.

        .. versionchanged:: 0.16.0

           ``endog``, ``exog`` and ``censors`` can be pandas objects or
           lists, and a boolean ``censors`` is accepted; they raised.
           ``censors`` with values other than 0 and 1, and ``endog`` or
           ``censors`` without one value for each row of ``exog``, raise a
           ``ValueError``.

        .. deprecated:: 0.16.0

           An ndarray ``endog``, or a ``censors``, that holds one value for
           each row of ``exog`` in a shape other than 1-d or a column, such
           as a (1, nobs) row, and an ndarray ``exog`` with more than 2
           dimensions, which was reshaped to (nobs, -1), issue a
           ``FutureWarning`` and will raise a ``ValueError`` after
           statsmodels 0.18 is released.

        .. deprecated:: 0.16.0

           A Series or DataFrame `exog` and a Series `censors` are paired
           with `endog` by position, with a ``LabelMatchingWarning`` where
           matching them by label would change the result. After
           statsmodels 0.18 is released, their index is matched to the
           index of `endog`, as it is now with the option
           ``future.match_labels`` (see :ref:`labelled_inputs`).

    Attributes
    ----------
    nobs : int
        Number of observations
    endog : ndarray
        Endog array
    exog : ndarray
        Exogenous variable matrix
    censors : ndarray
        Censors array but sets the max(endog) to uncensored
    nvar : int
        Number of exogenous variables
    uncens_nobs : int
        Number of uncensored observations
    uncens_endog : ndarray
        Uncensored response variables
    uncens_exog : ndarray
        Exogenous variables of the uncensored observations

    Methods
    -------
    fit
        Fits the model and returns an AFTResults instance, whose
        ``params`` and ``test_beta`` methods fit model parameters and
        test if beta = b0 for any vector b0, respectively.

    predict
        Returns the linear predictor, params multiplied by exog.

    Notes
    -----
    The data is immediately sorted in order of increasing endogenous
    variables

    The last observation is assumed to be uncensored which makes
    estimation and inference possible.

    .. versionchanged:: 0.16.0

       Integer and boolean `censors` are converted to double. Unsigned integer
       censors, such as uint8, sorted tied observations in the wrong order,
       and boolean censors raised a ``TypeError``.
    """

    def __init__(self, endog, exog, censors):
        # The rows of exog and censors are the observations of endog
        exog, censors = _match_observations(endog, exog, censors)
        exog = _legacy_arg(
            exog,
            "exog",
            lambda val: array_like(val, "exog", ndim=2),
            _legacy_exog,
            "a 2-d array",
        )
        self.nobs = nobs = exog.shape[0]
        endog = _legacy_arg(
            endog,
            "endog",
            lambda val: array_like(val, "endog", ndim=1, shape=(nobs,)),
            lambda val: _legacy_column(val, nobs, arrays_only=True),
            "a 1-d array with one value for each row of exog",
        )
        censors = _legacy_arg(
            censors,
            "censors",
            lambda val: array_like(val, "censors", ndim=1, shape=(nobs,)),
            lambda val: _legacy_column(val, nobs, kinds="iuf"),
            "a 1-d array with one value for each row of exog",
        )
        if not np.all((censors == 0) | (censors == 1)):
            raise ValueError("censors must contain only 0 and 1")
        self.endog = endog.reshape(self.nobs, 1)
        self.exog = exog.reshape(self.nobs, -1)
        # the censors are negated to sort them, so they must be signed
        self.censors = array_like(
            censors, "censors", dtype=np.floating, mindim=None
        ).reshape(self.nobs, 1)
        self.nvar = self.exog.shape[1]
        idx = np.lexsort((-self.censors[:, 0], self.endog[:, 0]))
        self.endog = self.endog[idx]
        self.exog = self.exog[idx]
        self.censors = self.censors[idx]
        self.censors[-1] = 1  # Sort in init, not in function
        self.uncens_nobs = int(np.sum(self.censors))
        mask = self.censors.ravel().astype(bool)
        self.uncens_endog = self.endog[mask, :].reshape(-1, 1)
        self.uncens_exog = self.exog[mask, :]

    def _is_tied(self, endog, censors):
        """
        Indicate if an observation takes the same value as the next
        ordered observation

        Parameters
        ----------
        endog : ndarray
            Model's endogenous variable
        censors : ndarray
            Array indicating censored observations

        Returns
        -------
        indic_ties : ndarray
            ties[i]=1 if endog[i]==endog[i+1] and
            censors[i]=censors[i+1]
        """
        nobs = int(self.nobs)
        endog_idx = endog[np.arange(nobs - 1)] == (endog[np.arange(nobs - 1) + 1])
        censors_idx = censors[np.arange(nobs - 1)] == (censors[np.arange(nobs - 1) + 1])
        indic_ties = endog_idx * censors_idx  # Both true
        return np.int_(indic_ties)

    def _km_w_ties(self, tie_indic, untied_km):
        """
        Computes KM estimator value at each observation, taking into account
        ties in the data

        Parameters
        ----------
        tie_indic : ndarray
            Indicates if the i'th observation is the same as the ith +1
        untied_km : ndarray
            Km estimates at each observation assuming no ties.

        Returns
        -------
        km : ndarray
            The Kaplan-Meier estimates at each observation, adjusted so
            that tied observations share the same estimate.
        """
        # TODO: Vectorize, even though it is only 1 pass through for any
        # function call
        num_same = 1
        idx_nums = []
        for obs_num in np.arange(int(self.nobs - 1))[::-1]:
            if tie_indic[obs_num] == 1:
                idx_nums.append(obs_num)
                num_same = num_same + 1
                untied_km[obs_num] = untied_km[obs_num + 1]
            elif tie_indic[obs_num] == 0 and num_same > 1:
                idx_nums.append(max(idx_nums) + 1)
                idx_nums = np.asarray(idx_nums)
                untied_km[idx_nums] = untied_km[idx_nums]
                num_same = 1
                idx_nums = []
        return untied_km.reshape(self.nobs, 1)

    def _make_km(self, endog, censors):
        """
        Computes the Kaplan-Meier estimate for the weights in the AFT model

        Parameters
        ----------
        endog : ndarray
            Array of response variables
        censors : ndarray
            Censor-indicating variable

        Returns
        -------
        weights : ndarray
            The Kaplan-Meier estimate for each observation

        Notes
        -----
        This function makes calls to _is_tied and km_w_ties to handle ties in
        the data. If a censored observation and an uncensored observation
        have the same value, it is assumed that the uncensored observation
        happened first.
        """
        nobs = self.nobs
        num = nobs - (np.arange(nobs) + 1.0)
        denom = nobs - (np.arange(nobs) + 1.0) + 1.0
        km = (num / denom).reshape(nobs, 1)
        km = km ** np.abs(censors - 1.0)
        km = np.cumprod(km)  # If no ties, this is kaplan-meier
        tied = self._is_tied(endog, censors)
        wtd_km = self._km_w_ties(tied, km)
        return (censors / wtd_km).reshape(nobs, 1)

    def fit(self):
        """
        Fits an AFT model and returns results instance

        Returns
        -------
        AFTResults
            Results instance for the fitted AFT model.

        Notes
        -----
        To avoid dividing by zero, max(endog) is assumed to be uncensored.
        """
        return AFTResults(self)

    def predict(self, params, exog=None):
        """
        Return the linear predictor, params multiplied by exog

        Parameters
        ----------
        params : ndarray
            Regression coefficients used to form the prediction.
        exog : ndarray, optional
            Values of the explanatory variables at which to form the
            prediction.  If None, the model's exog is used.  Default is
            None.

        Returns
        -------
        ndarray
            The predicted values, exog dot params.
        """
        if exog is None:
            exog = self.exog
        else:
            exog = array_like(exog, "exog", dtype=np.floating, mindim=None)
        return np.dot(exog, params)


class AFTResults(OptAFT):
    """
    Results class for an accelerated failure time model fit via
    empirical likelihood.

    Parameters
    ----------
    model : emplikeAFT
        The fitted AFT model.

    Attributes
    ----------
    model : emplikeAFT
        The AFT model used to compute the results.
    params : ndarray
        The fitted regression parameters, the least squares estimates
        weighted by the Kaplan-Meier jumps of the uncensored observations.
        To avoid dividing by zero, max(endog) is assumed to be uncensored.

        .. versionchanged:: 0.16.0

           params is an array.  It was a method, and calling it is
           deprecated.
    """

    def __init__(self, model):
        self.model = model
        self.model.modif_censors = np.copy(self.model.censors)
        self.model.modif_censors[-1] = 1
        wts = self.model._make_km(self.model.endog, self.model.modif_censors)
        params = WLS(self.model.endog, self.model.exog, wts).fit().params
        self.params = np.asarray(params).view(_CallableParams)

    @_returns_python_scalars
    def test_beta(self, b0_vals, param_nums, ftol=10**-5, maxiter=30):
        """
        Returns the profile log likelihood for regression parameters
        'param_nums' at 'b0_vals'

        Parameters
        ----------
        b0_vals : array_like
            The values of the parameters to be tested, one for each entry
            of ``param_nums``.

            .. deprecated:: 0.16.0

               A single value used for several entries of ``param_nums``,
               and a row such as a (1, k) array, issue a
               ``FutureWarning`` and will raise a ``ValueError`` after
               statsmodels 0.18 is released.
        param_nums : array_like of int
            Which parameters to be tested, as distinct positions.

            .. versionchanged:: 0.16.0

               ``param_nums`` must hold distinct integer positions of the
               parameters, or a ``TypeError`` or ``ValueError`` is raised.
               An empty ``param_nums`` returned a p-value of nan.

            .. deprecated:: 0.16.0

               A bool mask that selects every parameter gives a
               ``FutureWarning`` and will raise a ``TypeError`` in
               statsmodels 0.18.
        ftol : float, optional
            The function tolerance for the EM optimization.  Must be less
            than inf.  Default is ``10**-5``
        maxiter : int, optional
            How many iterations to use in the EM algorithm.  Must be
            positive.  Default is 30

            .. versionchanged:: 0.16.0

               maxiter is used when every parameter is tested.  That test
               used at most 25 iterations, whatever maxiter was.

            .. versionchanged:: 0.16.0

               A ``maxiter`` that is not positive or a ``ftol`` of nan or
               inf raises a ``ValueError`` or a ``TypeError``; they
               returned an infinite statistic.  A positive ``maxiter``
               that is not an integer, such as 30.5 or ``np.inf``, bools,
               and ``ftol`` or ``maxiter`` given as a one-element array
               issue a ``FutureWarning`` and will raise a ``TypeError``
               after statsmodels 0.18 is released.

            .. deprecated:: 0.16.0

               If every parameter is tested, None or a str gives a
               ``FutureWarning``, and the default is used. It will raise a
               ``TypeError`` in statsmodels 0.18.

        Returns
        -------
        test_results : tuple of float
            -2 times the log-likelihood ratio and the p-value of the test.

        Warns
        -----
        ConvergenceWarning
            If the Nelder-Mead optimization over the parameters that are
            not tested does not converge.  The statistic is then the
            smallest value found, which may be too large, and the p-value
            may be too small.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        ConvergenceWarning
            If the Newton iteration for the Lagrange multiplier of the last
            M step does not converge at the minimum over the parameters
            that are not tested, so that the weights do not meet the
            hypothesis.

            .. versionchanged:: 0.16.0

               The statistic, which is then not an empirical likelihood
               ratio statistic, was returned without a warning.

        Notes
        -----
        The function will warn if the EM reaches the maxiter.  However, when
        optimizing over nuisance parameters, it is possible to reach a
        maximum number of inner iterations for a specific value for the
        nuisance parameters while the results of the function are still
        valid.  This usually occurs when the optimization over the nuisance
        parameters selects parameter values that yield a log-likelihood
        ratio close to infinity.

        If every parameter is tested, the empirical likelihood ratio is 0
        unless 0 is strictly inside the convex hull of the estimating
        equations of the uncensored observations at `b0_vals`, since
        otherwise no positive weights on them solve the equations.  The test
        statistic is then infinite: it is ``inf`` and the p-value is 0.

        .. versionchanged:: 0.16.0

           Such `b0_vals` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration for the Lagrange
           multiplier.

        The statistic is also infinite if only the intercept is not tested
        and ``OLSResults.el_test`` of the uncensored observations finds that
        no weights meet `b0_vals` for any intercept, for example a single
        slope outside the range of the slopes between pairs of them.

        .. versionchanged:: 0.16.0

           Such `b0_vals` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration.

        The optimization over the parameters that are not tested is run in
        units of their least squares standard errors in the uncensored
        observations, so that the statistic does not depend on the units of
        the data.

        .. versionchanged:: 0.16.0

           The optimization had absolute tolerances, so that it stopped far
           from the minimum for data in small units.

        The EM starts from the empirical likelihood weights of
        ``OLSResults.el_test`` of the uncensored observations, or from equal
        weights if its Newton iteration does not converge.  If no weights
        meet the hypothesis at the estimates of the parameters that are not
        tested, the search over them also starts from those of that test,
        at which weights do, and the smaller minimum at which the Newton
        iteration converges is used.

        .. versionchanged:: 0.16.0

           The EM started from the weights of that test also when they did
           not meet the hypothesis, which could be negative or not sum to 1,
           and the search started from the estimates only.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> import numpy as np
        >>> data = sm.datasets.heart.load()
        >>> y = np.log10(data.endog.to_numpy())
        >>> x = sm.add_constant(data.exog.to_numpy())
        >>> cens = data.censors.to_numpy()
        >>> res = sm.emplike.emplikeAFT(y, x, cens).fit()

        Test that the slope is 0

        >>> res.test_beta([0], [1])
        (4.6234877..., 0.0315370...)

        Test the intercept and the slope jointly

        >>> res.test_beta([3.5, -0.035], [0, 1])
        (11.8067966721..., 0.00273015106...)
        """
        b0_vals = _legacy_arg(
            b0_vals,
            "b0_vals",
            lambda val: array_like(val, "b0_vals", ndim=1),
            _legacy_row,
            "a 1-d array",
        )
        mask = np.asarray(param_nums)
        if mask.dtype.kind == "b" and mask.shape == (self.model.nvar,) and mask.all():
            warnings.warn(
                "A bool mask as param_nums is deprecated and will raise a "
                "TypeError in statsmodels 0.18. The mask selects every "
                "parameter. Pass their positions instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            param_nums = np.arange(self.model.nvar)
        b0_vals, param_nums = _check_test_values(
            b0_vals, param_nums, self.model.nvar, broadcast=True
        )
        # 0.15.0 did not use maxiter when every parameter was tested
        if (maxiter is None or isinstance(maxiter, str)) and (
            len(param_nums) == self.model.nvar
        ):
            warnings.warn(
                "maxiter=None or a str maxiter is deprecated and will raise a "
                "TypeError in statsmodels 0.18. The default, 30, is used. Pass "
                "a positive integer.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            maxiter = 30
        ftol = _legacy_arg(
            ftol,
            "ftol",
            lambda val: float_like(val, "ftol"),
            lambda val: _legacy_number(val, sequences=False),
            "a float",
        )
        if not ftol < np.inf:
            # nan and inf stop the EM before its first iteration
            raise ValueError(f"ftol must be less than inf, got {ftol}")
        maxiter = _legacy_arg(
            maxiter,
            "maxiter",
            lambda val: int_like(val, "maxiter"),
            _legacy_maxiter,
            "a positive integer",
        )
        if not maxiter > 0:
            raise ValueError(f"maxiter must be positive, got {maxiter}")
        censors = self.model.censors
        endog = self.model.endog
        exog = self.model.exog
        uncensored = (censors == 1).flatten()
        censored = (censors == 0).flatten()
        uncens_endog = endog[uncensored]
        uncens_exog = exog[uncensored, :]
        reg_model = OLS(uncens_endog, uncens_exog).fit()
        with warnings.catch_warnings():
            # the weights only start the EM, whose result is checked
            warnings.filterwarnings(
                "ignore", "The Newton iteration", category=ConvergenceWarning
            )
            llr, pval, new_weights, el_params = reg_model.el_test(
                b0_vals,
                param_nums,
                return_weights=True,
                ret_params=True,
                result_object=True,
            )
        km = self.model._make_km(endog, censors).flatten()  # when merged
        uncens_nobs = self.model.uncens_nobs
        F = np.asarray(new_weights).reshape(uncens_nobs)
        # whether the Newton iteration of the uncensored test converged, so
        # that its weights meet the hypothesis
        start_converged = (
            np.all(F > 0) and np.all(np.isfinite(F)) and abs(F.sum() - 1) <= 1e-8
        )
        # Step 0 ^
        params = np.array(self.params)
        survidx = np.where(censors == 0)
        survidx = survidx[0] - np.arange(len(survidx[0]))
        numcensbelow = np.int_(np.cumsum(1 - censors))
        if llr == np.inf and np.isnan(F).all():
            # The test of the uncensored observations found that no weights
            # meet b0_vals, with any nuisance parameters, and the EM has the
            # same estimating equations
            return np.inf, 0.0
        if not start_converged:
            # The weights only start the EM, which needs positive weights
            F = np.full(uncens_nobs, 1.0 / uncens_nobs)
        if len(param_nums) == len(params):
            llr = self._EM_test(
                [],
                F=F,
                params=params,
                param_nums=param_nums,
                b0_vals=b0_vals,
                survidx=survidx,
                uncens_nobs=uncens_nobs,
                numcensbelow=numcensbelow,
                km=km,
                uncensored=uncensored,
                censored=censored,
                ftol=ftol,
                maxiter=maxiter,
            )
            return llr, chi2.sf(llr, self.model.nvar)
        else:
            # The search is over the nuisance parameters in units of their
            # standard errors, so that its steps and tolerances do not depend
            # on the units of the data
            units = np.delete(_param_units(uncens_endog, uncens_exog), param_nums)
            x0 = np.delete(params, param_nums) / units
            args = (
                params,
                param_nums,
                b0_vals,
                F,
                survidx,
                uncens_nobs,
                numcensbelow,
                km,
                uncensored,
                censored,
                maxiter,
                ftol,
            )

            def objective(scaled):
                return self._EM_test(units * scaled, *args)

            def search(start):
                res = optimize.fmin(objective, start, full_output=1, disp=0)
                # whether the Newton iteration converges at the minimum
                objective(res[0])
                return res, self._converged

            try:
                objective(x0)
                x0_converged = self._converged
                res, converged = search(x0)
                if not x0_converged and start_converged:
                    # The uncensored test found weights that meet the
                    # hypothesis at its nuisance parameters, which the EM
                    # has as well, since its estimating equations are those
                    # of the uncensored observations.  The search also
                    # starts there, and the smaller minimum at which the
                    # Newton iteration converges is kept.
                    start = np.delete(np.ravel(el_params), param_nums) / units
                    other, other_converged = search(start)
                    if (other_converged, -other[1]) > (converged, -res[1]):
                        res, converged = other, other_converged
            except np.linalg.LinAlgError:
                return np.inf, 0
            # the minimum and the warning flag, the last of the output
            llr, warnflag = res[1], res[-1]
            if warnflag:
                warnings.warn(
                    "The Nelder-Mead optimization over the nuisance "
                    "parameters did not converge, so the statistic may "
                    "be too large and the p-value too small.",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            if not converged:
                _warn_newton("the nuisance parameters")
            return llr, chi2.sf(llr, len(param_nums))

    def ci_beta(self, param_num, beta_high, beta_low, sig=0.05):
        """
        Returns the confidence interval for a regression
        parameter in the AFT model.

        Parameters
        ----------
        param_num : int
            Parameter number of interest
        beta_high : float
            Upper bound for the confidence interval
        beta_low : float
            Lower bound for the confidence interval
        sig : float, optional
            Significance level.  Default is .05

        Returns
        -------
        Interval : tuple of float
            Lower and upper confidence limit

        Notes
        -----
        If the function returns f(a) and f(b) must have different signs,
        consider widening the search area by adjusting beta_low and
        beta_high.

        Also note that this process is computationally intensive.  There
        are 4 levels of optimization/solving.  From outer to inner:

        1) Solving so that llr-critical value = 0
        2) maximizing over nuisance parameters
        3) Using EM at each value of nuisance parameters
        4) Using the _modif_newton optimizer at each iteration
           of the EM algorithm.

        Also, for very unlikely nuisance parameters, it is possible for
        the EM algorithm to not converge.  This is not an indicator
        that the solver did not find the correct solution.  It just means
        for a specific iteration of the nuisance parameters, the optimizer
        was unable to converge.

        If the user desires to verify the success of the optimization,
        it is recommended to test the limits using test_beta.

        .. versionchanged:: 0.16.0

           The tolerance of the search for the limits is relative to the
           standard error of the parameter in the uncensored observations.
           It was absolute, so that the limits were imprecise for data in
           small units.
        """
        params = np.asarray(self.params)
        self.r0 = chi2.ppf(1 - sig, 1)
        # the default tolerance of brentq in units of the standard error
        units = _param_units(self.model.uncens_endog, self.model.uncens_exog)
        xtol = 2e-12 * units[param_num]
        ll = optimize.brentq(
            self._ci_limits_beta, beta_low, params[param_num], (param_num), xtol=xtol
        )
        ul = optimize.brentq(
            self._ci_limits_beta, params[param_num], beta_high, (param_num), xtol=xtol
        )
        return ll, ul
