import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from statsmodels.base.l1_slsqp import fit_l1_slsqp
from statsmodels.base.model import Results
import statsmodels.base.wrapper as wrap
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import (
    array_like,
    is_default_index,
    match_by_labels,
    string_like,
)
from statsmodels.tools.sm_exceptions import (
    DomainWarning,
    _stacklevel_outside_statsmodels,
)

"""
Elastic net regularization.

Routines for fitting regression models using elastic net
regularization.  The elastic net minimizes the objective function

-llf / nobs + alpha((1 - L1_wt) * sum(params**2) / 2 +
    L1_wt * sum(abs(params)))

where nobs is the number of observations, or the sum of the frequency
weights if the model has a ``wnobs`` attribute (GLM).

The algorithm implemented here closely follows the coordinate descent
algorithm of

Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths
for generalized linear models via coordinate descent. Journal of
Statistical Software, 33(1), 1-22.

http://www.jstatsoft.org/v33/i01/paper

This routine should work for any regression model that implements
loglike, score, and hess.
"""


def _nobs(model):
    """
    Return the number of observations used to scale the log-likelihood.

    Models with frequency weights (GLM) count each row as many times
    as its weight, so the penalized objective matches a fit on the
    expanded data.
    """
    return getattr(model, "wnobs", model.nobs)


def _match_alpha(alpha, names, func, lookup=False):
    """
    Match the labels of a Series of penalty weights to the parameter names

    Parameters
    ----------
    alpha : object
        The penalty weight as given to ``fit_regularized``. Only a Series is
        changed.
    names : list
        The names of the parameters that the weights belong to.
    func : str
        The name of the method, used in messages.
    lookup : bool, optional
        True if the fit reads the weights with ``alpha[k]``, which looks up
        the label ``k`` of a Series. Such a Series with labels that are not
        integers raised a ``KeyError``, and one with integer labels was read
        by label, which is matching by label if the names are 0, 1, ...,
        k - 1. In these cases it is matched by label regardless of the
        option ``future.match_labels``. Otherwise a Series with integer
        labels is returned unchanged unless it is matched, so that it is
        read by label as before.

    Returns
    -------
    object
        `alpha` if it is not a Series. A Series with one value is the weight
        of every parameter if there is more than one parameter, returned as
        an array, or as a scalar if `lookup` is True. Other Series are paired
        with the parameters by label or by position (see
        ``match_by_labels``) and returned as an ndarray, except as described
        under `lookup`.
    """
    if not isinstance(alpha, pd.Series):
        return alpha
    names = pd.Index(names)
    if len(alpha) == 1 and len(names) != 1:
        # one weight for all of the parameters, as an array of length 1 is,
        # or as a scalar where alpha[k] is read
        return alpha.iloc[0] if lookup else alpha.to_numpy()
    # alpha[k] raises for labels that are not integers, and is the same as
    # matching by label for the names 0, 1, ..., k - 1
    integer_labels = is_integer_dtype(alpha.index.dtype)
    match = match_by_labels(
        alpha,
        names=["alpha"],
        func=func,
        reference=names,
        reference_name="the parameter names",
        always=lookup and (not integer_labels or is_default_index(names)),
        stacklevel=None,
    )
    alpha = match.arrays[0]
    if lookup and integer_labels and not match.matched:
        return alpha
    return alpha.to_numpy()


def _new_model(model, *args, **kwargs):
    """
    A model of the same class as `model`, with other data

    Helper for `fit_elasticnet`. A `model` with a link that does not respect
    the domain of the family has given a DomainWarning when it was created,
    which is not repeated for the internal models.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainWarning)
        return model.__class__(*args, **kwargs)


def _gen_npfuncs(k, L1_wt, alpha, loglike_kwds, score_kwds, hess_kwds):
    """
    Negative penalized log-likelihood functions.

    Returns the negative penalized log-likelihood, its derivative, and
    its Hessian.  The penalty only includes the smooth (L2) term.

    All three functions have argument signature (x, model), where
    ``x`` is a point in the parameter space and ``model`` is an
    arbitrary statsmodels regression model.

    Parameters
    ----------
    k : int
        Index of the coefficient being optimized in the current
        coordinate descent step.
    L1_wt : scalar
        The fraction of the penalty given to the L1 penalty term.
    alpha : array_like
        The penalty weight for each coefficient.
    loglike_kwds : dict
        Keyword arguments for the log-likelihood function.
    score_kwds : dict
        Keyword arguments for the score function.
    hess_kwds : dict
        Keyword arguments for the Hessian function.

    Returns
    -------
    nploglike : callable
        The negative penalized log-likelihood function.
    npscore : callable
        The derivative of `nploglike`.
    nphess : callable
        The Hessian of `nploglike`.
    """

    def nploglike(params, model):
        nobs = _nobs(model)
        pen_llf = alpha[k] * (1 - L1_wt) * np.sum(params**2) / 2
        llf = model.loglike(np.r_[params], **loglike_kwds)
        return - llf / nobs + pen_llf

    def npscore(params, model):
        nobs = _nobs(model)
        pen_grad = alpha[k] * (1 - L1_wt) * params
        gr = -model.score(np.r_[params], **score_kwds)[0] / nobs
        return gr + pen_grad

    def nphess(params, model):
        nobs = _nobs(model)
        pen_hess = alpha[k] * (1 - L1_wt)
        h = -model.hessian(np.r_[params], **hess_kwds)[0, 0] / nobs + pen_hess
        return h

    return nploglike, npscore, nphess


def _coord_descent(model, alpha, L1_wt, start_params, maxiter, cnvrg_tol,
                   zero_tol, check_step, loglike_kwds, score_kwds,
                   hess_kwds):
    """
    Minimize the penalized negative log-likelihood using coordinate
    descent.

    Helper for `fit_elasticnet`; ``alpha`` must be a vector with one
    penalty weight per coefficient.  Returns the estimated parameters,
    the number of sweeps through the coordinates that were completed,
    and the convergence status.
    """
    k_exog = model.exog.shape[1]

    # Define starting params
    if start_params is None:
        params = np.zeros(k_exog)
    else:
        params = start_params.copy()

    btol = 1e-4
    params_zero = np.zeros(len(params), dtype=bool)

    init_args = model._get_init_kwds()
    # we do not need a copy of init_args b/c get_init_kwds provides new dict
    init_args["hasconst"] = False
    model_offset = init_args.pop("offset", None)
    if "exposure" in init_args and init_args["exposure"] is not None:
        if model_offset is None:
            model_offset = np.log(init_args.pop("exposure"))
        else:
            # not in place, the offset is the array of the model
            model_offset = model_offset + np.log(init_args.pop("exposure"))

    fgh_list = [
        _gen_npfuncs(k, L1_wt, alpha, loglike_kwds, score_kwds, hess_kwds)
        for k in range(k_exog)]

    converged = False

    for itr in range(maxiter):

        # Sweep through the parameters
        params_save = params.copy()
        full_sweep = not params_zero.any()
        # True if a step of this sweep would have left the domain of the model
        limited = False
        for k in range(k_exog):

            # Under the active set method, a parameter that becomes zero
            # is skipped until the other parameters converge.
            if params_zero[k]:
                continue

            # Set the offset to account for the variables that are
            # being held fixed in the current coordinate
            # optimization.
            params0 = params.copy()
            params0[k] = 0
            offset = np.dot(model.exog, params0)
            if model_offset is not None:
                offset += model_offset

            # Create a one-variable model for optimization.
            model_1var = _new_model(
                model, model.endog, model.exog[:, k], offset=offset,
                **init_args)

            # Do the one-dimensional optimization.
            func, grad, hess = fgh_list[k]
            params[k] = _opt_1d(
                func, grad, hess, model_1var, params[k], alpha[k]*L1_wt,
                tol=btol, check_step=check_step)
            limited |= getattr(model_1var, "_step_limited", False)

            # Update the active set
            if itr > 0 and np.abs(params[k]) < zero_tol:
                params_zero[k] = True
                params[k] = 0.

        # Check for convergence
        pchange = np.max(np.abs(params - params_save))
        if pchange < cnvrg_tol:
            if full_sweep:
                # If steps are shortened to stay in the domain, the estimates
                # are on its boundary, where coordinate descent can stop short
                # of the minimum
                converged = not limited
                break
            # The parameters that are zero were skipped, so the next sweep
            # goes through all parameters, and a parameter that does not
            # stay zero is in the active set again.
            params_zero[:] = False

    # Set approximate zero coefficients to be exactly zero
    params[np.abs(params) < zero_tol] = 0

    # Estimates outside of the domain, possible from start_params outside of
    # it, do not minimize the objective function
    in_domain = getattr(model, "_in_domain", None)
    if in_domain is not None and not in_domain(params):
        converged = False

    # itr is the zero-based index of the last sweep that was run;
    # itr + 1 is the number of sweeps completed.
    return params, itr + 1, converged


def _l1_slsqp(model, alpha, start_params, maxiter, loglike_kwds, score_kwds,
              trim_mode="auto", auto_trim_tol=0.01, size_trim_tol=1e-4,
              qc_tol=0.03, qc_verbose=False, acc=1e-10):
    """
    Minimize the L1 penalized negative log-likelihood using slsqp.

    Helper for `fit_elasticnet`; ``alpha`` must be a vector with one
    penalty weight per coefficient.  The non-smooth L1 problem is
    reformulated as a smooth constrained problem that is solved with
    slsqp (an interior point style method), in contrast to the
    coordinate descent algorithm of `_coord_descent`.  Returns the
    estimated parameters, the number of iterations, and the
    convergence status.
    """
    if np.min(alpha) < 0:
        raise ValueError("alpha must be non-negative")

    if start_params is None:
        start_params = np.zeros(model.exog.shape[1])

    nobs = _nobs(model)

    def f(params, *args):
        return -model.loglike(params, **loglike_kwds) / nobs

    def score(params, *args):
        return -model.score(params, **score_kwds) / nobs

    # The objective function is the average (per observation) penalized
    # negative log-likelihood, so alpha does not need to be rescaled.
    kwargs = {
        "alpha": alpha,
        "alpha_rescaled": alpha,
        "trim_mode": trim_mode,
        "size_trim_tol": size_trim_tol,
        "auto_trim_tol": auto_trim_tol,
        "qc_tol": qc_tol,
        "qc_verbose": qc_verbose,
        "acc": acc,
    }

    params, retvals = fit_l1_slsqp(
        f, score, start_params, args=(), kwargs=kwargs, maxiter=maxiter,
        full_output=1)

    return params, retvals["iterations"], retvals["converged"]


def fit_elasticnet(model, method="coord_descent", maxiter=100,
                   alpha=0., L1_wt=1., start_params=None, cnvrg_tol=1e-7,
                   zero_tol=1e-8, refit=False, check_step=True,
                   loglike_kwds=None, score_kwds=None, hess_kwds=None,
                   trim_mode="auto", auto_trim_tol=0.01, size_trim_tol=1e-4,
                   qc_tol=0.03, qc_verbose=False, acc=1e-10):
    """
    Return an elastic net regularized fit to a regression model.

    Parameters
    ----------
    model : model object
        A statsmodels object implementing ``loglike``, ``score``, and
        ``hessian``.
    method : {'coord_descent', 'elastic_net', 'l1_slsqp'}, optional
        The algorithm used to fit the model.  'coord_descent' and
        'elastic_net' are synonyms and use coordinate descent, which
        supports the full elastic net penalty.  'l1_slsqp' solves a
        smooth constrained reformulation of the L1 problem with slsqp,
        an interior point style method, and only supports the lasso
        penalty (``L1_wt`` must be 1).
    maxiter : int, optional
        The maximum number of iteration cycles (an iteration cycle
        involves running coordinate descent on all variables).
    alpha : float or array_like, optional
        The penalty weight.  If a scalar, the same penalty weight
        applies to all variables in the model.  If a vector, it
        must have the same length as `params`, and contains a
        penalty weight for each coefficient.  The index of a Series is
        matched to the parameter names, see :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0

           For coordinate descent, a Series whose labels are not integers
           is matched to the parameter names, and a Series with one value
           is the weight of every parameter. Before, both raised an
           exception.

        .. versionchanged:: 0.16.0

           An array with one value is the weight of every parameter, as a
           scalar is. Before, it raised an IndexError with coordinate
           descent.
    L1_wt : float, optional
        The fraction of the penalty given to the L1 penalty term.
        Must be between 0 and 1 (inclusive).  If 0, the fit is
        a ridge fit, if 1 it is a lasso fit.
    start_params : array_like, optional
        Starting values for `params`, one for each column of ``exog``.

        .. versionchanged:: 0.16.0

           A list or tuple is accepted, and integer values are converted to
           float. Before, a list or tuple raised, and integer starting values
           truncated the estimates of the coordinate descent to integers.

        .. deprecated:: 0.16.0

           An array with shape (1, k_exog) with method "l1_slsqp" is
           deprecated and will raise in 0.18.
    cnvrg_tol : float, optional
        If `params` changes by less than this amount (in sup-norm)
        in one iteration cycle, the algorithm terminates with
        convergence.
    zero_tol : float, optional
        Any estimated coefficient smaller than this value is
        replaced with zero.
    refit : bool, optional
        If True, the model is refit using only the variables that have
        non-zero coefficients in the regularized fit.  The refitted
        model is not regularized.

        .. versionchanged:: 0.16.0

           If the model's ``fit`` returns a results wrapper, the refit
           results are wrapped in the same class, so that they use the
           names of pandas data. Before, they were not wrapped.
    check_step : bool, optional
        If True, confirm that the first step is an improvement and search
        further if it is not.
    loglike_kwds : dict, optional
        Keyword arguments for the log-likelihood function.
    score_kwds : dict, optional
        Keyword arguments for the score function.
    hess_kwds : dict, optional
        Keyword arguments for the Hessian function.
    trim_mode : {'auto', 'size', 'off'}, optional
        (for method='l1_slsqp')
        If not 'off', trim (set to zero) parameters that would have
        been zero if the solver reached the theoretical minimum.  If
        'auto', trim params using the theoretical optimality
        conditions.  If 'size', trim params if they have very small
        absolute value.
    auto_trim_tol : float, optional
        (for method='l1_slsqp')
        Tolerance used when trim_mode is 'auto'.
    size_trim_tol : float, optional
        (for method='l1_slsqp')
        Tolerance used when trim_mode is 'size'.
    qc_tol : float, optional
        (for method='l1_slsqp')
        Print warning and do not allow auto trim when the optimality
        conditions are violated by this much.
    qc_verbose : bool, optional
        (for method='l1_slsqp')
        If True, print out a full QC report upon failure.
    acc : float, optional
        (for method='l1_slsqp')
        Requested accuracy for slsqp.

    Returns
    -------
    RegularizedResultsWrapper or Results
        If `refit` is False, the penalized estimates in a wrapped
        RegularizedResults instance. If `refit` is True, an instance of the
        results class of the model's fit with the estimates and covariance
        of the refit, and zeros for the coefficients that are not selected.

    Notes
    -----
    The ``elastic net`` penalty is a combination of L1 and L2
    penalties.

    The function that is minimized is:

    -loglike/n + alpha*((1-L1_wt)*|params|_2^2/2 + L1_wt*|params|_1)

    where |*|_1 and |*|_2 are the L1 and L2 norms, and ``n`` is the number of
    observations, ``model.nobs``. If the model has a ``wnobs`` attribute,
    which is the sum of the ``freq_weights`` for GLM, ``n`` is ``model.wnobs``.
    The ``var_weights`` of GLM are not part of ``n``.

    Every element of ``params`` is penalized, including the coefficient of
    the constant, and the columns of ``exog`` are used as they are. Elastic
    net fits often leave the intercept unpenalized and standardize the
    columns. A vector ``alpha`` gives the estimates of such a fit, with the
    same penalty weight ``alpha`` and share ``L1_wt`` of the L1 penalty:

    * To leave the constant unpenalized, give it the penalty weight 0. If the
      constant is the first of the ``k`` columns of ``exog``, use
      ``alpha * np.r_[0.0, np.ones(k - 1)]``.
    * To standardize the columns, let ``sd`` be the standard deviations of
      the columns other than the constant, with the divisor ``n`` (and the
      ``freq_weights`` as weights, if the model has them). Use the weights
      ``alpha * np.r_[0.0, sd]`` for the lasso (``L1_wt=1``). For other
      values of ``L1_wt``, divide the columns of
      ``exog`` by ``sd``, fit with the weights
      ``alpha * np.r_[0.0, np.ones(k - 1)]`` and divide the estimated
      coefficients other than the constant by ``sd``. For the ridge penalty
      (``L1_wt=0``) the weights ``alpha * np.r_[0.0, sd**2]`` are the same fit
      as the standardized columns.

    The estimates agree with those of such a fit up to the convergence
    tolerances of the two algorithms. Fits of the Gaussian family that also
    standardize the response, fitting ``endog / sd_y`` with the penalty
    weight ``alpha / sd_y`` and multiplying the coefficients by ``sd_y``,
    where ``sd_y`` is the standard deviation of ``endog`` computed as ``sd``
    above, divide the weight of the L2 penalty, ``(1 - L1_wt) * alpha``, by
    ``sd_y`` and leave that of the L1 penalty unchanged.

    When ``method`` is 'coord_descent', the computational approach
    used is to obtain a quadratic approximation to the smooth part of
    the target function:

    -loglike/n + alpha*(1-L1_wt)*|params|_2^2/2

    then repeatedly optimize the L1 penalized version of this function
    along coordinate axes. A coefficient that becomes zero is skipped until
    the other coefficients converge, and the fit converges only in a sweep
    through all coefficients.

    .. versionchanged:: 0.16.0

       A coefficient that became zero is updated again once the other
       coefficients converge. Before, it stayed zero, and the fit could
       stop, with ``converged`` true and no warning, at estimates that do
       not minimize the objective function, for example with an unpenalized
       constant and regressors whose mean is not zero.

    .. versionchanged:: 0.16.0

       A model with both an offset and an exposure, such as a Poisson GLM,
       is no longer changed by the fit. Before, the log of the exposure was
       added to the offset of the model, so that later fits and predictions
       used the wrong offset, or the fit raised a ValueError if the offset
       was read-only.

    .. versionchanged:: 0.16.0

       The line search that coordinate descent uses when the quadratic
       approximation does not decrease the objective function includes the
       L1 penalty. Before, it did not, and a fit, for example one of a
       Poisson GLM with ``start_params`` from an unpenalized fit, could stop
       at unpenalized estimates of some coefficients with ``converged`` true.

    When ``method`` is 'l1_slsqp', the L1 penalized problem (L1_wt
    must be 1) is reformulated as a smooth constrained problem in
    twice as many variables that is solved with slsqp.
    """

    k_exog = model.exog.shape[1]
    if (
        method == "l1_slsqp"
        and k_exog > 1
        and start_params is not None
        and np.shape(start_params) == (1, k_exog)
    ):
        warnings.warn(
            "start_params with shape (1, k_exog) is deprecated and will raise a "
            "ValueError in statsmodels 0.18. It is used as a 1-d array. Pass a "
            "1-d array.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        start_params = np.ravel(start_params)
    start_params = array_like(
        start_params, "start_params", optional=True, ndim=1, shape=(k_exog,)
    )

    loglike_kwds = {} if loglike_kwds is None else loglike_kwds
    score_kwds = {} if score_kwds is None else score_kwds
    hess_kwds = {} if hess_kwds is None else hess_kwds

    method = string_like(
        method,
        "method",
        options=("coord_descent", "elastic_net", "l1_slsqp"),
        lower=False,
    )
    coord_descent = method in ("coord_descent", "elastic_net")
    alpha = _match_alpha(
        alpha,
        model.exog_names,
        f"{type(model).__name__}.fit_regularized",
        lookup=coord_descent,
    )
    if (
        not np.isscalar(alpha)
        and not isinstance(alpha, pd.Series)
        and np.size(alpha) == 1
        and k_exog != 1
    ):
        # an array with one value is the weight of every parameter, as a
        # scalar and a Series with one value are
        alpha = np.asarray(alpha).ravel()[0]
    if np.isscalar(alpha):
        alpha = alpha * np.ones(k_exog)

    if coord_descent:
        params, itr, converged = _coord_descent(
            model, alpha, L1_wt, start_params, maxiter, cnvrg_tol,
            zero_tol, check_step, loglike_kwds, score_kwds, hess_kwds)
    else:  # method == "l1_slsqp"
        if L1_wt != 1.:
            raise ValueError("L1_wt must be 1 when method is 'l1_slsqp'")
        params, itr, converged = _l1_slsqp(
            model, alpha, start_params, maxiter, loglike_kwds, score_kwds,
            trim_mode=trim_mode, auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol, qc_tol=qc_tol,
            qc_verbose=qc_verbose, acc=acc)

    if not refit:
        results = RegularizedResults(model, params)
        results.converged = converged
        return RegularizedResultsWrapper(results)

    # Fit the reduced model to get standard errors and other
    # post-estimation results.
    ii = np.flatnonzero(params)
    cov = np.zeros((k_exog, k_exog))
    init_args = {k: getattr(model, k, None) for k in model._init_keys}
    if len(ii) > 0:
        model1 = _new_model(
            model, model.endog, model.exog[:, ii], **init_args)
        rslt = model1.fit()
        params[ii] = rslt.params
        cov[np.ix_(ii, ii)] = rslt.normalized_cov_params
    else:
        # Hack: no variables were selected but we need to run fit in
        # order to get the correct results class.  So just fit a model
        # with one variable.
        model1 = _new_model(
            model, model.endog, model.exog[:, 0], **init_args)
        rslt = model1.fit(maxiter=0)

    # fit may return a results or a results wrapper; the refit results
    # get the same wrapper, which uses the names of the model's data
    wrapper = None
    if issubclass(rslt.__class__, wrap.ResultsWrapper):
        wrapper = rslt.__class__
        klass = rslt._results.__class__
    else:
        klass = rslt.__class__

    # Not all models have a scale
    if hasattr(rslt, "scale"):
        scale = rslt.scale
    else:
        scale = 1.

    # The degrees of freedom should reflect the number of parameters
    # in the refit model, not including the zeros that are displayed
    # to indicate which variables were dropped.  See issue #1723 for
    # discussion about setting df parameters in model and results
    # classes.
    p, q = model.df_model, model.df_resid
    model.df_model = len(ii)
    model.df_resid = model.nobs - model.df_model

    # Assuming a standard signature for creating results classes.
    refit = klass(model, params, cov, scale=scale)
    refit.regularized = True
    refit.converged = converged
    refit.method = method
    refit.fit_history = {"iteration": itr}

    # Restore df in model class, see issue #1723 for discussion.
    model.df_model, model.df_resid = p, q

    if wrapper is not None:
        refit = wrapper(refit)
    return refit


def _backtrack(func, model, x, grad, step, L1_wt):
    """
    Move from x in the direction in which the penalized function decreases

    Helper for `_opt_1d` with a `func` that is infinite outside the domain of
    the model. The step is halved until the penalized function is smaller
    than at `x`. Returns `x` if there is no such step.
    """
    if x != 0:
        slope = grad + L1_wt * np.sign(x)
    else:
        slope = np.sign(grad) * max(np.abs(grad) - L1_wt, 0)
    if slope == 0:
        return x
    f = func(x, model) + L1_wt * np.abs(x)
    h = -np.sign(slope) * step
    for _ in range(60):
        if func(x + h, model) + L1_wt * np.abs(x + h) < f:
            return x + h
        h /= 2
    return x


def _opt_1d(func, grad, hess, model, start, L1_wt, tol,
            check_step=True):
    """
    One-dimensional helper for elastic net.

    Parameters
    ----------
    func : callable
        A smooth function of a single variable to be optimized
        with L1 penalty.
    grad : callable
        The gradient of `func`.
    hess : callable
        The Hessian of `func`.
    model : statsmodels model
        The model being fit.
    start : float
        A starting value for the function argument
    L1_wt : float
        The weight for the L1 penalty function.  Must be non-negative.
    tol : float
        A convergence threshold.  Must be non-negative.
    check_step : bool, optional
        If True, check that the first step is an improvement and
        use bisection if it is not.  If False, return after the
        first step regardless.

    Notes
    -----
    ``func``, ``grad``, and ``hess`` have argument signature (x,
    model), where ``x`` is a point in the parameter space and
    ``model`` is the model being fit.

    If the log-likelihood for the model is exactly quadratic, the
    global minimum is returned in one step.  Otherwise numerical
    bisection is used.

    Returns
    -------
    float
        The argmin of the objective function.
    """

    # Overview:
    # We want to minimize L(x) + L1_wt*abs(x), where L() is a smooth
    # loss function that includes the log-likelihood and L2 penalty.
    # This is a 1-dimensional optimization.  If L(x) is exactly
    # quadratic we can solve for the argmin exactly.  Otherwise we
    # approximate L(x) with a quadratic function Q(x) and try to use
    # the minimizer of Q(x) + L1_wt*abs(x).  But if this yields an
    # uphill step for the actual target function L(x) + L1_wt*abs(x),
    # then we fall back to a expensive line search.  The line search
    # is never needed for OLS.
    #
    # A model with a restricted domain, such as a GLM with the inverse power
    # link, has the attribute ``_restricted_domain``. Its loss is taken to be
    # infinite outside of the domain, and the steps do not leave it.

    x = start
    restricted = getattr(model, "_restricted_domain", False)
    restricted = restricted and model._in_domain(np.r_[x])
    if restricted:
        loss = func

        def func(z, model):
            return loss(z, model) if model._in_domain(np.r_[z]) else np.inf

    f = func(x, model)
    b = grad(x, model)
    c = hess(x, model)
    d = b - c*x

    # The optimum is achieved by hard thresholding to zero
    if L1_wt > np.abs(d):
        if restricted and func(0., model) == np.inf:
            model._step_limited = True
            return _backtrack(func, model, x, b, np.abs(x), L1_wt)
        return 0.

    # x + h is the minimizer of the Q(x) + L1_wt*abs(x)
    if d >= 0:
        h = (L1_wt - b) / c
    elif d < 0:
        h = -(L1_wt + b) / c
    else:
        return np.nan

    if restricted and func(x + h, model) == np.inf:
        model._step_limited = True
        return _backtrack(func, model, x, b, np.abs(h), L1_wt)

    # If the new point is not uphill for the target function, take it
    # and return.  This check is a bit expensive and un-necessary for
    # OLS
    if not check_step:
        return x + h
    f1 = func(x + h, model) + L1_wt*np.abs(x + h)
    if f1 <= f + L1_wt*np.abs(x) + 1e-10:
        return x + h

    # Fallback for models where the loss is not quadratic
    brack = (x-1, x+1)
    if restricted and np.inf in [func(z, model) for z in brack]:
        return _backtrack(func, model, x, b, np.abs(h), L1_wt)

    def penalized(z, model):
        return func(z, model) + L1_wt * np.abs(z)

    from scipy.optimize import brent
    x_opt = brent(penalized, args=(model,), brack=brack, tol=tol)
    return x_opt


class RegularizedResults(Results):
    """
    Results for models estimated using regularization

    Parameters
    ----------
    model : Model
        The model instance used to estimate the parameters.
    params : ndarray
        The estimated (regularized) parameters.
    """
    def __init__(self, model, params):
        super().__init__(model, params)

    @cache_readonly
    def fittedvalues(self):
        """The predicted values from the model at the estimated parameters"""
        return self.model.predict(self.params)

    def summary(self, yname=None, xname=None, title=None):
        """
        Summary of the regularized estimates

        The summary has the coefficients without standard errors, test
        statistics or confidence intervals, which are not computed for the
        estimates of a regularized fit.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        yname : str, optional
            Name of the endogenous variable. The default is the name in the
            model.
        xname : list of str, optional
            Names of the parameters, one for each. The default is the names in
            the model.
        title : str, optional
            Title of the summary. The default has the name of the model.

        Returns
        -------
        Summary
            A table with the dependent variable, the model, the number of
            observations, whether the fit converged and the number of nonzero
            coefficients, a table of the coefficients, and a note. The row
            "Converged" is left out if the fit does not record it, as for
            ridge regression and the square root lasso.

        Raises
        ------
        ValueError
            If `xname` does not have one name for each parameter.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> data = sm.datasets.stackloss.load_pandas().data
        >>> data = (data - data.mean()) / data.std()
        >>> exog = data[["AIRFLOW", "WATERTEMP", "ACIDCONC"]]
        >>> model = sm.OLS(data["STACKLOSS"], exog)
        >>> results = model.fit_regularized(alpha=0.1, L1_wt=1)
        >>> print(results.summary())
                                   OLS Regularized Results
        ==============================================================================
        Dep. Variable:              STACKLOSS   Converged:                        True
        Model:                            OLS   No. Nonzero Coef.:                   2
        No. Observations:                  21
        =====================
                         coef
        ---------------------
        AIRFLOW        0.5460
        WATERTEMP      0.3436
        ACIDCONC            0
        =====================
        <BLANKLINE>
        Standard errors, tests and confidence intervals are not computed for the
        estimates of fit_regularized, since the usual formulas ignore the bias
        from the penalty and the selection of variables.
        """
        from statsmodels.iolib.summary import Summary, d_or_f, forg
        from statsmodels.iolib.table import SimpleTable
        from statsmodels.iolib.tableformatting import fmt_params

        title = string_like(title, "title", optional=True, lower=False)
        yname = string_like(yname, "yname", optional=True, lower=False)
        model = self.model
        params = np.ravel(self.params)
        if title is None:
            title = f"{type(model).__name__} Regularized Results"
        if xname is None:
            xname = model.exog_names
            # distributed estimation has a placeholder model without data,
            # with one name and one observation
            if len(xname) != len(params):
                xname = [f"var_{i}" for i in range(len(params))]
        elif len(xname) != len(params):
            raise ValueError("xname must have one name for each parameter")

        top_left = [("Dep. Variable:", None), ("Model:", None)]
        if model.nobs > 1:
            top_left.append(("No. Observations:", [d_or_f(model.nobs)]))
        top_right = [("No. Nonzero Coef.:", [str(np.count_nonzero(params))])]
        # ridge and square root lasso do not record convergence
        converged = getattr(self, "converged", None)
        if converged is not None:
            top_right.insert(0, ("Converged:", [str(converged)]))

        smry = Summary()
        smry.add_table_2cols(
            self, title=title, gleft=top_left, gright=top_right, yname=yname
        )
        smry.tables.append(
            SimpleTable(
                [[forg(value, prec=4)] for value in params],
                ["coef"],
                list(xname),
                txt_fmt=fmt_params,
            )
        )
        note = [
            "Standard errors, tests and confidence intervals are not computed for the",
            "estimates of fit_regularized, since the usual formulas ignore the bias",
            "from the penalty and the selection of variables.",
        ]
        smry.add_extra_txt(note)
        return smry


class RegularizedResultsWrapper(wrap.ResultsWrapper):
    _attrs = {
        "params": "columns",
        "resid": "rows",
        "fittedvalues": "rows",
    }
    _wrap_attrs = _attrs


wrap.populate_wrapper(RegularizedResultsWrapper, RegularizedResults)
