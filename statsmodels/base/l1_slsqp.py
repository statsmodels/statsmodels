"""
Holds files for l1 regularization of LikelihoodModel, using
scipy.optimize.slsqp
"""
import numpy as np
from scipy.optimize import fmin_slsqp

from statsmodels.base import l1_solvers_common


def fit_l1_slsqp(
        f, score, start_params, args, kwargs, disp=False, maxiter=1000,
        callback=None, retall=False, full_output=False, hess=None):
    """
    Solve the l1 regularized problem using scipy.optimize.fmin_slsqp().

    Specifically:  We convert the convex but non-smooth problem

    .. math:: \\min_\\beta f(\\beta) + \\sum_k\\alpha_k |\\beta_k|

    via the transformation to the smooth, convex, constrained problem in twice
    as many variables (adding the "added variables" :math:`u_k`)

    .. math:: \\min_{\\beta,u} f(\\beta) + \\sum_k\\alpha_k u_k,

    subject to

    .. math:: -u_k \\leq \\beta_k \\leq u_k.

    Parameters
    ----------
    f : callable
        Objective function to be minimized, as in LikelihoodModel.fit.
    score : callable
        Gradient of the unregularized objective function.
    start_params : array_like
        Starting values for the parameters.
    args : tuple
        Extra positional arguments to be passed to `f` and `score`.
    kwargs : dict
        All the usual parameters from LikelihoodModel.fit, plus:

        alpha_rescaled : non-negative scalar or array_like (same size as parameters)
            The weight multiplying the l1 penalty term, divided by the
            number of observations as the objective `f` is.
        trim_mode : 'auto', 'size', or 'off'
            If not 'off', trim (set to zero) parameters that would have
            been zero if the solver reached the theoretical minimum.
            If 'auto', trim params using the Theory above.
            If 'size', trim params if they have very small absolute value.
        size_trim_tol : float
            Threshold below which a parameter is trimmed. Used when
            trim_mode == 'size'.
        auto_trim_tol : float
            Threshold used to decide whether the theoretical condition (ii)
            above holds closely enough to trim a parameter. Used when
            trim_mode == 'auto'.
        qc_tol : float
            Print warning and do not allow auto trim when (ii) in "Theory"
            (above) is violated by this much.
        qc_verbose : bool
            If true, the warning issued upon failure of the QC check
            includes a full QC report.
        acc : float, optional
            Requested accuracy as used by slsqp. Default is 1e-10.
        lower : array_like, optional
            Lower bounds of the parameters, -inf if a parameter has none.
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to print the iterations of slsqp, also if `disp` is
        False. The solutions at each iteration are not returned.
    full_output : bool, optional
        Set to True to also return auxiliary output from the solver.
    hess : callable, optional
        Unused; the Hessian is not required by slsqp.

    Returns
    -------
    params : ndarray
        The trimmed, regularized parameter estimates.
    retvals : dict
        Only returned if `full_output` is True. Contains convergence and
        other diagnostic information from the optimizer.
    """
    start_params = np.array(start_params).ravel("F")

    # Extract values
    # k_params is total number of covariates,
    # possibly including a leading constant.
    k_params = len(start_params)
    # The start point
    x0 = np.append(start_params, np.fabs(start_params))
    # alpha is the regularization parameter
    alpha = np.array(kwargs["alpha_rescaled"]).ravel("F")
    # Make sure it's a vector
    alpha = alpha * np.ones(k_params)
    assert alpha.min() >= 0
    # Convert display parameters to scipy.optimize form
    disp_slsqp = _get_disp_slsqp(disp, retall)
    # Set/retrieve the desired accuracy
    acc = kwargs.setdefault("acc", 1e-10)

    # Wrap up for use in fmin_slsqp

    def func(x_full):
        return _objective_func(f, x_full, k_params, alpha, *args)

    def f_ieqcons_wrap(x_full):
        return _f_ieqcons(x_full, k_params)

    def fprime_wrap(x_full):
        return _fprime(score, x_full, k_params, alpha)

    def fprime_ieqcons_wrap(x_full):
        return _fprime_ieqcons(x_full, k_params)

    # The added variables have no bounds
    lower = kwargs.get("lower")
    bounds = ()
    if lower is not None:
        lower = np.append(lower, np.full(k_params, -np.inf))
        bounds = [(low, np.inf) for low in lower]

    callback = _no_callback if callback is None else callback

    def _callback(x_full):
        # The second half holds auxiliary variables, not model parameters.
        callback(x_full[:k_params])

    # Call the solver
    results = fmin_slsqp(
        func, x0, f_ieqcons=f_ieqcons_wrap, fprime=fprime_wrap, acc=acc,
        iter=maxiter, disp=disp_slsqp, full_output=full_output,
        fprime_ieqcons=fprime_ieqcons_wrap, callback=_callback, bounds=bounds)
    params = np.asarray(results[0][:k_params])
    if lower is not None:
        # slsqp can stop within rounding error of a bound
        lower = lower[:k_params]
        params = np.where(params <= lower + 1e-10, lower, params)

    # Post-process
    def qc_score(params):
        fprime = score(params)
        if lower is None:
            return fprime
        # At a lower bound, a derivative of any size that points out of the
        # parameter space is optimal
        return np.where((params == lower) & (fprime > 0), 0, fprime)

    # QC
    qc_tol = kwargs["qc_tol"]
    qc_verbose = kwargs["qc_verbose"]
    passed = l1_solvers_common.qc_results(
        params, alpha, qc_score, qc_tol, qc_verbose)
    # Possibly trim
    trim_mode = kwargs["trim_mode"]
    size_trim_tol = kwargs["size_trim_tol"]
    auto_trim_tol = kwargs["auto_trim_tol"]
    params, trimmed = l1_solvers_common.do_trim_params(
        params, k_params, alpha, qc_score, passed, trim_mode, size_trim_tol,
        auto_trim_tol)

    # Pack up return values for statsmodels optimizers
    # TODO These retvals are returned as mle_retvals...but the fit was not ML.
    # This could be confusing someday.
    if full_output:
        x_full, fx, its, imode, smode = results
        fopt = func(np.asarray(x_full))
        converged = (imode == 0)
        warnflag = str(imode) + " " + smode
        iterations = its
        gopt = float("nan")     # Objective is non-differentiable
        hopt = float("nan")
        retvals = {
            "fopt": fopt, "converged": converged, "iterations": iterations,
            "gopt": gopt, "hopt": hopt, "trimmed": trimmed,
            "warnflag": warnflag}
        if lower is not None:
            retvals["at_bound"] = params == lower

    # Return
    if full_output:
        return params, retvals
    else:
        return params


def _no_callback(xk):
    """The callback used when none is given"""


def _get_disp_slsqp(disp, retall):
    if disp or retall:
        if disp:
            disp_slsqp = 1
        if retall:
            disp_slsqp = 2
    else:
        disp_slsqp = 0
    return disp_slsqp


def _objective_func(f, x_full, k_params, alpha, *args):
    """The regularized objective function"""
    x_params = x_full[:k_params]
    x_added = x_full[k_params:]
    # Return
    return f(x_params, *args) + (alpha * x_added).sum()


def _fprime(score, x_full, k_params, alpha):
    """The regularized derivative"""
    x_params = x_full[:k_params]
    # The derivative just appends a vector of constants
    return np.append(score(x_params), alpha)


def _f_ieqcons(x_full, k_params):
    """The inequality constraints"""
    x_params = x_full[:k_params]
    x_added = x_full[k_params:]
    # All entries in this vector must be \geq 0 in a feasible solution
    return np.append(x_params + x_added, x_added - x_params)


def _fprime_ieqcons(x_full, k_params):
    """Derivative of the inequality constraints"""
    eye = np.eye(k_params)
    A = np.concatenate((eye, eye), axis=1)
    B = np.concatenate((-eye, eye), axis=1)
    C = np.concatenate((A, B), axis=0)
    # Return
    return C
