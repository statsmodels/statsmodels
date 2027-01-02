"""
Functions that are general enough to use for any model fitting. The idea is
to untie these from LikelihoodModel so that they may be re-used generally
"""

from __future__ import annotations

from statsmodels.compat.scipy import BASINHOPPING_RNG, SP_LT_115, SP_LT_118

import contextlib
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
from scipy import optimize

from statsmodels.nonparametric._kernel_base import initialize_generator
from statsmodels.tools._validation import bool_like, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

if TYPE_CHECKING:
    from collections.abc import Sequence

# Why an optimizer stopped, kept as "message" in the optimizer output. The
# fmin_* functions of scipy.optimize return only the warnflag, so these are
# the messages SciPy gives for each warnflag in scipy.optimize.minimize.
_SUCCESS = "Optimization terminated successfully."
_MAXFEV = "Maximum number of function evaluations has been exceeded."
_MAXITER = "Maximum number of iterations has been exceeded."
_PR_LOSS = "Desired error not necessarily achieved due to precision loss."
_NAN = "NaN result encountered."
_STOP_MESSAGES = {
    "nm": {0: _SUCCESS, 1: _MAXFEV, 2: _MAXITER},
    "bfgs": {0: _SUCCESS, 1: _MAXITER, 2: _PR_LOSS, 3: _NAN},
    "cg": {0: _SUCCESS, 1: _MAXITER, 2: _PR_LOSS, 3: _NAN},
    "ncg": {
        0: _SUCCESS,
        1: _MAXITER,
        2: _PR_LOSS,
        3: "NaN result encountered, or the conjugate gradient iterations did "
        "not converge because the Hessian is not positive definite.",
    },
    "powell": {
        0: _SUCCESS,
        1: _MAXFEV,
        2: _MAXITER,
        3: _NAN,
        4: "The result is outside of the provided bounds.",
    },
}


def _stop_message(method, warnflag):
    """The reason why the solver `method` stopped with `warnflag`"""
    default = f"Stopped with warnflag {warnflag}."
    return _STOP_MESSAGES[method].get(int(warnflag), default)


def check_kwargs(kwargs: dict[str, Any], allowed: Sequence[str], method: str):
    extra = set(kwargs.keys()).difference(list(allowed))
    if extra:
        raise TypeError(
            "Keyword arguments have been passed to the optimizer that have "
            "no effect. The list of allowed keyword arguments for method "
            f"{method} is: {', '.join(allowed)}. The list of unsupported "
            f"keyword arguments passed include: {', '.join(sorted(extra))}."
        )


class Optimizer:
    def _fit(
        self,
        objective,
        gradient,
        start_params,
        fargs,
        kwargs,
        hessian=None,
        method="newton",
        maxiter=100,
        full_output=True,
        disp=True,
        callback=None,
        retall=False,
    ):
        """
        Fit function for any model with an objective function

        Parameters
        ----------
        objective : callable
            Objective function to be minimized.
        gradient : callable
            The gradient of the objective function.
        start_params : array_like
            Initial guess of the solution for the loglikelihood maximization.
        fargs : tuple
            Extra arguments passed to the objective function, i.e.
            objective(x,*args)
        kwargs : dict[str, Any]
            Extra keyword arguments passed to the objective function, i.e.
            objective(x,**kwargs)
        hessian : callable, optional
            Method for computing the Hessian matrix, if applicable.
        method : {'newton', 'nm', 'bfgs', 'lbfgs', 'powell', 'cg', 'ncg', \
'basinhopping', 'minimize'}, optional
            Method can be 'newton' for Newton-Raphson, 'nm' for Nelder-Mead,
            'bfgs' for Broyden-Fletcher-Goldfarb-Shanno, 'lbfgs' for
            limited-memory BFGS with optional box constraints, 'powell' for
            modified Powell's method, 'cg' for conjugate gradient, 'ncg' for
            Newton-conjugate gradient, 'basinhopping' for global basin-hopping
            solver, if available or a generic 'minimize' which is a wrapper for
            scipy.optimize.minimize. `method` determines which solver from
            scipy.optimize is used. The explicit arguments in `fit` are passed
            to the solver, with the exception of the basin-hopping solver. Each
            solver has several optional arguments that are not the same across
            solvers. See the notes section below (or scipy.optimize) for the
            available arguments and for the list of explicit arguments that the
            basin-hopping solver supports.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute. The output is dependent on the solver.
            See LikelihoodModelResults notes section for more information.
        disp : bool, optional
            Set to True to print convergence messages.
        callback : callable, optional
            Called after each iteration, as callback(xk), where xk is the
            current parameter vector.
        retall : bool, optional
            Set to True to return list of solutions at each iteration.
            Available in Results object's mle_retvals attribute.

        Returns
        -------
        xopt : ndarray
            The solution to the objective function
        retvals : dict or None
            If `full_output` is True then this is a dictionary which holds
            information returned from the solver used. If it is False, this is
            None.
        optim_settings : dict
            A dictionary that contains the parameters passed to the solver.

        Notes
        -----
        The 'basinhopping' solver ignores `maxiter`, `retall`, `full_output`
        explicit arguments.

        Optional arguments for the solvers (available in Results.mle_settings)::

            'newton'
                tol : float
                    Relative error in params acceptable for convergence.
                step_halving : {True, False, "finite"}
                    What is done with a Newton step that gives an objective
                    that is not finite or larger than the current one. True,
                    the default, halves such a step up to 30 times, "finite"
                    halves only a step with an objective that is not finite,
                    and False takes the full step. If no step is found, the
                    iteration stops at the last parameters, `warnflag` is 2
                    and `converged` is False.
            'nm' -- Nelder Mead
                xtol : float
                    Relative error in params acceptable for convergence
                ftol : float
                    Relative error in loglike(params) acceptable for
                    convergence
                maxfun : int
                    Maximum number of function evaluations to make.
            'bfgs'
                gtol : float
                    Stop when norm of gradient is less than gtol.
                norm : float
                    Order of norm (np.inf is max, -np.inf is min)
                epsilon
                    If fprime is approximated, use this value for the step
                    size. Only relevant if LikelihoodModel.score is None.
            'lbfgs'
                m : int
                    The maximum number of variable metric corrections used to
                    define the limited memory matrix. (The limited memory BFGS
                    method does not store the full hessian but uses this many
                    terms in an approximation to it.)
                pgtol : float
                    The iteration will stop when
                    ``max{|proj g_i | i = 1, ..., n} <= pgtol`` where pg_i is
                    the i-th component of the projected gradient.
                factr : float
                    The iteration stops when
                    ``(f^k - f^{k+1})/max{|f^k|,|f^{k+1}|,1} <= factr * eps``,
                    where eps is the machine precision, which is automatically
                    generated by the code. Typical values for factr are: 1e12
                    for low accuracy; 1e7 for moderate accuracy; 10.0 for
                    extremely high accuracy. See Notes for relationship to
                    ftol, which is exposed (instead of factr) by the
                    scipy.optimize.minimize interface to L-BFGS-B.
                maxfun : int
                    Maximum number of iterations.
                epsilon : float
                    Step size used when approx_grad is True, for numerically
                    calculating the gradient
                approx_grad : bool
                    Whether to approximate the gradient numerically (in which
                    case func returns only the function value).
            'cg'
                gtol : float
                    Stop when norm of gradient is less than gtol.
                norm : float
                    Order of norm (np.inf is max, -np.inf is min)
                epsilon : float
                    If fprime is approximated, use this value for the step
                    size. Can be scalar or vector.  Only relevant if
                    Likelihoodmodel.score is None.
            'ncg'
                fhess_p : callable f'(x,*args)
                    Function which computes the Hessian of f times an arbitrary
                    vector, p.  Should only be supplied if
                    LikelihoodModel.hessian is None.
                avextol : float
                    Stop when the average relative error in the minimizer
                    falls below this amount.
                epsilon : float or ndarray
                    If fhess is approximated, use this value for the step size.
                    Only relevant if Likelihoodmodel.hessian is None.
            'powell'
                xtol : float
                    Line-search error tolerance
                ftol : float
                    Relative error in loglike(params) for acceptable for
                    convergence.
                maxfun : int
                    Maximum number of function evaluations to make.
                start_direc : ndarray
                    Initial direction set.
            'basinhopping'
                niter : int
                    The number of basin hopping iterations.
                niter_success : int
                    Stop the run if the global minimum candidate remains the
                    same for this number of iterations.
                T : float
                    The "temperature" parameter for the accept or reject
                    criterion. Higher "temperatures" mean that larger jumps
                    in function value will be accepted. For best results
                    `T` should be comparable to the separation (in function
                    value) between local minima.
                stepsize : float
                    Initial step size for use in the random displacement.
                interval : int
                    The interval for how often to update the `stepsize`.
                rng : int, numpy.random.Generator or numpy.random.RandomState
                    The random number generator of the random displacements,
                    or an integer that seeds a ``Generator``. If neither `rng`
                    nor `seed` is given, the global ``RandomState`` of NumPy
                    is used. `rng` was ignored before 0.16.0.
                seed : int, numpy.random.Generator or numpy.random.RandomState
                    The same as `rng`, except that an integer seeds a
                    ``RandomState``. Only one of `rng` and `seed` can be given.
                minimizer : dict
                    Extra keyword arguments to be passed to the minimizer
                    `scipy.optimize.minimize()`, for example 'method' - the
                    minimization method (e.g., 'L-BFGS-B'), or 'tol' - the
                    tolerance for termination. Other arguments are mapped from
                    explicit argument of `fit`:
                    - `args` <- `fargs`
                    - `jac` <- `score`
                    - `hess` <- `hess`
            'minimize'
                min_method : str, optional
                    Name of minimization method to use.
                    Any method specific arguments can be passed directly.
                    For a list of methods and their arguments, see
                    documentation of `scipy.optimize.minimize`.
                    If no method is specified, then BFGS is used.
        """
        # TODO: generalize the regularization stuff
        # Extract kwargs specific to fit_regularized calling fit
        extra_fit_funcs = kwargs.get("extra_fit_funcs", {})

        methods = [
            "newton",
            "nm",
            "bfgs",
            "lbfgs",
            "powell",
            "cg",
            "ncg",
            "basinhopping",
            "minimize",
        ]
        methods += extra_fit_funcs.keys()
        method = string_like(method, "method", options=methods)

        fit_funcs = {
            "newton": _fit_newton,
            "nm": _fit_nm,  # Nelder-Mead
            "bfgs": _fit_bfgs,
            "lbfgs": _fit_lbfgs,
            "cg": _fit_cg,
            "ncg": _fit_ncg,
            "powell": _fit_powell,
            "basinhopping": _fit_basinhopping,
            "minimize": _fit_minimize,  # wrapper for scipy.optimize.minimize
        }

        # NOTE: fit_regularized checks the methods for these but it should be
        #      moved up probably
        if extra_fit_funcs:
            fit_funcs.update(extra_fit_funcs)

        func = fit_funcs[method]
        xopt, retvals = func(
            objective,
            gradient,
            start_params,
            fargs,
            kwargs,
            disp=disp,
            maxiter=maxiter,
            callback=callback,
            retall=retall,
            full_output=full_output,
            hess=hessian,
        )

        optim_settings = {
            "optimizer": method,
            "start_params": start_params,
            "maxiter": maxiter,
            "full_output": full_output,
            "disp": disp,
            "fargs": fargs,
            "callback": callback,
            "retall": retall,
            "extra_fit_funcs": extra_fit_funcs,
        }
        optim_settings.update(kwargs)
        # set as attributes or return?
        return xopt, retvals, optim_settings


#
# Helper functions to fit


def _fit_minimize(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using scipy minimize, where kwarg `min_method` defines the algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    kwargs.setdefault("min_method", "BFGS")

    # prepare options dict for minimize
    filter_opts = [
        "extra_fit_funcs",
        "niter",
        "min_method",
        "tol",
        "bounds",
        "constraints",
    ]
    options = {k: v for k, v in kwargs.items() if k not in filter_opts}
    options["disp"] = disp
    options["maxiter"] = maxiter

    # Use Hessian/Jacobian only if they're required by the method
    no_hess = [
        "Nelder-Mead",
        "Powell",
        "CG",
        "BFGS",
        "L-BFGS-B",
        "TNC",
        "COBYLA",
        "SLSQP",
    ]
    no_jac = ["Nelder-Mead", "Powell", "COBYLA"]
    if kwargs["min_method"] in no_hess:
        hess = None
    if kwargs["min_method"] in no_jac:
        score = None

    # Use bounds/constraints only if they're allowed by the method
    has_bounds = ["L-BFGS-B", "Nelder-Mead", "Powell", "TNC", "SLSQP", "trust-constr"]
    has_constraints = ["COBYLA", "SLSQP", "trust-constr"]

    if "bounds" in kwargs.keys() and kwargs["min_method"] in has_bounds:
        bounds = kwargs["bounds"]
    else:
        bounds = None

    if "constraints" in kwargs.keys() and kwargs["min_method"] in has_constraints:
        constraints = kwargs["constraints"]
    else:
        constraints = ()

    if retall:
        # minimize does not return the iterations, collect them with the
        # callback, starting at start_params as with the other solvers
        allvecs = [np.array(start_params, dtype=float)]
        user_callback = callback

        def callback(xk, *args):
            allvecs.append(np.array(xk, dtype=float))
            if user_callback is not None:
                return user_callback(xk, *args)
            return None

    res = optimize.minimize(
        f,
        start_params,
        args=fargs,
        method=kwargs["min_method"],
        jac=score,
        hess=hess,
        bounds=bounds,
        constraints=constraints,
        callback=callback,
        options=options,
    )

    xopt = res.x
    retvals = None
    if full_output:
        nit = getattr(res, "nit", np.nan)  # scipy 0.14 compat
        retvals = {
            "fopt": res.fun,
            "iterations": nit,
            "fcalls": res.nfev,
            "warnflag": res.status,
            "converged": res.success,
            "message": str(res.message),
        }
        if retall:
            retvals.update({"allvecs": allvecs})

    return xopt, retvals


def _newton_step_halving(
    f, fargs, oldparams, step, fold, max_halvings=30, use_first_finite=True
):
    """
    Shorten a Newton step that increases the objective or is not finite

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    fargs : tuple
        Extra arguments passed to f.
    oldparams : ndarray
        The current parameters.
    step : ndarray
        The Newton step, so that the update is ``oldparams - step``.
    fold : float
        The value of f at oldparams, or nan if a step does not have to
        decrease f.
    max_halvings : int, optional
        The maximum number of times that the step is halved.
    use_first_finite : bool, optional
        If True and no step that does not increase f is found, the first step
        with a finite value of f is used. If False, there is no step then.

    Returns
    -------
    newparams : ndarray
        The parameters of the update.
    fnew : float
        The value of f at newparams.
    success : bool
        False if there is no step, which is the case if f is not finite for
        every step, or if f increases for every step and `use_first_finite`
        is False. Then newparams is the unchanged oldparams and fnew is the
        argument `fold`.
    shortened : bool
        True if the step was shortened, so that newparams is not the full
        Newton update.

    Notes
    -----
    The full step is used if f is finite at the updated parameters and does
    not increase, apart from a small relative tolerance. Otherwise the step is
    halved until that is the case. A step is not required to decrease f if
    `fold` is nan, and then only a step with a finite value of f is needed.
    This makes a step from poor starting values
    that overshoots, for example into a linear predictor for which exp
    overflows or is huge, converge instead of diverging. If no step is found
    that does not increase f, the first step with a finite value of f is used
    if `use_first_finite` is True, which is the choice if f and its gradient
    disagree because of the rounding error of f. It is False if the Newton
    direction is not a direction of descent, since the steps then increase f
    where they are small. A step with a non-finite value of f is never used.
    """
    finite_fold = np.isfinite(fold)
    # a relative tolerance far above the rounding error of f, so that a step
    # is not rejected because of noise, and far below the decrease of f that
    # is possible while the step is still larger than the tolerance of the fit
    tol = 1e-12 * abs(fold) if finite_fold else 0.0
    first_finite = None
    # overflow and invalid values at the trial points are handled here
    with np.errstate(all="ignore"):
        factor = 1.0
        for _ in range(max_halvings + 1):
            newparams = oldparams - factor * step
            fnew = f(newparams, *fargs)
            if np.isfinite(fnew):
                if not finite_fold or fnew <= fold + tol:
                    return newparams, fnew, True, factor < 1
                if first_finite is None:
                    first_finite = (newparams, fnew, True, factor < 1)
            factor /= 2
    if use_first_finite and first_finite is not None:
        return first_finite
    return oldparams, fold, False, False


def _quiet_if(condition):
    """Context that ignores floating point warnings if `condition` is True"""
    return np.errstate(all="ignore") if condition else contextlib.nullcontext()


def _fit_newton(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
    ridge_factor=1e-10,
):
    """
    Fit using Newton-Raphson algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, its score and its
        Hessian, i.e. objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix of negative log likelihood
        with respect to params.
    ridge_factor : float, optional
        Regularization factor for Hessian matrix.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.

    Notes
    -----
    The keyword arguments in `kwargs` are ``tol``, ``ridge_factor`` and
    ``step_halving``. The iteration stops if the change of the parameters is
    at most ``tol`` in every element.

    ``step_halving`` controls what is done with a Newton step that gives a
    value of the objective that is not finite or larger than the current one.
    It is one of the following.

    * ``True`` (the default): the step is halved up to 30 times until the
      value of the objective is finite and does not increase.
    * ``"finite"``: the step is halved only if the value of the objective is
      not finite. This is the choice for models where the score and the
      Hessian are not the derivatives of the objective.
    * ``False``: the full Newton step is always taken.

    If no step is found, the iteration stops at the last parameters,
    `warnflag` is 2 and `converged` is False. If the Newton step is not a
    direction of descent, for example because the Hessian is not positive
    definite, no step with a larger objective is taken, and only a step that
    decreases it is accepted. Otherwise, if no step decreases the objective,
    the first step with a finite value is used.

    For a step that was shortened the change of the parameters that is
    compared with ``tol`` is that of the full Newton step, since a shortened
    step can be small only because the objective is not finite or increases
    beyond it. An iteration that only takes shortened steps ends at `maxiter`
    with `warnflag` 1, or at a point beyond which no step is found.

    .. versionchanged:: 0.16.0

       Added ``step_halving``. Before, a step that left the region where the
       objective is finite continued with nan parameters and `converged` True.
    """
    check_kwargs(kwargs, ("tol", "ridge_factor", "step_halving"), "newton")
    tol = kwargs.setdefault("tol", 1e-8)
    ridge_factor = kwargs.setdefault("ridge_factor", 1e-10)
    step_halving = kwargs.setdefault("step_halving", True)
    if isinstance(step_halving, str):
        step_halving = string_like(step_halving, "step_halving", options=("finite",))
    else:
        step_halving = bool_like(step_halving, "step_halving", strict=True)
    iterations = 0
    oldparams = np.inf
    # a copy, so that the result does not share memory with start_params
    newparams = np.array(start_params, dtype=float)
    step_failed = False
    # The value of f at newparams if it is known. It is the current value
    # that a step has to decrease, and it is not needed to evaluate f again at
    # the end.
    fcur = None
    if step_halving is True:
        with np.errstate(all="ignore"):
            fcur = f(newparams, *fargs)
    if retall:
        history = [newparams]
    change = np.abs(newparams - oldparams)
    while iterations < maxiter and np.any(change > tol):
        # The score and the Hessian at a start for which f is not finite are
        # only used to look for a step, so that an overflow is not of interest.
        with _quiet_if(fcur is not None and not np.isfinite(fcur)):
            H = np.asarray(hess(newparams, *fargs))
            # regularize Hessian, not clear what ridge factor should be
            # keyword option with absolute default 1e-10, see #1847
            if not np.all(ridge_factor == 0):
                H[np.diag_indices(H.shape[0])] += ridge_factor
            oldparams = newparams
            grad = score(oldparams, *fargs)
            step = np.linalg.solve(H, grad)
        if step_halving:
            # Halve the step if it gives a value of f that is not finite or
            # larger, instead of continuing with nan, inf or a worse value. If
            # the step is not a direction of descent its short steps increase
            # f, so that the step is not used if f increases for all of them.
            descent = float(np.dot(np.ravel(grad), np.ravel(step))) > 0
            trial, ftrial, success, shortened = _newton_step_halving(
                f,
                fargs,
                oldparams,
                step,
                fcur if step_halving is True else np.nan,
                use_first_finite=descent,
            )
            if not success:
                step_failed = True
                break
            newparams, fcur = trial, ftrial
        else:
            newparams = oldparams - step
            shortened = False
        # A shortened step can be small only because f is not finite or
        # increases beyond it, which does not show that the iteration
        # converged. Then the change of the full Newton step is used.
        change = np.abs(step) if shortened else np.abs(newparams - oldparams)
        if retall:
            history.append(newparams)
        if callback is not None:
            callback(newparams)
        iterations += 1
    # The objective, the score and the Hessian at the parameters of a failed
    # step are only reported, so that a warning about an overflow there is not
    # of interest.
    with _quiet_if(step_failed):
        if fcur is None:
            fcur = f(newparams, *fargs)
    fval = fcur  # this is the negative likelihood
    if step_failed or not (np.all(np.isfinite(newparams)) and np.isfinite(fval)):
        warnflag = 2
        if step_failed:
            message = "No acceptable step was found."
        else:
            message = "The parameters or the function value are not finite."
        if disp:
            print(f"Warning: {message}")
            print(f"         Current function value: {fval:f}")
            print(f"         Iterations: {iterations:d}")
    elif iterations == maxiter:
        warnflag = 1
        message = _MAXITER
        if disp:
            print(f"Warning: {message}")
            print(f"         Current function value: {fval:f}")
            print(f"         Iterations: {iterations:d}")
    else:
        warnflag = 0
        message = _SUCCESS
        if disp:
            print(message)
            print(f"         Current function value: {fval:f}")
            print(f"         Iterations {iterations:d}")
    if full_output:
        with _quiet_if(step_failed):
            xopt, fopt, niter, gopt, hopt = (
                newparams,
                fval,
                iterations,
                score(newparams, *fargs),
                hess(newparams, *fargs),
            )
        converged = not warnflag
        retvals = {
            "fopt": fopt,
            "iterations": niter,
            "score": gopt,
            "Hessian": hopt,
            "warnflag": warnflag,
            "converged": converged,
            "message": message,
        }
        if retall:
            retvals.update({"allvecs": history})

    else:
        xopt = newparams
        retvals = None

    return xopt, retvals


def _fit_bfgs(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Broyden-Fletcher-Goldfarb-Shannon algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    check_kwargs(kwargs, ("gtol", "norm", "epsilon"), "bfgs")
    gtol = kwargs.setdefault("gtol", 1.0000000000000001e-05)
    norm = kwargs.setdefault("norm", np.inf)
    epsilon = kwargs.setdefault("epsilon", 1.4901161193847656e-08)
    retvals = optimize.fmin_bfgs(
        f,
        start_params,
        score,
        args=fargs,
        gtol=gtol,
        norm=norm,
        epsilon=epsilon,
        maxiter=maxiter,
        full_output=full_output,
        disp=disp,
        retall=retall,
        callback=callback,
    )
    if full_output:
        if not retall:
            xopt, fopt, gopt, Hinv, fcalls, gcalls, warnflag = retvals
        else:
            xopt, fopt, gopt, Hinv, fcalls, gcalls, warnflag, allvecs = retvals
        converged = not warnflag
        retvals = {
            "fopt": fopt,
            "gopt": gopt,
            "Hinv": Hinv,
            "fcalls": fcalls,
            "gcalls": gcalls,
            "warnflag": warnflag,
            "converged": converged,
            "message": _stop_message("bfgs", warnflag),
        }
        if retall:
            retvals.update({"allvecs": allvecs})
    else:
        xopt = retvals
        retvals = None

    return xopt, retvals


def _fit_lbfgs(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Limited-memory Broyden-Fletcher-Goldfarb-Shannon algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.

    Notes
    -----
    Within the mle part of statsmodels, the log likelihood function and
    its gradient with respect to the parameters do not have notationally
    consistent sign.
    """
    lbfgs_allowed = (
        "m",
        "pgtol",
        "factr",
        "maxfun",
        "epsilon",
        "approx_grad",
        "bounds",
        "loglike_and_score",
    )
    if SP_LT_118:
        lbfgs_allowed += ("iprint",)
    check_kwargs(
        kwargs,
        allowed=lbfgs_allowed,
        method="lbfgs",
    )
    # Use unconstrained optimization by default.
    bounds = kwargs.setdefault("bounds", [(None, None)] * len(start_params))

    # Pass the following keyword argument names through to fmin_l_bfgs_b
    # if they are present in kwargs, otherwise use the fmin_l_bfgs_b
    # default values.
    names = ("m", "pgtol", "factr", "maxfun", "epsilon", "approx_grad")
    if SP_LT_118:
        # iprint is deprecated in SciPy 1.15, error in 1.18
        kwargs.setdefault("iprint", -1 if not disp else 1)
        names += ("iprint",)
    extra_kwargs = {x: kwargs[x] for x in names if x in kwargs}

    # Extract values for the options related to the gradient.
    approx_grad = kwargs.get("approx_grad", False)
    loglike_and_score = kwargs.get("loglike_and_score", None)
    epsilon = kwargs.get("epsilon", None)

    # The approx_grad flag has superpowers nullifying the score function arg.
    if approx_grad:
        score = None

    # Choose among three options for dealing with the gradient (the gradient
    # of a log likelihood function with respect to its parameters
    # is more specifically called the score in statistics terminology).
    # The first option is to use the finite-differences
    # approximation that is built into the fmin_l_bfgs_b optimizer.
    # The second option is to use the provided score function.
    # The third option is to use the score component of a provided
    # function that simultaneously evaluates the log likelihood and score.
    if epsilon and not approx_grad:
        raise ValueError(
            "a finite-differences epsilon was provided "
            "even though we are not using approx_grad"
        )
    if approx_grad and loglike_and_score:
        raise ValueError(
            "gradient approximation was requested "
            "even though an analytic loglike_and_score function "
            "was given"
        )
    if loglike_and_score:

        def func(p, *a):
            return tuple(-x for x in loglike_and_score(p, *a))

    elif score:
        func = f
        extra_kwargs["fprime"] = score
    else:  # approx_grad
        func = f
    if SP_LT_115:
        extra_kwargs["disp"] = disp

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*iprint.*",
            category=DeprecationWarning,
        )
        retvals = optimize.fmin_l_bfgs_b(
            func,
            start_params,
            maxiter=maxiter,
            callback=callback,
            args=fargs,
            bounds=bounds,
            **extra_kwargs,
        )

    if full_output:
        xopt, fopt, d = retvals
        # The warnflag is
        # 0 if converged
        # 1 if too many function evaluations or too many iterations
        # 2 if stopped for another reason, given in d['task']
        # The task also says which test stopped a converged run: the norm of
        # the projected gradient (pgtol) or the relative reduction of f
        # (factr).
        warnflag = d["warnflag"]
        converged = warnflag == 0
        gopt = d["grad"]
        fcalls = d["funcalls"]
        iterations = d["nit"]
        retvals = {
            "fopt": fopt,
            "gopt": gopt,
            "fcalls": fcalls,
            "warnflag": warnflag,
            "converged": converged,
            "iterations": iterations,
            "message": str(d["task"]),
        }
    else:
        xopt = retvals[0]
        retvals = None

    return xopt, retvals


def _fit_nm(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Nelder-Mead algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    check_kwargs(kwargs, ("xtol", "ftol", "maxfun"), "nm")
    xtol = kwargs.setdefault("xtol", 0.0001)
    ftol = kwargs.setdefault("ftol", 0.0001)
    maxfun = kwargs.setdefault("maxfun", None)
    retvals = optimize.fmin(
        f,
        start_params,
        args=fargs,
        xtol=xtol,
        ftol=ftol,
        maxiter=maxiter,
        maxfun=maxfun,
        full_output=full_output,
        disp=disp,
        retall=retall,
        callback=callback,
    )
    if full_output:
        if not retall:
            xopt, fopt, niter, fcalls, warnflag = retvals
        else:
            xopt, fopt, niter, fcalls, warnflag, allvecs = retvals
        converged = not warnflag
        retvals = {
            "fopt": fopt,
            "iterations": niter,
            "fcalls": fcalls,
            "warnflag": warnflag,
            "converged": converged,
            "message": _stop_message("nm", warnflag),
        }
        if retall:
            retvals.update({"allvecs": allvecs})
    else:
        xopt = retvals
        retvals = None

    return xopt, retvals


def _fit_cg(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Conjugate Gradient algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    check_kwargs(kwargs, ("gtol", "norm", "epsilon"), "cg")
    gtol = kwargs.setdefault("gtol", 1.0000000000000001e-05)
    norm = kwargs.setdefault("norm", np.inf)
    epsilon = kwargs.setdefault("epsilon", 1.4901161193847656e-08)
    retvals = optimize.fmin_cg(
        f,
        start_params,
        score,
        args=fargs,
        gtol=gtol,
        norm=norm,
        epsilon=epsilon,
        maxiter=maxiter,
        full_output=full_output,
        disp=disp,
        retall=retall,
        callback=callback,
    )
    if full_output:
        if not retall:
            xopt, fopt, fcalls, gcalls, warnflag = retvals
        else:
            xopt, fopt, fcalls, gcalls, warnflag, allvecs = retvals
        converged = not warnflag
        retvals = {
            "fopt": fopt,
            "fcalls": fcalls,
            "gcalls": gcalls,
            "warnflag": warnflag,
            "converged": converged,
            "message": _stop_message("cg", warnflag),
        }
        if retall:
            retvals.update({"allvecs": allvecs})

    else:
        xopt = retvals
        retvals = None

    return xopt, retvals


def _fit_ncg(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Newton Conjugate Gradient algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    check_kwargs(kwargs, ("fhess_p", "avextol", "epsilon"), "ncg")
    fhess_p = kwargs.setdefault("fhess_p", None)
    avextol = kwargs.setdefault("avextol", 1.0000000000000001e-05)
    epsilon = kwargs.setdefault("epsilon", 1.4901161193847656e-08)
    if retall:
        # fmin_ncg changes the parameters in place, so that all entries of its
        # allvecs are the same array. Collect copies with the callback.
        allvecs = [np.array(start_params, dtype=float)]
        user_callback = callback

        def callback(xk):
            allvecs.append(np.array(xk, dtype=float))
            if user_callback is not None:
                return user_callback(xk)
            return None

    retvals = optimize.fmin_ncg(
        f,
        start_params,
        score,
        fhess_p=fhess_p,
        fhess=hess,
        args=fargs,
        avextol=avextol,
        epsilon=epsilon,
        maxiter=maxiter,
        full_output=full_output,
        disp=disp,
        callback=callback,
    )
    if full_output:
        xopt, fopt, fcalls, gcalls, hcalls, warnflag = retvals
        converged = not warnflag
        retvals = {
            "fopt": fopt,
            "fcalls": fcalls,
            "gcalls": gcalls,
            "hcalls": hcalls,
            "warnflag": warnflag,
            "converged": converged,
            "message": _stop_message("ncg", warnflag),
        }
        if retall:
            retvals.update({"allvecs": allvecs})
    else:
        xopt = retvals
        retvals = None

    return xopt, retvals


def _fit_powell(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Powell's conjugate direction algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    check_kwargs(kwargs, ("xtol", "ftol", "maxfun", "start_direc"), "powell")
    xtol = kwargs.setdefault("xtol", 0.0001)
    ftol = kwargs.setdefault("ftol", 0.0001)
    maxfun = kwargs.setdefault("maxfun", None)
    start_direc = kwargs.setdefault("start_direc", None)
    retvals = optimize.fmin_powell(
        f,
        start_params,
        args=fargs,
        xtol=xtol,
        ftol=ftol,
        maxiter=maxiter,
        maxfun=maxfun,
        full_output=full_output,
        disp=disp,
        retall=retall,
        callback=callback,
        direc=start_direc,
    )
    if full_output:
        if not retall:
            xopt, fopt, direc, niter, fcalls, warnflag = retvals
        else:
            xopt, fopt, direc, niter, fcalls, warnflag, allvecs = retvals
        converged = not warnflag
        retvals = {
            "fopt": fopt,
            "direc": direc,
            "iterations": niter,
            "fcalls": fcalls,
            "warnflag": warnflag,
            "converged": converged,
            "message": _stop_message("powell", warnflag),
        }
        if retall:
            retvals.update({"allvecs": allvecs})
    else:
        xopt = retvals
        retvals = None

    return xopt, retvals


def _basinhopping_rng(seed=None, rng=None):
    """
    The random number generator to pass to basinhopping

    Parameters
    ----------
    seed : {int, array_like of int, numpy.random.Generator, numpy.random.RandomState}, optional
        The name of `rng` before SciPy 1.15. An integer seeds a
        ``RandomState``, as it did in every version of SciPy.
    rng : {int, array_like of int, numpy.random.Generator, numpy.random.RandomState}, optional
        An integer seeds a ``Generator``. If neither `rng` nor `seed` is
        given, the global ``RandomState`` of NumPy is used, as in
        ``initialize_generator``. Only one of `seed` and `rng` can be given.

        .. deprecated:: 0.16.0

           ``seed=np.random``, which uses the global ``RandomState``, is
           deprecated and will raise in 0.18.

    Returns
    -------
    {numpy.random.Generator, numpy.random.RandomState}
        The value of the keyword ``BASINHOPPING_RNG`` of basinhopping. It
        makes the steps follow ``numpy.random.seed`` when neither is given,
        in every version of SciPy. basinhopping uses the global state for
        None until SciPy 2.4.
    """
    if seed is not None and rng is not None:
        raise ValueError("seed and rng cannot both be given")
    if seed is np.random:
        # scipy reads the numpy.random module as the global RandomState
        warnings.warn(
            "seed=np.random is deprecated and will raise a TypeError in "
            "statsmodels 0.18. The global RandomState of NumPy is used, as "
            "without seed and rng. Leave seed out.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return np.random.mtrand._rand
    if seed is not None:
        return check_random_state(seed, deprecated=True, warn=False)
    return initialize_generator(rng, warn=False)


def _fit_basinhopping(
    f,
    score,
    start_params,
    fargs,
    kwargs,
    disp=True,
    maxiter=100,
    callback=None,
    retall=False,
    full_output=True,
    hess=None,
):
    """
    Fit using Basin-hopping algorithm

    Parameters
    ----------
    f : callable
        Returns negative log likelihood given parameters.
    score : callable
        Returns gradient of negative log likelihood with respect to params.
    start_params : array_like
        Initial guess of the solution for the loglikelihood maximization.
    fargs : tuple
        Extra arguments passed to the objective function, i.e.
        objective(x,*args)
    kwargs : dict[str, Any]
        Extra keyword arguments passed to the objective function, i.e.
        objective(x,**kwargs)
    disp : bool, optional
        Set to True to print convergence messages.
    maxiter : int, optional
        The maximum number of iterations to perform.
    callback : callable, optional
        Called after each iteration, as callback(xk), where xk is the
        current parameter vector.
    retall : bool, optional
        Set to True to return list of solutions at each iteration.
        Available in Results object's mle_retvals attribute.
    full_output : bool, optional
        Set to True to have all available output in the Results object's
        mle_retvals attribute. The output is dependent on the solver.
        See LikelihoodModelResults notes section for more information.
    hess : callable, optional
        Method for computing the Hessian matrix, if applicable.

    Returns
    -------
    xopt : ndarray
        The solution to the objective function
    retvals : dict or None
        If `full_output` is True then this is a dictionary which holds
        information returned from the solver used. If it is False, this is
        None.
    """
    check_kwargs(
        kwargs,
        (
            "niter",
            "niter_success",
            "T",
            "stepsize",
            "interval",
            "minimizer",
            "seed",
            "rng",
        ),
        "basinhopping",
    )
    kwargs = dict(kwargs.items())
    niter = kwargs.setdefault("niter", 100)
    niter_success = kwargs.setdefault("niter_success", None)
    T = kwargs.setdefault("T", 1.0)
    stepsize = kwargs.setdefault("stepsize", 0.5)
    interval = kwargs.setdefault("interval", 50)
    rng = _basinhopping_rng(kwargs.get("seed"), kwargs.get("rng"))
    minimizer_kwargs = kwargs.get("minimizer", {})
    minimizer_kwargs["args"] = fargs
    minimizer_kwargs["jac"] = score
    method = minimizer_kwargs.get("method", None)
    if method and method != "L-BFGS-B":  # l_bfgs_b does not take a hessian
        minimizer_kwargs["hess"] = hess

    retvals = optimize.basinhopping(
        f,
        start_params,
        minimizer_kwargs=minimizer_kwargs,
        niter=niter,
        niter_success=niter_success,
        T=T,
        stepsize=stepsize,
        disp=disp,
        callback=callback,
        interval=interval,
        **{BASINHOPPING_RNG: rng},
    )
    xopt = retvals.x
    if full_output:
        # basinhopping gives a list of messages
        message = " ".join(retvals.message)
        retvals = {
            "fopt": retvals.fun,
            "iterations": retvals.nit,
            "fcalls": retvals.nfev,
            "converged": "completed successfully" in retvals.message[0],
            "message": message,
        }
    else:
        retvals = None

    return xopt, retvals
