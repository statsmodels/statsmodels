"""
Numerical differentiation functions: gradient, Jacobian, and Hessian

Author : josef-pkt
License : BSD

Notes
-----
These are simple forward differentiation, so that we have them available
without dependencies.

* Jacobian should be faster than numdifftools because it does not use loop over
  observations.
* numerical precision will vary and depend on the choice of stepsizes

"""

# TODO:
# * some cleanup
# * check numerical accuracy (and bugs) with numdifftools and analytical
#   derivatives
#   - linear least squares case: (hess - 2*X'X) is 1e-8 or so
#   - gradient and Hessian agree with numdifftools when evaluated away from
#     minimum
#   - forward gradient, Jacobian evaluated at minimum is inaccurate, centered
#     (+/- epsilon) is ok
# * dot product of Jacobian is different from Hessian, either wrong example or
#   a bug (unlikely), or a real difference
#
#
# What are the conditions that Jacobian dotproduct and Hessian are the same?
#
# See also:
#
# BHHH: Greene p481 17.4.6,  MLE Jacobian = d loglike / d beta , where loglike
# is vector for each observation
#    see also example 17.4 when J'J is very different from Hessian
#    also does it hold only at the minimum, what's relationship to covariance
#    of Jacobian matrix
# http://projects.scipy.org/scipy/ticket/1157
# https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm
#    objective: sum((y-f(beta,x)**2),   Jacobian = d f/d beta
#    and not d objective/d beta as in MLE Greene
#    similar: http://crsouza.blogspot.com/2009/11/neural-network-learning-by-levenberg_18.html#hessian
#
# in example: if J = d x*beta / d beta then J'J == X'X
#    similar to https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm
import numpy as np

from statsmodels.tools.docstring_helpers import Appender, Substitution

# NOTE: we only do double precision internally so far
EPS = np.finfo(float).eps

_hessian_docs = """
    Calculate Hessian with finite difference derivative approximation

    Parameters
    ----------
    x : array_like
       value at which function derivative is evaluated
    f : callable
       function of one array f(x, `*args`, `**kwargs`)
    epsilon : float or array_like, optional
       Stepsize used, if None, then stepsize is automatically chosen
       according to EPS**(1/%(scale)s)*x.
    args : tuple, optional
        Arguments for function `f`.
    kwargs : dict, optional
        Keyword arguments for function `f`.
    %(extra_params)s

    Returns
    -------
    hess : ndarray
       array of partial second derivatives, Hessian
    %(extra_returns)s

    Notes
    -----
    Equation (%(equation_number)s) in Ridout. Computes the Hessian as::

      %(equation)s

    where e[j] is a vector with element j == 1 and the rest are zero and
    d[i] is epsilon[i].

    .. versionchanged:: 0.16.0

       An `x` that is not an ndarray, such as a list, is accepted with an
       array of stepsizes. It raised an AttributeError.

    References
    ----------
    Ridout, M.S. (2009) Statistical applications of the complex-step method
        of numerical differentiation. The American Statistician, 63, 66-74
"""


def _get_epsilon(x, s, epsilon, n):
    """
    Compute stepsizes for finite-difference or complex-step derivatives

    Parameters
    ----------
    x : array_like
        Parameters at which the derivative is evaluated.
    s : int
        Scale exponent used to construct the default stepsize,
        ``EPS**(1/s) * max(|x|, 0.1)``.
    epsilon : float, array_like or None
        Stepsize to use. If None, the default stepsize based on `x`
        and `s` is used. If a scalar, it is broadcast to length `n`.
        Otherwise it must have the same shape as `x`.
    n : int
        Number of parameters; used to size the default or broadcast
        stepsize array.

    Returns
    -------
    ndarray
        Array of stepsizes, one per parameter.

    Raises
    ------
    ValueError
        If `epsilon` is array_like and its shape does not match `x`.
    """
    if epsilon is None:
        h = EPS ** (1.0 / s) * np.maximum(np.abs(np.asarray(x)), 0.1)
    elif np.isscalar(epsilon):
        h = np.empty(n)
        h.fill(epsilon)
    else:
        h = np.asarray(epsilon)
        if h.shape != np.shape(x):
            raise ValueError("If h is not a scalar it must have the same shape as x.")
    return np.asarray(h)


def _loglike_epsilon(params, s, loglike, *exog):
    """
    Stepsizes of numerical derivatives of a log-likelihood for large exog

    The default stepsize, ``EPS**(1/s) * max(|x|, 0.1)``, does not depend on
    the units of the data. It is far too large for the coefficient of a
    regressor with large values, which is small.

    Parameters
    ----------
    params : array_like
        Parameters at which the derivative is evaluated. They do not need to
        correspond to the columns of exog.
    s : int
        Scale exponent of the default stepsize, see `_get_epsilon`.
    loglike : callable
        The log-likelihood, `loglike(params)` returns a scalar.
    *exog : ndarray or None
        The explanatory variables of the model, observations in rows.

    Returns
    -------
    None or ndarray
        None if no value of exog is larger than 100 in absolute value, then the
        default stepsize is used. Otherwise the default stepsize, reduced for
        each parameter for which it changes the log-likelihood too much.
    """
    if all(x is None or np.max(np.abs(x), initial=0) <= 100 for x in exog):
        return None
    k_params = len(params)
    nobs = len(exog[0])
    # The second difference with the step of approx_hess divided by nobs
    # measures the change of the linear predictor, in any units of exog. It
    # is one-sided, so that positive parameters do not become negative.
    step = _get_epsilon(params, 4, None, k_params)
    factor = np.ones(k_params)
    llf = loglike(params)
    for i in range(k_params):
        ei = np.zeros(k_params)
        shrink = 1.0
        for _ in range(10):
            ei[i] = shrink * step[i]
            with np.errstate(all="ignore"):
                diff = loglike(params + 2 * ei) - 2 * loglike(params + ei) + llf
                change = np.abs(diff) / nobs
            if change <= 1e-6:
                factor[i] = shrink
                break
            # aim at a change of 1e-8, the step can be so large that the
            # change is not finite
            shrink *= max(np.sqrt(1e-8 / change), 1e-3) if change < np.inf else 1e-3
    return factor * _get_epsilon(params, s, None, k_params)


def approx_fprime(x, f, epsilon=None, args=(), kwargs=None, centered=False):
    """
    Gradient of function, or Jacobian if function f returns 1d array

    Parameters
    ----------
    x : ndarray
        parameters at which the derivative is evaluated
    f : callable
        `f(*((x,)+args), **kwargs)` returning either one value or 1d array
    epsilon : float or array_like, optional
        Stepsize, if None, optimal stepsize is used. This is EPS**(1/2)*x for
        `centered` == False and EPS**(1/3)*x for `centered` == True. An
        array_like gives one stepsize for each parameter and must have the
        same shape as `x`.
    args : tuple, optional
        Tuple of additional arguments for function `f`.
    kwargs : dict, optional
        Dictionary of additional keyword arguments for function `f`.
    centered : bool, optional
        Whether central difference should be returned. If not, does forward
        differencing.

    Returns
    -------
    grad : ndarray
        gradient or Jacobian

    Notes
    -----
    If f returns a 1d array, it returns a Jacobian. If a 2d array is returned
    by f (e.g., with a value for each observation), it returns a 3d array
    with the Jacobian of each observation with shape xk x nobs x xk. I.e.,
    the Jacobian of the first observation would be [:, 0, :]

    """
    n = len(x)
    kwargs = {} if kwargs is None else kwargs
    f0 = f(*((x, *args)), **kwargs)
    dim = np.atleast_1d(f0).shape  # it could be a scalar
    grad = np.zeros((n, *dim), np.promote_types(float, x.dtype))
    ei = np.zeros((n,), float)
    if not centered:
        epsilon = _get_epsilon(x, 2, epsilon, n)
        for k in range(n):
            ei[k] = epsilon[k]
            grad[k, :] = (f(*((x + ei, *args)), **kwargs) - f0) / epsilon[k]
            ei[k] = 0.0
    else:
        epsilon = _get_epsilon(x, 3, epsilon, n) / 2.0
        for k in range(n):
            ei[k] = epsilon[k]
            grad[k, :] = (
                f(*((x + ei, *args)), **kwargs) - f(*((x - ei, *args)), **kwargs)
            ) / (2 * epsilon[k])
            ei[k] = 0.0

    if n == 1:
        return grad.T
    else:
        return grad.squeeze().T


def _approx_fprime_scalar(x, f, epsilon=None, args=(), kwargs=None, centered=False):
    """
    Gradient of function vectorized for scalar parameter

    This assumes that the function ``f`` is vectorized for a scalar parameter.
    The function value ``f(x)`` has then the same shape as the input ``x``.
    The derivative returned by this function also has the same shape as ``x``.

    Parameters
    ----------
    x : array_like
        Parameters at which the derivative is evaluated.
    f : callable
        `f(*((x,)+args), **kwargs)` returning either one value or 1d array
    epsilon : float, optional
        Stepsize, if None, optimal stepsize is used. This is EPS**(1/2)*x for
        `centered` == False and EPS**(1/3)*x for `centered` == True.
    args : tuple, optional
        Tuple of additional arguments for function `f`.
    kwargs : dict, optional
        Dictionary of additional keyword arguments for function `f`.
    centered : bool, optional
        Whether central difference should be returned. If not, does forward
        differencing.

    Returns
    -------
    grad : ndarray
        Array of derivatives, gradient evaluated at parameters ``x``.

    """
    x = np.asarray(x)
    n = 1
    kwargs = {} if kwargs is None else kwargs
    f0 = f(*((x, *args)), **kwargs)
    if not centered:
        eps = _get_epsilon(x, 2, epsilon, n)
        grad = (f(*((x + eps, *args)), **kwargs) - f0) / eps
    else:
        eps = _get_epsilon(x, 3, epsilon, n) / 2.0
        grad = (f(*((x + eps, *args)), **kwargs) - f(*((x - eps, *args)), **kwargs)) / (
            2 * eps
        )

    return grad


def approx_fprime_cs(x, f, epsilon=None, args=(), kwargs=None):
    """
    Calculate gradient or Jacobian with complex step derivative approximation

    Parameters
    ----------
    x : ndarray
        parameters at which the derivative is evaluated
    f : callable
        `f(*((x,)+args), **kwargs)` returning either one value or 1d array
    epsilon : float or array_like, optional
        Stepsize, if None, optimal stepsize is used. Optimal step-size is
        EPS*x. See note. An array_like gives one stepsize for each parameter
        and must have the same shape as `x`.
    args : tuple, optional
        Tuple of additional arguments for function `f`.
    kwargs : dict, optional
        Dictionary of additional keyword arguments for function `f`.

    Returns
    -------
    partials : ndarray
       array of partial derivatives, Gradient or Jacobian

    Notes
    -----
    The complex-step derivative has truncation error O(epsilon**2), so
    truncation error can be eliminated by choosing epsilon to be very small.
    The complex-step derivative avoids the problem of round-off error with
    small epsilon because there is no subtraction.

    """
    # From Guilherme P. de Freitas, numpy mailing list
    # May 04 2010 thread "Improvement of performance"
    # http://mail.scipy.org/pipermail/numpy-discussion/2010-May/050250.html
    kwargs = {} if kwargs is None else kwargs
    n = len(x)

    epsilon = _get_epsilon(x, 1, epsilon, n)
    increments = np.identity(n) * 1j * epsilon
    # TODO: see if this can be vectorized, but usually dim is small
    partials = [
        f(x + ih, *args, **kwargs).imag / epsilon[i] for i, ih in enumerate(increments)
    ]

    return np.array(partials).T


def _approx_fprime_cs_scalar(x, f, epsilon=None, args=(), kwargs=None):
    """
    Calculate gradient for scalar parameter with complex step derivatives

    This assumes that the function ``f`` is vectorized for a scalar parameter.
    The function value ``f(x)`` has then the same shape as the input ``x``.
    The derivative returned by this function also has the same shape as ``x``.

    Parameters
    ----------
    x : array_like
        Parameters at which the derivative is evaluated.
    f : callable
        `f(*((x,)+args), **kwargs)` returning either one value or 1d array.
    epsilon : float, optional
        Stepsize, if None, optimal stepsize is used. Optimal step-size is
        EPS*x. See note.
    args : tuple, optional
        Tuple of additional arguments for function `f`.
    kwargs : dict, optional
        Dictionary of additional keyword arguments for function `f`.

    Returns
    -------
    partials : ndarray
       Array of derivatives, gradient evaluated for parameters ``x``.

    Notes
    -----
    The complex-step derivative has truncation error O(epsilon**2), so
    truncation error can be eliminated by choosing epsilon to be very small.
    The complex-step derivative avoids the problem of round-off error with
    small epsilon because there is no subtraction.

    """
    # From Guilherme P. de Freitas, numpy mailing list
    # May 04 2010 thread "Improvement of performance"
    # http://mail.scipy.org/pipermail/numpy-discussion/2010-May/050250.html
    kwargs = {} if kwargs is None else kwargs
    x = np.asarray(x)
    n = x.shape[-1]

    epsilon = _get_epsilon(x, 1, epsilon, n)
    eps = 1j * epsilon
    partials = f(x + eps, *args, **kwargs).imag / epsilon

    return np.array(partials)


def approx_hess_cs(x, f, epsilon=None, args=(), kwargs=None):
    """
    Calculate Hessian with complex-step derivative approximation

    Parameters
    ----------
    x : array_like
       value at which function derivative is evaluated
    f : callable
       function of one array f(x)
    epsilon : float or array_like, optional
       stepsize, if None, then stepsize is automatically chosen. An
       array_like gives one stepsize for each parameter and must have the
       same shape as `x`.
    args : tuple, optional
        Arguments for function `f`.
    kwargs : dict, optional
        Keyword arguments for function `f`.

    Returns
    -------
    hess : ndarray
       array of partial second derivatives, Hessian

    Notes
    -----
    based on equation 10 in
    M. S. RIDOUT: Statistical Applications of the Complex-step Method
    of Numerical Differentiation, University of Kent, Canterbury, Kent, U.K.

    The stepsize is the same for the complex and the finite difference part.

    .. versionchanged:: 0.16.0

       An `x` that is not an ndarray, such as a list, is accepted with an
       array of stepsizes. It raised an AttributeError.

    """
    # TODO: might want to consider lowering the step for pure derivatives
    kwargs = {} if kwargs is None else kwargs
    n = len(x)
    h = _get_epsilon(x, 3, epsilon, n)
    ee = np.diag(h)
    hess = np.outer(h, h)

    n = len(x)

    for i in range(n):
        for j in range(i, n):
            hess[i, j] = np.squeeze(
                (
                    f(*((x + 1j * ee[i, :] + ee[j, :], *args)), **kwargs)
                    - f(*((x + 1j * ee[i, :] - ee[j, :], *args)), **kwargs)
                ).imag
                / 2.0
                / hess[i, j]
            )
            hess[j, i] = hess[i, j]

    return hess


@Substitution(
    scale="3",
    extra_params="""return_grad : bool, optional
        Whether or not to also return the gradient
""",
    extra_returns="""grad : ndarray
        Gradient if return_grad == True
""",
    equation_number="7",
    equation="""1/(d_j*d_k) * (f(x + d[j]*e[j] + d[k]*e[k]) - f(x + d[j]*e[j])
                 - f(x + d[k]*e[k]) + f(x))
""",
)
@Appender(_hessian_docs)
def approx_hess1(x, f, epsilon=None, args=(), kwargs=None, return_grad=False):
    kwargs = {} if kwargs is None else kwargs
    n = len(x)
    h = _get_epsilon(x, 3, epsilon, n)
    ee = np.diag(h)

    f0 = f(*((x, *args)), **kwargs)
    # Compute forward step
    g = np.zeros(n)
    for i in range(n):
        g[i] = f(*((x + ee[i, :], *args)), **kwargs)

    hess = np.outer(h, h)  # this is now epsilon**2
    # Compute "double" forward step
    for i in range(n):
        for j in range(i, n):
            hess[i, j] = (
                f(*((x + ee[i, :] + ee[j, :], *args)), **kwargs) - g[i] - g[j] + f0
            ) / hess[i, j]
            hess[j, i] = hess[i, j]
    if return_grad:
        grad = (g - f0) / h
        return hess, grad
    else:
        return hess


@Substitution(
    scale="3",
    extra_params="""return_grad : bool, optional
        Whether or not to also return the gradient
""",
    extra_returns="""grad : ndarray
        Gradient if return_grad == True
""",
    equation_number="8",
    equation="""1/(2*d_j*d_k) * ((f(x + d[j]*e[j] + d[k]*e[k]) - f(x + d[j]*e[j])) -
                 (f(x + d[k]*e[k]) - f(x)) +
                 (f(x - d[j]*e[j] - d[k]*e[k]) - f(x - d[j]*e[j])) -
                 (f(x - d[k]*e[k]) - f(x)))
""",
)
@Appender(_hessian_docs)
def approx_hess2(x, f, epsilon=None, args=(), kwargs=None, return_grad=False):
    kwargs = {} if kwargs is None else kwargs
    n = len(x)
    # NOTE: ridout suggesting using eps**(1/4)*theta
    h = _get_epsilon(x, 3, epsilon, n)
    ee = np.diag(h)
    f0 = f(*((x, *args)), **kwargs)
    # Compute forward step
    g = np.zeros(n)
    gg = np.zeros(n)
    for i in range(n):
        g[i] = f(*((x + ee[i, :], *args)), **kwargs)
        gg[i] = f(*((x - ee[i, :], *args)), **kwargs)

    hess = np.outer(h, h)  # this is now epsilon**2
    # Compute "double" forward step
    for i in range(n):
        for j in range(i, n):
            hess[i, j] = (
                f(*((x + ee[i, :] + ee[j, :], *args)), **kwargs)
                - g[i]
                - g[j]
                + f0
                + f(*((x - ee[i, :] - ee[j, :], *args)), **kwargs)
                - gg[i]
                - gg[j]
                + f0
            ) / (2 * hess[i, j])
            hess[j, i] = hess[i, j]
    if return_grad:
        grad = (g - f0) / h
        return hess, grad
    else:
        return hess


@Substitution(
    scale="4",
    extra_params="",
    extra_returns="",
    equation_number="9",
    equation="""1/(4*d_j*d_k) * ((f(x + d[j]*e[j] + d[k]*e[k]) - f(x + d[j]*e[j]
                                                     - d[k]*e[k])) -
                 (f(x - d[j]*e[j] + d[k]*e[k]) - f(x - d[j]*e[j]
                                                     - d[k]*e[k])))""",
)
@Appender(_hessian_docs)
def approx_hess3(x, f, epsilon=None, args=(), kwargs=None):
    kwargs = {} if kwargs is None else kwargs
    n = len(x)
    h = _get_epsilon(x, 4, epsilon, n)
    ee = np.diag(h)
    hess = np.outer(h, h)

    for i in range(n):
        for j in range(i, n):
            hess[i, j] = np.squeeze(
                (
                    f(*((x + ee[i, :] + ee[j, :], *args)), **kwargs)
                    - f(*((x + ee[i, :] - ee[j, :], *args)), **kwargs)
                    - (
                        f(*((x - ee[i, :] + ee[j, :], *args)), **kwargs)
                        - f(*((x - ee[i, :] - ee[j, :], *args)), **kwargs)
                    )
                )
                / (4.0 * hess[i, j])
            )
            hess[j, i] = hess[i, j]
    return hess


def approx_hess(x, f, epsilon=None, args=(), kwargs=None):
    return approx_hess3(x, f, epsilon=epsilon, args=args, kwargs=kwargs)


approx_hess.__doc__ = approx_hess3.__doc__ + "\n    This is an alias for approx_hess3"
