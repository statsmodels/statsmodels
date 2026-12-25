"""
Innovations algorithm for ARMA(p,q) and SARIMA(p,d,q)x(P,D,Q,s) model parameters.

Author: Chad Fulton
License: BSD-3
"""

import warnings

import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import OptimizeResult, minimize

from statsmodels.tools._validation import int_like
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import Bunch
from statsmodels.tsa.arima.estimators._base import ARMAEstimationResult
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.arima.params import SARIMAXParams
from statsmodels.tsa.arima.specification import SARIMAXSpecification
from statsmodels.tsa.innovations import arma_innovations
from statsmodels.tsa.statespace.tools import diff
from statsmodels.tsa.stattools import acovf, innovations_algo


def innovations(endog, ma_order=0, demean=True, *, ar_order=0, m=None):
    r"""
    Estimate ARMA parameters using innovations algorithm

    Parameters
    ----------
    endog : array_like
        Input time series array, assumed to be stationary.
    ma_order : int, optional
        Maximum moving average order. Default is 0.
    demean : bool, optional
        Whether to estimate and remove the mean from the process prior to
        fitting the ARMA coefficients. Default is True. If False, the sample
        autocovariances of `endog` as given are used.

        .. versionchanged:: 0.16.0
           ``demean=False`` was ignored before: the autocovariances of the
           demeaned series were always used.
    ar_order : int or list of int, optional
        Autoregressive order. Default is 0. As for `ma_order`, a list gives
        the included lags, which must be the consecutive lags 1, ..., p.

        .. versionadded:: 0.16.0
    m : int, optional
        Recursion level of the innovations algorithm, the order of the long
        moving average model whose coefficients give the estimates. Must
        satisfy ``ar_order + ma_order <= m < nobs``. If None (the default),
        then if `ar_order` is 0 the estimate at each `ma_order` ``j`` uses
        ``m = j``, as in previous versions, and otherwise
        ``m = max(17, ar_order + ma_order)``, reduced to ``nobs - 1`` for
        short series. See Notes.

        .. versionadded:: 0.16.0

    Returns
    -------
    ARMAEstimationResult
        A result object with fields:

        parameters : list of SARIMAXParams objects
            List elements correspond to estimates at different `ma_order`,
            all with the given `ar_order`. For example, parameters[0] is an
            `SARIMAXParams` instance corresponding to `ma_order=0`.
        other_results : Bunch
            Includes one component, `spec`, containing the
            `SARIMAXSpecification` instance corresponding to the input
            arguments.

    Raises
    ------
    ValueError
        If `ar_order` or `ma_order` is negative, or is a list of lags that
        are not consecutive (1, ..., p and 1, ..., q). If `ar_order` is
        positive or `m` is given, also if ``ar_order + ma_order <= m < nobs``
        does not hold; with the default `m` this happens when `nobs` is not
        larger than ``ar_order + ma_order``.
    TypeError
        If `m` is not an integer.

    Notes
    -----
    The primary reference is [1]_, section 5.1.3.

    The innovations algorithm, applied to the sample autocovariances, gives
    the coefficients :math:`\hat \theta_{m,1}, \dots, \hat \theta_{m,m}` and
    the one-step prediction error variance :math:`\hat v_m` of a fitted
    MA(m) model. For an ARMA(p, q) model, the AR coefficients solve

    .. math::

        \hat \theta_{m,j} = \sum_{i=1}^{p} \phi_i \hat \theta_{m,j-i},
        \quad j = q+1, \dots, q+p,

    with :math:`\hat \theta_{m,0} = 1` and :math:`\hat \theta_{m,j} = 0` for
    :math:`j < 0`, and the MA coefficients are

    .. math::

        \theta_j = \hat \theta_{m,j} - \sum_{i=1}^{\min(j, p)} \phi_i
        \hat \theta_{m,j-i}, \quad j = 1, \dots, q.

    For a pure MA(q) model this gives :math:`\theta_j = \hat \theta_{m,j}`.

    The estimate of the variance is :math:`\hat \sigma^2 = \hat v_m`, the
    one-step prediction error variance of the MA(m) model. It is also defined
    when the estimated ARMA coefficients imply a non-stationary process. An
    alternative estimate is the mean squared standardized one-step
    prediction error of the fitted ARMA model,

    .. math::

        \tilde \sigma^2 = \frac{1}{n} \sum_{t=1}^{n}
        \frac{(X_t - \hat X_t)^2}{r_{t-1}},

    where :math:`X_t` is the (demeaned) series, :math:`\hat X_t` is the
    one-step prediction of :math:`X_t` from the fitted ARMA model with
    innovations variance 1, and :math:`r_{t-1}` is the mean squared error of
    that prediction. With the demeaned series `x` and the estimates `p`, it
    is ``np.mean(u ** 2 / v)`` for ``u, v = arma_innovations(x,
    p.ar_params, p.ma_params, sigma2=1)``, using
    :func:`~statsmodels.tsa.innovations.arma_innovations.arma_innovations`,
    which requires a stationary process. For an ARMA(1, 1) model of the Lake
    Huron series with the default `m`, :math:`\hat v_m` is 0.4532 and
    :math:`\tilde \sigma^2` is 0.4757.

    The default recursion level ``m = 17`` for models with AR terms is the
    default of the ITSM2000 program that accompanies [1]_, which [1]_ uses
    for the preliminary ARMA(1, 1) estimates of the Lake Huron series.

    This procedure assumes that the series is stationary. The estimates may
    imply a non-stationary or non-invertible process.

    .. versionchanged:: 0.16.0

       Complex ``endog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    .. [1] Brockwell, Peter J., and Richard A. Davis. 2016.
       Introduction to Time Series and Forecasting. Springer.
    """
    endog = _check_complex(endog, "endog")
    spec = max_spec = SARIMAXSpecification(
        endog, ar_order=ar_order, ma_order=ma_order
    )
    endog = max_spec.endog

    if demean:
        endog = endog - endog.mean()

    if not max_spec.is_ma_consecutive:
        raise ValueError(
            "Innovations estimation unavailable for models with"
            " seasonal or otherwise non-consecutive MA orders."
        )
    if not max_spec.is_ar_consecutive:
        raise ValueError(
            "Innovations estimation unavailable for models with"
            " seasonal or otherwise non-consecutive AR orders."
        )

    sample_acovf = acovf(endog, fft=True, demean=demean)

    # With AR terms or a given recursion level, all of the estimates use the
    # coefficients of the same MA(m) model
    if max_spec.ar_order > 0 or m is not None:
        out = _innovations_arma(
            sample_acovf, max_spec.ar_order, max_spec.ma_order, m=m
        )
        other_results = Bunch({"spec": out[-1].spec})
        return ARMAEstimationResult(out, other_results)

    theta, v = innovations_algo(sample_acovf, nobs=max_spec.ma_order + 1)
    ma_params = [theta[i, :i] for i in range(1, max_spec.ma_order + 1)]
    sigma2 = v

    out = []
    for i in range(max_spec.ma_order + 1):
        spec = SARIMAXSpecification(ma_order=i)
        p = SARIMAXParams(spec=spec)
        if i == 0:
            p.params = sigma2[i]
        else:
            p.params = np.r_[ma_params[i - 1], sigma2[i]]
        out.append(p)

    # Construct other results
    other_results = Bunch(
        {
            "spec": spec,
        }
    )

    return ARMAEstimationResult(out, other_results)


def _innovations_arma(acov, ar_order, ma_order, m=None):
    r"""
    ARMA estimates from the innovations algorithm at recursion level m

    Parameters
    ----------
    acov : ndarray
        Autocovariances at lags 0, 1, ..., nobs - 1.
    ar_order : int
        Autoregressive order.
    ma_order : int
        Maximum moving average order.
    m : int, optional
        Recursion level. See :func:`innovations` for the default.

    Returns
    -------
    list of SARIMAXParams
        Element ``j`` holds the ARMA(`ar_order`, ``j``) estimates, for
        ``j = 0, ..., ma_order``.

    Notes
    -----
    The coefficients :math:`\theta_{m,j}` estimate the coefficients
    :math:`\psi_j` of the MA(:math:`\infty`) representation of the process,
    which satisfy :math:`\psi_j = \theta_j + \sum_{i=1}^{\min(j, p)} \phi_i
    \psi_{j-i}` with :math:`\psi_0 = 1` and :math:`\theta_j = 0` for
    :math:`j > q`; see [1]_, section 5.1.3. The equations for
    :math:`j = q+1, \dots, q+p` give the AR coefficients and those for
    :math:`j = 1, \dots, q` then give the MA coefficients.

    References
    ----------
    .. [1] Brockwell, Peter J., and Richard A. Davis. 2016.
       Introduction to Time Series and Forecasting. Springer.
    """
    p = ar_order
    nobs = len(acov)
    if m is None:
        m = min(max(17, p + ma_order), nobs - 1)
    m = int_like(m, "m")
    if not p + ma_order <= m < nobs:
        raise ValueError(
            "m must satisfy ar_order + ma_order <= m < nobs, that is"
            f" {p + ma_order} <= m < {nobs}; got {m}."
        )

    theta, v = innovations_algo(acov, nobs=m + 1)
    # psi[j] is theta_{m,j}, with psi[0] = 1. innovations_algo only returns
    # the columns up to the last nonzero autocovariance; theta_{m,j} is zero
    # beyond it.
    psi = np.zeros(p + ma_order + 1)
    psi[0] = 1
    k = min(p + ma_order, theta.shape[1])
    psi[1 : k + 1] = theta[m, :k]
    sigma2 = v[m]

    out = []
    for q in range(ma_order + 1):
        ar_params = np.zeros(0)
        if p > 0:
            # Equations j = q + 1, ..., q + p. Row r and column i (0-based)
            # of the system hold psi_{q+r-i}, which is zero for a negative
            # index.
            column = psi[q : q + p]
            row = np.r_[psi[q::-1], np.zeros(p)][:p]
            ar_params = np.linalg.solve(
                toeplitz(column, row), psi[q + 1 : q + p + 1]
            )
        # theta_j = psi_j - sum_{i=1}^{min(j, p)} phi_i psi_{j-i}, j = 1, ..., q
        ma_params = np.convolve(np.r_[1, -ar_params], psi)[1 : q + 1]

        spec = SARIMAXSpecification(ar_order=p, ma_order=q)
        par = SARIMAXParams(spec=spec)
        par.params = np.r_[ar_params, ma_params, sigma2]
        out.append(par)

    return out


def innovations_mle(
    endog,
    order=(0, 0, 0),
    seasonal_order=(0, 0, 0, 0),
    demean=True,
    enforce_invertibility=True,
    start_params=None,
    minimize_kwargs=None,
    fixed_params=None,
):
    """
    Estimate SARIMA parameters by MLE using innovations algorithm

    Parameters
    ----------
    endog : array_like
        Input time series array.
    order : tuple, optional
        The (p,d,q) order of the model for the number of AR parameters,
        differences, and MA parameters. Default is (0, 0, 0).
    seasonal_order : tuple, optional
        The (P,D,Q,s) order of the seasonal component of the model for the
        AR parameters, differences, MA parameters, and periodicity. Default
        is (0, 0, 0, 0).
    demean : bool, optional
        Whether to estimate and remove the mean from the process prior to
        fitting the SARIMA coefficients. Default is True.
    enforce_invertibility : bool, optional
        Whether or not to transform the MA parameters to enforce invertibility
        in the moving average component of the model. Default is True.
    start_params : array_like, optional
        Initial guess of the solution for the loglikelihood maximization. The
        AR polynomial must be stationary. If `enforce_invertibility=True` the
        MA polynomial must be invertible. If not provided, default starting
        parameters are computed using the Hannan-Rissanen method.
    minimize_kwargs : dict, optional
        Arguments to pass to scipy.optimize.minimize. The default ``maxiter``
        in its ``options`` is 100.

        .. versionchanged:: 0.16.0

           The dictionary and its ``options`` are not changed. ``options``
           with ``maxiter=100`` was added to them.
    fixed_params : dict, optional
        Dictionary of parameter names and fixed values. Keys must be valid
        parameter names as returned by ``SARIMAXSpecification.param_names``
        (e.g., ``{"ar.L1": 0.5}``). Default is None, which fixes no
        parameters.

        .. versionchanged:: 0.16.0

           ``sigma2`` can be fixed. It was an invalid name before.

    Returns
    -------
    ARMAEstimationResult
        A result object with fields:

        parameters : SARIMAXParams object
        other_results : Bunch
            Includes four components: `spec`, containing the
            `SARIMAXSpecification` instance corresponding to the input
            arguments; `minimize_kwargs`, containing any keyword arguments
            passed to `minimize`; `start_params`, containing the
            untransformed starting parameters passed to `minimize`; and
            `minimize_results`, containing the output from `minimize`.

    Notes
    -----
    The primary reference is [1]_, section 5.2.

    Note: we do not include `enforce_stationarity` as an argument, because this
    function requires stationarity.

    The innovations algorithm requires the process to be stationary, and by
    default also requires the MA polynomial to be invertible (this can be
    relaxed with ``enforce_invertibility=False``). When `fixed_params` is
    used, be aware that stationarity (and invertibility) are enforced by
    transforming an unconstrained parameter vector into one that satisfies
    the constraint, and the fixed values are substituted in after this
    transformation. As a result, the final parameter vector is not
    guaranteed to satisfy stationarity/invertibility. One way to avoid this:
    fix the entire AR set or the entire MA set (rather than a partial
    subset), so that the transformation itself only touches the block you're
    not fixing, and stationarity/invertibility of that block is still
    guaranteed.

    TODO: support concentrating out the scale (should be easy: use sigma2=1
          and then compute sigma2=np.sum(u**2 / v) / len(u); would then need to
          redo llf computation in the Cython function).

    TODO: add support for secondary optimization that does not enforce
          stationarity / invertibility, starting from first step's parameters

    .. versionchanged:: 0.16.0

       Complex ``endog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       A ``ConvergenceWarning`` is given when the optimizer does not report
       success.

    References
    ----------
    .. [1] Brockwell, Peter J., and Richard A. Davis. 2016.
       Introduction to Time Series and Forecasting. Springer.
    """
    endog = _check_complex(endog, "endog")
    spec = SARIMAXSpecification(
        endog,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=True,
        enforce_invertibility=enforce_invertibility,
    )
    endog = spec.endog

    fixed_params = {} if fixed_params is None else fixed_params
    spec.validate_fixed_params(fixed_params)
    param_names = spec.param_names
    fixed_ix = np.array(
        [i for i, name in enumerate(param_names) if name in fixed_params],
        dtype=int,
    )
    free_ix = np.array(
        [i for i, name in enumerate(param_names) if name not in fixed_params],
        dtype=int,
    )
    fixed_vals = np.array([fixed_params[param_names[i]] for i in fixed_ix])

    if spec.is_integrated:
        warnings.warn(
            "Provided `endog` series has been differenced to"
            " eliminate integration prior to ARMA parameter"
            " estimation.",
            SpecificationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        endog = diff(
            endog,
            k_diff=spec.diff,
            k_seasonal_diff=spec.seasonal_diff,
            seasonal_periods=spec.seasonal_periods,
        )
    if demean:
        endog = endog - endog.mean()

    p = SARIMAXParams(spec=spec)

    if start_params is None:
        sp = SARIMAXParams(spec=spec)

        # Estimate starting parameters via Hannan-Rissanen
        _hr_result = hannan_rissanen(
            endog, ar_order=spec.ar_order, ma_order=spec.ma_order, demean=False
        )
        hr, hr_results = _hr_result.parameters, _hr_result.other_results
        if spec.seasonal_periods == 0:
            # If no seasonal component, then `hr` gives starting parameters
            sp.params = hr.params
        else:
            # If we do have a seasonal component, estimate starting parameters
            # for the seasonal lags using the residuals from the previous step
            _ = SARIMAXSpecification(
                endog,
                seasonal_order=seasonal_order,
                enforce_stationarity=True,
                enforce_invertibility=enforce_invertibility,
            )

            ar_order = np.array(spec.seasonal_ar_lags) * spec.seasonal_periods
            ma_order = np.array(spec.seasonal_ma_lags) * spec.seasonal_periods
            _seasonal_hr_result = hannan_rissanen(
                hr_results.resid, ar_order=ar_order, ma_order=ma_order, demean=False
            )
            seasonal_hr = _seasonal_hr_result.parameters

            # Set the starting parameters
            sp.ar_params = hr.ar_params
            sp.ma_params = hr.ma_params
            sp.seasonal_ar_params = seasonal_hr.ar_params
            sp.seasonal_ma_params = seasonal_hr.ma_params
            sp.sigma2 = seasonal_hr.sigma2

        # Then, require starting parameters to be stationary and invertible
        if not sp.is_stationary:
            sp.ar_params = [0] * sp.k_ar_params
            sp.seasonal_ar_params = [0] * sp.k_seasonal_ar_params

        if not sp.is_invertible and spec.enforce_invertibility:
            sp.ma_params = [0] * sp.k_ma_params
            sp.seasonal_ma_params = [0] * sp.k_seasonal_ma_params

        start_params = sp.params
    else:
        sp = SARIMAXParams(spec=spec)
        sp.params = start_params
        if not sp.is_stationary:
            raise ValueError(
                "Given starting parameters imply a non-stationary"
                " AR process. Innovations algorithm requires a"
                " stationary process."
            )

        if spec.enforce_invertibility and not sp.is_invertible:
            raise ValueError(
                "Given starting parameters imply a non-invertible"
                " MA process with `enforce_invertibility=True`."
            )

    def obj(params):
        full = np.zeros(len(param_names))
        full[free_ix] = params
        constrained = spec.constrain_params(full)
        constrained[fixed_ix] = fixed_vals
        p.params = constrained

        return -arma_innovations.arma_loglike(
            endog,
            ar_params=-p.reduced_ar_poly.coef[1:],
            ma_params=p.reduced_ma_poly.coef[1:],
            sigma2=p.sigma2,
        )

    # Untransform the starting parameters, retaining only the free indices
    unconstrained_start_params = spec.unconstrain_params(start_params)[free_ix]

    # Perform the minimization. Copies, so that the default maxiter does not
    # change the dictionaries of the caller
    minimize_kwargs = {} if minimize_kwargs is None else dict(minimize_kwargs)
    options = minimize_kwargs.get("options")
    minimize_kwargs["options"] = {} if options is None else dict(options)
    minimize_kwargs["options"].setdefault("maxiter", 100)
    if len(free_ix) > 0:
        minimize_results = minimize(
            obj, unconstrained_start_params, **minimize_kwargs
        )
    else:
        # All parameters are fixed, so there is nothing to minimize
        minimize_results = OptimizeResult(
            x=np.zeros(0),
            fun=obj(np.zeros(0)),
            success=True,
            status=0,
            message="All parameters are fixed.",
            nit=0,
            nfev=1,
        )
    if not minimize_results.success:
        warnings.warn(
            "Maximum likelihood optimization failed to converge:"
            f" {minimize_results.message} Check"
            " `other_results.minimize_results`, or increase `maxiter` in"
            ' `minimize_kwargs["options"]`.',
            ConvergenceWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    # Reverse the transformation to get the optimal parameters
    full = np.zeros(len(param_names))
    full[free_ix] = minimize_results.x
    constrained = spec.constrain_params(full)
    constrained[fixed_ix] = fixed_vals
    p.params = constrained

    # Construct other results
    other_results = Bunch(
        {
            "spec": spec,
            "minimize_results": minimize_results,
            "minimize_kwargs": minimize_kwargs,
            "start_params": start_params,
        }
    )

    return ARMAEstimationResult(p, other_results)
