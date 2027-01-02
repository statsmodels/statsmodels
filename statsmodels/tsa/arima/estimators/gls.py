"""
Feasible generalized least squares for regression with SARIMA errors.

Author: Chad Fulton
License: BSD-3
"""

import warnings

import numpy as np

from statsmodels.regression.linear_model import OLS
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import Bunch, add_constant
from statsmodels.tsa.arima.estimators._base import ARMAEstimationResult
from statsmodels.tsa.arima.estimators.burg import burg
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.arima.estimators.innovations import innovations, innovations_mle
from statsmodels.tsa.arima.estimators.statespace import statespace
from statsmodels.tsa.arima.estimators.yule_walker import yule_walker
from statsmodels.tsa.arima.params import SARIMAXParams
from statsmodels.tsa.arima.specification import SARIMAXSpecification
from statsmodels.tsa.innovations import arma_innovations
from statsmodels.tsa.statespace.tools import diff


def gls(
    endog,
    exog=None,
    order=(0, 0, 0),
    seasonal_order=(0, 0, 0, 0),
    include_constant=None,
    n_iter=None,
    max_iter=50,
    tolerance=1e-8,
    arma_estimator="innovations_mle",
    arma_estimator_kwargs=None,
    fixed_params=None,
):
    """
    Estimate ARMAX parameters by GLS

    Parameters
    ----------
    endog : array_like
        Input time series array.
    exog : array_like, optional
        Array of exogenous regressors. If not included, then the model must not
        include integration and `include_constant` must be True, and then
        `exog` will only include the constant column.
    order : tuple, optional
        The (p,d,q) order of the ARIMA model. Default is (0, 0, 0).
    seasonal_order : tuple, optional
        The (P,D,Q,s) order of the seasonal ARIMA model.
        Default is (0, 0, 0, 0).
    include_constant : bool, optional
        Whether to add a constant term in `exog` if it's not already there.
        The estimate of the constant will then appear as one of the `exog`
        parameters. If `exog` is None, then the constant will represent the
        mean of the process. Default is True if the specified model does not
        include integration and False otherwise.
    n_iter : int, optional
        Optionally iterate feasible GLS a specific number of times. Default is
        to iterate to convergence. If set, this argument overrides the
        `max_iter` and `tolerance` arguments.
    max_iter : int, optional
        Maximum number of feasible GLS iterations. Default is 50. If `n_iter`
        is set, it overrides this argument.
    tolerance : float, optional
        Tolerance for determining convergence of feasible GLS iterations. If
        `n_iter` is set, this argument has no effect.
        Default is 1e-8.
    arma_estimator : str, optional
        The estimator used for estimating the ARMA model. This option should
        not generally be used, unless the default method is failing or is
        otherwise unsuitable. Not all values will be valid, depending on the
        specified model orders (`order` and `seasonal_order`). Possible values
        are:
        * 'innovations_mle' - can be used with any specification
        * 'statespace' - can be used with any specification
        * 'hannan_rissanen' - can be used with any ARMA non-seasonal model
        * 'yule_walker' - only non-seasonal consecutive
          autoregressive (AR) models
        * 'burg' - only non-seasonal, consecutive autoregressive (AR) models
        * 'innovations' - only non-seasonal ARMA models with consecutive
          autoregressive (AR) and moving average (MA) lags.
        The default is 'innovations_mle'.
    arma_estimator_kwargs : dict, optional
        Arguments to pass to the ARMA estimator.
    fixed_params : dict, optional
        Dictionary with names of fixed parameters as keys (e.g., 'const',
        'x1', 'ar.L1', 'ma.L2', 'sigma2'), which correspond to
        ``SARIMAXSpecification.param_names`` of the specification of the
        model, with the constant, if included, named 'const'. Dictionary
        values are the values of the associated fixed parameters. The
        parameters are fixed at these values in all iterations, and the other
        parameters are estimated given them. At least one parameter must be
        free. Default is None, which fixes no parameters. See the Notes for
        the details.

        .. versionadded:: 0.16.0

    Returns
    -------
    ARMAEstimationResult
        A result object with fields:

        parameters : SARIMAXParams object
            Contains the parameter estimates from the final iteration.
        other_results : Bunch
            Additional estimation results with the following components:

            * `spec` - SARIMAXSpecification instance for the input arguments.
            * `params` - SARIMAXParams estimates from each GLS iteration,
              including the initial OLS estimates.
            * `converged` - whether the feasible GLS iterations converged.
              This is None when `n_iter` is specified.
            * `differences` - absolute changes in the exogenous coefficient
              estimates at each iteration.
            * `iterations` - number of feasible GLS iterations performed.
            * `arma_estimator` - estimator used for the ARMA error process.
            * `arma_estimator_kwargs` - keyword arguments passed to the ARMA
              estimator.
            * `arma_results` - ancillary result objects returned by the ARMA
              estimator at each iteration.

    Notes
    -----
    The primary reference is [1]_, section 6.6. In particular, the
    implementation follows the iterative procedure described in section 6.6.2.
    Construction of the transformed variables used to compute the GLS estimator
    described in section 6.6.1 is done via an application of the innovations
    algorithm (rather than explicit construction of the transformation matrix).

    Deterministic terms are treated as exogenous regressors. The
    `include_constant` argument is a convenience for adding an intercept;
    other deterministic terms, such as a linear time trend, can be supplied
    as columns of `exog`. There is no separate trend argument for the ARMA
    error process. The regression absorbs every deterministic term, so at each
    iteration the ARMA estimator is applied to the regression residuals
    without demeaning them or adding another constant.

    Note that if the specified model includes integration, both the `endog` and
    `exog` series will be differenced prior to estimation and a warning will
    be issued to alert the user. In this case, `include_constant=True` is
    not allowed because differencing would eliminate the constant column. A
    constant column supplied in `exog` is eliminated in the same way and makes
    the regression singular. A linear trend supplied in `exog` becomes a
    constant after one difference (regular or seasonal), and its coefficient
    is then the drift per unit of the column, so it can represent drift in an
    ARIMA(p, 1, q) model. After a second difference the column is zero and
    cannot be estimated.

    Fixed regression coefficients are subtracted from `endog`, and from the
    transformed `endog` of each GLS step, and the free coefficients are
    estimated by least squares on the remainder. Fixed AR and MA parameters
    are passed to the ARMA estimator, which must then be 'innovations_mle',
    'statespace' or 'hannan_rissanen'; the other estimators do not support
    fixed parameters. A fixed 'sigma2' is passed to the 'innovations_mle' and
    'statespace' estimators, for which the variance is a parameter of the
    likelihood. The estimates of the other ARMA parameters by the other
    estimators do not depend on it, and the variance in the result is
    replaced by the fixed value. When the ARMA parameters are estimated with
    'innovations_mle', the stationarity of the fixed AR parameters together
    with the free ones is not enforced during the optimization (see the Notes
    of ``innovations_mle``).

    .. versionchanged:: 0.16.0

       Complex ``endog`` and ``exog`` whose imaginary part is 0 are used as real data.
       Previously the complex arithmetic of the ARMA steps could leave small imaginary
       parts, so that the result depended on the BLAS. Complex data with a nonzero
       imaginary part are deprecated and give a ``FutureWarning``. They will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    References
    ----------
    .. [1] Brockwell, Peter J., and Richard A. Davis. 2016.
       Introduction to Time Series and Forecasting. Springer.
    """
    # Complex data whose imaginary part is 0 are real data. Convert them here,
    # since the ARMA steps below can leave imaginary parts of rounding size in
    # complex arithmetic, which depend on the BLAS
    endog = _check_complex(endog, "endog")
    exog = _check_complex(exog, "exog")

    # Handle n_iter
    if n_iter is not None:
        max_iter = n_iter
        tolerance = np.inf

    # Default for include_constant is True if there is no integration and
    # False otherwise
    integrated = order[1] > 0 or seasonal_order[1] > 0
    if include_constant is None:
        include_constant = not integrated
    elif include_constant and integrated:
        raise ValueError("Cannot include a constant in an integrated model.")

    # Handle including the constant (need to do it now so that the constant
    # parameter can be included in the specification as part of `exog`.)
    if include_constant:
        if exog is None:
            exog = np.ones_like(endog)
        else:
            exog = add_constant(exog, has_constant="skip")

    # Create the SARIMAX specification
    spec = SARIMAXSpecification(
        endog, exog=exog, order=order, seasonal_order=seasonal_order
    )
    endog = spec.endog
    exog = spec.exog

    # Handle integration
    if spec.is_integrated:
        # TODO: this is the approach suggested by BD (see Remark 1 in
        # section 6.6.2 and Example 6.6.3), but maybe there are some cases
        # where we don't want to force this behavior on the user?
        warnings.warn(
            "Provided `endog` and `exog` series have been"
            " differenced to eliminate integration prior to GLS"
            " parameter estimation.",
            SpecificationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        endog = diff(
            endog,
            k_diff=spec.diff,
            k_seasonal_diff=spec.seasonal_diff,
            seasonal_periods=spec.seasonal_periods,
        )
        exog = diff(
            exog,
            k_diff=spec.diff,
            k_seasonal_diff=spec.seasonal_diff,
            seasonal_periods=spec.seasonal_periods,
        )
    augmented = np.c_[endog, exog]

    # Validate arma_estimator
    spec.validate_estimator(arma_estimator)
    if arma_estimator_kwargs is None:
        arma_estimator_kwargs = {}

    # Validate and split the fixed parameters. The fixed regression
    # coefficients are handled here, while the fixed ARMA parameters and the
    # fixed variance are handled by the ARMA estimator.
    fixed_params = {} if fixed_params is None else fixed_params
    spec.validate_fixed_params(fixed_params)
    if len(fixed_params) == spec.k_params:
        raise ValueError(
            "At least one parameter must be free, but all parameters are"
            " fixed."
        )
    fixed_values, is_fixed = spec.split_fixed_params(fixed_params)
    exog_is_fixed = is_fixed["exog_params"]
    exog_fixed_values = fixed_values["exog_params"]
    fixed_sigma2 = fixed_values["sigma2"]
    fixed_arma_params = {
        name: value
        for name, value in fixed_params.items()
        if name not in spec.exog_names and name != "sigma2"
    }
    if fixed_arma_params and arma_estimator not in (
        "innovations_mle",
        "statespace",
        "hannan_rissanen",
    ):
        raise ValueError(
            f'The arma_estimator "{arma_estimator}" does not support fixed'
            " AR or MA parameters. Use 'innovations_mle', 'statespace' or"
            " 'hannan_rissanen'."
        )
    # The parameters that the ARMA estimator fixes. The variance is not a
    # parameter of the other estimators (see the Notes).
    estimator_fixed_params = dict(fixed_arma_params)
    if fixed_sigma2 is not None and arma_estimator in (
        "innovations_mle",
        "statespace",
    ):
        estimator_fixed_params["sigma2"] = fixed_sigma2
    arma_kwargs = dict(arma_estimator_kwargs)
    if estimator_fixed_params:
        if "fixed_params" in arma_kwargs:
            raise ValueError(
                "fixed_params cannot be given in both arma_estimator_kwargs"
                " and the fixed_params argument."
            )
        arma_kwargs["fixed_params"] = estimator_fixed_params

    def _regress(y, x):
        # Least squares of y on x for the free coefficients, given the fixed
        # coefficients. Returns all coefficients and the residual variance.
        params = np.zeros(x.shape[1])
        params[exog_is_fixed] = exog_fixed_values
        if np.all(exog_is_fixed):
            return params, np.mean((y - x @ params) ** 2)
        y = y - x[:, exog_is_fixed] @ exog_fixed_values
        res = OLS(y, x[:, ~exog_is_fixed]).fit()
        params[~exog_is_fixed] = res.params
        return params, res.scale

    # Step 1: OLS
    exog_params, scale = _regress(endog, exog)
    resid = endog - np.dot(exog, exog_params)

    # 0th iteration parameters
    p = SARIMAXParams(spec=spec)
    p.exog_params = exog_params
    if spec.max_ar_order > 0:
        p.ar_params = np.zeros(spec.k_ar_params)
    if spec.max_seasonal_ar_order > 0:
        p.seasonal_ar_params = np.zeros(spec.k_seasonal_ar_params)
    if spec.max_ma_order > 0:
        p.ma_params = np.zeros(spec.k_ma_params)
    if spec.max_seasonal_ma_order > 0:
        p.seasonal_ma_params = np.zeros(spec.k_seasonal_ma_params)
    p.sigma2 = scale if fixed_sigma2 is None else fixed_sigma2

    ar_params = p.ar_params
    seasonal_ar_params = p.seasonal_ar_params
    ma_params = p.ma_params
    seasonal_ma_params = p.seasonal_ma_params
    sigma2 = p.sigma2

    # Step 2 - 4: iterate feasible GLS to convergence
    arma_results = [None]
    differences = [None]
    parameters = [p]
    converged = False if n_iter is None else None
    i = 0

    def _check_arma_estimator_kwargs(kwargs, method):
        if kwargs:
            raise ValueError(f"arma_estimator_kwargs not supported for method {method}")

    for i in range(1, max_iter + 1):
        prev = exog_params

        # Step 2: ARMA
        if arma_estimator == "yule_walker":
            _arma_result = yule_walker(
                resid, ar_order=spec.ar_order, demean=False, **arma_estimator_kwargs
            )
            p_arma, res_arma = _arma_result.parameters, _arma_result.other_results
        elif arma_estimator == "burg":
            _check_arma_estimator_kwargs(arma_estimator_kwargs, "burg")
            _arma_result = burg(resid, ar_order=spec.ar_order, demean=False)
            p_arma, res_arma = _arma_result.parameters, _arma_result.other_results
        elif arma_estimator == "innovations":
            _arma_result = innovations(
                resid,
                ar_order=spec.ar_order,
                ma_order=spec.ma_order,
                demean=False,
                **arma_estimator_kwargs,
            )
            out, res_arma = _arma_result.parameters, _arma_result.other_results
            p_arma = out[-1]
        elif arma_estimator == "hannan_rissanen":
            _arma_result = hannan_rissanen(
                resid,
                ar_order=spec.ar_order,
                ma_order=spec.ma_order,
                demean=False,
                **arma_kwargs,
            )
            p_arma, res_arma = _arma_result.parameters, _arma_result.other_results
        else:
            # For later iterations, use a "warm start" for parameter estimates
            # (speeds up estimation and convergence)
            start_params = (
                None
                if i == 1
                else np.r_[
                    ar_params, ma_params, seasonal_ar_params, seasonal_ma_params, sigma2
                ]
            )
            # Note: in each case, we do not pass in the order of integration
            # since we have already differenced the series
            tmp_order = (spec.order[0], 0, spec.order[2])
            tmp_seasonal_order = (
                spec.seasonal_order[0],
                0,
                spec.seasonal_order[2],
                spec.seasonal_order[3],
            )
            if arma_estimator == "innovations_mle":
                _arma_result = innovations_mle(
                    resid,
                    order=tmp_order,
                    seasonal_order=tmp_seasonal_order,
                    demean=False,
                    start_params=start_params,
                    **arma_kwargs,
                )
            else:
                _arma_result = statespace(
                    resid,
                    order=tmp_order,
                    seasonal_order=tmp_seasonal_order,
                    include_constant=False,
                    start_params=start_params,
                    **arma_kwargs,
                )
            p_arma = _arma_result.parameters
            res_arma = _arma_result.other_results

        ar_params = p_arma.ar_params
        seasonal_ar_params = p_arma.seasonal_ar_params
        ma_params = p_arma.ma_params
        seasonal_ma_params = p_arma.seasonal_ma_params
        sigma2 = p_arma.sigma2 if fixed_sigma2 is None else fixed_sigma2
        arma_results.append(res_arma)

        # Step 3: GLS
        # Compute transformed variables that satisfy OLS assumptions
        # Note: In section 6.1.1 of Brockwell and Davis (2016), these
        # transformations are developed as computed by left multiplication
        # by a matrix T. However, explicitly constructing T and then
        # performing the left-multiplications does not scale well when nobs is
        # large. Instead, we can retrieve the transformed variables as the
        # residuals of the innovations algorithm (the `normalize=True`
        # argument applies a Prais-Winsten-type normalization to the first few
        # observations to ensure homoskedasticity). Brockwell and Davis
        # mention that they also take this approach in practice.

        # GH-6540: AR must be stationary

        if not p_arma.is_stationary:
            raise ValueError(
                "Roots of the autoregressive parameters indicate that data is "
                "non-stationary. GLS cannot be used with non-stationary "
                "parameters. You should consider differencing the model data "
                "or applying a nonlinear transformation (e.g., natural log)."
            )
        # Expand sparse lags and combine seasonal and nonseasonal factors
        # before whitening with the innovations algorithm.
        tmp, _ = arma_innovations.arma_innovations(
            augmented,
            ar_params=-p_arma.reduced_ar_poly.coef[1:],
            ma_params=p_arma.reduced_ma_poly.coef[1:],
            normalize=True,
        )
        u = tmp[:, 0]
        x = tmp[:, 1:]

        # OLS on transformed variables
        exog_params, _ = _regress(u, x)
        resid = endog - np.dot(exog, exog_params)

        # Construct the parameter vector for the iteration
        p = SARIMAXParams(spec=spec)
        p.exog_params = exog_params
        if spec.max_ar_order > 0:
            p.ar_params = ar_params
        if spec.max_seasonal_ar_order > 0:
            p.seasonal_ar_params = seasonal_ar_params
        if spec.max_ma_order > 0:
            p.ma_params = ma_params
        if spec.max_seasonal_ma_order > 0:
            p.seasonal_ma_params = seasonal_ma_params
        p.sigma2 = sigma2
        parameters.append(p)

        # Check for convergence
        difference = np.abs(exog_params - prev)
        differences.append(difference)
        if n_iter is None and np.all(difference < tolerance):
            converged = True
            break
    else:
        if n_iter is None:
            warnings.warn(
                f"Feasible GLS failed to converge in {max_iter} iterations."
                " Consider increasing the maximum number of"
                " iterations using the `max_iter` argument or"
                " reducing the required tolerance using the"
                " `tolerance` argument.",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    # Construct final results
    p = parameters[-1]
    other_results = Bunch(
        {
            "spec": spec,
            "params": parameters,
            "converged": converged,
            "differences": differences,
            "iterations": i,
            "arma_estimator": arma_estimator,
            "arma_estimator_kwargs": arma_estimator_kwargs,
            "arma_results": arma_results,
        }
    )

    return ARMAEstimationResult(p, other_results)
