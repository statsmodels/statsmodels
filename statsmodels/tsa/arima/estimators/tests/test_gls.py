from contextlib import nullcontext
import copy
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy.linalg import toeplitz
from scipy.signal import lfilter

from statsmodels.datasets import macrodata
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    SpecificationWarning,
)
from statsmodels.tsa.arima.datasets.brockwell_davis_2002 import lake, oshorts, sbl
from statsmodels.tsa.arima.estimators.gls import gls
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.arima.estimators.innovations import (
    innovations,
    innovations_mle,
)
from statsmodels.tsa.arima_process import arma_acovf
from statsmodels.tsa.statespace.sarimax import SARIMAX


@pytest.mark.parametrize("arma_estimator", ["innovations_mle", "statespace"])
@pytest.mark.parametrize("component", ["ar", "ma"])
@pytest.mark.parametrize("lag, seasonal", [(1, False), (2, False), (4, True)])
def test_gls_whitening_lags(arma_estimator, component, lag, seasonal):
    # Compare one feasible GLS step with the closed-form matrix estimator.
    # For an AR process with just lag s, gamma(k*s) = phi**k / (1-phi**2)
    # and all other autocovariances are zero (unit innovation variance).
    # For an MA process with just lag s, gamma(0) = 1 + theta**2,
    # gamma(s) = theta, and all other autocovariances are zero.
    rng = np.random.default_rng(24680)
    nobs = 80
    innovations = rng.standard_normal(nobs + 200)
    errors = innovations.copy()
    for t in range(lag, len(errors)):
        previous = errors if component == "ar" else innovations
        errors[t] += 0.6 * previous[t - lag]
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = exog @ np.array([2.0, 0.7]) + errors[-nobs:]

    order = (0, 0, 0)
    seasonal_order = (0, 0, 0, 0)
    if seasonal:
        seasonal_order = (1, 0, 0, lag) if component == "ar" else (0, 0, 1, lag)
    else:
        order = ([lag], 0, 0) if component == "ar" else (0, 0, [lag])

    result = gls(
        endog,
        exog,
        order=order,
        seasonal_order=seasonal_order,
        arma_estimator=arma_estimator,
        n_iter=1,
    )
    prefix = "seasonal_" if seasonal else ""
    coefficient = getattr(result.parameters, f"{prefix}{component}_params")[0]
    autocovariances = np.zeros(nobs)
    if component == "ar":
        autocovariances[::lag] = (
            coefficient ** np.arange(len(autocovariances[::lag]))
            / (1 - coefficient**2)
        )
    else:
        autocovariances[0] = 1 + coefficient**2
        autocovariances[lag] = coefficient
    covariance = toeplitz(autocovariances)
    precision_exog = np.linalg.solve(covariance, exog)
    precision_endog = np.linalg.solve(covariance, endog)
    expected = np.linalg.solve(exog.T @ precision_exog, exog.T @ precision_endog)

    assert_allclose(result.parameters.exog_params, expected, rtol=1e-10, atol=1e-10)


def _lag_polynomial(lags, coefficients, period, sign):
    # Coefficients of 1 + sign * sum_j coefficients[j] * L**(period * lags[j]),
    # where sign is -1 for an AR and +1 for an MA polynomial. `lags` is an int
    # (all lags up to it) or a list of lags, as in the `order` argument.
    lags = list(range(1, lags + 1)) if isinstance(lags, int) else list(lags)
    if len(lags) == 0:
        return np.ones(1)
    polynomial = np.zeros(period * max(lags) + 1)
    polynomial[0] = 1.0
    polynomial[period * np.array(lags)] = sign * np.asarray(coefficients)
    return polynomial


def _difference(x, k_diff, k_seasonal_diff, period):
    for _ in range(k_diff):
        x = x[1:] - x[:-1]
    for _ in range(k_seasonal_diff):
        x = x[period:] - x[:-period]
    return x


_PRODUCT_SPECS = [
    # Non-seasonal and seasonal factors in the same polynomial
    ((1, 0, 0), (1, 0, 0, 4)),
    ((0, 0, 1), (0, 0, 1, 4)),
    ((1, 0, 1), (1, 0, 1, 4)),
    (([2], 0, 0), (1, 0, 0, 3)),
    # Differencing: D=1 alone, D=1 with an AR factor, and d=1
    ((0, 0, 0), (0, 1, 1, 4)),
    ((1, 0, 0), (0, 1, 1, 4)),
    ((1, 1, 0), (0, 0, 1, 4)),
]


@pytest.mark.parametrize(
    "order, seasonal_order, arma_estimator",
    [
        pytest.param(
            order,
            seasonal_order,
            arma_estimator,
            id=f"{arma_estimator}-{order}x{seasonal_order}",
        )
        for arma_estimator in ["innovations_mle", "statespace"]
        for order, seasonal_order in _PRODUCT_SPECS
    ]
    # Hannan-Rissanen does not support seasonal terms; sparse lags only
    + [
        pytest.param(
            ([2], 0, [2]),
            (0, 0, 0, 0),
            "hannan_rissanen",
            id="hannan_rissanen-([2], 0, [2])x(0, 0, 0, 0)",
        )
    ],
)
def test_gls_whitening_polynomial_products(order, seasonal_order, arma_estimator):
    # The reference does not use the innovations algorithm of the estimator.
    # The data and the regressors are differenced here (differencing is not
    # part of the whitening polynomials), the AR and MA polynomials of the
    # differenced error process are the products (np.convolve) of the
    # non-seasonal and the seasonal factors built from the parameters that
    # the estimator found, the autocovariances come from arma_acovf, and the
    # GLS normal equations are solved with np.linalg.solve.
    rng = np.random.default_rng(13579)
    nobs = 80
    k_diff, k_seasonal_diff, period = order[1], seasonal_order[1], seasonal_order[3]

    # Simulate regression errors with all ARMA coefficients nonzero (0.5 for
    # AR, 0.4 for MA), integrated if there is differencing
    ar = np.convolve(
        _lag_polynomial(order[0], 0.5, 1, -1),
        _lag_polynomial(seasonal_order[0], 0.5, period, -1),
    )
    ma = np.convolve(
        _lag_polynomial(order[2], 0.4, 1, 1),
        _lag_polynomial(seasonal_order[2], 0.4, period, 1),
    )
    integration = np.ones(1)
    for _ in range(k_diff):
        integration = np.convolve(integration, [1.0, -1.0])
    for _ in range(k_seasonal_diff):
        seasonal_difference = np.zeros(period + 1)
        seasonal_difference[[0, -1]] = [1.0, -1.0]
        integration = np.convolve(integration, seasonal_difference)
    innovations = rng.standard_normal(nobs + 200)
    stationary = lfilter(ma, ar, innovations)[200:]
    errors = lfilter([1.0], integration, stationary)
    exog = rng.standard_normal((nobs, 2))
    endog = exog @ np.array([0.7, -0.4]) + errors

    integrated = k_diff + k_seasonal_diff > 0
    with pytest.warns(SpecificationWarning) if integrated else nullcontext():
        result = gls(
            endog,
            exog,
            order=order,
            seasonal_order=seasonal_order,
            include_constant=False,
            arma_estimator=arma_estimator,
            n_iter=1,
        )
    params = result.parameters
    ar_poly = np.convolve(
        _lag_polynomial(order[0], params.ar_params, 1, -1),
        _lag_polynomial(seasonal_order[0], params.seasonal_ar_params, period, -1),
    )
    ma_poly = np.convolve(
        _lag_polynomial(order[2], params.ma_params, 1, 1),
        _lag_polynomial(seasonal_order[2], params.seasonal_ma_params, period, 1),
    )

    endog_diff = _difference(endog, k_diff, k_seasonal_diff, period)
    exog_diff = np.column_stack(
        [_difference(col, k_diff, k_seasonal_diff, period) for col in exog.T]
    )
    covariance = toeplitz(arma_acovf(ar_poly, ma_poly, nobs=len(endog_diff)))
    precision_exog = np.linalg.solve(covariance, exog_diff)
    precision_endog = np.linalg.solve(covariance, endog_diff)
    expected = np.linalg.solve(
        exog_diff.T @ precision_exog, exog_diff.T @ precision_endog
    )

    assert_allclose(params.exog_params, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.low_precision(
    "Test against Example 6.6.1 in Brockwell and Davis (2016)"
)
def test_brockwell_davis_example_661():
    endog = oshorts.copy()
    exog = np.ones_like(endog)

    # Here we restrict the iterations to 1 and test against the values in the
    # text (set tolerance=1 to suppress to warning that it didn't converge)
    res = gls(endog, exog, order=(0, 0, 1), max_iter=1, tolerance=1).parameters
    assert_allclose(res.exog_params, -4.745, atol=1e-3)
    assert_allclose(res.ma_params, -0.818, atol=1e-3)
    assert_allclose(res.sigma2, 2041, atol=1)

    # Here we do not restrict the iterations and test against the values in
    # the last row of Table 6.2 (note: this table does not report sigma2)
    res = gls(endog, exog, order=(0, 0, 1)).parameters
    assert_allclose(res.exog_params, -4.780, atol=1e-3)
    assert_allclose(res.ma_params, -0.848, atol=1e-3)


@pytest.mark.low_precision(
    "Test against Example 6.6.2 in Brockwell and Davis (2016)"
)
def test_brockwell_davis_example_662():
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    res = gls(endog, exog, order=(2, 0, 0)).parameters

    # Parameter values taken from Table 6.3 row 2, except for sigma2 and the
    # last digit of the exog_params[0], which were given in the text
    assert_allclose(res.exog_params, [10.091, -0.0216], atol=1e-3)
    assert_allclose(res.ar_params, [1.005, -0.291], atol=1e-3)
    assert_allclose(res.sigma2, 0.4571, atol=1e-3)


@pytest.mark.slow
@pytest.mark.low_precision(
    "Test against Example 6.6.3 in Brockwell and Davis (2016)"
)
def test_brockwell_davis_example_663():
    endog = sbl.diff(12).iloc[12:]
    exog = (sbl.index > "1983-01-01").astype(float)
    exog = pd.Series(exog, index=sbl.index).diff(12).iloc[12:]

    book_exog = -328.45
    book_exog_se = 49.41
    book_ma = [0.219, 0.098, 0.031, 0.064, 0.069, 0.111,
               0.081, 0.057, 0.092, -0.028, 0.183, -0.627]
    book_sigma2 = 12581

    # Use a fixed number of iterations, since the number needed to converge
    # depends on the versions of NumPy and SciPy
    res = gls(
        endog, exog, order=(0, 0, 12), include_constant=False, n_iter=10
    ).parameters

    # The book's estimates are rounded and are not the exact MLE (see the
    # log-likelihoods below), so the tolerances are wider than the rounding:
    # the level shift is compared relative to its standard error, and the MA
    # parameters differ from the book by up to 0.016
    assert_allclose(res.exog_params, book_exog, atol=0.2 * book_exog_se)
    assert_allclose(res.ma_params, book_ma, atol=2e-2)
    assert_allclose(res.sigma2, book_sigma2, rtol=5e-3)

    mod = SARIMAX(endog, exog=exog, order=(0, 0, 12))
    llf_gls = mod.loglike(np.r_[res.exog_params, res.ma_params, res.sigma2])
    llf_book = mod.loglike(np.r_[book_exog, book_ma, book_sigma2])
    assert llf_gls >= llf_book
    # Maximized log-likelihood from R: arima(endog, order=c(0, 0, 12),
    # xreg=exog, include.mean=FALSE, method="ML"). The atol allows for the two
    # optimizers stopping at slightly different points near the maximum
    assert_allclose(llf_gls, -668.565248, atol=1e-3)


def test_integrated():
    # Get the lake data
    endog1 = lake.copy()
    exog1 = np.c_[np.ones_like(endog1), np.arange(1, len(endog1) + 1) * 1.0]

    endog2 = np.r_[0, np.cumsum(endog1)]
    exog2 = np.c_[[0, 0], np.cumsum(exog1, axis=0).T].T

    # Estimate without integration
    p1 = gls(endog1, exog1, order=(1, 0, 0)).parameters

    # Estimate with integration
    with pytest.warns(UserWarning, match="Provided `endog` and `exog"):
        p2 = gls(endog2, exog2, order=(1, 1, 0)).parameters

    assert_allclose(p1.params, p2.params)


def test_integrated_invalid():
    # Test for invalid versions of integrated model
    # - include_constant=True is invalid if integration is present
    endog = lake.copy()
    exog = np.arange(1, len(endog) + 1) * 1.0
    with pytest.raises(ValueError):
        gls(endog, exog, order=(1, 1, 0), include_constant=True)


def test_results():
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    # Test for results output
    _result = gls(endog, exog, order=(1, 0, 0))
    p, res = _result.parameters, _result.other_results

    assert ("params" in res)
    assert ("converged" in res)
    assert ("differences" in res)
    assert ("iterations" in res)
    assert ("arma_estimator" in res)
    assert ("arma_results" in res)

    assert (res.converged)
    assert (res.iterations > 0)
    assert_equal(res.arma_estimator, "innovations_mle")
    assert_equal(len(res.params), res.iterations + 1)
    assert_equal(len(res.differences), res.iterations + 1)
    assert_equal(len(res.arma_results), res.iterations + 1)
    assert_equal(res.params[-1], p)


def test_iterations():
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    # Test for n_iter usage
    res = gls(endog, exog, order=(1, 0, 0), n_iter=1).other_results
    assert_equal(res.iterations, 1)
    assert_equal(res.converged, None)


def test_misc():
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    # Test for warning if iterations fail to converge
    with pytest.warns(UserWarning, match="Feasible GLS failed to converg"):
        gls(endog, exog, order=(2, 0, 0), max_iter=0)


@pytest.mark.todo("Low priority: test full GLS against another package")
@pytest.mark.smoke
def test_alternate_arma_estimators_valid():
    # Test that we can use (valid) alternate ARMA estimators
    # Note that this does not test the results of the alternative estimators,
    # and so it is labeled as a smoke test / TODO. However, assuming those
    # estimators are tested elsewhere, the main testable concern from their
    # inclusion in the feasible GLS step is that produce results at all.
    # Thus, for example, we specify n_iter=1, and ignore the actual results.
    # Nonetheless, it would be good to test against another package.

    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    res_yw = gls(
        endog, exog=exog, order=(1, 0, 0), arma_estimator="yule_walker", n_iter=1
    ).other_results
    assert_equal(res_yw.arma_estimator, "yule_walker")

    res_b = gls(endog, exog=exog, order=(1, 0, 0), arma_estimator="burg", n_iter=1).other_results
    assert_equal(res_b.arma_estimator, "burg")

    res_i = gls(
        endog, exog=exog, order=(0, 0, 1), arma_estimator="innovations", n_iter=1
    ).other_results
    assert_equal(res_i.arma_estimator, "innovations")

    res_hr = gls(
        endog, exog=exog, order=(1, 0, 1), arma_estimator="hannan_rissanen", n_iter=1
    ).other_results
    assert_equal(res_hr.arma_estimator, "hannan_rissanen")

    res_ss = gls(
        endog, exog=exog, order=(1, 0, 1), arma_estimator="statespace", n_iter=1
    ).other_results
    assert_equal(res_ss.arma_estimator, "statespace")

    # Finally, default method is innovations
    res_imle = gls(endog, exog=exog, order=(1, 0, 1), n_iter=1).other_results
    assert_equal(res_imle.arma_estimator, "innovations_mle")


def test_alternate_arma_estimators_invalid():
    # Test that specifying an invalid ARMA estimators raises an error
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    # Test for invalid estimator
    with pytest.raises(ValueError):
        gls(
            endog,
            exog,
            order=(0, 0, 1),
            arma_estimator="invalid_estimator",
        )

    # Yule-Walker, Burg can only handle consecutive AR
    with pytest.raises(ValueError):
        gls(endog, exog, order=(0, 0, 1), arma_estimator="yule_walker")
    with pytest.raises(ValueError):
        gls(
            endog,
            exog,
            order=(0, 0, 0),
            seasonal_order=(1, 0, 0, 4),
            arma_estimator="yule_walker",
        )
    with pytest.raises(ValueError):
        gls(endog, exog, order=([0, 1], 0, 0), arma_estimator="yule_walker")

    with pytest.raises(ValueError):
        gls(endog, exog, order=(0, 0, 1), arma_estimator="burg")
    with pytest.raises(ValueError):
        gls(
            endog,
            exog,
            order=(0, 0, 0),
            seasonal_order=(1, 0, 0, 4),
            arma_estimator="burg",
        )
    with pytest.raises(ValueError):
        gls(endog, exog, order=([0, 1], 0, 0), arma_estimator="burg")

    # Innovations can only handle consecutive AR and MA
    with pytest.raises(ValueError, match="non-consecutive autoregressive"):
        gls(endog, exog, order=([0, 1], 0, 0), arma_estimator="innovations")
    with pytest.raises(ValueError):
        gls(
            endog,
            exog,
            order=(0, 0, 0),
            seasonal_order=(0, 0, 1, 4),
            arma_estimator="innovations",
        )
    with pytest.raises(ValueError):
        gls(endog, exog, order=(0, 0, [0, 1]), arma_estimator="innovations")

    # Hannan-Rissanen can't handle seasonal components
    with pytest.raises(ValueError):
        gls(
            endog,
            exog,
            order=(0, 0, 0),
            seasonal_order=(0, 0, 1, 4),
            arma_estimator="hannan_rissanen",
        )


def test_arma_kwargs():
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]

    # Test with the default method for scipy.optimize.minimize (BFGS)
    res1_imle = gls(endog, exog=exog, order=(1, 0, 1), n_iter=1).other_results
    assert_equal(res1_imle.arma_estimator_kwargs, {})
    assert_equal(
        res1_imle.arma_results[1].minimize_results.message,
        "Optimization terminated successfully.",
    )

    # Now specify a different method (L-BFGS-B)
    arma_estimator_kwargs = {"minimize_kwargs": {"method": "L-BFGS-B"}}
    res2_imle = gls(
        endog,
        exog=exog,
        order=(1, 0, 1),
        n_iter=1,
        arma_estimator_kwargs=arma_estimator_kwargs,
    ).other_results
    assert_equal(res2_imle.arma_estimator_kwargs, arma_estimator_kwargs)
    msg = res2_imle.arma_results[1].minimize_results.message
    if isinstance(msg, bytes):
        msg = msg.decode("utf-8")
    assert msg.startswith("CONVERGENCE: REL")
    assert msg.endswith("FACTR*EPSMCH")


@pytest.mark.parametrize("arma_estimator", ["burg"])
def test_gls_arma_estimator_kwargs_not_supported(arma_estimator):
    rng = np.random.default_rng(20261133)
    endog = rng.standard_normal(100)
    exog = rng.standard_normal((100, 1))
    order = (1, 0, 0)
    with pytest.raises(ValueError, match="arma_estimator_kwargs not supported"):
        gls(
            endog,
            exog,
            order=order,
            arma_estimator=arma_estimator,
            arma_estimator_kwargs={"demean": False},
        )


def test_gls_innovations_arma():
    # The first iteration fits the ARMA model to the OLS residuals with the
    # innovations estimator, passing it `arma_estimator_kwargs`
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]
    res = gls(
        endog,
        exog,
        order=(1, 0, 1),
        arma_estimator="innovations",
        arma_estimator_kwargs={"m": 10},
        n_iter=1,
    ).other_results

    resid = endog - exog @ np.linalg.lstsq(exog, endog, rcond=None)[0]
    desired = innovations(
        resid, ar_order=1, ma_order=1, demean=False, m=10
    ).parameters[-1]
    actual = res.params[1]
    assert_allclose(actual.ar_params, desired.ar_params)
    assert_allclose(actual.ma_params, desired.ma_params)
    assert_allclose(actual.sigma2, desired.sigma2)
    assert_equal(res.arma_results[1].spec.order, (1, 0, 1))


@pytest.mark.parametrize(
    "form", ["list", "tuple", "series", "column", "dataframe", "integer"]
)
def test_gls_input_forms(form):
    # endog is documented as array_like: every form of a 1-D series gives the
    # estimates of the ndarray
    from statsmodels.tsa.tests._contract import series_forms

    rng = np.random.default_rng(20261134)
    x = rng.standard_normal(200).cumsum()
    exog = rng.standard_normal((200, 2))
    if form == "integer":
        x = np.round(4 * x)
        endog = x.astype(np.int64)
    else:
        endog = series_forms(x)[form]
    p, _ = gls(endog, exog, order=(1, 0, 0), arma_estimator="yule_walker")
    expected, _ = gls(x, exog, order=(1, 0, 0), arma_estimator="yule_walker")
    assert_allclose(p.params, expected.params, rtol=1e-12)


@pytest.mark.parametrize(
    "arma_estimator, arma_estimator_kwargs",
    [
        ("innovations_mle", {"minimize_kwargs": {"method": "BFGS"}}),
        ("innovations_mle", {"minimize_kwargs": {"options": {"gtol": 1e-6}}}),
        ("statespace", {"fit_kwargs": {"maxiter": 100}}),
    ],
)
def test_arma_estimator_kwargs_unchanged(arma_estimator, arma_estimator_kwargs):
    # The ARMA estimators added options with maxiter, or disp=0, to the
    # dictionaries nested in arma_estimator_kwargs
    endog = lake.copy()
    exog = np.c_[np.ones_like(endog), np.arange(1, len(endog) + 1) * 1.0]
    original = copy.deepcopy(arma_estimator_kwargs)
    kwargs = {
        "exog": exog,
        "order": (1, 0, 1),
        "arma_estimator": arma_estimator,
        "arma_estimator_kwargs": arma_estimator_kwargs,
    }
    # The fits of the later iterations start at the optimum of the earlier
    # ones, where the line search of L-BFGS-B can fail depending on rounding
    # (on Pyodide), with a ConvergenceWarning. The test is about the options.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        p, _ = gls(endog, **kwargs)
        assert arma_estimator_kwargs == original
        p2, _ = gls(endog, **kwargs)
    assert arma_estimator_kwargs == original
    # Two runs of the optimizer can differ by rounding, for example on macOS
    assert_allclose(p2.params, p.params, rtol=1e-5)


def _fixed_params_data(nobs=80, seed=97531):
    rng = np.random.default_rng(seed)
    exog = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 2))])
    innovations = rng.standard_normal(nobs + 200)
    errors = lfilter([1.0, 0.4], [1.0, -0.5], innovations)[200:]
    endog = exog @ np.array([2.0, 0.7, -0.4]) + errors
    return endog, exog


@pytest.mark.parametrize("arma_estimator", ["innovations_mle", "statespace"])
@pytest.mark.parametrize(
    "order, seasonal_order, fixed_arma",
    [
        ((1, 0, 1), (0, 0, 0, 0), {"ar.L1": 0.5}),
        ((1, 0, 1), (0, 0, 0, 0), {"ma.L1": 0.3, "sigma2": 2.0}),
        ((1, 0, 1), (0, 0, 0, 0), {"ar.L1": 0.5, "ma.L1": 0.3, "sigma2": 2.0}),
        (([2], 0, 0), (0, 0, 0, 0), {"ar.L2": 0.5}),
        ((1, 0, 0), (1, 0, 0, 4), {"ar.S.L4": 0.3}),
        ((1, 0, 0), (0, 1, 1, 4), {"ar.L1": 0.4}),
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "fixed_exog", [{}, {"x1": 0.7}, {"const": 2.0, "x2": -0.4}], ids=str
)
def test_fixed_params_closed_form(
    arma_estimator, order, seasonal_order, fixed_arma, fixed_exog
):
    # One GLS step with fixed parameters. The reference does not use the
    # innovations algorithm: it builds the covariance matrix from the ARMA
    # parameters that the estimator found, which must include the fixed ones,
    # and solves the normal equations for the free regression coefficients,
    # given the fixed ones, as in test_gls_whitening_polynomial_products.
    endog, exog = _fixed_params_data()
    period = seasonal_order[3]
    k_diff, k_seasonal_diff = order[1], seasonal_order[1]
    fixed_params = {**fixed_arma, **fixed_exog}
    integrated = k_diff + k_seasonal_diff > 0
    if integrated:
        # The constant is removed by differencing
        exog = exog[:, 1:]
        fixed_params = {k: v for k, v in fixed_params.items() if k != "const"}
    with pytest.warns(SpecificationWarning) if integrated else nullcontext():
        result = gls(
            endog,
            exog,
            order=order,
            seasonal_order=seasonal_order,
            include_constant=False,
            arma_estimator=arma_estimator,
            n_iter=1,
            fixed_params=fixed_params,
        )
    p = result.parameters
    names = result.other_results.spec.param_names
    for name, value in fixed_params.items():
        assert_allclose(p.params[names.index(name)], value, rtol=1e-12)

    ar_poly = np.convolve(
        _lag_polynomial(order[0], p.ar_params, 1, -1),
        _lag_polynomial(seasonal_order[0], p.seasonal_ar_params, period, -1),
    )
    ma_poly = np.convolve(
        _lag_polynomial(order[2], p.ma_params, 1, 1),
        _lag_polynomial(seasonal_order[2], p.seasonal_ma_params, period, 1),
    )
    endog_diff = _difference(endog, k_diff, k_seasonal_diff, period)
    exog_diff = np.column_stack(
        [_difference(col, k_diff, k_seasonal_diff, period) for col in exog.T]
    )
    exog_names = result.other_results.spec.exog_names
    is_fixed = np.array([name in fixed_params for name in exog_names])
    fixed_values = np.array([fixed_params[n] for n in exog_names if n in fixed_params])
    covariance = toeplitz(arma_acovf(ar_poly, ma_poly, nobs=len(endog_diff)))
    adjusted = endog_diff - exog_diff[:, is_fixed] @ fixed_values
    free = exog_diff[:, ~is_fixed]
    expected = np.linalg.solve(
        free.T @ np.linalg.solve(covariance, free),
        free.T @ np.linalg.solve(covariance, adjusted),
    )
    assert_allclose(p.exog_params[~is_fixed], expected, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("arma_estimator", ["innovations_mle", "statespace"])
@pytest.mark.parametrize(
    "order, seasonal_order, fixed_params",
    [
        ((1, 0, 1), (0, 0, 0, 0), {"x1": 0.7}),
        ((1, 0, 1), (0, 0, 0, 0), {"ar.L1": 0.5}),
        ((1, 0, 1), (0, 0, 0, 0), {"ma.L1": 0.3, "const": 2.0}),
        ((1, 0, 1), (0, 0, 0, 0), {"sigma2": 2.0, "x2": -0.4}),
        ((1, 0, 0), (1, 0, 0, 4), {"ar.S.L4": 0.3, "x1": 0.7}),
    ],
    ids=str,
)
def test_fixed_params_state_space(arma_estimator, order, seasonal_order, fixed_params):
    # Feasible GLS converges to the maximum likelihood estimates, which are
    # those of the constrained state space model
    endog, exog = _fixed_params_data()
    result = gls(
        endog,
        exog,
        order=order,
        seasonal_order=seasonal_order,
        include_constant=False,
        arma_estimator=arma_estimator,
        fixed_params=fixed_params,
    )
    assert result.other_results.converged
    mod = SARIMAX(endog, exog=exog, order=order, seasonal_order=seasonal_order)
    expected = mod.fit_constrained(fixed_params, disp=0)
    assert_allclose(result.parameters.params, expected.params, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("arma_estimator", ["hannan_rissanen", "innovations_mle"])
def test_fixed_params_fixed_point(arma_estimator):
    # At convergence, the ARMA estimator applied to the residuals of the
    # regression gives the ARMA parameters
    endog, exog = _fixed_params_data()
    fixed_params = {"x1": 0.7, "ar.L1": 0.5}
    result = gls(
        endog,
        exog,
        order=(1, 0, 1),
        include_constant=False,
        arma_estimator=arma_estimator,
        fixed_params=fixed_params,
        tolerance=1e-10,
    )
    p = result.parameters
    assert result.other_results.converged
    resid = endog - exog @ p.exog_params
    if arma_estimator == "hannan_rissanen":
        arma = hannan_rissanen(
            resid, ar_order=1, ma_order=1, demean=False, fixed_params={"ar.L1": 0.5}
        ).parameters
    else:
        arma = innovations_mle(
            resid, order=(1, 0, 1), demean=False, fixed_params={"ar.L1": 0.5}
        ).parameters
    assert_allclose(arma.params, p.params[3:], rtol=1e-4)
    assert_allclose(p.params[1], 0.7)
    assert_allclose(p.params[3], 0.5)


@pytest.mark.parametrize(
    "arma_estimator", ["yule_walker", "burg", "innovations", "hannan_rissanen"]
)
def test_fixed_params_other_estimators(arma_estimator):
    # The regression coefficients and the variance can be fixed with every
    # estimator, which does not estimate them
    endog, exog = _fixed_params_data()
    kwargs = {
        "order": (2, 0, 0),
        "include_constant": False,
        "arma_estimator": arma_estimator,
    }
    free = gls(endog, exog, **kwargs).parameters
    fixed_params = {"x1": 0.7, "sigma2": 3.0}
    p = gls(endog, exog, fixed_params=fixed_params, **kwargs).parameters
    assert_allclose(p.exog_params[1], 0.7)
    assert p.sigma2 == 3.0
    assert not np.isclose(p.exog_params[0], free.exog_params[0], rtol=1e-6)
    # The estimates of the variance of the other estimators replace
    # nothing else
    p_sigma = gls(endog, exog, fixed_params={"sigma2": 3.0}, **kwargs).parameters
    assert_allclose(p_sigma.params[:-1], free.params[:-1], rtol=1e-10)
    assert p_sigma.sigma2 == 3.0


def test_fixed_params_all_exog():
    # With all regression coefficients fixed, only the ARMA parameters are
    # estimated, from the residuals
    endog, exog = _fixed_params_data()
    fixed_params = {"const": 2.0, "x1": 0.7, "x2": -0.4}
    result = gls(
        endog,
        exog,
        order=(1, 0, 1),
        include_constant=False,
        fixed_params=fixed_params,
    )
    assert result.other_results.converged
    assert result.other_results.iterations == 1
    p = result.parameters
    assert_allclose(p.exog_params, [2.0, 0.7, -0.4])
    arma = innovations_mle(
        endog - exog @ p.exog_params, order=(1, 0, 1), demean=False
    ).parameters
    assert_allclose(p.params[3:], arma.params, rtol=1e-4)


def test_fixed_params_include_constant():
    # The constant that is included is named 'const'
    endog, exog = _fixed_params_data()
    exog = exog[:, 1:]
    result = gls(endog, exog, order=(1, 0, 0), fixed_params={"const": 2.0})
    assert result.other_results.spec.param_names == [
        "const", "x1", "x2", "ar.L1", "sigma2"
    ]
    assert_allclose(result.parameters.exog_params[0], 2.0)


def test_fixed_params_none_or_empty():
    endog, exog = _fixed_params_data()
    kwargs = {"order": (1, 0, 1), "include_constant": False}
    expected = gls(endog, exog, **kwargs).parameters
    for fixed_params in [None, {}]:
        p = gls(endog, exog, fixed_params=fixed_params, **kwargs).parameters
        # The same fit, but innovations_mle runs an optimizer, and two runs
        # agree only up to its tolerance on some platforms, such as macOS
        assert_allclose(p.params, expected.params, rtol=1e-6)


@pytest.mark.parametrize(
    "fixed_params, kwargs, match",
    [
        ({"x3": 1.0}, {}, "Invalid fixed parameter"),
        ({"ar.L2": 0.5}, {}, "Invalid fixed parameter"),
        ({"ar.L1": np.nan}, {}, "includes NaN or Inf"),
        ({"sigma2": -1.0}, {}, "cannot be negative"),
        (
            {"const": 1.0, "x1": 1.0, "x2": 1.0, "ar.L1": 0.5, "sigma2": 1.0},
            {},
            "At least one parameter must be free",
        ),
        ({"ar.L1": 0.5}, {"arma_estimator": "yule_walker"}, "does not support fixed"),
        ({"ar.L1": 0.5}, {"arma_estimator": "burg"}, "does not support fixed"),
        (
            {"ma.L1": 0.5},
            {"order": (0, 0, 1), "arma_estimator": "innovations"},
            "does not support fixed",
        ),
        (
            {"ar.L1": 0.5},
            {"arma_estimator_kwargs": {"fixed_params": {"ar.L1": 0.2}}},
            "cannot be given in both",
        ),
    ],
    ids=str,
)
def test_fixed_params_invalid(fixed_params, kwargs, match):
    endog, exog = _fixed_params_data()
    kwargs = {"order": (1, 0, 0), "include_constant": False, **kwargs}
    with pytest.raises(ValueError, match=match):
        gls(endog, exog, fixed_params=fixed_params, **kwargs)


def test_fixed_params_not_a_dict():
    endog, exog = _fixed_params_data()
    with pytest.raises(TypeError, match="fixed_params must be a dict"):
        gls(endog, exog, order=(1, 0, 0), fixed_params=[("ar.L1", 0.5)])


def test_fixed_params_arma_estimator_kwargs_fixed_params():
    # Fixed parameters in the arguments of the estimator are still used when
    # fixed_params is not given
    endog, exog = _fixed_params_data()
    kwargs = {"order": (1, 0, 1), "include_constant": False}
    expected = gls(endog, exog, fixed_params={"ar.L1": 0.5}, **kwargs).parameters
    p = gls(
        endog,
        exog,
        arma_estimator_kwargs={"fixed_params": {"ar.L1": 0.5}},
        **kwargs,
    ).parameters
    # Two runs of the optimizer agree only up to its tolerance on macOS
    assert_allclose(p.params, expected.params, rtol=1e-6)


# R 4.6.2, see results/results_gls.R. Regression coefficients, ARMA parameters and
# sigma2 for macrodata
RESULTS_GLS_R = {
    "arma": [
        1.9935947, -0.2929864245, 0.6984435628,
        0.9290565817, -0.6719768014, 4.323739699,
    ],
    "seasonal": [
        2.077805595, -0.3043881072, 0.6962448833,
        0.9355957579, -0.6554287417, -0.1097331366, 4.284406127,
    ],
    "fixed": [
        3.018876925, -0.5, 0.7375227262, 0.8, -0.4770012233, 4.507232945,
    ],
    "integrated": [0.7723353558, -0.2985059305, 0.2689565187, 0.3778327371],
    "seasonally integrated": [
        0.5311764279, -0.1194404621, -0.4378947818, 0.4302183897,
    ],
    "yule_walker": [
        0.9571791233, -0.1796173772, 0.7699371767, 0.3492730494, 0.2562820892,
    ],
    "burg": [
        0.956890245, -0.1800073456, 0.7706262055, 0.3489787767, 0.2633320486,
    ],
}


def _macro_gls_data(integrated):
    data = macrodata.load_pandas().data
    if integrated:
        return 100 * np.log(data["realcons"]), 100 * np.log(data["realgdp"])
    return data["infl"], data[["unemp", "tbilrate"]]


@pytest.mark.parametrize(
    "arma_estimator, atol", [("innovations_mle", 2e-5), ("statespace", 2e-3)]
)
@pytest.mark.parametrize(
    "case, order, seasonal_order, fixed_params",
    [
        ("arma", (1, 0, 1), (0, 0, 0, 0), None),
        ("seasonal", (1, 0, 1), (1, 0, 0, 4), None),
        ("fixed", (1, 0, 1), (0, 0, 0, 0), {"ar.L1": 0.8, "unemp": -0.5}),
        ("integrated", (1, 1, 1), (0, 0, 0, 0), None),
        ("seasonally integrated", (1, 1, 0), (1, 1, 0, 4), None),
    ],
)
def test_gls_arima_r(case, order, seasonal_order, fixed_params, arma_estimator, atol):
    # stats::arima(method="ML", xreg=). The converged GLS iterations with an ARMA
    # estimator that maximizes the likelihood are the joint ML estimates.
    # atol: precision of the default optimizer settings of the ARMA estimators
    integrated = "integrated" in case
    endog, exog = _macro_gls_data(integrated)
    context = pytest.warns(SpecificationWarning) if integrated else nullcontext()
    with warnings.catch_warnings():
        # starting values, and the optimizer cannot improve in the last step
        warnings.simplefilter("ignore", EstimationWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        with context:
            res, other = gls(
                endog,
                exog,
                order=order,
                seasonal_order=seasonal_order,
                fixed_params=fixed_params,
                arma_estimator=arma_estimator,
            )
    assert other.converged
    assert_allclose(res.params, RESULTS_GLS_R[case], rtol=0, atol=atol)


@pytest.mark.parametrize("arma_estimator", ["yule_walker", "burg"])
def test_gls_ar_estimators_r(arma_estimator):
    # iterated GLS with stats::ar.yw and stats::ar.burg
    endog, exog = _macro_gls_data(False)
    res, other = gls(
        endog,
        exog,
        order=(2, 0, 0),
        arma_estimator=arma_estimator,
        max_iter=200,
        tolerance=1e-12,
    )
    assert other.converged
    assert_allclose(res.params[:-1], RESULTS_GLS_R[arma_estimator], rtol=1e-7)
