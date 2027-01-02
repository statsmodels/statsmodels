"""
Tests for ARIMA model.

Tests are primarily limited to checking that the model is constructed correctly
and that it is calling the appropriate parameter estimators correctly. Tests of
correctness of parameter estimation routines are left to the individual
estimators' test functions.

Author: Chad Fulton
License: BSD-3
"""

from statsmodels.compat.platform import PLATFORM_WIN32

import copy
import io
import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy.linalg import toeplitz

from statsmodels import option_context
from statsmodels.datasets import macrodata
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import GLS
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    LabelMatchingWarning,
)
from statsmodels.tsa.arima.estimators.burg import burg
from statsmodels.tsa.arima.estimators.gls import gls
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.arima.estimators.innovations import innovations, innovations_mle
from statsmodels.tsa.arima.estimators.statespace import statespace
from statsmodels.tsa.arima.estimators.yule_walker import yule_walker
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import arma_acovf, arma_generate_sample
from statsmodels.tsa.tests.results import (
    arima111_results,
    arima111nc_results,
    arima112nc_results,
    arima211_results,
    arima211nc_results,
    results_arima,
    results_arma,
)

dta = macrodata.load_pandas().data
dta.index = pd.date_range(start="1959-01-01", end="2009-07-01", freq="QS")


def test_default_trend():
    # Test that we are setting the trend default correctly
    endog = dta["infl"].iloc[:50]

    # Defaults when only endog is specified
    mod = ARIMA(endog)
    # with no integration, default trend a constant
    assert_equal(mod._spec_arima.trend_order, 0)
    assert_allclose(mod.exog, np.ones((mod.nobs, 1)))

    # Defaults with integrated model
    mod = ARIMA(endog, order=(0, 1, 0))
    # with no integration, default trend is none
    assert_equal(mod._spec_arima.trend_order, None)
    assert_equal(mod.exog, None)


def test_trend_array():
    # GH 9145, a polynomial trend given as an ndarray raised ValueError
    endog = dta["infl"].iloc[:50]

    mod = ARIMA(endog, trend=np.array([0, 1, 1]))
    desired = ARIMA(endog, trend=[0, 1, 1])
    assert_equal(mod._spec_arima.trend_terms, desired._spec_arima.trend_terms)
    assert_allclose(mod.exog, desired.exog)


@pytest.mark.parametrize("trend", [np.array(["c", "t"]), [[1, 0], [0, 1]]])
def test_trend_array_invalid(trend):
    endog = dta["infl"].iloc[:50]
    with pytest.raises(ValueError, match="Valid trend inputs are"):
        ARIMA(endog, trend=trend)


def test_invalid():
    # Tests that invalid options raise errors
    # (note that this is only invalid options specific to `ARIMA`, and not
    # invalid options that would raise errors in SARIMAXSpecification).
    endog = dta["infl"].iloc[:50]
    mod = ARIMA(endog, order=(1, 0, 0))

    # Need valid method
    with pytest.raises(ValueError):
        mod.fit(method="not_a_method")

    # Can only use certain methods with fixed parameters
    # ('statespace', 'hannan_rissanen' and 'innovations_mle')
    with mod.fix_params({"ar.L1": 0.5}):
        with pytest.raises(ValueError):
            mod.fit(method="yule_walker")

    # Cannot override model-level values in fit
    with pytest.raises(ValueError):
        mod.fit(method="statespace", method_kwargs={"enforce_stationarity": False})

    # start_params only valid for MLE methods
    with pytest.raises(ValueError):
        mod.fit(method="yule_walker", start_params=[0.5, 1.0])

    # has_exog and gls=False with non-statespace method
    mod2 = ARIMA(endog, order=(1, 0, 0), trend="c")
    with pytest.raises(ValueError):
        mod2.fit(method="yule_walker", gls=False)

    # non-stationary parameters
    mod3 = ARIMA(np.arange(100) * 1.0, order=(1, 0, 0), trend="n")
    with pytest.raises(ValueError):
        mod3.fit(method="hannan_rissanen")

    # non-invertible parameters
    mod3 = ARIMA(np.arange(20) * 1.0, order=(0, 0, 1), trend="n")
    with pytest.raises(ValueError):
        mod3.fit(method="hannan_rissanen")


def test_yule_walker():
    # Test for basic use of Yule-Walker estimation
    endog = dta["infl"].iloc[:50]

    # AR(2), no trend (since trend would imply GLS estimation)
    desired_p = yule_walker(endog, ar_order=2, demean=False).parameters
    mod = ARIMA(endog, order=(2, 0, 0), trend="n")
    res = mod.fit(method="yule_walker")
    assert_allclose(res.params, desired_p.params)


def test_burg():
    # Test for basic use of Yule-Walker estimation
    endog = dta["infl"].iloc[:50]

    # AR(2), no trend (since trend would imply GLS estimation)
    desired_p = burg(endog, ar_order=2, demean=False).parameters
    mod = ARIMA(endog, order=(2, 0, 0), trend="n")
    res = mod.fit(method="burg")
    assert_allclose(res.params, desired_p.params)


def test_hannan_rissanen():
    # Test for basic use of Hannan-Rissanen estimation
    endog = dta["infl"].diff().iloc[1:101]

    # ARMA(1, 1), no trend (since trend would imply GLS estimation)
    desired_p = hannan_rissanen(endog, ar_order=1, ma_order=1, demean=False).parameters
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    res = mod.fit(method="hannan_rissanen")
    assert_allclose(res.params, desired_p.params)


def test_innovations():
    # Test for basic use of Yule-Walker estimation
    endog = dta["infl"].iloc[:50]

    # MA(2), no trend (since trend would imply GLS estimation)
    desired_p = innovations(endog, ma_order=2, demean=False).parameters
    mod = ARIMA(endog, order=(0, 0, 2), trend="n")
    res = mod.fit(method="innovations")
    assert_allclose(res.params, desired_p[-1].params)


def test_innovations_trend_n_not_demeaned():
    # gh-11234: without a trend the series is used as given, not demeaned. For
    # an MA(1), the innovations estimates are theta = gamma(1) / gamma(0) and
    # sigma2 = gamma(0) * (1 - theta**2) with gamma(h) = sum_t x_t x_{t+h} / n
    x = dta["infl"].to_numpy()
    gamma0 = x @ x / len(x)
    gamma1 = x[1:] @ x[:-1] / len(x)
    theta = gamma1 / gamma0

    res = ARIMA(x, order=(0, 0, 1), trend="n").fit(method="innovations")

    assert_allclose(res.params, [theta, gamma0 * (1 - theta**2)])


def test_innovations_arma():
    # Test for basic use of innovations estimation with AR terms
    endog = dta["infl"].diff().iloc[1:101]

    # ARMA(1, 1), no trend (since trend would imply GLS estimation)
    desired_p = innovations(endog, ar_order=1, ma_order=1, demean=False).parameters
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    res = mod.fit(method="innovations")
    assert_allclose(res.params, desired_p[-1].params)

    # The recursion level is passed through method_kwargs
    desired_p = innovations(
        endog, ar_order=1, ma_order=1, demean=False, m=10
    ).parameters
    res = mod.fit(method="innovations", method_kwargs={"m": 10})
    assert_allclose(res.params, desired_p[-1].params)

    # Estimates that imply a non-stationary, non-invertible process are only
    # accepted without enforce_stationarity and enforce_invertibility
    endog = dta["infl"].iloc[:50]
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    with pytest.raises(ValueError, match="Non-stationary autoregressive"):
        mod.fit(method="innovations")
    desired_p = innovations(endog, ar_order=1, ma_order=1, demean=False).parameters
    mod = ARIMA(
        endog,
        order=(1, 0, 1),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = mod.fit(method="innovations")
    assert_allclose(res.params, desired_p[-1].params)


# (order, number of exog columns, trend, seed, m). The seeds are such that the
# preliminary estimates are stationary and invertible, so that the default
# enforce_stationarity and enforce_invertibility of ARIMA.fit accept them. A
# value of m is passed through method_kwargs, None leaves the default.
INNOVATIONS_ARMA_PATHS = {
    "trend_c": ((1, 0, 1), 0, None, 0, None),
    "trend_c_exog_ar2": ((2, 0, 1), 1, None, 0, None),
    "exog_trend_n_m30": ((1, 0, 1), 2, "n", 0, 30),
    "d1": ((1, 1, 1), 0, None, 0, None),
    "d1_m30": ((1, 1, 1), 0, None, 0, 30),
    "d1_exog": ((1, 1, 1), 2, None, 0, None),
}


@pytest.mark.parametrize(
    "order, k_exog, trend, seed, m",
    INNOVATIONS_ARMA_PATHS.values(),
    ids=INNOVATIONS_ARMA_PATHS.keys(),
)
def test_innovations_arma_trend_diff_exog(order, k_exog, trend, seed, m):
    # ARIMA.fit(method="innovations") with AR terms for the default constant,
    # for integration and for exog. The ARMA estimates are those of
    # innovations() on the data that the model hands to it, and the regression
    # coefficients are the GLS estimates for the ARMA covariance matrix of the
    # estimated parameters.
    p, d, q = order
    nobs = 200
    ar = [0.6] if p == 1 else [0.7, -0.3]
    ma = [0.3]
    rng = np.random.default_rng(seed)
    e = arma_generate_sample(
        np.r_[1, -np.array(ar)], np.r_[1, ma], nobs, distrvs=rng.standard_normal
    )
    z = rng.standard_normal((nobs, k_exog))
    w = z @ np.array([1.5, -0.7])[:k_exog] + e
    # dep and reg are the data of the ARMA model with regression: what the
    # model hands to the estimator after the differencing
    if d == 0:
        endog, exog = 2.0 + w, z
        has_const = trend != "n"
        dep = endog
        reg = np.c_[np.ones(nobs), z] if has_const else z
        names = ["const"] if has_const else []
    else:
        endog, exog = np.cumsum(w), np.cumsum(z, axis=0)
        dep, reg = w[1:], z[1:]
        names = []
    names += [f"x{i + 1}" for i in range(k_exog)]
    k_reg = len(names)
    names += [f"ar.L{i + 1}" for i in range(p)] + ["ma.L1", "sigma2"]

    mod = ARIMA(endog, order=order, exog=exog if k_exog else None, trend=trend)
    assert mod.param_names == names
    method_kwargs = None if m is None else {"m": m}
    if d > 0:
        with pytest.warns(UserWarning, match="differenced"):
            res = mod.fit(method="innovations", method_kwargs=method_kwargs)
    else:
        res = mod.fit(method="innovations", method_kwargs=method_kwargs)
    assert res.params.shape == (len(names),)
    arma_params = res.params[k_reg:]
    # The order of the parameters, independent of innovations(): the estimates
    # are preliminary but within 0.13 of the true values for these seeds, while
    # the AR and MA values differ by at least 0.3, so atol=0.2 separates them
    assert_allclose(arma_params[:-1], ar + ma, atol=0.2)

    if k_reg == 0:
        # Differenced by the model, no regression part
        desired = innovations(
            np.diff(endog), ar_order=p, ma_order=q, demean=False, m=m
        ).parameters[-1]
        assert_allclose(arma_params, desired.params, rtol=1e-12)
        return

    # The last iteration of feasible GLS applies innovations() to the residuals
    # of the regression of the previous iteration, so the match is exact up to
    # rounding
    previous = res.fit_details.params[-2].exog_params
    desired = innovations(
        dep - reg @ previous, ar_order=p, ma_order=q, demean=False, m=m
    ).parameters[-1]
    assert_allclose(arma_params, desired.params, rtol=1e-10)
    # The iterations stop when the regression coefficients change by less than
    # 1e-8, which bounds the difference to the estimates from the final residuals
    desired = innovations(
        dep - reg @ res.params[:k_reg], ar_order=p, ma_order=q, demean=False, m=m
    ).parameters[-1]
    assert_allclose(arma_params, desired.params, rtol=1e-6)

    # GLS with the covariance matrix of the ARMA process, which does not depend
    # on the scale. rtol allows for the conditioning of the Toeplitz matrix.
    acov = arma_acovf(
        np.r_[1, -arma_params[:p]], np.r_[1, arma_params[p:-1]], len(dep), sigma2=1
    )
    desired = GLS(dep, reg, sigma=toeplitz(acov)).fit()
    assert_allclose(res.params[:k_reg], desired.params, rtol=1e-8)


def test_innovations_mle():
    # Test for basic use of Yule-Walker estimation
    endog = dta["infl"].iloc[:100]

    # ARMA(1, 1), no trend (since trend would imply GLS estimation)
    desired_p = innovations_mle(endog, order=(1, 0, 1), demean=False).parameters
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    res = mod.fit(method="innovations_mle")
    # Note: atol is required only due to precision issues on Windows
    assert_allclose(res.params, desired_p.params, atol=1e-5)

    # SARMA(1, 0)x(1, 0)4, no trend (since trend would imply GLS estimation)
    desired_p = innovations_mle(
        endog, order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), demean=False
    ).parameters
    mod = ARIMA(endog, order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), trend="n")
    res = mod.fit(method="innovations_mle")
    # Note: atol is required only due to precision issues on Windows
    assert_allclose(res.params, desired_p.params, atol=1e-5)


@pytest.mark.parametrize("trend", ["n", "c"])
def test_innovations_mle_start_params_not_implemented(trend):
    # ARIMA.fit does not pass starting parameters through for innovations_mle.
    # The error should say so, not raise a TypeError from the estimator.
    endog = dta["infl"].iloc[:100]
    mod = ARIMA(endog, order=(1, 0, 0), trend=trend)
    with pytest.raises(NotImplementedError, match="innovations_mle"):
        mod.fit(method="innovations_mle", start_params=[0.5, 1.0])

    if trend == "n":
        # The statespace method still accepts starting parameters.
        res = mod.fit(method="statespace", start_params=[0.5, 1.0])
        assert res.params.shape == (2,)


def test_statespace():
    # Test for basic use of Yule-Walker estimation
    endog = dta["infl"].iloc[:100]

    # ARMA(1, 1), no trend
    desired_p = statespace(endog, order=(1, 0, 1), include_constant=False).parameters
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    res = mod.fit(method="statespace")
    # Note: tol changes required due to precision issues on Windows
    rtol = 1e-7 if not PLATFORM_WIN32 else 1e-3
    assert_allclose(res.params, desired_p.params, rtol=rtol, atol=1e-4)

    # ARMA(1, 2), with trend
    desired_p = statespace(endog, order=(1, 0, 2), include_constant=True).parameters
    mod = ARIMA(endog, order=(1, 0, 2), trend="c")
    res = mod.fit(method="statespace")
    # Note: atol is required only due to precision issues on Windows
    assert_allclose(res.params, desired_p.params, atol=1e-4)

    # SARMA(1, 0)x(1, 0)4, no trend
    desired_p, _ = statespace(
        endog, order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), include_constant=False
    )
    mod = ARIMA(endog, order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), trend="n")
    res = mod.fit(method="statespace")
    # Note: atol is required only due to precision issues on Windows
    assert_allclose(res.params, desired_p.params, atol=1e-4)


def test_low_memory():
    # Basic test that the low_memory option is working
    endog = dta["infl"].iloc[:50]

    mod = ARIMA(endog, order=(1, 0, 0), concentrate_scale=True)
    res1 = mod.fit()
    res2 = mod.fit(low_memory=True)

    # Check that the models produce the same results
    assert_allclose(res2.params, res1.params)
    assert_allclose(res2.llf, res1.llf)

    # Check that the model's basic memory conservation option was not changed
    assert_equal(mod.ssm.memory_conserve, 0)

    # Check that low memory was actually used (just check a couple)
    assert res2.llf_obs is None
    assert res2.predicted_state is None
    assert res2.filtered_state is None
    assert res2.smoothed_state is None


def check_cloned(mod, endog, exog=None):
    mod_c = mod.clone(endog, exog=exog)

    assert_allclose(mod.nobs, mod_c.nobs)
    assert mod._index.equals(mod_c._index)
    assert_equal(mod.k_params, mod_c.k_params)
    assert_allclose(mod.start_params, mod_c.start_params)
    p = mod.start_params
    assert_allclose(mod.loglike(p), mod_c.loglike(p))
    assert_allclose(mod.concentrate_scale, mod_c.concentrate_scale)


def test_clone():
    endog = dta["infl"].iloc[:50]
    exog = np.arange(endog.shape[0])

    # Basic model
    check_cloned(ARIMA(endog), endog)
    check_cloned(ARIMA(endog.values), endog.values)
    # With trends
    check_cloned(ARIMA(endog, trend="c"), endog)
    check_cloned(ARIMA(endog, trend="t"), endog)
    check_cloned(ARIMA(endog, trend="ct"), endog)
    # With exog
    check_cloned(ARIMA(endog, exog=exog), endog, exog=exog)
    check_cloned(ARIMA(endog, exog=exog, trend="c"), endog, exog=exog)
    # Concentrated scale
    check_cloned(
        ARIMA(endog, exog=exog, trend="c", concentrate_scale=True), endog, exog=exog
    )

    # Higher order (use a different dataset to avoid warnings about
    # non-invertible start params)
    endog = dta["realgdp"].iloc[:100]
    exog = np.arange(endog.shape[0])
    check_cloned(
        ARIMA(
            endog,
            order=(2, 1, 1),
            seasonal_order=(1, 1, 2, 4),
            exog=exog,
            trend=[0, 0, 1],
            concentrate_scale=True,
        ),
        endog,
        exog=exog,
    )


def test_constant_integrated_model_error():
    with pytest.raises(ValueError, match="In models with integration"):
        ARIMA(np.ones(100), order=(1, 1, 0), trend="c")

    with pytest.raises(ValueError, match="In models with integration"):
        ARIMA(np.ones(100), order=(1, 0, 0), seasonal_order=(1, 1, 0, 6), trend="c")

    with pytest.raises(ValueError, match="In models with integration"):
        ARIMA(np.ones(100), order=(1, 2, 0), trend="t")

    with pytest.raises(ValueError, match="In models with integration"):
        ARIMA(np.ones(100), order=(1, 1, 0), seasonal_order=(1, 1, 0, 6), trend="t")


def test_forecast():
    # Numpy
    endog = dta["infl"].iloc[:100].values

    mod = ARIMA(endog[:50], order=(1, 1, 0), trend="t")
    res = mod.filter([0.2, 0.3, 1.0])

    endog2 = endog.copy()
    endog2[50:] = np.nan
    mod2 = mod.clone(endog2)
    res2 = mod2.filter(res.params)

    assert_allclose(res.forecast(50), res2.fittedvalues[-50:])


def test_forecast_with_exog():
    # Numpy
    endog = dta["infl"].iloc[:100].values
    exog = np.arange(len(endog)) ** 2

    mod = ARIMA(endog[:50], order=(1, 1, 0), exog=exog[:50], trend="t")
    res = mod.filter([0.2, 0.05, 0.3, 1.0])

    endog2 = endog.copy()
    endog2[50:] = np.nan
    mod2 = mod.clone(endog2, exog=exog)
    print(mod.param_names)
    print(mod2.param_names)
    res2 = mod2.filter(res.params)

    assert_allclose(res.forecast(50, exog=exog[50:]), res2.fittedvalues[-50:])


def test_append():
    endog = dta["infl"].iloc[:100].values
    mod = ARIMA(endog[:50], trend="c")
    res = mod.fit()
    res_e = res.append(endog[50:])
    mod2 = ARIMA(endog)
    res2 = mod2.filter(res_e.params)

    assert_allclose(res2.llf, res_e.llf)


def test_append_with_exog():
    # Numpy
    endog = dta["infl"].iloc[:100].values
    exog = np.arange(len(endog))
    mod = ARIMA(endog[:50], exog=exog[:50], trend="c")
    res = mod.fit()
    res_e = res.append(endog[50:], exog=exog[50:])
    mod2 = ARIMA(endog, exog=exog, trend="c")
    res2 = mod2.filter(res_e.params)

    assert_allclose(res2.llf, res_e.llf)


def test_append_with_exog_and_trend():
    # Numpy
    endog = dta["infl"].iloc[:100].values
    exog = np.arange(len(endog)) ** 2
    mod = ARIMA(endog[:50], exog=exog[:50], trend="ct")
    res = mod.fit()
    res_e = res.append(endog[50:], exog=exog[50:])
    mod2 = ARIMA(endog, exog=exog, trend="ct")
    res2 = mod2.filter(res_e.params)

    assert_allclose(res2.llf, res_e.llf)


def test_append_with_exog_pandas():
    # Pandas
    endog = dta["infl"].iloc[:100]
    exog = pd.Series(np.arange(len(endog)), index=endog.index)
    mod = ARIMA(endog.iloc[:50], exog=exog.iloc[:50], trend="c")
    res = mod.fit()
    res_e = res.append(endog.iloc[50:], exog=exog.iloc[50:])
    mod2 = ARIMA(endog, exog=exog, trend="c")
    res2 = mod2.filter(res_e.params)

    assert_allclose(res2.llf, res_e.llf)


def test_extend_with_exog_constant_over_window():
    # GH 8991: extending with `exog` that is constant over the extension window
    # (but not over the full sample) must not raise, since `extend` reuses the
    # already-validated specification of the original model.
    endog = dta["infl"].iloc[:100].values
    exog = np.r_[np.arange(50.0), np.ones(50) * 3.0]
    mod = ARIMA(endog[:50], exog=exog[:50], trend="c")
    res = mod.fit()

    # Raised ValueError before GH 8991 was fixed
    res_e = res.extend(endog[50:], exog=exog[50:])

    mod2 = ARIMA(endog, exog=exog, trend="c")
    res2 = mod2.filter(res.params)

    assert_allclose(res_e.llf_obs, res2.llf_obs[50:])


@pytest.mark.parametrize(
    "order, trend", [((1, 0, 0), "ct"), ((1, 1, 0), "t"), ((1, 0, 0), [0, 1, 0, 1])]
)
@pytest.mark.parametrize("trend_offset", [1, 0, 50])
@pytest.mark.parametrize("use_exog", [False, True])
def test_extend_append_apply_with_time_trend(order, trend, trend_offset, use_exog):
    # ARIMA keeps its trend_offset, so the time trend of forecasts and of
    # extended results continues from the end of the sample. Before,
    # trend_offset was not stored on the model, so the trend restarted at 1
    # in every out-of-sample period.
    endog = dta["infl"].iloc[:100].values + 0.1 * np.arange(100)
    exog = np.cos(np.arange(100.0)) if use_exog else None

    def model(start, end, offset=trend_offset):
        return ARIMA(
            endog[start:end],
            exog=None if exog is None else exog[start:end],
            order=order,
            trend=trend,
            trend_offset=offset,
        )

    params = model(0, 100).start_params
    res_full = model(0, 100).filter(params)
    res = model(0, 50).filter(params)
    assert_equal(res.model.trend_offset, trend_offset)

    res_ext = res.extend(
        endog[50:70], exog=None if exog is None else exog[50:70]
    ).extend(endog[70:], exog=None if exog is None else exog[70:])
    assert_equal(res_ext.model.trend_offset, trend_offset + 70)
    assert_allclose(res_ext.llf_obs, res_full.llf_obs[70:])

    res_app = res.append(endog[50:], exog=None if exog is None else exog[50:])
    assert_allclose(res_app.llf, res_full.llf)

    fcast_exog = np.ones(5) if use_exog else None
    desired = res_full.get_forecast(5, exog=fcast_exog)
    for actual in [
        res_ext.get_forecast(5, exog=fcast_exog),
        res_app.get_forecast(5, exog=fcast_exog),
    ]:
        assert_allclose(actual.predicted_mean, desired.predicted_mean)
        assert_allclose(actual.conf_int(), desired.conf_int())

    # apply uses the same trend_offset on the new data
    res_apply = res.apply(endog[50:], exog=None if exog is None else exog[50:])
    res_new = model(50, 100).filter(params)
    assert_allclose(res_apply.llf, res_new.llf)
    assert_allclose(
        res_apply.forecast(5, exog=fcast_exog), res_new.forecast(5, exog=fcast_exog)
    )


def test_forecast_with_trend_offset():
    # With trend_offset=0 the time trend is 0, ..., nobs - 1 in the sample, so
    # the one-step forecast of a regression on a linear trend with AR(1)
    # errors is c + b * nobs + phi * (y[-1] - c - b * (nobs - 1))
    endog = 10 + 0.5 * np.arange(100.0) + np.sin(np.arange(100.0))
    c, b, phi = 10.0, 0.5, 0.5
    mod = ARIMA(endog, order=(1, 0, 0), trend="ct", trend_offset=0)
    res = mod.filter([c, b, phi, 1.0])

    desired = c + b * 100 + phi * (endog[-1] - c - b * 99)
    assert_allclose(res.forecast(1), desired)


def test_cov_type_none():
    endog = dta["infl"].iloc[:100].values
    mod = ARIMA(endog[:50], trend="c")
    res = mod.fit(cov_type="none")
    assert_allclose(res.cov_params(), np.nan)


@pytest.mark.parametrize(
    "method, use_exog, nested",
    [
        ("innovations_mle", False, {"minimize_kwargs": {"method": "BFGS"}}),
        ("innovations_mle", True, {"minimize_kwargs": {"method": "BFGS"}}),
        ("statespace", True, {"fit_kwargs": {"maxiter": 100}}),
    ],
)
def test_fit_nested_method_kwargs_unchanged(method, use_exog, nested):
    # The estimators added options with maxiter, or disp=0, to the
    # dictionaries in method_kwargs, directly or through GLS with exog. A new
    # method_kwargs for each fit, so that only the nested dictionaries are
    # reused
    endog, exog = _arma11_data(100)
    if not use_exog:
        exog = None
    else:
        endog = endog + 2 * exog
    mod = ARIMA(endog, exog=exog, order=(1, 0, 1), trend="n")
    original = copy.deepcopy(nested)
    res = mod.fit(method=method, gls=use_exog, method_kwargs=dict(nested))
    assert nested == original
    res2 = mod.fit(method=method, gls=use_exog, method_kwargs=dict(nested))
    assert nested == original
    # Two runs of the optimizer agree only up to its tolerance: on macOS they
    # differed by 5e-12, relative
    assert_allclose(res2.params, res.params, rtol=1e-5)


@pytest.mark.parametrize("method", ["append", "extend", "apply"])
def test_append_extend_apply_fit_kwargs_unchanged(method):
    # The covariance of the results was added to fit_kwargs, so that a second
    # call with it raised a ValueError
    endog, _ = _arma11_data(120)
    res = ARIMA(endog[:100], order=(1, 0, 1), trend="n").fit()
    fit_kwargs = {"transformed": True}
    new = getattr(res, method)(endog[100:], fit_kwargs=fit_kwargs)
    assert fit_kwargs == {"transformed": True}
    new2 = getattr(res, method)(endog[100:], fit_kwargs=fit_kwargs)
    assert fit_kwargs == {"transformed": True}
    assert_allclose(new2.llf, new.llf, rtol=1e-13)
    assert_allclose(new2.bse, new.bse, rtol=1e-13)


@pytest.mark.parametrize("method", ["append", "apply"])
def test_append_apply_refit_fit_kwargs_unchanged(method):
    # A refit added the parameters of the results to fit_kwargs as
    # start_params. After a call without refit, a refit with the same
    # dictionary reported the covariance of the results instead of its own.
    endog, _ = _arma11_data(140)
    res = ARIMA(endog[:100], order=(1, 0, 1), trend="n").fit()
    other = ARIMA(endog[40:], order=(1, 0, 1), trend="n").fit()
    new_endog = endog[100:]
    fit_kwargs = {"transformed": True}
    getattr(res, method)(new_endog, fit_kwargs=fit_kwargs)
    refit = getattr(res, method)(new_endog, refit=True, fit_kwargs=fit_kwargs)
    assert fit_kwargs == {"transformed": True}
    desired = getattr(res, method)(new_endog, refit=True)
    # Two runs of the optimizer can differ by rounding, for example on macOS.
    # Other start parameters change the estimates by more than 1e-7
    assert_allclose(refit.params, desired.params, rtol=1e-8)
    assert_allclose(refit.bse, desired.bse, rtol=1e-8)
    # The start parameters are those of the results the method is called on
    refit = getattr(other, method)(new_endog, refit=True, fit_kwargs=fit_kwargs)
    assert fit_kwargs == {"transformed": True}
    desired = getattr(other, method)(new_endog, refit=True)
    assert_allclose(refit.params, desired.params, rtol=1e-8)


def test_nonstationary_gls_error():
    # GH-6540
    endog = pd.read_csv(
        io.StringIO("""\
data\n
9.112\n9.102\n9.103\n9.099\n9.094\n9.090\n9.108\n9.088\n9.091\n9.083\n9.095\n
9.090\n9.098\n9.093\n9.087\n9.088\n9.083\n9.095\n9.077\n9.082\n9.082\n9.081\n
9.081\n9.079\n9.088\n9.096\n9.081\n9.098\n9.081\n9.094\n9.091\n9.095\n9.097\n
9.108\n9.104\n9.098\n9.085\n9.093\n9.094\n9.092\n9.093\n9.106\n9.097\n9.108\n
9.100\n9.106\n9.114\n9.111\n9.097\n9.099\n9.108\n9.108\n9.110\n9.101\n9.111\n
9.114\n9.111\n9.126\n9.124\n9.112\n9.120\n9.142\n9.136\n9.131\n9.106\n9.112\n
9.119\n9.125\n9.123\n9.138\n9.133\n9.133\n9.137\n9.133\n9.138\n9.136\n9.128\n
9.127\n9.143\n9.128\n9.135\n9.133\n9.131\n9.136\n9.120\n9.127\n9.130\n9.116\n
9.132\n9.128\n9.119\n9.119\n9.110\n9.132\n9.130\n9.124\n9.130\n9.135\n9.135\n
9.119\n9.119\n9.136\n9.126\n9.122\n9.119\n9.123\n9.121\n9.130\n9.121\n9.119\n
9.106\n9.118\n9.124\n9.121\n9.127\n9.113\n9.118\n9.103\n9.112\n9.110\n9.111\n
9.108\n9.113\n9.117\n9.111\n9.100\n9.106\n9.109\n9.113\n9.110\n9.101\n9.113\n
9.111\n9.101\n9.097\n9.102\n9.100\n9.110\n9.110\n9.096\n9.095\n9.090\n9.104\n
9.097\n9.099\n9.095\n9.096\n9.085\n9.097\n9.098\n9.090\n9.080\n9.093\n9.085\n
9.075\n9.067\n9.072\n9.062\n9.068\n9.053\n9.051\n9.049\n9.052\n9.059\n9.070\n
9.058\n9.074\n9.063\n9.057\n9.062\n9.058\n9.049\n9.047\n9.062\n9.052\n9.052\n
9.044\n9.060\n9.062\n9.055\n9.058\n9.054\n9.044\n9.047\n9.050\n9.048\n9.041\n
9.055\n9.051\n9.028\n9.030\n9.029\n9.027\n9.016\n9.023\n9.031\n9.042\n9.035\n
"""),
        index_col=None,
    )
    mod = ARIMA(
        endog,
        order=(18, 0, 39),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with pytest.raises(ValueError, match="Roots of the autoregressive"):
        mod.fit(method="hannan_rissanen", low_memory=True, cov_type="none")


@pytest.mark.parametrize(
    "ar_order, ma_order, fixed_params",
    [
        (1, 1, {}),
        (1, 1, {"ar.L1": 0}),
        (2, 3, {"ar.L2": -1, "ma.L1": 2}),
        ([0, 1], 0, {"ar.L2": 0}),
        ([1, 5], [0, 0, 1], {"ar.L5": -10, "ma.L3": 5}),
    ],
)
def test_hannan_rissanen_with_fixed_params(ar_order, ma_order, fixed_params):
    # Test for basic uses of Hannan-Rissanen estimation with fixed parameters
    endog = dta["infl"].diff().iloc[1:101]

    desired_p = hannan_rissanen(
        endog,
        ar_order=ar_order,
        ma_order=ma_order,
        demean=False,
        fixed_params=fixed_params,
    ).parameters
    # no constant or trend (since constant or trend would imply GLS estimation)
    mod = ARIMA(
        endog,
        order=(ar_order, 0, ma_order),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with mod.fix_params(fixed_params):
        res = mod.fit(method="hannan_rissanen")

    assert_allclose(res.params, desired_p.params)


@pytest.mark.parametrize(
    "random_state_type", [7, np.random.RandomState, np.random.default_rng]
)
def test_reproducible_simulation(random_state_type):
    rg = np.random.RandomState(12345)
    x = rg.randn(100)
    res = ARIMA(x, order=(1, 0, 0)).fit()

    def get_random_state(val):
        if isinstance(random_state_type, int):
            return 7
        return random_state_type(7)

    rng = get_random_state(random_state_type)
    sim1 = res.simulate(1, rng=rng)
    rng = get_random_state(random_state_type)
    sim2 = res.simulate(1, rng=rng)
    assert_allclose(sim1, sim2)


def test_alternative_estimators_seasonal_differencing():
    # Seasonal differencing only (P=0, D=1, Q=0) should be accepted by
    # non-seasonal estimators; seasonal AR or MA terms should be rejected.
    rg = np.random.RandomState(12345)
    endog = rg.standard_normal(48)

    order = (1, 0, 1)
    seasonal_order = (0, 1, 0, 12)

    # hannan_rissanen should accept seasonal-differencing-only models
    mod_hr = ARIMA(endog, order=order, seasonal_order=seasonal_order)
    try:
        with pytest.warns(UserWarning, match="Provided"):
            mod_hr.fit(method="hannan_rissanen")
    except Exception as exc:
        pytest.fail(
            f"hannan_rissanen failed on seasonal-differencing-only model: {exc}"
        )

    # yule_walker: AR-only model with seasonal differencing
    mod_yw = ARIMA(endog, order=(2, 0, 0), seasonal_order=seasonal_order)
    try:
        with pytest.warns(UserWarning, match="Provided"):
            mod_yw.fit(method="yule_walker")
    except Exception as exc:
        pytest.fail(f"yule_walker failed on seasonal-differencing-only model: {exc}")

    # Seasonal AR term (P=1) should still be rejected by hannan_rissanen
    with pytest.raises(ValueError, match="seasonal"):
        ARIMA(endog, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12)).fit(
            method="hannan_rissanen"
        )


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    endog = dta["infl"].iloc[:50]
    mod = ARIMA(endog, order=(1, 0, 0), concentrate_scale=True)
    res = mod.fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def _contract_arima_data(n=120):
    rng = np.random.default_rng(20261125)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.5 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    return 10 + y, rng.standard_normal((n, 2))


def _yule_walker_by_hand(x, order):
    # Yule-Walker equations with the (biased) autocovariances of x, which is
    # not demeaned
    n = x.shape[0]
    r = np.array([x[k:] @ x[: n - k] / n for k in range(order + 1)])
    toeplitz = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
    phi = np.linalg.solve(toeplitz, r[1:])
    return np.r_[phi, r[0] - phi @ r[1:]]


def test_arima_integrated_non_statespace_method():
    # Methods that cannot handle integration are applied to the differenced
    # endog
    y, _ = _contract_arima_data()
    y = np.cumsum(y)
    mod = ARIMA(y, order=(2, 1, 0))
    with pytest.warns(UserWarning, match="has been differenced"):
        res = mod.fit(method="yule_walker")
    assert_allclose(res.params, _yule_walker_by_hand(np.diff(y), 2), rtol=1e-10)


@pytest.mark.parametrize(
    "order, seasonal_order",
    [((1, 1, 0), (0, 0, 0, 0)), ((1, 0, 0), (1, 1, 0, 4)), ((1, 1, 0), (0, 1, 0, 4))],
)
def test_arima_integrated_innovations_mle(order, seasonal_order):
    # innovations_mle, the only one of these methods that is given the whole
    # order, receives the differenced endog and the orders without the
    # differencing, so the result equals the estimator applied to the
    # differenced series with d = D = 0
    from statsmodels.tsa.statespace.tools import diff

    y, _ = _contract_arima_data()
    y = np.cumsum(y)
    mod = ARIMA(y, order=order, seasonal_order=seasonal_order)
    p, d, q = order
    sp, sd, sq, s = seasonal_order
    dy = diff(y, k_diff=d, k_seasonal_diff=sd, seasonal_periods=s)
    with warnings.catch_warnings():
        # BFGS can stop with a precision loss at the optimum, depending on
        # the platform
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.warns(UserWarning, match="has been differenced"):
            res = mod.fit(method="innovations_mle")
        expected, _ = innovations_mle(
            dy, order=(p, 0, q), seasonal_order=(sp, 0, sq, s), demean=False
        )
    # Both are the results of an optimizer, on objectives that agree up to
    # rounding. Where it stops depends on the platform (up to 4.9e-6 relative
    # on macOS), while differencing the wrong number of times changes the
    # estimates completely.
    assert_allclose(res.params, expected.params, rtol=1e-4)


def test_arima_return_params_non_statespace_method():
    y, _ = _contract_arima_data()
    params = ARIMA(y, order=(2, 0, 0), trend="n").fit(
        method="yule_walker", return_params=True
    )
    assert isinstance(params, np.ndarray)
    assert_allclose(params, _yule_walker_by_hand(y, 2), rtol=1e-10)


def test_arima_return_params_statespace():
    y, x = _contract_arima_data()
    mod = ARIMA(y, x, order=(1, 0, 0))
    params = mod.fit(return_params=True)
    assert isinstance(params, np.ndarray)
    # Two runs of the optimizer can differ by rounding, for example on macOS
    assert_allclose(params, mod.fit().params, rtol=1e-5)


def test_arima_low_memory_non_statespace_method():
    # The results are filtered with memory conservation, which is reset
    # afterwards
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y, _ = _contract_arima_data()
    mod = ARIMA(y, order=(2, 0, 0), trend="n")
    conserve_memory = mod.ssm.conserve_memory
    # With low memory the covariance matrix is cov_type="approx", which is not
    # positive semidefinite at the Yule-Walker estimates (not a maximum of the
    # loglikelihood)
    with pytest.warns(
        HessianInversionWarning, match="Covariance matrix is not positive"
    ):
        res = mod.fit(method="yule_walker", low_memory=True)
    assert mod.ssm.conserve_memory == conserve_memory
    assert res.filter_results.conserve_memory != conserve_memory
    assert res.smoothed_state is None
    params = _yule_walker_by_hand(y, 2)
    assert_allclose(res.params, params, rtol=1e-10)
    # The loglikelihood is that of the state space model at these parameters
    expected = SARIMAX(y, order=(2, 0, 0)).loglike(params)
    assert_allclose(res.llf, expected, rtol=1e-10)
    full = mod.fit(method="yule_walker")
    assert full.smoothed_state is not None
    assert_allclose(res.forecast(3), full.forecast(3), rtol=1e-10)


def test_arima_gls_kwargs():
    # gls_kwargs are passed to the GLS estimator
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    from statsmodels.tsa.arima.estimators.gls import gls

    y, x = _contract_arima_data()
    mod = ARIMA(y, x, order=(1, 0, 0), trend="n")
    with pytest.warns(ConvergenceWarning, match="failed to converge in 1"):
        res = mod.fit(method="yule_walker", gls=True, gls_kwargs={"max_iter": 1})
    with pytest.warns(ConvergenceWarning, match="failed to converge in 1"):
        expected = gls(
            y,
            x,
            order=(1, 0, 0),
            include_constant=False,
            arma_estimator="yule_walker",
            max_iter=1,
        )
    assert res.fit_details.iterations == 1
    assert_allclose(res.params, expected.parameters.params, rtol=1e-10)
    converged = mod.fit(method="yule_walker", gls=True)
    assert converged.fit_details.iterations > 1


def test_arima_impulse_responses_kwargs():
    # anchor and exog are passed on through kwargs. The impulse responses of
    # an AR(1) are phi ** h, whatever the anchor
    y, x = _contract_arima_data()
    res = ARIMA(y, x, order=(1, 0, 0)).fit()
    phi = res.params[res.model.param_names.index("ar.L1")]
    expected = phi ** np.arange(4)
    for anchor in ("start", "end", 10):
        irf = res.impulse_responses(3, anchor=anchor, exog=x[-3:])
        assert_allclose(irf, expected, rtol=1e-10)


def _contract_arima_endog_forms(y):
    from statsmodels.tsa.tests._contract import series_forms

    forms = dict(series_forms(y))
    forms["period"] = pd.Series(
        y, index=pd.period_range("2000-01", periods=y.shape[0], freq="M")
    )
    forms["range"] = pd.Series(y, index=pd.RangeIndex(y.shape[0]))
    return forms


@pytest.mark.parametrize(
    "form", ["list", "tuple", "series", "column", "dataframe", "period", "range"]
)
def test_arima_endog_input_forms(form):
    # endog is documented as array_like: every form of a 1-D series gives the
    # estimates of the ndarray, and pandas input gives pandas forecasts that
    # continue the index
    y, _ = _contract_arima_data()
    endog = _contract_arima_endog_forms(y)[form]
    res = ARIMA(endog, order=(2, 0, 0), trend="n").fit(method="yule_walker")
    params = _yule_walker_by_hand(y, 2)
    assert_allclose(np.asarray(res.params), params, rtol=1e-10)
    fcast = res.forecast(2)
    assert_allclose(
        np.asarray(fcast)[0], params[0] * y[-1] + params[1] * y[-2], rtol=1e-10
    )
    if not isinstance(endog, (pd.Series, pd.DataFrame)):
        assert isinstance(fcast, np.ndarray)
    elif isinstance(endog.index, pd.RangeIndex):
        assert list(fcast.index) == [120, 121]
    elif isinstance(endog.index, pd.PeriodIndex):
        expected = pd.period_range("2010-01", periods=2, freq="M")
        assert list(fcast.index) == list(expected)
    else:
        expected = pd.date_range("2010-01-01", periods=2, freq="MS")
        assert list(fcast.index) == list(expected)


def test_arima_endog_integer():
    # Integer endog gives the result of the same values as floats
    y, _ = _contract_arima_data()
    y_int = np.round(4 * y).astype(np.int64)
    res = ARIMA(y_int, order=(2, 0, 0), trend="n").fit(method="yule_walker")
    assert_allclose(res.params, _yule_walker_by_hand(y_int.astype(float), 2), rtol=1e-10)



@pytest.mark.parametrize(
    "dtype",
    [np.bool_, np.int8, np.uint8, np.intp, np.float32],
    ids=lambda dt: np.dtype(dt).name,
)
def test_arima_endog_small_integer(dtype):
    # The start parameters are estimated from the differenced data, and the
    # differences of uint8 data wrapped around
    rng = np.random.default_rng(1218)
    high = 1 if dtype is np.bool_ else 100
    y = rng.integers(0, high, 100, endpoint=True)
    mod = ARIMA(y.astype(dtype), order=(1, 1, 0), trend="t")
    expected = ARIMA(y.astype(float), order=(1, 1, 0), trend="t")
    assert_allclose(mod.start_params, expected.start_params, rtol=1e-10)
    params = expected.start_params
    assert_allclose(mod.loglike(params), expected.loglike(params), rtol=1e-10)

@pytest.mark.parametrize("form", ["list", "dataframe", "1d"])
def test_arima_exog_input_forms(form):
    # exog is documented as array_like. Compare the likelihood at fixed
    # parameters with that of the ndarray
    y, x = _contract_arima_data()
    if form == "1d":
        x = x[:, :1]
    if form == "list":
        exog = x.tolist()
    elif form == "dataframe":
        exog = pd.DataFrame(x, columns=["a", "b"])
    else:
        exog = x[:, 0]
    mod = ARIMA(y, exog, order=(1, 0, 0), trend="n")
    expected = ARIMA(y, x, order=(1, 0, 0), trend="n")
    params = np.r_[np.linspace(0.5, -0.5, x.shape[1]), 0.6, 1.2]
    assert_allclose(mod.loglike(params), expected.loglike(params), rtol=1e-12)
    if form == "dataframe":
        assert mod.exog_names == ["a", "b"]


@pytest.mark.parametrize(
    "order", [(2, 0, 0), [2, 0, 0], np.array([2, 0, 0]), ([1, 2], 0, 0)], ids=str
)
def test_arima_order_forms(order):
    # order is documented as a tuple; lists, arrays and lists of lags work too
    y, _ = _contract_arima_data()
    res = ARIMA(y, order=order, trend="n").fit(method="yule_walker")
    assert_allclose(res.params, _yule_walker_by_hand(y, 2), rtol=1e-10)


@pytest.mark.parametrize(
    "trend, n_trend",
    [("n", 0), ("c", 1), ("t", 1), ("ct", 2), ("ctt", 3), ([1, 0, 1], 2)],
    ids=str,
)
def test_arima_trend_values(trend, n_trend):
    # The trend is part of exog: the polynomial in t = 1, 2, ..., nobs
    y, _ = _contract_arima_data()
    mod = ARIMA(y, order=(1, 0, 0), trend=trend)
    assert mod.k_trend == n_trend
    powers = {"n": [], "c": [0], "t": [1], "ct": [0, 1], "ctt": [0, 1, 2]}
    powers = powers.get(trend, [0, 2]) if isinstance(trend, str) else [0, 2]
    t = np.arange(1.0, 121.0)
    expected = np.column_stack([t**p for p in powers]) if powers else None
    if expected is None:
        assert mod.exog is None
    else:
        assert_allclose(mod.exog, expected, rtol=1e-12)


def test_arima_invalid_trend():
    y, _ = _contract_arima_data()
    with pytest.raises(ValueError, match="Valid trend inputs are"):
        ARIMA(y, order=(1, 0, 0), trend="x")
    with pytest.raises(ValueError, match="trend terms of lower order than"):
        ARIMA(y, order=(1, 1, 0), trend="c")


def test_arima_missing_values():
    # missing="raise" raises if endog contains NaNs
    from statsmodels.tools.sm_exceptions import MissingDataError

    y, _ = _contract_arima_data()
    y_nan = y.copy()
    y_nan[5] = np.nan
    with pytest.raises(MissingDataError):
        ARIMA(y_nan, order=(1, 0, 0), missing="raise")
    with pytest.raises(ValueError, match="missing must be one of"):
        ARIMA(y_nan, order=(1, 0, 0), missing="x")


@pytest.mark.parametrize("case", ["trend", "no_trend", "integrated", "exog"])
@pytest.mark.parametrize("use_pandas", [False, True])
def test_arima_missing_drop(use_pandas, case):
    # missing="drop" is ignored, as in SARIMAX. Before, it raised a ValueError
    # for a model with a trend or exog
    rng = np.random.default_rng(20270102)
    y = rng.standard_normal(100).cumsum()
    y[[10, 50]] = np.nan
    x = rng.standard_normal(100)
    if use_pandas:
        index = pd.date_range("2000-01-01", periods=100, freq="MS")
        y, x = pd.Series(y, index), pd.Series(x, index, name="x")
    kwargs = {"order": (1, 0, 0)}
    if case == "no_trend":
        kwargs["trend"] = "n"
    elif case == "integrated":
        kwargs["order"] = (1, 1, 0)
    elif case == "exog":
        kwargs["exog"] = x

    with pytest.warns(FutureWarning, match="missing='drop' has no effect"):
        mod = ARIMA(y, missing="drop", **kwargs)
    expected = ARIMA(y, **kwargs)

    assert mod.nobs == expected.nobs
    res, res_expected = mod.fit(), expected.fit()
    assert_allclose(res.params, res_expected.params, rtol=1e-8)
    assert_allclose(res.llf, res_expected.llf, rtol=1e-8)


def test_arima_missing_drop_nan_exog():
    # A nan in exog raises, as in SARIMAX
    from statsmodels.tools.sm_exceptions import MissingDataError

    y, exog = np.random.default_rng(20270102).standard_normal((2, 50))
    exog[5] = np.nan
    with (
        pytest.warns(FutureWarning, match="missing='drop' has no effect"),
        pytest.raises(MissingDataError, match="exog contains"),
    ):
        ARIMA(y, exog=exog, order=(1, 0, 0), missing="drop")


def _start_params_model(fixed):
    import contextlib

    rng = np.random.default_rng(20261135)
    e = rng.standard_normal(100)
    y = np.empty(100)
    y[0] = e[0]
    for t in range(1, 100):
        y[t] = 0.5 * y[t - 1] + e[t]
    mod = ARIMA(10 + y, order=(1, 0, 0))
    if fixed:
        return mod, mod.fix_params({"const": 10.0})
    return mod, contextlib.nullcontext()


@pytest.mark.parametrize(
    "fixed, includes_fixed, start_params",
    [
        (False, False, [0.5]),
        (False, False, [10.0, 0.5]),
        (False, True, [10.0, 0.5]),
        (True, True, [10.0, 0.5]),
        (True, False, []),
        (True, False, [0.5, 1.0, 1.0]),
        (True, False, [10.0, 0.5, 1.0, 1.0]),
    ],
)
def test_fit_start_params_wrong_length(fixed, includes_fixed, start_params):
    # These lengths raised an IndexError or a ValueError from numpy, or
    # are too long for the free parameters
    mod, fix = _start_params_model(fixed)
    n_params = 2 if fixed and not includes_fixed else 3
    msg = f"start_params has {len(start_params)} elements, but the model has"
    with fix, pytest.raises(ValueError, match=f"{msg} {n_params} "):
        mod.fit(start_params=start_params, includes_fixed=includes_fixed)


@pytest.mark.parametrize("includes_fixed", [False, True])
def test_fit_start_params_too_long_deprecated(includes_fixed):
    # Extra elements returned a result with as many parameters as elements.
    # They are deprecated and the result is unchanged
    from statsmodels.tsa.statespace import sarimax

    mod, _ = _start_params_model(False)
    start_params = [10.0, 0.5, 1.0, 9.0, 9.0]
    with pytest.warns(FutureWarning, match="start_params has 5 elements, but"):
        res = mod.fit(start_params=start_params, includes_fixed=includes_fixed)
    expected = sarimax.SARIMAX.fit(
        mod, start_params=start_params, includes_fixed=includes_fixed, disp=0
    )
    assert res.params.shape == (5,)
    # Two runs of the optimizer can differ by rounding, for example on macOS.
    # Other start parameters change the estimates by more than 1e-7
    assert_allclose(res.params, expected.params, rtol=1e-8)
    assert_allclose(res.forecast(3), expected.forecast(3), rtol=1e-8)


@pytest.mark.parametrize(
    "includes_fixed, start_params, expected_start",
    [(True, [10.0, 0.5, 1.0, 9.0], [10.0, 0.5, 1.0]), (False, [0.5], [0.5, 0.5])],
)
def test_fit_start_params_fixed_deprecated(includes_fixed, start_params, expected_start):
    # With fixed parameters, extra elements were ignored and a single
    # element was used for every free parameter
    mod, fix = _start_params_model(True)
    with fix:
        with pytest.warns(FutureWarning, match="This is deprecated and will raise"):
            res = mod.fit(start_params=start_params, includes_fixed=includes_fixed)
        expected = mod.fit(start_params=expected_start, includes_fixed=includes_fixed)
    assert res.params.shape == (3,)
    # Two runs of the optimizer can differ by rounding, for example on macOS.
    # Other start parameters change the estimates by more than 1e-7
    assert_allclose(res.params, expected.params, rtol=1e-8)


@pytest.mark.parametrize(
    "fixed, includes_fixed, start_params",
    [
        (False, False, [10.0, 0.5, 1.0]),
        (False, True, [10.0, 0.5, 1.0]),
        (True, False, [0.5, 1.0]),
        (True, True, [10.0, 0.5, 1.0]),
    ],
)
def test_fit_start_params_right_length(fixed, includes_fixed, start_params):
    # The right number of elements does not warn
    import warnings

    mod, fix = _start_params_model(fixed)
    with fix, warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = mod.fit(start_params=start_params, includes_fixed=includes_fixed)
    assert res.params.shape == (3,)


def _arma11_data(nobs, integrated=False):
    rng = np.random.default_rng(20261121)
    eps = rng.standard_normal(nobs)
    exog = rng.standard_normal(nobs)
    endog = np.zeros(nobs)
    for t in range(1, nobs):
        endog[t] = 0.6 * endog[t - 1] + eps[t] + 0.3 * eps[t - 1]
    if integrated:
        endog = np.cumsum(endog)
    return endog, exog


@pytest.mark.parametrize("copy_initialization", [False, True])
@pytest.mark.parametrize("use_exog", [False, True])
def test_append_copy_initialization(copy_initialization, use_exog):
    # append(copy_initialization=True) raised a TypeError since ARIMA does
    # not accept the initialization keyword argument that append passes to
    # clone. ARIMA without a trend is SARIMAX with the same order and exog,
    # so SARIMAX's append with the same option is the reference. The
    # original models have a known initialization that differs from the
    # default, so copying it changes the results.
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    endog, exog = _arma11_data(120)
    exog_kwargs = {"exog": exog[:100]} if use_exog else {}
    mod = ARIMA(endog[:100], order=(1, 0, 1), trend="n", **exog_kwargs)
    ref_mod = SARIMAX(endog[:100], order=(1, 0, 1), **exog_kwargs)
    initial_state = np.array([2.0, -1.0])
    initial_state_cov = np.diag([0.5, 0.1])
    for model in (mod, ref_mod):
        model.ssm.initialize_known(initial_state, initial_state_cov)
    params = [0.6, 0.3, 1.0]
    if use_exog:
        params = [0.5] + params
    res = mod.smooth(params)
    ref = ref_mod.smooth(params)

    exog_kwargs = {"exog": exog[100:]} if use_exog else {}
    res = res.append(
        endog[100:], copy_initialization=copy_initialization, **exog_kwargs
    )
    ref = ref.append(
        endog[100:], copy_initialization=copy_initialization, **exog_kwargs
    )
    assert_allclose(res.llf, ref.llf, rtol=1e-10)
    assert_allclose(res.smoothed_state, ref.smoothed_state, rtol=1e-10)
    if copy_initialization:
        assert_allclose(res.filter_results.initial_state, initial_state)
        assert_allclose(res.filter_results.initial_state_cov, initial_state_cov)
    else:
        # The default initialization is the stationary one
        assert res.model.ssm.initialization.initialization_type == "stationary"


def test_append_copy_initialization_integrated():
    # With integration, the default initialization is approximate diffuse,
    # and the loglikelihood excludes the first observation. The new model
    # keeps the copied initialization and this burn-in, as apply does.
    # SARIMAX's append drops the burn-in when it copies the initialization,
    # so it is given explicitly to the reference.
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    endog, _ = _arma11_data(120, integrated=True)
    params = [0.6, 0.3, 1.0]
    res = ARIMA(endog[:100], order=(1, 1, 1)).smooth(params)
    ref = SARIMAX(endog[:100], order=(1, 1, 1)).smooth(params)
    assert res.loglikelihood_burn == 1
    res = res.append(endog[100:], copy_initialization=True)
    expected = ref.apply(endog, copy_initialization=True)
    assert res.loglikelihood_burn == 1
    assert_allclose(res.llf, expected.llf, rtol=1e-10)
    assert_allclose(res.smoothed_state, expected.smoothed_state, rtol=1e-10)
    expected = ref.append(endog[100:], copy_initialization=True, loglikelihood_burn=1)
    assert_allclose(res.llf, expected.llf, rtol=1e-10)


@pytest.mark.parametrize(
    "method, method_kwargs, start_params",
    [
        ("statespace", {"maxiter": 100}, None),
        ("statespace", {"maxiter": 100}, [0.5, 0.2, 1.0]),
        ("innovations_mle", {}, None),
    ],
    ids=["statespace", "statespace-start_params", "innovations_mle"],
)
def test_fit_method_kwargs_unchanged(method, method_kwargs, start_params):
    # fit added arguments of the model, such as enforce_stationarity, to the
    # dictionary of the caller, so that a second fit with it raised "Cannot
    # override model level value"
    endog, _ = _arma11_data(100)
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    original = dict(method_kwargs)
    kwargs = {"method": method, "method_kwargs": method_kwargs}
    if start_params is not None:
        kwargs["start_params"] = start_params
    res = mod.fit(**kwargs)
    assert method_kwargs == original
    desired = mod.fit(**{**kwargs, "method_kwargs": dict(original)})
    # Two runs of the optimizer can differ by rounding, for example on macOS,
    # and by more with the numerical derivatives of innovations_mle
    rtol = 1e-5 if method == "innovations_mle" else 1e-8
    assert_allclose(res.params, desired.params, rtol=rtol)
    res = mod.fit(**kwargs)
    assert_allclose(res.params, desired.params, rtol=rtol)


def test_fit_method_kwargs_fixed_params_not_kept():
    # With fixed parameters, fit added them to the dictionary of the caller,
    # so that a later fit with it, without fixed parameters, fixed them too
    endog, _ = _arma11_data(100)
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    method_kwargs = {"unbiased": False}
    with mod.fix_params({"ar.L1": 0.5}):
        res_fixed = mod.fit(method="hannan_rissanen", method_kwargs=method_kwargs)
    assert method_kwargs == {"unbiased": False}
    assert_allclose(res_fixed.params[0], 0.5)
    res = mod.fit(method="hannan_rissanen", method_kwargs=method_kwargs)
    desired = hannan_rissanen(
        endog, ar_order=1, ma_order=1, demean=False, unbiased=False
    ).parameters
    assert_allclose(res.params, desired.params, rtol=1e-13)
    assert abs(res.params[0] - 0.5) > 0.01


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
def test_trend_offset_numpy_int_scalar(int_type):
    # A NumPy integer trend_offset kept its dtype in the time trend. With 300
    # observations int8 and uint8 overflowed
    rng = np.random.default_rng(4)
    endog = 0.05 * np.arange(300) + 0.1 * np.cumsum(rng.standard_normal(300))
    expected_mod = ARIMA(endog, order=(1, 0, 0), trend="ct", trend_offset=3)
    params = expected_mod.start_params
    expected = expected_mod.smooth(params)
    mod = ARIMA(endog, order=(1, 0, 0), trend="ct", trend_offset=int_type(3))
    res = mod.smooth(params)
    assert_allclose(mod.exog, expected_mod.exog, rtol=1e-12)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    assert_allclose(res.forecast(3), expected.forecast(3), rtol=1e-12)
    res = res.append(endog[:5])
    expected = expected.append(endog[:5])
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    assert_allclose(res.forecast(3), expected.forecast(3), rtol=1e-12)


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
@pytest.mark.parametrize("how", ["rows", "columns"])
def test_oos_exog_labels(trend, how):
    # The rows of a labelled exog are paired with the forecast periods and its
    # columns with the exog of the model by position, with a warning where
    # matching them by label changes the forecasts. The trend columns that
    # ARIMA adds to the exog are not part of it.
    rng = np.random.default_rng(20261221)
    index = pd.date_range("2000-01-01", periods=40, freq="QS")
    exog = pd.DataFrame(
        rng.standard_normal((40, 2)), index=index, columns=["a", "b"]
    )
    endog = exog["a"] - 0.5 * exog["b"] + rng.standard_normal(40)
    mod = ARIMA(endog, exog=exog, order=(1, 0, 0), trend=trend)
    res = mod.filter(mod.start_params)
    future = pd.date_range(index[-1], periods=4, freq="QS")[1:]
    new = pd.DataFrame(
        [[1.0, 0.5], [2.0, -1.0], [3.0, 0.2]], index=future, columns=["a", "b"]
    )
    reordered = new.iloc[::-1] if how == "rows" else new[["b", "a"]]
    with pytest.warns(LabelMatchingWarning, match="ARIMAResults.forecast") as rec:
        actual = res.forecast(3, exog=reordered)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    assert_allclose(actual, res.forecast(3, exog=reordered.to_numpy()))
    with option_context("future.match_labels", True):
        actual = res.forecast(3, exog=reordered)
        assert_allclose(actual, res.forecast(3, exog=new))
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            res.forecast(3, exog=new.reset_index(drop=True))


def _fixed_params_model(trend, order=(1, 0, 1), **kwargs):
    rng = np.random.default_rng(20261222)
    nobs = 150
    exog = pd.DataFrame(
        {"feat": rng.standard_normal(nobs), "other": rng.standard_normal(nobs)}
    )
    errors = arma_generate_sample([1, -0.5], [1, 0.3], nobs, distrvs=rng.standard_normal)
    endog = pd.Series(1.0 + 0.5 * exog["feat"].to_numpy() + errors, name="y")
    return ARIMA(endog, exog=exog, order=order, trend=trend, **kwargs)


@pytest.mark.parametrize("method", ["innovations_mle", "statespace"])
@pytest.mark.parametrize("trend", ["c", "n"])
@pytest.mark.parametrize(
    "fixed_params",
    [
        {"feat": 0.5},
        {"ar.L1": 0.4},
        {"ma.L1": 0.2, "feat": 0.5},
        {"sigma2": 1.5, "other": 0.0},
    ],
    ids=str,
)
def test_fixed_params_gls_state_space(method, trend, fixed_params):
    # With regression effects, the fit uses GLS, unless the method is the
    # default, state space. The maximum likelihood estimates are those of the
    # constrained state space fit.
    mod = _fixed_params_model(trend)
    with mod.fix_params(fixed_params):
        res = mod.fit(method=method, gls=True)
        expected = mod.fit()
    assert res.fit_details.converged
    assert_allclose(res.params, expected.params, rtol=1e-3, atol=1e-3)
    assert_allclose(res.llf, expected.llf, rtol=1e-5)
    for name, value in fixed_params.items():
        assert_allclose(res.params[name], value, rtol=1e-12)
    assert list(res.params.index) == list(expected.params.index)


@pytest.mark.parametrize("trend", ["c", "ct"])
def test_fixed_params_hannan_rissanen_gls(trend):
    # With a trend, the fit of Hannan-Rissanen uses GLS
    mod = _fixed_params_model(trend)
    fixed_params = {"feat": 0.5, "ar.L1": 0.4}
    with mod.fix_params(fixed_params):
        res = mod.fit(method="hannan_rissanen")
    for name, value in fixed_params.items():
        assert_allclose(res.params[name], value, rtol=1e-12)
    # The estimates of the GLS estimator, which names the columns of an array
    # x1, x2, ...
    names = mod.exog_names
    desired = gls(
        mod.endog,
        exog=pd.DataFrame(mod.exog, columns=names),
        order=(1, 0, 1),
        include_constant=False,
        arma_estimator="hannan_rissanen",
        fixed_params=fixed_params,
    ).parameters
    assert_allclose(res.params, desired.params, rtol=1e-10)
    assert abs(res.params["ma.L1"] - 0.3) < 0.3


def test_fixed_params_innovations_mle():
    # Without regression effects, innovations_mle is called directly
    endog, _ = _arma11_data(200)
    mod = ARIMA(endog, order=(1, 0, 1), trend="n")
    fixed_params = {"ar.L1": 0.4}
    with mod.fix_params(fixed_params):
        res = mod.fit(method="innovations_mle")
        expected = mod.fit()
    desired = innovations_mle(
        endog, order=(1, 0, 1), demean=False, fixed_params=fixed_params
    ).parameters
    # Two runs of the optimizer agree only up to its tolerance on macOS
    assert_allclose(res.params, desired.params, rtol=1e-6)
    assert_allclose(res.params, expected.params, rtol=1e-3, atol=1e-3)
    assert_allclose(res.params[0], 0.4)


@pytest.mark.parametrize("method", ["yule_walker", "burg", "innovations"])
@pytest.mark.parametrize("trend", ["n", "c"])
def test_fixed_params_unsupported_methods(method, trend):
    # These methods cannot fix parameters
    endog, _ = _arma11_data(100)
    order = (0, 0, 1) if method == "innovations" else (1, 0, 0)
    mod = ARIMA(endog, order=order, trend=trend)
    with mod.fix_params({mod.param_names[-2]: 0.5}):
        with pytest.raises(
            ValueError, match="only the methods .* can be used; got '" + method
        ):
            mod.fit(method=method)


def test_fixed_params_gls_integrated():
    # The fixed parameters of a differenced model with a trend
    mod = _fixed_params_model("t", order=(1, 1, 0))
    fixed_params = {"drift": 0.01, "ar.L1": 0.3}
    with mod.fix_params(fixed_params):
        with pytest.warns(UserWarning, match="differenced"):
            res = mod.fit(method="innovations_mle")
    assert_allclose(res.params[["drift", "ar.L1"]], [0.01, 0.3])


RESULTS_PATH = Path(__file__).resolve().parents[2] / "tests" / "results"


@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize(
    "name, order",
    [
        ("arma11", (1, 0, 1)),
        ("arma14", (1, 0, 4)),
        ("arma41", (4, 0, 1)),
        ("arma22", (2, 0, 2)),
        ("arma50", (5, 0, 0)),
        ("arma02", (0, 0, 2)),
    ],
)
def test_arma_gretl(name, order, constant):
    name += "c" if constant else ""
    ref = getattr(results_arma, f"Y_{name}")("mle")
    endog = pd.read_csv(RESULTS_PATH / "y_arma_data.csv")[f"y_{name}"]
    mod = ARIMA(endog, order=order, trend="c" if constant else "n")

    # At the estimates of gretl. Its standard errors use a numerical Hessian.
    params = np.r_[ref.params, ref.sigma2]
    res = mod.smooth(params, cov_type="approx")
    assert_allclose(res.llf, ref.llf, rtol=1e-10)
    assert_allclose(res.bse.iloc[:-1], ref.bse, rtol=2e-3)
    # The first residuals of the ARMA(4, 1) with a constant, which is close to
    # the unit circle, differ by up to 3e-4, all others by less than 1e-4
    assert_allclose(res.resid, ref.resid, atol=3e-4)
    if hasattr(ref, "forecast"):
        fcast = res.get_forecast(10)
        assert_allclose(fcast.predicted_mean, ref.forecast, rtol=1e-5)
        assert_allclose(fcast.se_mean, ref.forecasterr, rtol=1e-5)

    # The estimates differ by less than 1% of their standard errors
    res = mod.fit()
    assert_allclose(res.llf, ref.llf, atol=2e-5)
    assert_allclose((res.params - params) / res.bse, 0, atol=1e-2)


@pytest.mark.parametrize(
    "ref, order, trend, forecast",
    [
        # A constant of the differenced series is a trend of the levels
        (arima111_results.results, (1, 1, 1), "t", "fc111c"),
        (arima111nc_results.results, (1, 1, 1), "n", "fc111nc"),
        (arima211_results.results, (2, 1, 1), "t", "fc211c"),
        (arima211nc_results.results, (2, 1, 1), "n", "fc211nc"),
        (arima112nc_results.results, (1, 1, 2), "n", None),
    ],
)
def test_arima_stata_gretl(ref, order, trend, forecast):
    mod = ARIMA(dta["cpi"], order=order, trend=trend)
    # Stata reports sigma. The standard errors of both are from the OPG.
    params = np.r_[ref.params[:-1], ref.params[-1] ** 2]
    res = mod.smooth(params, cov_type="opg")
    # The approximate diffuse initialization changes the log-likelihood of the
    # differenced data used by Stata a little
    assert_allclose(res.llf, ref.llf, atol=3e-4)
    k = len(params)
    bse = np.sqrt(np.diag(np.reshape(ref.cov_params, (k, k))))
    assert_allclose(res.bse.iloc[:-1], bse[:-1], rtol=5e-6)

    res = mod.fit()
    assert_allclose(res.llf, ref.llf, atol=3e-4)
    assert_allclose((res.params - params) / res.bse, 0, atol=1e-2)

    if forecast is not None:
        # gretl estimated the model with the data to 2009Q3 and then forecast
        # from 2000Q1 on, with standard errors printed with 4 decimals
        fcasts = results_arima.forecast_results
        pred = res.get_prediction(164, 164 + len(fcasts) - 1, dynamic=True)
        assert_allclose(pred.predicted_mean, fcasts[f"{forecast}dyn"], rtol=5e-5)
        assert_allclose(pred.se_mean, fcasts[f"{forecast}dynse"], rtol=5e-4)


# R 4.6.2 stats::arima, see tsa/tests/results/generate_results_arima.R
R_ARIMA = json.loads((RESULTS_PATH / "results_arima_r.json").read_text())
R_DRIVERS = pd.DataFrame(
    {key: R_ARIMA["data"][key] for key in ("drivers", "petrol", "law")}
)
AIRLINE = {"order": (0, 1, 1), "seasonal_order": (0, 1, 1, 12)}
SEASONAL_AR = {"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 12)}
# name: (data, arguments of ARIMA, fixed parameters)
R_SPECS = {
    "c": ("infl", {"order": (1, 0, 1), "trend": "c"}, {}),
    "t": ("infl", {"order": (1, 0, 1), "trend": "t"}, {}),
    "ct": ("infl", {"order": (1, 0, 1), "trend": "ct"}, {}),
    "ctt": ("infl", {"order": (1, 0, 1), "trend": "ctt"}, {}),
    "trend_offset": (
        "infl50",
        {"order": (1, 0, 1), "trend": "ct", "trend_offset": 51},
        {},
    ),
    "drift": ("gdp", {"order": (1, 1, 1), "trend": "t"}, {}),
    "sparse": ("infl", {"order": ([1, 3], 0, 0)}, {}),
    "seasonal": ("air", AIRLINE, {}),
    "seasonal_ar": ("drivers", SEASONAL_AR, {}),
    "seasonal_exog": (
        "drivers180",
        {**SEASONAL_AR, "exog": R_DRIVERS[["petrol", "law"]].iloc[:-12]},
        {},
    ),
    "fixed": ("infl", {"order": (1, 0, 1)}, {"ar.L1": 0.9}),
    "fixed_seasonal": ("air", AIRLINE, {"ma.S.L12": -0.5}),
}


def _r_arima(name):
    """The model, and the parameters and standard errors of R in its order"""
    data, kwargs, fixed = R_SPECS[name]
    endog = {
        "infl": np.asarray(dta["infl"]),
        "infl50": np.asarray(dta["infl"])[50:],
        "gdp": 100 * np.log(np.asarray(dta["realgdp"])),
        "air": np.asarray(R_ARIMA["data"]["air"]),
        "drivers": R_DRIVERS["drivers"],
        "drivers180": R_DRIVERS["drivers"].iloc[:-12],
    }[data]
    ref = R_ARIMA["arima"][name]
    # R has the coefficients of the regressors last, and none for sigma2
    params = pd.Series(ref["params"], index=ref["names"])
    bse = pd.Series(ref["bse"], index=ref["bse_names"]).reindex(params.index)
    is_arma = params.index.str.match(r"s?(ar|ma)\d+$")
    order = np.r_[np.flatnonzero(~is_arma), np.flatnonzero(is_arma)]
    if name == "sparse":
        order = np.delete(order, list(params.index[order]).index("ar2"))
    params = np.r_[params.iloc[order], ref["sigma2"]]
    return ARIMA(endog, **kwargs), ref, params, bse.iloc[order].to_numpy(), fixed


@pytest.mark.parametrize("name", list(R_SPECS))
def test_arima_r(name):
    mod, ref, params, bse, fixed = _r_arima(name)
    # R gives the diffuse states a variance of 1e6 times sigma2, which changes
    # its log-likelihood by up to 0.003 if there is integration
    atol = 5e-3 if mod.k_diff or mod.k_seasonal_diff else 0
    res = mod.smooth(params)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10, atol=atol)
    oos = {}
    if name == "seasonal_exog":
        oos["exog"] = R_DRIVERS[["petrol", "law"]].iloc[-12:]
    fcast = res.get_forecast(12, **oos)
    assert_allclose(fcast.predicted_mean, ref["forecast"], rtol=1e-7)
    assert_allclose(fcast.se_mean, ref["forecast_se"], rtol=1e-8)

    # The Hessian of R is numerical, with steps of 0.001
    if fixed:
        res = mod.fit_constrained(fixed, cov_type="approx")
    elif name == "seasonal":
        # L-BFGS-B stops 0.06 standard errors from the maximum
        options = {"method": "nm", "maxiter": 1000, "xtol": 1e-8, "ftol": 1e-12}
        res = mod.fit(cov_type="approx", method_kwargs=options)
    else:
        res = mod.fit(cov_type="approx")
    free = np.flatnonzero(~np.isnan(bse))
    res_bse = np.asarray(res.bse)[free]
    assert_allclose(res.llf, ref["llf"], atol=atol + 5e-5)
    assert_allclose(res_bse, bse[free], rtol=2e-3)
    diff = np.asarray(res.params) - params
    assert_allclose(diff[free] / res_bse, 0, atol=1e-2)
    if fixed:
        assert_equal(res.params[mod.param_names.index(*fixed)], *fixed.values())


@pytest.mark.parametrize(
    "name", ["sparse", "seasonal", "seasonal_exog", "drift", "fixed", "fixed_seasonal"]
)
def test_arima_innovations_mle_r(name):
    mod, ref, params, bse, fixed = _r_arima(name)
    with warnings.catch_warnings():
        # exog is differenced before GLS
        warnings.filterwarnings("ignore", "Provided `endog`")
        res = mod.fit_constrained(fixed, method="innovations_mle", cov_type="none")
    atol = 5e-3 if mod.k_diff or mod.k_seasonal_diff else 1e-8
    assert_allclose(res.llf, ref["llf"], atol=atol)
    free = np.flatnonzero(~np.isnan(bse))
    diff = np.asarray(res.params) - params
    assert_allclose(diff[free] / bse[free], 0, atol=1e-2)
    assert_allclose(res.params[-1:], params[-1:], rtol=1e-4)


def test_arima_concentrate_scale_r():
    _, ref, params, bse, _ = _r_arima("c")
    mod = ARIMA(dta["infl"], order=(1, 0, 1), concentrate_scale=True)
    res = mod.smooth(params[:-1], cov_type="approx")
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)
    assert_allclose(res.scale, ref["sigma2"], rtol=1e-8)
    assert_allclose(res.bse, bse, rtol=2e-3)
    assert_allclose(res.get_forecast(12).se_mean, ref["forecast_se"], rtol=1e-8)


def test_arima_impulse_responses_r():
    mod, _, params, _, _ = _r_arima("c")
    irf = mod.smooth(params).impulse_responses(12)
    assert_allclose(irf, R_ARIMA["irf"], rtol=1e-10)


@pytest.mark.parametrize("method", ["yule_walker", "burg"])
def test_arima_gls_ar_estimators_r(method):
    # Feasible GLS from ar.yw or ar.burg and nlme::gls
    mod = ARIMA(dta["infl"], exog=dta["unemp"], order=(2, 0, 0))
    res = mod.fit(method=method, cov_type="none")
    assert_allclose(res.params.iloc[:4], R_ARIMA["fgls"][method], rtol=1e-8)


@pytest.mark.parametrize("name, order", [("arma11", (1, 0, 1)), ("arma12", (1, 0, 2))])
def test_arima_hannan_rissanen_r(name, order):
    # The regression step from itsmr::hannan and the bias correction, which is the
    # default, from one Gauss-Newton iteration of nls
    ref = R_ARIMA["hannan_rissanen"]
    mod = ARIMA(ref["x"], order=order, trend="n")
    method_kwargs = {"initial_ar_order": 20 + order[0] + order[2]}
    fit_kwargs = {"method": "hannan_rissanen", "cov_type": "none"}
    res = mod.fit(method_kwargs=method_kwargs, **fit_kwargs)
    assert_allclose(res.params[:-1], ref[name]["step3"], rtol=1e-8)
    method_kwargs["unbiased"] = False
    res = mod.fit(method_kwargs=method_kwargs, **fit_kwargs)
    assert_allclose(res.params[:-1], ref[name]["step2"], rtol=1e-10)
