"""
Tests for prediction of state space models

Author: Chad Fulton
License: Simplified-BSD
"""

import re
import warnings

import numpy as np
from numpy.testing import assert_, assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels import datasets
from statsmodels.regression.recursive_ls import RecursiveLS
from statsmodels.tsa.statespace import (
    dynamic_factor_mq,
    mlemodel,
    sarimax,
    varmax,
)
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.kalman_filter import (
    MEMORY_CONSERVE,
    MEMORY_NO_FORECAST_MEAN,
    KalmanFilter,
)
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.statespace.tests.test_impulse_responses import TVSS

dta = datasets.macrodata.load_pandas().data
dta.index = pd.period_range(start="1959Q1", end="2009Q3", freq="Q")


def test_predict_dates():
    index = pd.date_range(start="1950-01-01", periods=11, freq="D")
    rs = np.random.RandomState(324328)
    endog = pd.Series(rs.normal(size=10), index=index[:-1])

    # Basic test
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    res = mod.filter(mod.start_params)

    # In-sample prediction should have the same index
    pred = res.predict()
    assert_equal(len(pred), mod.nobs)
    assert_equal(pred.index.values, index[:-1].values)
    # Out-of-sample forecasting should extend the index appropriately
    fcast = res.forecast()
    assert_equal(fcast.index[0], index[-1])

    # Simple differencing in the SARIMAX model should eliminate dates of
    # series eliminated due to differencing
    mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)
    res = mod.filter(mod.start_params)
    pred = res.predict()
    # In-sample prediction should lose the first index value
    assert_equal(mod.nobs, endog.shape[0] - 1)
    assert_equal(len(pred), mod.nobs)
    assert_equal(pred.index.values, index[1:-1].values)
    # Out-of-sample forecasting should still extend the index appropriately
    fcast = res.forecast()
    assert_equal(fcast.index[0], index[-1])

    # Simple differencing again, this time with a more complex differencing
    # structure
    mod = sarimax.SARIMAX(
        endog, order=(1, 2, 0), seasonal_order=(0, 1, 0, 4), simple_differencing=True
    )
    res = mod.filter(mod.start_params)
    pred = res.predict()
    # In-sample prediction should lose the first 6 index values
    assert_equal(mod.nobs, endog.shape[0] - (4 + 2))
    assert_equal(len(pred), mod.nobs)
    assert_equal(pred.index.values, index[4 + 2 : -1].values)
    # Out-of-sample forecasting should still extend the index appropriately
    fcast = res.forecast()
    assert_equal(fcast.index[0], index[-1])


def test_memory_no_predicted():
    # Tests for forecasts with memory_no_predicted is set
    endog = [0.5, 1.2, 0.4, 0.6]

    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    res1 = mod.filter([0.5, 1.0])
    mod.ssm.memory_no_predicted = True
    res2 = mod.filter([0.5, 1.0])

    # Make sure we really didn't store all of the values in res2
    assert_equal(res1.predicted_state.shape, (1, 5))
    assert_(res2.predicted_state is None)
    assert_equal(res1.predicted_state_cov.shape, (1, 1, 5))
    assert_(res2.predicted_state_cov is None)

    # Check that we can't do dynamic in-sample prediction
    with pytest.raises(ValueError):
        res2.predict(dynamic=True)
    with pytest.raises(ValueError):
        res2.get_prediction(dynamic=True)

    # Make sure the point forecasts are the same
    assert_allclose(res1.forecast(10), res2.forecast(10))

    # Make sure the confidence intervals are the same
    fcast1 = res1.get_forecast(10)
    fcast2 = res1.get_forecast(10)

    assert_allclose(fcast1.summary_frame(), fcast2.summary_frame())


@pytest.mark.parametrize("use_exog", [True, False])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
def test_concatenated_predict_sarimax(use_exog, trend):
    endog = np.arange(100).reshape(100, 1) * 1.0
    exog = np.ones(100) if use_exog else None
    if use_exog:
        exog[10:30] = 2.0

    trend_params = [0.1]
    ar_params = [0.5]
    exog_params = [1.2]
    var_params = [1.0]

    params = []
    if trend in ["c", "t"]:
        params += trend_params
    params += ar_params
    if use_exog:
        params += exog_params
    params += var_params

    y1 = endog.copy()
    y1[-50:] = np.nan
    mod1 = sarimax.SARIMAX(y1, order=(1, 1, 0), trend=trend, exog=exog)
    res1 = mod1.smooth(params)
    p1 = res1.get_prediction()
    pr1 = p1.prediction_results

    x2 = exog[:50] if use_exog else None
    mod2 = sarimax.SARIMAX(endog[:50], order=(1, 1, 0), trend=trend, exog=x2)
    res2 = mod2.smooth(params)
    x2f = exog[50:] if use_exog else None
    p2 = res2.get_prediction(start=0, end=99, exog=x2f)
    pr2 = p2.prediction_results

    attrs = (
        pr1.representation_attributes + pr1.filter_attributes + pr1.smoother_attributes
    )
    for key in attrs:
        assert_allclose(getattr(pr2, key), getattr(pr1, key))


@pytest.mark.parametrize("use_exog", [True, False])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
def test_concatenated_predict_varmax(use_exog, trend):
    endog = np.arange(200).reshape(100, 2) * 1.0
    exog = np.ones(100) if use_exog else None

    trend_params = [0.1, 0.2]
    var_params = [0.5, -0.1, 0.0, 0.2]
    exog_params = [1.0, 2.0]
    cov_params = [1.0, 0.0, 1.0]

    params = []
    if trend in ["c", "t"]:
        params += trend_params
    params += var_params
    if use_exog:
        params += exog_params
    params += cov_params

    y1 = endog.copy()
    y1[-50:] = np.nan
    mod1 = varmax.VARMAX(y1, order=(1, 0), trend=trend, exog=exog)
    res1 = mod1.smooth(params)
    p1 = res1.get_prediction()
    pr1 = p1.prediction_results

    x2 = exog[:50] if use_exog else None
    mod2 = varmax.VARMAX(endog[:50], order=(1, 0), trend=trend, exog=x2)
    res2 = mod2.smooth(params)
    x2f = exog[50:] if use_exog else None
    p2 = res2.get_prediction(start=0, end=99, exog=x2f)
    pr2 = p2.prediction_results

    attrs = (
        pr1.representation_attributes + pr1.filter_attributes + pr1.smoother_attributes
    )
    for key in attrs:
        assert_allclose(getattr(pr2, key), getattr(pr1, key))


@pytest.mark.parametrize("use_exog", [True, False])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
def test_predicted_filtered_smoothed_with_nans(use_exog, trend):
    # In this test, we construct a model with only NaN values for `endog`, so
    # that predicted, filtered, and smoothed forecasts should all be the
    # same
    endog = np.zeros(200).reshape(100, 2) * np.nan
    exog = np.ones(100) if use_exog else None

    trend_params = [0.1, 0.2]
    var_params = [0.5, -0.1, 0.0, 0.2]
    exog_params = [1.0, 2.0]
    cov_params = [1.0, 0.0, 1.0]

    params = []
    if trend in ["c", "t"]:
        params += trend_params
    params += var_params
    if use_exog:
        params += exog_params
    params += cov_params

    x_fit = exog[:50] if use_exog else None
    mod = varmax.VARMAX(endog[:50], order=(1, 0), trend=trend, exog=x_fit)
    res = mod.smooth(params)

    x_fcast = exog[50:61] if use_exog else None
    p_pred = res.get_prediction(
        start=0, end=60, information_set="predicted", exog=x_fcast
    )

    f_pred = res.get_prediction(
        start=0, end=60, information_set="filtered", exog=x_fcast
    )

    s_pred = res.get_prediction(
        start=0, end=60, information_set="smoothed", exog=x_fcast
    )

    # Test forecasts
    assert_allclose(s_pred.predicted_mean, p_pred.predicted_mean)
    assert_allclose(s_pred.var_pred_mean, p_pred.var_pred_mean)
    assert_allclose(f_pred.predicted_mean, p_pred.predicted_mean)
    assert_allclose(f_pred.var_pred_mean, p_pred.var_pred_mean)
    assert_allclose(p_pred.predicted_mean[:50], res.fittedvalues)
    assert_allclose(p_pred.var_pred_mean[:50].T, res.forecasts_error_cov)

    p_signal = res.get_prediction(
        start=0, end=60, information_set="predicted", signal_only=True, exog=x_fcast
    )

    f_signal = res.get_prediction(
        start=0, end=60, information_set="filtered", signal_only=True, exog=x_fcast
    )

    s_signal = res.get_prediction(
        start=0, end=60, information_set="smoothed", signal_only=True, exog=x_fcast
    )

    # Test signal predictions
    assert_allclose(s_signal.predicted_mean, p_signal.predicted_mean)
    assert_allclose(s_signal.var_pred_mean, p_signal.var_pred_mean)
    assert_allclose(f_signal.predicted_mean, p_signal.predicted_mean)
    assert_allclose(f_signal.var_pred_mean, p_signal.var_pred_mean)

    if use_exog is False and trend == "n":
        assert_allclose(p_signal.predicted_mean[:50], res.fittedvalues)
        assert_allclose(p_signal.var_pred_mean[:50].T, res.forecasts_error_cov)
    else:
        assert_allclose(
            p_signal.predicted_mean[:50] + mod["obs_intercept"], res.fittedvalues
        )
        assert_allclose(
            (p_signal.var_pred_mean[:50] + mod["obs_cov"]).T, res.forecasts_error_cov
        )


def test_predicted_filtered_smoothed_with_nans_TVSS():
    mod = TVSS(np.zeros((50, 2)) * np.nan)
    mod.ssm.initialize_known([1.2, 0.8], np.eye(2))
    res = mod.smooth([])

    mod_oos = TVSS(np.zeros((11, 2)) * np.nan)
    kwargs = {
        key: mod_oos[key]
        for key in [
            "obs_intercept",
            "design",
            "obs_cov",
            "transition",
            "selection",
            "state_cov",
        ]
    }

    p_pred = res.get_prediction(start=0, end=60, information_set="predicted", **kwargs)

    f_pred = res.get_prediction(start=0, end=60, information_set="filtered", **kwargs)

    s_pred = res.get_prediction(start=0, end=60, information_set="smoothed", **kwargs)

    # Test forecasts
    assert_allclose(s_pred.predicted_mean, p_pred.predicted_mean)
    assert_allclose(s_pred.var_pred_mean, p_pred.var_pred_mean)
    assert_allclose(f_pred.predicted_mean, p_pred.predicted_mean)
    assert_allclose(f_pred.var_pred_mean, p_pred.var_pred_mean)
    assert_allclose(p_pred.predicted_mean[:50], res.fittedvalues)
    assert_allclose(p_pred.var_pred_mean[:50].T, res.forecasts_error_cov)

    p_signal = res.get_prediction(
        start=0, end=60, information_set="predicted", signal_only=True, **kwargs
    )

    f_signal = res.get_prediction(
        start=0, end=60, information_set="filtered", signal_only=True, **kwargs
    )

    s_signal = res.get_prediction(
        start=0, end=60, information_set="smoothed", signal_only=True, **kwargs
    )

    # Test signal predictions
    assert_allclose(s_signal.predicted_mean, p_signal.predicted_mean)
    assert_allclose(s_signal.var_pred_mean, p_signal.var_pred_mean)
    assert_allclose(f_signal.predicted_mean, p_signal.predicted_mean)
    assert_allclose(f_signal.var_pred_mean, p_signal.var_pred_mean)
    assert_allclose(
        p_signal.predicted_mean[:50] + mod["obs_intercept"].T, res.fittedvalues
    )
    assert_allclose(
        (p_signal.var_pred_mean[:50] + mod["obs_cov"].T).T, res.forecasts_error_cov
    )


@pytest.mark.parametrize("use_exog", [True, False])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
def test_predicted_filtered_smoothed_varmax(use_exog, trend):
    endog = np.log(dta[["realgdp", "cpi"]])
    if trend in ["n", "c"]:
        endog = endog.diff().iloc[1:] * 100
    if trend == "n":
        endog -= endog.mean()
    exog = np.ones(100) if use_exog else None
    if use_exog:
        exog[20:40] = 2.0

    trend_params = [0.1, 0.2]
    var_params = [0.5, -0.1, 0.0, 0.2]
    exog_params = [1.0, 2.0]
    cov_params = [1.0, 0.0, 1.0]

    params = []
    if trend in ["c", "t"]:
        params += trend_params
    params += var_params
    if use_exog:
        params += exog_params
    params += cov_params

    x_fit = exog[:50] if use_exog else None
    mod = varmax.VARMAX(endog[:50], order=(1, 0), trend=trend, exog=x_fit)

    # Add in an obs_intercept and obs_cov to make the test more comprehensive
    mod["obs_intercept"] = [5, -2.0]
    mod["obs_cov"] = np.array([[1.2, 0.3], [0.3, 3.4]])

    res = mod.smooth(params)

    x_fcast = exog[50:61] if use_exog else None
    p_pred = res.get_prediction(
        start=0, end=60, information_set="predicted", exog=x_fcast
    )

    f_pred = res.get_prediction(
        start=0, end=60, information_set="filtered", exog=x_fcast
    )

    s_pred = res.get_prediction(
        start=0, end=60, information_set="smoothed", exog=x_fcast
    )

    # Test forecasts
    fcast = res.get_forecast(11, exog=x_fcast)

    d = mod["obs_intercept"][:, None]
    Z = mod["design"]
    H = mod["obs_cov"][:, :, None]
    desired_s_signal = Z @ res.smoothed_state
    desired_f_signal = Z @ res.filtered_state
    desired_p_signal = Z @ res.predicted_state[..., :-1]
    assert_allclose(s_pred.predicted_mean[:50], (d + desired_s_signal).T)
    assert_allclose(s_pred.predicted_mean[50:], fcast.predicted_mean)
    assert_allclose(f_pred.predicted_mean[:50], (d + desired_f_signal).T)
    assert_allclose(f_pred.predicted_mean[50:], fcast.predicted_mean)
    assert_allclose(p_pred.predicted_mean[:50], (d + desired_p_signal).T)
    assert_allclose(p_pred.predicted_mean[50:], fcast.predicted_mean)

    desired_s_signal_cov = Z[None, :, :] @ res.smoothed_state_cov.T @ Z.T[None, :, :]
    desired_f_signal_cov = Z[None, :, :] @ res.filtered_state_cov.T @ Z.T[None, :, :]
    desired_p_signal_cov = (
        Z[None, :, :] @ res.predicted_state_cov[..., :-1].T @ Z.T[None, :, :]
    )
    assert_allclose(s_pred.var_pred_mean[:50], (desired_s_signal_cov.T + H).T)
    assert_allclose(s_pred.var_pred_mean[50:], fcast.var_pred_mean)
    assert_allclose(f_pred.var_pred_mean[:50], (desired_f_signal_cov.T + H).T)
    assert_allclose(f_pred.var_pred_mean[50:], fcast.var_pred_mean)
    assert_allclose(p_pred.var_pred_mean[:50], (desired_p_signal_cov.T + H).T)
    assert_allclose(p_pred.var_pred_mean[50:], fcast.var_pred_mean)

    p_signal = res.get_prediction(
        start=0, end=60, information_set="predicted", signal_only=True, exog=x_fcast
    )

    f_signal = res.get_prediction(
        start=0, end=60, information_set="filtered", signal_only=True, exog=x_fcast
    )

    s_signal = res.get_prediction(
        start=0, end=60, information_set="smoothed", signal_only=True, exog=x_fcast
    )

    # Test signal predictions
    fcast_signal = fcast.predicted_mean - d.T
    fcast_signal_cov = (fcast.var_pred_mean.T - H).T
    assert_allclose(
        s_signal.predicted_mean[:50], desired_s_signal.T, rtol=1e-6, atol=1e-8
    )
    assert_allclose(s_signal.predicted_mean[50:], fcast_signal, rtol=1e-6, atol=1e-8)
    assert_allclose(
        f_signal.predicted_mean[:50], desired_f_signal.T, rtol=1e-6, atol=1e-8
    )
    assert_allclose(f_signal.predicted_mean[50:], fcast_signal, rtol=1e-6, atol=1e-8)
    assert_allclose(
        p_signal.predicted_mean[:50], desired_p_signal.T, rtol=1e-6, atol=1e-8
    )
    assert_allclose(p_signal.predicted_mean[50:], fcast_signal, rtol=1e-6, atol=1e-8)

    assert_allclose(
        s_signal.var_pred_mean[:50], desired_s_signal_cov, rtol=1e-6, atol=1e-8
    )
    assert_allclose(s_signal.var_pred_mean[50:], fcast_signal_cov, rtol=1e-6, atol=1e-8)
    assert_allclose(
        f_signal.var_pred_mean[:50], desired_f_signal_cov, rtol=1e-6, atol=1e-8
    )
    assert_allclose(f_signal.var_pred_mean[50:], fcast_signal_cov, rtol=1e-6, atol=1e-8)
    assert_allclose(
        p_signal.var_pred_mean[:50], desired_p_signal_cov, rtol=1e-6, atol=1e-8
    )
    assert_allclose(p_signal.var_pred_mean[50:], fcast_signal_cov, rtol=1e-6, atol=1e-8)


def test_predicted_filtered_smoothed_TVSS():
    mod = TVSS(np.zeros((50, 2)))
    mod.ssm.initialize_known([1.2, 0.8], np.eye(2))
    res = mod.smooth([])

    mod_oos = TVSS(np.zeros((11, 2)) * np.nan)
    kwargs = {
        key: mod_oos[key]
        for key in [
            "obs_intercept",
            "design",
            "obs_cov",
            "transition",
            "selection",
            "state_cov",
        ]
    }

    p_pred = res.get_prediction(start=0, end=60, information_set="predicted", **kwargs)

    f_pred = res.get_prediction(start=0, end=60, information_set="filtered", **kwargs)

    s_pred = res.get_prediction(start=0, end=60, information_set="smoothed", **kwargs)

    p_signal = res.get_prediction(
        start=0, end=60, information_set="predicted", signal_only=True, **kwargs
    )

    f_signal = res.get_prediction(
        start=0, end=60, information_set="filtered", signal_only=True, **kwargs
    )

    s_signal = res.get_prediction(
        start=0, end=60, information_set="smoothed", signal_only=True, **kwargs
    )

    # Test forecasts and signals
    d = mod["obs_intercept"].transpose(1, 0)[:, :, None]
    Z = mod["design"].transpose(2, 0, 1)
    H = mod["obs_cov"].transpose(2, 0, 1)

    fcast = res.get_forecast(11, **kwargs)
    fcast_signal = fcast.predicted_mean - mod_oos["obs_intercept"].T
    fcast_signal_cov = fcast.var_pred_mean - mod_oos["obs_cov"].T

    desired_s_signal = Z @ res.smoothed_state.T[:, :, None]
    desired_f_signal = Z @ res.filtered_state.T[:, :, None]
    desired_p_signal = Z @ res.predicted_state.T[:-1, :, None]
    assert_allclose(
        s_pred.predicted_mean[:50], (d + desired_s_signal)[..., 0], rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        s_pred.predicted_mean[50:], fcast.predicted_mean, rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        f_pred.predicted_mean[:50], (d + desired_f_signal)[..., 0], rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        f_pred.predicted_mean[50:], fcast.predicted_mean, rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        p_pred.predicted_mean[:50], (d + desired_p_signal)[..., 0], rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        p_pred.predicted_mean[50:], fcast.predicted_mean, rtol=1e-6, atol=1e-8
    )

    assert_allclose(
        s_signal.predicted_mean[:50], desired_s_signal[..., 0], rtol=1e-6, atol=1e-8
    )
    assert_allclose(s_signal.predicted_mean[50:], fcast_signal, rtol=1e-6, atol=1e-8)
    assert_allclose(
        f_signal.predicted_mean[:50], desired_f_signal[..., 0], rtol=1e-6, atol=1e-8
    )
    assert_allclose(f_signal.predicted_mean[50:], fcast_signal, rtol=1e-6, atol=1e-8)
    assert_allclose(
        p_signal.predicted_mean[:50], desired_p_signal[..., 0], rtol=1e-6, atol=1e-8
    )
    assert_allclose(p_signal.predicted_mean[50:], fcast_signal, rtol=1e-6, atol=1e-8)

    for t in range(mod.nobs):
        assert_allclose(
            s_pred.var_pred_mean[t],
            Z[t] @ res.smoothed_state_cov[..., t] @ Z[t].T + H[t],
            rtol=1e-6,
            atol=1e-8,
        )
        assert_allclose(
            f_pred.var_pred_mean[t],
            Z[t] @ res.filtered_state_cov[..., t] @ Z[t].T + H[t],
            rtol=1e-6,
            atol=1e-8,
        )
        assert_allclose(
            p_pred.var_pred_mean[t],
            Z[t] @ res.predicted_state_cov[..., t] @ Z[t].T + H[t],
            rtol=1e-6,
            atol=1e-8,
        )

        assert_allclose(
            s_signal.var_pred_mean[t],
            Z[t] @ res.smoothed_state_cov[..., t] @ Z[t].T,
            rtol=1e-6,
            atol=1e-8,
        )
        assert_allclose(
            f_signal.var_pred_mean[t],
            Z[t] @ res.filtered_state_cov[..., t] @ Z[t].T,
            rtol=1e-6,
            atol=1e-8,
        )
        assert_allclose(
            p_signal.var_pred_mean[t],
            Z[t] @ res.predicted_state_cov[..., t] @ Z[t].T,
            rtol=1e-6,
            atol=1e-8,
        )

    assert_allclose(
        s_pred.var_pred_mean[50:], fcast.var_pred_mean, rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        f_pred.var_pred_mean[50:], fcast.var_pred_mean, rtol=1e-6, atol=1e-8
    )
    assert_allclose(
        p_pred.var_pred_mean[50:], fcast.var_pred_mean, rtol=1e-6, atol=1e-8
    )
    assert_allclose(s_signal.var_pred_mean[50:], fcast_signal_cov, rtol=1e-6, atol=1e-8)
    assert_allclose(f_signal.var_pred_mean[50:], fcast_signal_cov, rtol=1e-6, atol=1e-8)
    assert_allclose(p_signal.var_pred_mean[50:], fcast_signal_cov, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("use_exog", [False, True])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
def test_predicted_filtered_dynamic_varmax(use_exog, trend):
    endog = np.log(dta[["realgdp", "cpi"]])
    if trend in ["n", "c"]:
        endog = endog.diff().iloc[1:] * 100
    if trend == "n":
        endog -= endog.mean()
    exog = np.ones(100) if use_exog else None
    if use_exog:
        exog[20:40] = 2.0

    trend_params = [0.1, 0.2]
    var_params = [0.5, -0.1, 0.0, 0.2]
    exog_params = [1.0, 2.0]
    cov_params = [1.0, 0.0, 1.0]

    params = []
    if trend in ["c", "t"]:
        params += trend_params
    params += var_params
    if use_exog:
        params += exog_params
    params += cov_params

    # Compute basic model with 50 observations
    x_fit1 = exog[:50] if use_exog else None
    x_fcast1 = exog[50:61] if use_exog else None
    mod1 = varmax.VARMAX(endog[:50], order=(1, 0), trend=trend, exog=x_fit1)

    res1 = mod1.filter(params)

    # Compute basic model with only 20 observations
    x_fit2 = exog[:20] if use_exog else None
    x_fcast2 = exog[20:61] if use_exog else None
    mod2 = varmax.VARMAX(endog[:20], order=(1, 0), trend=trend, exog=x_fit2)
    res2 = mod2.filter(params)

    # Test predictions
    p1 = res1.get_prediction(start=0, dynamic=20, end=60, exog=x_fcast1)
    p2 = res2.get_prediction(start=0, end=60, exog=x_fcast2)
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(start=2, dynamic=18, end=60, exog=x_fcast1)
    p2 = res2.get_prediction(start=2, end=60, exog=x_fcast2)
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(start=20, dynamic=True, end=60, exog=x_fcast1)
    p2 = res2.get_prediction(start=20, end=60, exog=x_fcast2)
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    # Test predictions, filtered
    p1 = res1.get_prediction(
        start=0, dynamic=20, end=60, exog=x_fcast1, information_set="filtered"
    )
    p2 = res2.get_prediction(start=0, end=60, exog=x_fcast2, information_set="filtered")
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(
        start=2, dynamic=18, end=60, exog=x_fcast1, information_set="filtered"
    )
    p2 = res2.get_prediction(start=2, end=60, exog=x_fcast2, information_set="filtered")
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(
        start=20, dynamic=True, end=60, exog=x_fcast1, information_set="filtered"
    )
    p2 = res2.get_prediction(
        start=20, end=60, exog=x_fcast2, information_set="filtered"
    )
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    # Test signals
    p1 = res1.get_prediction(
        start=0, dynamic=20, end=60, exog=x_fcast1, signal_only=True
    )
    p2 = res2.get_prediction(start=0, end=60, exog=x_fcast2, signal_only=True)
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(
        start=2, dynamic=18, end=60, exog=x_fcast1, signal_only=True
    )
    p2 = res2.get_prediction(start=2, end=60, exog=x_fcast2, signal_only=True)
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(
        start=20, dynamic=True, end=60, exog=x_fcast1, signal_only=True
    )
    p2 = res2.get_prediction(start=20, end=60, exog=x_fcast2, signal_only=True)
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    # Test signal, filtered
    p1 = res1.get_prediction(
        start=0,
        dynamic=20,
        end=60,
        exog=x_fcast1,
        signal_only=True,
        information_set="filtered",
    )
    p2 = res2.get_prediction(
        start=0, end=60, exog=x_fcast2, signal_only=True, information_set="filtered"
    )
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(
        start=2,
        dynamic=18,
        end=60,
        exog=x_fcast1,
        signal_only=True,
        information_set="filtered",
    )
    p2 = res2.get_prediction(
        start=2, end=60, exog=x_fcast2, signal_only=True, information_set="filtered"
    )
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)

    p1 = res1.get_prediction(
        start=20,
        dynamic=True,
        end=60,
        exog=x_fcast1,
        signal_only=True,
        information_set="filtered",
    )
    p2 = res2.get_prediction(
        start=20, end=60, exog=x_fcast2, signal_only=True, information_set="filtered"
    )
    assert_allclose(p1.predicted_mean, p2.predicted_mean)
    assert_allclose(p1.var_pred_mean, p2.var_pred_mean)


@pytest.mark.parametrize(
    "dynamic, expected",
    [(np.True_, True), (np.False_, False), (np.array(False), False)],
    ids=["np.True_", "np.False_", "0-d False"],
)
def test_get_prediction_dynamic_numpy_bool(dynamic, expected):
    # The Kalman filter compared dynamic with `is True` and `is False`, so a
    # NumPy bool was an integer offset: np.False_ made every prediction dynamic
    rng = np.random.default_rng(20261126)
    y = np.cumsum(rng.standard_normal(100)) * 0.2 + rng.standard_normal(100)
    res = sarimax.SARIMAX(y, order=(2, 0, 0)).smooth([0.5, 0.3, 1.0])
    pred = res.get_prediction(start=20, end=80, dynamic=dynamic).predicted_mean
    ref = res.get_prediction(start=20, end=80, dynamic=expected).predicted_mean
    assert_allclose(pred, ref, rtol=1e-12)
    other = res.get_prediction(start=20, end=80, dynamic=not expected)
    assert np.max(np.abs(pred - other.predicted_mean)) > 1e-3


def unknown_kwargs_results(model):
    rng = np.random.default_rng(20261124)
    endog = rng.standard_normal(30)
    if model == "sarimax":
        return sarimax.SARIMAX(endog, order=(1, 0, 0)).smooth([0.5, 1.0])
    elif model == "uc":
        return UnobservedComponents(endog, "llevel").smooth([1.0, 0.5])
    elif model == "varmax":
        endog = np.column_stack([endog, rng.standard_normal(30)])
        mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
        return mod.smooth(mod.start_params)
    exog = np.column_stack([np.ones(30), rng.standard_normal(30)])
    return RecursiveLS(endog, exog).fit()


UNKNOWN_KWARGS_MODELS = ["sarimax", "uc", "varmax", "recursive_ls"]


@pytest.mark.parametrize("model", UNKNOWN_KWARGS_MODELS)
@pytest.mark.parametrize("method", ["get_prediction", "predict"])
@pytest.mark.parametrize(
    "case",
    [
        "typo",
        # The observed data is not an argument of the state space model
        "obs",
        # Only used with a known initialization and without "constant"
        "initial_state",
        # Keyword arguments used by the extended model, with an unknown one
        "k_endog",
        "k_states",
        "k_posdef",
        "initialization",
        "design",
    ],
)
def test_in_sample_prediction_unknown_kwargs(model, method, case):
    # Unknown keyword arguments were ignored by in-sample prediction, while
    # dynamic prediction raises a TypeError for them
    res = unknown_kwargs_results(model)
    if case in ("obs", "initial_state"):
        kwargs = {case: np.zeros(1)}
    else:
        kwargs = {"typo_keyword": 1}
        if case in ("k_endog", "k_states", "k_posdef"):
            kwargs[case] = getattr(res.model.ssm, case)
        elif case == "initialization":
            kwargs[case] = "known"
        elif case == "design":
            # Of no use in sample, and of the wrong shape for these models
            kwargs[case] = np.ones((1, 1, 2))
    unknown = re.escape(f"Unknown keyword arguments: {list(kwargs)[:1]}.")
    desired = res.get_prediction()
    with pytest.warns(FutureWarning, match=unknown + " .* after statsmodels 0.18"):
        out = getattr(res, method)(**kwargs)
    if method == "get_prediction":
        assert_allclose(out.var_pred_mean, desired.var_pred_mean, rtol=1e-12)
        out = out.predicted_mean
    assert_allclose(out, desired.predicted_mean, rtol=1e-12)

    if case != "design":
        # A system matrix for in-sample dynamic prediction raises a ValueError
        with pytest.raises(TypeError, match=unknown):
            res.get_prediction(dynamic=10, **kwargs)


@pytest.mark.parametrize("model", UNKNOWN_KWARGS_MODELS)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"conserve_memory": 0},
        {"tolerance": 1e-10},
        {"constant": np.zeros(1), "stationary_cov": np.eye(1)},
        # Invalid values of known options, which raise other errors when the
        # filter is rerun
        {"alternate_timing": "abc"},
        {"timing_init_filtered": None},
    ],
    ids=["conserve_memory", "tolerance", "constant", "alternate_timing", "timing"],
)
def test_in_sample_prediction_known_kwargs(model, kwargs):
    res = unknown_kwargs_results(model)
    desired = res.get_prediction()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.get_prediction(**kwargs)
    assert_allclose(out.predicted_mean, desired.predicted_mean, rtol=1e-12)
    assert_allclose(out.var_pred_mean, desired.var_pred_mean, rtol=1e-12)


def test_in_sample_prediction_kwargs_recursive_ls():
    # A time-varying design matrix for the extension is used by forecasting,
    # and ignored in sample without a warning
    res = unknown_kwargs_results("recursive_ls")
    desired = res.get_prediction()
    design = np.ones((1, 2, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.get_prediction(design=design)
    assert_allclose(out.predicted_mean, desired.predicted_mean, rtol=1e-12)
    # The forecasts with both regressors equal to one are the sum of the
    # coefficients
    forecast = res.get_prediction(end=32, design=design).predicted_mean[-3:]
    assert_allclose(forecast, np.full(3, res.params.sum()), rtol=1e-12)

    # extend_model is not an argument of RecursiveLSResults.get_prediction
    with pytest.warns(FutureWarning, match=re.escape("['extend_model']")) as record:
        res.get_prediction(extend_model=True)
    # The warning points at the caller, not at statsmodels
    assert record[0].filename == __file__
    with pytest.warns(FutureWarning, match=re.escape("['typo_keyword']")) as record:
        res.filter_results.predict(typo_keyword=1)
    assert record[0].filename == __file__


def _diffuse_endog(missing):
    endog = np.random.default_rng(0).standard_normal(14).cumsum()
    endog[missing] = np.nan
    return endog


@pytest.mark.parametrize("signal_only", [True, False])
@pytest.mark.parametrize("information_set", ["predicted", "filtered"])
@pytest.mark.parametrize("dynamic", [False, 0, 1, 2])
@pytest.mark.parametrize(
    "model, missing, kwargs, params",
    [
        (UnobservedComponents, [], {"level": "llevel"}, [1, 1.0]),
        (UnobservedComponents, [0, 1], {"level": "llevel"}, [1, 1.0]),
        (UnobservedComponents, [1], {"level": "lltrend"}, [1, 0.5, 0.2]),
        (UnobservedComponents, [], {"level": "llevel", "seasonal": 4}, [1, 0.5, 0.2]),
        (sarimax.SARIMAX, [], {"order": (1, 2, 1)}, [0.5, 0.3, 1.0]),
    ],
)
def test_exact_diffuse_variance(
    model, missing, kwargs, params, dynamic, information_set, signal_only
):
    # The variances with an exact diffuse initialization are the limits of
    # those with an approximate one, as the initial variance increases
    endog = _diffuse_endog(missing)
    variances = []
    for initial_variance in (None, 1e5, 1e7):
        mod = model(endog, use_exact_diffuse=initial_variance is None, **kwargs)
        if initial_variance is not None:
            mod.initialize_default(approximate_diffuse_variance=initial_variance)
        pred = mod.filter(params).get_prediction(
            0,
            16,
            dynamic=dynamic,
            information_set=information_set,
            signal_only=signal_only,
        )
        variances.append(pred.var_pred_mean)
    actual, small, large = variances
    infinite = large > 30 * np.maximum(small, 100)
    if information_set == "predicted":
        assert infinite[0]
    assert_equal(np.isinf(actual), infinite)
    assert_allclose(actual[~infinite], small[~infinite], rtol=1e-3, atol=1e-3)


def test_exact_diffuse_conf_int():
    mod = UnobservedComponents(_diffuse_endog([]), "llevel", use_exact_diffuse=True)
    frame = mod.filter([1, 1.0]).get_prediction(0, 2, dynamic=1).summary_frame()
    # Period 0 is not identified, after it the variance of the level is that
    # of the observation error and increases by one in each period
    assert_allclose(frame["mean_se"], [np.inf, np.sqrt(3), 2], rtol=1e-12)
    assert_equal(frame["mean_ci_lower"].iloc[0], -np.inf)
    assert_equal(frame["mean_ci_upper"].iloc[0], np.inf)
    assert np.all(np.isfinite(frame.iloc[1:]))


@pytest.mark.parametrize("time_varying", [True, False])
@pytest.mark.parametrize("dynamic", [None, 0, 1, 3])
@pytest.mark.parametrize(
    "name",
    [
        "forecasts_error_cov",
        "predicted_signal_cov",
        "filtered_forecasts_error_cov",
        "filtered_signal_cov",
    ],
)
def test_exact_diffuse_covariance_bivariate(name, dynamic, time_varying):
    # One series is missing in the first period and both in the second. The
    # loadings of the first state have opposite signs, so that the
    # covariances are minus infinity.
    endog = np.random.default_rng(1).standard_normal((8, 2)).cumsum(0)
    endog[0, 0] = np.nan
    endog[1] = np.nan
    transition = np.array([[1.0, 0.4], [0, 0.9]])
    kwargs = {}
    if time_varying:
        kwargs["transition"] = np.repeat(transition[..., None], 3, axis=-1)
        transition = transition[..., None] * (1 + 0.1 * np.arange(8))
    covs = []
    for initial_variance in (None, 1e5, 1e7):
        mod = KalmanFilter(k_endog=2, k_states=2, k_posdef=2)
        mod.bind(endog)
        mod["design"] = np.array([[1.0, 0.3], [-0.7, 0]])
        mod["obs_cov"] = 0.5 * np.eye(2)
        mod["transition"] = transition
        mod["selection"] = np.eye(2)
        mod["state_cov"] = np.array([[1, 0.2], [0.2, 0.6]])
        if initial_variance is None:
            mod.initialize(Initialization(2, "diffuse"))
        else:
            mod.initialize_approximate_diffuse(initial_variance)
        pred = mod.filter().predict(0, 11, dynamic=dynamic, **kwargs)
        covs.append(getattr(pred, name))
    actual, small, large = covs
    infinite = np.abs(large) > 30 * np.maximum(np.abs(small), 100)
    assert infinite.any()
    assert_equal(np.isinf(actual), infinite)
    assert_equal(np.sign(actual[infinite]), np.sign(large[infinite]))
    assert_allclose(actual[~infinite], small[~infinite], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("information_set", ["predicted", "filtered"])
@pytest.mark.parametrize("option", ["memory_no_predicted", "memory_no_smoothing"])
def test_exact_diffuse_variance_conserve_memory(option, information_set):
    variances = []
    for value in (False, True):
        mod = UnobservedComponents(
            _diffuse_endog([]), "llevel", use_exact_diffuse=True
        )
        setattr(mod.ssm, option, value)
        pred = mod.filter([1, 1.0]).get_prediction(
            0, 16, information_set=information_set
        )
        variances.append(pred.var_pred_mean)
    assert_equal(np.isinf(variances[1][0]), information_set == "predicted")
    assert_allclose(variances[1], variances[0], rtol=1e-12)


@pytest.mark.parametrize("memory_no_predicted", [True, False])
def test_exact_diffuse_forecast_without_observations(memory_no_predicted):
    mod = UnobservedComponents(np.full(4, np.nan), "llevel", use_exact_diffuse=True)
    mod.ssm.memory_no_predicted = memory_no_predicted
    pred = mod.filter([1, 1.0]).get_forecast(3)
    assert_equal(pred.var_pred_mean, np.full(3, np.inf))


@pytest.mark.parametrize("scale", [1e-2, 1e4])
def test_exact_diffuse_variance_exog_scale(scale):
    # The level and two coefficients are identified by three observations,
    # whatever the scale of exog. The diffuse covariance matrix of the filter
    # then still has rounding errors, which must not give infinite variances.
    rng = np.random.default_rng(7)
    exog = scale * rng.standard_normal((40, 2))
    mod = UnobservedComponents(
        _diffuse_endog([]),
        "llevel",
        exog=exog[:14],
        mle_regression=False,
        use_exact_diffuse=True,
    )
    pred = mod.filter([1, 1.0]).get_prediction(0, 39, exog=exog[14:])
    assert_equal(np.isinf(pred.var_pred_mean), np.arange(40) < 3)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_exact_diffuse_plot_components(close_figures):
    mod = UnobservedComponents(_diffuse_endog([]), "llevel", use_exact_diffuse=True)
    res = mod.filter([1, 1.0])
    fig = res.plot_components(level=False)
    # The band starts in the first period with a finite variance
    band = fig.axes[0].collections[0].get_paths()[0].vertices
    assert_equal(band[:, 0].min(), 1)
    limits = band[band[:, 0] == 1, 1]
    expected = res.get_prediction(1, 1).conf_int()[0]
    assert_allclose([limits.min(), limits.max()], expected, rtol=1e-8)


def _bivariate_ssm():
    # Two observed series, two states, an observation intercept and
    # correlated observation disturbances
    rng = np.random.default_rng(86420)
    endog = rng.standard_normal((40, 2)).cumsum(0) * 0.1
    endog += rng.standard_normal((40, 2))
    mod = mlemodel.MLEModel(endog, k_states=2, k_posdef=2)
    mod["design"] = np.array([[1.0, 0.2], [0.3, 1.0]])
    mod["obs_intercept"] = np.array([0.5, -0.2])
    mod["transition"] = np.array([[0.5, 0.1], [0.0, 0.3]])
    mod["selection"] = np.eye(2)
    mod["state_cov"] = np.array([[1.0, 0.2], [0.2, 0.5]])
    mod["obs_cov"] = np.array([[1.0, 0.3], [0.3, 2.0]])
    mod.ssm.initialize_known(np.zeros(2), np.eye(2))
    return mod


@pytest.mark.parametrize("information_set", ["filtered", "smoothed"])
@pytest.mark.parametrize("means_first", [True, False])
@pytest.mark.parametrize("end", [35, 46])
def test_prediction_results_forecasts_error_cov(information_set, means_first, end):
    # The forecasts and forecast error covariance matrices from the filtered
    # or smoothed states are d + Z a and Z P Z' + H, whichever is read first,
    # in sample (end=35) and with forecasts after the sample (end=46)
    mod = _bivariate_ssm()
    start = 5
    pred = mod.ssm.smooth().predict(start=start, end=end)
    assert pred.npredictions == end - start

    if means_first:
        forecasts = getattr(pred, f"{information_set}_forecasts")
        cov = getattr(pred, f"{information_set}_forecasts_error_cov")
    else:
        cov = getattr(pred, f"{information_set}_forecasts_error_cov")
        forecasts = getattr(pred, f"{information_set}_forecasts")

    state = getattr(pred, f"{information_set}_state")
    state_cov = getattr(pred, f"{information_set}_state_cov")
    assert state.shape[-1] == end - start
    design, obs_intercept = mod["design"], mod["obs_intercept"]
    desired = obs_intercept[:, None] + design @ state
    assert_allclose(forecasts, desired, rtol=1e-12)
    desired_cov = np.einsum("ij,jkt,lk->ilt", design, state_cov, design)
    desired_cov += mod["obs_cov"][:, :, None]
    assert_allclose(cov, desired_cov, rtol=1e-12)

def test_se_mean_clamps_tiny_negative_variance():
    # GH 7305: Floating-point dust around 0 in var_pred_mean (e.g. -1e-26)
    # should clamp to 0.0 so se_mean and conf_int() don't return NaN.
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    base = np.array([10.0, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    data = np.repeat(base[:, np.newaxis], 20, axis=1).T.ravel()[:100]
    mod = SARIMAX(data, order=(10, 0, 10), seasonal_order=(0, 1, 0, 52))
    res = mod.fit(disp=False)
    fcast = res.get_forecast(5)

    assert_equal(fcast.se_mean[:4], 0.0)
    # Ensure the small positive standard error (~1e-5) is not clamped to 0.0.
    assert fcast.se_mean[4] > 0
    assert_allclose(
        fcast.se_mean[4],
        np.sqrt(fcast.var_pred_mean[4]),
        rtol=1e-12,
    )
    assert np.all(np.isfinite(fcast.se_mean))
    assert np.all(np.isfinite(fcast.conf_int(alpha=0.5)))


def test_se_mean_negative_variance_stays_nan():
    # Clearly negative variances (well below the scale-relative tolerance)
    # must stay NaN rather than being masked as 0.0.
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng = np.random.default_rng(12345)
    n = 100
    y = rng.normal(size=n)
    res = SARIMAX(y, order=(1, 0, 0)).fit(disp=False)
    pred = res.get_prediction(0, n - 1)

    cov = pred.prediction_results.forecasts_error_cov
    max_cov = np.nanmax(np.abs(cov))
    cov[..., 0] = -1e-3 * max_cov
    # Catches a too-loose tolerance (e.g. 1e-6 * max_cov).
    cov[..., 1] = -1e-9 * max_cov
    # Tiny negative rounding noise below 1e-12 * max_cov clamps to 0.0.
    cov[..., 2] = -1e-14 * max_cov

    assert np.isnan(pred.se_mean[0])
    assert np.isnan(pred.se_mean[1])
    assert pred.se_mean[2] == 0.0


def test_se_mean_clamps_scaled_data_and_varmax():
    # Tolerance must scale with variance magnitude so rescaled series and
    # multi-output models clamp floating-point noise without returning NaN.
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.statespace.varmax import VARMAX

    rng = np.random.default_rng(12345)
    n = 200
    ar_data = np.zeros(n)
    eps = rng.normal(size=n)
    for t in range(1, n):
        ar_data[t] = 0.7 * ar_data[t - 1] + eps[t]

    # Rescaled AR(1) series (scale = 1e3)
    scaled_mod = SARIMAX(ar_data * 1e3, order=(1, 0, 1))
    scaled_res = scaled_mod.fit(disp=False)
    scaled_pred = scaled_res.get_prediction(0, n - 1, information_set="smoothed")
    assert np.all(np.isfinite(scaled_pred.se_mean))

    # Multi-output VARMAX
    endog = np.column_stack([ar_data, ar_data * 2.0 + rng.normal(scale=0.1, size=n)])
    vmax_mod = VARMAX(endog, order=(1, 0))
    vmax_res = vmax_mod.fit(disp=False)
    vmax_pred = vmax_res.get_prediction(0, n - 1, information_set="smoothed")
    assert np.all(np.isfinite(vmax_pred.se_mean))


def _simulated_and_exact_models():
    rng = np.random.default_rng(76521)
    x = rng.standard_normal(110)
    e = rng.standard_normal((110, 2))
    y = np.zeros((110, 2))
    for t in range(1, 110):
        y[t] = [[0.5, 0.2], [0.0, 0.4]] @ y[t - 1] + e[t] @ [[1, 0.5], [0, 0.8]]
    endog, exog = y[:100], x[:100]
    missing = endog[:, 0].copy()
    missing[[40, 41, 95, 99]] = np.nan
    return {
        "sarimax": (sarimax.SARIMAX(endog[:, 0], order=(2, 0, 1)), {}),
        "concentrated_scale": (
            sarimax.SARIMAX(endog[:, 0], order=(1, 1, 0), concentrate_scale=True),
            {},
        ),
        "exog": (
            sarimax.SARIMAX(endog[:, 0], exog=exog, order=(1, 0, 0), trend="ct"),
            {"exog": x[100:]},
        ),
        "missing": (
            UnobservedComponents(missing, "lltrend", seasonal=4),
            {},
        ),
        "varmax": (
            varmax.VARMAX(endog, exog=exog, order=(1, 0), measurement_error=True),
            {"exog": x[100:]},
        ),
        "standardized": (
            dynamic_factor_mq.DynamicFactorMQ(
                10 + endog * [1, 5], factors=1, factor_orders=1, standardize=True
            ),
            {},
        ),
    }


@pytest.mark.parametrize("dynamic", [False, 5])
@pytest.mark.parametrize(
    "name",
    ["sarimax", "concentrated_scale", "exog", "missing", "varmax", "standardized"],
)
def test_simulated_intervals(name, dynamic):
    # The model is normal, so the simulated distribution is the exact one
    mod, kwargs = _simulated_and_exact_models()[name]
    params = np.array(mod.start_params)
    if name == "missing":
        params[:] = 0.5
    res = mod.smooth(params, cov_type="none")
    kwargs = {"start": 90, "end": 109, "dynamic": dynamic, **kwargs}
    exact = res.get_prediction(**kwargs)
    simulated = res.get_prediction(
        method="simulated", simulate_repetitions=40000, rng=8451, **kwargs
    )
    k_endog = mod.k_endog
    assert_equal(
        simulated.simulations.shape,
        (20, 40000) if k_endog == 1 else (20, k_endog, 40000),
    )
    assert_allclose(simulated.predicted_mean, exact.predicted_mean, rtol=1e-12)
    # Relative to the standard error of the prediction
    se = exact.se_mean
    assert_allclose(
        (simulated.simulations.mean(-1) - exact.predicted_mean) / se, 0, atol=0.025
    )
    assert_allclose(simulated.se_mean / se, 1, atol=0.025)
    diff = simulated.conf_int(alpha=0.1) - exact.conf_int(alpha=0.1)
    assert_allclose(diff / np.column_stack([se, se]), 0, atol=0.05)
    if k_endog > 1:
        scale = se[:, :, None] * se[:, None, :]
        diff = simulated.var_pred_mean - exact.var_pred_mean
        assert_allclose(diff / scale, 0, atol=0.04)


def test_simulated_paths():
    # The steps of a path are correlated as those of the model
    phi = 0.8
    mod = sarimax.SARIMAX(np.arange(20) % 3.0, order=(1, 0, 0))
    res = mod.smooth([phi, 2.0], cov_type="none")
    pred = res.get_forecast(2, method="simulated", simulate_repetitions=40000, rng=0)
    expected = 2.0 * np.array([[1, phi], [phi, 1 + phi**2]])
    assert_allclose(np.cov(pred.simulations), expected, rtol=0.05)


def test_simulated_intervals_bootstrap():
    endog = np.random.default_rng(5).exponential(size=60)
    endog[10] = np.nan
    phi, sigma2 = 0.6, 1.7
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), loglikelihood_burn=3)
    res = mod.smooth([phi, sigma2], cov_type="none")
    kwargs = {"method": "simulated", "simulate_repetitions": 50, "bootstrap": True}
    pred = res.get_prediction(58, 62, rng=123, **kwargs)
    # The errors, without those of the burn-in and the missing observation
    z = res.filter_results.standardized_forecasts_error[0]
    z = z[np.isfinite(z) & (np.arange(60) >= 3)]
    assert z.shape[0] == 56
    draws = np.random.default_rng(123)
    draws = np.array([z[draws.integers(56, size=50)] for _ in range(5)])
    expected = np.sqrt(sigma2) * draws
    expected[0] += phi * endog[57]
    expected[1] += phi * endog[58]
    expected[2] += phi * endog[59]
    for h in (3, 4):
        expected[h] += phi * expected[h - 1]
    assert_allclose(pred.simulations, expected)
    assert_allclose(
        pred.conf_int(alpha=0.2), np.quantile(expected, [0.1, 0.9], axis=1).T
    )
    assert_allclose(pred.var_pred_mean, expected.var(axis=1, ddof=1))


@pytest.mark.parametrize("k_endog", [1, 2])
def test_simulated_intervals_pandas(k_endog):
    index = pd.period_range("2000-01", periods=30, freq="M")
    data = np.random.default_rng(0).standard_normal((30, 2))
    endog = pd.DataFrame(data, index=index, columns=["a", "b"])
    if k_endog == 1:
        mod = sarimax.SARIMAX(endog["a"])
    else:
        mod = varmax.VARMAX(endog, order=(1, 0))
    res = mod.smooth(mod.start_params, cov_type="none")
    kwargs = {"method": "simulated", "simulate_repetitions": 10, "rng": 0}
    pred = res.get_forecast(4, **kwargs)
    simulations = pred.simulations
    assert simulations.index.equals(pd.period_range("2002-07", periods=4, freq="M"))
    if k_endog == 1:
        assert_equal(simulations.columns, np.arange(10))
        assert list(pred.conf_int().columns) == ["lower a", "upper a"]
        bounds = simulations.quantile([0.025, 0.975], axis=1).T
        frame = pred.summary_frame()
        assert_allclose(frame[["mean_ci_lower", "mean_ci_upper"]], bounds)
    else:
        assert list(simulations.columns[[0, 9, 10]]) == [("a", 0), ("a", 9), ("b", 0)]
        bounds = simulations["b"].quantile([0.025, 0.975], axis=1).T
        assert_allclose(pred.conf_int()[["lower b", "upper b"]], bounds)
        frame = pred.summary_frame(endog=1)
        assert_allclose(frame["mean_se"], simulations["b"].std(axis=1))
    assert res.get_forecast(4).simulations is None


def test_simulated_intervals_diffuse():
    # The variance of the first prediction is infinite
    mod = UnobservedComponents(np.arange(10.0), "rwalk", use_exact_diffuse=True)
    res = mod.smooth([1.0], cov_type="none")
    pred = res.get_prediction(end=11, method="simulated", rng=0)
    assert_equal(np.isnan(pred.conf_int()).all(axis=1), np.arange(12) == 0)


def test_simulated_intervals_invalid():
    mod = sarimax.SARIMAX(pd.Series(np.arange(10.0)))
    res = mod.smooth([0.5, 1.0], cov_type="none")
    with pytest.raises(ValueError, match="method"):
        res.get_forecast(2, method="bootstrap")
    with pytest.raises(ValueError, match="at least 2"):
        res.get_forecast(2, method="simulated", simulate_repetitions=1)
    for kwargs in ({"signal_only": True}, {"information_set": "smoothed"}):
        with pytest.raises(NotImplementedError, match="simulated"):
            res.get_prediction(method="simulated", **kwargs)
    for kwargs in ({"bootstrap": True}, {"rng": 0}):
        with pytest.raises(ValueError, match="require method"):
            res.get_forecast(2, **kwargs)
    pred = res.get_forecast(2, method="simulated", rng=0)
    with pytest.raises(ValueError, match="alpha"):
        pred.conf_int(alpha=1.5)
    assert isinstance(pred.simulations, pd.DataFrame)
    endog = np.random.default_rng(0).standard_normal((20, 2))
    mod = varmax.VARMAX(endog, order=(1, 0))
    mod.ssm.set_conserve_memory(MEMORY_CONSERVE & ~MEMORY_NO_FORECAST_MEAN)
    res = mod.filter(mod.start_params, cov_type="none")
    assert res.get_forecast(2, method="simulated").conf_int().shape == (2, 4)
    with pytest.raises(ValueError, match="conserve memory"):
        res.get_forecast(2, method="simulated", bootstrap=True)
    with pytest.raises(ValueError, match="in-sample"):
        res.get_prediction(method="simulated")
    mod = sarimax.SARIMAX(np.full(10, np.nan))
    res = mod.smooth([0.5, 1.0], cov_type="none")
    with pytest.raises(ValueError, match="without missing"):
        res.get_forecast(2, method="simulated", bootstrap=True)
