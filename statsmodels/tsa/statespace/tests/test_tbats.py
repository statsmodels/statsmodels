"""
Tests for the TBATS model

The reference values are from the R function forecast::tbats (forecast 9.0.2,
R 4.6.2), see results/tbats.R. R and statsmodels estimate the seed states
differently (R does not re-estimate them at its final parameters), and their
optimizers stop at different points, so the comparisons with R are made at
R's parameters and seed states, with ``initialization_method="known"``.
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

import copy
import inspect
from itertools import pairwise
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy.stats import norm

from statsmodels import datasets
from statsmodels.tools.numdiff import approx_fprime, approx_fprime_cs
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    SpecificationWarning,
    ValueWarning,
)
from statsmodels.tsa.statespace import tbats
from statsmodels.tsa.statespace._tbats import (
    _innovations_errors as _compiled_innovations_errors,
)
from statsmodels.tsa.statespace.mlemodel import MLEModel, MLEResults
from statsmodels.tsa.statespace.tbats import (
    BATS,
    TBATS,
    TBATSResults,
    _box_cox_transform,
    _clip_arma,
    _distinct_harmonics,
    _innovations_errors,
    _inv_box_cox,
    _plot_index,
    _search_harmonics,
    _seeds_from_original,
    _seeds_to_original,
    bats_select,
    tbats_select,
)

RESULTS_PATH = Path(__file__).resolve().parent / "results"

with (RESULTS_PATH / "results_tbats_R.json").open(encoding="utf-8") as f:
    RESULTS_R = json.load(f)

CASES = list(RESULTS_R)

with (RESULTS_PATH / "results_bats_R.json").open(encoding="utf-8") as f:
    RESULTS_BATS_R = json.load(f)

BATS_CASES = ["usacc_trend", "usacc_bc_damped", "multi_7_30"]


def _load_data():
    macro = datasets.macrodata.load_pandas().data
    elec = datasets.elec_equip.load_pandas().data.iloc[:, 0]
    co2 = datasets.co2.load_pandas().data["co2"]
    multi = pd.read_csv(RESULTS_PATH / "tbats_multiple_seasonal.csv")
    return {
        "macro": np.log(macro["realgdp"].to_numpy()) * 400,
        "elec": elec.to_numpy(),
        "co2": co2.to_numpy()[-520:],
        "multi": multi["y"].to_numpy(),
    }


DATA = _load_data()


def _as_list(value):
    return [] if value is None else list(np.atleast_1d(value))


def _spec(name):
    # Model options and parameters of an R result
    r = RESULTS_R[name]
    periods = _as_list(r["seasonal_periods"])
    ar, ma = _as_list(r["ar"]), _as_list(r["ma"])
    trend = r["beta"] is not None
    damped = trend and r["damping"] is not None and r["damping"] != 1
    box_cox = r["lambda"] is not None
    params = []
    if box_cox:
        params.append(r["lambda"])
    params.append(r["alpha"])
    if trend:
        params.append(r["beta"])
    if damped:
        params.append(r["damping"])
    for g1, g2 in zip(_as_list(r["gamma_one"]), _as_list(r["gamma_two"]), strict=True):
        params += [g1, g2]
    params += ar + ma
    kwargs = {
        "periods": periods or None,
        "harmonics": _as_list(r["k"]) or None,
        "order": (len(ar), len(ma)),
        "trend": trend,
        "damped_trend": damped,
        "box_cox": box_cox,
    }
    if name == "elec_arma21_boxcox":
        # An eigenvalue of the discount matrix at these estimates grows by 12
        # over the sample, which is more than check_admissible allows
        kwargs["check_admissible"] = False
    seeds = np.atleast_1d(np.asarray(r["seed_states"], dtype=float))
    # R lists the ARMA states, which start at zero, among the seed states
    seeds = seeds[: seeds.size - len(ar) - len(ma)]
    return DATA[name.split("_")[0]], kwargs, np.array(params), seeds


def _known_results(name):
    endog, kwargs, params, seeds = _spec(name)
    mod = TBATS(endog, initialization_method="known", initial_state=seeds, **kwargs)
    return mod, mod.smooth(params)


def _box_cox(x, lmbda):
    return np.log(x) if lmbda == 0 else (x**lmbda - 1) / lmbda


@pytest.mark.parametrize("name", CASES)
def test_r_likelihood_and_errors(name):
    r = RESULTS_R[name]
    mod, res = _known_results(name)
    nobs = mod.nobs
    # R reports n log(SSE) - 2 (lambda - 1) sum(log y), the Gaussian
    # loglikelihood without the constants
    constant = nobs * (np.log(2 * np.pi) + 1 - np.log(nobs))
    assert_allclose(-2 * res.llf - constant, r["likelihood"], rtol=1e-12)
    assert_allclose(res.scale, r["variance"], rtol=1e-11)
    # Errors on the Box-Cox scale
    assert_allclose(res.resid, r["errors"], rtol=1e-9, atol=1e-10 * np.std(r["errors"]))
    # R's fitted values are the inverse Box-Cox transformation of y - e
    endog = mod.endog[:, 0]
    if r["lambda"] is None:
        expected = endog - np.asarray(r["errors"])
    else:
        lmbda = r["lambda"]
        transformed = _box_cox(endog, lmbda) - np.asarray(r["errors"])
        expected = (lmbda * transformed + 1) ** (1 / lmbda)
    assert_allclose(res.fittedvalues, expected, rtol=1e-11)


@pytest.mark.parametrize("name", CASES)
def test_r_forecast(name):
    r = RESULTS_R[name]
    _, res = _known_results(name)
    assert_allclose(res.forecast(24), r["forecast"], rtol=1e-11)


@pytest.mark.parametrize("name", CASES)
def test_r_components(name):
    r = RESULTS_R[name]
    mod, res = _known_results(name)
    components = res.components
    assert_allclose(components[:, 0], r["components"]["level"], rtol=1e-11)
    i = 1
    if mod.trend:
        # The slope is near zero, so compare relative to the level
        scale = np.max(np.abs(r["components"]["level"]))
        assert_allclose(
            components[:, 1], r["components"]["slope"], rtol=0, atol=1e-13 * scale
        )
        i = 2
    seasons = [key for key in r["components"] if key.startswith("season")]
    scale = np.max(np.abs(r["components"]["level"]))
    for key in seasons:
        assert_allclose(
            components[:, i], r["components"][key], rtol=0, atol=1e-13 * scale
        )
        i += 1


@pytest.mark.parametrize("model", [TBATS, BATS])
def test_components_seasonal_period(model):
    # A peak in December is in December in the seasonal component, which is
    # what seasonally_adjusted removes from endog
    index = pd.period_range("2010-01", periods=96, freq="M")
    noise = np.random.default_rng(0).normal(scale=0.5, size=96)
    endog = pd.Series(100 + 10.0 * (index.month == 12) + noise, index=index)
    kwargs = {"harmonics": [5]} if model is TBATS else {}
    mod = model(endog, periods=[12], **kwargs)
    res = mod.smooth(mod.start_params, cov_type="none")
    seasonal = res.components["seasonal"]
    assert seasonal.groupby(index.month).mean().idxmax() == 12
    assert_allclose(endog - res.seasonally_adjusted, seasonal, atol=1e-10)


# R's forecast intervals of models with both a trend and seasonality do not
# use the variance sigma2 (1 + sum c_j^2) of the h-step forecast error, with
# c_j = w' F^(j-1) g (see test_forecast_variance), so they are not compared.
INTERVAL_CASES = [
    name
    for name in CASES
    if not (_spec(name)[1]["trend"] and _spec(name)[1]["periods"])
]


@pytest.mark.parametrize("name", INTERVAL_CASES)
def test_r_forecast_intervals(name):
    r = RESULTS_R[name]
    _, res = _known_results(name)
    forecast = res.get_forecast(24)
    for level in (80, 95):
        conf_int = forecast.conf_int(alpha=1 - level / 100)
        assert_allclose(conf_int[:, 0], r[f"lower{level}"], rtol=1e-11)
        assert_allclose(conf_int[:, 1], r[f"upper{level}"], rtol=1e-11)


@pytest.mark.parametrize("name", CASES)
def test_forecast_variance(name):
    mod, res = _known_results(name)
    w, F, g = mod._matrices()
    c = [1.0]
    power = np.eye(F.shape[0])
    for _ in range(23):
        c.append(w @ power @ g)
        power = F @ power
    expected = res.scale * np.cumsum(np.square(c))
    forecast = res.get_forecast(24)
    assert_allclose(forecast.transformed_var, expected, rtol=1e-12)
    if not mod.box_cox:
        assert_allclose(forecast.var_pred_mean, expected, rtol=1e-12)


def _r_transformed_var(r):
    # The variance of R's forecasts of the transformed series, from its 95%
    # intervals
    lmbda = r["lambda"]
    fcast = _box_cox(np.asarray(r["forecast"]), lmbda)
    upper = _box_cox(np.asarray(r["upper95"]), lmbda)
    return ((upper - fcast) / norm.ppf(0.975)) ** 2


@pytest.mark.parametrize("name", ["elec_boxcox", "elec_arma21_boxcox"])
def test_r_forecast_intervals_box_cox(name):
    # R's intervals are the inverse Box-Cox transformation of normal intervals
    # of the transformed series. Its variances differ in models with a trend
    # and seasonality, as these are, so check that the 80% and 95% intervals
    # give the same variance, and our intervals against our variance.
    r = RESULTS_R[name]
    lmbda = r["lambda"]
    _, res = _known_results(name)
    fcast = _box_cox(np.asarray(r["forecast"]), lmbda)
    upper80 = _box_cox(np.asarray(r["upper80"]), lmbda)
    var_r80 = ((upper80 - fcast) / norm.ppf(0.9)) ** 2
    assert_allclose(var_r80, _r_transformed_var(r), rtol=1e-9)
    forecast = res.get_forecast(24)
    mean = forecast.transformed_mean
    assert_allclose(_box_cox(forecast.predicted_mean, lmbda), mean, rtol=1e-12)
    assert_allclose(forecast.predicted_mean, r["forecast"], rtol=1e-11)
    for alpha in (0.2, 0.05):
        half = norm.ppf(1 - alpha / 2) * np.sqrt(forecast.transformed_var)
        expected = np.column_stack([mean - half, mean + half])
        conf_int = forecast.conf_int(alpha=alpha)
        assert_allclose(_box_cox(conf_int, lmbda), expected, rtol=1e-12)
    # The variance of the delta method
    slope = (lmbda * mean + 1) ** (1 / lmbda - 1)
    assert_allclose(
        forecast.var_pred_mean, forecast.transformed_var * slope**2, rtol=1e-12
    )
    frame = forecast.summary_frame(alpha=0.05)
    assert_allclose(frame["mean_ci_lower"], conf_int[:, 0], rtol=1e-13)
    assert_allclose(frame["mean_se"], np.sqrt(forecast.var_pred_mean), rtol=1e-13)


@pytest.mark.parametrize("name", CASES)
def test_r_bias_adjust(name):
    r = RESULTS_R[name]
    _, res = _known_results(name)
    forecast = res.forecast(24, bias_adjust=True)
    if r["lambda"] is None:
        # The mean is the median
        assert_allclose(forecast, r["forecast_biasadj"], rtol=1e-11)
        return
    # The approximation of R, with R's variance
    lmbda = r["lambda"]
    fcast = _box_cox(np.asarray(r["forecast"]), lmbda)
    base = lmbda * fcast + 1
    var_r = _r_transformed_var(r)
    expected = np.asarray(r["forecast"]) * (1 + var_r * (1 - lmbda) / (2 * base**2))
    assert_allclose(expected, r["forecast_biasadj"], rtol=1e-11)
    # and with ours
    prediction = res.get_forecast(24, bias_adjust=True)
    var = prediction.transformed_var
    expected = np.asarray(r["forecast"]) * (1 + var * (1 - lmbda) / (2 * base**2))
    assert_allclose(forecast, expected, rtol=1e-10)
    assert_allclose(prediction.predicted_mean, forecast, rtol=1e-15)
    # The intervals do not change
    assert_allclose(prediction.conf_int(), res.get_forecast(24).conf_int(), rtol=1e-15)
    # In-sample predictions use the one-step variance
    predicted = res.predict(bias_adjust=True)
    fitted = res.fittedvalues
    base = lmbda * _box_cox(fitted, lmbda) + 1
    expected = fitted * (1 + res.scale * (1 - lmbda) / (2 * base**2))
    assert_allclose(predicted, expected, rtol=1e-10)


@pytest.mark.parametrize("name", CASES)
def test_r_seasonally_adjusted(name):
    r = RESULTS_R[name]
    mod, res = _known_results(name)
    endog = mod.endog[:, 0]
    if not mod.seasonal:
        assert_allclose(res.seasonally_adjusted, endog, rtol=1e-15)
        return
    if r["lambda"] is None:
        assert_allclose(res.seasonally_adjusted, r["seasadj"], rtol=1e-11)
        return
    # With the Box-Cox transformation, R subtracts the inverse transformation
    # of the seasonal component from endog. Here, it is removed on the
    # transformed scale; the seasonal component is that of R.
    lmbda = r["lambda"]
    season = np.asarray(r["components"]["season"])
    inv_season = (lmbda * season + 1) ** (1 / lmbda)
    assert_allclose(endog - inv_season, r["seasadj"], rtol=1e-11)
    transformed = _box_cox(endog, lmbda) - season
    expected = (lmbda * transformed + 1) ** (1 / lmbda)
    assert_allclose(res.seasonally_adjusted, expected, rtol=1e-10)


@pytest.mark.parametrize("name", CASES)
def test_concentrated_seed_states(name):
    endog, kwargs, params, seeds = _spec(name)
    mod = TBATS(endog, **kwargs)
    res = mod.filter(params)
    assert_allclose(mod.loglike(params), res.llf, rtol=1e-13)
    # The seed states are the least squares solution, so the errors are
    # orthogonal to the regressors w' D^(t - 1) of the seed states
    D = mod.D
    w = [mod._matrices()[0]]
    for _ in range(mod.nobs - 1):
        w.append(w[-1] @ D)
    w = np.array(w)[:, : mod.k_seed_states]
    resid = np.asarray(res.resid)
    scale = np.linalg.norm(w, axis=0) * np.linalg.norm(resid)
    assert_allclose(w.T @ resid / scale, 0, atol=1e-9)
    # and the likelihood is at least that of R's seed states
    _, res_r = _known_results(name)
    assert res.llf > res_r.llf
    # The same seed states as known initial states give the same results
    mod_known = TBATS(
        endog,
        initialization_method="known",
        initial_state=res.initial_state,
        **kwargs,
    )
    assert_allclose(mod_known.loglike(params), res.llf, rtol=1e-12)


@pytest.mark.parametrize("name", ["macro_damped", "elec_arma21_boxcox"])
def test_df_model_and_aic(name):
    endog, kwargs, params, _ = _spec(name)
    mod = TBATS(endog, **kwargs)
    res = mod.filter(params)
    # Parameters, the concentrated scale and the seed states
    assert_equal(res.df_model, len(params) + 1 + mod.k_seed_states)
    assert_allclose(res.aic, -2 * res.llf + 2 * res.df_model)
    assert_allclose(res.llf, np.sum(res.llf_obs))


@pytest.mark.parametrize("name", ["macro_damped", "elec_arma21_boxcox", "multi_ma1"])
def test_complex_step_score(name):
    endog, kwargs, params, _ = _spec(name)
    mod = TBATS(endog, **kwargs)
    score_cs = approx_fprime_cs(params, mod.loglike)
    score_fd = approx_fprime(params, mod.loglike, centered=True)
    scale = np.maximum(np.abs(score_fd), np.abs(mod.loglike(params)) * 1e-6)
    # Central differences are accurate to about 1e-6
    assert_allclose(score_cs / scale, score_fd / scale, atol=1e-4)


def test_concentrate_scale():
    endog, kwargs, params, _ = _spec("multi_arma")
    mod = TBATS(endog, **kwargs)
    res = mod.filter(params)
    mod_scale = TBATS(endog, concentrate_scale=False, **kwargs)
    assert mod_scale.param_names[-1] == "sigma2"
    llf = mod_scale.loglike(np.r_[params, res.scale])
    assert_allclose(llf, res.llf, rtol=1e-12)
    assert mod_scale.loglike(np.r_[params, 2 * res.scale]) < llf


def test_transform_params_roundtrip():
    endog, kwargs, params, _ = _spec("elec_arma21_boxcox")
    kwargs["damped_trend"] = True
    params = np.insert(params, 3, 0.95)
    mod = TBATS(endog, concentrate_scale=False, **kwargs)
    params = np.r_[params, 0.01]
    assert_allclose(mod.transform_params(mod.untransform_params(params)), params)
    start = mod.start_params
    assert_allclose(mod.transform_params(mod.untransform_params(start)), start)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("initialization", ["concentrated", "start", "known"])
@pytest.mark.parametrize("concentrate_scale", [True, False])
def test_innovations_loglike(name, initialization, concentrate_scale):
    # The recursion of the errors gives the loglikelihood of the Kalman filter
    endog, kwargs, params, seeds = _spec(name)
    if initialization == "known":
        kwargs.update(initialization_method="known", initial_state=seeds)
    else:
        kwargs.update(initialization_method=initialization)
    mod = TBATS(endog, concentrate_scale=concentrate_scale, **kwargs)
    if not concentrate_scale:
        params = np.r_[params, RESULTS_R[name]["variance"]]
    jacobian = np.sum(mod._box_cox_jacobian(params)) if mod.box_cox else 0.0
    # The loglikelihood of the Kalman filter, without the Jacobian
    expected = MLEModel.loglike(mod, params)
    assert_allclose(mod.loglike(params), expected + jacobian, rtol=1e-12)
    # The errors, from the seed states of the Kalman filter
    res = mod.filter(params)
    w, F, g = (np.ascontiguousarray(matrix) for matrix in mod._matrices())
    x0 = res.predicted_state[:-1, 0]
    for errors in (_innovations_errors, _compiled_innovations_errors):
        assert_allclose(
            errors(mod.ssm.endog[0], w, F, g, x0),
            res.forecasts_error[0],
            rtol=1e-10,
            atol=1e-10,
        )
    # Complex-step derivative of the loglikelihood with respect to alpha
    index = mod.param_names.index("alpha")
    step = np.zeros(params.shape[0], dtype=complex)
    step[index] = 1e-20j
    expected = MLEModel.loglike(mod, params + step, complex_step=True)
    actual = mod.loglike(params + step, complex_step=True)
    # The derivative is small relative to the terms of the loglikelihood,
    # so that its relative rounding error is larger
    assert_allclose(actual.imag, expected.imag, rtol=1e-8)


@pytest.mark.parametrize("name", CASES)
def test_loglike_without_admissibility_check(name):
    # The compiled recursion updates the matrices also without the check
    endog, kwargs, params, _ = _spec(name)
    kwargs["check_admissible"] = False
    mod = TBATS(endog, **kwargs)
    jacobian = np.sum(mod._box_cox_jacobian(params)) if mod.box_cox else 0.0
    expected = MLEModel.loglike(mod, params) + jacobian
    # The matrices of other parameters
    other = mod.start_params
    other_jacobian = np.sum(mod._box_cox_jacobian(other)) if mod.box_cox else 0.0
    other_expected = MLEModel.loglike(mod, other) + other_jacobian
    assert_allclose(mod.loglike(params), expected, rtol=1e-12)
    assert_allclose(mod.loglike(other), other_expected, rtol=1e-12)


def test_loglike_missing_values():
    # The Kalman filter with missing values: the variance of the errors
    # after a missing value is larger than the scale
    endog, kwargs, params, seeds = _spec("macro_trend")
    endog = np.array(endog, dtype=float)
    endog[10] = np.nan
    mod = TBATS(endog, initialization_method="known", initial_state=seeds, **kwargs)
    assert_allclose(mod.loglike(params), MLEModel.loglike(mod, params), rtol=1e-12)
    # The predicted covariances change after the missing value, so the
    # results keep them all
    res = mod.fit(params, disp=0)
    assert not res.filter_results.memory_no_predicted_cov
    cov = res.predicted_state_cov
    assert np.trace(cov[..., 11]) > np.trace(cov[..., 5])


def test_innovations_errors_shapes():
    with pytest.raises(ValueError, match="conforming"):
        _compiled_innovations_errors(
            np.zeros(3), np.zeros(2), np.zeros((2, 2)), np.zeros(1), np.zeros(2)
        )
    # Only C-contiguous float64 arrays are accepted
    with pytest.raises(ValueError):
        _compiled_innovations_errors(
            np.zeros(3, dtype=np.float32),
            np.zeros(2),
            np.eye(2),
            np.zeros(2),
            np.zeros(2),
        )
    with pytest.raises(ValueError):
        _compiled_innovations_errors(
            np.zeros(3), np.zeros(2), np.eye(2).T[:, ::-1], np.zeros(2), np.zeros(2)
        )


def test_loglike_not_admissible():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATS(endog, **kwargs)
    # alpha large enough that D has an eigenvalue outside of the unit circle
    params = params.copy()
    params[mod.param_names.index("alpha")] = 3.0
    assert mod.loglike(params) == -np.inf


@pytest.mark.parametrize("bound", ["lambda", "phi"])
def test_parameters_on_bound(bound):
    # Estimates on a bound (lambda = 0 is common, and was the optimum of
    # daily electricity demand) have finite unconstrained values, and fit
    # starts from them; the loglikelihood is lower outside of the bounds
    endog, kwargs, params, _ = _spec("elec_boxcox")
    kwargs["damped_trend"] = True
    mod = TBATS(endog, **kwargs)
    # lambda, alpha, beta, phi, gamma
    params = np.insert(params, 3, 0.98)
    index = mod.param_names.index(bound)
    params[index] = 0.0 if bound == "lambda" else 1.0
    unconstrained = mod.untransform_params(params)
    assert np.all(np.isfinite(unconstrained))
    assert_allclose(mod.transform_params(unconstrained), params)
    res = mod.fit(start_params=params, disp=False)
    assert np.isfinite(res.llf)
    assert res.llf >= mod.loglike(params)
    # Outside of the bounds, the parameter is on the bound and the
    # loglikelihood is lower
    llf = mod.loglike(unconstrained, transformed=False)
    outside = unconstrained.copy()
    outside[index] += -1.0 if bound == "lambda" else 1.0
    assert_allclose(mod.transform_params(outside), params)
    assert mod.loglike(outside, transformed=False) < llf
    outside[index] = np.nan
    assert mod.loglike(outside, transformed=False) == -np.inf
    outside[index] = -np.inf if bound == "lambda" else np.inf
    assert mod.loglike(outside, transformed=False) == -np.inf


def test_not_admissible():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATS(endog, **kwargs)
    bad = params.copy()
    bad[0] = 3.0
    assert mod.loglike(bad) == -np.inf
    mod = TBATS(endog, check_admissible=False, **kwargs)
    assert np.isfinite(mod.loglike(params))


def test_not_admissible_growth():
    # D = 1 - alpha, whose eigenvalue may grow by at most 10 over the sample
    endog = np.cumsum(np.random.default_rng(0).standard_normal(600))
    for nobs in (10, 100, 600):
        mod = TBATS(endog[:nobs])
        assert_equal(mod.param_names, ["alpha"])
        limit = 1 - 10 ** (1 / nobs)
        assert np.isfinite(mod.loglike([0.9999 * limit]))
        assert mod.loglike([1.0001 * limit]) == -np.inf
        assert np.isfinite(mod.loglike([0.5]))


def test_apply_not_admissible():
    # D = 1 - alpha = 1.0045 grows by 9.4 over 500 periods, and by 14.8, more
    # than the limit of 10, over 600
    endog = np.cumsum(np.random.default_rng(0).standard_normal(600))
    params = np.array([-0.0045])
    res = TBATS(endog[:500]).smooth(params)
    with pytest.warns(EstimationWarning, match="not admissible for these 600"):
        applied = res.apply(endog)
    # The seed state is the least squares coefficient of the errors from a
    # zero state on D^(t - 1)
    one = np.ones(1)
    errors = _innovations_errors(endog, one, np.ones((1, 1)), params, np.zeros(1))
    powers = 1.0045 ** np.arange(600)
    seed = powers @ errors / (powers @ powers)
    assert_allclose(applied.initial_state, [seed], rtol=1e-9)
    assert_allclose(applied.resid, errors - powers * seed, rtol=1e-7, atol=1e-9)
    # The likelihood that fit maximizes is still -inf
    assert applied.model.loglike(params) == -np.inf
    # append keeps the seed states, which do not depend on the limit
    with warnings.catch_warnings():
        warnings.simplefilter("error", EstimationWarning)
        appended = res.append(endog[500:])
    assert_allclose(appended.initial_state, res.initial_state, rtol=1e-12)


@pytest.mark.parametrize("method", ["filter", "smooth"])
def test_seed_states_far_from_admissible(method):
    # D = -2 grows by 2 ** 200, where least squares has no correct digits
    mod = TBATS(DATA["elec"])
    with pytest.warns(EstimationWarning, match="not admissible"):
        res = getattr(mod, method)([3.0])
    assert np.all(np.isnan(res.initial_state))
    assert np.all(np.isnan(res.fittedvalues))


def test_append_refit_on_limit():
    # Estimates on the limit are not admissible for a longer sample, but refit
    # starts from admissible ones
    endog = np.cumsum(np.random.default_rng(0).standard_normal(600))
    params = [-0.0045]
    mod = TBATS(endog[:500])
    assert np.isfinite(mod.loglike(params))
    res = mod.smooth(params)
    fit_kwargs = {"disp": False}
    refit = res.append(endog[500:], refit=True, fit_kwargs=fit_kwargs)
    assert fit_kwargs == {"disp": False}
    assert np.isfinite(refit.model.loglike(refit.params))
    applied = res.apply(endog, refit=True, fit_kwargs=fit_kwargs)
    assert np.isfinite(applied.model.loglike(applied.params))
    # With a fixed parameter
    mod = TBATS(endog[:500], trend=True)
    with mod.fix_params({"beta": 0.0}):
        fixed = mod.smooth(params)
    refit = fixed.append(endog[500:], refit=True, fit_kwargs=fit_kwargs)
    assert refit.params[1] == 0.0
    assert np.isfinite(refit.model.loglike(refit.params))
    # Start parameters that are given are not changed
    fit_kwargs["start_params"] = params
    with pytest.raises(ValueError, match="not admissible"):
        res.append(endog[500:], refit=True, fit_kwargs=fit_kwargs)


def test_shrink_to_admissible():
    endog, kwargs, params, _ = _spec("elec_boxcox")
    kwargs["order"] = (1, 0)
    mod = TBATS(endog, **kwargs)
    params = np.r_[params, 0.3]
    assert_equal(mod._shrink_to_admissible(params), params)
    names = mod.param_names
    bad = params.copy()
    bad[names.index("alpha")] = 3.0
    bad[names.index("gamma1.seasonal")] = 0.2
    assert mod.loglike(bad) == -np.inf
    shrunk = mod._shrink_to_admissible(bad)
    assert np.isfinite(mod.loglike(shrunk))
    # Only the smoothing parameters change, all by the same factor
    smoothing = [name.startswith(("alpha", "beta", "gamma")) for name in names]
    ratio = shrunk / bad
    assert_allclose(ratio[smoothing], ratio[names.index("alpha")])
    assert ratio[names.index("alpha")] < 1
    assert_equal(ratio[~np.array(smoothing)], 1.0)
    # Fixed parameters do not change, also if they are not admissible
    assert_equal(mod._shrink_to_admissible(bad, fixed=("alpha",)), bad)
    mod = TBATS(endog, check_admissible=False, **kwargs)
    assert_equal(mod._shrink_to_admissible(bad), bad)


def test_start_params_long_series():
    # Two years of hourly data, over which the start values that a shorter
    # sample uses can grow by more than the limit
    n = 17520
    t = np.arange(n)
    endog = 100 + 10 * np.sin(2 * np.pi * t / 24) + 4 * np.sin(2 * np.pi * t / 168)
    endog += np.random.default_rng(0).standard_normal(n)
    kwargs = {"periods": [24, 168], "harmonics": [5, 6]}
    mod = TBATS(endog, **kwargs)
    start = mod.start_params
    assert np.isfinite(mod.loglike(start))
    # The optimizers take steps relative to the start values, so not zero
    assert np.all(start > 0)
    # Only the seasonal smoothing parameters are moved toward zero
    assert start[0] in (0.1, 0.3, 0.6, 1.0)
    assert np.all(start[1:] <= 0.01 * start[0])
    # Fixed parameters keep their values
    with mod.fix_params({"gamma1.seasonal1": 1e-4}):
        fixed = mod.start_params
        assert fixed[mod.param_names.index("gamma1.seasonal1")] == 1e-4
        assert np.isfinite(mod.loglike(fixed, includes_fixed=True))


@pytest.mark.parametrize(("noise", "alpha"), [(20.0, 0.1), (0.05, 1.0)])
def test_start_params_likelihood(noise, alpha):
    # The start values are those with the larger marginal likelihood: a small
    # alpha for a level that is hidden by noise, and 1 for a random walk
    rng = np.random.default_rng(0)
    endog = 100 + np.cumsum(rng.standard_normal(200)) + noise * rng.standard_normal(200)
    kwargs = {"periods": [12], "harmonics": [2], "trend": True, "damped_trend": True}
    mod = TBATS(endog, **kwargs)
    start = mod.start_params
    assert_allclose(start[:3], [alpha, 0.1 * alpha, 0.98], rtol=1e-12)
    # The seasonal smoothing parameters are shrunk until they are admissible
    assert np.all((start[3:] > 0) & (start[3:] <= 0.01 * alpha))
    other = 1.1 - alpha
    expected = np.r_[other, 0.1 * other, 0.98, np.full(2, 0.01 * other)]
    with mod._marginal_likelihood():
        assert mod.loglike(start) > mod.loglike(expected)


def test_start_params_box_cox_short_series():
    # Guerrero's method needs two full periods. With fewer, lambda starts at 1
    n = 23
    rng = np.random.default_rng(0)
    endog = np.exp(3 + 0.3 * np.sin(2 * np.pi * np.arange(n + 1) / 12))
    endog *= np.exp(0.05 * rng.standard_normal(n + 1))
    kwargs = {"periods": [12], "harmonics": [1], "box_cox": True}
    with warnings.catch_warnings():
        # NumPy warned about the standard deviation of one period
        warnings.simplefilter("error")
        mod = TBATS(endog[:n], **kwargs)
        start = mod.start_params
        assert start[0] == 1.0
        assert np.isfinite(mod.loglike(start))
        # The value is inside of the bounds
        bounded = TBATS(endog[:n], box_cox_bounds=(-1.0, 0.5), **kwargs)
        assert bounded.start_params[0] == 0.5
        # Two full periods are enough to estimate it
        full = TBATS(endog[: n + 1], **kwargs)
        assert 0 < full.start_params[0] < 1
        # A missing value does not count
        endog[5] = np.nan
        known = {"initialization_method": "known", "initial_state": [20.0, 0, 0]}
        assert TBATS(endog, **kwargs, **known).start_params[0] == 1.0
    with warnings.catch_warnings():
        # The estimates of a series this short can be on the admissible limit
        warnings.simplefilter("ignore", EstimationWarning)
        res = mod.fit(disp=False)
    with mod._marginal_likelihood():
        assert mod.loglike(res.params) >= mod.loglike(start)
    assert 0 <= res.params[0] <= 1


def _estimation_warnings(func):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = func()
    return out, [w for w in record if issubclass(w.category, EstimationWarning)]


def test_fit_on_limit():
    # The likelihood of independent noise, maximized with respect to the seed
    # state, increases as alpha falls to the limit of -0.01. The marginal
    # likelihood does not, and the estimate is not on a limit that is a
    # tolerance, so there is no warning.
    endog = 10 + np.random.default_rng(5).standard_normal(100)
    mod = TBATS(endog)
    alphas = (0.0, -0.005, -0.0099)
    assert np.all(np.diff([mod.loglike([alpha]) for alpha in alphas]) > 0)
    model = TBATS(endog, check_admissible=False)
    with model._marginal_likelihood():
        assert np.all(np.diff([model.loglike([alpha]) for alpha in alphas]) < 0)
    res, record = _estimation_warnings(lambda: mod.fit(disp=False))
    assert not record
    assert res.params[0] > -1e-3
    # The model is left at the estimates
    assert_allclose(mod._matrices()[2][0], res.params[0])
    # Estimates with fixed seed states can be on the limit
    mod = TBATS(endog, initialization_method="start")
    limit = np.expm1(np.log(10) / 100)
    _, record = _estimation_warnings(lambda: mod._warn_on_limit([-0.999 * limit]))
    assert len(record) == 1
    assert "on the limit of the admissible" in str(record[0].message)
    _, record = _estimation_warnings(lambda: mod._warn_on_limit([0.5]))
    assert not record
    # Without the limit there is nothing to warn about
    mod = TBATS(endog, initialization_method="start", check_admissible=False)
    _, record = _estimation_warnings(lambda: mod._warn_on_limit([-limit]))
    assert not record


def _marginal_reference(mod, params):
    # The likelihood of y without the seed states: with the errors
    # e = L^{-1} (y - X0 x0) of the recursion, X = L^{-1} X0 and a basis N of
    # the space orthogonal to X, that of N'e, times |X'X|^{-1/2}
    mod.loglike(params)
    w, F, g = (np.array(a) for a in mod._matrices())
    y = mod.ssm.endog[0]
    n, k = y.shape[0], mod.k_seed_states
    e = _innovations_errors(y, w, F, g, np.zeros(w.shape[0]))
    X = np.column_stack(
        [
            -_innovations_errors(np.zeros(n), w, F, g, np.eye(w.shape[0])[i])
            for i in range(k)
        ]
    )
    u, s, _ = np.linalg.svd(X)
    rank = np.sum(s > 1e-9 * s[0])
    resid = u[:, rank:].T @ e
    n -= rank
    llf = norm.logpdf(resid, scale=np.sqrt(resid @ resid / n)).sum()
    llf -= np.log(s[:rank]).sum()
    if mod.box_cox:
        nobs = y.shape[0]
        llf += (params[0] - 1) * np.log(mod.endog).sum() * n / nobs
    return llf, rank


@pytest.mark.parametrize(
    "model, kwargs",
    [
        (TBATS, {}),
        (TBATS, {"trend": True, "order": (1, 1)}),
        (TBATS, {"periods": [12], "harmonics": [3], "box_cox": True}),
        # The second harmonic of 12 is the first of 6
        (TBATS, {"periods": [12, 6], "harmonics": [2, 2]}),
        (BATS, {"periods": [12], "trend": True, "damped_trend": True}),
        (BATS, {"periods": [12, 4], "box_cox": True}),
        (BATS, {"periods": [4, 7]}),
    ],
)
def test_marginal_likelihood(model, kwargs):
    endog = DATA["elec"][:80]
    mod = model(endog, **kwargs)
    params = mod.start_params
    expected, rank = _marginal_reference(mod, params)
    assert_equal(mod._seed_rank(), rank)
    profile = mod.loglike(params)
    with mod._marginal_likelihood():
        actual = mod.loglike(params)
        score = approx_fprime(params, mod.loglike, centered=True)
        complex_score = approx_fprime_cs(params, mod.loglike)
    assert_allclose(actual, expected, rtol=1e-8)
    assert_allclose(np.squeeze(complex_score), np.squeeze(score), rtol=1e-4, atol=1e-3)
    # Outside of fit, the likelihood is that at the least squares seed states
    assert_allclose(mod.loglike(params), profile, rtol=1e-14)
    # A variance that is a parameter is estimated by the concentrated scale
    free = model(endog, concentrate_scale=False, **kwargs)
    scale = mod.filter(params, cov_type="none").scale
    with free._marginal_likelihood():
        assert_allclose(free.loglike(np.r_[params, scale]), actual, rtol=1e-10)
        for factor in (0.98, 1.02):
            assert free.loglike(np.r_[params, factor * scale]) < actual


@pytest.mark.parametrize("model", [TBATS, BATS])
def test_fit_marginal_likelihood(model):
    # The estimates are a maximum of the marginal likelihood, inside of the
    # unit circle, close to the parameters of the simulated data
    rng = np.random.default_rng(0)
    n, gamma = 240, 0.1
    season = 5 * np.cos(2 * np.pi * np.arange(12) / 12)
    level, endog = 100.0, np.empty(n)
    for t in range(n):
        e = rng.standard_normal()
        endog[t] = level + season[t % 12] + e
        level += 0.3 * e
        season[t % 12] += gamma * e
    kwargs = {"harmonics": [5]} if model is TBATS else {}
    mod = model(endog, periods=[12], **kwargs)
    res = mod.fit(disp=False)
    params = np.asarray(res.params)
    assert mod._largest_modulus() < 1 + 1e-4
    assert_allclose(params[0], 0.3, atol=0.15)
    if model is BATS:
        assert_allclose(params[1], gamma, atol=0.1)
    with mod._marginal_likelihood():
        best = mod.loglike(params)
        for step in 0.02 * np.vstack([np.eye(params.size), -np.eye(params.size)]):
            assert mod.loglike(params + step) < best
    assert_allclose(res.llf, mod.loglike(params))
    # The Hessian of the marginal likelihood gives the standard errors. That of
    # an estimate on the unit circle, as here with TBATS, can be missing.
    variances = np.diag(res.cov_params_approx)
    assert 0 < variances[0] < 0.1**2
    if model is BATS:
        assert 0 < variances[1] < 0.1**2
    assert mod.check_admissible


def test_fit_start_params_outside_unit_circle():
    # Only zeros of alpha and beta with different signs can be admissible by
    # shrinking both, where the optimizers stay
    mod = TBATS(DATA["macro"], trend=True, damped_trend=True)
    params = np.array([1.2123, -0.018, 0.9958])
    mod._update_matrices(params)
    assert mod._largest_modulus() > 1.01
    assert np.isfinite(mod.loglike(params))
    res = mod.fit(params, disp=False)
    assert_allclose(res.llf, mod.fit(disp=False).llf, atol=0.1)


def test_start_params_fast_season():
    # A seasonal pattern that changes quickly is a second maximum, which the
    # small start values of gamma do not reach
    rng = np.random.default_rng(1)
    n = 108
    season = np.array([4.0, 1.0, -3.0, -2.0])
    endog = np.empty(n)
    for t in range(n):
        e = rng.standard_normal()
        endog[t] = 50 + season[t % 4] + e
        season[t % 4] += 0.9 * e
    mod = BATS(endog, periods=[4])
    assert_equal(mod.start_params[1], 0.6)
    res = mod.fit(disp=False)
    assert res.params[1] > 0.7


@pytest.mark.parametrize("fast_fit", [True, False])
def test_tbats_select_on_limit(fast_fit):
    # The bound of the default estimates is not a tolerance, so there is no
    # warning, for the candidates either
    endog = 10 + np.random.default_rng(5).standard_normal(100)
    sel, record = _estimation_warnings(
        lambda: tbats_select(endog, box_cox=False, arma_errors=False, fast_fit=fast_fit)
    )
    assert len(sel.candidates) == 3
    assert not record


@pytest.mark.parametrize("select", [tbats_select, bats_select])
def test_select_without_seasonality(select):
    # Without seasonality in the data, the selected model has none, and with it
    # the model has
    rng = np.random.default_rng(3)
    endog = np.cumsum(rng.standard_normal(96)) + 100
    kwargs = {"box_cox": False, "trend": False, "arma_errors": False}
    sel = select(endog, [12], **kwargs)
    assert set(sel.candidates["seasonal"]) == {False, True}
    assert not sel.model.seasonal
    assert sel.model.k_seed_states == 1
    endog += 5 * np.cos(2 * np.pi * np.arange(96) / 12)
    sel = select(endog, [12], period_names=["year"], **kwargs)
    assert sel.model.seasonal
    assert_equal(sel.model.period_names, ["year"])


def test_fit():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATS(endog, **kwargs)
    res = mod.fit(disp=False)
    assert isinstance(res._results, TBATSResults)
    assert res.mle_retvals["converged"]
    assert res.llf >= mod.loglike(mod.start_params)
    assert "TBATS(1, {0,0}," in str(res.summary())
    assert_equal(mod.param_names, ["alpha", "beta", "phi"])


@pytest.mark.parametrize(
    "name, expected",
    [
        ("macro_level", "TBATS(1, {0,0}, -)"),
        ("macro_trend", "TBATS(1, {0,0}, 1)"),
        ("macro_damped", "TBATS(1, {0,0}, 0.984)"),
        ("elec_arma21_boxcox", "TBATS(0.17, {2,1}, 1, {<12,4>})"),
        ("multi_ma1", "TBATS(1, {0,1}, -, {<7,2>, <30.44,3>})"),
    ],
)
def test_model_name(name, expected):
    # The format of as.character() of forecast::tbats
    _, res = _known_results(name)
    assert res._model_name() == expected
    assert expected in str(res.summary())


def test_fit_trend():
    # Nelder-Mead stopped early without the restart; the fit is better than
    # R's estimates, which use other seed states
    endog, kwargs, params, _ = _spec("macro_trend")
    mod = TBATS(endog, **kwargs)
    res = mod.fit(disp=False)
    assert res.llf > mod.loglike(params)
    fixed = mod.fit_constrained({"beta": 0.1}, disp=False)
    assert_allclose(fixed.params[1], 0.1)
    assert fixed.llf <= res.llf


def test_fit_invalid():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATS(endog, **kwargs)
    bad = params.copy()
    bad[0] = 3.0
    with pytest.raises(ValueError, match="not admissible"):
        mod.fit(start_params=bad, disp=False)
    with pytest.raises(ValueError, match="restarts"):
        mod.fit(restarts=-1, disp=False)
    with pytest.raises(ValueError, match="return_params"):
        mod.fit(return_params=True, disp=False)
    with pytest.raises(ValueError, match="method_kwargs"):
        mod.fit(method_kwargs={"bfgs": {"gtol": 1e-6}}, disp=False)
    with pytest.raises(ValueError, match="maxiter"):
        mod.fit(maxiter={"powell": 10}, disp=False)
    with pytest.raises(TypeError, match="method"):
        mod.fit(method=(), disp=False)


def test_fit_stages():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATS(endog, **kwargs)
    # The default is L-BFGS followed by Nelder-Mead
    res = mod.fit(disp=False)
    stages = res.mle_retvals["stages"]
    assert [stage["method"] for stage in stages] == ["lbfgs"]
    assert res.mle_settings["optimizer"] == "nm"
    lbfgs = mod.fit(method="lbfgs", restarts=0, disp=False)
    assert "stages" not in lbfgs.mle_retvals
    assert res.llf >= lbfgs.llf
    # The options of each optimizer go only to it
    with pytest.warns(ConvergenceWarning):
        res = mod.fit(
            method_kwargs={"nm": {"xtol": 1.0, "maxfun": 7}},
            maxiter={"lbfgs": 3},
            restarts=0,
            disp=False,
        )
    assert res.mle_retvals["stages"][0]["iterations"] <= 3
    assert res.mle_retvals["fcalls"] <= 8
    assert res.mle_settings["xtol"] == 1.0
    # One optimizer takes its options in kwargs too
    with pytest.warns(ConvergenceWarning):
        res = mod.fit(method="nm", xtol=1.0, maxfun=7, restarts=0, disp=False)
    assert res.mle_retvals["fcalls"] <= 8
    # The covariance is computed after the last optimizer
    assert np.all(np.isfinite(res.bse))


def test_pandas():
    endog, kwargs, params, _ = _spec("elec_boxcox")
    index = pd.period_range("1995-01", periods=endog.size, freq="M")
    endog = pd.Series(endog, index=index, name="elec")
    seeds = _spec("elec_boxcox")[3]
    mod = TBATS(
        endog,
        period_names=["year"],
        initialization_method="known",
        initial_state=seeds,
        **kwargs,
    )
    res = mod.smooth(params)
    assert isinstance(res.initial_state, pd.Series)
    assert_equal(list(res.initial_state.index), mod.state_names[: mod.k_seed_states])
    assert_equal(list(res.components.columns), ["level", "trend", "year"])
    assert res.components.index.equals(index)
    assert res.fittedvalues.index.equals(index)
    fcast = res.forecast(12)
    assert fcast.index[0] == index[-1] + 1
    assert_allclose(fcast, RESULTS_R["elec_boxcox"]["forecast"][:12], rtol=1e-11)
    assert "gamma1.year" in mod.param_names


def test_simulate_box_cox():
    endog, kwargs, params, _ = _spec("elec_boxcox")
    mod = TBATS(endog, **kwargs)
    res = mod.filter(params)
    sim = res.simulate(24, anchor="end", rng=np.random.default_rng(0))
    assert np.all(sim > 0)
    # Without shocks, and with the innovation of the last state set to zero,
    # the simulation is the forecast
    sim = res.simulate(
        24,
        anchor="end",
        measurement_shocks=np.zeros(24),
        state_shocks=np.zeros(24),
        initial_state=res.predicted_state[:, -1],
    )
    assert_allclose(sim, res.forecast(24))


def test_known_initialization_missing(nullable_dtype):
    endog, kwargs, params, seeds = _spec("macro_level")
    endog = pd.Series(np.round(endog[:40] - 3100))
    endog[5] = np.nan
    mod = TBATS(endog, initialization_method="known", initial_state=[60.0])
    expected = mod.loglike([1.2])
    assert np.isfinite(expected)
    mod = TBATS(
        endog.astype(nullable_dtype),
        initialization_method="known",
        initial_state=[60.0],
    )
    assert_allclose(mod.loglike([1.2]), expected)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.intp, np.float32, np.float64])
@pytest.mark.parametrize("box_cox", [False, True])
def test_endog_dtypes(dtype, box_cox):
    rng = np.random.default_rng(1234)
    values = rng.integers(1, 100, size=80)
    kwargs = {"periods": [4], "harmonics": [1], "box_cox": box_cox}
    params = [0.3] * box_cox + [0.2, 0.001, 0.002]
    expected = TBATS(values.astype(np.float64), **kwargs)
    mod = TBATS(values.astype(dtype), **kwargs)
    llf = expected.loglike(params)
    assert np.isfinite(llf)
    # The values are exact in every dtype, and the model uses float64
    assert_allclose(mod.loglike(params), llf, rtol=1e-12)
    fit_kwargs = {"method": "nm", "maxiter": 10, "restarts": 0, "disp": False}
    fit_kwargs["warn_convergence"] = False
    res = mod.fit(params, **fit_kwargs)
    assert_allclose(res.llf, expected.fit(params, **fit_kwargs).llf, rtol=1e-12)


def test_endog_bool():
    values = np.random.default_rng(0).integers(0, 2, size=60).astype(bool)
    mod = TBATS(values)
    expected = TBATS(values.astype(np.float64)).loglike([0.1])
    assert_allclose(mod.loglike([0.1]), expected, rtol=1e-12)


def test_clone():
    endog, kwargs, params, _ = _spec("multi_arma11_trend")
    mod = TBATS(endog, **kwargs)
    clone = mod.clone(endog[:400])
    assert clone.nobs == 400
    assert_equal(clone.param_names, mod.param_names)
    assert_allclose(clone.periods, mod.periods)
    mod = TBATS(endog[:50])
    assert not mod.clone(endog[:40]).seasonal
    with pytest.raises(NotImplementedError):
        mod.clone(endog[:40], exog=np.ones(40))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"damped_trend": True}, "damped_trend requires trend"),
        ({"periods": [12]}, "harmonics is required"),
        ({"periods": [12], "harmonics": [6]}, "2k"),
        ({"periods": [12], "harmonics": [0]}, "2k"),
        ({"periods": [12], "harmonics": [1.5]}, "one integer"),
        ({"periods": [12, 7], "harmonics": [2]}, "one integer"),
        ({"periods": [2], "harmonics": [1]}, "larger than 2"),
        ({"harmonics": [2]}, "require periods"),
        ({"periods": [12], "harmonics": [2], "period_names": ["a", "b"]}, "one name"),
        ({"order": (1, -1)}, "non-negative"),
        ({"box_cox_bounds": (1, 0)}, "lower < upper"),
        ({"initialization_method": "known"}, "initial_state is required"),
        ({"initial_state": [1.0]}, "initial_state requires"),
        ({"initialization_method": "simple"}, "initialization_method"),
    ],
)
def test_invalid_options(kwargs, match):
    endog = DATA["elec"]
    with pytest.raises(ValueError, match=match):
        TBATS(endog, **kwargs)


def test_invalid_order_type():
    with pytest.raises(TypeError, match="order"):
        TBATS(DATA["elec"], order=(1.5, 0))


def test_invalid_endog():
    with pytest.raises(ValueError, match="positive"):
        TBATS(DATA["elec"] - 100, box_cox=True)
    endog = DATA["elec"].copy()
    endog[10] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        TBATS(endog)
    with pytest.raises(ValueError, match="missing values"):
        TBATS(endog, initialization_method="start")
    with pytest.raises(ValueError, match="initial_state"):
        TBATS(
            DATA["elec"], trend=True, initialization_method="known", initial_state=[1]
        )


@pytest.mark.matplotlib
def test_plot_components(close_figures):
    _, res = _known_results("multi_arma")
    fig = res.plot_components()
    # observed, level, two seasonal periods and the ARMA error
    assert len(fig.axes) == 5
    assert fig.axes[0].get_ylabel() == "observed"
    fig = res.plot_components(observed=False, resid=True)
    assert len(fig.axes) == 5
    assert fig.axes[-1].get_ylabel() == "residuals"
    _, res = _known_results("elec_boxcox")
    fig = res.plot_components()
    assert [ax.get_ylabel() for ax in fig.axes] == [
        "transformed",
        "level",
        "trend",
        "seasonal",
    ]
    line = fig.axes[0].get_lines()[0]
    assert_allclose(line.get_ydata(), _box_cox(DATA["elec"], res.params[0]))


@pytest.mark.matplotlib
def test_plot_forecast(close_figures):
    import matplotlib.pyplot as plt

    _, res = _known_results("elec_boxcox")
    fig = res.plot_forecast(24, history=48)
    ax = fig.axes[0]
    lines = ax.get_lines()
    assert_equal(len(lines[0].get_xdata()), 48)
    assert_allclose(lines[-1].get_ydata(), res.forecast(24))
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "95%",
        "80%",
        "forecast",
    ]
    fig, ax = plt.subplots()
    out = res.plot_forecast(12, alpha=0.1, ax=ax, method="simulated", rng=0)
    assert out is fig
    fig = res.plot_forecast(6, figsize=(4, 3))
    assert_allclose(fig.get_size_inches(), [4, 3])
    # Monthly periods
    endog, kwargs, params, seeds = _spec("elec_boxcox")
    index = pd.period_range("1995-01", periods=endog.size, freq="M")
    mod = TBATS(
        pd.Series(endog, index=index),
        initialization_method="known",
        initial_state=seeds,
        **kwargs,
    )
    res_pandas = mod.smooth(params)
    fig = res_pandas.plot_forecast(12)
    lines = fig.axes[0].get_lines()
    assert_allclose(lines[-1].get_ydata(), res.forecast(12))
    fig = res_pandas.plot_components()
    assert len(fig.axes) == 4
    with pytest.raises(ValueError, match="alpha"):
        res.plot_forecast(12, alpha=1.5)
    with pytest.raises(ValueError, match="history"):
        res.plot_forecast(12, history=0)


@pytest.mark.parametrize("name", ["multi_arma", "macro_damped"])
def test_prediction_without_box_cox(name):
    # Without the Box-Cox transformation, the predictions are those of
    # MLEResults
    _, res = _known_results(name)
    for kwargs in ({"start": 10, "end": res.nobs + 9}, {"dynamic": 20}):
        prediction = res.get_prediction(**kwargs)
        expected = MLEResults.get_prediction(res._results, **kwargs)
        assert_allclose(prediction.predicted_mean, expected.predicted_mean)
        assert_allclose(prediction.var_pred_mean, expected.var_pred_mean)
        assert_allclose(prediction.conf_int(), expected.conf_int())
        assert_allclose(prediction.transformed_mean, expected.predicted_mean)
        assert prediction.simulations is None
        assert prediction.simulations is None


def _simulated_and_exact(res, **kwargs):
    exact = res.get_prediction(**kwargs)
    simulated = res.get_prediction(
        method="simulated", simulate_repetitions=20000, rng=1234, **kwargs
    )
    return exact, simulated


@pytest.mark.parametrize("concentrate_scale", [True, False])
def test_simulated_intervals(concentrate_scale):
    endog, kwargs, params, seeds = _spec("elec_arma21_boxcox")
    mod = TBATS(
        endog,
        initialization_method="known",
        initial_state=seeds,
        concentrate_scale=concentrate_scale,
        **kwargs,
    )
    if concentrate_scale:
        res = mod.smooth(params)
    else:
        scale = (
            TBATS(endog, initialization_method="known", initial_state=seeds, **kwargs)
            .smooth(params)
            .scale
        )
        res = mod.smooth(np.r_[params, scale])
    # Ten in-sample periods and 24 forecasts
    nobs = res.nobs
    exact, simulated = _simulated_and_exact(res, start=nobs - 10, end=nobs + 23)
    assert_equal(simulated.simulations.shape, (34, 20000))
    assert_allclose(simulated.predicted_mean, exact.predicted_mean, rtol=1e-15)
    # The quantiles of 20000 draws are within about 2% of the exact ones
    for alpha in (0.2, 0.05):
        assert_allclose(
            simulated.conf_int(alpha=alpha), exact.conf_int(alpha=alpha), rtol=0.02
        )
    assert_allclose(simulated.var_pred_mean, exact.var_pred_mean, rtol=0.05)


def test_simulated_intervals_bootstrap():
    _, res = _known_results("elec_boxcox")
    lmbda = res.params[0]
    forecast = res.get_forecast(
        3, method="simulated", simulate_repetitions=500, bootstrap=True, rng=0
    )
    # The first forecast is the forecast plus a residual
    mean = forecast.transformed_mean[0]
    draws = _box_cox(forecast.simulations[0], lmbda) - mean
    resid = np.asarray(res.resid)
    distance = np.min(np.abs(draws[:, None] - resid[None, :]), axis=1)
    assert_allclose(distance, 0, atol=1e-10 * np.std(resid))
    same = res.get_forecast(
        3, method="simulated", simulate_repetitions=500, bootstrap=True, rng=0
    )
    assert_allclose(same.simulations, forecast.simulations, rtol=1e-15)


def test_simulated_intervals_pandas():
    endog, kwargs, params, seeds = _spec("elec_boxcox")
    index = pd.period_range("1995-01", periods=endog.size, freq="M")
    endog = pd.Series(endog, index=index, name="elec")
    mod = TBATS(endog, initialization_method="known", initial_state=seeds, **kwargs)
    res = mod.smooth(params)
    forecast = res.get_forecast(6, method="simulated", rng=0)
    assert forecast.simulations.index.equals(forecast.predicted_mean.index)
    assert forecast.predicted_mean.index[0] == index[-1] + 1
    conf_int = forecast.conf_int()
    assert list(conf_int.columns) == ["lower elec", "upper elec"]
    assert forecast.summary_frame().index.equals(conf_int.index)


def test_fit_conserve_memory():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATS(endog, **kwargs)
    res = mod.fit(params, disp=0)
    # The results skip the smoother and the filtered covariances, and the
    # model keeps its options
    assert res.smoothed_state is None
    assert res.filter_results.memory_no_filtered_cov
    assert mod.ssm.conserve_memory == 0
    # The predicted covariances are a view of the last one
    cov = res.filter_results.predicted_state_cov
    assert cov.strides[-1] == 0
    assert not cov.flags.writeable
    for information_set in ("filtered", "smoothed"):
        with pytest.raises(ValueError, match="conserve_memory=False"):
            res.predict(information_set=information_set)
    full = mod.fit(params, disp=0, conserve_memory=False)
    dynamic = res.get_prediction(start=100, end=210, dynamic=10)
    expected = full.get_prediction(start=100, end=210, dynamic=10)
    assert_allclose(dynamic.predicted_mean, expected.predicted_mean)
    assert_allclose(dynamic.conf_int(), expected.conf_int(), rtol=1e-10)
    assert full.smoothed_state is not None
    assert_allclose(full.llf, res.llf)
    assert_allclose(full.forecast(5), res.forecast(5))
    assert_allclose(res.predicted_state_cov, full.predicted_state_cov, atol=1e-12)
    assert_allclose(
        res.get_forecast(5).conf_int(), full.get_forecast(5).conf_int(), rtol=1e-10
    )
    new = endog[-5:] if isinstance(endog, np.ndarray) else endog.iloc[-5:].values
    assert_allclose(res.extend(new).llf, full.extend(new).llf)
    # Given the observations up to t, the state of t is known exactly
    assert_allclose(full.smoothed_state, full.filtered_state, atol=1e-8)
    assert_allclose(
        full.predict(information_set="smoothed"),
        full.predict(information_set="filtered"),
        atol=1e-8,
    )
    assert len(res.simulate(5, anchor="end")) == 5


@pytest.mark.parametrize("use_pandas", [False, True])
def test_conserve_memory_size(use_pandas):
    # No output stores a covariance of the 54 states for each period
    endog = DATA["elec"][:190]
    new = DATA["elec"][190:195]
    if use_pandas:
        index = pd.period_range("1995-01", periods=195, freq="M")
        endog = pd.Series(endog, index=index[:190])
        new = pd.Series(new, index=index[190:])
    params = [0.3, 0.01]
    fit_kwargs = {"maxiter": 1, "disp": False, "warn_convergence": False}
    res = BATS(endog, periods=[52]).fit(params, **fit_kwargs)
    full = BATS(endog, periods=[52]).smooth(res.params)
    outs = (res, res.append(new), res.extend(new))
    fulls = (full, full.append(new), full.extend(new))
    for out, expected in zip(outs, fulls, strict=True):
        assert out.smoothed_state is None
        assert out.smoother_results is None
        assert out.filtered_state_cov is None
        assert out.states.predicted_cov is None
        cov = out.predicted_state_cov
        assert cov.shape == (54, 54, out.nobs + 1)
        assert cov.strides[-1] == 0
        assert_allclose(cov, expected.predicted_state_cov, atol=1e-9)
        assert out.filter_results.predicted_state_cov is cov
        assert_allclose(out.forecast(3), expected.forecast(3))
        # Results that store the covariances still do after append
        assert expected.smoothed_state is not None
    # nbytes is the size that the view would have if it was stored
    for out in outs[:2]:
        assert len(pickle.dumps(out)) < out.predicted_state_cov.nbytes
    with pytest.raises(ValueError, match="smoother results"):
        res.news(res.append(new[:1]), start=191, periods=1)
    # A copy has the view of the covariances, and the original keeps it
    expected = res.get_prediction(start=150, end=192, dynamic=5)
    for func in (lambda x: pickle.loads(pickle.dumps(x)), copy.copy, copy.deepcopy):
        clone = func(res)
        cov = clone.predicted_state_cov
        assert cov.strides[-1] == 0
        assert clone.filter_results.predicted_state_cov is cov
        predicted = clone.get_prediction(start=150, end=192, dynamic=5)
        assert_allclose(predicted.predicted_mean, expected.predicted_mean)
        assert_allclose(predicted.conf_int(), expected.conf_int())
        assert res.predicted_state_cov.shape == (54, 54, 191)


def test_pickle_stored_covariances():
    res = TBATS(DATA["elec"], periods=[12], harmonics=[2]).smooth([0.3, 0, 0])
    clone = pickle.loads(pickle.dumps(res))
    assert_allclose(clone.predicted_state_cov, res.predicted_state_cov)
    assert_allclose(clone.smoothed_state, res.smoothed_state)
    res.remove_data()
    assert pickle.loads(pickle.dumps(res)).predicted_state_cov is None


@pytest.mark.parametrize("initialization_method", ["concentrated", "start", "known"])
def test_append_extend_apply(initialization_method):
    endog, kwargs, params, seeds = _spec("multi_arma")
    initial_state = seeds if initialization_method == "known" else None
    mod = TBATS(
        endog[:700],
        initialization_method=initialization_method,
        initial_state=initial_state,
        **kwargs,
    )
    res = mod.smooth(params)
    # The full sample with the seed states of res
    full = TBATS(
        endog,
        initialization_method="known",
        initial_state=np.asarray(res.initial_state),
        **kwargs,
    ).smooth(params)
    # append keeps the seed states, so the original periods do not change
    appended = res.append(endog[700:])
    assert_allclose(appended.fittedvalues[:700], res.fittedvalues, rtol=1e-12)
    assert_allclose(appended.fittedvalues, full.fittedvalues, rtol=1e-12)
    assert_allclose(appended.llf, full.llf, rtol=1e-12)
    # extend starts from the states at the end of the sample, ARMA states
    # included
    extended = res.extend(endog[700:])
    assert extended.nobs == 30
    assert_allclose(extended.fittedvalues, full.fittedvalues[700:], rtol=1e-11)
    assert_allclose(extended.forecast(10), full.forecast(10), rtol=1e-11)
    assert_allclose(extended.resid, full.resid[700:], atol=1e-9)
    # apply has the initialization of the model, unless copied
    applied = res.apply(endog)
    assert applied.model.initialization_method == initialization_method
    copied = res.apply(endog, copy_initialization=True)
    assert_allclose(copied.fittedvalues, full.fittedvalues, rtol=1e-12)
    if initialization_method == "concentrated":
        refit = TBATS(endog, **kwargs).smooth(params)
        assert_allclose(applied.llf, refit.llf, rtol=1e-12)


@pytest.mark.parametrize("name", ["macro_trend", "macro_level"])
def test_start_initialization_r(name, monkeypatch):
    # forecast::tbats computes the seed states once, by least squares at its
    # starting values, and keeps them fixed
    endog, kwargs, params, seeds = _spec(name)
    start_r = np.array([0.09, 0.05][: len(params)])
    monkeypatch.setattr(TBATS, "start_params", start_r)
    mod = TBATS(endog, initialization_method="start", **kwargs)
    assert_allclose(mod._start_seeds, seeds, rtol=1e-10)
    nobs = mod.nobs
    constant = nobs * (np.log(2 * np.pi) + 1 - np.log(nobs))
    likelihood = -2 * mod.loglike(params) - constant
    assert_allclose(likelihood, RESULTS_R[name]["likelihood"], rtol=1e-12)


def test_start_initialization():
    endog, kwargs, params, _ = _spec("co2_weekly")
    mod = TBATS(endog, initialization_method="start", **kwargs)
    # The least squares seed states at start_params
    concentrated = TBATS(endog, **kwargs)
    concentrated.update(mod.start_params)
    seeds = np.asarray(concentrated._seed_states)
    assert_allclose(mod._start_seeds, seeds, rtol=1e-12)
    # They do not change with the parameters, and the loglikelihood is that of
    # known seed states, which is lower than the concentrated one
    known = TBATS(endog, initialization_method="known", initial_state=seeds, **kwargs)
    assert_allclose(mod.loglike(params), known.loglike(params), rtol=1e-12)
    assert mod.loglike(params) < concentrated.loglike(params)
    res = mod.smooth(params)
    assert_allclose(res.initial_state, seeds, rtol=1e-12)
    assert_allclose(mod._start_seeds, seeds, rtol=1e-12)
    # The seed states are estimated, so they count in the information criteria
    conc_res = concentrated.smooth(params)
    assert res.df_model == conc_res.df_model
    # A clone computes the seed states of its own data
    clone = mod.clone(endog[:300])
    assert clone.initialization_method == "start"
    expected = TBATS(endog[:300], initialization_method="start", **kwargs)
    assert_allclose(clone._start_seeds, expected._start_seeds, rtol=1e-12)


def test_append_refit():
    endog, kwargs, params, _ = _spec("macro_damped")
    res = TBATS(endog[:180], **kwargs).fit(disp=False)
    refit = res.append(endog[180:], refit=True, fit_kwargs={"disp": False})
    assert refit.model.initialization_method == "concentrated"
    assert refit.nobs == endog.size
    # The estimates can be on the limit, which is tighter for more observations
    mod = TBATS(endog, **kwargs)
    start_params = mod._shrink_to_admissible(res.params)
    expected = mod.fit(start_params=start_params, disp=False)
    assert_allclose(refit.llf, expected.llf, rtol=1e-8)
    copied = res.append(
        endog[180:], refit=True, copy_initialization=True, fit_kwargs={"disp": False}
    )
    assert copied.model.initialization_method == "known"
    assert_allclose(copied.initial_state, res.initial_state)


@pytest.mark.parametrize("initialization_method", ["concentrated", "start", "known"])
def test_append_df_model(initialization_method):
    # Seed states that were estimated stay parameters in results that keep them
    endog, kwargs, params, seeds = _spec("macro_damped")
    if initialization_method == "known":
        kwargs["initial_state"] = seeds
    mod = TBATS(endog[:180], initialization_method=initialization_method, **kwargs)
    res = mod.smooth(params)
    k_seeds = 0 if initialization_method == "known" else mod.k_seed_states
    df_model = len(params) + 1 + k_seeds
    assert res.df_model == df_model
    appended = res.append(endog[180:190])
    again = appended.append(endog[190:])
    applied = res.apply(endog, copy_initialization=True)
    for other in (appended, again, applied):
        assert other.model.initialization_method == "known"
        assert other.df_model == df_model
        assert other.df_resid == other.nobs_effective - df_model
        assert_allclose(other.aic, -2 * other.llf + 2 * df_model)
    refit = res.append(
        endog[180:], refit=True, copy_initialization=True, fit_kwargs={"disp": False}
    )
    assert refit.df_model == df_model
    # Seed states given by the user are not estimated
    given = res.append(
        endog[180:],
        initialization_method="known",
        initial_state=np.asarray(res.initial_state) + 1,
    )
    assert given.df_model == len(params) + 1


def test_full_initial_state():
    # All of the states but the innovation, ARMA states included
    endog, kwargs, params, seeds = _spec("multi_arma")
    mod, res = _known_results("multi_arma")
    state = np.r_[seeds, np.zeros(sum(mod.order))]
    full = TBATS(
        endog, initialization_method="known", initial_state=state, **kwargs
    ).smooth(params)
    assert_allclose(full.llf, res.llf, rtol=1e-13)
    assert_equal(len(full.initial_state), mod.k_states - 1)
    with pytest.raises(ValueError, match=r"13 elements .* or 16"):
        TBATS(endog, initialization_method="known", initial_state=state[:-1], **kwargs)


@pytest.mark.parametrize("full", [False, True])
def test_initial_state_labels(full):
    # The values of a Series are matched to the state names by label
    endog, kwargs, params, seeds = _spec("multi_arma")
    mod, res = _known_results("multi_arma")
    if full:
        seeds = np.r_[seeds, np.zeros(sum(mod.order))]
    names = mod.state_names[: len(seeds)]
    kwargs["initialization_method"] = "known"
    state = pd.Series(seeds, index=names)
    for value in (state, state.iloc[::-1], state.sort_index()):
        other = TBATS(endog, initial_state=value, **kwargs)
        assert_equal(other.initial_state, np.asarray(seeds))
        assert_allclose(other.loglike(params), res.llf, rtol=1e-12)
    # A default index has no names, so its values are used by position
    other = TBATS(endog, initial_state=pd.Series(seeds), **kwargs)
    assert_equal(other.initial_state, np.asarray(seeds))
    # Other labels
    with pytest.raises(ValueError, match="initial_state"):
        TBATS(endog, initial_state=state.rename({"level": "l"}), **kwargs)


def test_tbats_select():
    endog = DATA["macro"]
    sel = tbats_select(endog, box_cox=False, max_order=(1, 1), fast_fit=False)
    candidates = sel.candidates
    # No trend, a trend, a damped trend, and one with ARMA errors at most
    assert_equal(
        list(candidates.columns),
        ["seasonal", "box_cox", "trend", "damped_trend", "harmonics", "order", "aic"],
    )
    assert len(candidates) in (3, 4)
    assert_equal(list(candidates["trend"][:3]), [False, True, True])
    assert_equal(list(candidates["damped_trend"][:3]), [False, False, True])
    assert_allclose(sel.results.aic, candidates["aic"].min())
    assert sel.model is sel.results.model
    assert "TBATS(1" in repr(sel)
    # Each candidate is the fit of its model
    expected = TBATS(endog, trend=True).fit(disp=False)
    assert_allclose(candidates["aic"][1], expected.aic, rtol=1e-10)


@pytest.mark.parametrize("candidate_initialization", [None, "start"])
def test_tbats_select_fast(candidate_initialization):
    endog = DATA["macro"]
    sel = tbats_select(
        endog,
        box_cox=False,
        max_order=(1, 1),
        candidate_initialization=candidate_initialization,
    )
    candidates = sel.candidates
    # The candidates are quick fits, with the seed states of
    # candidate_initialization
    mod = TBATS(
        endog,
        trend=True,
        initialization_method=candidate_initialization or "concentrated",
    )
    expected = mod.fit(
        method="nm",
        method_kwargs={"nm": {"xtol": 0.01}},
        restarts=3,
        cov_type="none",
        disp=False,
    )
    assert_allclose(candidates["aic"][1], expected.aic, rtol=1e-10)
    # The selected model is refit with concentrated seed states by the default
    # optimizer. The likelihood of fixed seed states has a wider limit.
    res = sel.results
    assert res.model.initialization_method == "concentrated"
    assert [stage["method"] for stage in res.mle_retvals["stages"]] == ["lbfgs"]
    assert_allclose(res.aic, candidates["aic"].min(), atol=3)
    best = candidates.iloc[int(np.argmin(candidates["aic"]))]
    assert (res.model.trend, res.model.damped_trend, res.model.order) == (
        best["trend"],
        best["damped_trend"],
        best["order"],
    )
    assert np.all(np.isfinite(res.bse))


def test_tbats_select_fast_fit_kwargs():
    endog = DATA["macro"]
    # With an optimizer given, the candidates use it
    fit_kwargs = {"method": "nm", "maxiter": 2000}
    sel = tbats_select(
        endog,
        box_cox=False,
        trend=True,
        damped_trend=False,
        max_order=(0, 0),
        initialization_method="start",
        fit_kwargs=fit_kwargs,
    )
    assert fit_kwargs == {"method": "nm", "maxiter": 2000}
    mod = TBATS(endog, trend=True, initialization_method="start")
    expected = mod.fit(disp=False, **fit_kwargs)
    assert_allclose(sel.candidates["aic"][0], expected.aic, rtol=1e-10)
    assert sel.model.initialization_method == "start"
    assert_allclose(sel.results.aic, expected.aic, rtol=1e-10)


@pytest.mark.parametrize("name", ["elec_boxcox", "elec_arma21_boxcox"])
def test_start_initialization_box_cox(name):
    # With the Box-Cox transformation, the seed states are fixed on the scale
    # of endog, and transformed with the Box-Cox parameter, as in
    # forecast::tbats
    endog, kwargs, params, _ = _spec(name)
    mod = TBATS(endog, initialization_method="start", **kwargs)
    lmbda0, lmbda = mod.start_params[0], params[0]
    assert abs(lmbda - lmbda0) > 1e-3
    base = lmbda0 * mod._start_seeds + 1
    assert np.all(base > 0)
    # (base ** (lmbda / lmbda0) - 1) / lmbda, without cancellation
    log_values = np.log1p(lmbda0 * mod._start_seeds) / lmbda0
    expected = np.expm1(lmbda * log_values) / lmbda
    known = TBATS(
        endog, initialization_method="known", initial_state=expected, **kwargs
    )
    assert_allclose(mod.loglike(params), known.loglike(params), rtol=1e-12)
    res = mod.smooth(params)
    # The model transforms by exp(lmbda * log(x)), which rounds differently
    assert_allclose(res.initial_state, expected, rtol=1e-10)
    # At the start parameters, they are the least squares seed states. The
    # transformation to the scale of endog and back rounds small values
    # relative to 1
    mod.update(mod.start_params)
    assert_allclose(mod._seed_states, mod._start_seeds, rtol=1e-12, atol=1e-13)
    # The derivative with respect to lambda, by complex step
    step = 1e-6
    up, down = params.copy(), params.copy()
    up[0] += step
    down[0] -= step
    numerical = (mod.loglike(up) - mod.loglike(down)) / (2 * step)
    score = mod.score(params, approx_complex_step=True)
    assert_allclose(score[0], numerical, rtol=1e-5)


def test_box_cox_transform():
    x = np.array([0.2, 1.0, 3.0, 120.0])
    log_x = np.log(x)
    assert_equal(_box_cox_transform(x, 0.0), log_x)
    for lmbda in (1e-12, 7.8e-9, 1e-6):
        # The first terms of the series in lambda
        expected = log_x + lmbda * log_x**2 / 2 + lmbda**2 * log_x**3 / 6
        assert_allclose(_box_cox_transform(x, lmbda), expected, rtol=1e-14)
        # and of its derivative, by complex step
        derivative = _box_cox_transform(x, lmbda + 1e-20j).imag / 1e-20
        expected = log_x**2 / 2 + lmbda * log_x**3 / 3
        assert_allclose(derivative, expected, rtol=1e-10)
    for lmbda in (-0.5, 0.01, 0.3, 1.0, 2.0):
        power = x**lmbda
        expected = (power - 1) / lmbda
        assert_allclose(_box_cox_transform(x, lmbda), expected, rtol=1e-12)
        derivative = _box_cox_transform(x, lmbda + 1e-20j).imag / 1e-20
        expected = (power * (lmbda * log_x - 1) + 1) / lmbda**2
        assert_allclose(derivative, expected, rtol=1e-10)
        # The seed states of "start", which keep the sign of the value
        expected = (-(x**lmbda) - 1) / lmbda
        assert_allclose(_seeds_from_original(-x, lmbda), expected, rtol=1e-12)


@pytest.mark.parametrize("initialization_method", ["concentrated", "start"])
@pytest.mark.parametrize("lmbda", [0.0, 7.8e-9, 1e-4, 0.3])
def test_box_cox_score(initialization_method, lmbda):
    # The transformation was log(x) for lambda below 1e-8, a constant for
    # complex-step differentiation, which gave wrong standard errors
    endog, kwargs, params, _ = _spec("elec_boxcox")
    mod = TBATS(endog, initialization_method=initialization_method, **kwargs)
    params = params.copy()
    params[0] = lmbda
    step = 1e-4
    up, down = params.copy(), params.copy()
    up[0] += step
    down[0] -= step
    numerical = (mod.loglike(up) - mod.loglike(down)) / (2 * step)
    score = mod.score(params)
    assert_allclose(score[0], numerical, rtol=1e-4)
    # Harvey's score includes the Jacobian of the transformation, here -1182
    assert_allclose(mod.score(params, score_method="harvey"), score, rtol=1e-7)


@pytest.mark.parametrize("score_method", ["approx", "harvey"])
def test_box_cox_repeated_derivatives(score_method):
    # The transformed endog stayed complex after a complex step, so that the
    # next call used finite differences, or raised if asked for complex steps
    endog, kwargs, params, _ = _spec("elec_boxcox")
    mod = TBATS(endog, **kwargs)
    first = mod.score(params, score_method=score_method)
    for approx_complex_step in (None, True):
        again = mod.score(
            params,
            score_method=score_method,
            approx_complex_step=approx_complex_step,
        )
        assert_allclose(again, first, rtol=1e-12)
    hessian = mod.hessian(params)
    assert_allclose(mod.hessian(params), hessian, rtol=1e-12)


def test_box_cox_oim():
    endog, kwargs, params, _ = _spec("elec_boxcox")
    mod = TBATS(endog, **kwargs)
    for cov_type in ("oim", "robust", "robust_oim"):
        with pytest.raises(NotImplementedError, match="robust_approx"):
            mod.smooth(params, cov_type=cov_type)

        # fit raises before the first iteration
        def callback(x):
            raise AssertionError("The optimizer ran.")

        with pytest.raises(NotImplementedError, match="robust_approx"):
            mod.fit(params, cov_type=cov_type, callback=callback, disp=False)
    with pytest.raises(NotImplementedError, match="robust_approx"):
        _ = mod.smooth(params).cov_params_oim
    assert np.all(np.isfinite(mod.smooth(params, cov_type="robust_approx").bse))
    # Without the transformation, they are available
    kwargs["box_cox"] = False
    mod = TBATS(endog, **kwargs)
    assert np.all(np.isfinite(mod.smooth(params[1:], cov_type="oim").bse))


def test_tbats_select_candidate_initialization_invalid():
    with pytest.raises(ValueError, match="candidate_initialization"):
        tbats_select(DATA["macro"], candidate_initialization="known")


def test_tbats_select_start_initialization():
    endog = DATA["macro"]
    sel = tbats_select(
        endog,
        box_cox=False,
        trend=True,
        max_order=(0, 0),
        initialization_method="start",
        fast_fit=False,
    )
    assert sel.model.initialization_method == "start"
    expected = TBATS(endog, trend=True, initialization_method="start")
    expected = expected.fit(disp=False)
    assert_allclose(sel.candidates["aic"][0], expected.aic, rtol=1e-10)
    # With fast_fit, the candidates are quick fits and the selected model is
    # refit by the default optimizer
    sel = tbats_select(
        endog,
        box_cox=False,
        trend=True,
        max_order=(0, 0),
        initialization_method="start",
    )
    assert sel.model.initialization_method == "start"
    assert sel.results.aic <= sel.candidates["aic"].min() + 1e-8


@pytest.mark.slow
def test_tbats_select_harmonics():
    sel = tbats_select(
        DATA["multi"],
        periods=[7, 30.4375],
        box_cox=False,
        trend=False,
        max_harmonics=2,
        max_order=(1, 1),
    )
    candidates = sel.candidates
    # Each period starts at one harmonic, then the search starts at the
    # largest number, period by period
    harmonics = list(candidates["harmonics"])
    assert harmonics[:3] == [None, (1, 1), (2, 1)]
    assert harmonics[3][1] == 2
    assert all(k <= 2 for pair in harmonics[1:] for k in pair)
    # The selected model is refit. Its objective is the marginal likelihood, so
    # the AIC can change in either direction, by little
    assert_allclose(sel.results.aic, candidates["aic"].min(), atol=1)
    # A model with ARMA errors starts from the selected model, which it
    # nests, so it is worse by at most the penalty of its parameters
    last = candidates.iloc[-1]
    assert last["order"] != (0, 0)
    best = candidates["aic"].iloc[:-1].min()
    assert last["aic"] <= best + 2 * sum(last["order"])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"damped_trend": True, "trend": False}, "damped_trend requires trend"),
        ({"max_harmonics": 2}, "max_harmonics requires periods"),
        ({"periods": [12], "max_harmonics": [2, 3]}, "max_harmonics"),
        ({"periods": [12], "max_harmonics": 0}, "max_harmonics"),
        ({"periods": [2]}, "larger than 2"),
        ({"periods": [12, 200]}, "smaller than half"),
        ({"period_names": ["a"]}, "requires periods"),
        ({"periods": [], "period_names": []}, "requires periods"),
        ({"periods": [12], "period_names": ["a", "b"]}, "one name"),
        ({"n_jobs": 0}, "n_jobs"),
        ({"max_order": (1, -1)}, "non-negative"),
        ({"ic": "sic"}, "ic"),
        ({"initialization_method": "known"}, "initialization_method"),
    ],
)
def test_tbats_select_invalid(kwargs, match):
    with pytest.raises(ValueError, match=match):
        tbats_select(DATA["elec"], **kwargs)


def _select_quick(endog, **kwargs):
    kwargs = {
        "box_cox": False,
        "trend": False,
        "max_order": (0, 0),
        **kwargs,
    }
    return tbats_select(endog, **kwargs)


def test_tbats_select_period_from_index():
    index = pd.period_range("1995-01", periods=DATA["elec"].shape[0], freq="M")
    endog = pd.Series(DATA["elec"], index=index)
    # The period of a monthly index is 12, as R uses frequency(y)
    sel = _select_quick(endog)
    assert_equal(sel.model.periods, [12])
    # Without a date index or with no periods, there is no seasonality
    assert_equal(len(_select_quick(DATA["elec"]).model.periods), 0)
    assert_equal(len(_select_quick(endog, periods=[]).model.periods), 0)
    # An annual index has no seasonal period
    annual = pd.Series(
        DATA["elec"][:40], index=pd.period_range("1950", periods=40, freq="Y")
    )
    assert_equal(len(_select_quick(annual).model.periods), 0)
    # A frequency without a period, semi-monthly, has no seasonal period
    semi = pd.Series(
        DATA["elec"][:40], index=pd.date_range("2000", periods=40, freq="SME")
    )
    assert_equal(len(_select_quick(semi).model.periods), 0)


@pytest.mark.parametrize(
    "periods, expected",
    [
        ([12, 24], [5, 1]),
        ([24, 168], [11, 6]),
        ([48, 336], [23, 6]),
        ([7, 365.25], [3, 182]),
        ([7, 30.4375], [3, 15]),
    ],
)
def test_distinct_harmonics(periods, expected):
    # Harmonic j of period m stops before its frequency j / m is that of a
    # harmonic of a shorter period: harmonic 2 of 24 is harmonic 1 of 12
    periods = np.asarray(periods, dtype=float)
    max_k = np.ceil(periods / 2).astype(np.intp) - 1
    assert_equal(_distinct_harmonics(periods, max_k), expected)


def test_tbats_select_distinct_harmonics():
    sel = _select_quick(DATA["elec"], periods=[4, 12])
    # Harmonic 3 of 12 is harmonic 1 of 4
    seasonal = sel.candidates[sel.candidates["seasonal"]]
    assert max(k for _, k in seasonal["harmonics"]) <= 2


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="no subprocesses in Pyodide")
def test_tbats_select_n_jobs():
    pytest.importorskip("joblib")
    kwargs = {"periods": [12], "box_cox": None, "trend": None, "max_order": (1, 0)}
    serial = _select_quick(DATA["elec"], **kwargs)
    parallel = _select_quick(DATA["elec"], n_jobs=2, **kwargs)
    # The forms are fit in the same order and in the same way
    pd.testing.assert_frame_equal(parallel.candidates, serial.candidates)
    assert_allclose(parallel.results.params, serial.results.params, rtol=1e-10)


@pytest.mark.parametrize("max_k", [1, 2, 3, 5, 6, 13, 40])
def test_search_harmonics(max_k):
    # The number doubles until the criterion did not improve twice in a row,
    # or to the largest, and then moves up and down from the best
    def search(criterion):
        fitted = []

        def fit(start_params, harmonics, **spec):
            assert harmonics[0] == 3
            fitted.append(harmonics[1])
            return SimpleNamespace(params=None), criterion(harmonics[1])

        res = SimpleNamespace(params=None)
        out, _, value = _search_harmonics(fit, {}, 1, max_k, [3, 1], res, criterion(1))
        assert len(set(fitted)) == len(fitted)
        assert all(1 < k <= max_k for k in fitted)
        assert out[0] == 3
        assert value == criterion(out[1])
        return out[1], fitted

    # One minimum
    for best in range(1, max_k + 1):
        assert search(lambda k, best=best: abs(k - best))[0] == best
    # Stops when more harmonics do not help
    _, fitted = search(lambda k: k)
    assert max(fitted, default=1) <= 4
    # Passes over a local minimum at 2
    if max_k >= 5:
        assert search(lambda k: {1: 9, 2: 7, 3: 8, 4: 8}.get(k, 5 - k / 50))[0] == max_k


def test_tbats_select_max_harmonics(monkeypatch):
    # The search is limited to 24 harmonics unless max_harmonics is given
    limits = []

    def search(fit, spec, i, max_k, harmonics, res, value):
        limits.append(max_k)
        return harmonics, res, value

    monkeypatch.setattr(tbats, "_search_harmonics", search)
    endog = DATA["macro"]
    kwargs = {"trend": False, "arma_errors": False}
    _select_quick(endog, periods=[12, 60.5], **kwargs)
    _select_quick(endog, periods=[12, 60.5], max_harmonics=28, **kwargs)
    assert limits == [5, 24, 5, 28]


def test_tbats_select_harmonics_order():
    sel = _select_quick(DATA["macro"], periods=[12], trend=True, damped_trend=False)
    seasonal = sel.candidates[sel.candidates["seasonal"]]
    harmonics = [k for (k,) in seasonal["harmonics"]]
    assert harmonics[:3] == [1, 2, 4]
    # The quarterly GDP has no period of 12
    assert not sel.model.seasonal


def test_tbats_select_arma_without_periods():
    rng = np.random.default_rng(0)
    errors = rng.standard_normal(300)
    noise = np.zeros(300)
    for t in range(1, 300):
        noise[t] = -0.7 * noise[t - 1] + errors[t]
    sel = _select_quick(100 + noise, max_order=(1, 0))
    assert sel.model.order == (1, 0)


def test_tbats_select_repeated_periods():
    with pytest.warns(ValueWarning, match="Repeated seasonal periods"):
        sel = _select_quick(
            DATA["elec"], periods=[12, 12], period_names=["annual", "again"]
        )
    assert_equal(sel.model.periods, [12])
    assert sel.model.period_names == ["annual"]
    with pytest.warns(ValueWarning, match="Repeated seasonal periods"):
        sel = _select_quick(DATA["elec"], periods=[12, 12])
    assert_equal(sel.model.periods, [12])


def test_tbats_select_constant():
    # A constant level that is not estimated, also with seasonal periods
    with pytest.warns(SpecificationWarning, match="constant"):
        sel = tbats_select(np.full(50, 5.0), periods=[12])
    res = sel.results
    assert res._model_name() == "TBATS(1, {0,0}, -)"
    assert_equal(sel.candidates["aic"].to_numpy(), [-np.inf])
    assert_equal(res.aic, -np.inf)
    assert_allclose(res.params, [1.0])
    assert_allclose(res.forecast(3), 5.0)
    assert_allclose(res.get_forecast(3).conf_int(), 5.0)
    assert_allclose(res.resid, 0.0)


@pytest.mark.parametrize("conserve_memory", [True, False])
@pytest.mark.parametrize("value", [5.0, 0.1, 0.0, -1e6])
@pytest.mark.parametrize(
    "model, kwargs",
    [
        (TBATS, {}),
        (TBATS, {"trend": True, "damped_trend": True, "order": (1, 1)}),
        (TBATS, {"periods": [7, 30.4], "harmonics": [2, 3], "box_cox": True}),
        (TBATS, {"concentrate_scale": False, "trend": True}),
        (TBATS, {"initialization_method": "start", "box_cox": True}),
        (TBATS, {"initialization_method": "known", "order": (0, 1)}),
        (BATS, {"periods": [4, 12], "trend": True}),
    ],
)
@pytest.mark.filterwarnings("error")
def test_fit_constant(model, kwargs, value, conserve_memory):
    kwargs = dict(kwargs)
    if value <= 0:
        kwargs.pop("box_cox", None)
    index = pd.period_range("2020-01", periods=40, freq="M")
    endog = pd.Series(np.full(40, value), index=index, name="y")
    if kwargs.get("initialization_method") == "known":
        kwargs["initial_state"] = [value]
        endog.iloc[3] = np.nan
    mod = model(endog, **kwargs)
    with pytest.warns(SpecificationWarning, match="endog is constant") as record:
        res = mod.fit(conserve_memory=conserve_memory)
    assert len(record) == 1
    assert res.model is mod
    assert res.mle_retvals["converged"]
    assert_equal([res.llf, res.aic, res.bic], [np.inf, -np.inf, -np.inf])
    assert_equal(mod.loglike(res.params), np.inf)
    assert_equal(np.sum(mod.loglikeobs(res.params)), np.inf)
    assert np.all(np.isnan(res.bse))
    assert model.__name__ in str(res.summary())

    # Forecasts, intervals and simulations are the constant
    new = pd.Series(
        np.full(5, value), index=pd.period_range("2023-05", periods=5, freq="M")
    )
    pred = res.get_forecast(30)
    assert_equal(np.asarray(pred.se_mean), 0.0)
    for actual in (
        res.forecast(30),
        res.forecast(3, bias_adjust=True),
        pred.conf_int(),
        res.get_forecast(3, method="simulated", bootstrap=True, rng=0).conf_int(),
        res.predict(20, 45, dynamic=True),
        res.fittedvalues,
        res.simulate(5, anchor="end", rng=0),
        res.append(new).forecast(3),
        res.extend(new).forecast(3),
        res.apply(new, copy_initialization=True).forecast(3),
    ):
        assert_allclose(actual, value, rtol=1e-12)
    assert_equal(res.resid.dropna().to_numpy(), 0.0)
    assert_equal(res.forecast(3).index[0], pd.Period("2023-05", "M"))


@pytest.mark.parametrize("concentrate_scale", [True, False])
def test_fit_constant_new_data(concentrate_scale):
    # The estimates for new data that vary do not depend on the constant fit
    endog = DATA["elec"]
    with pytest.warns(SpecificationWarning, match="constant"):
        res = TBATS(np.full(3, endog[0]), concentrate_scale=concentrate_scale).fit()
    actual = res.append(endog[1:], refit=True, fit_kwargs={"disp": False})
    expected = TBATS(actual.model.endog, concentrate_scale=concentrate_scale)
    expected = expected.fit(disp=False)
    assert_allclose(actual.params, expected.params)
    if concentrate_scale:
        # Without refit, the level is the last observation
        assert_allclose(res.append(endog[1:]).forecast(2), endog[-1])


def test_fit_constant_other_parameters():
    # One observation is enough
    with pytest.warns(SpecificationWarning, match="constant"):
        res = TBATS([4.0], trend=True).fit()
    assert_allclose(res.forecast(3), 4.0)
    # Fixed parameters are kept
    mod = TBATS(np.full(30, 4.0), trend=True)
    with pytest.warns(SpecificationWarning, match="constant"):
        res = mod.fit_constrained({"alpha": 0.3})
    assert_allclose(res.params[0], 0.3)
    assert_allclose(res.forecast(3), 4.0)
    # A known variance that is not zero has a finite likelihood
    mod = TBATS(np.full(30, 4.0), concentrate_scale=False)
    assert_allclose(mod.loglike([0.3, 2.0]), -15 * np.log(4 * np.pi))
    # Known seed states other than the constant leave errors to estimate from
    mod = TBATS(np.full(30, 4.0), initialization_method="known", initial_state=[3.0])
    res = mod.fit(disp=False)
    assert np.isfinite(res.llf)
    assert_allclose(res.forecast(2), 4.0, rtol=1e-3)


def test_tbats_select_few_observations():
    endog = DATA["macro"][:8]
    sel = tbats_select(endog)
    # The selected model has fewer estimated parameters than observations
    assert sel.results.df_model < endog.shape[0]
    with pytest.raises(ValueError, match="too few observations"):
        tbats_select(endog[:2])


def test_helpers_log_transformation():
    # The Box-Cox parameter 0 is the log transformation
    x = np.array([-0.5, 0.0, 1.5])
    assert_allclose(_seeds_to_original(x, 0), np.exp(x))
    assert_allclose(_seeds_from_original(np.exp(x), 0), x)
    assert_allclose(_inv_box_cox(x, 0.0), np.exp(x))
    # The complex values of complex-step derivatives are not clipped
    z = np.array([1e5 + 1e-20j])
    assert _clip_arma(z) is z
    index = pd.period_range("2000-01", periods=3, freq="M")
    assert isinstance(_plot_index(index), pd.DatetimeIndex)
    dates = index.to_timestamp()
    assert _plot_index(dates) is dates


def test_univariate_and_finite_seeds():
    with pytest.raises(ValueError, match="univariate"):
        TBATS(np.ones((20, 2)))
    mod = TBATS(DATA["elec"], initialization_method="known", initial_state=[np.nan])
    assert mod.loglike(mod.start_params) == -np.inf


def test_pandas_box_cox_results():
    endog, kwargs, params, seeds = _spec("elec_boxcox")
    index = pd.period_range("1995-01", periods=endog.size, freq="M")
    mod = TBATS(
        pd.Series(endog, index=index),
        initialization_method="known",
        initial_state=seeds,
        **kwargs,
    )
    res = mod.smooth(params)
    fcast = res.forecast(3)
    assert isinstance(fcast, pd.Series)
    assert isinstance(res.simulate(3, anchor="end", rng=0), pd.Series)
    sims = res.simulate(3, repetitions=2, anchor="end", rng=0)
    assert isinstance(sims, pd.DataFrame)
    adjusted = res.seasonally_adjusted
    assert isinstance(adjusted, pd.Series)
    assert adjusted.index.equals(index)
    # Simulated in-sample predictions only
    pred = res.get_prediction(
        start=0, end=10, method="simulated", simulate_repetitions=50, rng=0
    )
    assert_equal(pred.predicted_mean.shape, (11,))
    with pytest.raises(ValueError, match="alpha"):
        res.get_forecast(3).conf_int(alpha=1.5)


def test_keyword_only_options():
    endog = DATA["macro"][:60]
    # From the signatures: static analysis (CodeQL) flags a call with too many
    # positional arguments, although the TypeError would be the point
    for func, name in ((TBATS, "order"), (tbats_select, "box_cox")):
        parameter = inspect.signature(func).parameters[name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    mod = TBATS(endog, trend=True)
    with pytest.raises(TypeError):
        mod.fit(None, "nm")
    res = mod.fit(method="nm", disp=False)
    with pytest.raises(TypeError):
        res.forecast(5, False, True)
    with pytest.raises(TypeError):
        res.get_forecast(5, False, "simulated")
    with pytest.raises(TypeError):
        res.get_prediction(0, 10, False, "predicted", False, None, "simulated")
    with pytest.raises(TypeError):
        res.predict(0, 10, False, "predicted", False, True)
    # The options shared with MLEResults keep their positions
    assert_allclose(res.forecast(5, False), res.forecast(steps=5))


def test_transform_params_large_arma():
    # The transformation of the ARMA parameters is flat for large values,
    # where an optimizer can drift until they overflow
    mod = TBATS(DATA["macro"], order=(3, 1))
    # The first coefficients, as several at the limit give a multiple root
    first = [name in ("ar.L1", "ma.L1") for name in mod.param_names]
    for value in (1e8, 1e200, np.inf, -np.inf):
        unconstrained = np.where(first, value, 0.0)
        params = mod.transform_params(unconstrained)
        assert np.all(np.isfinite(params))
        ar = params[[name.startswith("ar.") for name in mod.param_names]]
        assert np.all(np.abs(np.roots(np.r_[1, -ar])) < 1)
        assert not np.isnan(mod.loglike(params))
    # Moderate values are unchanged
    params = mod.start_params
    assert_allclose(mod.transform_params(mod.untransform_params(params)), params)


def _bats_spec(name):
    # Data, model options, parameters and seed states of an R bats result
    r = RESULTS_BATS_R[name]
    endog = (
        DATA["multi"]
        if name == "multi_7_30"
        else np.array(RESULTS_BATS_R["usacc"]["y"])
    )
    trend = r["beta"] is not None
    damped = trend and r["phi"] is not None and r["phi"] != 1
    box_cox = r["lambda"] is not None
    params = [r["lambda"]] if box_cox else []
    params += [r["alpha"]] + ([r["beta"]] if trend else [])
    params += ([r["phi"]] if damped else []) + _as_list(r["gamma"])
    kwargs = {
        "periods": _as_list(r["periods"]),
        "trend": trend,
        "damped_trend": damped,
        "box_cox": box_cox,
    }
    return endog, kwargs, np.array(params), np.array(r["seeds"])


def _r_llf(r, nobs):
    # forecast::bats reports n log(SSE) (with the Box-Cox Jacobian) as the
    # likelihood
    return -(r["likelihood"] + nobs * (np.log(2 * np.pi) + 1 - np.log(nobs))) / 2


@pytest.mark.parametrize("name", BATS_CASES)
def test_bats_r_known(name):
    endog, kwargs, params, seeds = _bats_spec(name)
    mod = BATS(endog, initialization_method="known", initial_state=seeds, **kwargs)
    res = mod.smooth(params)
    r = RESULTS_BATS_R[name]
    assert res._model_name() == r["name"]
    assert_allclose(res.llf, _r_llf(r, endog.shape[0]), rtol=1e-12)
    assert_allclose(res.fittedvalues, r["fitted"], rtol=1e-9)
    assert_allclose(res.forecast(12), r["forecast"], rtol=1e-9)


@pytest.mark.parametrize("name", ["usacc_trend", "multi_7_30"])
def test_bats_r_fit(name):
    # The marginal likelihood is at least that of R's estimates, with smoothing
    # parameters moved inside of the unit circle
    endog, kwargs, params, _ = _bats_spec(name)
    mod = BATS(endog, **kwargs)
    res = mod.fit(disp=False)
    with mod._marginal_likelihood():
        params = mod._shrink_to_admissible(params)
        assert mod.loglike(res.params) > mod.loglike(params)
    # As in R, the seed states of each period sum to zero, which does not
    # change the likelihood
    seeds = np.asarray(res.initial_state)
    offset = 1 + kwargs["trend"]
    for m in kwargs["periods"]:
        assert_allclose(seeds[offset : offset + int(m)].sum(), 0, atol=1e-8)
        offset += int(m)
    shifted = seeds.copy()
    shifted[0] -= 1.0
    shifted[1 + kwargs["trend"] : 1 + kwargs["trend"] + int(kwargs["periods"][0])] += (
        1.0
    )
    known = BATS(endog, initialization_method="known", initial_state=shifted, **kwargs)
    assert_allclose(known.loglike(res.params), res.llf, rtol=1e-10)


def test_bats_model():
    endog, kwargs, params, _ = _bats_spec("usacc_trend")
    mod = BATS(pd.Series(endog), period_names=["year"], **kwargs)
    assert mod.param_names == ["alpha", "beta", "gamma.year"]
    assert mod.state_names[2:4] == ["year.L0", "year.L1"]
    assert mod.k_states == 15
    res = mod.smooth(params)
    assert list(res.components.columns[:3]) == ["level", "trend", "year"]
    # The seasonal component is the oldest seasonal state
    assert_allclose(
        res.components["year"],
        res.filter_results.predicted_state[13, :-1],
    )
    assert_allclose(
        res.seasonally_adjusted,
        endog - res.filter_results.predicted_state[13, :-1],
    )
    appended = res.append(endog[:12])
    assert isinstance(appended.model, BATS)
    assert_allclose(appended.params, res.params)
    assert "BATS(1, {0,0}, 1, {12})" in str(res.summary())
    no_season = BATS(endog).smooth([0.5])
    assert no_season._model_name() == "BATS(1, {0,0}, -)"


@pytest.mark.parametrize("order", [(1, 0), (0, 1), (2, 1)])
@pytest.mark.parametrize("concentrate_scale", [True, False])
@pytest.mark.parametrize("model", [BATS, TBATS])
@pytest.mark.matplotlib
def test_components_arma(order, concentrate_scale, model, close_figures):
    # The ARMA parameters come after one gamma for each period in BATS, and
    # two in TBATS
    endog = np.array(RESULTS_BATS_R["usacc"]["y"], dtype=float)
    kwargs = {"harmonics": [2]} if model is TBATS else {}
    mod = model(
        endog,
        periods=[12],
        trend=True,
        damped_trend=True,
        order=order,
        concentrate_scale=concentrate_scale,
        **kwargs,
    )
    params = np.r_[0.3, 0.01, 0.95, np.full(mod.k_gamma, 0.001)]
    params = np.r_[params, [0.4, 0.2, 0.3][: sum(order)]]
    if not concentrate_scale:
        params = np.r_[params, 1e5]
    res = mod.smooth(params, cov_type="none")
    components = res.components
    # d_t is what is left of y_t after phi, the level, trend and seasonal
    # components of t - 1
    before = np.real(res.filter_results.predicted_state[:, :-1])
    w = np.real(mod._matrices()[0])
    k = mod.k_seed_states
    expected = endog - w[:k] @ before[:k]
    assert_allclose(components[:, -1], expected, rtol=1e-8, atol=1e-8)
    assert len(res.plot_components().axes) == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"periods": [2.5]},
        {"periods": [1]},
        {"period_names": ["a"]},
        {"periods": [12], "period_names": ["a", "b"]},
    ],
)
def test_bats_model_invalid(kwargs):
    with pytest.raises(ValueError):
        BATS(DATA["elec"], **kwargs)


def test_bats_model_no_harmonics():
    with pytest.raises(TypeError, match="harmonics"):
        BATS(DATA["elec"], periods=[12], harmonics=[2])


def test_bats_without_seasonality_clone():
    endog = DATA["macro"]
    res = BATS(endog[:-5]).smooth([0.3])
    assert_equal(res.append(endog[-5:]).nobs, endog.shape[0])
    assert res.model.clone(endog[:50]).harmonics is None


def test_bats_select():
    r = RESULTS_BATS_R["usacc"]
    endog = pd.Series(r["y"], index=pd.period_range("1973-01", periods=72, freq="M"))
    sel = bats_select(endog)
    res = sel.results
    assert isinstance(res.model, BATS)
    assert_equal(res.model.periods, [12])
    assert sel.candidates["harmonics"].isna().all()
    # The model of forecast::bats has the same seasonality
    assert "{12}" in r["name"]
    quick = bats_select(endog, box_cox=False, trend=False, arma_errors=False)
    assert quick.results._model_name() == "BATS(1, {0,0}, -, {12})"


def test_bats_select_invalid():
    with pytest.raises(ValueError, match="integer"):
        bats_select(DATA["elec"], periods=[12.5])


@pytest.mark.parametrize("params", [[0.0, 0.0], [0.4, 0.1]])
def test_bats_complex_step_collinear_seeds(params, monkeypatch):
    # The seasonal states of a period sum to the level, so the least squares
    # problem of the seed states is singular. The complex steps of the score,
    # which fit uses to check convergence, solved the singular normal
    # equations, which raised LinAlgError or not, depending on the rounding.
    endog = np.asarray(DATA["elec"])[:48]
    mod = BATS(endog, periods=[12])
    params = np.array(params)
    seeds = mod._compute_seed_states
    mod.update(params)
    expected = seeds()
    mod.update(params + np.array([1e-20j, 0]), complex_step=True)
    conditions = []
    solve = np.linalg.solve

    def checked_solve(a, b):
        conditions.append(np.linalg.cond(a))
        return solve(a, b)

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "solve", checked_solve)
        actual = seeds()
    assert len(conditions) == 1
    assert conditions[0] < 10
    assert_allclose(actual.real, expected, rtol=1e-8, atol=1e-8)
    score = mod.score(params, approx_complex_step=True)
    numerical = approx_fprime(params, mod.loglike, centered=True)
    assert_allclose(score, numerical, rtol=1e-5, atol=1e-5)
    assert_allclose(mod.score_obs(params).sum(0), score, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("model", [TBATS, BATS])
def test_fit_too_few_observations(model):
    kwargs = {"harmonics": [5]} if model is TBATS else {}
    # alpha, the gammas, the level, the seasonal states and the scale
    n_estimated = 15 if model is TBATS else 16
    mod = model(DATA["elec"][:n_estimated], periods=[12], **kwargs)
    with pytest.raises(ValueError, match=f"{n_estimated} estimated parameters"):
        mod.fit(disp=False)
    mod = model(DATA["elec"][: n_estimated + 1], periods=[12], **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EstimationWarning)
        res = mod.fit(disp=False, maxiter=5, warn_convergence=False)
    assert_equal(res.df_model, n_estimated)
    # Known seed states and fixed parameters are not estimated
    mod = model(
        DATA["elec"][:n_estimated],
        periods=[12],
        initialization_method="known",
        initial_state=np.zeros(mod.k_seed_states),
        **kwargs,
    )
    with mod.fix_params({mod.param_names[-1]: 0.0}):
        assert_equal(mod._n_estimated(), len(mod.param_names))


@pytest.mark.parametrize("model", [TBATS, BATS])
def test_invalid_endog_values(model):
    endog = DATA["elec"].copy()
    with pytest.raises(ValueError, match="infinite"):
        model(np.r_[endog, np.inf])
    with pytest.raises(ValueError, match="real"):
        model(endog.astype(complex))
    expected = model(endog).loglike([0.5])
    assert_allclose(model(endog.astype(np.longdouble)).loglike([0.5]), expected)


@pytest.mark.parametrize("model", [TBATS, BATS])
@pytest.mark.parametrize("periods", [[np.nan], [np.inf], [12, 12]])
def test_invalid_periods(model, periods):
    kwargs = {"harmonics": [2] * len(periods)} if model is TBATS else {}
    with pytest.raises(ValueError, match="period"):
        model(DATA["elec"], periods=periods, **kwargs)


@pytest.mark.parametrize("names", [["a", "a"], ["level", "b"]])
def test_period_names_distinct(names):
    kwargs = {"periods": [12, 7], "harmonics": [1, 1], "period_names": names}
    with pytest.raises(ValueError, match="distinct"):
        TBATS(DATA["elec"], **kwargs)


def test_wrong_number_of_params():
    mod = TBATS(DATA["elec"], periods=[12], harmonics=[2])
    for params in ([0.1, 0.01], [0.1, 0.01, 0.01, 0.0]):
        with pytest.raises(ValueError, match="must have 3 elements"):
            mod.loglike(params)


def test_model_simulate_scale():
    # The model and the results simulate endog, not its transformation
    _, res = _known_results("elec_boxcox")
    kwargs = {
        "state_shocks": np.linspace(-0.01, 0.01, 24),
        "initial_state": np.real(res.filter_results.predicted_state[:, 0]),
    }
    expected = res.simulate(24, **kwargs)
    actual = res.model.simulate(res.params, 24, **kwargs)
    assert_allclose(actual, expected)
    endog = res.model.endog
    assert np.all((actual > endog.min() / 2) & (actual < 2 * endog.max()))


def test_signal_only():
    # Documented to have no effect
    _, res = _known_results("multi_arma")
    assert_allclose(res.forecast(3, signal_only=True), res.forecast(3))
    kwargs = {"method": "simulated", "simulate_repetitions": 10, "rng": 0}
    assert_allclose(
        res.get_forecast(3, signal_only=True, **kwargs).conf_int(),
        res.get_forecast(3, **kwargs).conf_int(),
    )


def test_specification_attributes():
    _, res = _known_results("multi_arma")
    assert_equal(res.specification.order, res.model.order)
    assert_equal(res.specification["order"], res.model.order)


def test_summary_after_remove_data():
    _, res = _known_results("elec_boxcox")
    llf = res.llf
    before = str(res.summary())
    res.remove_data()
    assert_allclose(res.llf, llf)
    assert "TBATS(" in before
    assert "TBATS(" in str(res.summary())


@pytest.mark.parametrize("select", [tbats_select, bats_select])
def test_select_invalid_endog(select):
    endog = DATA["elec"].copy()
    endog[3] = np.nan
    with pytest.raises(ValueError, match="does not allow missing values"):
        select(endog, [12])
    with pytest.warns(SpecificationWarning, match="constant"):
        sel = select(np.full(50, 3.0))
    assert isinstance(sel.model, BATS) == (select is bats_select)
    with pytest.raises(ValueError, match="seasonal period"):
        select(DATA["elec"], [np.nan])


def test_smoothed_decomposition_requires_smoother():
    mod = TBATS(DATA["elec"][:40])
    with pytest.raises(ValueError, match="conserve_memory=False"):
        mod.fit(disp=False).get_smoothed_decomposition()
    contributions, *_ = mod.smooth([0.2]).get_smoothed_decomposition()
    assert contributions.shape[1] == 40


@pytest.mark.parametrize(
    "seasonal, box_cox, trend, damped_trend, count, trends",
    [
        (False, False, None, None, 3, {(False, False), (True, False), (True, True)}),
        (True, None, None, None, 12, {(False, False), (True, False), (True, True)}),
        (True, True, None, True, 2, {(True, True)}),
        (False, None, None, False, 4, {(False, False), (True, False)}),
        (False, True, True, None, 2, {(True, False), (True, True)}),
        (True, False, False, None, 2, {(False, False)}),
        (True, False, False, False, 2, {(False, False)}),
        (False, False, True, True, 1, {(True, True)}),
    ],
)
def test_candidate_forms(seasonal, box_cox, trend, damped_trend, count, trends):
    forms = tbats._candidate_forms(seasonal, box_cox, trend, damped_trend)
    assert len(forms) == len({tuple(form.values()) for form in forms}) == count
    assert {(form["trend"], form["damped_trend"]) for form in forms} == trends
    assert {form["seasonal"] for form in forms} == {False, seasonal}
    expected = {False, True} if box_cox is None else {box_cox}
    assert {form["box_cox"] for form in forms} == expected


def test_select_box_cox_candidates():
    endog = np.exp(np.asarray(DATA["macro"][:60]) / 5000)
    kwargs = {"trend": False, "arma_errors": False}
    sel = tbats_select(endog, **kwargs)
    assert set(sel.candidates["box_cox"]) == {False, True}
    sel = tbats_select(endog - endog.mean(), **kwargs)
    assert set(sel.candidates["box_cox"]) == {False}


@pytest.mark.parametrize("nobs, seasonal", [(24, False), (25, True)])
def test_select_index_period(nobs, seasonal):
    # The period of the index needs more than two full periods
    index = pd.period_range("2000-01", periods=nobs, freq="M")
    rng = np.random.default_rng(0)
    endog = pd.Series(10 + rng.standard_normal(nobs), index=index)
    sel = tbats_select(
        endog, box_cox=False, trend=False, arma_errors=False, max_harmonics=None
    )
    assert (True in set(sel.candidates["seasonal"])) == seasonal


def test_select_skips_saturated_candidates():
    # Four parameters, eight seed states and the scale are 13 estimates
    endog = 10 + np.random.default_rng(0).standard_normal(14)
    kwargs = {"box_cox": False, "trend": True, "arma_errors": False}
    mod = BATS(endog, periods=[6], trend=True, damped_trend=True)
    assert_equal(mod._n_estimated(), 13)
    for nobs, expected in ((13, 3), (14, 4)):
        sel = bats_select(endog[:nobs], [6], **kwargs)
        assert len(sel.candidates) == expected


def test_select_keeps_better_model(monkeypatch):
    # ARMA errors replace the model without them only if they are better
    endog = 10 + np.random.default_rng(0).standard_normal(100)
    monkeypatch.setattr(
        tbats, "_residual_arma", lambda *args: ((1, 0), np.array([0.1]))
    )
    sel = tbats_select(endog, box_cox=False, trend=False)
    assert list(sel.candidates["order"]) == [(0, 0), (1, 0)]
    assert sel.candidates["aic"][1] > sel.candidates["aic"][0]
    assert sel.model.order == (0, 0)


def test_arma_start_params():
    # The ARMA model of the residuals or no ARMA errors, whichever fits better
    endog = 10 + np.random.default_rng(0).standard_normal(100)
    mod = TBATS(endog, order=(1, 0))
    start = tbats._arma_start_params(mod, np.array([0.1]), np.array([0.9]))
    assert_allclose(start, [0.1, 0.0])
    noise = np.zeros(100)
    for t in range(1, 100):
        noise[t] = -0.8 * noise[t - 1] + endog[t] - 10
    mod = TBATS(noise, order=(1, 0))
    start = tbats._arma_start_params(mod, np.array([0.1]), np.array([-0.8]))
    assert_allclose(start, [0.1, -0.8])


def test_fit_stages_start_from_best(monkeypatch):
    mod = TBATS(DATA["macro"], trend=True, damped_trend=True)
    fits = []
    fit = tbats.MLEModel.fit

    def record(self, start_params=None, **kwargs):
        res = fit(self, start_params=start_params, **kwargs)
        fits.append((np.asarray(start_params), np.asarray(res.params)))
        return res

    monkeypatch.setattr(tbats.MLEModel, "fit", record)
    kwargs = {"disp": False, "maxiter": 8, "warn_convergence": False}
    kwargs["cov_type"] = "none"
    mod.fit(method=("nm", "powell"), restarts=0, **kwargs)
    # The second optimizer starts from the result of the first
    assert len(fits) == 2
    assert np.any(fits[0][0] != fits[0][1])
    assert_allclose(fits[1][0], fits[0][1])
    # The restarts continue while they improve the fit
    fits.clear()
    mod.fit(method="nm", restarts=2, **kwargs)
    assert len(fits) == 3
    for (_, previous), (start, _) in pairwise(fits):
        assert_allclose(start, previous)


def test_start_params_long_period():
    # Seasonal smoothing parameters that are not admissible do not move the
    # level, which has the same start values as without seasonality
    rng = np.random.default_rng(0)
    t = np.arange(800)
    endog = 100 + np.cumsum(rng.standard_normal(800))
    endog += 5 * np.cos(2 * np.pi * t / 7) + 10 * np.cos(2 * np.pi * t / 365.25)
    mod = TBATS(endog, periods=[7, 365.25], harmonics=[2, 1])
    assert mod.start_params[0] == 1.0
    res = mod.fit(disp=False)
    assert_allclose(res.params[0], 1.0, atol=0.15)


def test_start_params_arma_no_warnings():
    # Those of the auxiliary ARMA models do not concern the user
    rng = np.random.default_rng(0)
    for nobs in (10, 14, 40):
        endog = 100 + rng.standard_normal(nobs)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for order in ((1, 0), (0, 2), (2, 2)):
                start = TBATS(endog, order=order).start_params
                assert np.all(np.isfinite(start))


def test_start_params_arma(monkeypatch):
    # The autocorrelation is in the ARMA errors, not in the level
    rng = np.random.default_rng(0)
    errors = rng.standard_normal(400)
    noise = np.zeros(400)
    for t in range(1, 400):
        noise[t] = 0.7 * noise[t - 1] + errors[t]
    mod = TBATS(100 + noise, order=(1, 0))
    start = mod.start_params
    assert_allclose(start[1], 0.65, atol=0.15)
    assert start[0] < 0.5
    params = np.array([0.1, 0.0])
    # Too few observations, or a missing one, for an ARMA model of the residuals
    mod = TBATS(100 + noise[:8], order=(1, 1))
    assert mod._arma_start(np.array([0.1, 0.0, 0.0])) == []
    noise[5] = np.nan
    mod = TBATS(
        100 + noise,
        order=(1, 0),
        initialization_method="known",
        initial_state=[100.0],
    )
    assert mod._arma_start(params) == []
    assert_equal(mod.start_params[1], 0.0)
    # An ARMA model that is not stationary is not used
    mod = TBATS(DATA["macro"], order=(1, 0))
    assert len(mod._arma_start(params)) == 1
    arma = SimpleNamespace(is_stationary=False, is_invertible=True)
    monkeypatch.setattr(tbats, "hannan_rissanen", lambda *args, **kwargs: (arma, None))
    assert mod._arma_start(params) == []


@pytest.mark.parametrize(
    "model, select, prefix",
    [(TBATS, tbats_select, "TBATS"), (BATS, bats_select, "BATS")],
)
def test_results_classes(model, select, prefix):
    endog = pd.Series(np.array(DATA["elec"][:60], dtype=float))
    options = {"harmonics": [2]} if model is TBATS else {}
    mod = model(endog, periods=[12], **options)
    res = mod.smooth(mod.start_params)
    sel = select(endog, periods=[12], box_cox=False, trend=False, arma_errors=False)
    for result in (res, res.append(endog[-2:].set_axis([60, 61])), sel.results):
        assert type(result).__name__ == f"{prefix}ResultsWrapper"
        assert type(result._results).__name__ == f"{prefix}Results"
    pred = res.get_forecast(2)
    assert type(pred).__name__ == f"{prefix}PredictionResultsWrapper"
    assert type(pred._results).__name__ == f"{prefix}PredictionResults"
    assert type(pred.predicted_mean) is pd.Series
    assert type(sel).__name__ == f"{prefix}SelectionResults"
    # a constant endog has its own path
    with pytest.warns(SpecificationWarning, match="constant"):
        sel = select(np.ones(30))
    assert type(sel).__name__ == f"{prefix}SelectionResults"
