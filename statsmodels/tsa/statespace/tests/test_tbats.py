"""
Tests for the TBATS model

The reference values are from the R function forecast::tbats (forecast 9.0.2,
R 4.6.2), see results/tbats.R. R and statsmodels estimate the seed states
differently (R does not re-estimate them at its final parameters), and their
optimizers stop at different points, so the comparisons with R are made at
R's parameters and seed states, with ``initialization_method="known"``.
"""

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy.stats import norm

from statsmodels import datasets
from statsmodels.tools.numdiff import approx_fprime, approx_fprime_cs
from statsmodels.tsa.statespace.tbats import TBATSModel, TBATSResults

RESULTS_PATH = Path(__file__).resolve().parent / "results"

with (RESULTS_PATH / "results_tbats_R.json").open(encoding="utf-8") as f:
    RESULTS_R = json.load(f)

CASES = list(RESULTS_R)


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
    seeds = np.atleast_1d(np.asarray(r["seed_states"], dtype=float))
    # R lists the ARMA states, which start at zero, among the seed states
    seeds = seeds[: seeds.size - len(ar) - len(ma)]
    return DATA[name.split("_")[0]], kwargs, np.array(params), seeds


def _known_results(name):
    endog, kwargs, params, seeds = _spec(name)
    mod = TBATSModel(
        endog, initialization_method="known", initial_state=seeds, **kwargs
    )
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
        # R's seasonal component of period t is that of period t - 1
        assert_allclose(
            components[:-1, i], r["components"][key][1:], rtol=0, atol=1e-13 * scale
        )
        i += 1


# R's forecast intervals of models with both a trend and seasonality do not
# use the variance sigma2 (1 + sum c_j^2) of the h-step forecast error, with
# c_j = w' F^(j-1) g (see test_forecast_variance), so they are not compared.
INTERVAL_CASES = [
    name for name in CASES if not (_spec(name)[1]["trend"] and _spec(name)[1]["periods"])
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
    F, g, w = mod["F"], mod["g"][:, 0], mod["w"][0]
    c = [1.0]
    power = np.eye(F.shape[0])
    for _ in range(23):
        c.append(w @ power @ g)
        power = F @ power
    expected = res.scale * np.cumsum(np.square(c))
    assert_allclose(res.get_forecast(24).var_pred_mean, expected, rtol=1e-12)


def test_r_forecast_intervals_box_cox():
    # The bounds of the intervals on the Box-Cox scale, transformed back, are
    # those of R. With the trend and seasonality of this model, R's variances
    # differ, so check that the 80% and 95% bounds give the same variance.
    r = RESULTS_R["elec_boxcox"]
    _, res = _known_results("elec_boxcox")
    lmbda = r["lambda"]
    fcast = _box_cox(np.asarray(r["forecast"]), lmbda)
    var_r = {
        level: ((_box_cox(np.asarray(r[f"upper{level}"]), lmbda) - fcast)
                / norm.ppf(0.5 + level / 200)) ** 2
        for level in (80, 95)
    }
    assert_allclose(var_r[80], var_r[95], rtol=1e-9)
    # The point forecasts are the inverse transformation of the forecasts
    predicted = res.get_forecast(24).predicted_mean
    assert_allclose(res.forecast(24), (lmbda * predicted + 1) ** (1 / lmbda))


@pytest.mark.parametrize("name", CASES)
def test_concentrated_seed_states(name):
    endog, kwargs, params, seeds = _spec(name)
    mod = TBATSModel(endog, **kwargs)
    res = mod.filter(params)
    assert_allclose(mod.loglike(params), res.llf, rtol=1e-13)
    # The seed states are the least squares solution, so the errors are
    # orthogonal to the regressors w' D^(t - 1) of the seed states
    D = mod.D
    w = [mod["w"][0]]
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
    mod_known = TBATSModel(
        endog,
        initialization_method="known",
        initial_state=res.initial_state,
        **kwargs,
    )
    assert_allclose(mod_known.loglike(params), res.llf, rtol=1e-12)


@pytest.mark.parametrize("name", ["macro_damped", "elec_arma21_boxcox"])
def test_df_model_and_aic(name):
    endog, kwargs, params, _ = _spec(name)
    mod = TBATSModel(endog, **kwargs)
    res = mod.filter(params)
    # Parameters, the concentrated scale and the seed states
    assert_equal(res.df_model, len(params) + 1 + mod.k_seed_states)
    assert_allclose(res.aic, -2 * res.llf + 2 * res.df_model)
    assert_allclose(res.llf, np.sum(res.llf_obs))


@pytest.mark.parametrize("name", ["macro_damped", "elec_arma21_boxcox", "multi_ma1"])
def test_complex_step_score(name):
    endog, kwargs, params, _ = _spec(name)
    mod = TBATSModel(endog, **kwargs)
    score_cs = approx_fprime_cs(params, mod.loglike)
    score_fd = approx_fprime(params, mod.loglike, centered=True)
    scale = np.maximum(np.abs(score_fd), np.abs(mod.loglike(params)) * 1e-6)
    # Central differences are accurate to about 1e-6
    assert_allclose(score_cs / scale, score_fd / scale, atol=1e-4)


def test_concentrate_scale():
    endog, kwargs, params, _ = _spec("multi_arma")
    mod = TBATSModel(endog, **kwargs)
    res = mod.filter(params)
    mod_scale = TBATSModel(endog, concentrate_scale=False, **kwargs)
    assert mod_scale.param_names[-1] == "sigma2"
    llf = mod_scale.loglike(np.r_[params, res.scale])
    assert_allclose(llf, res.llf, rtol=1e-12)
    assert mod_scale.loglike(np.r_[params, 2 * res.scale]) < llf


def test_transform_params_roundtrip():
    endog, kwargs, params, _ = _spec("elec_arma21_boxcox")
    kwargs["damped_trend"] = True
    params = np.insert(params, 3, 0.95)
    mod = TBATSModel(endog, concentrate_scale=False, **kwargs)
    params = np.r_[params, 0.01]
    assert_allclose(mod.transform_params(mod.untransform_params(params)), params)
    start = mod.start_params
    assert_allclose(mod.transform_params(mod.untransform_params(start)), start)


def test_not_admissible():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATSModel(endog, **kwargs)
    bad = params.copy()
    bad[0] = 3.0
    assert mod.loglike(bad) == -np.inf
    mod = TBATSModel(endog, check_admissible=False, **kwargs)
    assert np.isfinite(mod.loglike(params))


def test_fit():
    endog, kwargs, params, _ = _spec("macro_damped")
    mod = TBATSModel(endog, **kwargs)
    res = mod.fit(disp=False)
    assert isinstance(res._results, TBATSResults)
    assert res.mle_retvals["converged"]
    assert res.llf >= mod.loglike(mod.start_params)
    assert "TBATS(1, {0,0}," in str(res.summary())
    assert_equal(mod.param_names, ["alpha", "beta", "phi"])


def test_pandas():
    endog, kwargs, params, _ = _spec("elec_boxcox")
    index = pd.period_range("1995-01", periods=endog.size, freq="M")
    endog = pd.Series(endog, index=index, name="elec")
    seeds = _spec("elec_boxcox")[3]
    mod = TBATSModel(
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
    mod = TBATSModel(endog, **kwargs)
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
    mod = TBATSModel(endog, initialization_method="known", initial_state=[60.0])
    expected = mod.loglike([1.2])
    assert np.isfinite(expected)
    mod = TBATSModel(
        endog.astype(nullable_dtype),
        initialization_method="known",
        initial_state=[60.0],
    )
    assert_allclose(mod.loglike([1.2]), expected)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.uint8, np.intp, np.float32, np.float64]
)
def test_endog_dtypes(dtype):
    rng = np.random.default_rng(1234)
    values = rng.integers(1, 100, size=80)
    expected = TBATSModel(values.astype(np.float64), periods=[4], harmonics=[1])
    expected = expected.loglike([0.2, 0.01, 0.02])
    mod = TBATSModel(values.astype(dtype), periods=[4], harmonics=[1])
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    assert_allclose(mod.loglike([0.2, 0.01, 0.02]), expected, rtol=rtol)


def test_endog_bool():
    values = np.random.default_rng(0).integers(0, 2, size=60).astype(bool)
    mod = TBATSModel(values)
    expected = TBATSModel(values.astype(np.float64)).loglike([0.1])
    assert_allclose(mod.loglike([0.1]), expected, rtol=1e-12)


def test_clone():
    endog, kwargs, params, _ = _spec("multi_arma11_trend")
    mod = TBATSModel(endog, **kwargs)
    clone = mod.clone(endog[:400])
    assert clone.nobs == 400
    assert_equal(clone.param_names, mod.param_names)
    assert_allclose(clone.periods, mod.periods)
    mod = TBATSModel(endog[:50])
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
        TBATSModel(endog, **kwargs)


def test_invalid_order_type():
    with pytest.raises(TypeError, match="order"):
        TBATSModel(DATA["elec"], order=(1.5, 0))


def test_invalid_endog():
    with pytest.raises(ValueError, match="positive"):
        TBATSModel(DATA["elec"] - 100, box_cox=True)
    endog = DATA["elec"].copy()
    endog[10] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        TBATSModel(endog)
    with pytest.raises(ValueError, match="initial_state"):
        TBATSModel(
            DATA["elec"], trend=True, initialization_method="known", initial_state=[1]
        )


@pytest.mark.matplotlib
def test_plot_components(close_figures):
    _, res = _known_results("multi_arma")
    fig = res.plot_components()
    # observed, level, two seasonal periods, ARMA error and residuals
    assert len(fig.axes) == 6
