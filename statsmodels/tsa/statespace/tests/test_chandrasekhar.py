"""
Tests for Chandrasekhar recursions

Author: Chad Fulton
License: Simplified-BSD
"""

import contextlib

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import solve_discrete_lyapunov

from statsmodels.tools.sm_exceptions import OutputWarning
from statsmodels.tsa.statespace import sarimax, varmax
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.kalman_filter import (
    MEMORY_CONSERVE,
    MEMORY_NO_LIKELIHOOD,
)

from .results import results_varmax


def check_output(res_chand, res_orig, memory_conserve=False):
    # Test loglike
    params = res_orig.params
    assert_allclose(res_chand.llf, res_orig.llf)
    assert_allclose(
        res_chand.model.score_obs(params),
        res_orig.model.score_obs(params),
        rtol=5e-5,
        atol=5e-6
    )

    # Test state space representation matrices
    for name in res_chand.model.ssm.shapes:
        if name == "obs":
            continue
        assert_allclose(getattr(res_chand.filter_results, name),
                        getattr(res_orig.filter_results, name))

    # Test filter / smoother output
    filter_attr = ["predicted_state", "filtered_state", "forecasts",
                   "forecasts_error"]
    # Can only check kalman gain if we didn't use memory conservation
    if not memory_conserve:
        filter_attr += ["kalman_gain"]

    for name in filter_attr:
        actual = getattr(res_chand.filter_results, name)
        desired = getattr(res_orig.filter_results, name)
        assert_allclose(actual, desired, atol=1e-12)

    filter_attr_burn = ["predicted_state_cov", "filtered_state_cov"]

    # Can only check kalman gain if we didn't use memory conservation
    if not memory_conserve:
        filter_attr += ["standardized_forecasts_error", "tmp1", "tmp2", "tmp3",
                        "tmp4"]

    for name in filter_attr_burn:
        actual = getattr(res_chand.filter_results, name)
        desired = getattr(res_orig.filter_results, name)
        assert_allclose(actual, desired, atol=1e-12)

    if not memory_conserve:
        smoothed_attr = ["smoothed_state", "smoothed_state_cov",
                         "smoothed_state_autocov",
                         "smoothed_state_disturbance",
                         "smoothed_state_disturbance_cov",
                         "smoothed_measurement_disturbance",
                         "smoothed_measurement_disturbance_cov",
                         "scaled_smoothed_estimator",
                         "scaled_smoothed_estimator_cov", "smoothing_error",
                         "smoothed_forecasts", "smoothed_forecasts_error",
                         "smoothed_forecasts_error_cov"]

        for name in smoothed_attr:
            actual = getattr(res_chand.filter_results, name)
            desired = getattr(res_orig.filter_results, name)
            assert_allclose(actual, desired, atol=1e-12)

    # Test prediction output
    nobs = res_chand.model.nobs
    if not memory_conserve:
        pred_chand = res_chand.get_prediction(start=10, end=nobs + 50,
                                              dynamic=40)
        pred_orig = res_chand.get_prediction(start=10, end=nobs + 50,
                                             dynamic=40)
    else:
        # In the memory conservation case, we can't do dynamic prediction
        pred_chand = res_chand.get_prediction(start=10, end=nobs + 50)
        pred_orig = res_chand.get_prediction(start=10, end=nobs + 50)

    assert_allclose(pred_chand.predicted_mean, pred_orig.predicted_mean)
    assert_allclose(pred_chand.se_mean, pred_orig.se_mean)


def check_univariate_chandrasekhar(filter_univariate=False, **kwargs):
    # Test that Chandrasekhar recursions don't change the output
    index = pd.date_range("1960-01-01", "1982-10-01", freq="QS")
    dta = pd.DataFrame(results_varmax.lutkepohl_data,
                       columns=["inv", "inc", "consump"], index=index)
    endog = np.log(dta["inv"]).diff().loc["1960-04-01":"1978-10-01"]

    mod_orig = sarimax.SARIMAX(endog, **kwargs)
    mod_chand = sarimax.SARIMAX(endog, **kwargs)
    mod_chand.ssm.filter_chandrasekhar = True

    params = mod_orig.start_params

    mod_orig.ssm.filter_univariate = filter_univariate
    mod_chand.ssm.filter_univariate = filter_univariate

    res_chand = mod_chand.smooth(params)

    # Non-oncentrated model smoothing
    res_orig = mod_orig.smooth(params)

    check_output(res_chand, res_orig)


def check_multivariate_chandrasekhar(filter_univariate=False,
                                     gen_obs_cov=False, memory_conserve=False,
                                     **kwargs):
    # Test that Chandrasekhar recursions don't change the output
    index = pd.date_range("1960-01-01", "1982-10-01", freq="QS")
    dta = pd.DataFrame(results_varmax.lutkepohl_data,
                       columns=["inv", "inc", "consump"], index=index)
    dta["dln_inv"] = np.log(dta["inv"]).diff()
    dta["dln_inc"] = np.log(dta["inc"]).diff()
    dta["dln_consump"] = np.log(dta["consump"]).diff()

    endog = dta.loc["1960-04-01":"1978-10-01", ["dln_inv", "dln_inc"]]

    mod_orig = varmax.VARMAX(endog, **kwargs)
    mod_chand = varmax.VARMAX(endog, **kwargs)
    mod_chand.ssm.filter_chandrasekhar = True

    params = mod_orig.start_params

    mod_orig.ssm.filter_univariate = filter_univariate
    mod_chand.ssm.filter_univariate = filter_univariate

    if gen_obs_cov:
        mod_orig["obs_cov"] = np.array([[1., 0.5],
                                        [0.5, 1.]])
        mod_chand["obs_cov"] = np.array([[1., 0.5],
                                        [0.5, 1.]])

    if memory_conserve:
        mod_orig.ssm.set_conserve_memory(
            MEMORY_CONSERVE & ~ MEMORY_NO_LIKELIHOOD)
        mod_chand.ssm.set_conserve_memory(
            MEMORY_CONSERVE & ~ MEMORY_NO_LIKELIHOOD)

        res_chand = mod_chand.filter(params)
        res_orig = mod_orig.filter(params)
    else:
        # The univariate filter diagonalizes a non-diagonal obs_cov
        if filter_univariate and gen_obs_cov:
            ctx = pytest.warns(
                OutputWarning, match="The univariate filtering approach diagonalized"
            )
        else:
            ctx = contextlib.nullcontext()
        with ctx:
            res_chand = mod_chand.smooth(params)
        with ctx:
            res_orig = mod_orig.smooth(params)

    check_output(res_chand, res_orig, memory_conserve=memory_conserve)


def test_chandrasekhar_conventional():
    check_univariate_chandrasekhar(filter_univariate=False)
    check_univariate_chandrasekhar(filter_univariate=False,
                                   concentrate_scale=True)

    check_multivariate_chandrasekhar(filter_univariate=False)
    check_multivariate_chandrasekhar(filter_univariate=False,
                                     measurement_error=True)
    check_multivariate_chandrasekhar(filter_univariate=False,
                                     error_cov_type="diagonal")
    check_multivariate_chandrasekhar(filter_univariate=False,
                                     gen_obs_cov=True)
    check_multivariate_chandrasekhar(filter_univariate=False,
                                     gen_obs_cov=True, memory_conserve=True)


def test_chandrasekhar_univariate():
    check_univariate_chandrasekhar(filter_univariate=True)
    check_univariate_chandrasekhar(filter_univariate=True,
                                   concentrate_scale=True)

    check_multivariate_chandrasekhar(filter_univariate=True)
    check_multivariate_chandrasekhar(filter_univariate=True,
                                     measurement_error=True)
    check_multivariate_chandrasekhar(filter_univariate=True,
                                     error_cov_type="diagonal")
    check_multivariate_chandrasekhar(filter_univariate=True,
                                     gen_obs_cov=True)
    check_multivariate_chandrasekhar(filter_univariate=True,
                                     gen_obs_cov=True, memory_conserve=True)


def test_invalid():
    # Tests that trying to use the Chandrasekhar recursions in invalid
    # situations raises an error

    # Missing values
    endog = np.zeros(10)
    endog[1] = np.nan
    mod = sarimax.SARIMAX(endog)
    mod.ssm.filter_chandrasekhar = True
    with pytest.raises(RuntimeError, match=(
            r"Cannot use Chandrasekhar recursions with missing data."
    )
                       ):
        mod.filter([0.5, 1.0])

    # Alternative timing
    endog = np.zeros(10)
    mod = sarimax.SARIMAX(endog)
    mod.ssm.filter_chandrasekhar = True
    mod.ssm.timing_init_filtered = True
    with pytest.raises(RuntimeError, match=(
            r"Cannot use Chandrasekhar recursions with filtered timing."
    )
                       ):
        mod.filter([0.5, 1.0])

    # Time-varying matrices
    endog = np.zeros(10)
    mod = sarimax.SARIMAX(endog)
    mod.ssm.filter_chandrasekhar = True
    mod["obs_cov"] = np.ones((1, 1, 10))
    with pytest.raises(RuntimeError, match=(
            r"Cannot use Chandrasekhar recursions with time-varying system matrices "
            r"\(except for intercept terms\)."
    )
                       ):
        mod.filter([0.5, 1.0])


def diffuse_model(case):
    # A model with a diffuse or approximate diffuse initialization of at least
    # one state
    endog = np.random.default_rng(1234).standard_normal(50).cumsum()
    if case == "integrated":
        # Blocks: approximate diffuse integration state, stationary AR state
        return sarimax.SARIMAX(endog, order=(1, 1, 0))
    if case == "nonstationary":
        # Approximate diffuse for all of the states
        return sarimax.SARIMAX(
            endog, order=(1, 0, 0), enforce_stationarity=False
        )
    if case == "exact_diffuse":
        return sarimax.SARIMAX(endog, order=(1, 1, 0), use_exact_diffuse=True)
    if case == "exact_diffuse_ar":
        # The recursions are also right for this one
        return sarimax.SARIMAX(
            endog,
            order=(1, 0, 0),
            enforce_stationarity=False,
            use_exact_diffuse=True,
        )

    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    if case == "diffuse_ar":
        mod.ssm.initialize_diffuse()
    else:
        # A diffuse block within a block
        block = Initialization(2)
        block.set(0, "diffuse")
        block.set(1, "stationary")
        init = Initialization(2)
        init.set((0, 2), block)
        mod.ssm.initialize(init)
    return mod


@pytest.mark.parametrize("univariate", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "integrated",
        "nonstationary",
        "exact_diffuse",
        "exact_diffuse_ar",
        "diffuse_ar",
        "nested",
    ],
)
def test_diffuse_initialization(case, univariate):
    # The usual prediction step is used, so the results are the same
    desired_mod = diffuse_model(case)
    mod = diffuse_model(case)
    mod.ssm.filter_univariate = desired_mod.ssm.filter_univariate = univariate
    mod.ssm.filter_chandrasekhar = True
    params = mod.start_params

    assert_allclose(mod.loglike(params), desired_mod.loglike(params), rtol=1e-10)
    assert_allclose(mod.score(params), desired_mod.score(params), rtol=1e-6)

    res = mod.smooth(params)
    desired = desired_mod.smooth(params)
    assert_allclose(res.smoothed_state, desired.smoothed_state, rtol=1e-10)
    assert_allclose(
        res.smoothed_state_cov, desired.smoothed_state_cov, rtol=1e-10, atol=1e-10
    )
    assert not res.filter_results.filter_chandrasekhar
    # The option of the model is kept
    assert mod.ssm.filter_chandrasekhar

    states = []
    for model in (mod, desired_mod):
        sim = model.simulation_smoother()
        sim.simulate(rng=np.random.default_rng(0))
        states.append(sim.simulated_state)
    assert_allclose(states[0], states[1], rtol=1e-10)


def test_simulation_smoother_initialization_changes():
    # The initialization that counts is that of the simulation
    endog = np.random.default_rng(1234).standard_normal(50)
    params = [0.5, 0.4, 1.3]
    states = []
    for chandrasekhar in (True, False):
        mod = sarimax.SARIMAX(endog, order=(1, 0, 1))
        mod.update(params)
        mod.ssm.filter_chandrasekhar = chandrasekhar
        sim = mod.simulation_smoother()
        mod.ssm.initialize_approximate_diffuse()
        sim.simulate(rng=np.random.default_rng(0))
        states.append(sim.simulated_state)
    assert_allclose(states[0], states[1], rtol=1e-10)


def test_known_stationary_initialization():
    # A "known" initialization with the stationary covariance matrix is valid
    endog = np.random.default_rng(1234).standard_normal(50)
    params = [0.5, -0.2, 1.3]
    mod = sarimax.SARIMAX(endog, order=(2, 0, 0))
    mod.update(params)
    selected_state_cov = (
        mod["selection"] @ mod["state_cov"] @ mod["selection"].T
    )
    cov = solve_discrete_lyapunov(mod["transition"], selected_state_cov)
    mod.ssm.initialize_known(np.zeros(2), cov)
    desired = mod.loglike(params)

    mod.ssm.filter_chandrasekhar = True
    assert_allclose(mod.loglike(params), desired, rtol=1e-10)
