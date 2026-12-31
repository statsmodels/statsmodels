"""
Tests for decomposition of objects in state space models

Author: Chad Fulton
License: Simplified-BSD
"""

import contextlib
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels import datasets
from statsmodels.tools.sm_exceptions import OutputWarning
from statsmodels.tsa.statespace import (
    dynamic_factor,
    dynamic_factor_mq,
    mlemodel,
    sarimax,
    varmax,
)
from statsmodels.tsa.statespace.tests.test_impulse_responses import TVSS

dta = datasets.macrodata.load_pandas().data
dta.index = pd.period_range(start="1959Q1", end="2009Q3", freq="Q")


@pytest.mark.parametrize("use_exog", [False, True])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
@pytest.mark.parametrize("concentrate_scale", [False, True])
@pytest.mark.parametrize("measurement_error", [False, True])
def test_smoothed_decomposition_sarimax(
    use_exog, trend, concentrate_scale, measurement_error
):
    endog = np.array([[0.2, np.nan, 1.2, -0.3, -1.5]]).T
    exog = np.array([2, 5.3, -1, 3.4, 0.0]) if use_exog else None

    trend_params = [0.1]
    ar_params = [0.5]
    exog_params = [1.4]
    meas_err_params = [1.2]
    cov_params = [0.8]

    params = []
    if trend in ["c", "t"]:
        params += trend_params
    if use_exog:
        params += exog_params
    params += ar_params
    if measurement_error:
        params += meas_err_params
    if not concentrate_scale:
        params += cov_params

    # Fit the models
    mod = sarimax.SARIMAX(
        endog,
        order=(1, 0, 0),
        trend=trend,
        exog=exog if use_exog else None,
        concentrate_scale=concentrate_scale,
        measurement_error=measurement_error,
    )
    prior_mean = np.array([-0.4])
    prior_cov = np.eye(1) * 1.2
    mod.ssm.initialize_known(prior_mean, prior_cov)
    res = mod.smooth(params)

    # Check smoothed state

    # Get the decomposition of the smoothed state
    cd, coi, csi, cp = res.get_smoothed_decomposition(decomposition_of="smoothed_state")

    # Sum across contributions (i.e., from observations at each time period and
    # from the initial state)
    css = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    css = css.unstack(level="state_to").values

    # Summing up all contributions should yield the actual smoothed state,
    # so the smoothed state vector is the desired result of this test
    ss = np.array(res.states.smoothed)

    assert_allclose(css, ss, atol=1e-12)

    # Check smoothed signal

    # Use the summed state contributions and multiply by the design matrix
    # to get the smoothed signal
    csf = ((css.T * mod["design"][:, :, None]).sum(axis=1) + mod["obs_intercept"]).T

    # Summing up all contributions should yield the smoothed prediction of
    # the observed variables
    s_sig = res.predict(information_set="smoothed", signal_only=True)
    sf = res.predict(information_set="smoothed", signal_only=False)

    assert_allclose(csf[:, 0], sf)

    # Now check the smoothed signal against the sum computed from the
    # decomposed smoothed signal
    cd, coi, csi, cp = res.get_smoothed_decomposition(
        decomposition_of="smoothed_signal"
    )

    # Sum across contributions (i.e., from observations and intercepts at each
    # time period and from the initial state) to get the smoothed signal
    cs_sig = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    cs_sig = cs_sig.unstack(level="variable_to").values

    assert_allclose(cs_sig[:, 0], s_sig, atol=1e-12)

    # Add in the observation intercept to get the smoothed forecast
    csf = cs_sig + mod["obs_intercept"].T

    assert_allclose(csf[:, 0], sf)


@pytest.mark.parametrize("use_exog", [False, True])
@pytest.mark.parametrize("trend", ["n", "c", "t"])
def test_smoothed_decomposition_varmax(use_exog, trend):
    endog = np.array([[0.2, 1.0], [-0.3, -0.5], [0.01, 0.4], [-0.4, 0.1], [0.1, 0.05]])
    endog[0, 0] = np.nan
    endog[1, :] = np.nan
    endog[2, 1] = np.nan
    exog = np.array([2, 5.3, -1, 3.4, 0.0]) if use_exog else None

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

    # Fit the model
    mod = varmax.VARMAX(
        endog, order=(1, 0), trend=trend, exog=exog if use_exog else None
    )
    prior_mean = np.array([-0.4, 0.9])
    prior_cov = np.array([[1.4, 0.3], [0.3, 2.6]])
    mod.ssm.initialize_known(prior_mean, prior_cov)
    res = mod.smooth(params)

    # Check smoothed state

    # Get the decomposition of the smoothed state
    cd, coi, csi, cp = res.get_smoothed_decomposition(decomposition_of="smoothed_state")

    # Sum across contributions (i.e., from observations at each time period and
    # from the initial state)
    css = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    css = css.unstack(level="state_to").values

    # Summing up all contributions should yield the actual smoothed state,
    # so the smoothed state vector is the desired result of this test
    ss = np.array(res.states.smoothed)

    assert_allclose(css, ss, atol=1e-12)

    # Check smoothed signal

    # Use the summed state contributions and multiply by the design matrix
    # to get the smoothed signal
    csf = (css.T * mod["design"][:, :, None]).sum(axis=1).T

    # Summing up all contributions should yield the smoothed prediction of
    # the observed variables
    s_sig = res.predict(information_set="smoothed", signal_only=True)
    sf = res.predict(information_set="smoothed", signal_only=False)

    assert_allclose(csf, sf, atol=1e-12)

    # Now check the smoothed signal against the sum computed from the
    # decomposed smoothed signal
    cd, coi, csi, cp = res.get_smoothed_decomposition(
        decomposition_of="smoothed_signal"
    )

    # Sum across contributions (i.e., from observations and intercepts at each
    # time period and from the initial state) to get the smoothed signal
    cs_sig = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    cs_sig = cs_sig.unstack(level="variable_to").values

    assert_allclose(cs_sig, s_sig, atol=1e-12)

    # Add in the observation intercept to get the smoothed forecast
    csf = cs_sig + mod["obs_intercept"].T

    assert_allclose(csf, sf)


def test_smoothed_decomposition_dfm_mq():
    # Create the datasets
    index_M = pd.period_range(start="2000", periods=12, freq="M")
    index_Q = pd.period_range(start="2000", periods=4, freq="Q")

    dta_M = pd.DataFrame(np.zeros((12, 2)), index=index_M, columns=["M0", "M1"])
    dta_Q = pd.DataFrame(np.zeros((4, 2)), index=index_Q, columns=["Q0", "Q1"])
    # Add some noise so the variables aren't constants
    dta_M.iloc[0] = 1.0
    dta_Q.iloc[1] = 1.0
    # TODO: remove this once we have the intercept contributions figured out
    dta_M -= dta_M.mean()
    dta_Q -= dta_Q.mean()

    # Create the model instance
    mod = dynamic_factor_mq.DynamicFactorMQ(
        dta_M, endog_quarterly=dta_Q, factors=1, factor_orders=1, idiosyncratic_ar1=True
    )
    params = [
        0.1,
        -0.4,
        0.2,
        0.3,  # loadings
        0.95,
        1.0,  # factor
        0.5,
        0.55,
        0.6,
        0.65,  # idio ar(1)
        1.1,
        1.2,
        1.0,
        0.9,  # idio variances
    ]
    res = mod.smooth(params)

    # Check smoothed state

    # Get the decomposition of the smoothed state
    cd, coi, csi, cp = res.get_smoothed_decomposition(decomposition_of="smoothed_state")

    # Sum across contributions (i.e., from observations at each time period and
    # from the initial state)
    css = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    css = css.unstack(level="state_to")[mod.state_names].values

    # Summing up all contributions should yield the actual smoothed state,
    # so the smoothed state vector is the desired result of this test
    ss = np.array(res.states.smoothed)

    assert_allclose(css, ss, atol=1e-12)

    # Check smoothed signal

    # Use the summed state contributions and multiply by the design matrix
    # to get the smoothed signal
    csf = (css.T * mod["design"][:, :, None]).sum(axis=1).T
    # Reverse the standardization
    csf = (csf.T * mod._endog_std.values[:, None] + mod._endog_mean.values[:, None]).T

    # Summing up all contributions should yield the smoothed prediction of
    # the observed variables
    s_sig = res.predict(information_set="smoothed", signal_only=True)
    sf = res.predict(information_set="smoothed", signal_only=False)

    assert_allclose(csf, sf, atol=1e-12)

    # Now check the smoothed signal against the sum computed from the
    # decomposed smoothed signal
    cd, coi, csi, cp = res.get_smoothed_decomposition(
        decomposition_of="smoothed_signal"
    )

    # Sum across contributions (i.e., from observations and intercepts at each
    # time period and from the initial state) to get the smoothed signal
    cs_sig = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    cs_sig = cs_sig.unstack(level="variable_to")[mod.endog_names].values

    assert_allclose(cs_sig, s_sig, atol=1e-12)

    # Add in the observation intercept to get the smoothed forecast
    csf = cs_sig + mod["obs_intercept"].T

    assert_allclose(csf, sf)


@pytest.mark.parametrize("univariate", [False, True])
def test_smoothed_decomposition_TVSS(univariate):
    endog = np.zeros((10, 3))
    endog[6, 0] = np.nan
    endog[7, :] = np.nan
    endog[8, 1] = np.nan
    mod = TVSS(endog)

    rs = np.random.RandomState(9991613)
    mod["state_intercept"] = rs.normal(size=(mod.k_states, mod.nobs))

    prior_mean = np.array([1.2, 0.8])
    prior_cov = np.eye(2)
    mod.ssm.initialize_known(prior_mean, prior_cov)
    if univariate:
        mod.ssm.filter_univariate = True
    # The univariate filter diagonalizes the non-diagonal obs_cov of TVSS
    if univariate:
        ctx = pytest.warns(
            OutputWarning, match="The univariate filtering approach diagonalized"
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        res = mod.smooth([])

    # Check smoothed state

    # Get the decomposition of the smoothed state
    cd, coi, csi, cp = res.get_smoothed_decomposition(decomposition_of="smoothed_state")

    # Sum across contributions (i.e., from observations at each time period and
    # from the initial state)
    css = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    css = css.unstack(level="state_to")[mod.state_names].values

    # Summing up all contributions should yield the actual smoothed state,
    # so the smoothed state vector is the desired result of this test
    ss = np.array(res.states.smoothed)

    assert_allclose(css, ss, atol=1e-12)

    # Check smoothed signal

    # Use the summed state contributions and multiply by the design matrix
    # to get the smoothed signal
    cs_sig = (css.T * mod["design"]).sum(axis=1).T

    # Add in the observation intercept to get the smoothed forecast
    csf = cs_sig + mod["obs_intercept"].T

    # Summing up all contributions should yield the smoothed prediction of
    # the observed variables
    s_sig = res.predict(information_set="smoothed", signal_only=True)
    sf = res.predict(information_set="smoothed", signal_only=False)

    assert_allclose(cs_sig, s_sig, atol=1e-12)
    assert_allclose(csf, sf, atol=1e-12)

    # Now check the smoothed signal against the sum computed from the
    # decomposed smoothed signal
    cd, coi, csi, cp = res.get_smoothed_decomposition(
        decomposition_of="smoothed_signal"
    )

    # Sum across contributions (i.e., from observations and intercepts at each
    # time period and from the initial state) to get the smoothed signal
    cs_sig = (cd + coi).sum(axis=1) + csi.sum(axis=1) + cp.sum(axis=1)
    cs_sig = cs_sig.unstack(level="variable_to")[mod.endog_names].values

    assert_allclose(cs_sig, s_sig, atol=1e-12)

    # Add in the observation intercept to get the smoothed forecast
    csf = cs_sig + mod["obs_intercept"].T

    assert_allclose(csf, sf)


@pytest.mark.parametrize(
    "partition",
    [[[0], [1], [2]], [[0, 2], [1]], [[1], [2, 0]], [[2, 0, 1]]],
)
def test_smoothed_signal_decomposition_state_index(partition):
    # The decompositions of the smoothed signal for a partition of the states
    # add up to the full decomposition, including the state intercept
    # contributions. Each equals the design columns of its states times the
    # decomposition of those smoothed states.
    rng = np.random.default_rng(20261122)
    mod = mlemodel.MLEModel(rng.standard_normal((20, 2)), k_states=3, k_posdef=3)
    mod["design"] = np.array([[1.0, 0.5, 0.2], [0.3, 1.0, -0.4]])
    mod["obs_intercept"] = np.array([0.1, -0.2])
    mod["obs_cov"] = np.diag([1.0, 0.5])
    mod["transition"] = np.array([[0.5, 0.1, 0.0], [0.0, 0.4, 0.2], [0.1, 0.0, 0.3]])
    mod["state_intercept"] = np.array([0.1, 0.2, 0.3])
    mod["selection"] = np.eye(3)
    mod["state_cov"] = np.array([[0.5, 0.1, 0.0], [0.1, 0.4, 0.1], [0.0, 0.1, 0.3]])
    mod.ssm.initialize_known(np.array([0.2, -0.1, 0.4]), np.eye(3))
    res = mod.ssm.smooth()
    design = mod["design"]

    full = res.get_smoothed_decomposition("smoothed_signal")
    states = res.get_smoothed_decomposition("smoothed_state")
    # The full decomposition adds up to the smoothed signal (the weights are
    # computed separately, so the sum of the contributions has rounding error)
    total = sum(c.sum(axis=tuple(range(2, c.ndim))) for c in full)
    assert_allclose(total, (design @ res.smoothed_state).T, rtol=1e-9)

    totals = [np.zeros_like(c) for c in full]
    for index in partition:
        parts = res.get_smoothed_decomposition("smoothed_signal", state_index=index)
        for i, (part, state) in enumerate(zip(parts, states, strict=True)):
            if state.ndim == 4:
                expected = np.einsum("km,tmjp->tkjp", design[:, index], state[:, index])
            else:
                expected = np.einsum("km,tml->tkl", design[:, index], state[:, index])
            # atol: some contributions are zero up to rounding
            assert_allclose(part, expected, rtol=1e-12, atol=1e-15)
            totals[i] += part
    for actual, desired in zip(totals, full, strict=True):
        assert_allclose(actual, desired, rtol=1e-12, atol=1e-15)


# Weights, autocovariances and impacts of revisions against KFAS and MARSS,
# from results/generate_results_smoother.R
@pytest.fixture(scope="module")
def r_smoother():
    path = Path(__file__).parent / "results" / "results_smoother_R.csv"
    return pd.read_csv(path).groupby(["case", "name"])["value"].apply(np.asarray)


def _r_smoother_data():
    endog = 100 * np.log(dta[["realgdp", "realcons"]]).diff().iloc[1:13]
    endog.iloc[1, 0] = endog.iloc[4, 1] = endog.iloc[6] = np.nan
    return endog


def _r_smoother_var():
    mod = varmax.VARMAX(
        _r_smoother_data(), order=(1, 0), trend="c", measurement_error=True
    )
    return mod.smooth([0.5, 0.6, 0.5, -0.2, 0.3, 0.1, 0.9, 0.4, 0.6, 0.1, 0.2])


@pytest.mark.parametrize("case", ["var", "dfm"])
def test_smoothed_decomposition_kfas(case, r_smoother):
    # In R each contribution is the output of the smoother with all other
    # observations, intercepts and elements of the initial mean set to zero
    if case == "var":
        res = _r_smoother_var()
    else:
        # The regressor is in the observation intercept
        mod = dynamic_factor.DynamicFactor(
            _r_smoother_data(),
            k_factors=1,
            factor_order=2,
            exog=dta["tbilrate"].diff().iloc[1:13],
        )
        res = mod.smooth([0.8, 0.5, 0.2, -0.3, 0.3, 0.4, 0.3, 0.2])
    desired = r_smoother[case]
    nobs, k, m = 12, 2, 2
    names = ["data", "obs_intercept", "state_intercept", "prior"]
    states = res.filter_results.get_smoothed_decomposition()
    signals = res.filter_results.get_smoothed_decomposition("smoothed_signal")
    frames = res.get_smoothed_decomposition("smoothed_state")
    design = res.model["design"]
    for name, state, signal, frame in zip(names, states, signals, frames, strict=True):
        # From [state, t, from, j] in R to [t, state, j, from]
        shape, axes = (m, nobs, k, nobs), (1, 0, 3, 2)
        if name == "prior":
            shape, axes = (m, nobs, m), (1, 0, 2)
        weights = desired[name].reshape(shape, order="F").transpose(axes)
        # The contributions of missing observations are NaN, and zero in R
        assert_allclose(np.nan_to_num(state), weights, atol=1e-12)
        assert_allclose(np.nan_to_num(frame.to_numpy()).sum(), weights.sum(), atol=1e-10)
        weights = np.einsum("km,tm...->tk...", design, weights)
        assert_allclose(np.nan_to_num(signal), weights, atol=1e-12)


@pytest.mark.parametrize(
    "lag, name", [(1, "lag1_marss"), (1, "lag1"), (2, "lag2"), (3, "lag3")]
)
def test_smoothed_state_autocovariance_r(lag, name, r_smoother):
    # Vtt1T of MARSSkfss, and KFAS with lags in the state vector
    res = _r_smoother_var().filter_results
    desired = r_smoother["autocov"][name].reshape(2, 2, 12, order="F")
    actual = res.smoothed_state_autocovariance(lag)
    assert_allclose(actual[..., lag:], desired[..., lag:], atol=1e-13)
    # Cov(t, t + lag)
    actual = res.smoothed_state_autocovariance(-lag)[..., : 12 - lag]
    assert_allclose(actual.transpose(1, 0, 2), desired[..., lag:], atol=1e-13)


def test_revision_impacts_kfas(r_smoother):
    # In R one value is revised at a time
    previous = _r_smoother_data()
    updated = previous.copy()
    revisions = [(2, 0, 1.5), (5, 0, -0.5), (10, 1, 1), (11, 0, 2)]
    for t, i, value in revisions:
        updated.iloc[t, i] = value
    mod = varmax.VARMAX(previous, order=(1, 0), trend="c")
    res = mod.smooth([0.5, 0.6, 0.5, -0.2, 0.3, 0.1, 0.9, 0.4, 0.6])
    # Impacts on the 12 periods and two forecasts of both variables
    desired = r_smoother["revisions"]["impact"].reshape(2, 14, 4, order="F")
    desired = desired.transpose(1, 0, 2).reshape(28, 4)
    index = previous.index
    rows = pd.MultiIndex.from_product([index.union(index + 2), previous.columns])
    kwargs = {
        "comparison_type": "updated",
        "start": index[0],
        "end": index[-1] + 2,
        "tolerance": -1,
    }

    news = res.news(updated, revisions_details_start=True, **kwargs)
    actual = news.revision_details_by_impact["impact"].unstack([2, 3]).loc[rows]
    assert_allclose(actual, desired, atol=1e-12)
    dates = [index[t] for t, _, _ in revisions]
    assert actual.columns.get_level_values(0).tolist() == dates
    actual = news.revision_details_by_update["impact"]
    actual = actual.droplevel([2, 3]).unstack([0, 1]).loc[rows]
    assert_allclose(actual, desired, atol=1e-12)

    # The impacts of the revisions before the 11th period are added up. That
    # period has a revision; the details are not compared for other periods.
    news = res.news(updated, revisions_details_start=10, **kwargs)
    actual = news.revision_details_by_impact["impact"].unstack([2, 3]).loc[rows]
    grouped = np.c_[desired[:, :2].sum(axis=1), desired[:, 2:]]
    assert_allclose(actual, grouped, atol=1e-12)
