"""
Tests for impulse responses of time series

Author: Chad Fulton
License: Simplified-BSD
"""

import warnings

import numpy as np
from numpy.testing import assert_, assert_allclose
import pandas as pd
import pytest
from scipy.stats import ortho_group

from statsmodels.tools.sm_exceptions import EstimationWarning
from statsmodels.tsa.statespace import (
    dynamic_factor,
    mlemodel,
    sarimax,
    structural,
    varmax,
)
from statsmodels.tsa.vector_ar.tests.test_var import get_macrodata


def test_sarimax():
    # AR(1)
    mod = sarimax.SARIMAX([0], order=(1, 0, 0))
    phi = 0.5
    actual = mod.impulse_responses([phi, 1], steps=10)
    desired = np.r_[[phi**i for i in range(11)]]
    assert_allclose(actual, desired)

    # MA(1)
    mod = sarimax.SARIMAX([0], order=(0, 0, 1))
    theta = 0.5
    actual = mod.impulse_responses([theta, 1], steps=10)
    desired = np.r_[1, theta, [0] * 9]
    assert_allclose(actual, desired)

    # ARMA(2, 2) + constant
    # Stata:
    # webuse lutkepohl2
    # arima dln_inc, arima(2, 0, 2)
    # irf create irf1, set(irf1) step(10)
    # irf table irf
    params = [
        0.01928228,
        -0.03656216,
        0.7588994,
        0.27070341,
        -0.72928328,
        0.01122177**0.5,
    ]
    mod = sarimax.SARIMAX([0], order=(2, 0, 2), trend="c")
    actual = mod.impulse_responses(params, steps=10)
    desired = [
        1,
        0.234141,
        0.021055,
        0.17692,
        0.00951,
        0.133917,
        0.002321,
        0.101544,
        -0.001951,
        0.077133,
        -0.004301,
    ]
    assert_allclose(actual, desired, atol=1e-6)

    # SARIMAX(1,1,1)x(1,0,1,4) + constant + exog
    # Stata:
    # webuse lutkepohl2
    # gen exog = _n^2
    # arima inc exog, arima(1,1,1) sarima(1,0,1,4)
    # irf create irf2, set(irf2) step(10)
    # irf table irf
    params = [
        0.12853289,
        12.207156,
        0.86384742,
        -0.71463236,
        0.81878967,
        -0.9533955,
        14.043884**0.5,
    ]
    exog = np.arange(1, 92) ** 2
    mod = sarimax.SARIMAX(
        np.zeros(91),
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 4),
        trend="c",
        exog=exog,
        simple_differencing=True,
    )
    actual = mod.impulse_responses(params, steps=10)
    desired = [
        1,
        0.149215,
        0.128899,
        0.111349,
        -0.038417,
        0.063007,
        0.054429,
        0.047018,
        -0.069598,
        0.018641,
        0.016103,
    ]
    assert_allclose(actual, desired, atol=1e-6)


def test_structural():
    steps = 10

    # AR(1)
    mod = structural.UnobservedComponents([0], autoregressive=1)
    phi = 0.5
    actual = mod.impulse_responses([1, phi], steps)
    desired = np.r_[[phi**i for i in range(steps + 1)]]
    assert_allclose(actual, desired)

    # ARX(1)
    # This is adequately tested in test_simulate.py, since in the time-varying
    # case `impulse_responses` just calls `simulate`

    # Irregular
    mod = structural.UnobservedComponents([0], "irregular")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 0)

    # Fixed intercept
    # (in practice this is a deterministic constant, because an irregular
    #  component must be added)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = structural.UnobservedComponents([0], "fixed intercept")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 0)

    # Deterministic constant
    mod = structural.UnobservedComponents([0], "deterministic constant")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 0)

    # Local level
    mod = structural.UnobservedComponents([0], "local level")
    actual = mod.impulse_responses([1.0, 1.0], steps)
    assert_allclose(actual, 1)

    # Random walk
    mod = structural.UnobservedComponents([0], "random walk")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 1)

    # Fixed slope
    # (in practice this is a deterministic trend, because an irregular
    #  component must be added)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = structural.UnobservedComponents([0], "fixed slope")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 0)

    # Deterministic trend
    mod = structural.UnobservedComponents([0], "deterministic trend")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 0)

    # Local linear deterministic trend
    mod = structural.UnobservedComponents([0], "local linear deterministic trend")
    actual = mod.impulse_responses([1.0, 1.0], steps)
    assert_allclose(actual, 1)

    # Random walk with drift
    mod = structural.UnobservedComponents([0], "random walk with drift")
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 1)

    # Local linear trend
    mod = structural.UnobservedComponents([0], "local linear trend")
    # - shock the level
    actual = mod.impulse_responses([1.0, 1.0, 1.0], steps)
    assert_allclose(actual, 1)
    # - shock the trend
    actual = mod.impulse_responses([1.0, 1.0, 1.0], steps, impulse=1)
    assert_allclose(actual, np.arange(steps + 1))

    # Smooth trend
    mod = structural.UnobservedComponents([0], "smooth trend")
    actual = mod.impulse_responses([1.0, 1.0], steps)
    assert_allclose(actual, np.arange(steps + 1))

    # Random trend
    mod = structural.UnobservedComponents([0], "random trend")
    actual = mod.impulse_responses([1.0, 1.0], steps)
    assert_allclose(actual, np.arange(steps + 1))

    # Seasonal (deterministic)
    mod = structural.UnobservedComponents(
        [0], "irregular", seasonal=2, stochastic_seasonal=False
    )
    actual = mod.impulse_responses([1.0], steps)
    assert_allclose(actual, 0)

    # Seasonal (stochastic)
    mod = structural.UnobservedComponents([0], "irregular", seasonal=2)
    actual = mod.impulse_responses([1.0, 1.0], steps)
    desired = np.r_[1, np.tile([-1, 1], steps // 2)]
    assert_allclose(actual, desired)

    # Cycle (deterministic)
    mod = structural.UnobservedComponents([0], "irregular", cycle=True)
    actual = mod.impulse_responses([1.0, 1.2], steps)
    assert_allclose(actual, 0)

    # Cycle (stochastic)
    mod = structural.UnobservedComponents(
        [0], "irregular", cycle=True, stochastic_cycle=True
    )
    actual = mod.impulse_responses([1.0, 1.0, 1.2], steps=10)
    x1 = [np.cos(1.2), np.sin(1.2)]
    x2 = [-np.sin(1.2), np.cos(1.2)]
    T = np.array([x1, x2])
    desired = np.zeros(steps + 1)
    states = [1, 0]
    for i in range(steps + 1):
        desired[i] += states[0]
        states = np.dot(T, states)
    assert_allclose(actual, desired)


def test_varmax():
    steps = 10

    # Clear warnings
    varmax.__warningregistry__ = {}

    # VAR(2) - single series
    mod1 = varmax.VARMAX([[0]], order=(2, 0), trend="n")
    mod2 = sarimax.SARIMAX([0], order=(2, 0, 0))
    actual = mod1.impulse_responses([0.5, 0.2, 1], steps)
    desired = mod2.impulse_responses([0.5, 0.2, 1], steps)
    assert_allclose(actual, desired)

    # VMA(2) - single series
    mod1 = varmax.VARMAX([[0]], order=(0, 2), trend="n")
    mod2 = sarimax.SARIMAX([0], order=(0, 0, 2))
    actual = mod1.impulse_responses([0.5, 0.2, 1], steps)
    desired = mod2.impulse_responses([0.5, 0.2, 1], steps)
    assert_allclose(actual, desired)

    # VARMA(2, 2) - single series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod1 = varmax.VARMAX([[0]], order=(2, 2), trend="n")
    mod2 = sarimax.SARIMAX([0], order=(2, 0, 2))
    actual = mod1.impulse_responses([0.5, 0.2, 0.1, -0.2, 1], steps)
    desired = mod2.impulse_responses([0.5, 0.2, 0.1, -0.2, 1], steps)
    assert_allclose(actual, desired)

    # VARMA(2, 2) + trend - single series
    warning = EstimationWarning
    match = r"VARMA\(p,q\) models is not"
    with pytest.warns(warning, match=match):
        mod1 = varmax.VARMAX([[0]], order=(2, 2), trend="c")
    mod2 = sarimax.SARIMAX([0], order=(2, 0, 2), trend="c")
    actual = mod1.impulse_responses([10, 0.5, 0.2, 0.1, -0.2, 1], steps)
    desired = mod2.impulse_responses([10, 0.5, 0.2, 0.1, -0.2, 1], steps)
    assert_allclose(actual, desired)

    # VAR(2) + constant
    # Stata:
    # webuse lutkepohl2
    # var dln_inv dln_inc, lags(1/2)
    # irf create irf3, set(irf3) step(10)
    # irf table irf
    # irf table oirf
    params = [
        -0.00122728,
        0.01503679,
        -0.22741923,
        0.71030531,
        -0.11596357,
        0.51494891,
        0.05974659,
        0.02094608,
        0.05635125,
        0.08332519,
        0.04297918,
        0.00159473,
        0.01096298,
    ]
    irf_00 = [
        1,
        -0.227419,
        -0.021806,
        0.093362,
        -0.001875,
        -0.00906,
        0.009605,
        0.001323,
        -0.001041,
        0.000769,
        0.00032,
    ]
    irf_01 = [
        0,
        0.059747,
        0.044015,
        -0.008218,
        0.007845,
        0.004629,
        0.000104,
        0.000451,
        0.000638,
        0.000063,
        0.000042,
    ]
    irf_10 = [
        0,
        0.710305,
        0.36829,
        -0.065697,
        0.084398,
        0.043038,
        0.000533,
        0.005755,
        0.006051,
        0.000548,
        0.000526,
    ]
    irf_11 = [
        1,
        0.020946,
        0.126202,
        0.066419,
        0.028735,
        0.007477,
        0.009878,
        0.003287,
        0.001266,
        0.000986,
        0.0005,
    ]
    oirf_00 = [
        0.042979,
        -0.008642,
        -0.00035,
        0.003908,
        0.000054,
        -0.000321,
        0.000414,
        0.000066,
        -0.000035,
        0.000034,
        0.000015,
    ]
    oirf_01 = [
        0.001595,
        0.002601,
        0.002093,
        -0.000247,
        0.000383,
        0.000211,
        0.00002,
        0.000025,
        0.000029,
        4.30e-06,
        2.60e-06,
    ]
    oirf_10 = [
        0,
        0.007787,
        0.004037,
        -0.00072,
        0.000925,
        0.000472,
        5.80e-06,
        0.000063,
        0.000066,
        6.00e-06,
        5.80e-06,
    ]
    oirf_11 = [
        0.010963,
        0.00023,
        0.001384,
        0.000728,
        0.000315,
        0.000082,
        0.000108,
        0.000036,
        0.000014,
        0.000011,
        5.50e-06,
    ]

    mod = varmax.VARMAX([[0, 0]], order=(2, 0), trend="c")

    # IRFs
    actual = mod.impulse_responses(params, steps, impulse=0)
    assert_allclose(actual, np.c_[irf_00, irf_01], atol=1e-6)

    actual = mod.impulse_responses(params, steps, impulse=1)
    assert_allclose(actual, np.c_[irf_10, irf_11], atol=1e-6)

    # Orthogonalized IRFs
    actual = mod.impulse_responses(params, steps, impulse=0, orthogonalized=True)
    assert_allclose(actual, np.c_[oirf_00, oirf_01], atol=1e-6)

    actual = mod.impulse_responses(params, steps, impulse=1, orthogonalized=True)
    assert_allclose(actual, np.c_[oirf_10, oirf_11], atol=1e-6)

    # Impulse response passing column name
    data = get_macrodata().view((float, 3), type=np.ndarray)

    df = pd.DataFrame({"a": data[:, 0], "b": data[:, 1], "c": data[:, 2]})

    mod1 = varmax.VARMAX(df, order=(1, 0), trend="c")
    mod1_result = mod1.fit()
    mod2 = varmax.VARMAX(data, order=(1, 0), trend="c")
    mod2_result = mod2.fit()

    with pytest.raises(ValueError, match=r"Endog must be pd.DataFrame."):
        mod2_result.impulse_responses(6, impulse="b")

    response1 = mod1_result.impulse_responses(6, impulse="b")
    response2 = mod1_result.impulse_responses(6, impulse=[0, 1, 0])
    assert_allclose(response1, response2)

    # VARMA(2, 2) + trend + exog
    rs = np.random.RandomState(2867613)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = varmax.VARMAX(
            rs.normal(size=(steps, 2)),
            order=(2, 2),
            trend="c",
            exog=np.ones(steps),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
    ar1 = np.array([[0.5, 0.1], [-0.2, 0.3]])
    ar2 = np.array([[0.1, -0.15], [0.05, 0.2]])
    ma1 = np.array([[0.4, -0.3], [0.2, 0.1]])
    ma2 = np.array([[-0.1, 0.25], [0.15, -0.2]])
    values = dict.fromkeys(mod.param_names, 1.0)
    values["sqrt.cov.y1.y2"] = 0.3
    for i, eq in enumerate(["y1", "y2"]):
        for j, var in enumerate(["y1", "y2"]):
            values[f"L1.{var}.{eq}"] = ar1[i, j]
            values[f"L2.{var}.{eq}"] = ar2[i, j]
            values[f"L1.e({var}).{eq}"] = ma1[i, j]
            values[f"L2.e({var}).{eq}"] = ma2[i, j]
    params = [values[name] for name in mod.param_names]
    # MA(inf) representation of the VARMA(2, 2), trend and exog do not enter
    psi = [np.eye(2), ar1 + ma1]
    psi.append(ar1 @ psi[1] + ar2 @ psi[0] + ma2)
    for h in range(3, steps + 1):
        psi.append(ar1 @ psi[h - 1] + ar2 @ psi[h - 2])
    for impulse in [0, 1]:
        actual = mod.impulse_responses(params, steps, impulse=impulse)
        assert_allclose(actual, np.array(psi)[:, :, impulse], rtol=1e-12)


def test_dynamic_factor():
    rs = np.random.RandomState(2867611)
    steps = 10
    exog = rs.normal(size=steps)

    # DFM: 2 series, AR(2) factor
    mod1 = dynamic_factor.DynamicFactor([[0, 0]], k_factors=1, factor_order=2)
    mod2 = sarimax.SARIMAX([0], order=(2, 0, 0))
    actual = mod1.impulse_responses([-0.9, 0.8, 1.0, 1.0, 0.5, 0.2], steps)
    desired = mod2.impulse_responses([0.5, 0.2, 1], steps)
    assert_allclose(actual[:, 0], -0.9 * desired)
    assert_allclose(actual[:, 1], 0.8 * desired)

    # DFM: 2 series, AR(2) factor, exog
    mod1 = dynamic_factor.DynamicFactor(
        np.zeros((steps, 2)), k_factors=1, factor_order=2, exog=exog
    )
    mod2 = sarimax.SARIMAX([0], order=(2, 0, 0))
    actual = mod1.impulse_responses([-0.9, 0.8, 5, -2, 1.0, 1.0, 0.5, 0.2], steps)
    desired = mod2.impulse_responses([0.5, 0.2, 1], steps)
    assert_allclose(actual[:, 0], -0.9 * desired)
    assert_allclose(actual[:, 1], 0.8 * desired)

    # DFM, 3 series, VAR(2) factor, exog, error VAR
    mod = dynamic_factor.DynamicFactor(
        rs.normal(size=(steps, 3)),
        k_factors=2,
        factor_order=2,
        exog=exog,
        error_order=2,
        error_var=True,
        enforce_stationarity=False,
    )
    loadings = np.array([[0.9, -0.3], [0.4, 0.7], [-0.6, 0.2]])
    factor_ar1 = np.array([[0.5, 0.1], [-0.2, 0.3]])
    factor_ar2 = np.array([[0.1, -0.15], [0.05, 0.2]])
    error_ar1 = np.array([[0.4, 0.1, -0.1], [0.0, 0.3, 0.2], [0.1, -0.2, 0.25]])
    error_ar2 = np.array([[0.1, 0.0, 0.05], [-0.1, 0.2, 0.0], [0.05, 0.1, -0.1]])
    values = dict.fromkeys(mod.param_names, 1.0)
    for i, series in enumerate(["y1", "y2", "y3"]):
        for j, factor in enumerate(["f1", "f2"]):
            values[f"loading.{factor}.{series}"] = loadings[i, j]
        for j, other in enumerate(["y1", "y2", "y3"]):
            values[f"L1.e({other}).e({series})"] = error_ar1[i, j]
            values[f"L2.e({other}).e({series})"] = error_ar2[i, j]
    for i, eq in enumerate(["f1", "f2"]):
        for j, factor in enumerate(["f1", "f2"]):
            values[f"L1.{factor}.{eq}"] = factor_ar1[i, j]
            values[f"L2.{factor}.{eq}"] = factor_ar2[i, j]
    params = [values[name] for name in mod.param_names]

    def var_ma(ar1, ar2):
        # MA(inf) representation of a VAR(2)
        psi = [np.eye(len(ar1)), ar1]
        for h in range(2, steps + 1):
            psi.append(ar1 @ psi[h - 1] + ar2 @ psi[h - 2])
        return np.array(psi)

    # the first 2 shocks are factor shocks, the next 3 are error shocks
    factor_ma = var_ma(factor_ar1, factor_ar2)
    error_ma = var_ma(error_ar1, error_ar2)
    # atol: responses that are zero up to rounding
    for impulse in [0, 1]:
        actual = mod.impulse_responses(params, steps, impulse=impulse)
        desired = factor_ma[:, :, impulse] @ loadings.T
        assert_allclose(actual, desired, rtol=1e-12, atol=1e-15)
    actual = mod.impulse_responses(params, steps, impulse=3)
    assert_allclose(actual, error_ma[:, :, 1], rtol=1e-12, atol=1e-15)


def test_time_varying_ssm():
    # Create an ad-hoc time-varying model
    mod = sarimax.SARIMAX([0] * 11, order=(1, 0, 0))
    mod.update([0.5, 1.0])
    T = np.zeros((1, 1, 11))
    T[..., :5] = 0.5
    T[..., 5:] = 0.2
    mod["transition"] = T

    irfs = mod.ssm.impulse_responses()
    desired = np.cumprod(np.r_[1, [0.5] * 4, [0.2] * 5]).reshape(10, 1)
    assert_allclose(irfs, desired)


class TVSS(mlemodel.MLEModel):
    """
    Time-varying state space model for testing

    This creates a state space model with randomly generated time-varying
    system matrices.

    Uses a fixed RandomState. Modification needed for more general purpose use.
    """

    def __init__(self, endog, _k_states=None):
        k_states = 2
        k_posdef = 2
        # Allow subcasses to add additional states
        if _k_states is None:
            _k_states = k_states
        super().__init__(
            endog, k_states=_k_states, k_posdef=k_posdef, initialization="diffuse"
        )
        rs = np.random.RandomState(2867611)
        self["obs_intercept"] = rs.normal(size=(self.k_endog, self.nobs))
        self["design"] = np.zeros((self.k_endog, self.k_states, self.nobs))
        self["transition"] = np.zeros((self.k_states, self.k_states, self.nobs))
        self["selection"] = np.zeros((self.k_states, self.ssm.k_posdef, self.nobs))
        self["design", :, :k_states, :] = rs.normal(
            size=(self.k_endog, k_states, self.nobs)
        )
        # For the transition matrices, enforce eigenvalues not too far outside
        # unit circle. Otherwise, the random draws will often lead to large
        # eigenvalues that cause the covariance matrices to blow up to huge
        # values during long periods of missing data, which leads to numerical
        # problems and essentially spurious test failures
        D = [np.diag(d) for d in rs.uniform(-1.1, 1.1, size=(self.nobs, k_states))]
        Q = ortho_group.rvs(k_states, size=self.nobs, random_state=rs)
        self["transition", :k_states, :k_states, :] = (
            Q @ D @ Q.transpose(0, 2, 1)
        ).transpose(1, 2, 0)
        self["selection", :k_states, :, :] = rs.normal(
            size=(k_states, self.ssm.k_posdef, self.nobs)
        )

        # Need to make sure the covariances are positive definite
        H05 = rs.normal(size=(self.k_endog, self.k_endog, self.nobs))
        Q05 = rs.normal(size=(self.ssm.k_posdef, self.ssm.k_posdef, self.nobs))
        H = np.zeros_like(H05)
        Q = np.zeros_like(Q05)
        for t in range(self.nobs):
            H[..., t] = np.dot(H05[..., t], H05[..., t].T)
            Q[..., t] = np.dot(Q05[..., t], Q05[..., t].T)
        self["obs_cov"] = H
        self["state_cov"] = Q

    def clone(self, endog, exog=None, **kwargs):
        mod = self.__class__(endog, **kwargs)

        for key in self.ssm.shapes.keys():
            if key in ["obs", "state_intercept"]:
                continue
            n = min(self.nobs, mod.nobs)
            mod[key, ..., :n] = self.ssm[key, ..., :n]

        return mod


def test_time_varying_in_sample():
    mod = TVSS(np.zeros((10, 2)))

    # Compute the max number of in-sample IRFs
    irfs = mod.impulse_responses([], steps=mod.nobs - 1)
    # Compute the same thing, but now with explicit anchor argument
    irfs_anchor = mod.impulse_responses([], steps=mod.nobs - 1, anchor=0)

    # Cumulative IRFs
    cirfs = mod.impulse_responses([], steps=mod.nobs - 1, cumulative=True)
    # Orthogonalized IRFs
    oirfs = mod.impulse_responses([], steps=mod.nobs - 1, orthogonalized=True)
    # Cumulative, orthogonalized IRFs
    coirfs = mod.impulse_responses(
        [], steps=mod.nobs - 1, cumulative=True, orthogonalized=True
    )

    # Compute IRFs manually
    Z = mod["design"]
    T = mod["transition"]
    R = mod["selection"]
    Q = mod["state_cov", ..., 0]
    L = np.linalg.cholesky(Q)

    desired_irfs = np.zeros((mod.nobs - 1, 2)) * np.nan
    desired_oirfs = np.zeros((mod.nobs - 1, 2)) * np.nan
    tmp = R[..., 0]
    for i in range(1, mod.nobs):
        desired_irfs[i - 1] = Z[:, :, i].dot(tmp)[:, 0]
        desired_oirfs[i - 1] = Z[:, :, i].dot(tmp).dot(L)[:, 0]
        tmp = T[:, :, i].dot(tmp)

    assert_allclose(irfs, desired_irfs)
    assert_allclose(irfs_anchor, desired_irfs)

    assert_allclose(cirfs, np.cumsum(desired_irfs, axis=0))
    assert_allclose(oirfs, desired_oirfs)
    assert_allclose(coirfs, np.cumsum(desired_oirfs, axis=0))


def test_time_varying_out_of_sample():
    rs = np.random.RandomState(2867611)
    mod = TVSS(np.zeros((10, 2)))

    # Compute all in-sample IRFs and also one out-of-sample IRF
    new_Z = rs.normal(size=mod["design", :, :, -1].shape)
    new_T = rs.normal(size=mod["transition", :, :, -1].shape)
    irfs = mod.impulse_responses(
        [], steps=mod.nobs, design=new_Z[:, :, None], transition=new_T[:, :, None]
    )
    # Compute the same thing, but now with explicit anchor argument
    irfs_anchor = mod.impulse_responses(
        [],
        steps=mod.nobs,
        anchor=0,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
    )

    # Cumulative IRFs
    cirfs = mod.impulse_responses(
        [],
        steps=mod.nobs,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
        cumulative=True,
    )
    # Orthogonalized IRFs
    oirfs = mod.impulse_responses(
        [],
        steps=mod.nobs,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
        orthogonalized=True,
    )
    # Cumulative, orthogonalized IRFs
    coirfs = mod.impulse_responses(
        [],
        steps=mod.nobs,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
        cumulative=True,
        orthogonalized=True,
    )

    # Compute IRFs manually
    Z = mod["design"]
    T = mod["transition"]
    R = mod["selection"]
    Q = mod["state_cov", ..., 0]
    L = np.linalg.cholesky(Q)

    desired_irfs = np.zeros((mod.nobs, 2)) * np.nan
    desired_oirfs = np.zeros((mod.nobs, 2)) * np.nan
    tmp = R[..., 0]
    for i in range(1, mod.nobs):
        desired_irfs[i - 1] = Z[:, :, i].dot(tmp)[:, 0]
        desired_oirfs[i - 1] = Z[:, :, i].dot(tmp).dot(L)[:, 0]
        tmp = T[:, :, i].dot(tmp)
    desired_irfs[mod.nobs - 1] = new_Z.dot(tmp)[:, 0]
    desired_oirfs[mod.nobs - 1] = new_Z.dot(tmp).dot(L)[:, 0]

    assert_allclose(irfs, desired_irfs)
    assert_allclose(irfs_anchor, desired_irfs)

    assert_allclose(cirfs, np.cumsum(desired_irfs, axis=0))
    assert_allclose(oirfs, desired_oirfs)
    assert_allclose(coirfs, np.cumsum(desired_oirfs, axis=0))


def test_time_varying_in_sample_anchored():
    mod = TVSS(np.zeros((10, 2)))

    # Compute the max number of in-sample IRFs
    anchor = 2
    irfs = mod.impulse_responses([], steps=mod.nobs - 1 - anchor, anchor=anchor)

    # Cumulative IRFs
    cirfs = mod.impulse_responses(
        [], steps=mod.nobs - 1 - anchor, anchor=anchor, cumulative=True
    )
    # Orthogonalized IRFs
    oirfs = mod.impulse_responses(
        [], steps=mod.nobs - 1 - anchor, anchor=anchor, orthogonalized=True
    )
    # Cumulative, orthogonalized IRFs
    coirfs = mod.impulse_responses(
        [],
        steps=mod.nobs - 1 - anchor,
        anchor=anchor,
        cumulative=True,
        orthogonalized=True,
    )

    # Compute IRFs manually
    Z = mod["design"]
    T = mod["transition"]
    R = mod["selection"]
    Q = mod["state_cov", ..., anchor]
    L = np.linalg.cholesky(Q)

    desired_irfs = np.zeros((mod.nobs - anchor - 1, 2)) * np.nan
    desired_oirfs = np.zeros((mod.nobs - anchor - 1, 2)) * np.nan
    tmp = R[..., anchor]
    for i in range(1, mod.nobs - anchor):
        desired_irfs[i - 1] = Z[:, :, i + anchor].dot(tmp)[:, 0]
        desired_oirfs[i - 1] = Z[:, :, i + anchor].dot(tmp).dot(L)[:, 0]
        tmp = T[:, :, i + anchor].dot(tmp)

    assert_allclose(irfs, desired_irfs)

    assert_allclose(cirfs, np.cumsum(desired_irfs, axis=0))
    assert_allclose(oirfs, desired_oirfs)
    assert_allclose(coirfs, np.cumsum(desired_oirfs, axis=0))


def test_time_varying_out_of_sample_anchored():
    mod = TVSS(np.zeros((10, 2)))

    # Compute all in-sample IRFs and also one out-of-sample IRF
    anchor = 2

    new_Z = mod["design", :, :, -1]
    new_T = mod["transition", :, :, -1]
    irfs = mod.impulse_responses(
        [],
        steps=mod.nobs - anchor,
        anchor=anchor,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
    )

    # Cumulative IRFs
    cirfs = mod.impulse_responses(
        [],
        steps=mod.nobs - anchor,
        anchor=anchor,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
        cumulative=True,
    )
    # Orthogonalized IRFs
    oirfs = mod.impulse_responses(
        [],
        steps=mod.nobs - anchor,
        anchor=anchor,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
        orthogonalized=True,
    )
    # Cumulative, orthogonalized IRFs
    coirfs = mod.impulse_responses(
        [],
        steps=mod.nobs - anchor,
        anchor=anchor,
        design=new_Z[:, :, None],
        transition=new_T[:, :, None],
        cumulative=True,
        orthogonalized=True,
    )

    # Compute IRFs manually
    Z = mod["design"]
    T = mod["transition"]
    R = mod["selection"]
    Q = mod["state_cov", ..., anchor]
    L = np.linalg.cholesky(Q)

    desired_irfs = np.zeros((mod.nobs - anchor, 2)) * np.nan
    desired_oirfs = np.zeros((mod.nobs - anchor, 2)) * np.nan
    tmp = R[..., anchor]
    for i in range(1, mod.nobs - anchor):
        desired_irfs[i - 1] = Z[:, :, i + anchor].dot(tmp)[:, 0]
        desired_oirfs[i - 1] = Z[:, :, i + anchor].dot(tmp).dot(L)[:, 0]
        tmp = T[:, :, i + anchor].dot(tmp)
    desired_irfs[mod.nobs - anchor - 1] = new_Z.dot(tmp)[:, 0]
    desired_oirfs[mod.nobs - anchor - 1] = new_Z.dot(tmp).dot(L)[:, 0]

    assert_allclose(irfs, desired_irfs)

    assert_allclose(cirfs, np.cumsum(desired_irfs, axis=0))
    assert_allclose(oirfs, desired_oirfs)
    assert_allclose(coirfs, np.cumsum(desired_oirfs, axis=0))


def test_time_varying_out_of_sample_anchored_end():
    rs = np.random.RandomState(2867611)
    mod = TVSS(np.zeros((10, 2)))

    # Cannot compute the any in-sample IRFs when anchoring at the end
    with pytest.raises(ValueError, match="Model has time-varying"):
        mod.impulse_responses([], steps=2, anchor="end")

    # Compute two out-of-sample IRFs
    new_Z = rs.normal(size=mod["design", :, :, -2:].shape)
    new_T = rs.normal(size=mod["transition", :, :, -2:].shape)
    irfs = mod.impulse_responses(
        [], steps=2, anchor="end", design=new_Z, transition=new_T
    )

    # Cumulative IRFs
    cirfs = mod.impulse_responses(
        [], steps=2, anchor="end", design=new_Z, transition=new_T, cumulative=True
    )
    # Orthogonalized IRFs
    oirfs = mod.impulse_responses(
        [], steps=2, anchor="end", design=new_Z, transition=new_T, orthogonalized=True
    )
    # Cumulative, orthogonalized IRFs
    coirfs = mod.impulse_responses(
        [],
        steps=2,
        anchor="end",
        design=new_Z,
        transition=new_T,
        cumulative=True,
        orthogonalized=True,
    )

    # Compute IRFs manually
    R = mod["selection"]
    Q = mod["state_cov", ..., -1]
    L = np.linalg.cholesky(Q)

    desired_irfs = np.zeros((2, 2)) * np.nan
    desired_oirfs = np.zeros((2, 2)) * np.nan
    # desired[0] = 0
    # Z_{T+1} R_T
    tmp = R[..., -1]
    desired_irfs[0] = new_Z[:, :, 0].dot(tmp)[:, 0]
    desired_oirfs[0] = new_Z[:, :, 0].dot(tmp).dot(L)[:, 0]
    # T_{T+1} R_T
    tmp = new_T[..., 0].dot(tmp)
    # Z_{T+2} T_{T+1} R_T
    desired_irfs[1] = new_Z[:, :, 1].dot(tmp)[:, 0]
    desired_oirfs[1] = new_Z[:, :, 1].dot(tmp).dot(L)[:, 0]

    assert_allclose(irfs, desired_irfs)

    assert_allclose(cirfs, np.cumsum(desired_irfs, axis=0))
    assert_allclose(oirfs, desired_oirfs)
    assert_allclose(coirfs, np.cumsum(desired_oirfs, axis=0))


def test_pandas_univariate_rangeindex():
    # Impulse responses have RangeIndex
    endog = pd.Series(np.zeros(1))
    mod = sarimax.SARIMAX(endog)
    res = mod.filter([0.5, 1.0])

    actual = res.impulse_responses(2)
    desired = pd.Series([1.0, 0.5, 0.25])
    assert_allclose(res.impulse_responses(2), desired)
    assert_(actual.index.equals(desired.index))


def test_pandas_univariate_dateindex():
    # Impulse responses still have RangeIndex (i.e., aren't wrapped with dates)
    ix = pd.date_range(start="2000", periods=1, freq="ME")
    endog = pd.Series(np.zeros(1), index=ix)
    mod = sarimax.SARIMAX(endog)
    res = mod.filter([0.5, 1.0])

    actual = res.impulse_responses(2)
    desired = pd.Series([1.0, 0.5, 0.25])
    assert_allclose(res.impulse_responses(2), desired)
    assert_(actual.index.equals(desired.index))


def test_pandas_multivariate_rangeindex():
    # Impulse responses have RangeIndex
    endog = pd.DataFrame(np.zeros((1, 2)))
    mod = varmax.VARMAX(endog, trend="n")
    res = mod.filter([0.5, 0.0, 0.0, 0.2, 1.0, 0.0, 1.0])

    actual = res.impulse_responses(2)
    desired = pd.DataFrame([[1.0, 0.5, 0.25], [0.0, 0.0, 0.0]]).T
    assert_allclose(actual, desired)
    assert_(actual.index.equals(desired.index))


def test_pandas_multivariate_dateindex():
    # Impulse responses still have RangeIndex (i.e., aren't wrapped with dates)
    ix = pd.date_range(start="2000", periods=1, freq="ME")
    endog = pd.DataFrame(np.zeros((1, 2)), index=ix)
    mod = varmax.VARMAX(endog, trend="n")
    res = mod.filter([0.5, 0.0, 0.0, 0.2, 1.0, 0.0, 1.0])

    actual = res.impulse_responses(2)
    desired = pd.DataFrame([[1.0, 0.5, 0.25], [0.0, 0.0, 0.0]]).T
    assert_allclose(actual, desired)
    assert_(actual.index.equals(desired.index))


def test_pandas_anchor():
    # Test that anchor with dates works
    ix = pd.date_range(start="2000", periods=10, freq="ME")
    endog = pd.DataFrame(np.zeros((10, 2)), index=ix)
    mod = TVSS(endog)
    res = mod.filter([])

    desired = res.impulse_responses(2, anchor=1)

    # Anchor to date
    actual = res.impulse_responses(2, anchor=ix[1])
    assert_allclose(actual, desired)
    assert_(actual.index.equals(desired.index))

    # Anchor to negative index
    actual = res.impulse_responses(2, anchor=-9)
    assert_allclose(actual, desired)
    assert_(actual.index.equals(desired.index))


class BivariateSSM(mlemodel.MLEModel):
    # Two observed series and two states with a non-diagonal design,
    # transition and selection, and no parameters
    def __init__(self):
        super().__init__(np.zeros((10, 2)), k_states=2, k_posdef=2)
        self["design"] = np.array([[1.0, 0.2], [0.3, 1.0]])
        self["transition"] = np.array([[0.5, 0.1], [0.2, 0.3]])
        self["selection"] = np.array([[1.0, 0.0], [0.4, 1.0]])
        self["state_cov"] = np.eye(2)
        self["obs_cov"] = np.eye(2)
        self.ssm.initialize_known(np.zeros(2), np.eye(2))


def _bivariate_irf(impulse, steps):
    # Z T^h R e_j for h = 0, ..., steps
    mod = BivariateSSM()
    design, transition = mod["design"], mod["transition"]
    shock = mod["selection"][:, impulse]
    return np.array(
        [design @ np.linalg.matrix_power(transition, h) @ shock for h in range(steps + 1)]
    )


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8])
@pytest.mark.parametrize("impulse", [0, 1])
def test_impulse_numpy_integer(dtype, impulse):
    # A NumPy integer selects the state innovation, as a Python int does
    desired = _bivariate_irf(impulse, 3)
    mod = BivariateSSM()
    actual = mod.ssm.impulse_responses(steps=3, impulse=dtype(impulse))
    assert_allclose(actual, desired, rtol=1e-12)
    res = mod.filter([])
    actual = res.impulse_responses(steps=3, impulse=dtype(impulse))
    assert_allclose(actual, desired, rtol=1e-12)
    assert_allclose(mod.ssm.impulse_responses(steps=3, impulse=impulse), desired, rtol=1e-12)


@pytest.mark.parametrize("impulse", [True, np.int64(2), np.int64(-1)])
def test_impulse_invalid_index(impulse):
    # A bool is not an index (as on earlier versions it is read as a vector),
    # and an index must select one of the state innovations
    mod = BivariateSSM()
    match = "Invalid impulse vector" if impulse is True else "Invalid value for `impulse`"
    with pytest.raises(ValueError, match=match):
        mod.ssm.impulse_responses(steps=3, impulse=impulse)


@pytest.mark.parametrize("direct", [True, False])
def test_impulse_responses_direct_deprecated(direct):
    mod = BivariateSSM()
    with pytest.warns(FutureWarning, match="direct is not used") as record:
        actual = mod.ssm.impulse_responses(steps=3, direct=direct)
    # The warning points to the caller
    assert record[0].filename == __file__
    assert_allclose(actual, _bivariate_irf(0, 3), rtol=1e-12)
    # No warning if direct is not given
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mod.ssm.impulse_responses(steps=3)


@pytest.mark.parametrize(
    "to_key", [int, np.int64, np.int32, np.array], ids=["int", "int64", "int32", "0d"]
)
def test_impulse_int_like_index(to_key):
    # A NumPy integer or a 0-d integer array is the index of the state
    # innovation, as an int is. A 0-d array raised a ValueError.
    endog = np.random.default_rng(20261126).standard_normal((50, 2))
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
    params = np.array([0.5, 0.1, -0.2, 0.3, 1.0, 0.2, 1.0])
    irfs = mod.impulse_responses(params, steps=3, impulse=to_key(1))
    # The responses of a VAR(1) to a unit innovation in variable 1: A^h e_1
    coefs = params[:4].reshape(2, 2)
    expected = [np.linalg.matrix_power(coefs, h)[:, 1] for h in range(4)]
    assert_allclose(irfs, np.array(expected), rtol=1e-12)


@pytest.mark.parametrize(
    "impulse", [True, np.True_, 1.0], ids=["True", "np.True_", "float"]
)
def test_impulse_bool_float_index(impulse):
    # A bool or a float is not the index of a state innovation, so it is
    # taken as an impulse vector, which has the wrong shape
    endog = np.random.default_rng(20261126).standard_normal((50, 2))
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
    params = np.array([0.5, 0.1, -0.2, 0.3, 1.0, 0.2, 1.0])
    with pytest.raises(ValueError, match="Invalid impulse vector"):
        mod.impulse_responses(params, steps=3, impulse=impulse)


@pytest.mark.parametrize(
    "impulse, scale",
    [([[1.0]], 1.0), (np.array([[2.0]]), 2.0), ([2.0], 2.0), (0, 1.0)],
    ids=["1x1", "1x1-scaled", "1d", "index"],
)
def test_impulse_vector_k_posdef_one(impulse, scale):
    # A custom impulse of shape (k_posdef, 1) was squeezed to 0-d and
    # rejected when k_posdef is 1
    phi = 0.5
    mod = sarimax.SARIMAX(np.zeros(20), order=(1, 0, 0))
    expected = scale * phi ** np.arange(5)
    irfs = mod.impulse_responses([phi, 4.0], steps=4, impulse=impulse)
    assert_allclose(irfs, expected, rtol=1e-12)
    # The state space representation returns one column for each endog
    mod.update([phi, 4.0])
    irfs = mod.ssm.impulse_responses(steps=4, impulse=impulse)
    assert_allclose(irfs, expected[:, None], rtol=1e-12)
    # The orthogonalized impulse is scaled by the standard deviation, 2
    irfs = mod.impulse_responses(
        [phi, 4.0], steps=4, impulse=impulse, orthogonalized=True
    )
    assert_allclose(irfs, 2 * expected, rtol=1e-12)
