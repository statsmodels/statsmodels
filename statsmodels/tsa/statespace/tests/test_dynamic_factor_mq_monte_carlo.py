"""
Tests for the BM model with simulated data

These are regression tests against previously estimated values with small sample
sizes that can be run quickly for continuous integration. The slow large-sample
Monte Carlo tests are in dynamic_factor_mq_simulation_check.py.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace import (
    dynamic_factor,
    dynamic_factor_mq,
    sarimax,
    varmax,
)


def simulate_k_factor1(nobs=1000, rng=None):
    mod_sim = dynamic_factor.DynamicFactor(
        np.zeros((1, 4)), k_factors=1, factor_order=1, error_order=1
    )
    loadings = [1.0, -0.75, 0.25, -0.3, 0.5]
    p = np.r_[
        loadings[: mod_sim.k_endog],
        [10] * mod_sim.k_endog,
        0.5,
        [0.0] * mod_sim.k_endog,
    ]
    ix = pd.period_range(start="1935-01", periods=nobs, freq="M")
    endog = pd.DataFrame(mod_sim.simulate(p, nobs, rng=rng), index=ix)

    true = pd.Series(p, index=mod_sim.param_names)

    # Compute levels series (M and Q)
    ix = pd.period_range(
        start=endog.index[0] - 1, end=endog.index[-1], freq=endog.index.freq
    )
    levels_M = 1 + endog.reindex(ix) / 100
    levels_M.iloc[0] = 100
    levels_M = levels_M.cumprod()
    log_levels_M = np.log(levels_M) * 100
    # Recast to datetime and then back to period to resample
    log_levels_Q = np.log(levels_M)
    log_levels_Q.index = log_levels_Q.index.to_timestamp()
    log_levels_Q = log_levels_Q.resample("QE").sum().iloc[:-1] * 100
    log_levels_Q.index = log_levels_Q.index.to_period()

    # This is an alternative way to compute the quarterly levels
    # endog_M = endog.iloc[:, :3]
    # x = endog.iloc[:, 3:]
    # endog_Q = (x + 2 * x.shift(1) + 3 * x.shift(2) + 2 * x.shift(3) +
    #            x.shift(4)).resample('Q', convention='e').last().iloc[:-1] / 3
    # levels_Q = 1 + endog.iloc[:, 3:] / 100
    # levels_Q.iloc[0] = 100

    # Here is another alternative way to compute the quarterly levels
    # weights = np.array([1, 2, 3, 2, 1])
    # def func(x, weights):
    #     return np.sum(weights * x)
    # r = endog_M.rolling(5)
    # (r.apply(func, args=(weights,), raw=False).resample('Q', convention='e')
    #                                           .last().iloc[:-1].tail())

    # Compute the growth rate series that we'll actually run the model on
    endog_M = log_levels_M.iloc[:, :3].diff()
    endog_Q = log_levels_Q.iloc[:, 3:].diff()

    return endog_M, endog_Q, log_levels_M, log_levels_Q, true


def simulate_k_factors3_blocks2(nobs=1000, idiosyncratic_ar1=False, rng=None):
    # Simulate the first two factors
    if rng is None:
        rng = np.random.RandomState(328903)
    rs = rng
    ix = pd.period_range(start="2000-01", periods=1, freq="M")
    endog = pd.DataFrame(np.zeros((1, 2)), columns=["f1", "f2"], index=ix)
    mod_f_12 = varmax.VARMAX(endog, order=(1, 0), trend="n")
    params = [0.5, 0.1, -0.2, 0.9, 1.0, 0, 1.0]
    f_12 = mod_f_12.simulate(params, nobs, rng=rs)

    # Simulate the third factor
    endog = pd.Series([0], name="f3", index=ix)
    mod_f_3 = sarimax.SARIMAX(endog, order=(2, 0, 0))
    params = [0.7, 0.1, 1.0]
    f_3 = mod_f_3.simulate(params, nobs, rng=rs)

    # Combine the factors
    f = pd.concat([f_12, f_3], axis=1)

    # Observed variables
    k_endog = 8
    design = np.zeros((k_endog, 3))
    design[0] = [1.0, 1.0, 1.0]
    design[1] = [0.5, -0.8, 0.0]
    design[2] = [1.0, 0.0, 0.0]
    design[3] = [0.2, 0.0, -0.1]
    design[4] = [0.5, 0.0, 0.0]
    design[5] = [-0.2, 0.0, 0.0]
    design[6] = [1.0, 1.0, 1.0]
    design[7] = [-1.0, 0.0, 0.0]

    rho = np.array([0.5, 0.2, -0.1, 0.0, 0.4, 0.9, 0.05, 0.05])
    if not idiosyncratic_ar1:
        rho *= 0.0
    eps = np.array(
        [lfilter([1], [1, -rho[i]], rs.normal(size=nobs)) for i in range(k_endog)]
    )
    _endog = (design @ np.asarray(f).T).T + eps.T
    endog = pd.DataFrame(
        _endog, index=f.index, columns=[f"y{i + 1}" for i in range(k_endog)]
    )

    # True parameters
    tmp1 = design.ravel()
    tmp2 = np.linalg.cholesky(mod_f_12["state_cov"])
    tmp3 = rho if idiosyncratic_ar1 else []
    true = np.r_[
        tmp1[tmp1 != 0],
        mod_f_12["transition", :2, :].ravel(),
        mod_f_3["transition", :, 0],
        tmp2[np.tril_indices_from(tmp2)],
        mod_f_3["state_cov", 0, 0],
        tmp3,
        [1] * k_endog,
    ]

    # Compute levels series (M and Q)
    ix = pd.period_range(endog.index[0] - 1, endog.index[-1], freq="M")
    levels_M = 1 + endog.reindex(ix) / 100
    levels_M.iloc[0] = 100
    levels_M = levels_M.cumprod()
    log_levels_M = np.log(levels_M) * 100

    log_levels_Q = np.log(levels_M)
    log_levels_Q.index = log_levels_Q.index.to_timestamp()
    log_levels_Q = log_levels_Q.resample("QE").sum().iloc[:-1] * 100
    log_levels_Q.index = log_levels_Q.index.to_period()

    # Compute the growth rate series that we'll actually run the model on
    endog_M = log_levels_M.iloc[:, :7].diff().iloc[1:]
    endog_Q = log_levels_Q.iloc[:, 7:].diff().iloc[2:]

    # Specification
    factor_names = np.array(["global", "second", "third"])
    factors = {endog.columns[i]: factor_names[design[i] != 0] for i in range(k_endog)}

    factor_orders = {
        ("global", "second"): 1,
        "third": 2,
    }

    return (
        endog_M,
        endog_Q,
        log_levels_M,
        log_levels_Q,
        factors,
        factor_orders,
        true,
        f,
    )


def gen_k_factor1_nonstationary(
    nobs=1000,
    k=1,
    idiosyncratic_ar1=False,
    idiosyncratic_var=0.4,
    k_ar=1,
    rng=None,
):
    # Simulate univariate random walk
    if rng is None:
        rng = np.random.RandomState(328907)
    rs = rng
    ix = pd.period_range(start="1950-01", periods=1, freq="M")
    faux = pd.Series([0], index=ix)
    mod = sarimax.SARIMAX(faux, order=(k_ar, 0, 0), initialization="diffuse")

    params = np.r_[[0] * (k_ar - 1), [1.0001], 1.0]
    factor = mod.simulate(params, nobs, rng=rs)

    if idiosyncratic_ar1:
        mod_idio = sarimax.SARIMAX(faux, order=(1, 0, 0))
        endog = pd.concat(
            [
                factor + mod_idio.simulate([0.7, idiosyncratic_var], nobs, rng=rs)
                for i in range(2 * k)
            ],
            axis=1,
        )
    else:
        endog = pd.concat(
            [
                factor + rs.normal(scale=idiosyncratic_var**0.5, size=nobs)
                for i in range(2 * k)
            ],
            axis=1,
        )

    # Construct the quarterly variable
    levels_M = 1 + endog / 100
    levels_M.iloc[0] = 100
    levels_M = levels_M.cumprod()
    log_levels_M = np.log(levels_M) * 100

    log_levels_Q = np.log(levels_M)
    log_levels_Q.index = log_levels_Q.index.to_timestamp()
    log_levels_Q = log_levels_Q.resample("QE").sum().iloc[:-1] * 100
    log_levels_Q.index = log_levels_Q.index.to_period()

    # Compute the growth rate series that we'll actually run the model on
    endog_M = log_levels_M.diff().iloc[1:, :k]
    if k > 1:
        endog_M.columns = [f"yM{i + 1:d}_f1" for i in range(k)]
    else:
        endog_M.columns = ["yM_f1"]
    endog_Q = log_levels_Q.diff().iloc[1:, k:]
    if k > 1:
        endog_Q.columns = [f"yQ{i + 1:d}_f1" for i in range(k)]
    else:
        endog_Q.columns = ["yQ_f1"]

    return endog_M, endog_Q, factor


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_em_nonstationary():
    # Test that when the EM algorithm estimates non-stationary parameters, that
    # it warns the user and switches to a diffuse initialization.
    ix = pd.period_range(start="2000", periods=20, freq="M")
    endog_M = pd.Series(np.arange(20), index=ix, dtype=float)
    endog_M.iloc[10:12] += [0.4, -0.2]  # add in a little noise
    ix = pd.period_range(start="2000", periods=5, freq="Q")
    endog_Q = pd.Series(np.arange(5), index=ix)

    mod = dynamic_factor_mq.DynamicFactorMQ(
        endog_M,
        endog_quarterly=endog_Q,
        idiosyncratic_ar1=False,
        standardize=False,
        factors=["global"],
    )
    msg = (
        "Non-stationary parameters found at EM iteration 1, which is not"
        " compatible with stationary initialization. Initialization was"
        r' switched to diffuse for the following:  \["factor block:'
        r' \(\'global\',\)"\], and fitting was restarted.'
    )
    # maxiter=2 stops the EM algorithm before it converges
    msg_em = "EM reached maximum number of iterations"
    with pytest.warns(UserWarning, match=msg):
        with pytest.warns(ConvergenceWarning, match=msg_em):
            mod.fit(maxiter=2, em_initialization=False)


def gen_k_factor1(
    nobs=10000, k=1, idiosyncratic_ar1=False, idiosyncratic_var=0.4, k_ar=6, rng=None
):
    # Simulate univariate AR(6)
    if rng is None:
        rng = np.random.RandomState(328905)
    rs = rng
    ix = pd.period_range(start="1950-01", periods=1, freq="M")
    faux = pd.Series([0], index=ix)
    mod = sarimax.SARIMAX(faux, order=(k_ar, 0, 0))

    params = np.r_[[0] * (k_ar - 1), [0.5], 1.0]
    factor = mod.simulate(params, nobs, rng=rs)

    if idiosyncratic_ar1:
        mod_idio = sarimax.SARIMAX(faux, order=(1, 0, 0))
        endog = pd.concat(
            [
                factor + mod_idio.simulate([0.7, idiosyncratic_var], nobs, rng=rs)
                for i in range(2 * k)
            ],
            axis=1,
        )
    else:
        endog = pd.concat(
            [
                factor + rs.normal(scale=idiosyncratic_var**0.5, size=nobs)
                for i in range(2 * k)
            ],
            axis=1,
        )

    # Construct the quarterly variable
    levels_M = 1 + endog / 100
    levels_M.iloc[0] = 100
    levels_M = levels_M.cumprod()
    log_levels_M = np.log(levels_M) * 100

    log_levels_Q = np.log(levels_M)
    log_levels_Q.index = log_levels_Q.index.to_timestamp()
    log_levels_Q = log_levels_Q.resample("QE").sum().iloc[:-1] * 100
    log_levels_Q.index = log_levels_Q.index.to_period()

    # Compute the growth rate series that we'll actually run the model on
    endog_M = log_levels_M.diff().iloc[1:, :k]
    if k > 1:
        endog_M.columns = [f"yM{i + 1:d}_f1" for i in range(k)]
    else:
        endog_M.columns = ["yM_f1"]
    endog_Q = log_levels_Q.diff().iloc[1:, k:]
    if k > 1:
        endog_Q.columns = [f"yQ{i + 1:d}_f1" for i in range(k)]
    else:
        endog_Q.columns = ["yQ_f1"]

    return endog_M, endog_Q, factor


@pytest.mark.filterwarnings("ignore:Log-likelihood decreased")
def test_k_factor1_factor_order_6():
    # This tests that the model is correctly set up when the lag order of the
    # factor is longer than 5 and we have a single factor. This is important
    # because 5 lags are always present when there is quarterly data, but we
    # want to check that, for example, we haven't accidentally relied on there
    # being exactly 5 lags available.
    # Note: as of 2020/07/25, the FRBNY code does not seem to work for 6 lags,
    # so we can't test against their code
    # Note: the case with only 100 nobs leads to issues with the EM algorithm
    # and a decrease in the log-likelihood

    # There is a description of the results from
    # a run with nobs=10000 that are a better indication of the model finding
    # the correct parameters.

    endog_M, endog_Q, _ = gen_k_factor1(nobs=100, idiosyncratic_var=0.0)

    # Construct and fit the model
    mod = dynamic_factor_mq.DynamicFactorMQ(
        endog_M,
        endog_quarterly=endog_Q,
        factor_orders=6,
        idiosyncratic_ar1=False,
        standardize=False,
    )
    mod.fit()

    # From a run with 10000 observations, we get:
    # This results in the following fitted coefficients
    #                       True  Fitted
    # loading.0->y1         1.00    1.15
    # loading.0->y2         1.00    1.15
    # L1.0->0               0.00   -0.01
    # L2.0->0               0.00   -0.01
    # L3.0->0               0.00    0.01
    # L4.0->0               0.00    0.01
    # L5.0->0               0.00   -0.00
    # L6.0->0               0.50    0.50
    # fb(0).cov.chol[1,1]   1.00    0.87
    # sigma2.y1             0.00   -0.00
    # sigma2.y2             0.00    0.00
    #
    # Note that the fitted values are essentially exactly right, once we
    # account for the lack of factor identification. In particular, if we
    # normalize the loadings to one, then the estimated factor error variance
    # is (0.87 * 1.15)**2 = 1.0, as desired.


def gen_k_factor2(
    nobs=10000, k=2, idiosyncratic_ar1=False, idiosyncratic_var=0.4, k_ar=6
):
    # Simulate bivariate VAR(6) for the factor
    rs = np.random.RandomState(328913)
    ix = pd.period_range(start="1950-01", periods=1, freq="M")
    faux = pd.DataFrame([[0, 0]], index=ix, columns=["f1", "f2"])
    mod = varmax.VARMAX(faux, order=(k_ar, 0), trend="n")
    A = np.zeros((2, 2 * k_ar))
    A[:, -2:] = np.array([[0.5, -0.2], [0.1, 0.3]])
    Q = np.array([[1.5, 0.2], [0.2, 0.5]])
    L = np.linalg.cholesky(Q)
    params = np.r_[A.ravel(), L[np.tril_indices_from(L)]]

    # Simulate the factors
    factors = mod.simulate(params, nobs, rng=rs)

    # Add in the idiosyncratic part
    faux = pd.Series([0], index=ix)
    mod_idio = sarimax.SARIMAX(faux, order=(1, 0, 0))
    phi = [0.7, -0.2] if idiosyncratic_ar1 else [0, 0.0]
    tmp = factors.iloc[:, 0] + factors.iloc[:, 1]

    # Monthly variables
    endog_M = pd.concat([tmp.copy() for i in range(k)], axis=1)
    columns = []
    for i in range(k):
        endog_M.iloc[:, i] = endog_M.iloc[:, i] + mod_idio.simulate(
            [phi[0], idiosyncratic_var], nobs, rng=rs
        )
        columns += [f"yM{i + 1}_f2"]
    endog_M.columns = columns

    # Monthly versions of quarterly variables
    endog_Q_M = pd.concat([tmp.copy() for i in range(k)], axis=1)
    columns = []
    for i in range(k):
        endog_Q_M.iloc[:, i] = endog_Q_M.iloc[:, i] + mod_idio.simulate(
            [phi[0], idiosyncratic_var], nobs, rng=rs
        )
        columns += [f"yQ{i + 1}_f2"]
    endog_Q_M.columns = columns

    # Create quarterly versions of quarterly variables
    levels_M = 1 + endog_Q_M / 100
    levels_M.iloc[0] = 100
    levels_M = levels_M.cumprod()
    # log_levels_M = np.log(levels_M) * 100
    log_levels_Q = np.log(levels_M)
    log_levels_Q.index = log_levels_Q.index.to_timestamp()
    log_levels_Q = log_levels_Q.resample("QE").sum().iloc[:-1] * 100
    log_levels_Q.index = log_levels_Q.index.to_period()

    # Compute the quarterly growth rate series
    endog_Q = log_levels_Q.diff()

    return endog_M, endog_Q, factors


# These tests exist only to ensure that the simulation function
# runs without errors and returns a tuple as pandas and numpy evolve.
def test_simulate_k_factor1():
    # This test will simulate a 1-factor model and check that the
    # estimated parameters are reasonable.
    rng = np.random.default_rng(3283102)
    out = simulate_k_factor1(rng=rng)
    assert isinstance(out, tuple)


@pytest.mark.parametrize("idiosyncratic_ar1", [True, False])
def test_simulate_k_factors3_blocks2(idiosyncratic_ar1):
    # This test will simulate a 3-factor model and check that the
    # estimated parameters are reasonable.
    rng = np.random.default_rng(3283102)
    out = simulate_k_factors3_blocks2(idiosyncratic_ar1=idiosyncratic_ar1, rng=rng)
    assert isinstance(out, tuple)


@pytest.mark.parametrize("idiosyncratic_ar1", [True, False])
@pytest.mark.parametrize("idiosyncratic_var", [0.4, 3.0])
@pytest.mark.parametrize("k_ar", [1, 6])
def test_gen_k_factor1(idiosyncratic_ar1, idiosyncratic_var, k_ar):
    rng = np.random.default_rng(3283102)
    # The default of 10000 months from 1950 ends after 2262, which pandas 2
    # cannot convert to nanosecond timestamps
    out = gen_k_factor1(
        nobs=1000,
        rng=rng,
        idiosyncratic_ar1=idiosyncratic_ar1,
        idiosyncratic_var=idiosyncratic_var,
        k_ar=k_ar,
    )
    assert isinstance(out, tuple)


@pytest.mark.parametrize("idiosyncratic_ar1", [True, False])
@pytest.mark.parametrize("idiosyncratic_var", [0.4, 3.0])
@pytest.mark.parametrize("k_ar", [1, 6])
def test_gen_k_factor1_nonstationary(idiosyncratic_ar1, idiosyncratic_var, k_ar):
    rng = np.random.default_rng(3283102)
    out = gen_k_factor1_nonstationary(
        rng=rng,
        idiosyncratic_ar1=idiosyncratic_ar1,
        idiosyncratic_var=idiosyncratic_var,
        k_ar=k_ar,
    )
    assert isinstance(out, tuple)
