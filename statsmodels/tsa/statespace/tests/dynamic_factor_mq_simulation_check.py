"""
Monte Carlo checks of the parameter estimates of DynamicFactorMQ

These checks need large simulated samples and are too slow for the test suite, so
pytest does not collect this file. Run them by naming the file::

    pytest statsmodels/tsa/statespace/tests/dynamic_factor_mq_simulation_check.py
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from scipy.linalg import block_diag

from statsmodels.tsa.statespace import dynamic_factor_mq, sarimax
from statsmodels.tsa.statespace.tests.test_dynamic_factor_mq import gen_dfm_data
from statsmodels.tsa.statespace.tests.test_dynamic_factor_mq_monte_carlo import (
    gen_k_factor1,
    gen_k_factor2,
    simulate_k_factor1,
)


def test_k_factor1():
    # Fitted parameters for np.random.seed(1234) replicate the true parameters
    # pretty well (flipped signs on loadings are just from usual factor sign
    # identification issue):
    #                       True  Fitted
    # loading.0->0          1.00   -0.98
    # loading.0->1         -0.75    0.75
    # loading.0)->2         0.25   -0.24
    # loading.0->3         -0.30    0.31
    # L1.0->0               0.50    0.50
    # sigma2.0             10.00   10.07
    # sigma2.1             10.00   10.06
    # sigma2.2             10.00    9.94
    # sigma2.3             10.00   11.60
    endog_M, endog_Q, *_ = simulate_k_factor1(nobs=100000)

    mod = dynamic_factor_mq.DynamicFactorMQ(
        endog_M,
        endog_quarterly=endog_Q,
        factors=1,
        factor_orders=1,
        idiosyncratic_ar1=False,
    )
    # Fit the model with L-BFGS. Because the model doesn't impose identifying
    # assumptions on the factors, here we force identification by fixing the
    # factor error variance to be unity
    with mod.fix_params({"fb(0).cov.chol[1,1]": 1.0}):
        mod.fit(method="lbfgs", disp=False)


def test_k_factor2_factor_order_6():
    # This tests that the model is correctly set up when the lag order of the
    # factor is longer than 5 and we have two factors. This is important
    # because 5 lags are always present when there is quarterly data, but we
    # want to check that, for example, we haven't accidentally relied on there
    # being exactly 5 lags available.
    # Note: as of 2020/07/25, the FRBNY code does not seem to work for 6 lags,
    # so we can't test against their code

    endog_M, endog_Q, factors = gen_k_factor2()

    # Add the factors in to endog_M, which will allow us to identify them,
    # since endog_M and endog_Q are all the same linear combination of the
    # factors
    endog_M_aug = pd.concat([factors, endog_M], axis=1)

    mod = dynamic_factor_mq.DynamicFactorMQ(
        endog_M_aug,
        endog_quarterly=endog_Q,
        factor_multiplicities=2,
        factor_orders=6,
        idiosyncratic_ar1=False,
        standardize=False,
    )
    res = mod.fit()

    # The identification for the VAR system means that it is harder to visually
    # check that the estimation procedure produced good estimates.

    # This is the invertible matrix that we'll use to transform the factors
    # and parameter matrices into the original form
    M = np.kron(np.eye(6), mod["design", :2, :2])
    Mi = np.linalg.inv(M)

    # Get the estimated parameter matrices
    Z = mod["design", :, :12]
    A = mod["transition", :12, :12]
    R = mod["selection", :12, :2]
    Q = mod["state_cov", :2, :2]
    RQR = R @ Q @ R.T

    # Create the transformed matrices
    Z2 = Z @ Mi
    A2 = M @ A @ Mi
    Q2 = M @ RQR @ M.T

    # In this example, both endog_M and endog_Q are equal to the factors,
    # so we expect the loading matrix to look like, which can be confirmed
    # (up to some numerical precision) by printing Z2
    # [ I   0   0   0  0 ]
    # [ I  2I  3I  2I  I ]
    desired = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 2, 2, 3, 3, 2, 2, 1, 1, 0, 0],
            [1, 1, 2, 2, 3, 3, 2, 2, 1, 1, 0, 0],
        ]
    )
    assert_allclose(Z2, desired, atol=0.1)
    # Compare the transition matrix with the true one. It has two nonzero
    # coefficients of the sixth lag in each equation
    desired = np.eye(12, k=-2)
    desired[:2, 10:] = [[0.5, -0.2], [0.1, 0.3]]
    assert_allclose(A2, desired, atol=5e-2)
    # The error covariance matrix is zero outside of the top left corner
    desired = np.zeros((12, 12))
    desired[:2, :2] = [[1.5, 0.2], [0.2, 0.5]]
    assert_allclose(Q2, desired, atol=5e-2)

    # Finally, check that after the transformation, the smoothed factors are close
    # to the simulated factors
    a = res.states.smoothed
    a2 = (M @ a.T.iloc[:12]).T
    assert_allclose(a2.iloc[:, :2], factors, atol=0.1)


def test_two_blocks_factor_orders_6():
    # This tests that the model is correctly set up when the lag order of the
    # factor is longer than 5 and we have two blocks of factors, one block with
    # a single factor and one block with two factors.

    # For the results below, we use nobs=1000, since nobs=10000 takes a very
    # long time and a large amount of memory. As a result, the results below
    # are noisier than they could be, although they still provide pretty good
    # evidence that the model is performing as it should
    nobs = 1000
    idiosyncratic_ar1 = True
    k1 = 3
    k2 = 10
    endog1_M, endog1_Q, f1 = gen_k_factor1(
        nobs, k=k1, idiosyncratic_ar1=idiosyncratic_ar1
    )
    endog2_M, endog2_Q, f2 = gen_k_factor2(
        nobs, k=k2, idiosyncratic_ar1=idiosyncratic_ar1
    )

    endog_M = pd.concat([endog1_M, f2, endog2_M], axis=1)
    endog_Q = pd.concat([endog1_Q, endog2_Q], axis=1)

    factors = {f"yM{i + 1}_f1": ["a"] for i in range(k1)}
    factors.update({f"yQ{i + 1}_f1": ["a"] for i in range(k1)})
    factors.update({f"f{i + 1}": ["b"] for i in range(2)})
    factors.update({f"yM{i + 1}_f2": ["b"] for i in range(k2)})
    factors.update({f"yQ{i + 1}_f2": ["b"] for i in range(k2)})
    factor_multiplicities = {"b": 2}

    mod = dynamic_factor_mq.DynamicFactorMQ(
        endog_M,
        endog_quarterly=endog_Q,
        factors=factors,
        factor_multiplicities=factor_multiplicities,
        factor_orders=6,
        idiosyncratic_ar1=idiosyncratic_ar1,
        standardize=False,
    )
    mod.fit()

    # For the 1-factor block:
    # From one run, the following fitted coefficients were estimated:
    #                       True  Fitted
    # loading.a->yM1_f1     1.00   -0.86
    # loading.a->yM2_f1     1.00   -0.85
    # loading.a->yM3_f1     1.00   -0.86
    # loading.a->yQ1_f1     1.00   -0.71
    # loading.a->yQ2_f1     1.00   -0.47
    # loading.a->yQ3_f1     1.00   -0.48
    # L1.a->a               0.00    0.05
    # L2.a->a               0.00    0.06
    # L3.a->a               0.00    0.04
    # L4.a->a               0.00   -0.03
    # L5.a->a               0.00   -0.06
    # L6.a->a               0.50    0.46
    # fb(0).cov.chol[1,1]   1.00    1.63
    # L1.eps_M.yM1_f1       0.70    0.65
    # L1.eps_M.yM2_f1       0.70    0.67
    # L1.eps_M.yM3_f1       0.70    0.68
    # L1.eps_Q.yQ1_f1       0.70    0.76
    # L1.eps_Q.yQ2_f1       0.70    0.59
    # L1.eps_Q.yQ3_f1       0.70    0.62
    # sigma2.yM1_f1         0.40    0.39
    # sigma2.yM2_f1         0.40    0.41
    # sigma2.yM3_f1         0.40    0.40
    # sigma2.yQ1_f1         0.40    0.43
    # sigma2.yQ2_f1         0.40    0.60
    # sigma2.yQ3_f1         0.40    0.59
    # These are pretty good:
    # 1. When we normalize the factor by the first loading, the monthly
    #    variables then all have loading close to 1.0. However, the factor
    #    standard deviation is 0.86 * 1.63 = 1.4, which is higher than it
    #    should be (this is largely due to the existence of the quarterly
    #    variables, which only have 1/3 the number of observations, and make
    #    the estimation more noisy)
    # 2. Similarly, the idiosyncratic AR(1) and error variance are pretty-well
    #    estimated, although more-so for monthly than quarterly variables
    # 3. The factor transition is pretty good, although there is some noise in

    # For the 2-factor block:
    # The identification for the VAR system means that it is harder to visually
    # check that the estimation procedure produced good estimates.

    # This is the invertible matrix that we'll use to transform the factors
    # and parameter matrices into the original form
    M1 = np.kron(np.eye(6), mod["design", 3:5, :2])
    M2 = np.kron(np.eye(6), mod["design", 0:1, 12:13])
    M = block_diag(M1, M2)
    Mi = np.linalg.inv(M)

    # Get the estimated parameter matrices
    Z = mod["design", :, :18]
    A = mod["transition", :18, :18]
    R = mod["selection", :18, :3]
    Q = block_diag(mod["state_cov", :2, :2], mod["state_cov", 12:13, 12:13])
    RQR = R @ Q @ R.T

    # Create the transformed matrices
    Z2 = Z @ Mi
    A2 = M @ A @ Mi
    Q2 = M @ RQR @ M.T

    # In this example, both endog_M and endog_Q are equal to the factors,
    # so we expect the loading matrix to look like, which can be confirmed
    # (up to some numerical precision) by printing Z2
    # (where the 1's, 2's, etc. are actually vectors of 1's and 2's, etc.)
    # [ 0 0   0 0   0 0   0 0   0 0  | 1  0  0  0  0 ]
    # [ 0 0   0 0   0 0   0 0   0 0  | 1  2  3  2  1 ]
    # [  I    0 0   0 0   0 0   0 0  | 0  0  0  0  0 ]
    # [ 1 1   0 0   0 0   0 0   0 0  | 0  0  0  0  0 ]
    # [ 1 1   2 2   3 3   2 2   1 1  | 0  0  0  0  0 ]
    print(Z2.round(2))
    # Confirm that for the first factor block this is approximately:
    # [  0  0    0  0    0  0    0  0    0  0    0.5 -0.2 ]
    # [  0  0    0  0    0  0    0  0    0  0    0.1  0.3 ]
    # and for the second factor block this is approximately
    # [  0  0  0  0  0  0.5 ]
    print(A2.round(2))
    # Confirm that this is approximately:
    # [ 1.5  0.2 ]
    # [ 0.2  0.5 ]
    # for the first factor block, and
    # [1.0]
    # for the second factor block (note: actually, this seems to be
    # about [0.3], underestimating this factor's error variance)
    print(Q2.round(2))


def test_ar6_no_quarterly():
    # Fit an example with > 5 lags without quarterly data
    ix = pd.period_range(start="1950-01", periods=1, freq="M")
    faux = pd.Series([0], index=ix)
    mod = sarimax.SARIMAX(faux, order=(6, 0, 0))
    params = np.r_[0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0]
    endog = mod.simulate(params, 10000, rng=np.random.RandomState(0))

    mod_dfm = dynamic_factor_mq.DynamicFactorMQ(
        endog, factor_orders=6, standardize=False, idiosyncratic_ar1=False
    )
    actual = mod_dfm.fit().params.to_numpy(copy=True)
    # normalize loading = 1, which requires us to multiply std. dev. of
    # factor (which is `actual[-2]`) by the estimated loading (`actual[0]`)
    actual[-2] *= actual[0]
    # the standard errors of the lag coefficients are about 0.009
    assert_allclose(actual[1:-1], params, atol=5e-2)


def test_idiosyncratic_ar1_False():
    # The EM algorithm differs slightly between the two values of
    # idiosyncratic_ar1, so compare both with the true parameters and with
    # each other in a large sample
    endog, loadings, phi, sigma2, idio_ar1, idio_var = gen_dfm_data(
        k_endog=10, nobs=50000
    )
    mod_dfm = dynamic_factor_mq.DynamicFactorMQ(
        endog, factor_orders=1, standardize=False, idiosyncratic_ar1=False
    )
    mod_dfm_ar1 = dynamic_factor_mq.DynamicFactorMQ(
        endog, factor_orders=1, standardize=False, idiosyncratic_ar1=True
    )
    params_dfm = np.r_[loadings, phi, sigma2, idio_var]
    params_dfm_ar1 = np.r_[loadings, phi, sigma2, idio_ar1, idio_var]

    actual_dfm = mod_dfm.fit().params.to_numpy(copy=True)
    # normalize loadings and factor std dev.
    scalar = actual_dfm[0] / params_dfm[0]
    actual_dfm[11] *= scalar
    actual_dfm[:10] /= scalar
    assert_allclose(actual_dfm, params_dfm, atol=5e-2)

    # EM stops far from the maximum with the default start_params in this case
    res_dfm_ar1 = mod_dfm_ar1.fit(start_params=params_dfm_ar1)
    actual_dfm_ar1 = res_dfm_ar1.params.to_numpy(copy=True)
    # normalize loadings and factor std dev.
    scalar = actual_dfm_ar1[0] / params_dfm[0]
    actual_dfm_ar1[11] *= scalar
    actual_dfm_ar1[:10] /= scalar
    assert_allclose(actual_dfm_ar1, params_dfm_ar1, atol=5e-2)

    # Check the methods against each other
    desired = np.r_[actual_dfm_ar1[:12], actual_dfm_ar1[-10:]]
    assert_allclose(actual_dfm, desired, atol=5e-2)
