import copy
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.datasets.brockwell_davis_2002 import (
    dowj,
    lake,
    oshorts,
)
from statsmodels.tsa.arima.estimators.burg import burg
from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
from statsmodels.tsa.arima.estimators.innovations import (
    _innovations_arma,
    innovations,
    innovations_mle,
)
from statsmodels.tsa.arima_process import arma_acovf
from statsmodels.tsa.innovations.arma_innovations import arma_innovations
from statsmodels.tsa.statespace import sarimax
from statsmodels.tsa.stattools import acovf


@pytest.mark.low_precision("Test against Example 5.1.5 in Brockwell and Davis (2016)")
def test_brockwell_davis_example_515():
    # Difference and demean the series
    endog = dowj.diff().iloc[1:]

    # Innvations algorithm (MA)
    p = innovations(endog, ma_order=17, demean=True).parameters

    # First BD show the MA(2) coefficients resulting from the m=17 computations
    assert_allclose(p[17].ma_params[:2], [0.4269, 0.2704], atol=1e-4)
    assert_allclose(p[17].sigma2, 0.1122, atol=1e-4)

    # Then they separately show the full MA(17) coefficients
    desired = [
        0.4269,
        0.2704,
        0.1183,
        0.1589,
        0.1355,
        0.1568,
        0.1284,
        -0.0060,
        0.0148,
        -0.0017,
        0.1974,
        -0.0463,
        0.2023,
        0.1285,
        -0.0213,
        -0.2575,
        0.0760,
    ]
    assert_allclose(p[17].ma_params, desired, atol=1e-4)


def check_innovations_ma_itsmr(lake):
    # Test against R itsmr::ia; see results/results_innovations.R
    ia = innovations(lake, 10, demean=True).parameters

    desired = [
        1.0816255264,
        0.7781248438,
        0.5367164430,
        0.3291559246,
        0.3160039850,
        0.2513754550,
        0.2051536531,
        0.1441070313,
        0.3431868340,
        0.1827400798,
    ]
    assert_allclose(ia[10].ma_params, desired)

    # itsmr::ia returns the innovations algorithm estimate of the variance
    u, v = arma_innovations(
        np.array(lake) - np.mean(lake), ma_params=ia[10].ma_params, sigma2=1
    )
    desired_sigma2 = 0.4523684344
    assert_allclose(np.sum(u**2 / v) / len(u), desired_sigma2)


def test_innovations_ma_itsmr():
    # Note: apparently itsmr automatically demeans (there is no option to
    # control this)
    endog = lake.copy()

    check_innovations_ma_itsmr(endog)  # Pandas series
    check_innovations_ma_itsmr(endog.values)  # Numpy array
    check_innovations_ma_itsmr(endog.tolist())  # Python list


def test_innovations_demean():
    # With demean=False, the estimates use the sample autocovariances of the
    # series as given, gamma(h) = sum_t x_t x_{t+h} / n. For an MA(1), the
    # innovations algorithm gives theta_11 = gamma(1) / gamma(0) and
    # v_1 = gamma(0) * (1 - theta_11**2) (Brockwell and Davis, 2016,
    # Section 2.5.4)
    endog = lake.copy()  # mean is about 9
    x = endog.values
    nobs = len(x)
    gamma0 = x @ x / nobs
    gamma1 = x[1:] @ x[:-1] / nobs
    theta = gamma1 / gamma0

    p = innovations(endog, ma_order=1, demean=False).parameters
    assert_allclose(p[0].sigma2, gamma0)
    assert_allclose(p[1].ma_params, [theta])
    assert_allclose(p[1].sigma2, gamma0 * (1 - theta**2))

    # demean=True is the same computation on the demeaned series
    p_demean = innovations(endog, ma_order=1, demean=True).parameters
    desired = innovations(x - x.mean(), ma_order=1, demean=False).parameters
    assert_allclose(p_demean[1].params, desired[1].params)
    assert not np.allclose(p_demean[1].params, p[1].params)

    # The ARMA estimates use the same autocovariances
    p = innovations(endog, ar_order=1, ma_order=1, m=5, demean=False)
    desired = _innovations_arma(
        acovf(x, fft=True, demean=False), ar_order=1, ma_order=1, m=5
    )
    assert_allclose(p.parameters[-1].params, desired[-1].params)
    p_demean = innovations(endog, ar_order=1, ma_order=1, m=5, demean=True)
    assert not np.allclose(p_demean.parameters[-1].params, desired[-1].params)
    desired = innovations(x - x.mean(), ar_order=1, ma_order=1, m=5, demean=False)
    assert_allclose(p_demean.parameters[-1].params, desired.parameters[-1].params)


def test_innovations_ma_invalid():
    endog = np.arange(2)
    with pytest.raises(ValueError):
        innovations(endog, ma_order=2)
    with pytest.raises(ValueError):
        innovations(endog, ma_order=-1)
    with pytest.raises(ValueError):
        innovations(endog, ma_order=1.5)

    endog = np.arange(10)
    with pytest.raises(ValueError):
        innovations(endog, ma_order=[1, 3])


@pytest.mark.parametrize(
    "ar_params, ma_params",
    [
        ([0.5], [0.4]),
        ([0.5, -0.3], [0.4]),
        ([0.7], [-0.4, 0.25]),
        ([0.2, 0.3], []),
        ([], [0.6, 0.2]),
    ],
)
def test_innovations_arma_theoretical(ar_params, ma_params):
    # For a causal and invertible ARMA process, the innovations algorithm
    # applied to the autocovariances gives theta_{m,j} -> psi_j, the
    # coefficients of the MA(infinity) representation, and v_m -> sigma2 as
    # m grows. The equations of Brockwell and Davis (2016), section 5.1.3,
    # then hold exactly, so with a large m the true parameters are
    # recovered. The autocovariances are computed independently by
    # arma_acovf.
    ar_params = np.array(ar_params, dtype=float)
    ma_params = np.array(ma_params, dtype=float)
    acov = arma_acovf(np.r_[1, -ar_params], np.r_[1, ma_params], 300, sigma2=2.0)
    p = _innovations_arma(acov, len(ar_params), len(ma_params), m=200)[-1]

    assert_allclose(p.ar_params, ar_params, rtol=1e-10)
    assert_allclose(p.ma_params, ma_params, rtol=1e-10)
    assert_allclose(p.sigma2, 2.0, rtol=1e-10)


def test_innovations_arma_theoretical_overfit():
    # The autocovariances of an MA(1) process are zero beyond lag 1, so
    # theta_{m,j} = 0 for j > 1, and an ARMA(1, 1) model has phi = 0
    acov = arma_acovf([1], [1, 0.6], 50, sigma2=2.0)
    p = _innovations_arma(acov, 1, 1, m=40)[-1]
    assert_allclose(p.ar_params, [0], atol=1e-15)  # exact zero, see above
    assert_allclose(p.ma_params, [0.6], rtol=1e-10)
    assert_allclose(p.sigma2, 2.0, rtol=1e-10)


def check_innovations_arma_itsmr(endog):
    # Test against the coefficients theta_{m,j} of R itsmr::ia, with the ARMA
    # step of Brockwell and Davis (2016), section 5.1.3, computed in R; see
    # results/results_innovations_arma.R
    p = innovations(endog, ar_order=1, ma_order=1).parameters
    assert_allclose(p[1].ar_params, [0.7234364976])
    assert_allclose(p[1].ma_params, [0.3596418057])
    # The estimate of the variance is v_17, the same as for the MA(17) model
    v17 = innovations(endog, ma_order=17).parameters[17].sigma2
    assert_allclose(p[1].sigma2, v17)

    # itsmr reports the mean of the squared standardized one-step prediction
    # errors of the fitted model as the variance
    u, v = arma_innovations(
        np.asarray(endog) - np.mean(endog),
        ar_params=p[1].ar_params,
        ma_params=p[1].ma_params,
        sigma2=1,
    )
    assert_allclose(np.mean(u**2 / v), 0.475680222)

    p = innovations(endog, ar_order=2, ma_order=1, m=17).parameters
    assert_allclose(
        np.r_[p[1].ar_params, p[1].ma_params],
        [0.75102521032, -0.02988073619, 0.33205309296],
    )

    # Pure MA model with a given recursion level: itsmr::ia(lake, 2, m = 17)
    p = innovations(endog, ma_order=2, m=17).parameters
    assert_allclose(p[2].ma_params, [1.0830783033, 0.7835383743])
    assert_allclose(p[1].ma_params, p[2].ma_params[:1])
    assert_allclose(p[2].sigma2, v17)


def test_innovations_arma_itsmr():
    endog = lake.copy()

    check_innovations_arma_itsmr(endog)  # Pandas series
    check_innovations_arma_itsmr(endog.values)  # Numpy array
    check_innovations_arma_itsmr(endog.tolist())  # Python list


@pytest.mark.low_precision("Test against Example 5.1.5 in Brockwell and Davis (2016)")
def test_brockwell_davis_example_515_m():
    # The MA(2) estimates from the m=17 computations, see
    # test_brockwell_davis_example_515
    endog = dowj.diff().iloc[1:]

    p = innovations(endog, ma_order=2, m=17, demean=True).parameters
    assert_allclose(p[2].ma_params, [0.4269, 0.2704], atol=1e-4)
    assert_allclose(p[2].sigma2, 0.1122, atol=1e-4)


def test_innovations_arma_orders():
    # Element j holds the ARMA(p, j) estimates, all from the same MA(m) model
    endog = lake.copy()
    res = innovations(endog, ar_order=2, ma_order=2, m=17)
    assert_equal(res.other_results.spec.order, (2, 0, 2))
    assert_equal(len(res.parameters), 3)
    for j, p in enumerate(res.parameters):
        assert_equal(p.spec.order, (2, 0, j))
        desired = innovations(endog, ar_order=2, ma_order=j, m=17).parameters
        assert_allclose(p.params, desired[-1].params)

    # The AR(1) estimate is theta_{m,1}
    p = innovations(endog, ar_order=1, ma_order=0, m=5).parameters[0]
    theta = innovations(endog, ma_order=1, m=5).parameters[1]
    assert_allclose(p.ar_params, theta.ma_params)
    assert_allclose(p.sigma2, theta.sigma2)


def test_innovations_arma_default_m():
    endog = lake.copy()
    p = innovations(endog, ar_order=1, ma_order=1).parameters[-1]
    desired = innovations(endog, ar_order=1, ma_order=1, m=17).parameters[-1]
    assert_allclose(p.params, desired.params)

    # More than 17 parameters
    p = innovations(endog, ar_order=10, ma_order=8).parameters[-1]
    desired = innovations(endog, ar_order=10, ma_order=8, m=18).parameters[-1]
    assert_allclose(p.params, desired.params)

    # Short series: m = nobs - 1
    p = innovations(endog[:10], ar_order=1, ma_order=1).parameters[-1]
    desired = innovations(endog[:10], ar_order=1, ma_order=1, m=9).parameters[-1]
    assert_allclose(p.params, desired.params)


def test_innovations_arma_invalid():
    endog = lake.copy()
    with pytest.raises(ValueError, match="non-consecutive AR"):
        innovations(endog, ar_order=[1, 3], ma_order=1)
    with pytest.raises(ValueError, match="2 <= m < 98; got 1"):
        innovations(endog, ar_order=1, ma_order=1, m=1)
    with pytest.raises(ValueError, match="2 <= m < 98; got 98"):
        innovations(endog, ar_order=1, ma_order=1, m=98)
    with pytest.raises(ValueError, match="2 <= m < 98; got 1"):
        innovations(endog, ma_order=2, m=1)
    with pytest.raises(TypeError, match="m must be integer_like"):
        innovations(endog, ar_order=1, ma_order=1, m=1.5)
    # Too short for the default m
    with pytest.raises(ValueError, match="2 <= m < 2; got 1"):
        innovations(endog[:2], ar_order=1, ma_order=1)


@pytest.mark.low_precision("Test against Example 5.2.4 in Brockwell and Davis (2016)")
def test_brockwell_davis_example_524():
    # Difference and demean the series
    endog = dowj.diff().iloc[1:]

    # Use Burg method to get initial coefficients for MLE
    initial = burg(endog, ar_order=1, demean=True).parameters

    # Fit MLE via innovations algorithm
    p = innovations_mle(
        endog, order=(1, 0, 0), demean=True, start_params=initial.params
    ).parameters

    assert_allclose(p.ar_params, 0.4471, atol=1e-4)


@pytest.mark.low_precision("Test against Example 5.2.4 in Brockwell and Davis (2016)")
@pytest.mark.xfail(reason="Suspicious result reported in Brockwell and Davis (2016).")
def test_brockwell_davis_example_524_variance():
    # See `test_brockwell_davis_example_524` for the main test
    # TODO: the test for sigma2 fails, but the value reported by BD (0.02117)
    # is suspicious. For example, the Burg results have an AR coefficient of
    # 0.4371 and sigma2 = 0.1423. It seems unlikely that the small difference
    # in AR coefficient would result in an order of magniture reduction in
    # sigma2 (see test_burg::test_brockwell_davis_example_513). Should run
    # this in the ITSM program to check its output.
    endog = dowj.diff().iloc[1:]

    # Use Burg method to get initial coefficients for MLE
    initial = burg(endog, ar_order=1, demean=True).parameters

    # Fit MLE via innovations algorithm
    p = innovations_mle(
        endog, order=(1, 0, 0), demean=True, start_params=initial.params
    ).parameters

    assert_allclose(p.sigma2, 0.02117, atol=1e-4)


@pytest.mark.low_precision("Test against Example 5.2.5 in Brockwell and Davis (2016)")
def test_brockwell_davis_example_525():
    # Difference and demean the series
    endog = lake.copy()

    # Use HR method to get initial coefficients for MLE
    initial = hannan_rissanen(endog, ar_order=1, ma_order=1, demean=True).parameters

    # Fit MLE via innovations algorithm
    p = innovations_mle(
        endog, order=(1, 0, 1), demean=True, start_params=initial.params
    ).parameters

    assert_allclose(p.params, [0.7446, 0.3213, 0.4750], atol=1e-4)

    # Fit MLE via innovations algorithm, with default starting parameters
    p = innovations_mle(endog, order=(1, 0, 1), demean=True).parameters

    assert_allclose(p.params, [0.7446, 0.3213, 0.4750], atol=1e-4)


@pytest.mark.low_precision("Test against Example 5.4.1 in Brockwell and Davis (2016)")
def test_brockwell_davis_example_541():
    # Difference and demean the series
    endog = oshorts.copy()

    # Use innovations MA method to get initial coefficients for MLE
    initial = innovations(endog, ma_order=1, demean=True).parameters

    # Fit MLE via innovations algorithm
    p = innovations_mle(
        endog, order=(0, 0, 1), demean=True, start_params=initial[1].params
    ).parameters

    assert_allclose(p.ma_params, -0.818, atol=1e-3)

    # TODO: the test for sigma2 fails; we get 2040.85 whereas BD reports
    # 2040.75. Unclear if this is optimizers finding different maxima, or a
    # reporting error by BD (i.e., typo where the 8 got reported as a 7). Should
    # check this out with ITSM program. NB: state space also finds 2040.85 as
    # the MLE value.
    # assert_allclose(p.sigma2, 2040.75, atol=1e-2)


def test_innovations_mle_statespace():
    # Test innovations output against state-space output.
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0, 0, np.var(endog)]
    _result = innovations_mle(
        endog, order=(1, 0, 1), demean=False, start_params=start_params
    )
    p, mleres = _result.parameters, _result.other_results

    mod = sarimax.SARIMAX(endog, order=(1, 0, 1))

    # Test that the maximized log-likelihood found via applications of the
    # innovations algorithm matches the log-likelihood found by the Kalman
    # filter at the same parameters
    res = mod.filter(p.params)
    assert_allclose(-mleres.minimize_results.fun, res.llf)

    # Test MLE fitting
    # To avoid small numerical differences with MLE fitting, start at the
    # parameters found from innovations_mle
    with warnings.catch_warnings():
        # Started at the MLE, the line search of L-BFGS-B can fail to improve
        # on the start parameters (with scipy 1.8), which warns
        warnings.simplefilter("ignore", ConvergenceWarning)
        res2 = mod.fit(start_params=p.params, disp=0)

    # Test that the state space approach confirms the MLE values found by
    # innovations_mle
    assert_allclose(p.params, res2.params)

    # Test that starting parameter estimation succeeds and isn't terrible
    # (i.e., leads to the same MLE)
    p2 = innovations_mle(endog, order=(1, 0, 1), demean=False).parameters
    # (does not need to be high-precision test since it's okay if different
    # starting parameters give slightly different MLE)
    assert_allclose(p.params, p2.params, atol=1e-5)


def test_innovations_mle_statespace_seasonal():
    # Test innovations output against state-space output.
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0, np.var(endog)]
    _result = innovations_mle(
        endog, seasonal_order=(1, 0, 0, 4), demean=False, start_params=start_params
    )
    p, mleres = _result.parameters, _result.other_results

    mod = sarimax.SARIMAX(endog, order=(0, 0, 0), seasonal_order=(1, 0, 0, 4))

    # Test that the maximized log-likelihood found via applications of the
    # innovations algorithm matches the log-likelihood found by the Kalman
    # filter at the same parameters
    res = mod.filter(p.params)
    assert_allclose(-mleres.minimize_results.fun, res.llf)

    # Test MLE fitting
    # To avoid small numerical differences with MLE fitting, start at the
    # parameters found from innovations_mle
    res2 = mod.fit(start_params=p.params, disp=0)

    # Test that the state space approach confirms the MLE values found by
    # innovations_mle
    assert_allclose(p.params, res2.params)

    # Test that starting parameter estimation succeeds and isn't terrible
    # (i.e., leads to the same MLE)
    p2 = innovations_mle(endog, seasonal_order=(1, 0, 0, 4), demean=False).parameters
    # (does not need to be high-precision test since it's okay if different
    # starting parameters give slightly different MLE)
    assert_allclose(p.params, p2.params, atol=1e-5)


def test_innovations_mle_statespace_nonconsecutive():
    # Test innovations output against state-space output.
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0, 0, np.var(endog)]
    _result = innovations_mle(
        endog, order=([0, 1], 0, [0, 1]), demean=False, start_params=start_params
    )
    p, mleres = _result.parameters, _result.other_results

    mod = sarimax.SARIMAX(endog, order=([0, 1], 0, [0, 1]))

    # Test that the maximized log-likelihood found via applications of the
    # innovations algorithm matches the log-likelihood found by the Kalman
    # filter at the same parameters
    res = mod.filter(p.params)
    assert_allclose(-mleres.minimize_results.fun, res.llf)

    # Test MLE fitting
    # To avoid small numerical differences with MLE fitting, start at the
    # parameters found from innovations_mle
    res2 = mod.fit(start_params=p.params, disp=0)

    # Test that the state space approach confirms the MLE values found by
    # innovations_mle
    assert_allclose(p.params, res2.params)

    # Test that starting parameter estimation succeeds and isn't terrible
    # (i.e., leads to the same MLE)
    p2 = innovations_mle(endog, order=([0, 1], 0, [0, 1]), demean=False).parameters
    # (does not need to be high-precision test since it's okay if different
    # starting parameters give slightly different MLE)
    assert_allclose(p.params, p2.params, atol=1e-5)


def test_innovations_mle_integrated():
    endog = np.r_[0, np.cumsum(lake.copy())]

    start_params = [0, np.var(lake.copy())]
    with warnings.catch_warnings():
        # BFGS can stop with a precision loss at the optimum, depending on
        # the platform
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.warns(UserWarning, match="Provided `endog` series"):
            _result = innovations_mle(
                endog, order=(1, 1, 0), demean=False, start_params=start_params
            )
    p, mleres = _result.parameters, _result.other_results

    mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)

    # Test that the maximized log-likelihood found via applications of the
    # innovations algorithm matches the log-likelihood found by the Kalman
    # filter at the same parameters
    res = mod.filter(p.params)
    assert_allclose(-mleres.minimize_results.fun, res.llf)

    # Test MLE fitting
    # To avoid small numerical differences with MLE fitting, start at the
    # parameters found from innovations_mle
    res2 = mod.fit(start_params=p.params, disp=0)

    # Test that the state space approach confirms the MLE values found by
    # innovations_mle
    # Note: atol is required only due to precision issues on Windows
    assert_allclose(p.params, res2.params, atol=1e-6)

    # Test that the result is equivalent to order=(1, 0, 0) on the differenced
    # data
    p2 = innovations_mle(
        lake.copy(), order=(1, 0, 0), demean=False, start_params=start_params
    ).parameters
    # (does not need to be high-precision test since it's okay if different
    # starting parameters give slightly different MLE)
    assert_allclose(p.params, p2.params, atol=1e-5)


def test_innovations_mle_misc():
    endog = np.arange(20) ** 2 * 1.0

    # Check that when Hannan-Rissanen estimates non-stationary starting
    # parameters, innovations_mle sets it to zero
    hr = hannan_rissanen(endog, ar_order=1, demean=False).parameters
    assert hr.ar_params[0] > 1
    res = innovations_mle(endog, order=(1, 0, 0)).other_results
    assert_allclose(res.start_params[0], 0)

    # Check that when Hannan-Rissanen estimates non-invertible starting
    # parameters, innovations_mle sets it to zero
    hr = hannan_rissanen(endog, ma_order=1, demean=False).parameters
    assert hr.ma_params[0] > 1
    res = innovations_mle(endog, order=(0, 0, 1)).other_results
    assert_allclose(res.start_params[0], 0)


def test_innovations_mle_convergence_warning():
    # One iteration is not enough for the optimizer to converge
    endog = lake.copy()
    with pytest.warns(ConvergenceWarning, match="failed to converge"):
        res = innovations_mle(
            endog, order=(1, 0, 1), minimize_kwargs={"options": {"maxiter": 1}}
        )
    assert not res.other_results.minimize_results.success

    # With the default options, the warning is given exactly when the optimizer
    # does not report success
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = innovations_mle(endog, order=(1, 0, 1))
    warned = any(issubclass(w.category, ConvergenceWarning) for w in record)
    assert warned != res.other_results.minimize_results.success


def test_innovations_mle_invalid():
    endog = np.arange(2) * 1.0
    with pytest.raises(ValueError):
        innovations_mle(endog, order=(0, 0, 2))
    with pytest.raises(ValueError):
        innovations_mle(endog, order=(0, 0, -1))
    with pytest.raises(ValueError):
        innovations_mle(endog, order=(0, 0, 1.5))

    endog = lake.copy()
    with pytest.raises(ValueError):
        innovations_mle(endog, order=(1, 0, 0), start_params=[1.0, 1.0])
    with pytest.raises(ValueError):
        innovations_mle(endog, order=(0, 0, 1), start_params=[1.0, 1.0])


def test_innovations_mle_fixed_params_ar():
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0.0, 0.0, np.var(endog)]

    p_free = innovations_mle(
        endog, order=(1, 0, 1), demean=False, start_params=start_params
    ).parameters
    p_fixed = innovations_mle(
        endog,
        order=(1, 0, 1),
        demean=False,
        start_params=start_params,
        fixed_params={"ar.L1": 0.5},
    ).parameters

    assert_allclose(p_fixed.ar_params[0], 0.5)
    assert not np.isclose(p_fixed.ma_params[0], p_free.ma_params[0])
    assert not np.isclose(p_fixed.sigma2, p_free.sigma2)


def test_innovations_mle_fixed_params_ma():
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0.0, 0.0, np.var(endog)]

    p_free = innovations_mle(
        endog, order=(1, 0, 1), demean=False, start_params=start_params
    ).parameters
    p_fixed = innovations_mle(
        endog,
        order=(1, 0, 1),
        demean=False,
        start_params=start_params,
        fixed_params={"ma.L1": 0.0},
    ).parameters

    assert_allclose(p_fixed.ma_params[0], 0.0)
    assert not np.isclose(p_fixed.ar_params[0], p_free.ar_params[0])


def test_innovations_mle_fixed_params_both():
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0.0, 0.0, np.var(endog)]

    p_fixed = innovations_mle(
        endog,
        order=(1, 0, 1),
        demean=False,
        start_params=start_params,
        fixed_params={"ar.L1": 0.5, "ma.L1": 0.0},
    ).parameters

    assert_allclose(p_fixed.ar_params[0], 0.5)
    assert_allclose(p_fixed.ma_params[0], 0.0)
    assert np.isfinite(p_fixed.sigma2)
    assert p_fixed.sigma2 > 0


def test_innovations_mle_fixed_params_statespace():
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0.0, 0.0, np.var(endog)]

    _result = innovations_mle(
        endog,
        order=(1, 0, 1),
        demean=False,
        start_params=start_params,
        fixed_params={"ar.L1": 0.5},
    )
    p, mleres = _result.parameters, _result.other_results

    mod = sarimax.SARIMAX(endog, order=(1, 0, 1))
    res = mod.filter(p.params)
    assert_allclose(-mleres.minimize_results.fun, res.llf)


def test_innovations_mle_fixed_params_sigma2():
    endog = lake.copy()
    endog = endog - endog.mean()

    p = innovations_mle(
        endog, order=(1, 0, 1), demean=False, fixed_params={"sigma2": 2.0}
    ).parameters
    assert_allclose(p.sigma2, 2.0)

    # The same constrained likelihood as the state space model
    mod = sarimax.SARIMAX(endog, order=(1, 0, 1))
    with mod.fix_params({"sigma2": 2.0}):
        res = mod.fit(disp=0)
    assert_allclose(p.params, res.params, rtol=1e-3)


def test_innovations_mle_fixed_params_all():
    # Nothing is estimated, and the likelihood is that of the state space
    # model at the fixed parameters
    endog = lake.copy()
    endog = endog - endog.mean()
    fixed_params = {"ar.L1": 0.5, "ma.L1": 0.2, "sigma2": 1.5}

    _result = innovations_mle(
        endog, order=(1, 0, 1), demean=False, fixed_params=fixed_params
    )
    p, mleres = _result.parameters, _result.other_results
    assert_allclose(p.params, [0.5, 0.2, 1.5])

    mod = sarimax.SARIMAX(endog, order=(1, 0, 1))
    res = mod.filter(p.params)
    assert_allclose(-mleres.minimize_results.fun, res.llf)


def test_innovations_mle_fixed_params_no_fixed():
    endog = lake.copy()
    endog = endog - endog.mean()

    start_params = [0.0, 0.0, np.var(endog)]

    p_baseline = innovations_mle(
        endog, order=(1, 0, 1), demean=False, start_params=start_params
    ).parameters
    p_none = innovations_mle(
        endog,
        order=(1, 0, 1),
        demean=False,
        start_params=start_params,
        fixed_params=None,
    ).parameters
    p_empty = innovations_mle(
        endog,
        order=(1, 0, 1),
        demean=False,
        start_params=start_params,
        fixed_params={},
    ).parameters

    assert_allclose(p_none.params, p_baseline.params)
    assert_allclose(p_empty.params, p_baseline.params)


def test_innovations_mle_fixed_params_invalid():
    endog = lake.copy()

    with pytest.raises(ValueError, match="includes NaN or Inf"):
        innovations_mle(endog, order=(1, 0, 1), fixed_params={"ar.L1": np.nan})

    with pytest.raises(ValueError, match="cannot be negative"):
        innovations_mle(endog, order=(1, 0, 1), fixed_params={"sigma2": -1.0})

    with pytest.raises(TypeError, match="fixed_params must be a dict"):
        innovations_mle(endog, order=(1, 0, 1), fixed_params=[("ar.L1", 0.5)])

    with pytest.raises(ValueError, match="Invalid fixed parameter"):
        innovations_mle(endog, order=(1, 0, 1), fixed_params={"ar.L5": 0.5})

    with pytest.raises(ValueError, match="Invalid fixed parameter"):
        innovations_mle(endog, order=(1, 0, 1), fixed_params={"not_a_param": 0.0})


@pytest.mark.parametrize(
    "form", ["list", "tuple", "series", "column", "dataframe", "integer"]
)
def test_innovations_input_forms(form):
    # endog is documented as array_like: every form of a 1-D series gives the
    # estimates of the ndarray
    from statsmodels.tsa.tests._contract import series_forms

    x = np.random.default_rng(20261129).standard_normal(200)
    x = x[1:] + 0.5 * x[:-1]
    if form == "integer":
        x = np.round(4 * x)
        endog = x.astype(np.int64)
    else:
        endog = series_forms(x)[form]
    p, _ = innovations(endog, ma_order=2)
    expected, _ = innovations(x, ma_order=2)
    assert_allclose(p[2].params, expected[2].params, rtol=1e-12)


def test_innovations_mle_minimize_options():
    # Options given in minimize_kwargs are kept. The objective is the
    # negative loglikelihood of the demeaned data at the returned parameters
    from statsmodels.tsa.innovations.arma_innovations import arma_loglike

    x = np.random.default_rng(20261130).standard_normal(201)
    x = x[1:] + 0.5 * x[:-1]
    kwargs = {"options": {"maxiter": 2}}
    with pytest.warns(ConvergenceWarning, match="Maximum number of iterations"):
        p, other = innovations_mle(x, order=(0, 0, 1), minimize_kwargs=kwargs)
    assert other.minimize_results.nit <= 2
    assert other.minimize_kwargs["options"] == {"maxiter": 2}
    llf = arma_loglike(
        x - x.mean(), ma_params=p.ma_params, sigma2=p.sigma2
    )
    assert_allclose(-other.minimize_results.fun, llf, rtol=1e-10)
    _, converged = innovations_mle(x, order=(0, 0, 1))
    assert converged.minimize_results.nit > 2
    assert converged.minimize_results.fun <= other.minimize_results.fun


@pytest.mark.parametrize(
    "minimize_kwargs",
    [
        {"method": "BFGS"},
        {"options": {"gtol": 1e-6}},
        {"options": {"maxiter": 3}},
        {"options": None},
    ],
)
def test_innovations_mle_minimize_kwargs_unchanged(minimize_kwargs):
    # The default maxiter was added to the dictionary of the caller, or to its
    # options
    x = np.random.default_rng(20261221).standard_normal(201)
    x = x[1:] + 0.5 * x[:-1]
    original = copy.deepcopy(minimize_kwargs)
    with warnings.catch_warnings():
        # maxiter=3 stops the optimizer before it converges
        warnings.simplefilter("ignore", ConvergenceWarning)
        p, other = innovations_mle(x, order=(0, 0, 1), minimize_kwargs=minimize_kwargs)
        p2, _ = innovations_mle(x, order=(0, 0, 1), minimize_kwargs=minimize_kwargs)
    assert minimize_kwargs == original
    options = original.get("options") or {}
    assert other.minimize_kwargs["options"] == {"maxiter": 100, **options}
    assert minimize_kwargs == original
    assert_allclose(p2.params, p.params, rtol=1e-13)
