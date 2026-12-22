"""
Tests for the deprecated MLEGLS and the functions in try_mlecov

The references are the exact Gaussian log-likelihood of the state space
ARIMA model, scipy.stats.multivariate_normal and the log-likelihoods of OLS
and GLS.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats
from scipy.linalg import toeplitz

from statsmodels.miscmodels.try_mlecov import (
    MLEGLS,
    getpoly,
    invertibleroots,
    mvn_loglike,
    mvn_loglike_chol,
    mvn_loglike_sum,
    mvn_nloglike_obs,
)
from statsmodels.regression.linear_model import GLS, OLS
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import ArmaProcess, arma_acovf

DEPRECATION = "MLEGLS is deprecated"


@pytest.fixture
def endog():
    rng = np.random.default_rng(5)
    process = ArmaProcess([1, -0.5], [1, 0.4])
    return process.generate_sample(80, scale=0.7, distrvs=rng.standard_normal)


@pytest.fixture
def cov():
    # covariance of 80 observations of an ARMA(1, 1) with sigma = 0.7
    return 0.49 * toeplitz(arma_acovf([1, -0.5], [1, 0.4], nobs=80))


def make_mlegls(endog, nar, nma):
    with pytest.warns(FutureWarning, match=DEPRECATION):
        return MLEGLS(endog, nar=nar, nma=nma, nobs=endog.shape[0])


@pytest.mark.parametrize(
    "ar, ma",
    [([0.5], [0.4]), ([0.5, -0.2], [0.4]), ([], [0.4]), ([0.5], [0.4, 0.2])],
    ids=["arma11", "arma21", "ma1", "arma12"],
)
def test_mlegls_loglike(endog, ar, ma):
    sigma = 0.7
    mod = make_mlegls(endog, len(ar), len(ma))
    llf = mod.loglike(np.r_[ar, ma, sigma])

    order = (len(ar), 0, len(ma))
    llf_arima = ARIMA(endog, order=order, trend="n").loglike(np.r_[ar, ma, sigma**2])
    assert_allclose(llf, llf_arima, rtol=1e-9)
    acov = arma_acovf(np.r_[1, -np.asarray(ar)], np.r_[1, ma], nobs=endog.shape[0])
    llf_mvn = stats.multivariate_normal(cov=sigma**2 * toeplitz(acov)).logpdf(endog)
    assert_allclose(llf, llf_mvn, rtol=1e-12)


def test_mlegls_without_nobs(endog):
    # nobs is the length of endog and need not be given
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = MLEGLS(endog, nar=1, nma=1)
    assert mod.nobs == endog.shape[0]
    params = np.array([0.5, 0.4, 0.7])
    mod_arima = ARIMA(endog, order=(1, 0, 1), trend="n")
    llf_arima = mod_arima.loglike(np.r_[params[:2], params[2] ** 2])
    assert_allclose(mod.loglike(params), llf_arima, rtol=1e-9)
    res = mod.fit(start_params=[0.4, 0.3, 0.6], disp=0)
    res_nobs = make_mlegls(endog, 1, 1).fit(start_params=[0.4, 0.3, 0.6], disp=0)
    assert_allclose(res.params, res_nobs.params, rtol=1e-12)


def test_mlegls_fit(endog):
    mod = make_mlegls(endog, 1, 1)
    res = mod.fit(start_params=[0.4, 0.3, 0.6], disp=0)
    res_arima = ARIMA(endog, order=(1, 0, 1), trend="n").fit()
    params_arima = res_arima.params
    params_arima = np.r_[params_arima[:2], np.sqrt(params_arima[2])]
    assert_allclose(mod.loglike(params_arima), res_arima.llf, rtol=1e-9)
    # Nelder-Mead stops about 2e-4 (relative) from the optimum
    assert_allclose(res.params, params_arima, rtol=2e-3)
    assert_allclose(res.llf, res_arima.llf, rtol=1e-7)


@pytest.mark.parametrize("invertible_start", [True, False])
def test_mlegls_fit_invertible(endog, invertible_start):
    # from a non-invertible start, Nelder-Mead finds the equivalent
    # non-invertible MA root (ma -> 1 / ma, sigma -> sigma * ma)
    start = [0.5, 0.3, 0.6] if invertible_start else [0.5, 2.5, 0.3]
    res = make_mlegls(endog, 1, 1).fit(start_params=start, disp=0)
    assert bool(abs(res.params[1]) < 1) == invertible_start

    mod = make_mlegls(endog, 1, 1)
    with warnings.catch_warnings():
        # fitting the model a second time does not warn about df_model and
        # df_resid
        warnings.simplefilter("error")
        res_inv = mod.fit_invertible(start_params=start, disp=0)
    # no exog, the AR, MA and scale parameters are extra parameters
    assert res_inv.df_model == 0
    assert res_inv.df_resid == endog.shape[0] - 3
    assert abs(res_inv.params[1]) < 1
    assert_allclose(res_inv.llf, res.llf, rtol=1e-7)
    if invertible_start:
        assert_allclose(res_inv.params, res.params, rtol=1e-12)
    else:
        params_equiv = [res.params[0], 1 / res.params[1], res.params[2] * res.params[1]]
        # agreement limited by the convergence tolerance of Nelder-Mead
        assert_allclose(res_inv.params, params_equiv, rtol=1e-3)


@pytest.mark.parametrize("nar, nma", [(1, 1), (2, 1), (0, 2), (1.0, 2.0)])
def test_mlegls_param_names(endog, nar, nma):
    mod = make_mlegls(endog, nar, nma)
    # the orders are stored as int
    assert type(mod.nar) is int
    assert type(mod.nma) is int
    assert (mod.nar, mod.nma) == (int(nar), int(nma))
    names = [f"ar.L{i + 1}" for i in range(int(nar))]
    names += [f"ma.L{i + 1}" for i in range(int(nma))] + ["sigma"]
    assert mod.exog_names == names
    k_params = len(names)
    start = np.r_[np.zeros(k_params - 1), 0.7]
    # a few iterations are enough to compare two fits
    fit_kwds = {"maxiter": 50, "disp": 0, "warn_convergence": False}
    fit_kwds["skip_hessian"] = True
    with warnings.catch_warnings():
        # refitting the model does not warn about df_model and df_resid
        warnings.simplefilter("error")
        res1 = mod.fit(start_params=start, **fit_kwds)
        res2 = mod.fit(start_params=start, **fit_kwds)
    for res in [res1, res2]:
        assert res.df_model == 0
        assert res.df_resid == endog.shape[0] - k_params
        assert res.model.exog_names == names
    assert_allclose(res2.params, res1.params, rtol=1e-12)


@pytest.mark.parametrize("key", ["nar", "nma"])
def test_mlegls_orders(endog, key):
    orders = {"nar": 1, "nma": 1}
    with pytest.warns(FutureWarning, match=DEPRECATION):
        with pytest.raises(TypeError, match=f"{key} must be integer_like"):
            MLEGLS(endog, nobs=endog.shape[0], **{**orders, key: 1.5})
    # without both orders the model is created without parameter names
    del orders[key]
    with pytest.warns(FutureWarning, match=DEPRECATION):
        mod = MLEGLS(endog, nobs=endog.shape[0], **orders)
    assert mod.exog_names is None


def test_mvn_loglike(endog, cov):
    llf = stats.multivariate_normal(cov=cov).logpdf(endog)
    assert_allclose(mvn_loglike(endog, cov), llf, rtol=1e-12)


def test_mvn_loglike_chol(endog, cov):
    llf = stats.multivariate_normal(cov=cov).logpdf(endog)
    logdet = np.linalg.slogdet(cov)[1]
    with pytest.warns(FutureWarning, match="mvn_loglike_chol is deprecated"):
        res = mvn_loglike_chol(endog, cov)
    assert_allclose(res, [llf, logdet, -logdet], rtol=1e-12)


def test_mvn_nloglike_obs(endog, cov):
    llf = stats.multivariate_normal(cov=cov).logpdf(endog)
    with pytest.warns(FutureWarning, match="mvn_nloglike_obs is deprecated"):
        nllobs = mvn_nloglike_obs(endog, cov)
    assert nllobs.shape == endog.shape
    assert_allclose(nllobs.sum(), -llf, rtol=1e-12)


def test_mvn_loglike_sum(endog, cov):
    # concentrated log-likelihood of OLS, and of GLS from whitened residuals
    msg = "mvn_loglike_sum is deprecated"
    exog = np.ones((endog.shape[0], 1))
    res_ols = OLS(endog, exog).fit()
    with pytest.warns(FutureWarning, match=msg):
        llf_ols = mvn_loglike_sum(res_ols.resid, None)
    assert_allclose(llf_ols, res_ols.llf, rtol=1e-12)
    mod_gls = GLS(endog, exog, sigma=cov)
    res_gls = mod_gls.fit()
    wresid = mod_gls.wendog - mod_gls.wexog @ res_gls.params
    with pytest.warns(FutureWarning, match=msg):
        llf_gls = mvn_loglike_sum(wresid, cov)
    assert_allclose(llf_gls, res_gls.llf, rtol=1e-12)


def test_getpoly(endog):
    mod = make_mlegls(endog, 2, 1)
    with pytest.warns(FutureWarning, match="getpoly is deprecated"):
        arpoly, mapoly = getpoly(mod, np.array([0.5, -0.2, 0.4]))
    assert_allclose(arpoly.coef, [1.0, -0.5, 0.2], rtol=1e-15)
    assert_allclose(mapoly.coef, [1.0, 0.4], rtol=1e-15)


@pytest.mark.parametrize("ma, invertible", [([1, 0.5], True), ([1, 2.0], False)])
def test_invertibleroots(ma, invertible):
    ma_inv, wasinvertible = invertibleroots(ma)
    assert_equal(wasinvertible, invertible)
    # the root 2 of 1 + 0.5 L is kept, the root 0.5 of 1 + 2 L is inverted
    assert_allclose(ma_inv, [1.0, 0.5], rtol=1e-12)
