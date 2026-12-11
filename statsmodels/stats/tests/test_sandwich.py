"""Tests for sandwich robust covariance estimation

see also in regression for cov_hac compared to Gretl and
sandbox.panel test_random_panel for comparing cov_cluster, cov_hac_panel and
cov_white

Created on Sat Dec 17 08:39:16 2011

Author: Josef Perktold
"""
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest

from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.tools.tools import add_constant


def test_cov_cluster_2groups():
    # comparing cluster robust standard errors to Peterson
    # requires Petersen's test_data
    # http://www.kellogg.northwestern.edu/faculty/petersen
    #      .../htm/papers/se/test_data.txt
    cur_dir = Path(__file__).parent.resolve()
    fpath = Path(cur_dir).joinpath("test_data.txt")
    pet = pd.read_csv(fpath, delimiter=r"\s+", header=None).values
    endog = pet[:, -1]
    group = pet[:, 0].astype(int)
    time = pet[:, 1].astype(int)
    exog = add_constant(pet[:, 2])
    res = OLS(endog, exog).fit()

    cov01, covg, covt = sw.cov_cluster_2groups(res, group, group2=time)

    # Reference number from Petersen
    # http://www.kellogg.northwestern.edu/faculty/petersen/htm
    #       .../papers/se/test_data.htm

    bse_petw = [0.0284, 0.0284]
    bse_pet0 = [0.0670, 0.0506]
    bse_pet1 = [0.0234, 0.0334]  # year
    bse_pet01 = [0.0651, 0.0536]  # firm and year
    bse_0 = sw.se_cov(covg)
    bse_1 = sw.se_cov(covt)
    bse_01 = sw.se_cov(cov01)
    # print res.HC0_se, bse_petw - res.HC0_se
    # print bse_0, bse_0 - bse_pet0
    # print bse_1, bse_1 - bse_pet1
    # print bse_01, bse_01 - bse_pet01
    assert_almost_equal(bse_petw, res.HC0_se, decimal=4)
    assert_almost_equal(bse_0, bse_pet0, decimal=4)
    assert_almost_equal(bse_1, bse_pet1, decimal=4)
    assert_almost_equal(bse_01, bse_pet01, decimal=4)


def test_hac_simple():
    from statsmodels.datasets import macrodata
    d2 = macrodata.load_pandas().data
    g_gdp = 400 * np.diff(np.log(d2["realgdp"].values))
    g_inv = 400 * np.diff(np.log(d2["realinv"].values))
    exogg = add_constant(np.c_[g_gdp, d2["realint"][:-1].values])
    res_olsg = OLS(g_inv, exogg).fit()

    # > NeweyWest(fm, lag = 4, prewhite = FALSE, sandwich = TRUE,
    #             verbose=TRUE, adjust=TRUE)
    # Lag truncation parameter chosen: 4
    #             (Intercept)                   ggdp                  lint
    cov1_r = [
        [+1.40643899878678802, -0.3180328707083329709, -0.060621111216488610],
        [-0.31803287070833292, 0.1097308348999818661, +0.000395311760301478],
        [-0.06062111121648865, 0.0003953117603014895, +0.087511528912470993]
    ]

    # > NeweyWest(fm, lag = 4, prewhite = FALSE, sandwich = TRUE,
    #             verbose=TRUE, adjust=FALSE)
    # Lag truncation parameter chosen: 4
    #         (Intercept)                  ggdp                  lint
    cov2_r = [
        [+1.3855512908840137, -0.313309610252268500, -0.059720797683570477],
        [-0.3133096102522685, +0.108101169035130618, +0.000389440793564339],
        [-0.0597207976835705, +0.000389440793564336, +0.086211852740503622]
    ]

    cov1 = sw.cov_hac_simple(res_olsg, nlags=4, use_correction=True)
    se1 = sw.se_cov(cov1)
    cov2 = sw.cov_hac_simple(res_olsg, nlags=4, use_correction=False)
    se2 = sw.se_cov(cov2)
    assert_allclose(cov1, cov1_r)
    assert_allclose(cov2, cov2_r)
    assert_allclose(np.sqrt(np.diag(cov1_r)), se1)
    assert_allclose(np.sqrt(np.diag(cov2_r)), se2)

    # compare default for nlags
    cov3 = sw.cov_hac_simple(res_olsg, use_correction=False)
    cov4 = sw.cov_hac_simple(res_olsg, nlags=4, use_correction=False)
    assert_allclose(cov3, cov4)


def test_cov_hc0_to_hc3_match_results_attributes():
    # cov_hc0..cov_hc3 are exported from statsmodels.stats.api but were only
    # ever exercised in examples/ex_sandwich.py, which pytest does not
    # collect. RegressionResults independently computes the same HCx
    # covariances for its HCx_se attributes, giving a second implementation
    # to check the standalone functions against.
    rs = np.random.RandomState(12345)
    nobs, kvars = 100, 4
    x = rs.standard_normal((nobs, kvars - 1))
    exog = add_constant(x)
    beta = np.ones(kvars)
    sigma = 0.1 + np.exp(exog[:, -1])
    endog = exog.dot(beta) + sigma * rs.standard_normal(nobs)

    res = OLS(endog, exog).fit()

    assert_almost_equal(sw.se_cov(sw.cov_hc0(res)), res.HC0_se, decimal=13)
    assert_almost_equal(sw.se_cov(sw.cov_hc1(res)), res.HC1_se, decimal=13)
    assert_almost_equal(sw.se_cov(sw.cov_hc2(res)), res.HC2_se, decimal=13)
    assert_almost_equal(sw.se_cov(sw.cov_hc3(res)), res.HC3_se, decimal=13)

    assert_allclose(sw.cov_hc0(res), res.cov_HC0)
    assert_allclose(sw.cov_hc1(res), res.cov_HC1)
    assert_allclose(sw.cov_hc2(res), res.cov_HC2)
    assert_allclose(sw.cov_hc3(res), res.cov_HC3)


def _heteroscedastic_data():
    rng = np.random.default_rng(20261205)
    nobs = 60
    exog = add_constant(rng.standard_normal((nobs, 3)))
    noise = rng.standard_normal(nobs) * (1 + np.abs(exog[:, 1]))
    endog = exog @ [1.0, 0.5, -0.3, 0.2] + noise
    weights = rng.uniform(0.5, 3.0, nobs)
    return endog, exog, weights


@pytest.mark.parametrize(
    ("cov_func", "se_r"),
    [
        (
            sw.cov_hc2,
            [0.26531244963934053, 0.36175321352560252,
             0.24825161094854442, 0.22163872111063507],
        ),
        (
            sw.cov_hc3,
            [0.28367512459389421, 0.39058691126070222,
             0.26855308788105386, 0.23462887543094826],
        ),
    ],
)
def test_cov_hc2_hc3_wls_match_r(cov_func, se_r):
    # R 4.6.2, sandwich 3.1.3, with the data of _heteroscedastic_data written
    # to a csv file with 17 digits:
    #   m <- lm(y ~ x1 + x2 + x3, data = d, weights = w)
    #   sqrt(diag(vcovHC(m, type = "HC2")))  # and type = "HC3"
    # cov_hc2 and cov_hc3 used the unweighted residuals for WLS results
    endog, exog, weights = _heteroscedastic_data()
    res = WLS(endog, exog, weights=weights).fit()
    assert_allclose(sw.se_cov(cov_func(res)), se_r, rtol=1e-12)


@pytest.mark.parametrize(
    ("cov_func", "se_r"),
    [
        (
            sw.cov_hc0,
            [0.24887829530519212, 0.33594182725464955,
             0.23007947782924912, 0.20965528747222939],
        ),
        (
            sw.cov_hc1,
            [0.25761351008692351, 0.34773282739645839,
             0.23815488534215637, 0.21701383982790906],
        ),
    ],
)
def test_cov_hc0_hc1_wls_match_r(cov_func, se_r):
    # R 4.5.2, with the data of _heteroscedastic_data written to a csv file
    # with 17 digits, and the sandwich of sandwich::vcovHC written out:
    #   m <- lm(y ~ x1 + x2 + x3, data = d, weights = w)
    #   X <- model.matrix(m); n <- nrow(X); k <- ncol(X)
    #   bread <- solve(crossprod(X, d$w * X))
    #   V0 <- bread %*% crossprod(X * (d$w * resid(m))) %*% bread
    #   sqrt(diag(V0)); sqrt(diag(V0 * n / (n - k)))
    # cov_hc0 and cov_hc1 used the unweighted residuals for WLS results
    endog, exog, weights = _heteroscedastic_data()
    res = WLS(endog, exog, weights=weights).fit()
    assert_allclose(sw.se_cov(cov_func(res)), se_r, rtol=1e-12)


@pytest.mark.parametrize("cov_name", ["cov_hc0", "cov_hc1"])
def test_cov_hc0_hc1_gls_glsar_match_results(cov_name):
    endog, exog, _ = _heteroscedastic_data()
    nobs = len(endog)
    sigma = 0.5 ** np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    res_name = cov_name.replace("cov_hc", "cov_HC")
    res = GLS(endog, exog, sigma=sigma).fit()
    assert_allclose(
        getattr(sw, cov_name)(res), getattr(res, res_name), rtol=1e-12
    )
    # whitening drops the first observation, so the whitened design has one
    # row fewer than the unweighted residuals, and the function raised
    res = GLSAR(endog, exog, rho=1).iterative_fit(2)
    assert_allclose(
        getattr(sw, cov_name)(res), getattr(res, res_name), rtol=1e-12
    )


@pytest.mark.parametrize("cov_name", ["cov_hc2", "cov_hc3"])
def test_cov_hc2_hc3_gls_match_whitened_ols(cov_name):
    # GLS with a full sigma is OLS on the whitened data, and the HC
    # covariance of that OLS fit is the one of the GLS results
    endog, exog, _ = _heteroscedastic_data()
    nobs = len(endog)
    sigma = 0.5 ** np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    res = GLS(endog, exog, sigma=sigma).fit()
    res_ols = OLS(res.model.whiten(endog), res.model.whiten(exog)).fit()
    expected = getattr(res_ols, cov_name.replace("cov_hc", "cov_HC"))
    assert_allclose(getattr(sw, cov_name)(res), expected, rtol=1e-12)
    assert_allclose(
        getattr(sw, cov_name)(res),
        getattr(res, cov_name.replace("cov_hc", "cov_HC")),
        rtol=1e-12,
    )


@pytest.mark.parametrize("cov_name", ["cov_hc2", "cov_hc3"])
def test_cov_hc2_hc3_glsar_match_results(cov_name):
    # whitening drops the first observation, so the whitened design has one
    # row fewer than the unweighted residuals, and the function raised
    endog, exog, _ = _heteroscedastic_data()
    res = GLSAR(endog, exog, rho=1).iterative_fit(2)
    assert_allclose(
        getattr(sw, cov_name)(res),
        getattr(res, cov_name.replace("cov_hc", "cov_HC")),
        rtol=1e-12,
    )


def test_cov_hac_negative_nlags():
    # a negative nlags used to leak a bare IndexError from the kernel loop
    rs = np.random.RandomState(12345)
    endog = rs.standard_normal(60)
    exog = np.column_stack([np.ones(60), rs.standard_normal((60, 2))])
    res = OLS(endog, exog).fit()
    with pytest.raises(ValueError, match="non-negative"):
        sw.cov_hac(res, nlags=-1)
    # nlags=0 (White) stays valid
    assert sw.cov_hac(res, nlags=0).shape == (3, 3)
