"""Tests for sandwich robust covariance estimation

see also in regression for cov_hac compared to Gretl and
sandbox.panel test_random_panel for comparing cov_cluster, cov_hac_panel and
cov_white

Created on Sat Dec 17 08:39:16 2011

Author: Josef Perktold
"""
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest

from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.tools.tools import add_constant


def test_cov_crosssection_0_deprecated():
    # cov_crosssection_0 is deprecated but still works. It scales (X'X)^(-1)
    # by the sum over the groups of the squared group sums of the residuals.
    rng = np.random.default_rng(1986)
    nobs = 40
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog.sum(1) + rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    group = np.repeat(np.arange(8), 5)
    with pytest.warns(FutureWarning, match="cov_crosssection_0 is deprecated"):
        cov = sw.cov_crosssection_0(res, group)
    resid_sums = np.bincount(group, weights=res.resid)
    expected = (resid_sums**2).sum() * np.linalg.inv(exog.T @ exog)
    assert_allclose(cov, expected, rtol=1e-10)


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


def test_cov_cluster_2groups_two_column_group():
    # Without group2, group holds both cluster dimensions as its two columns
    cur_dir = Path(__file__).parent.resolve()
    pet = pd.read_csv(cur_dir / "test_data.txt", delimiter=r"\s+", header=None)
    pet = pet.values
    res = OLS(pet[:, -1], add_constant(pet[:, 2])).fit()
    groups = pet[:, :2].astype(int)

    cov01, covg, covt = sw.cov_cluster_2groups(res, groups)
    # Reference numbers from Petersen, see test_cov_cluster_2groups
    assert_almost_equal(sw.se_cov(covg), [0.0670, 0.0506], decimal=4)
    assert_almost_equal(sw.se_cov(covt), [0.0234, 0.0334], decimal=4)
    assert_almost_equal(sw.se_cov(cov01), [0.0651, 0.0536], decimal=4)
    # same as passing the two dimensions separately
    expected = sw.cov_cluster_2groups(res, groups[:, 0], group2=groups[:, 1])
    for actual, desired in zip((cov01, covg, covt), expected, strict=True):
        assert_allclose(actual, desired, rtol=1e-12)

    for bad in (groups[:, 0], np.column_stack([groups, groups[:, :1]])):
        with pytest.raises(ValueError, match="two columns"):
            sw.cov_cluster_2groups(res, bad)


def test_cov_cluster_2groups_dataframe():
    # a DataFrame with two columns raised an InvalidIndexError from group[:, 0]
    cur_dir = Path(__file__).parent.resolve()
    pet = pd.read_csv(cur_dir / "test_data.txt", delimiter=r"\s+", header=None)
    pet = pet.values
    res = OLS(pet[:, -1], add_constant(pet[:, 2])).fit()
    groups = pet[:, :2].astype(int)
    expected = sw.cov_cluster_2groups(res, groups)
    frame = pd.DataFrame(groups, columns=["firm", "year"])
    actual = sw.cov_cluster_2groups(res, frame)
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a, e, rtol=1e-13)
    # the same as the columns given as group and group2
    expected = sw.cov_cluster_2groups(res, frame["firm"], group2=frame["year"])
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a, e, rtol=1e-13)
    for bad in (frame[["firm"]], frame.assign(other=1)):
        with pytest.raises(ValueError, match="two columns"):
            sw.cov_cluster_2groups(res, bad)


@pytest.mark.parametrize(
    "form", ["series", "series_both", "frame", "object_array", "fit"]
)
def test_cov_cluster_2groups_object_labels(form):
    # labels in object arrays raised a TypeError in combine_indices, "Cannot
    # change data-type for array of references"
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal(60))
    endog = exog @ [1, 0.5] + rng.standard_normal(60)
    res = OLS(endog, exog).fit()
    codes0 = np.repeat(np.arange(6), 10)
    codes1 = np.tile(np.arange(5), 12)
    labels0 = pd.Series(np.array(["f0", "f1", "f2", "f3", "f4", "f5"])[codes0])
    labels1 = pd.Series(np.array(list("vwxyz"))[codes1])
    expected = sw.cov_cluster_2groups(res, codes0, codes1)
    frame = pd.DataFrame({"firm": codes0, "year": labels1})
    if form == "series":
        actual = sw.cov_cluster_2groups(res, pd.Series(codes0), labels1)
    elif form == "series_both":
        actual = sw.cov_cluster_2groups(res, labels0, labels1)
    elif form == "frame":
        actual = sw.cov_cluster_2groups(res, frame)
    elif form == "object_array":
        actual = sw.cov_cluster_2groups(res, frame.to_numpy())
        assert frame.to_numpy().dtype == object
    else:
        model = OLS(endog, exog)
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": frame})
        groups = np.column_stack([codes0, codes1])
        fit_codes = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        actual, expected = [fit.cov_params()], [fit_codes.cov_params()]
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a, e, rtol=1e-13)


@pytest.mark.parametrize(
    "form", ["array", "series", "two_groups", "ols", "ols_two_way", "glm"]
)
def test_cov_cluster_negative_labels(form):
    # negative integer labels raised a ValueError in the bincount of the
    # group sums, "'list' argument must have no negative elements"
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal(60))
    endog = exog @ [1, 0.5] + rng.standard_normal(60)
    res = OLS(endog, exog).fit()
    codes0 = np.repeat(np.arange(6), 10)
    codes1 = np.tile(np.arange(5), 12)
    # gapped labels, some negative, in the order of the codes
    labels0 = 5 * codes0 - 12
    labels1 = codes1 - 10
    if form == "array":
        actual = sw.cov_cluster(res, labels0)
        expected = sw.cov_cluster(res, codes0)
    elif form == "series":
        actual = sw.cov_cluster(res, pd.Series(labels0))
        expected = sw.cov_cluster(res, codes0)
    elif form == "two_groups":
        actual = sw.cov_cluster_2groups(res, labels0, labels1)[0]
        expected = sw.cov_cluster_2groups(res, codes0, codes1)[0]
    else:
        model = GLM(endog, exog) if form == "glm" else OLS(endog, exog)
        if form == "ols_two_way":
            groups = np.column_stack([labels0, labels1])
            codes = np.column_stack([codes0, codes1])
        else:
            groups, codes = labels0, codes0
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        fit_codes = model.fit(cov_type="cluster", cov_kwds={"groups": codes})
        actual, expected = fit.cov_params(), fit_codes.cov_params()
    assert_allclose(actual, expected, rtol=1e-13)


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


def _kernel_matrix(weights, nobs):
    # W[t, s] = weights[|t - s|], zero beyond the last lag. With it the HAC
    # inner matrix is the quadratic form x' W x.
    lags = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
    padded = np.zeros(nobs)
    padded[: len(weights)] = weights
    return padded[lags]


def test_hac_weights():
    # closed forms: Bartlett 1 - j / (nlags + 1), uniform 1 for all lags
    assert_allclose(sw.weights_bartlett(3), [1.0, 0.75, 0.5, 0.25], rtol=1e-15)
    assert_allclose(sw.weights_uniform(3), [1.0, 1.0, 1.0, 1.0], rtol=1e-15)
    assert_allclose(sw.weights_uniform(0), [1.0], rtol=1e-15)


def test_S_hac_white_simple_one_dimensional():
    # a 1-d x is treated as a single column
    rng = np.random.default_rng(3591)
    x = rng.standard_normal(30)
    weights = sw.weights_bartlett(3)
    expected = x @ _kernel_matrix(weights, 30) @ x
    assert_allclose(sw.S_hac_simple(x, nlags=3), [[expected]], rtol=1e-12)
    assert_allclose(sw.S_white_simple(x), [[x @ x]], rtol=1e-12)


@pytest.mark.parametrize(
    "func", [sw.S_hac_simple, sw.S_white_simple], ids=["hac", "white"]
)
@pytest.mark.parametrize("x", [3, 1.5, np.float32(2.0)])
def test_S_hac_white_simple_scalar(func, x):
    # a scalar is one observation of one variable
    result = func(x)
    assert result.shape == (1, 1)
    assert_allclose(result, [[float(x) ** 2]], rtol=1e-12)


@pytest.mark.parametrize("nlags", [0, 1, 4])
def test_cov_hac_uniform_weights(nlags):
    # HAC with the truncated uniform kernel against the quadratic form
    rng = np.random.default_rng(3592)
    nobs = 40
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog.sum(1) + rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    xu = exog * res.resid[:, None]
    bread = np.linalg.inv(exog.T @ exog)
    weights = np.ones(nlags + 1)
    expected = bread @ xu.T @ _kernel_matrix(weights, nobs) @ xu @ bread

    cov = sw.cov_hac(
        res, nlags=nlags, weights_func=sw.weights_uniform, use_correction=False
    )
    assert_allclose(cov, expected, rtol=1e-10)
    cov = sw.cov_hac(res, nlags=nlags, weights_func=sw.weights_uniform)
    assert_allclose(cov, expected * nobs / (nobs - 3), rtol=1e-10)


def test_cov_white_simple_ols():
    # RegressionResults computes HC0 and HC1 independently; without the
    # correction cov_white_simple is HC0, with the nobs / (nobs - k) default
    # correction it is HC1
    rng = np.random.default_rng(1980)
    nobs = 50
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog.sum(1) + (1 + np.abs(exog[:, 1])) * rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()

    assert_allclose(sw.cov_white_simple(res, use_correction=False), res.cov_HC0,
                    rtol=1e-10)
    assert_allclose(sw.cov_white_simple(res), res.cov_HC1, rtol=1e-10)
    # results instance without the wrapper
    assert_allclose(sw.cov_white_simple(res._results), res.cov_HC1, rtol=1e-10)
    # tuple of scores (jacobian) and inverse hessian, also as nested lists
    jac = exog * res.resid[:, None]
    hessian_inv = np.linalg.inv(exog.T @ exog)
    cov = sw.cov_white_simple((jac, hessian_inv), use_correction=False)
    assert_allclose(cov, res.cov_HC0, rtol=1e-10)
    cov = sw.cov_white_simple((jac.tolist(), hessian_inv.tolist()))
    assert_allclose(cov, res.cov_HC1, rtol=1e-10)

    with pytest.raises(ValueError, match="need either tuple"):
        sw.cov_white_simple(jac)


@pytest.mark.parametrize("model", ["poisson", "glm"])
def test_cov_white_simple_score_obs(model):
    # Models with score_obs and hessian, against the sandwich computed by
    # hand from the Poisson score (y - mu) x and hessian -X' diag(mu) X
    from statsmodels.discrete.discrete_model import Poisson
    from statsmodels.genmod import families
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(1981)
    nobs = 80
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2]))
    if model == "poisson":
        res = Poisson(endog, exog).fit(disp=0)
    else:
        res = GLM(endog, exog, family=families.Poisson()).fit()

    # at the estimated params, so the reference does not depend on where the
    # optimizer stopped
    mu = np.exp(exog @ np.asarray(res.params))
    score = (endog - mu)[:, None] * exog
    bread = np.linalg.inv(exog.T @ (mu[:, None] * exog))
    expected = bread @ score.T @ score @ bread
    assert_allclose(sw.cov_white_simple(res, use_correction=False), expected,
                    rtol=1e-10)
    assert_allclose(sw.cov_white_simple(res), expected * nobs / (nobs - 3),
                    rtol=1e-10)


def test_sandwich_freq_weights_expanded():
    # GLM with frequency weights: the sandwich is the same as for the data
    # with each row repeated freq_weights times. The heteroscedasticity
    # robust sandwich removes the weights that score_obs includes once,
    # the cluster sandwich sums the weighted scores within each cluster.
    # The small sample correction of the cluster sandwich counts the
    # observations of the repeated data, #2827.
    from statsmodels.genmod import families
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(1982)
    nobs = 60
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2]))
    freq = rng.integers(1, 4, size=nobs)
    group = np.repeat(np.arange(12), 5)
    res = GLM(endog, exog, family=families.Poisson(), freq_weights=freq).fit()

    # expanded data evaluated at the same params, passed as (scores, bread)
    idx = np.repeat(np.arange(nobs), freq.astype(np.intp))
    mod_ex = GLM(endog[idx], exog[idx], family=families.Poisson())
    score_ex = mod_ex.score_obs(res.params)
    bread_ex = np.linalg.inv(mod_ex.hessian(res.params))

    expected = sw.cov_white_simple((score_ex, bread_ex), use_correction=False)
    assert_allclose(sw.cov_white_simple(res, use_correction=False), expected,
                    rtol=1e-10)
    expected = sw.cov_cluster((score_ex, bread_ex), group[idx],
                              use_correction=False)
    assert_allclose(sw.cov_cluster(res, group, use_correction=False), expected,
                    rtol=1e-10)
    expected = sw.cov_cluster((score_ex, bread_ex), group[idx])
    assert_allclose(sw.cov_cluster(res, group), expected, rtol=1e-10)
    # the two-way cluster covariance combines three one-way ones
    group2 = np.tile(np.arange(6), 10)
    expected = sw.cov_cluster_2groups((score_ex, bread_ex), group[idx],
                                      group2[idx])[0]
    assert_allclose(sw.cov_cluster_2groups(res, group, group2)[0], expected,
                    rtol=1e-10)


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


@pytest.mark.parametrize("func", ["cov_hc0", "cov_hc1", "cov_hc2", "cov_hc3"])
def test_cov_hc_pandas(func):
    # The residuals of the results of pandas data are a Series, which cannot
    # be indexed with [:, None]
    rng = np.random.default_rng(1985)
    nobs = 50
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog.sum(1) + (1 + np.abs(exog[:, 1])) * rng.standard_normal(nobs)
    res = OLS(endog, exog).fit()
    exog_df = pd.DataFrame(exog, columns=["const", "x1", "x2"])
    res_pd = OLS(pd.Series(endog, name="y"), exog_df).fit()

    cov = getattr(sw, func)(res_pd)
    assert isinstance(cov, np.ndarray)
    # RegressionResults computes the HC covariances independently
    expected = getattr(res, "cov_" + func[-3:].upper())
    assert_allclose(cov, expected, rtol=1e-10)


def test_weights_quadratic_spectral():
    # R sandwich::kweights(0:3 / bw, kernel = "Quadratic Spectral"), bw = 4, 2
    weights_4 = [1.0, 0.913945578243569, 0.686930730064059, 0.397910399103425]
    weights_2 = [1.0, 0.686930730064059, 0.137860581674594, -0.0856501971841269]
    assert_allclose(sw.weights_quadratic_spectral(3), weights_4, rtol=1e-12)
    assert_allclose(sw.weights_quadratic_spectral(3, 2), weights_2, rtol=1e-12)
    assert_allclose(sw.weights_quadratic_spectral(0), [1.0], rtol=1e-15)


def test_weights_quadratic_spectral_near_zero():
    # the series and the formula agree where they meet, z = 0.1. The weight
    # changes by 2e-11 if z changes by 1e-9, and the z**6 term of the series is
    # 6.6e-11 at z = 0.1, so z has to be within 1e-15 of 0.1 for the tolerance
    # to see that term
    bandwidth = 12 * np.pi * np.array([1 + 1e-14, 1 - 1e-14])
    z = 6 * np.pi / (5 * bandwidth)
    assert z[0] < 0.1 <= z[1]
    weights = [sw.weights_quadratic_spectral(1, bw)[1] for bw in bandwidth]
    assert_allclose(weights, 0.9990003570767271, rtol=1e-13)


@pytest.mark.parametrize("nlags, error", [(-1, ValueError), (2.5, TypeError)])
def test_weights_quadratic_spectral_invalid_nlags(nlags, error):
    with pytest.raises(error, match="nlags"):
        sw.weights_quadratic_spectral(nlags)


@pytest.mark.parametrize("bandwidth", [-1, 0, np.nan, np.inf, -np.inf])
def test_weights_quadratic_spectral_invalid_bandwidth(bandwidth):
    with pytest.raises(ValueError, match="bandwidth"):
        sw.weights_quadratic_spectral(3, bandwidth)


def test_weights_quadratic_spectral_bandwidth_type():
    with pytest.raises(TypeError, match="bandwidth"):
        sw.weights_quadratic_spectral(3, "invalid")


@pytest.mark.parametrize("kernel", [sw.weights_quadratic_spectral, "quadratic_spectral"])
def test_weights_quadratic_spectral_as_kernel(kernel):
    # it can replace the Bartlett weights, which also have bandwidth nlags + 1
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal((50, 2)))
    res = OLS(exog.sum(1) + rng.standard_normal(50), exog).fit()
    res_hac = res.get_robustcov_results("HAC", maxlags=49, kernel=kernel)
    cov = sw.cov_hac(
        res, nlags=49, weights_func=sw.weights_quadratic_spectral, use_correction=False
    )
    assert_allclose(res_hac.cov_params(), cov, rtol=1e-12)
    assert (np.linalg.eigvalsh(cov) > 0).all()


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


def test_get_sandwich_arrays_tuple_has_default_df_resid():
    # the tuple form has no results instance, so df_resid falls back to
    # nobs - k_params
    rs = np.random.default_rng(12345)
    xu = rs.standard_normal((20, 3))
    hessian_inv = np.eye(3)

    xu_out, hessian_inv_out, nobs, df_resid = sw._get_sandwich_arrays(
        (xu, hessian_inv)
    )

    assert_allclose(xu_out, xu)
    assert_allclose(hessian_inv_out, hessian_inv)
    assert nobs == 20
    assert df_resid == 17


def _make_panel_sample():
    # small panel-like sample with a group and a time index
    rs = np.random.default_rng(20240607)
    n_groups, n_periods = 10, 12
    nobs = n_groups * n_periods
    group = np.repeat(np.arange(n_groups), n_periods)
    time = np.tile(np.arange(n_periods), n_groups)
    exog = add_constant(rs.standard_normal((nobs, 2)))
    endog = exog @ np.array([1.0, 0.5, -0.25]) + rs.standard_normal(nobs)
    bounds = np.arange(0, nobs + 1, n_periods)
    groupidx = list(pairwise(bounds))
    return endog, exog, group, time, groupidx


@pytest.mark.parametrize(
    "cov_type",
    [
        "white",
        "hac",
        "nw-panel-hac",
        "nw-panel-cluster",
        "nw-groupsum-hac",
        "nw-groupsum-cluster",
        "cluster",
    ],
)
def test_correction_uses_adjusted_df_resid(cov_type):
    # GH 9253: the small sample correction factor used to be hard coded as
    # nobs - k_params, so changes to results.df_resid had no effect
    endog, exog, group, time, groupidx = _make_panel_sample()
    mod = OLS(endog, exog)
    res = mod.fit()

    if cov_type == "white":
        cov_func, kwds = sw.cov_white_simple, {}
    elif cov_type == "hac":
        cov_func, kwds = sw.cov_hac_simple, {"nlags": 2}
    elif cov_type == "nw-panel-hac":
        cov_func = sw.cov_nw_panel
        kwds = {"nlags": 2, "groupidx": groupidx, "use_correction": "hac"}
    elif cov_type == "nw-panel-cluster":
        cov_func = sw.cov_nw_panel
        kwds = {"nlags": 2, "groupidx": groupidx, "use_correction": "cluster"}
    elif cov_type == "nw-groupsum-hac":
        cov_func = sw.cov_nw_groupsum
        kwds = {"nlags": 2, "time": time, "use_correction": "hac"}
    elif cov_type == "nw-groupsum-cluster":
        cov_func = sw.cov_nw_groupsum
        kwds = {"nlags": 2, "time": time, "use_correction": "cluster"}
    else:
        cov_func, kwds = sw.cov_cluster, {"group": group}

    cov = cov_func(res, **kwds)

    df_resid = res.df_resid
    # adjust df_resid on the model, as in the issue
    mod.df_resid = df_resid - 5
    res_adj = mod.fit()
    assert res_adj.df_resid == df_resid - 5

    cov_adj = cov_func(res_adj, **kwds)

    # only the small sample correction factor changed, it is scaled by the
    # ratio of the old and the new residual degrees of freedom
    assert_allclose(cov_adj, cov * df_resid / res_adj.df_resid)


@pytest.mark.parametrize("cov_type", ["cluster", "hac-panel", "hac-groupsum"])
def test_robust_cov_type_uses_adjusted_model_df_resid(cov_type):
    # GH 9253: the df_resid adjusted on the model has to be used by the
    # robust covariance, which is computed when the model is fitted
    endog, exog, group, time, groupidx = _make_panel_sample()

    if cov_type == "cluster":
        cov_kwds = {"groups": group}
    elif cov_type == "hac-panel":
        cov_kwds = {"groups": group, "maxlags": 2}
    else:
        cov_kwds = {"time": time, "maxlags": 2}

    res = OLS(endog, exog).fit(cov_type=cov_type, cov_kwds=cov_kwds)

    n_absorbed = 5
    mod = OLS(endog, exog)
    mod.df_model += n_absorbed
    mod.df_resid -= n_absorbed
    res_adj = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds)

    assert res_adj.df_resid == res.df_resid - n_absorbed

    ratio = res.df_resid / res_adj.df_resid
    assert_allclose(res_adj.cov_params(), res.cov_params() * ratio)
    assert_allclose(res_adj.bse, res.bse * np.sqrt(ratio))


@pytest.mark.parametrize("cov_type", ["white", "cluster"])
def test_correction_ignores_increased_df_resid(cov_type):
    # df_resid is larger than nobs - k_params for models with additional
    # parameters, e.g. the dispersion parameter of NegativeBinomial, and for
    # rank deficient designs. The small sample correction then uses the
    # number of moment conditions, GH 9253
    endog, exog, group, time, groupidx = _make_panel_sample()
    mod = OLS(endog, exog)
    res = mod.fit()

    if cov_type == "white":
        cov_func, kwds = sw.cov_white_simple, {}
    else:
        cov_func, kwds = sw.cov_cluster, {"group": group}

    cov = cov_func(res, **kwds)

    mod.df_resid = res.df_resid + 5
    res_adj = mod.fit()
    assert res_adj.df_resid == res.df_resid + 5

    assert_allclose(cov_func(res_adj, **kwds), cov)


def test_correction_without_results_df_resid():
    # not all results instances define df_resid, e.g. the plain
    # LikelihoodModelResults that discrete models use internally when the
    # covariance is computed by fit(cov_type=...). The correction factor then
    # falls back to nobs - k_params, GH 9253
    from statsmodels.discrete.discrete_model import Poisson

    endog, exog, group, time, groupidx = _make_panel_sample()
    endog = np.round(np.abs(endog)).astype(int)

    res = Poisson(endog, exog).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": group}, use_t=False
    )

    assert_allclose(res.cov_params(), sw.cov_cluster(res._results, group))


def test_cluster_freq_weights_scale():
    from statsmodels.genmod.families import Poisson
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(9253)
    exog = add_constant(rng.standard_normal((80, 2)))
    endog = rng.poisson(np.exp(exog @ [0.3, 0.5, -0.2]))
    groups = np.repeat(np.arange(8), 10)
    model = GLM(endog, exog, family=Poisson())
    weighted = GLM(endog, exog, family=Poisson(), freq_weights=np.full(80, 0.5))

    res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    res_w = weighted.fit(cov_type="cluster", cov_kwds={"groups": groups})

    # Scaling all weights cancels between the scores and the inverse Hessian.
    # The small sample correction (nobs - 1) / (nobs - k_params) counts the
    # sum of the weights, 40 instead of 80, #2827.
    ratio = (39 / 37) / (79 / 77)
    assert_allclose(res_w.bse, res.bse * np.sqrt(ratio), rtol=1e-8)


@pytest.mark.parametrize("cov_type", ["cluster", "hac-panel"])
def test_demeaned_regression_matches_dummy_regression(cov_type):
    # GH 9253: with df_resid reduced by the number of absorbed fixed effects,
    # the robust covariance of the demeaned regression is the one of the
    # regression with the dummies (Frisch-Waugh-Lovell), which does not need
    # the adjustment
    rs = np.random.default_rng(9253)
    n_groups, n_periods = 10, 12
    nobs = n_groups * n_periods
    group = np.repeat(np.arange(n_groups), n_periods)
    exog = rs.standard_normal((nobs, 2))
    endog = (
        exog @ np.array([0.5, -0.25])
        + rs.standard_normal(n_groups)[group]
        + rs.standard_normal(nobs)
    )
    dummies = (group[:, None] == np.arange(n_groups)).astype(float)

    def demean(a):
        a = np.asarray(a, dtype=float).reshape(n_groups, n_periods, -1)
        return (a - a.mean(1, keepdims=True)).reshape(nobs, -1).squeeze()

    cov_kwds = {"groups": group}
    if cov_type == "hac-panel":
        cov_kwds["maxlags"] = 2

    res_dummy = OLS(endog, np.column_stack([exog, dummies])).fit(
        cov_type=cov_type, cov_kwds=cov_kwds
    )

    mod = OLS(demean(endog), demean(exog))
    mod.df_model += n_groups
    mod.df_resid -= n_groups
    res = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds)

    assert res.df_resid == res_dummy.df_resid
    assert_allclose(res.params, res_dummy.params[:2], rtol=1e-10)
    assert_allclose(res.bse, res_dummy.bse[:2], rtol=1e-10)


@pytest.mark.parametrize("nlags", [True, False])
def test_cov_hac_bool_nlags_deprecated(nlags):
    rng = np.random.default_rng(101)
    exog = add_constant(rng.standard_normal(50))
    res = OLS(exog.sum(1) + rng.standard_normal(50), exog).fit()
    for func, arg in ((sw.cov_hac, res), (sw.S_hac_simple, res.resid[:, None])):
        with pytest.warns(FutureWarning, match="nlags"):
            cov = func(arg, nlags=nlags)
        assert_allclose(cov, func(arg, nlags=int(nlags)), rtol=1e-13)
    with pytest.warns(FutureWarning, match="nlags"):
        res_hac = res.model.fit(cov_type="HAC", cov_kwds={"maxlags": nlags})
    expected = res.model.fit(cov_type="HAC", cov_kwds={"maxlags": int(nlags)})
    assert_allclose(res_hac.bse, expected.bse, rtol=1e-13)
