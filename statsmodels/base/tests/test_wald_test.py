"""
Joint Wald and F tests of regressors in very different units, and with a
covariance of the restrictions that is singular.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning

# F statistics of the slopes of infl ~ realgdp + unemp from R 4.6.2,
# sandwich 3.1.3: b' solve(vcovHC(fit, type)) b / 2, the value that
# car::linearHypothesis (3.1.5) reports. realgdp is in billions.
F_HC = {"HC0": 4.55266429223575, "HC1": 4.48538353914852}
# Wald chisquare of the slopes of the logit model of infl above its median on
# realgdp and unemp, from glm and solve(vcov(fit)) in R 4.6.2.
CHI2_LOGIT = 2.17037498656244


@pytest.fixture(scope="module")
def macro():
    data = sm.datasets.macrodata.load_pandas().data
    exog = sm.add_constant(data[["realgdp", "unemp"]])
    return data["infl"].to_numpy(), exog.to_numpy()


@pytest.fixture
def clusters():
    rng = np.random.default_rng(12345)
    exog = sm.add_constant(rng.standard_normal((300, 6)))
    endog = exog @ np.r_[1.0, np.full(6, 0.3)] + rng.standard_normal(300)
    return endog, exog, np.arange(300) % 3


@pytest.mark.parametrize("cov_type", ["HC0", "HC1"])
@pytest.mark.parametrize("units", [1, 1e9, 1e-9], ids=["billions", "usd", "small"])
def test_robust_f_units(macro, cov_type, units):
    endog, exog = macro
    res = sm.OLS(endog, exog * [1, units, 1]).fit(cov_type=cov_type)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        joint = res.f_test(np.eye(3)[1:])
        fvalue = res.fvalue
    assert joint.df_num == 2
    assert_allclose(joint.fvalue, F_HC[cov_type], rtol=1e-10)
    assert_allclose(fvalue, F_HC[cov_type], rtol=1e-10)


@pytest.mark.parametrize("units", [1, 1e9], ids=["billions", "usd"])
def test_wald_chi2_units(macro, units):
    infl, exog = macro
    endog = (infl > np.median(infl)).astype(float)
    mod = sm.GLM(endog, exog * [1, units, 1], family=sm.families.Binomial())
    res = mod.fit(tol=1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        wald = res.wald_test(np.eye(3)[1:])
    assert wald.df_denom == 2
    assert_allclose(wald.statistic, CHI2_LOGIT, rtol=1e-8)


def test_fit_constrained_units():
    # a constrained fit of GLM has no normalized_cov_params
    rng = np.random.default_rng(654123)
    exog = sm.add_constant(rng.standard_normal((200, 3)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.2, 0.1, 0.3])).astype(float)
    stats = []
    for units in [1, 1e9]:
        mod = sm.GLM(endog, exog * [1, units, 1, 1], family=sm.families.Poisson())
        res = mod.fit_constrained("x3 = 0.3")
        assert res.normalized_cov_params is None
        with warnings.catch_warnings():
            warnings.simplefilter("error", ValueWarning)
            stats.append(res.wald_test(np.eye(4)[1:3], use_f=False).statistic)
    assert_allclose(stats[1], stats[0], rtol=1e-8)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1"])
@pytest.mark.parametrize("units", [1, 1e9], ids=["billions", "usd"])
def test_redundant_restrictions(macro, cov_type, units):
    endog, exog = macro
    res = sm.OLS(endog, exog * [1, units, 1]).fit(cov_type=cov_type)
    r_matrix = np.eye(3)[[1, 2, 1]]
    with pytest.warns(ValueWarning, match="constraints is 3, but rank is 2"):
        redundant = res.f_test(r_matrix)
    joint = res.f_test(np.eye(3)[1:])
    assert redundant.df_num == 2
    assert_allclose(redundant.fvalue, joint.fvalue, rtol=1e-8)


def test_few_clusters(clusters):
    # 3 clusters give a covariance of rank 2 for the 6 slopes
    endog, exog, groups = clusters
    kwds = {"cov_type": "cluster", "cov_kwds": {"groups": groups}}
    res = sm.OLS(endog, exog).fit(**kwds)
    r_matrix = np.eye(7)[1:]
    with pytest.warns(ValueWarning, match="constraints is 6, but rank is 2"):
        joint = res.f_test(r_matrix)
    # the pseudo-inverse of the covariance as it is, not of the scaled one
    effect = res.params[1:]
    cov = res.cov_params()[1:, 1:]
    expected = effect @ np.linalg.pinv(cov) @ effect / 2
    assert joint.df_num == 2
    assert_allclose(joint.fvalue, expected, rtol=1e-10)

    scaled = sm.OLS(endog, exog * ([1] * 6 + [1e9])).fit(**kwds)
    with pytest.warns(ValueWarning, match="constraints is 6, but rank is 2"):
        assert scaled.f_test(r_matrix).df_num == 2


@pytest.mark.parametrize("n_groups", [4, 6])
def test_few_clusters_units(n_groups):
    # the rank is that of the clusters, not that left by the units
    data = sm.datasets.macrodata.load_pandas().data
    columns = ["realgdp", "realdpi", "realinv", "realgovt", "tbilrate", "unemp"]
    exog = sm.add_constant(data[columns].to_numpy())
    exog = exog * [1, 1e9, 1e9, 1e9, 1e9, 1, 1]
    nobs = exog.shape[0]
    groups = np.arange(nobs) * n_groups // nobs
    res = sm.OLS(data["realcons"] * 1e9, exog).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    with pytest.warns(ValueWarning, match=f"but rank is {n_groups - 1}"):
        joint = res.f_test(np.eye(7)[1:])
    assert joint.df_num == n_groups - 1
    assert joint.fvalue > 0


@pytest.mark.parametrize("cov_type", ["HC0", "HC1"])
def test_restriction_without_variance(cov_type):
    # the first group has one observation, so its mean has a residual of zero
    # and a robust variance that is zero up to rounding
    rng = np.random.default_rng(12345)
    group = np.r_[0, np.repeat([1, 2], 50)]
    exog = np.column_stack([np.ones(101), group == 1, group == 2]).astype(float)
    endog = exog @ [1.0, 2.0, 3.0] + rng.standard_normal(101)
    res = sm.OLS(endog, exog).fit(cov_type=cov_type)
    with pytest.warns(ValueWarning, match="constraints is 3, but rank is 2"):
        joint = res.f_test(np.eye(3))
    assert joint.df_num == 2
    assert joint.fvalue < 1e4


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning"
)
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1"])
@pytest.mark.parametrize("units", [1, 1e6])
def test_restriction_in_null_space(cov_type, units):
    # the columns 1 and 3 of exog are equal, so their difference has no variance
    rng = np.random.default_rng(987654)
    x = rng.standard_normal((100, 2))
    exog = np.column_stack([np.ones(100), x, x[:, 0]])
    endog = exog[:, :3] @ [1.0, 0.5, 0.2] + rng.standard_normal(100)
    res = sm.OLS(endog, exog * [1, units, 1, units]).fit(cov_type=cov_type)
    r_matrix = np.array([[0, 1, 0, -1], [0, 0, 1, 0]])
    with pytest.warns(ValueWarning, match="constraints is 2, but rank is 1"):
        joint = res.f_test(r_matrix)
    assert joint.df_num == 1
    assert_allclose(joint.fvalue, res.f_test(r_matrix[1:]).fvalue, rtol=1e-8)
