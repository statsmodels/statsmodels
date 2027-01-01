"""Results for a scalar are scalars and results that belong together agree in shape"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.distributions.bernstein import BernsteinDistributionUV
from statsmodels.distributions.copula import depfunc_ev
from statsmodels.distributions.copula.other_copulas import IndependenceCopula
from statsmodels.genmod import families
from statsmodels.genmod.families import links, varfuncs
from statsmodels.nonparametric.kernel_density import (
    KDEMultivariate,
    KDEMultivariateConditional,
)
from statsmodels.nonparametric.kernel_regression import (
    KernelCensoredReg,
    KernelReg,
    TestRegCoefD as _TestRegCoefD,
)
from statsmodels.robust import norms
from statsmodels.stats import power, rates, weightstats
from statsmodels.stats._lilliefors import get_lilliefors_table
from statsmodels.stats.covariance import transform_corr_normal
from statsmodels.stats.libqsturng import psturng
from statsmodels.stats.nonparametric import rank_compare_2indep

RNG = np.random.default_rng(0)
Y = RNG.normal(size=40)
X = RNG.normal(size=(40, 2))
ONE_SIDED = ["larger", "smaller"]


@pytest.mark.parametrize("q, v", [(3.5, 10), (20.0, 1.5)])
def test_psturng(q, v):
    res = psturng(q, 3, v)
    assert type(res) is float
    res_arr = psturng([q], 3, v)
    assert res_arr.shape == (1,)
    assert_allclose(res, res_arr[0], rtol=1e-12)


def test_solve_power_fsolve():
    # the root is found by fsolve, which returns an array
    kwds = {"df_num": 2, "df_denom": 50, "alpha": 0.05}
    solver = power.FTestPowerF2()
    res = solver.solve_power(effect_size=None, power=0.8, **kwds)
    # a float subclass that warns if it is indexed as the array was
    assert isinstance(res, float)
    assert np.ndim(res) == 0
    assert_allclose(solver.power(effect_size=res, **kwds), 0.8, rtol=1e-6)


@pytest.mark.parametrize("method", ["pearson", "kendall", "spearman", "quadrant"])
def test_transform_corr_normal_var(method):
    var = transform_corr_normal(0.3, method, return_var=True).var
    assert type(var) is float
    var_arr = transform_corr_normal(np.array([0.3]), method, return_var=True).var
    assert var_arr.shape == (1,)
    assert_allclose(var, var_arr[0], rtol=1e-12)


@pytest.mark.parametrize("alternative", ONE_SIDED)
@pytest.mark.parametrize("data", [Y, X[:, :1], X], ids=["1d", "one", "two"])
def test_one_sided_mean(data, alternative):
    shape = data.shape[1:]
    d1 = weightstats.DescrStatsW(data)
    cm = weightstats.CompareMeans(d1, weightstats.DescrStatsW(data + 0.1))
    ranks = rank_compare_2indep(data, data + 0.1)
    kwds = {"alternative": alternative}
    res = [
        d1.tconfint_mean(**kwds),
        d1.zconfint_mean(**kwds),
        cm.tconfint_diff(**kwds),
        cm.zconfint_diff(**kwds),
        weightstats.zconfint(data, **kwds),
        ranks.conf_int(**kwds),
        ranks.confint_lintransf(**kwds),
    ]
    for low, upp in res:
        assert np.shape(low) == np.shape(upp) == shape
        limit, finite = (upp, low) if alternative == "larger" else (-low, upp)
        assert_equal(limit, np.full(shape, np.inf))
        assert np.all(np.isfinite(finite))
        if shape == ():
            assert type(low) is type(upp) is float


@pytest.mark.parametrize("alternative", ONE_SIDED)
@pytest.mark.parametrize("count", [20, np.array([20]), np.array([20, 30])])
@pytest.mark.parametrize(
    "func, args",
    [
        (rates.confint_poisson, ()),
        (rates.tolerance_int_poisson, ()),
        (rates.confint_quantile_poisson, (0.9,)),
    ],
)
def test_one_sided_poisson(func, args, count, alternative):
    kwds = {"method": "exact-c", "alternative": alternative}
    res = func(count, 10, *args, **kwds)
    for limit in res:
        assert np.shape(limit) == np.shape(count)
        assert type(limit) is float or limit.dtype == np.float64
    if alternative == "larger":
        assert_equal(res[0], np.zeros(np.shape(count)))
    else:
        assert_equal(res[1], np.full(np.shape(count), np.inf))
    if np.ndim(count):
        index = pd.Index(range(5, 5 + len(count)))
        res_pd = func(pd.Series(count, index=index), 10, *args, **kwds)
        for limit, limit_pd in zip(res, res_pd, strict=True):
            pd.testing.assert_series_equal(limit_pd, pd.Series(limit, index=index))


@pytest.mark.parametrize("count", [20, np.array([20]), np.array([20, 30])])
def test_poisson_exact_statistic(count):
    # the two-sided test of two samples needs a SciPy whose binomtest accepts arrays
    kwds = {"alternative": "larger"}
    res = [
        rates.test_poisson(count, 10, value=1.5, method="exact-c"),
        rates.test_poisson(count, 10, value=1.5, method="midp-c"),
        rates.test_poisson_2indep(count, 50, 15, 50, method="exact-cond", **kwds),
        rates.test_poisson_2indep(count, 50, 15, 50, method="cond-midp", **kwds),
    ]
    for r in res:
        assert np.shape(r.statistic) == np.shape(r.pvalue) == np.shape(count)
        assert np.all(np.isnan(r.statistic))


@pytest.mark.parametrize("name", ["crit", "crit3"])
@pytest.mark.parametrize("prob", [0.1, 0.9999])
def test_tabledist(name, prob):
    crit = getattr(get_lilliefors_table("norm"), name)
    res = crit(prob, 30)
    assert type(res) is float
    res_arr = crit([prob], 30)
    assert res_arr.shape == (1,)
    assert_equal(res_arr[0], res)


def test_kde_multivariate_single_point():
    kde = KDEMultivariate(X, "cc", bw=[0.5, 0.5])
    cond = KDEMultivariateConditional(X[:, :1], X[:, 1:], "c", "c", bw=[0.5, 0.5])
    for func in (kde.pdf, kde.cdf):
        res = func(X[0])
        assert isinstance(res, float)
        assert_allclose(res, func(X[:2])[0], rtol=1e-12)
    for func in (cond.pdf, cond.cdf):
        res = func(X[:1, 0], X[:1, 1])
        assert isinstance(res, float)
        assert_allclose(res, func(X[:2, 0], X[:2, 1])[0], rtol=1e-12)


def test_kernel_regression_criteria():
    bw = np.array([0.8, 0.8])
    mod = KernelReg(Y, X, "cc", bw=bw)
    cens = KernelCensoredReg(
        np.maximum(Y, -1), X, "cc", bw=bw, reg_type="ll", censor_val=-1.0
    )
    assert type(mod.aic_hurvich(bw)) is float
    for model in (mod, cens):
        assert type(model.cv_loo(bw, model.est["ll"])) is float


def test_kernel_regression_discrete_statistic():
    exog = np.column_stack([np.arange(40) % 2, X[:, 0]])
    mod = KernelReg(Y, exog, "oc", bw=[0.3, 0.8])
    res = _TestRegCoefD(mod, [0], nboot=2, rng=np.random.default_rng(0))
    assert type(res.test_stat) is float


ELEMENTWISE = {
    "identity-deriv": links.Identity().deriv,
    "identity-deriv2": links.Identity().deriv2,
    "identity-inverse_deriv": links.Identity().inverse_deriv,
    "identity-inverse_deriv2": links.Identity().inverse_deriv2,
    "cdflink-deriv2": links.CDFLink().deriv2,
    "cdflink-inverse_deriv2": links.CDFLink().inverse_deriv2,
    "constant": varfuncs.constant,
    "constant-deriv": varfuncs.constant.deriv,
    "mu-deriv": varfuncs.mu.deriv,
    "mu_squared-deriv": varfuncs.mu_squared.deriv,
    "gaussian-fitted": families.Gaussian().fitted,
    "gaussian-predict": families.Gaussian().predict,
    "tweedie": lambda x: families.Tweedie(var_power=1.5).loglike_obs(x, 0.5),
    "tweedie-eql": lambda x: families.Tweedie(var_power=1.5, eql=True).loglike_obs(
        x, 0.5
    ),
    "ls-psi": norms.LeastSquares().psi,
    "ls-weights": norms.LeastSquares().weights,
    "ls-psi_deriv": norms.LeastSquares().psi_deriv,
    "tev-deriv2": lambda x: depfunc_ev.TEV().deriv2(x, 0.3, 4.0),
    "bernstein-cdf": lambda x: BernsteinDistributionUV(np.linspace(0, 1, 6)).cdf(
        x, method="bpoly"
    ),
    "independence-pdf": lambda x: IndependenceCopula().pdf(np.stack([x, x], axis=-1)),
}


@pytest.mark.parametrize("name", ELEMENTWISE)
def test_elementwise_scalar(name):
    func = ELEMENTWISE[name]
    res = func(0.4)
    assert isinstance(res, float)
    res_arr = func(np.array([0.4]))
    assert res_arr.shape == (1,)
    assert_allclose(res, res_arr[0], rtol=1e-12)
    assert func(np.array([0.4, 0.6])).shape == (2,)
