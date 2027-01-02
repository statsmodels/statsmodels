import copy
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.imputation.bayes_mi import MI, BayesGaussMI
from statsmodels.imputation.tests.results import results_barnard_rubin
from statsmodels.tools.sm_exceptions import LabelMatchingWarning


def test_pat_all_patterns():
    # Every one of the 2**10 - 1 patterns with a missing value is distinct.
    # The patterns were identified by a weighted sum of the missing value
    # indicators, which is the same for some distinct patterns of six or
    # more variables.
    p = 10
    codes = np.arange(2**p)
    mask = (codes[:, None] >> np.arange(p)) & 1 == 1
    x = np.where(mask, np.nan, 1.0 + codes[:, None])
    bm = BayesGaussMI(x)
    assert len(bm.patterns) == 2**p - 1
    assert_equal([pat.tolist() for pat in bm.patterns], [[i] for i in codes[1:]])


def test_pat_six_variables():
    # Rows missing variables 2, 3 and 4 and rows missing variables 1, 4 and
    # 5 were one pattern, so the Gibbs sampler imputed the wrong cells, left
    # missing values in the data and made the mean and covariance NaN.
    rng = np.random.default_rng(4528)
    cov = 0.5 * np.eye(6) + 0.5
    x = rng.multivariate_normal(np.zeros(6), cov, size=100)
    x[:20, [2, 3, 4]] = np.nan
    x[20:40, [1, 4, 5]] = np.nan
    x_orig = x.copy()
    mask = np.isnan(x_orig)
    bm = BayesGaussMI(x, rng=np.random.default_rng(1))
    assert_equal(bm.patterns[0], np.arange(20))
    assert_equal(bm.patterns[1], np.arange(20, 40))
    bm.update()
    assert np.isfinite(bm.mean).all()
    assert np.isfinite(bm.cov).all()

    # Each pattern is drawn from its conditional normal distribution
    mean, cov = bm.mean.copy(), bm.cov.copy()
    rng = copy.deepcopy(bm.rng)
    bm.update_data()
    assert_equal(bm.data[~mask], x_orig[~mask])
    for rows, miss in ((np.arange(20), [2, 3, 4]), (np.arange(20, 40), [1, 4, 5])):
        obs = [j for j in range(6) if j not in miss]
        coef = np.linalg.solve(cov[np.ix_(obs, obs)], cov[np.ix_(obs, miss)])
        cmean = mean[miss] + (x_orig[np.ix_(rows, obs)] - mean[obs]) @ coef
        ccov = cov[np.ix_(miss, miss)] - cov[np.ix_(miss, obs)] @ coef
        u = rng.normal(size=(len(rows), len(miss)))
        expected = cmean + u @ np.linalg.cholesky(ccov).T
        assert_allclose(bm.data[np.ix_(rows, miss)], expected, rtol=1e-10)

    # The analysis through MI has finite estimates
    mi = MI(bm, sm.OLS, lambda d: (d[:, 0], d[:, 1:]), burn=0, nrep=3, skip=1)
    r = mi.fit(use_t=False)
    assert np.isfinite(r.params).all()
    assert np.isfinite(r.bse).all()


def test_pat():

    x = np.asarray(
        [
            [1, np.nan, 3],
            [np.nan, 2, np.nan],
            [3, np.nan, 0],
            [np.nan, 1, np.nan],
            [3, 2, 1],
        ]
    )
    bm = BayesGaussMI(x)
    assert_allclose(bm.patterns[0], np.r_[0, 2])
    assert_allclose(bm.patterns[1], np.r_[1, 3])


def test_column_without_observed_values():
    x = np.ones((5, 3))
    x[:, 1] = np.nan
    with pytest.raises(ValueError, match="Column 1 has no observed values"):
        BayesGaussMI(x)


def _gibbs_data():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(40, 3)) + np.r_[1.0, -1.0, 2.0]
    x[:5, 0] = np.nan
    x[5:9, 2] = np.nan
    return x


def test_update_data_by_hand():
    # The missing values are drawn from their normal distribution given the
    # observed values of the same row, at the current mean and covariance.
    x = _gibbs_data()
    imp = BayesGaussMI(x.copy(), rng=np.random.default_rng(4))
    imp.update()
    mean, cov = imp.mean.copy(), imp.cov.copy()
    rng = copy.deepcopy(imp.rng)
    imp.update_data()

    mask = np.isnan(x)
    assert_equal(imp.data[~mask], x[~mask])
    for rows, miss in ((np.arange(5), [0]), (np.arange(5, 9), [2])):
        obs = [j for j in range(3) if j not in miss]
        coef = np.linalg.solve(cov[np.ix_(obs, obs)], cov[np.ix_(obs, miss)])
        cmean = mean[miss] + (x[np.ix_(rows, obs)] - mean[obs]) @ coef
        ccov = cov[np.ix_(miss, miss)] - cov[np.ix_(miss, obs)] @ coef
        u = rng.normal(size=(len(rows), len(miss)))
        expected = cmean + u @ np.linalg.cholesky(ccov).T
        assert_allclose(imp.data[np.ix_(rows, miss)], expected, rtol=1e-10)


def test_update_mean_cov_by_hand():
    # Conjugate updates with a N(0, mean_prior) prior for the mean and an
    # inverse Wishart(cov_prior, cov_prior_df) prior for the covariance.
    x = _gibbs_data()
    n, p = x.shape
    mean_prior = np.diag([2.0, 3.0, 4.0]) + 0.5
    cov_prior = np.array([[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.0]])
    imp = BayesGaussMI(
        x,
        mean_prior=mean_prior,
        cov_prior=cov_prior,
        cov_prior_df=3.5,
        rng=np.random.default_rng(5),
    )
    imp.update()
    data, cov = imp.data.copy(), imp.cov.copy()

    rng = copy.deepcopy(imp.rng)
    imp.update_mean()
    cov_inv = np.linalg.inv(cov)
    post_cov = np.linalg.inv(n * cov_inv + np.linalg.inv(mean_prior))
    post_mean = post_cov @ cov_inv @ data.sum(0)
    z = rng.normal(0, 1, p)
    expected = post_mean + np.linalg.cholesky(post_cov) @ z
    assert_allclose(imp.mean, expected, rtol=1e-8)

    rng = copy.deepcopy(imp.rng)
    imp.update_cov()
    resid = data - imp.mean
    scale = resid.T @ resid + cov_prior
    # The degrees of freedom n + cov_prior_df are rounded up to 44
    w = rng.normal(size=(44, p)) @ np.linalg.cholesky(np.linalg.inv(scale)).T
    assert_allclose(imp.cov, np.linalg.inv(w.T @ w), rtol=1e-8)


def test_2x2():

    # Generate correlated data with mean and variance
    rs = np.random.RandomState(3434)
    x = rs.normal(size=(1000, 2))
    r = 0.5
    x[:, 1] = r * x[:, 0] + np.sqrt(1 - r**2) * x[:, 1]
    x[:, 0] *= 2
    x[:, 1] *= 3
    x[:, 0] += 1
    x[:, 1] -= 2

    # Introduce some missing values
    u = rs.normal(size=x.shape[0])
    x[u > 1, 0] = np.nan
    u = rs.normal(size=x.shape[0])
    x[u > 1, 1] = np.nan

    bm = BayesGaussMI(x, rng=rs)

    # Burn-in
    for _ in range(500):
        bm.update()

    # Estimate the posterior mean
    mean = 0
    cov = 0
    dmean = 0
    dcov = 0
    for _ in range(500):
        bm.update()
        mean += bm.mean
        cov += bm.cov
        dmean += bm.data.mean(0)
        dcov += np.cov(bm.data.T)
    mean /= 500
    cov /= 500
    dmean /= 500
    dcov /= 500

    assert_allclose(mean, np.r_[1, -2], 0.1)
    assert_allclose(dmean, np.r_[1, -2], 0.1)
    assert_allclose(cov, np.asarray([[4, 6 * r], [6 * r, 9]]), 0.1)
    assert_allclose(dcov, np.asarray([[4, 6 * r], [6 * r, 9]]), 0.1)


@pytest.mark.parametrize("kind", ["ndarray", "list", "DataFrame"])
def test_data_not_modified(kind):
    # The imputed values were written into the caller's ndarray (and into a
    # DataFrame without copy-on-write), so a second imputer or analysis of
    # the same data saw no missing values.
    rng = np.random.default_rng(2829)
    x = rng.normal(size=(50, 3))
    x[:10, 0] = np.nan
    x[5:15, 2] = np.nan
    orig = x.copy()
    if kind == "list":
        data = x.tolist()
    elif kind == "DataFrame":
        data = pd.DataFrame(x, columns=["a", "b", "c"])
    else:
        data = x

    imp = BayesGaussMI(data, rng=np.random.default_rng(0))
    for _ in range(3):
        imp.update()
    assert_equal(np.asarray(data, dtype=float), orig)
    assert_equal(x, orig)
    imputed = np.asarray(imp.data)
    assert not np.isnan(imputed).any()
    mask = np.isnan(orig)
    assert_equal(imputed[~mask], orig[~mask])
    if kind == "DataFrame":
        assert list(imp.data.columns) == ["a", "b", "c"]

    # A second imputer of the same data has the same missing data patterns
    imp2 = BayesGaussMI(data, rng=np.random.default_rng(0))
    assert len(imp2.patterns) == 3
    assert_equal(np.concatenate(imp2.patterns), np.arange(15))


def test_MI():

    rs = np.random.RandomState(414)
    x = rs.normal(size=(200, 4))
    x[[1, 3, 9], 0] = np.nan
    x[[1, 4, 3], 1] = np.nan
    x[[2, 11, 21], 2] = np.nan
    x[[11, 22, 99], 3] = np.nan

    def model_args_fn(x):
        # Return endog, exog
        # Regress x0 on x1 and x2
        if type(x) is np.ndarray:
            return (x[:, 0], x[:, 1:])
        else:
            return (x.iloc[:, 0].values, x.iloc[:, 1:].values)

    for _ in (0, 1):
        rs = np.random.RandomState(2342)
        imp = BayesGaussMI(x.copy(), rng=rs)
        mi = MI(imp, sm.OLS, model_args_fn, burn=0)
        r = mi.fit(use_t=False)
        r.summary()  # smoke test
        # TODO: why does the test tolerance need to be so slack?
        # There is unexpected variation across versions
        assert_allclose(r.params, np.r_[-0.05347919, -0.02479701, 0.10075517], 0.25, 0)

        c = np.asarray(
            [
                [0.00418232, 0.00029746, -0.00035057],
                [0.00029746, 0.00407264, 0.00019496],
                [-0.00035057, 0.00019496, 0.00509413],
            ]
        )
        assert_allclose(r.cov_params(), c, 0.3, 0)

        # Test with ndarray and pandas input
        x = pd.DataFrame(x)


class FixedImputer:
    """Imputer that cycles through a fixed list of imputed data sets"""

    def __init__(self, datasets):
        self.datasets = datasets
        self.n_updates = 0
        self.data = datasets[0]

    def update(self):
        self.data = self.datasets[self.n_updates % len(self.datasets)]
        self.n_updates += 1


def _fixed_datasets():
    y = [1.2, 0.4, 2.5, 1.9, 3.1, 0.7, 2.2, 1.5]
    x1 = [0.5, -0.3, 1.1, 0.8, 1.6, -0.2, 0.9, 0.4]
    x2 = [1.0, 2.0, 0.5, 1.5, 0.2, 2.5, 1.2, 0.8]
    datasets = []
    for imp_x1, imp_x2 in zip(
        [(-0.1, 1.4), (0.3, 1.9), (-0.6, 1.2)], [1.9, 0.6, 1.1], strict=True
    ):
        d = np.column_stack([y, x1, x2])
        d[[1, 4], 1] = imp_x1
        d[6, 2] = imp_x2
        datasets.append(d)
    return datasets


def _endog_exog(d):
    return d[:, 0], sm.add_constant(d[:, 1:])


# Rubin's rules for lm(y ~ x1 + x2) fit to the three data sets of
# _fixed_datasets, from mitools::MIcombine (params and covariance) and
# mice::pool (lambda) in R 4.6.2.  The HC1 covariance uses
# MIcombine(lapply(fits, coef), lapply(fits, vcovHC, type = "HC1")).
MI_PARAMS = [1.0919803336971758, 1.2817327886545791, -0.1535519214322745]
MI_COV = [
    [0.47405384750497859, -0.33059229602197027, -0.22531786728725622],
    [-0.33059229602197027, 0.26264060701871489, 0.15857847131635583],
    [-0.22531786728725622, 0.15857847131635583, 0.11979965648443011],
]
MI_LAMBDA = [0.44996479536380291, 0.57256126003452756, 0.42068631058434636]
MI_COV_HC1 = [
    [0.36844749905989593, -0.24860851405152340, -0.17904692419683213],
    [-0.24860851405152373, 0.19635515409069271, 0.12043057575664001],
    [-0.17904692419683232, 0.12043057575663998, 0.10204560089523057],
]


def test_MI_rubin_rules():
    imp = FixedImputer(_fixed_datasets())
    mi = MI(imp, sm.OLS, _endog_exog, burn=0, nrep=3, skip=0)
    r = mi.fit(results_cb=lambda res: res, use_t=False)

    assert_allclose(r.params, MI_PARAMS, rtol=1e-10)
    assert_allclose(r.cov_params(), MI_COV, rtol=1e-10)
    assert_allclose(r.bse, np.sqrt(np.diag(MI_COV)), rtol=1e-10)
    assert_allclose(r.fmi, MI_LAMBDA, rtol=1e-10)
    assert len(r.results) == 3
    for res, d in zip(r.results, _fixed_datasets(), strict=True):
        assert_allclose(res.model.exog[:, 1:], d[:, 1:])

    table = r.summary().tables[1]
    assert_allclose(table["Coef."].to_numpy(dtype=float), MI_PARAMS, rtol=1e-10)
    assert_allclose(table["FMI"].to_numpy(dtype=float), MI_LAMBDA, rtol=1e-10)


class OLSNoDfResid:
    """OLS as an analysis model whose results have no df_resid"""

    def __init__(self, model):
        self.model = model

    @classmethod
    def from_formula(cls, formula, data):
        return cls(sm.OLS.from_formula(formula, data))

    def fit(self):
        res = self.model.fit()
        return SimpleNamespace(params=res.params, cov_params=res.cov_params)


def _mi_imputed_datasets(model):
    imp = FixedImputer(results_barnard_rubin.imputed_datasets())
    return MI(imp, model, lambda d: (d,), formula="y ~ x1 + x2", burn=0, nrep=5, skip=0)


@pytest.mark.parametrize("complete_df", [True, False])
def test_MI_barnard_rubin(complete_df):
    # use_t=True gives t inference with the Barnard-Rubin degrees of freedom
    # and the fraction of missing information with the df term, using the
    # df_resid of OLS (57) or, if the results have none, the large-sample
    # degrees of freedom.
    res = results_barnard_rubin
    expected = res.dfcom_57 if complete_df else res.dfcom_inf
    mi = _mi_imputed_datasets(sm.OLS if complete_df else OLSNoDfResid)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = mi.fit(use_t=True)

    assert r.use_t
    assert_allclose(r.params, res.params, rtol=1e-10)
    assert_allclose(r.bse, res.bse, rtol=1e-10)
    assert_allclose(r.lambda_, res.lam, rtol=1e-10)
    assert_allclose(r.df_resid, expected["dfcom"], rtol=1e-15)
    assert_allclose(r.df_resid_inference, expected["df"], rtol=1e-10)
    assert_allclose(r.fmi, expected["fmi"], rtol=1e-10)
    assert_allclose(r.pvalues, expected["pvalues"], rtol=1e-10)
    assert_allclose(r.conf_int(), expected["conf_int_95"], rtol=1e-10)
    assert_allclose(r.conf_int(0.1), expected["conf_int_90"], rtol=1e-10)
    if complete_df:
        table = r.summary().tables[1]
        pvalues = table["P>|t|"].to_numpy(dtype=float)
        assert_allclose(pvalues, expected["pvalues"], rtol=1e-10)
        fmi = table["FMI"].to_numpy(dtype=float)
        assert_allclose(fmi, expected["fmi"], rtol=1e-10)


@pytest.mark.parametrize("use_t", ["no", 1])
def test_MI_use_t_invalid(use_t):
    mi = _mi_imputed_datasets(sm.OLS)
    with pytest.raises(TypeError, match="use_t must be a bool"):
        mi.fit(use_t=use_t)


@pytest.mark.parametrize("use_t", [None, False])
def test_MI_use_t_normal(use_t):
    # use_t=False keeps the normal distribution and the FMI without the df
    # term; the default does the same with a FutureWarning
    res = results_barnard_rubin
    mi = _mi_imputed_datasets(sm.OLS)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        r = mi.fit(use_t=use_t)
    if use_t is None:
        assert len(record) == 1
        assert record[0].category is FutureWarning
        assert "After statsmodels 0.18 is released" in str(record[0].message)
        assert record[0].filename == __file__
    else:
        assert len(record) == 0

    assert not r.use_t
    assert not hasattr(r, "df_resid_inference")
    assert_allclose(r.fmi, res.lam, rtol=1e-10)
    assert_allclose(r.lambda_, res.lam, rtol=1e-10)
    params, bse = np.asarray(res.params), np.asarray(res.bse)
    assert_allclose(r.pvalues, 2 * stats.norm.sf(np.abs(params / bse)), rtol=1e-9)
    q = stats.norm.ppf(0.975) * bse
    expected = np.column_stack([params - q, params + q])
    assert_allclose(r.conf_int(), expected, rtol=1e-10)


@pytest.mark.parametrize("hypothesis", list(results_barnard_rubin.contrasts))
def test_MI_t_test_rubin(hypothesis):
    # With use_t=True, a t test of one restriction has the Barnard-Rubin
    # degrees of freedom of its estimates in the fits (mice::pool.scalar).
    # It returned one p-value for the degrees of freedom of each parameter.
    expected = results_barnard_rubin.contrasts[hypothesis]
    r = _mi_imputed_datasets(sm.OLS).fit(use_t=True)
    t = r.t_test(hypothesis, future_shape=True)
    assert t.distribution == "t"
    assert_allclose(t.effect, [expected["effect"]], rtol=1e-10)
    assert_allclose(t.sd, [expected["sd"]], rtol=1e-10)
    assert_allclose(t.df_denom, [expected["df_57"]], rtol=1e-10)
    assert np.shape(t.pvalue) == (1,)
    assert_allclose(t.pvalue, expected["pvalue_57"], rtol=1e-9)
    assert_allclose(t.conf_int(), [expected["conf_int_57"]], rtol=1e-10)


@pytest.mark.parametrize("use_t", [True, False])
@pytest.mark.parametrize("hypothesis", list(results_barnard_rubin.d1))
def test_MI_f_test_d1(hypothesis, use_t):
    # An F test of two or more restrictions is D1 with the degrees of freedom
    # of Reiter (2007), as mice::D1, whatever use_t
    expected = results_barnard_rubin.d1[hypothesis]
    r = _mi_imputed_datasets(sm.OLS).fit(use_t=use_t)
    for f in (r.f_test(hypothesis), r.wald_test(hypothesis, use_f=True)):
        assert f.distribution == "F"
        assert_allclose(f.fvalue, expected["F"], rtol=1e-10)
        assert f.df_num == expected["df_num"]
        assert_allclose(f.df_denom, expected["df_57"], rtol=1e-10)
        assert_allclose(f.pvalue, expected["pvalue_57"], rtol=1e-9)


def test_MI_tests_normal():
    # With use_t=False, t_test and wald_test use the pooled covariance with
    # the normal and the chi-square distribution.  t_test raised an
    # AttributeError.
    res = results_barnard_rubin
    expected = res.contrasts["Intercept - x1 = 1"]
    r = _mi_imputed_datasets(sm.OLS).fit(use_t=False)
    t = r.t_test("Intercept - x1 = 1", future_shape=True)
    z = expected["tvalue"]
    assert t.distribution == "norm"
    assert_allclose(t.effect, [expected["effect"]], rtol=1e-10)
    assert_allclose(t.sd, [expected["sd"]], rtol=1e-10)
    assert_allclose(t.pvalue, 2 * stats.norm.sf(abs(z)), rtol=1e-9)
    b = np.asarray(res.params)[1:]
    stat = b @ np.linalg.solve(r.cov_params()[1:, 1:], b)
    w = r.wald_test("x1 = 0, x2 = 0")
    assert w.distribution == "chi2"
    assert_allclose(w.statistic, stat, rtol=1e-10)
    assert_allclose(w.pvalue, stats.chi2.sf(stat, 2), rtol=1e-9)


@pytest.mark.parametrize("how", ["fit_args", "fit_kwds"])
def test_MI_fit_args_fit_kwds(how):
    # OLS.fit(method, cov_type) through fit_args, or cov_type through fit_kwds
    if how == "fit_args":
        kwds = {"fit_args": lambda d: ["pinv", "HC1"]}
    else:
        kwds = {"fit_kwds": lambda d: {"cov_type": "HC1"}}
    imp = FixedImputer(_fixed_datasets())
    mi = MI(imp, sm.OLS, _endog_exog, burn=0, nrep=3, skip=0, **kwds)
    r = mi.fit(use_t=False)
    assert_allclose(r.params, MI_PARAMS, rtol=1e-10)
    assert_allclose(r.cov_params(), MI_COV_HC1, rtol=1e-10)


def test_MI_xfunc():
    # Doubling x2 before the fit halves its coefficient and quarters its
    # variance, and leaves the other parameters and the FMI unchanged.
    imp = FixedImputer(_fixed_datasets())
    mi = MI(
        imp,
        sm.OLS,
        _endog_exog,
        burn=0,
        nrep=3,
        skip=0,
        xfunc=lambda d: d * np.r_[1.0, 1.0, 2.0],
    )
    r = mi.fit(use_t=False)
    scale = np.r_[1.0, 1.0, 0.5]
    assert_allclose(r.params, np.asarray(MI_PARAMS) * scale, rtol=1e-10)
    assert_allclose(r.cov_params(), np.outer(scale, scale) * MI_COV, rtol=1e-10)
    assert_allclose(r.fmi, MI_LAMBDA, rtol=1e-10)


def test_MI_stat():
    # Test for MI where we know statistically what should happen. The
    # analysis model is x0 ~ x1 with standard error 1/sqrt(n) for the
    # slope parameter.  The nominal n is 1000, but half of the cases
    # have missing x1.  Then we introduce x2 that is either
    # independent of x1, or almost perfectly correlated with x1.  In
    # the first case the SE is 1/sqrt(500), in the second case the SE
    # is 1/sqrt(1000).

    rs = np.random.RandomState(414)
    z = rs.normal(size=(1000, 3))
    z[:, 0] += 0.5 * z[:, 1]

    # Control the degree to which x2 proxies for x1
    exp = [1 / np.sqrt(500), 1 / np.sqrt(1000)]
    fmi = [0.5, 0]
    for j, r in enumerate((0, 0.9999)):

        x = z.copy()
        x[:, 2] = r * x[:, 1] + np.sqrt(1 - r**2) * x[:, 2]
        x[0:500, 1] = np.nan

        def model_args(x):
            # Return endog, exog
            # Regress x1 on x2
            return (x[:, 0], x[:, 1])

        rs = np.random.RandomState(2342)
        imp = BayesGaussMI(x.copy(), rng=rs)
        mi = MI(imp, sm.OLS, model_args, nrep=100, skip=10)
        r = mi.fit(use_t=False)

        # Check the SE
        d = np.abs(r.bse[0] - exp[j]) / exp[j]
        assert d < 0.03

        # Check the FMI
        d = np.abs(r.fmi[0] - fmi[j])
        assert d < 0.05


def test_mi_formula():

    rs = np.random.RandomState(414)
    x = rs.normal(size=(200, 4))
    x[[1, 3, 9], 0] = np.nan
    x[[1, 4, 3], 1] = np.nan
    x[[2, 11, 21], 2] = np.nan
    x[[11, 22, 99], 3] = np.nan
    df = pd.DataFrame({"y": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "x3": x[:, 3]})
    fml = "y ~ 0 + x1 + x2 + x3"

    def model_kwds_fn(x):
        return {"data": x}

    rs = np.random.RandomState(2342)
    imp = BayesGaussMI(df.copy(), rng=rs)
    mi = MI(imp, sm.OLS, formula=fml, burn=0, model_kwds_fn=model_kwds_fn)

    def results_cb(x):
        return x

    r = mi.fit(results_cb=results_cb, use_t=False)
    r.summary()  # smoke test
    # TODO: why does the test tolerance need to be so slack?
    # There is unexpected variation across versions
    assert_allclose(r.params, np.r_[-0.05347919, -0.02479701, 0.10075517], 0.25, 0)

    c = np.asarray(
        [
            [0.00418232, 0.00029746, -0.00035057],
            [0.00029746, 0.00407264, 0.00019496],
            [-0.00035057, 0.00019496, 0.00509413],
        ]
    )
    assert_allclose(r.cov_params(), c, 0.3, 0)

    assert_equal(len(r.results), 20)


# Labelled priors. The rows and columns of mean_prior and cov_prior are paired
# with the columns of data by position, with a LabelMatchingWarning where
# matching them by label changes the result, and matched with the option
# future.match_labels on.
LABEL_COLUMNS = ["a", "b", "c"]
LABEL_ORDER = ["c", "a", "b"]


def _bayes_label_data():
    rng = np.random.default_rng(20261221)
    data = rng.standard_normal((40, 3)) @ np.array(
        [[1.0, 0.5, 0.2], [0.0, 1.0, 0.4], [0.0, 0.0, 1.0]]
    )
    data[rng.uniform(size=(40, 3)) < 0.15] = np.nan
    mean_prior = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 3.0]])
    cov_prior = np.array([[1.0, 0.1, 0.0], [0.1, 2.0, 0.4], [0.0, 0.4, 1.5]])
    return data, mean_prior, cov_prior


def _bayes_label_update(data, mean_prior, cov_prior):
    imp = BayesGaussMI(
        data, mean_prior=mean_prior, cov_prior=cov_prior, rng=np.random.default_rng(1)
    )
    imp.update()
    return np.r_[
        np.asarray(imp.mean_prior).ravel(),
        np.asarray(imp.cov_prior).ravel(),
        imp.mean,
        imp.cov.ravel(),
    ]


def _frame(values, labels=LABEL_COLUMNS):
    return pd.DataFrame(values, index=labels, columns=labels)


@pytest.mark.parametrize("data_type", ["DataFrame", "default columns", "ndarray"])
def test_priors_labels_reordered(data_type):
    data, mean_prior, cov_prior = _bayes_label_data()
    labels, order = LABEL_COLUMNS, LABEL_ORDER
    if data_type == "default columns":
        labels, order = [0, 1, 2], [2, 0, 1]
    frame = pd.DataFrame(data, columns=labels)
    if data_type == "ndarray":
        # Without columns, the priors are matched to each other
        frame = data
        mean_prior_l = _frame(mean_prior)
    else:
        mean_prior_l = _frame(mean_prior, labels).loc[order, order]
    cov_prior_l = _frame(cov_prior, labels).loc[order, order]
    positional = _bayes_label_update(
        data, mean_prior_l.to_numpy(), cov_prior_l.to_numpy()
    )
    with pytest.warns(LabelMatchingWarning, match="BayesGaussMI pairs") as rec:
        actual = _bayes_label_update(frame, mean_prior_l, cov_prior_l)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    assert_allclose(actual, positional, rtol=1e-12)
    expected = _bayes_label_update(data, mean_prior, cov_prior)
    with option_context("future.match_labels", True):
        actual = _bayes_label_update(frame, mean_prior_l, cov_prior_l)
    assert_allclose(actual, expected, rtol=1e-12)
    assert not np.allclose(positional, expected)


def test_priors_labels_different():
    data, mean_prior, cov_prior = _bayes_label_data()
    frame = pd.DataFrame(data, columns=LABEL_COLUMNS)
    other = _frame(mean_prior, ["x", "y", "z"])
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = _bayes_label_update(frame, other, cov_prior)
    assert_allclose(actual, _bayes_label_update(data, mean_prior, cov_prior))
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            _bayes_label_update(frame, other, cov_prior)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", ["identical", "default index", "arrays", "none"])
def test_priors_labels_unchanged(case, option):
    data, mean_prior, cov_prior = _bayes_label_data()
    frame = pd.DataFrame(data, columns=LABEL_COLUMNS)
    if case == "identical":
        priors = _frame(mean_prior), _frame(cov_prior)
    elif case == "default index":
        priors = pd.DataFrame(mean_prior), pd.DataFrame(cov_prior)
    elif case == "arrays":
        priors = mean_prior, cov_prior
    else:
        priors = None, None
        mean_prior = cov_prior = np.eye(3)
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _bayes_label_update(frame, *priors)
    assert_allclose(actual, _bayes_label_update(data, mean_prior, cov_prior))


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
def test_cov_prior_df_numpy_int_scalar(int_type):
    # A NumPy integer cov_prior_df kept its dtype when the number of
    # observations was added. With 300 observations int8 and uint8 overflowed
    rng = np.random.default_rng(9)
    x = rng.standard_normal((300, 3))
    x[:, 1] += x[:, 0]
    x[rng.uniform(size=300) < 0.2, 1] = np.nan
    expected = BayesGaussMI(x, cov_prior_df=3, rng=np.random.default_rng(12))
    imp = BayesGaussMI(x, cov_prior_df=int_type(3), rng=np.random.default_rng(12))
    for _ in range(3):
        expected.update()
        imp.update()
    assert_allclose(imp.mean, expected.mean, rtol=1e-12)
    assert_allclose(imp.cov, expected.cov, rtol=1e-12)
    assert_allclose(imp.data, expected.data, rtol=1e-12)


@pytest.mark.slow
def test_posterior_moments_norm2_r():
    # Data augmentation by R norm2::mcmcNorm, 4e5 iterations, see
    # results/generate_results_imputation.R. norm2 has a flat prior for the
    # mean, approximated here by a prior with a large variance, and the same
    # parametrization of the inverse Wishart prior.
    path = Path(__file__).parent / "results"
    res = pd.read_csv(path / "imputation_r.csv")
    res = {name: g["value"].to_numpy() for name, g in res.groupby("name")}
    x = pd.read_csv(path / "imputation_data.csv")[["y", "x1", "x2"]]
    imp = BayesGaussMI(
        x.to_numpy(),
        mean_prior=1e8 * np.eye(3),
        cov_prior=2 * np.eye(3),
        cov_prior_df=4,
        rng=np.random.default_rng(61),
    )
    mean, cov = [], []
    tril = ([0, 1, 2, 1, 2, 2], [0, 0, 0, 1, 1, 2])
    for i in range(10200):
        imp.update()
        if i >= 200:
            mean.append(imp.mean)
            cov.append(imp.cov[tril])
    for draws, name in ((mean, "norm2_mean"), (cov, "norm2_cov")):
        sd = res[f"{name}_sd"]
        # The standard error of the simulation is 0.01 to 0.016 posterior
        # standard deviations for the averages
        diff = (np.mean(draws, axis=0) - res[name]) / sd
        assert_allclose(diff, np.zeros(len(sd)), atol=0.06)
        assert_allclose(np.std(draws, axis=0), sd, rtol=0.05)
