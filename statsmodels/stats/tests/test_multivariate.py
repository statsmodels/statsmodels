"""
Created on Sun Nov  5 14:48:19 2017

Author: Josef Perktold
"""
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.stats import weightstats
import statsmodels.stats.multivariate as smmv  # pytest cannot import test_xxx
from statsmodels.stats.multivariate import confint_mvmean_fromstats
from statsmodels.tools.testing import Holder


@pytest.mark.parametrize("shape", ["1d", "column"])
def test_mvmean_one_variable(shape):
    # With one variable Hotelling's T^2 is the square of the t statistic and
    # the F test is the two-sided t test; the confidence interval is the t
    # interval. A 1-d array raised ValueError in confint_mvmean; #11303 and
    # #11411 fixed test_mvmean and test_mvmean_2indep.
    from scipy import stats

    rs = np.random.default_rng(5150)
    x = rs.normal(0.3, 1.0, size=25)
    y = rs.normal(0.0, 1.0, size=30)
    xx, yy = (x, y) if shape == "1d" else (x[:, None], y[:, None])

    res = smmv.test_mvmean(xx, 0.1)
    tt = stats.ttest_1samp(x, 0.1)
    assert_allclose(res.t2, tt.statistic**2, rtol=1e-12)
    assert_allclose(res.statistic, tt.statistic**2, rtol=1e-12)
    assert_allclose(res.pvalue, tt.pvalue, rtol=1e-10)
    assert_equal(res.df, (1, 24))

    res = smmv.test_mvmean_2indep(xx, yy)
    tt = stats.ttest_ind(x, y)
    assert_allclose(res.t2, tt.statistic**2, rtol=1e-12)
    assert_allclose(res.pvalue, tt.pvalue, rtol=1e-10)
    assert_equal(res.df, (1, 53))

    low, upp, values = smmv.confint_mvmean(xx, alpha=0.1)
    ci = weightstats.DescrStatsW(x).tconfint_mean(alpha=0.1)
    assert_allclose(np.concatenate([low, upp]), ci, rtol=1e-12)
    assert_allclose(values, [x.mean()], rtol=1e-13)


def test_mv_mean():
    # names = ['id', 'mpg1', 'mpg2', 'add']
    x = np.asarray([[1.0, 24.0, 23.5, 1.0],
                    [2.0, 25.0, 24.5, 1.0],
                    [3.0, 21.0, 20.5, 1.0],
                    [4.0, 22.0, 20.5, 1.0],
                    [5.0, 23.0, 22.5, 1.0],
                    [6.0, 18.0, 16.5, 1.0],
                    [7.0, 17.0, 16.5, 1.0],
                    [8.0, 28.0, 27.5, 1.0],
                    [9.0, 24.0, 23.5, 1.0],
                    [10.0, 27.0, 25.5, 1.0],
                    [11.0, 21.0, 20.5, 1.0],
                    [12.0, 23.0, 22.5, 1.0],
                    [1.0, 20.0, 19.0, 0.0],
                    [2.0, 23.0, 22.0, 0.0],
                    [3.0, 21.0, 20.0, 0.0],
                    [4.0, 25.0, 24.0, 0.0],
                    [5.0, 18.0, 17.0, 0.0],
                    [6.0, 17.0, 16.0, 0.0],
                    [7.0, 18.0, 17.0, 0.0],
                    [8.0, 24.0, 23.0, 0.0],
                    [9.0, 20.0, 19.0, 0.0],
                    [10.0, 24.0, 22.0, 0.0],
                    [11.0, 23.0, 22.0, 0.0],
                    [12.0, 19.0, 18.0, 0.0]])

    res = smmv.test_mvmean(x[:, 1:3], [21, 21])

    res_stata = Holder(p_F=1.25062334808e-09,
                       df_r=22,
                       df_m=2,
                       F=59.91609589041116,
                       T2=125.2791095890415)

    assert_allclose(res.statistic, res_stata.F, rtol=1e-10)
    assert_allclose(res.pvalue, res_stata.p_F, rtol=1e-10)
    assert_allclose(res.t2, res_stata.T2, rtol=1e-10)
    assert_equal(res.df, [res_stata.df_m, res_stata.df_r])

    statistic, pvalue = smmv.test_mvmean(x[:, 1:3], [21, 21], return_results=False)
    assert_allclose(statistic, res_stata.F, rtol=1e-10)
    assert_allclose(pvalue, res_stata.p_F, rtol=1e-10)

    # diff of paired sample
    mask = x[:, -1] == 1
    x1 = x[mask, 1:3]
    x0 = x[~mask, 1:3]
    res_p = smmv.test_mvmean(x1 - x0, [0, 0])

    # result Stata hotelling
    res_stata = Holder(T2=9.698067632850247,
                       df=10,
                       k=2,
                       N=12,
                       F=4.4082126,  # not in return List
                       p_F=0.0424)  # not in return List

    res = res_p
    assert_allclose(res.statistic, res_stata.F, atol=5e-7)
    assert_allclose(res.pvalue, res_stata.p_F, atol=5e-4)
    assert_allclose(res.t2, res_stata.T2, rtol=1e-10)
    assert_equal(res.df, [res_stata.k, res_stata.df])

    # mvtest means diff1 diff2, zero
    res_stata = Holder(p_F=.0423949782937231,
                       df_r=10,
                       df_m=2,
                       F=4.408212560386478,
                       T2=9.69806763285025)

    assert_allclose(res.statistic, res_stata.F, rtol=1e-12)
    assert_allclose(res.pvalue, res_stata.p_F, rtol=1e-12)
    assert_allclose(res.t2, res_stata.T2, rtol=1e-12)
    assert_equal(res.df, [res_stata.df_m, res_stata.df_r])

    dw = weightstats.DescrStatsW(x)
    ci0 = dw.tconfint_mean(alpha=0.05)

    nobs = len(x[:, 1:])
    # DescrStatsW has ddof=0
    ci1 = confint_mvmean_fromstats(dw.mean, np.diag(dw.var), nobs,
                                   lin_transf=np.eye(4), alpha=0.05, ddof=0)
    ci2 = confint_mvmean_fromstats(dw.mean, dw.cov, nobs,
                                   lin_transf=np.eye(4), alpha=0.05, ddof=0)

    assert_allclose(ci1[:2], ci0, rtol=1e-13)
    assert_allclose(ci2[:2], ci0, rtol=1e-13)

    # test from data
    res = smmv.confint_mvmean(x, lin_transf=np.eye(4), alpha=0.05)
    assert_allclose(res, ci2, rtol=1e-13)
    # the default lin_transf=None is the identity, the means themselves
    res = smmv.confint_mvmean(x, alpha=0.05)
    assert_allclose(res, ci2, rtol=1e-13)


def test_mvmean_single_variable():
    # With one variable Hotelling's T^2 reduces to the square of the
    # Student t statistic.  np.cov returns a 0-d array in this case, which
    # used to make np.linalg.solve raise a LinAlgError.

    rng = np.random.RandomState(20261127)
    x = rng.normal(size=(20, 1))
    mu0 = 0.3
    res = smmv.test_mvmean(x, [mu0])

    n = x.shape[0]
    s2 = x[:, 0].var(ddof=1)
    t2 = n * (x[:, 0].mean() - mu0) ** 2 / s2
    assert_allclose(res.t2, t2, rtol=1e-12)
    assert_allclose(res.statistic, t2, rtol=1e-12)
    assert_equal(res.df, (1, n - 1))
    assert_allclose(res.pvalue, stats.f.sf(t2, 1, n - 1), rtol=1e-12)
def _confint_mvmean_oracle(mean, cov, nobs, lin_transf, alpha):
    # Independent pointwise reference.  Population covariance, matching
    # np.cov(..., ddof=0) in the data wrapper; the variance of the mean is
    # cov / (nobs - 1).  No simultaneous oracle is kept: that would repeat
    # the implementation formula and assumes a different cov convention
    # than R (see the covariance-convention followup note).
    c = np.atleast_2d(lin_transf)
    values = c @ np.asarray(mean)
    cov_transformed = c @ np.asarray(cov) @ c.T
    variances = np.diag(cov_transformed)
    critical = stats.t.isf(alpha / 2, nobs - 1)
    half_width = np.sqrt(variances / (nobs - 1)) * critical
    return values - half_width, values + half_width, values


@pytest.mark.parametrize("k_vars", [1, 3])
@pytest.mark.parametrize("simult", [False, True])
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_confint_mvmean_fromstats_default_identity(k_vars, simult, alpha):
    mean = np.array([1.5, -2.0, 0.75])[:k_vars]
    cov = np.array(
        [[4.0, 1.5, -0.5], [1.5, 9.0, 2.25], [-0.5, 2.25, 2.25]]
    )[:k_vars, :k_vars]
    nobs = 12
    # the current default convention of cov, without the FutureWarning
    ddof = 1 if simult else 0
    omitted = confint_mvmean_fromstats(
        mean, cov, nobs, alpha=alpha, simult=simult, ddof=ddof
    )
    explicit_none = confint_mvmean_fromstats(
        mean, cov, nobs, lin_transf=None, alpha=alpha, simult=simult, ddof=ddof
    )
    explicit_eye = confint_mvmean_fromstats(
        mean, cov, nobs, lin_transf=np.eye(k_vars), alpha=alpha, simult=simult,
        ddof=ddof,
    )
    if not simult:
        expected = _confint_mvmean_oracle(mean, cov, nobs, np.eye(k_vars), alpha)
        for actual in (omitted, explicit_none, explicit_eye):
            assert_allclose(actual, expected, rtol=1e-12)
    # No simultaneous reference value is asserted; see the followup note on
    # the covariance convention.  Both paths still cover the identity default.
    for actual in (omitted, explicit_none):
        for actual_part, eye_part in zip(actual, explicit_eye, strict=True):
            assert_equal(actual_part, eye_part)


@pytest.mark.parametrize("simult", [False, True])
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_confint_mvmean_fromstats_nonunit_contrast(simult, alpha):
    mean = np.array([1.5, -2.0, 0.75])
    cov = np.array(
        [[4.0, 1.5, -0.5], [1.5, 9.0, 2.25], [-0.5, 2.25, 2.25]]
    )
    contrast = np.array([[1.0, 2.0, -1.0], [-0.5, 0.0, 1.5]])
    nobs = 12
    # the current default convention of cov, without the FutureWarning
    ddof = 1 if simult else 0
    actual = confint_mvmean_fromstats(
        mean, cov, nobs, lin_transf=contrast, alpha=alpha, simult=simult, ddof=ddof
    )
    if not simult:
        expected = _confint_mvmean_oracle(mean, cov, nobs, contrast, alpha)
        assert_allclose(actual, expected, rtol=1e-12)
    else:
        # Simultaneous path existence only; no independent reference value.
        assert actual[0].shape == (2,)
        assert np.all(np.isfinite(actual[0]))
        assert np.all(np.isfinite(actual[1]))


def test_confint_mvmean_fromstats_explicit_identity_unchanged():
    # Independently validated pointwise reference (R 4.6.2 agrees to 1e-15).
    # The simultaneous reference is intentionally not asserted here.
    expected = (
        [0.17275600997013107, -3.9908659850448034, -0.24543299252240169],
        [2.8272439900298689, -0.0091340149551966121, 1.7454329925224017],
        [1.5, -2.0, 0.75],
    )
    actual = confint_mvmean_fromstats(
        [1.5, -2.0, 0.75],
        [[4.0, 1.5, -0.5], [1.5, 9.0, 2.25], [-0.5, 2.25, 2.25]],
        12,
        lin_transf=np.eye(3),
        ddof=0,
    )
    # SciPy inverse-CDF rounding varies by about 1e-11 across supported versions.
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("simult", [False, True])
def test_confint_mvmean_default_matches_fromstats(simult):
    rng = np.random.default_rng(20261130)
    data = rng.normal(size=(20, 3)) @ np.array(
        [[2.0, 0.0, 0.0], [0.75, 1.5, 0.0], [-0.25, 0.5, 0.8]]
    ) + np.array([1.5, -2.0, 0.75])
    nobs = len(data)
    actual = smmv.confint_mvmean(data, simult=simult)
    # confint_mvmean_fromstats takes the covariance with denominator nobs for
    # the pointwise and nobs - 1 for the simultaneous interval
    ddof = 1 if simult else 0
    expected = confint_mvmean_fromstats(
        data.mean(0), np.cov(data, rowvar=False, ddof=ddof), nobs,
        lin_transf=np.eye(3), simult=simult, ddof=ddof,
    )
    assert_allclose(actual, expected, rtol=1e-13)


def _mvmean_data(nobs=20, k_vars=3, seed=11303):
    return np.random.default_rng(seed).standard_normal((nobs, k_vars))


@pytest.mark.parametrize("kind", ["array_1d", "list_1d", "series", "column"])
def test_mvmean_one_dim_data(kind):
    # A 1-dimensional data is a single variable, Hotelling's T^2 is then
    # the square of the t statistic of scipy.stats.ttest_1samp
    x = _mvmean_data(20, 1)[:, 0]
    mu0 = 0.3
    data = {
        "array_1d": x,
        "list_1d": list(x),
        "series": pd.Series(x),
        "column": x[:, None],
    }[kind]
    res = smmv.test_mvmean(data, mu0)
    t_res = stats.ttest_1samp(x, mu0)
    assert_allclose(res.statistic, t_res.statistic**2, rtol=1e-12)
    assert_allclose(res.t2, t_res.statistic**2, rtol=1e-12)
    assert_allclose(res.pvalue, t_res.pvalue, rtol=1e-10)
    assert_equal(res.df, (1, 19))


@pytest.mark.parametrize(
    "mean_null",
    [
        0.5,
        [0.5],
        np.array([0.5]),
        [0.5, 0.5, 0.5],
        np.full(3, 0.5),
        np.full((3, 1), 0.5),
    ],
)
def test_mvmean_mean_null(mean_null):
    x = _mvmean_data()
    expected = smmv.test_mvmean(x, np.full(3, 0.5))
    res = smmv.test_mvmean(x, mean_null)
    assert_allclose(res.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-12)
    assert_allclose(res.t2, expected.t2, rtol=1e-12)
    # default is zero
    assert_allclose(
        smmv.test_mvmean(x).statistic, smmv.test_mvmean(x, np.zeros(3)).statistic
    )


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        ({"data": np.ones((4, 2, 3))}, ValueError, "data is required to have ndim 2"),
        ({"mean_null": [0.5, 0, 0, 1]}, ValueError, "mean_null must be"),
        ({"mean_null": [0.5, 0]}, ValueError, "mean_null must be"),
        ({"mean_null": np.zeros((1, 3))}, ValueError, "mean_null is required"),
        ({"mean_null": "a"}, ValueError, "could not convert"),
        ({"mean_null": None}, TypeError, "mean_null must be array_like"),
        ({"data": np.ones((3, 3))}, ValueError, "number of observations"),
        ({"data": np.ones((2, 3))}, ValueError, "number of observations"),
        ({"data": np.ones((1, 3))}, ValueError, "number of observations"),
        ({"data": np.ones((1, 1))}, ValueError, "number of observations"),
        ({"data": np.empty((0, 3))}, ValueError, "number of observations"),
        ({"return_results": np.array([True, False])}, TypeError, "return_results"),
    ],
)
def test_mvmean_invalid_arguments(kwargs, exc, match):
    args = {"data": _mvmean_data(), "mean_null": 0, "return_results": True}
    args.update(kwargs)
    with pytest.raises(exc, match=match):
        smmv.test_mvmean(**args)


@pytest.mark.parametrize("return_results", [True, False, 1, 0, np.True_, np.False_])
def test_mvmean_return_results(return_results):
    x = _mvmean_data()
    res = smmv.test_mvmean(x, return_results=return_results)
    full = smmv.test_mvmean(x)
    if return_results:
        assert isinstance(res, smmv.HotellingResult)
        assert_allclose(res.t2, full.t2, rtol=1e-12)
    else:
        assert isinstance(res, tuple)
        assert_allclose(res, (full.statistic, full.pvalue), rtol=1e-12)


@pytest.mark.parametrize("return_results", ["no", None, 2.0])
def test_mvmean_return_results_not_bool_warns(return_results):
    x = _mvmean_data()
    expected = smmv.test_mvmean(x, return_results=bool(return_results))
    with pytest.warns(FutureWarning, match="return_results"):
        res = smmv.test_mvmean(x, return_results=return_results)
    assert type(res) is type(expected)


@pytest.mark.parametrize("kind", ["array_1d", "list_1d", "column"])
def test_mvmean_2indep_one_variable(kind):
    # one variable: Hotelling's T^2 is the square of the pooled-variance t
    # statistic of scipy.stats.ttest_ind
    x = _mvmean_data(25, 1, seed=3)[:, 0]
    x1, x2 = x[:10], x[10:] + 0.2
    conv = {"array_1d": np.asarray, "list_1d": list, "column": lambda v: v[:, None]}
    res = smmv.test_mvmean_2indep(conv[kind](x1), conv[kind](x2))
    t_res = stats.ttest_ind(x1, x2)
    assert_allclose(res.statistic, t_res.statistic**2, rtol=1e-12)
    assert_allclose(res.pvalue, t_res.pvalue, rtol=1e-10)
    assert_equal(res.df, (1, 23))


@pytest.mark.parametrize(
    "nobs1, nobs2, k_vars",
    [(1, 10, 1), (10, 1, 1), (1, 10, 3), (2, 1, 1), (2, 2, 3), (2, 1, 2), (1, 1, 1)],
)
def test_mvmean_2indep_too_few_observations(nobs1, nobs2, k_vars):
    x = _mvmean_data(nobs1 + nobs2, k_vars)
    with pytest.raises(ValueError, match="at least 2 observations"):
        smmv.test_mvmean_2indep(x[:nobs1], x[nobs1:])


def test_mvmean_2indep_just_enough_observations():
    # nobs_t = k_vars + 2, one degree of freedom for the denominator
    x = _mvmean_data(5, 3, seed=5)
    res = smmv.test_mvmean_2indep(x[:2], x[2:])
    assert_equal(res.df, (3, 1))
    assert np.isfinite(res.statistic)


def _singular_data(kind, rng):
    x = rng.standard_normal((40, 3)) + [10, 20, 30]
    if kind == "constant":
        x[:, 2] = 0.1
    elif kind == "total":
        x[:, 2] = x[:, 0] + x[:, 1]
    else:  # shares
        x /= x.sum(1, keepdims=True)
    return x


@pytest.mark.parametrize("kind", ["constant", "total", "shares"])
def test_mvmean_singular_covariance_raises(kind):
    # rounding hid that the covariance is singular, and the statistic was
    # arbitrary, e.g. 5e31 for a constant column
    rng = np.random.default_rng(4821)
    x = _singular_data(kind, rng)
    with pytest.raises(ValueError, match="covariance matrix of the data is singular"):
        smmv.test_mvmean(x, x.mean(0))
    with pytest.raises(ValueError, match="covariance matrix of the data is singular"):
        smmv.test_mvmean_2indep(x, _singular_data(kind, rng))


def test_mvmean_columns_constant_within_each_sample_raises():
    rng = np.random.default_rng(4822)
    x = rng.standard_normal((30, 2))
    x1 = np.column_stack((x[:15], np.full(15, 0.1)))
    x2 = np.column_stack((x[15:], np.full(15, 0.3)))
    with pytest.raises(ValueError, match="covariance matrix of the data is singular"):
        smmv.test_mvmean_2indep(x1, x2)


def test_mvmean_columns_on_different_scales():
    # the statistic does not depend on the scale of a column
    rng = np.random.default_rng(4823)
    x = rng.standard_normal((30, 3))
    x[:, 2] += x[:, 0]
    scale = np.array([1e-12, 1.0, 1e12])
    expected = smmv.test_mvmean(x, 0)
    res = smmv.test_mvmean(x * scale, 0)
    assert_allclose(res.statistic, expected.statistic, rtol=1e-8)


def test_mvmean_2indep():
    x = np.asarray([[1.0, 24.0, 23.5, 1.0],
                    [2.0, 25.0, 24.5, 1.0],
                    [3.0, 21.0, 20.5, 1.0],
                    [4.0, 22.0, 20.5, 1.0],
                    [5.0, 23.0, 22.5, 1.0],
                    [6.0, 18.0, 16.5, 1.0],
                    [7.0, 17.0, 16.5, 1.0],
                    [8.0, 28.0, 27.5, 1.0],
                    [9.0, 24.0, 23.5, 1.0],
                    [10.0, 27.0, 25.5, 1.0],
                    [11.0, 21.0, 20.5, 1.0],
                    [12.0, 23.0, 22.5, 1.0],
                    [1.0, 20.0, 19.0, 0.0],
                    [2.0, 23.0, 22.0, 0.0],
                    [3.0, 21.0, 20.0, 0.0],
                    [4.0, 25.0, 24.0, 0.0],
                    [5.0, 18.0, 17.0, 0.0],
                    [6.0, 17.0, 16.0, 0.0],
                    [7.0, 18.0, 17.0, 0.0],
                    [8.0, 24.0, 23.0, 0.0],
                    [9.0, 20.0, 19.0, 0.0],
                    [10.0, 24.0, 22.0, 0.0],
                    [11.0, 23.0, 22.0, 0.0],
                    [12.0, 19.0, 18.0, 0.0]])

    y = np.asarray([[1.1, 24.1, 23.4, 1.1],
                    [1.9, 25.2, 24.3, 1.2],
                    [3.2, 20.9, 20.2, 1.3],
                    [4.1, 21.8, 20.6, 0.9],
                    [5.2, 23.0, 22.7, 0.8],
                    [6.3, 18.1, 16.8, 0.7],
                    [7.1, 17.2, 16.5, 1.0],
                    [7.8, 28.3, 27.4, 1.1],
                    [9.5, 23.9, 23.3, 1.2],
                    [10.1, 26.8, 25.2, 1.3],
                    [10.5, 26.7, 20.6, 0.9],
                    [12.1, 23.0, 22.7, 0.8],
                    [1.1, 20.1, 19.0, 0.7],
                    [1.8, 23.2, 22.0, 0.1],
                    [3.2, 21.3, 20.3, 0.2],
                    [4.3, 24.9, 24.2, 0.3],
                    [5.5, 17.9, 17.1, 0.0],
                    [5.5, 17.8, 16.0, 0.6],
                    [7.1, 17.7, 16.7, 0.0],
                    [7.7, 24.0, 22.8, 0.5],
                    [9.1, 20.1, 18.9, 0.0],
                    [10.2, 24.2, 22.3, 0.3],
                    [11.3, 23.3, 22.2, 0.0],
                    [11.7, 18.8, 18.1, 0.1]])

    res = smmv.test_mvmean_2indep(x, y)

    res_stata = Holder(p_F=0.6686659171701677,
                       df_r=43,
                       df_m=4,
                       F=0.594263378678938,
                       T2=2.5428944576028973)

    assert_allclose(res.statistic, res_stata.F, rtol=1e-10)
    assert_allclose(res.pvalue, res_stata.p_F, rtol=1e-10)
    assert_allclose(res.t2, res_stata.T2, rtol=1e-10)
    assert_equal(res.df, [res_stata.df_m, res_stata.df_r])

    with pytest.raises(ValueError, match="same number of columns"):
        smmv.test_mvmean_2indep(x, y[:, :3])


def test_confint_simult():
    # example from book for simultaneous confint

    m = [526.29, 54.69, 25.13]
    cov = [[5808.06, 597.84, 222.03],
           [597.84, 126.05, 23.39],
           [222.03, 23.39, 23.11]]
    nobs = 87
    res_ci = confint_mvmean_fromstats(m, cov, nobs, lin_transf=np.eye(3),
                                      simult=True)

    cii = [confint_mvmean_fromstats(
                m, cov, nobs, lin_transf=np.eye(3)[i], simult=True)[:2]
           for i in range(3)]
    cii = np.array(cii).squeeze()
    # these might use rounded numbers in intermediate computation
    res_ci_book = np.array([[503.06, 550.12], [51.22, 58.16], [23.65, 26.61]])

    assert_allclose(res_ci[0], res_ci_book[:, 0], rtol=1e-3)  # low
    assert_allclose(res_ci[0], res_ci_book[:, 0], rtol=1e-3)  # upp

    assert_allclose(res_ci[0], cii[:, 0], rtol=1e-13)
    assert_allclose(res_ci[1], cii[:, 1], rtol=1e-13)

    res_constr = confint_mvmean_fromstats(m, cov, nobs, lin_transf=[0, 1, -1],
                                          simult=True)

    assert_allclose(res_constr[0], 29.56 - 3.12, rtol=1e-3)
    assert_allclose(res_constr[1], 29.56 + 3.12, rtol=1e-3)

    # TODO: this assumes separate constraints,
    #       but we want multiplicity correction
    # test if several constraints or transformations work
    # original, flipping sign, multiply by 2
    lt = [[0, 1, -1], [0, -1, 1], [0, 2, -2]]
    res_constr2 = confint_mvmean_fromstats(m, cov, nobs, lin_transf=lt,
                                           simult=True)

    lows = res_constr[0], - res_constr[1], 2 * res_constr[0]
    upps = res_constr[1], - res_constr[0], 2 * res_constr[1]
    # TODO: check return dimensions
    lows = np.asarray(lows).squeeze()
    upps = np.asarray(upps).squeeze()
    assert_allclose(res_constr2[0], lows, rtol=1e-13)
    assert_allclose(res_constr2[1], upps, rtol=1e-13)


@pytest.mark.parametrize("nobs", [0, -3.5])
def test_confint_mvmean_nonpositive_nobs_raises(nobs):
    with pytest.raises(ValueError, match="nobs must be positive"):
        confint_mvmean_fromstats(np.zeros(2), np.eye(2), nobs, lin_transf=np.eye(2))


class TestCovStructure:

    @classmethod
    def setup_class(cls):
        # computed from data with ``cov = np.cov(dta1, rowvar=0, ddof=1)``
        cls.cov = np.array(
            [[28.965925000000002, 17.215358333333327, 2.6945666666666654],
             [17.215358333333327, 21.452852666666672, 6.044527833333332],
             [2.6945666666666654, 6.044527833333332, 13.599042333333331]])
        cls.nobs = 25

    def test_spherical(self):
        cov, nobs = self.cov, self.nobs
        # from Stata 14
        p_chi2 = 0.0006422366870356
        # df = 5
        chi2 = 21.53275509455011

        stat, pv = smmv.test_cov_spherical(cov, nobs)
        assert_allclose(stat, chi2, rtol=1e-7)
        assert_allclose(pv, p_chi2, rtol=1e-6)

    def test_diagonal(self):
        cov, nobs = self.cov, self.nobs
        # from Stata 14
        p_chi2 = 0.0004589987613319
        # df = 3
        chi2 = 17.91025335733012
        stat, pv = smmv.test_cov_diagonal(cov, nobs)

        assert_allclose(stat, chi2, rtol=1e-8)
        assert_allclose(pv, p_chi2, rtol=1e-7)

    def test_blockdiagonal(self):
        cov, nobs = self.cov, self.nobs
        # from Stata 14
        p_chi2 = 0.1721758850671037
        # df = 2
        chi2 = 3.518477474111563

        # cov_blocks = cov[:2, :2], cov[-1:, -1:]
        # stat, pv = smmv.test_cov_blockdiagonal(cov, nobs, cov_blocks)
        block_len = [2, 1]
        stat, pv = smmv.test_cov_blockdiagonal(cov, nobs, block_len)
        assert_allclose(stat, chi2, rtol=1e-7)
        assert_allclose(pv, p_chi2, rtol=1e-6)

        # the last block can be left out, it is the remainder
        stat, pv = smmv.test_cov_blockdiagonal(cov, nobs, [2])
        assert_allclose(stat, chi2, rtol=1e-7)
        assert_allclose(pv, p_chi2, rtol=1e-6)

    @pytest.mark.parametrize(
        "block_len, match",
        [
            ([2, 2], "sum of block_len larger than shape"),
            # a negative length gives overlapping blocks
            ([3, -1], "blocks do not have matching shape"),
        ],
    )
    def test_blockdiagonal_invalid_block_len(self, block_len, match):
        with pytest.raises(ValueError, match=match):
            smmv.test_cov_blockdiagonal(self.cov, self.nobs, block_len)

    def test_covmat(self):
        cov, nobs = self.cov, self.nobs
        # from Stata 14
        p_chi2 = 0.4837049015162541
        # df = 6
        chi2 = 5.481422374989864

        cov_null = np.array([[30, 15, 0], [15, 20, 0], [0, 0, 10]])
        stat, pv = smmv.test_cov(cov, nobs, cov_null)
        assert_allclose(stat, chi2, rtol=1e-7)
        assert_allclose(pv, p_chi2, rtol=1e-6)

        stat_2, pv_2 = smmv.test_cov(cov.tolist(), nobs, cov_null.tolist())
        assert_allclose(stat, stat_2, rtol=1e-7)
        assert_allclose(pv, pv_2, rtol=1e-6)


def _call_cov_test(name, cov):
    if name == "test_cov":
        return smmv.test_cov(cov, 50, np.eye(3))
    if name == "test_cov_blockdiagonal":
        return smmv.test_cov_blockdiagonal(cov, 50, [2, 1])
    if name == "test_cov_oneway":
        return smmv.test_cov_oneway([np.eye(3), cov], [50, 60])
    return getattr(smmv, name)(cov, 50)


@pytest.mark.parametrize(
    "name",
    [
        "test_cov",
        "test_cov_spherical",
        "test_cov_diagonal",
        "test_cov_blockdiagonal",
        "test_cov_oneway",
    ],
)
def test_cov_tests_indefinite_cov_raises(name):
    # only the log of the absolute determinant was used, so that the statistic
    # was negative or otherwise meaningless
    cov = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    with pytest.raises(ValueError, match="is not positive semidefinite"):
        _call_cov_test(name, cov)


@pytest.mark.parametrize(
    "cov_null",
    [
        np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.diag([1.0, 0.0, 1.0]),
        np.diag([1.0, -1.0, 1.0]),
        np.array([[0.1, 0.1, 0.2], [0.1, 0.2, 0.3], [0.2, 0.3, 0.5]]),
    ],
    ids=["collinear", "zero", "negative", "total"],
)
def test_cov_null_not_positive_definite_raises(cov_null):
    with pytest.raises(ValueError, match="cov_null must be positive definite"):
        smmv.test_cov(np.eye(3), 50, cov_null)


def test_cov_null_on_different_scales():
    scale = np.diag([1e-10, 1.0, 1e10])
    cov = np.array([[2.0, 0.5, 0.2], [0.5, 1.0, 0.1], [0.2, 0.1, 1.5]])
    cov_null = np.eye(3) + 0.1
    expected = smmv.test_cov(cov, 50, cov_null)
    res = smmv.test_cov(scale @ cov @ scale, 50, scale @ cov_null @ scale)
    assert_allclose(res.statistic, expected.statistic, rtol=1e-8)


def test_degenerate_input_raises():
    # One block in test_cov_blockdiagonal and one sample in test_cov_oneway
    # raised ZeroDivisionError. test_mvmean needs more observations than
    # variables (the F distribution has nobs - k_vars denominator degrees of
    # freedom), which #11411 checks.
    rs = np.random.default_rng(6271)
    for nobs in (2, 3):
        with pytest.raises(ValueError, match="number of observations must be"):
            smmv.test_mvmean(rs.normal(size=(nobs, 3)))
    # with one more observation, T^2 = n xbar' S^-1 xbar has F(3, 1)
    x = rs.normal(size=(4, 3))
    res = smmv.test_mvmean(x)
    xbar = x.mean(0)
    t2 = 4 * xbar @ np.linalg.solve(np.cov(x, rowvar=False), xbar)
    assert_allclose(res.t2, t2, rtol=1e-10)
    assert_equal(res.df, (3, 1))

    cov = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, 0.3], [0.1, 0.3, 1.5]])
    # [0, 3] is an empty block and one of all variables
    for block_len in ([3], [0, 3]):
        with pytest.raises(ValueError, match="at least two blocks, got one block"):
            smmv.test_cov_blockdiagonal(cov, 50, block_len)
    with pytest.raises(ValueError, match="at least two samples, got 1"):
        smmv.test_cov_oneway([cov], [50])


def test_cov_oneway():
    # from Stata 14
    p_chi2 = .1944866419800838
    chi2 = 13.55075120374669
    df = 10
    p_F_Box = .1949865290585139
    df_r_Box = 18377.68924302788
    df_m_Box = 10
    F_Box = 1.354282822767436

    nobs = [32, 32]
    cov_m = np.array(
        [[5.192540322580645, 4.545362903225806, 6.522177419354839, 5.25],
         [4.545362903225806, 13.184475806451612, 6.76008064516129,
          6.266129032258064],
         [6.522177419354839, 6.76008064516129, 28.673387096774192,
          14.46774193548387],
         [5.25, 6.266129032258064, 14.46774193548387, 16.64516129032258]])
    cov_f = np.array(
        [[9.13608870967742, 7.549395161290322, 4.86391129032258,
          4.151209677419355],
         [7.549395161290322, 18.60383064516129, 10.224798387096774,
          5.445564516129032],
         [4.86391129032258, 10.224798387096774, 30.039314516129032,
          13.493951612903226],
         [4.151209677419355, 5.445564516129032, 13.493951612903226,
          27.995967741935484]])

    res = smmv.test_cov_oneway([cov_m, cov_f], nobs)
    stat, pv = res
    assert_allclose(stat, F_Box, rtol=1e-10)
    assert_allclose(pv, p_F_Box, rtol=1e-6)
    assert_allclose(res.statistic_f, F_Box, rtol=1e-10)
    assert_allclose(res.pvalue_f, p_F_Box, rtol=1e-6)
    assert_allclose(res.df_f, (df_m_Box, df_r_Box), rtol=1e-13)

    assert_allclose(res.statistic_chi2, chi2, rtol=1e-10)
    assert_allclose(res.pvalue_chi2, p_chi2, rtol=1e-6)
    assert_equal(res.df_chi2, df)


# Box's F approximation for c2 < c1**2, F = a2 M / (a1 (b - M)) with
# b = a2 / (1 - c1 + 2 / a2), Rencher and Christensen (2012), computed in R
# 4.5.2 from the covariance matrices and the sample sizes:
# boxm <- function(Ss, ns) {
#   p <- ncol(Ss[[1]]); k <- length(Ss); N <- sum(ns)
#   Sp <- Reduce(`+`, Map(function(S, n) (n - 1) * S, Ss, ns)) / (N - k)
#   M <- (N - k) * log(det(Sp)) -
#     sum(mapply(function(S, n) (n - 1) * log(det(S)), Ss, ns))
#   c1 <- (sum(1/(ns - 1)) - 1/(N - k)) * (2*p^2 + 3*p - 1) / (6*(p + 1)*(k - 1))
#   c2 <- (sum(1/(ns - 1)^2) - 1/(N - k)^2) * (p - 1)*(p + 2) / (6*(k - 1))
#   a1 <- (k - 1)*p*(p + 1)/2
#   stopifnot(c2 < c1^2)
#   a2 <- (a1 + 2)/(c1^2 - c2); b <- a2/(1 - c1 + 2/a2); Fb <- a2*M/(a1*(b - M))
#   c(F = Fb, df2 = a2, p = pf(Fb, a1, a2, lower.tail = FALSE))
# }
# S1 <- matrix(c(2, 0.6, 0.6, 1), 2); S2 <- matrix(c(1.2, -0.3, -0.3, 1.5), 2)
# boxm(list(S1, S2), c(20, 20)); boxm(list(S1, S2), c(20, 22))
# boxm(list(matrix(0.3), matrix(0.25), matrix(3.1)), c(8, 8, 8))
# boxm(list(matrix(1), matrix(10)), c(5, 5))
# The last case separates the sign of M clearly: b + M instead of b - M gives
# the p-value 0.0514348419222806. The p-values are compared with rtol=1e-8,
# since stats.f.sf is less accurate for a denominator df of 4e5 in older SciPy.
@pytest.mark.parametrize(
    "cov_list, nobs, statistic, df_denom, pvalue",
    [
        (
            [[[2, 0.6], [0.6, 1]], [[1.2, -0.3], [-0.3, 1.5]]],
            [20, 20],
            1.98568960651292,
            259920.000000014,
            0.113720517966170,
        ),
        (
            [[[2, 0.6], [0.6, 1]], [[1.2, -0.3], [-0.3, 1.5]]],
            [20, 22],
            2.08925356145195,
            420219.241638119,
            0.0992871514342143,
        ),
        (
            [[[0.3]], [[0.25]], [[3.1]]],
            [8, 8, 8],
            6.81714400500355,
            992.25,
            0.00114685456736568,
        ),
        (
            [[[1.0]], [[10.0]]],
            [5, 5],
            4.00202458155484,
            192.0,
            0.0468545812771873,
        ),
    ],
)
def test_cov_oneway_f_c2_smaller_c1sq(cov_list, nobs, statistic, df_denom, pvalue):
    res = smmv.test_cov_oneway(cov_list, nobs)
    assert_allclose(res.statistic_f, statistic, rtol=1e-10)
    assert_allclose(res.df_f[1], df_denom, rtol=1e-10)
    assert_allclose(res.pvalue_f, pvalue, rtol=1e-8)
    assert_allclose(res.statistic, statistic, rtol=1e-10)
    assert_allclose(res.pvalue, pvalue, rtol=1e-8)


def test_cov_oneway_f_m_at_least_b():
    # Box's M exceeds b = 18 (M = 19.34 in R), where a2 M / (a1 (b - M))
    # is negative; the F statistic is infinite and the p-value 0
    res = smmv.test_cov_oneway([[[1.0]], [[1e9]]], [2, 2])
    assert_allclose(res.statistic_base, 19.3369714778265, rtol=1e-10)
    assert res.statistic_f == np.inf
    assert res.pvalue_f == 0
    assert res.statistic == np.inf
    assert res.pvalue == 0


@pytest.mark.parametrize("nobs", [1, 0, -2])
def test_cov_nobs_too_small_raises(nobs):
    # test_cov needs nobs - 1 > 0: nobs=0 gave nan with warnings, a negative
    # nobs a finite statistic and p-value, and nobs=1 ZeroDivisionError
    cov = np.array([[2.0, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError, match="nobs must be larger than 1"):
        smmv.test_cov(cov, nobs, np.eye(2))


@pytest.mark.parametrize("nobs", [0, -2])
def test_cov_tests_nonpositive_nobs_raise(nobs):
    # non-positive sample sizes used to fall through to p-values of 1.0
    cov = np.eye(2)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smmv.test_cov_spherical(cov, nobs=nobs)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smmv.test_cov_diagonal(cov, nobs=nobs)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smmv.test_cov_blockdiagonal(cov, nobs=nobs, block_len=[1, 1])
    with pytest.raises(ValueError, match="nobs must be positive"):
        smmv.test_cov_oneway([cov, cov], nobs_list=[nobs, 50])


def test_cov_tests_positive_nobs_still_work():
    cov = np.eye(2)
    assert np.isfinite(smmv.test_cov_spherical(cov, nobs=50)[1])
    assert np.isfinite(smmv.test_cov_oneway([cov, cov], nobs_list=[50, 50])[1])


@pytest.mark.parametrize(
    "lin_transf", [None, [0, 1, -1], [[1, 0, 0], [0.5, 0.5, -1]]], ids=str
)
def test_confint_mvmean_simult_from_data(lin_transf):
    # Johnson and Wichern, Result 5.3: the simultaneous T^2 interval of a'mu is
    # a'xbar +- sqrt(p (n - 1) / (n - p) F(p, n - p)) sqrt(a'Sa / n) with the
    # sample covariance S (denominator n - 1). It was too narrow by the factor
    # sqrt((n - 1) / n) because S had the denominator n.
    from scipy import stats

    rs = np.random.default_rng(4471)
    nobs, k_vars = 20, 3
    x = rs.normal(size=(nobs, k_vars)) @ np.array(
        [[1.0, 0.3, 0.0], [0.0, 1.0, 0.4], [0.0, 0.0, 1.0]]
    )
    a = np.eye(k_vars) if lin_transf is None else np.atleast_2d(lin_transf)
    s_cov = np.cov(x, rowvar=False, ddof=1)
    f_crit = stats.f.isf(0.1, k_vars, nobs - k_vars)
    half = np.sqrt(k_vars * (nobs - 1) / (nobs - k_vars) * f_crit)
    half = half * np.sqrt(np.diag(a @ s_cov @ a.T) / nobs)
    center = a @ x.mean(0)

    low, upp, values = smmv.confint_mvmean(
        x, lin_transf=lin_transf, alpha=0.1, simult=True
    )
    assert_allclose(values, center, rtol=1e-13)
    assert_allclose(low, center - half, rtol=1e-12)
    assert_allclose(upp, center + half, rtol=1e-12)

    # the pointwise interval is the t interval, unchanged
    low, upp, _ = smmv.confint_mvmean(x, lin_transf=lin_transf, alpha=0.1)
    half_t = stats.t.isf(0.05, nobs - 1) * np.sqrt(np.diag(a @ s_cov @ a.T) / nobs)
    assert_allclose(low, center - half_t, rtol=1e-12)
    assert_allclose(upp, center + half_t, rtol=1e-12)


@pytest.mark.parametrize("simult", [0, np.False_])
def test_confint_mvmean_simult_false_values(simult):
    # Only simult=False gave the pointwise interval, 0 or numpy.False_ gave
    # the simultaneous one. The pointwise interval of each mean is the t
    # interval; None still gives the simultaneous interval.
    rs = np.random.default_rng(4472)
    x = rs.normal(size=(15, 2))
    low, upp, _ = smmv.confint_mvmean(x, alpha=0.1, simult=simult)
    ci = weightstats.DescrStatsW(x).tconfint_mean(alpha=0.1)
    assert_allclose(low, ci[0], rtol=1e-12)
    assert_allclose(upp, ci[1], rtol=1e-12)

    mean, cov = x.mean(0), np.cov(x, rowvar=False, ddof=0)
    ci_stats = confint_mvmean_fromstats(
        mean, cov, 15, np.eye(2), 0.1, simult=simult, ddof=0
    )
    assert_allclose(ci_stats[:2], ci, rtol=1e-12)
    ci_none = smmv.confint_mvmean(x, alpha=0.1, simult=None)
    ci_simult = smmv.confint_mvmean(x, alpha=0.1, simult=True)
    assert_allclose(ci_none, ci_simult, rtol=1e-13)


@pytest.mark.parametrize("lin_transf", [np.eye(3), [0, 1, -1]], ids=["eye", "diff"])
def test_confint_mvmean_fromstats_ddof(lin_transf):
    # The pointwise interval of a'mu is the t interval
    # a'xbar +- t(n - 1) sqrt(a'Sa / n), Johnson and Wichern (5-21), and the
    # simultaneous one a'xbar +- sqrt(p (n - 1) / (n - p) F(p, n - p) a'Sa / n),
    # Result 5.3, both with the sample covariance S (denominator n - 1). ddof
    # gives the denominator of cov. The pointwise interval takes ddof=0 by
    # default and warns that the default becomes 1 in statsmodels 0.18.0.
    from scipy import stats

    rs = np.random.default_rng(4473)
    nobs, k_vars = 12, 3
    x = rs.normal(size=(nobs, k_vars)) @ [[1.0, 0.5, 0.0], [0, 1, 0.3], [0, 0, 1]]
    mean = x.mean(0)
    s_cov = np.cov(x, rowvar=False, ddof=1)
    s_cov0 = np.cov(x, rowvar=False, ddof=0)
    a = np.atleast_2d(lin_transf)
    center = a @ mean
    se = np.sqrt(np.diag(a @ s_cov @ a.T) / nobs)
    half_t = stats.t.isf(0.05, nobs - 1) * se
    f_crit = stats.f.isf(0.1, k_vars, nobs - k_vars)
    half_f = np.sqrt(k_vars * (nobs - 1) / (nobs - k_vars) * f_crit) * se

    def check(ci, half):
        assert_allclose(ci[2], center, rtol=1e-13)
        assert_allclose(ci[0], center - half, rtol=1e-12)
        assert_allclose(ci[1], center + half, rtol=1e-12)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for cov, ddof in [(s_cov, 1), (s_cov0, 0)]:
            ci = confint_mvmean_fromstats(mean, cov, nobs, a, 0.1, ddof=ddof)
            check(ci, half_t)
            ci = confint_mvmean_fromstats(mean, cov, nobs, a, 0.1, True, ddof=ddof)
            check(ci, half_f)
        check(confint_mvmean_fromstats(mean, s_cov, nobs, a, 0.1, True), half_f)
        check(smmv.confint_mvmean(x, a, 0.1), half_t)

    with pytest.warns(FutureWarning, match="In statsmodels 0.18.0 it will take"):
        ci = confint_mvmean_fromstats(mean, s_cov0, nobs, a, 0.1)
    check(ci, half_t)

    with pytest.raises(ValueError, match="ddof must be 0, 1 or None"):
        confint_mvmean_fromstats(mean, s_cov, nobs, a, 0.1, ddof=2)


@pytest.mark.parametrize("simult", [False, True])
def test_confint_mvmean_fromstats_alpha_array_deprecated(simult):
    mean, cov = np.array([1.0, 2.0]), np.array([[2.0, 0.5], [0.5, 1.0]])
    alphas = np.array([0.05, 0.1])
    with pytest.warns(FutureWarning, match="An array alpha"):
        low, upp, _ = confint_mvmean_fromstats(
            mean, cov, 30, alpha=alphas, simult=simult, ddof=1
        )
    for i, alpha in enumerate(alphas):
        expected = confint_mvmean_fromstats(
            mean, cov, 30, alpha=alpha, simult=simult, ddof=1
        )
        assert_allclose(low[i], expected[0][i], rtol=1e-13)
        assert_allclose(upp[i], expected[1][i], rtol=1e-13)


@pytest.mark.parametrize("simult", [False, True])
def test_confint_mvmean_fromstats_alpha_one_deprecated(simult):
    mean = np.array([1.0, 2.0])
    with pytest.warns(FutureWarning, match="alpha=1 is deprecated"):
        low, upp, values = confint_mvmean_fromstats(
            mean, np.eye(2), 30, alpha=1, simult=simult, ddof=1
        )
    assert_allclose(low, mean, rtol=1e-13)
    assert_allclose(upp, mean, rtol=1e-13)
    assert_allclose(values, mean, rtol=1e-13)


@pytest.mark.parametrize("lin_transf", [None, np.eye(2)], ids=["none", "eye"])
def test_confint_mvmean_fromstats_nobs_array_deprecated(lin_transf):
    mean, cov = np.array([1.0, 2.0]), np.array([[2.0, 0.5], [0.5, 1.0]])
    nobs = np.array([30, 20])
    with pytest.warns(FutureWarning, match="An array nobs"):
        low, upp, _ = confint_mvmean_fromstats(
            mean, cov, nobs, lin_transf=lin_transf, ddof=1
        )
    for i in range(2):
        expected = confint_mvmean_fromstats(mean, cov, int(nobs[i]), ddof=1)
        assert_allclose(low[i], expected[0][i], rtol=1e-13)
        assert_allclose(upp[i], expected[1][i], rtol=1e-13)


@pytest.mark.parametrize(
    "nobs, kwds",
    [
        (np.array([30, 20]), {"simult": True}),
        (np.array([30, 20]), {"lin_transf": [[1.0, -1.0], [0.0, 1.0]]}),
        (np.array([30, 1]), {}),
        (np.array([30, 20, 10]), {}),
        ([30, 20], {}),
    ],
)
def test_confint_mvmean_fromstats_nobs_array_raises(nobs, kwds):
    with pytest.raises(TypeError, match="nobs must be float_like"):
        confint_mvmean_fromstats(np.zeros(2), np.eye(2), nobs, ddof=1, **kwds)


def test_cov_oneway_nobs_dict_values():
    covs = [np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([[1.0, 0.1], [0.1, 3.0]])]
    res = smmv.test_cov_oneway(covs, {"a": 30, "b": 20}.values())
    expected = smmv.test_cov_oneway(covs, [30, 20])
    assert_allclose(res.statistic, expected.statistic, rtol=1e-13)
    assert_allclose(res.pvalue, expected.pvalue, rtol=1e-13)


def test_confint_mvmean_alpha_out_of_range_raises():
    # gh-style regression test: alpha outside (0, 1) previously produced
    # inverted or NaN confidence limits without an error
    mean = np.zeros(2)
    cov = np.eye(2)
    for alpha in (-0.1, 0.0, 1.5, np.array([0.05, 1.5]), np.array([0.0, 0.05])):
        with pytest.raises(ValueError, match="alpha must be in the range"):
            confint_mvmean_fromstats(
                mean, cov, 30, lin_transf=np.eye(2), alpha=alpha
            )

    # sanity check: valid alpha still works, low <= upp
    low, upp, values = confint_mvmean_fromstats(
        mean, cov, 30, lin_transf=np.eye(2, dtype=float), alpha=0.05, ddof=1
    )
    assert np.all(low <= values)
    assert np.all(values <= upp)
