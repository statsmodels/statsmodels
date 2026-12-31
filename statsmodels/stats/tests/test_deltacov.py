"""Unit tests for NonlinearDeltaCov and LikelihoodResults._get_wald_nonlinear
Created on Sun Mar 01 01:05:35 2015

Author: Josef Perktold
License: BSD-3

"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.regression.linear_model import OLS
from statsmodels.stats._delta_method import NonlinearDeltaCov


class TestDeltacovOLS:

    @classmethod
    def setup_class(cls):
        nobs, k_vars = 100, 4
        rng = np.random.default_rng(150301)
        x = rng.standard_normal((nobs, k_vars))
        x[:, 0] = 1
        y = x[:, :-1].sum(1) + rng.standard_normal(nobs)
        cls.res = OLS(y, x).fit()

    def test_method(self):
        # test Results.method is same as calling function/class
        res = self.res
        x = res.model.exog

        def fun(params):
            return np.dot(x, params)**2

        nl = NonlinearDeltaCov(fun, res.params, res.cov_params())
        nlm = res._get_wald_nonlinear(fun)
        # margeff excludes constant, last parameter in this case
        assert_allclose(nlm.se_vectorized(), nlm.se_vectorized(), rtol=1e-12)
        assert_allclose(nlm.predicted(), nlm.predicted(), rtol=1e-12)
        df = res.df_resid
        t1 = nl.summary(use_t=True, df=df)
        t2 = nlm.summary(use_t=True, df=df)
        assert_equal(str(t1), str(t2))

    def test_ttest(self):
        # check with linear function against t_test
        res = self.res
        x = res.model.exog

        def fun(params):
            return np.dot(x, params)

        nl = NonlinearDeltaCov(fun, res.params, res.cov_params())
        predicted = nl.predicted()
        se = nl.se_vectorized()
        assert_allclose(predicted, fun(res.params), rtol=1e-10)
        assert_allclose(se, np.sqrt(np.diag(nl.cov())), rtol=1e-10)

        tt = res.t_test(x, use_t=False)
        assert_allclose(predicted, tt.effect, rtol=1e-10)
        assert_allclose(se, tt.sd, rtol=1e-10)
        assert_allclose(nl.conf_int(), tt.conf_int(), rtol=1e-10, atol=1e-12)
        t1 = nl.summary()
        t2 = tt.summary()
        # equal because nl.summary uses also ContrastResults
        assert_equal(str(t1), str(t2))

        # use_t = True
        predicted = nl.predicted()
        se = nl.se_vectorized()

        df = res.df_resid
        tt = res.t_test(x, use_t=True)
        assert_allclose(nl.conf_int(use_t=True, df=df), tt.conf_int(),
                        rtol=1e-12, atol=1e-10)
        t1 = nl.summary(use_t=True, df=df)
        t2 = tt.summary()
        # equal because nl.summary uses also ContrastResults
        assert_equal(str(t1), str(t2))

    def test_diff(self):
        res = self.res
        x = res.model.exog

        def fun(params):
            return np.dot(x, params) - np.dot(x[:, 1:], params[1:])

        nl = NonlinearDeltaCov(fun, res.params, res.cov_params())
        # the following two use broadcasting
        assert_allclose(nl.predicted(), res.params[0], rtol=1e-12)
        assert_allclose(nl.se_vectorized(), res.bse[0], rtol=1e-12)

    def test_wald_test_scalar(self):
        # func with a scalar return has a scalar variance, wald_test raised
        res = self.res
        b1, b2 = res.params[1], res.params[2]

        def fun(params):
            return params[1] / params[2]

        def fun_1d(params):
            return np.array([params[1] / params[2]])

        nl = NonlinearDeltaCov(fun, res.params, res.cov_params())
        stat, pvalue = nl.wald_test(1.0)
        assert np.ndim(stat) == 0
        # the same as for a return with one element
        nl_1d = NonlinearDeltaCov(fun_1d, res.params, res.cov_params())
        stat_1d, pvalue_1d = nl_1d.wald_test(1.0)
        assert_allclose(stat, stat_1d, rtol=1e-12)
        assert_allclose(pvalue, pvalue_1d, rtol=1e-12)
        # the squared z statistic with the delta method variance
        grad = np.array([0, 1 / b2, -b1 / b2**2, 0])
        var = grad @ res.cov_params() @ grad
        assert_allclose(stat, (b1 / b2 - 1) ** 2 / var, rtol=1e-10)

    def test_wald_test(self):
        # fun = identity: predicted() = params, cov() = cov_params exactly,
        # so wald_test(value) must reduce to the ordinary multivariate Wald
        # statistic for H0: params = value, cross-checked against the
        # already-tested Results.wald_test on an identity restriction.
        res = self.res
        k = len(res.params)

        def fun(params):
            return params

        nl = NonlinearDeltaCov(fun, res.params, res.cov_params(), deriv=lambda p: np.eye(k))
        value = res.params + 0.1

        stat, pvalue = nl.wald_test(value)

        diff = res.params - value
        expected_stat = diff @ np.linalg.inv(res.cov_params()) @ diff
        assert_allclose(stat, expected_stat, rtol=1e-10)

        # NonlinearDeltaCov.wald_test always reports a raw chi2 statistic;
        # Results.wald_test defaults to an F-statistic (chi2 / df_constraints)
        # when the model uses t-distributed inference, so force use_f=False
        # for a like-for-like comparison.
        wt = res.wald_test((np.eye(k), value), use_f=False, scalar=True)
        assert_allclose(stat, wt.statistic, rtol=1e-8)
        assert_allclose(pvalue, wt.pvalue, rtol=1e-8)

        # H0 exactly true at value=params: statistic must be ~0
        stat0, pvalue0 = nl.wald_test(res.params)
        assert_allclose(stat0, 0, atol=1e-8)
        assert_allclose(pvalue0, 1, atol=1e-6)


# Reference values from R 4.6.2, msm 1.8.2, which uses symbolic derivatives
#   library(msm)
#   mean <- c(1.5, 0.8, -0.4)
#   cov <- matrix(c(0.04, 0.01, -0.005,
#                   0.01, 0.09, 0.02,
#                   -0.005, 0.02, 0.0625), 3, 3, byrow = TRUE)
#   g <- list(~ x1 / x2, ~ exp(x3), ~ x1 * x2 * x3)
#   deltamethod(g, mean, cov, ses = TRUE)
#   deltamethod(g, mean, cov, ses = FALSE)
DELTA_PARAMS = np.array([1.5, 0.8, -0.4])
DELTA_COV_PARAMS = np.array(
    [[0.04, 0.01, -0.005], [0.01, 0.09, 0.02], [-0.005, 0.02, 0.0625]]
)
DELTA_SE_R = np.array([0.705897312379782, 0.16758001150891, 0.324616697044376])
DELTA_COV_R = np.array(
    [
        [0.498291015625, -0.0356107524456433, 0.0468125],
        [-0.0356107524456433, 0.0280830602573264, 0.0433026749739023],
        [0.0468125, 0.0433026749739023, 0.105376],
    ]
)


def _delta_fun(params):
    b1, b2, b3 = params
    return np.array([b1 / b2, np.exp(b3), b1 * b2 * b3])


def _delta_jac(params):
    b1, b2, b3 = params
    return np.array(
        [
            [1 / b2, -b1 / b2**2, 0],
            [0, 0, np.exp(b3)],
            [b2 * b3, b1 * b3, b1 * b2],
        ]
    )


@pytest.mark.parametrize("deriv", [None, _delta_jac], ids=["numerical", "analytic"])
def test_nonlinear_delta_cov_msm(deriv):
    nl = NonlinearDeltaCov(_delta_fun, DELTA_PARAMS, DELTA_COV_PARAMS, deriv=deriv)
    # complex step derivatives are exact up to rounding
    assert_allclose(nl.grad(), _delta_jac(DELTA_PARAMS), rtol=1e-12, atol=1e-15)
    assert_allclose(nl.cov(), DELTA_COV_R, rtol=1e-12)
    assert_allclose(nl.var(), DELTA_SE_R**2, rtol=1e-12)
    assert_allclose(nl.se_vectorized(), DELTA_SE_R, rtol=1e-12)
    predicted = np.array([1.875, np.exp(-0.4), -0.48])
    assert_allclose(nl.predicted(), predicted, rtol=1e-14)

    q = stats.norm.isf(0.05)
    expected = np.column_stack([predicted - q * DELTA_SE_R, predicted + q * DELTA_SE_R])
    assert_allclose(nl.conf_int(alpha=0.1), expected, rtol=1e-12)
    q = stats.t.isf(0.025, 7)
    expected = np.column_stack([predicted - q * DELTA_SE_R, predicted + q * DELTA_SE_R])
    assert_allclose(nl.conf_int(use_t=True, df=7), expected, rtol=1e-12)

    # joint Wald test with the delta method covariance, chi2 with 3 df
    value = np.array([2.0, 0.5, 0.0])
    diff = predicted - value
    statistic = diff @ np.linalg.solve(DELTA_COV_R, diff)
    stat, pvalue = nl.wald_test(value)
    assert_allclose(stat, statistic, rtol=1e-10)
    assert_allclose(pvalue, stats.chi2.sf(statistic, 3), rtol=1e-10)


def test_nonlinear_delta_cov_grad_at_params():
    nl = NonlinearDeltaCov(_delta_fun, DELTA_PARAMS, DELTA_COV_PARAMS)
    params = np.array([0.5, -1.2, 0.3])
    assert_allclose(nl.grad(params), _delta_jac(params), rtol=1e-12, atol=1e-15)
    nl = NonlinearDeltaCov(_delta_fun, DELTA_PARAMS, DELTA_COV_PARAMS, deriv=_delta_jac)
    assert_allclose(nl.grad(params), _delta_jac(params), rtol=1e-15)


def test_nonlinear_delta_cov_real_function():
    # a function that does not accept complex values uses forward differences
    def fun(params):
        if np.iscomplexobj(params):
            raise TypeError("complex values are not supported")
        return _delta_fun(params)

    nl = NonlinearDeltaCov(fun, DELTA_PARAMS, DELTA_COV_PARAMS)
    # forward differences are accurate to about the square root of the
    # machine precision, the tolerance only catches a wrong element or scale
    assert_allclose(nl.grad(), _delta_jac(DELTA_PARAMS), rtol=1e-5)
    assert_allclose(nl.se_vectorized(), DELTA_SE_R, rtol=1e-5)


def test_nonlinear_delta_cov_conf_int_options():
    nl = NonlinearDeltaCov(_delta_fun, DELTA_PARAMS, DELTA_COV_PARAMS)
    with pytest.raises(ValueError, match="t distribution requires df"):
        nl.conf_int(use_t=True)

    # precomputed predicted values and standard errors are used as given
    predicted = np.array([1.0, 2.0, 3.0])
    se = np.array([0.1, 0.2, 0.3])
    q = stats.t.isf(0.025, 12)
    ci = nl.conf_int(use_t=True, df=12, predicted=predicted, se=se)
    assert_allclose(ci, np.column_stack([predicted - q * se, predicted + q * se]))

    # extra variance is added to the delta method variance, for example the
    # variance of a new observation for a prediction interval
    var_extra = [0.5, 1.0, 2.0]
    se_total = np.sqrt(DELTA_SE_R**2 + var_extra)
    predicted = _delta_fun(DELTA_PARAMS)
    q = stats.norm.isf(0.025)
    ci = nl.conf_int(var_extra=var_extra)
    expected = np.column_stack([predicted - q * se_total, predicted + q * se_total])
    assert_allclose(ci, expected, rtol=1e-12)


def test_nonlinear_delta_cov_2d_function():
    # A 2-D return, e.g. predictions for several observations (rows) and
    # statistics (columns). var has the shape of predicted.
    exog = np.array([[1.0, 0.5, 0.0], [1.0, -1.0, 2.0], [0.0, 1.0, 1.0]])

    def fun(params):
        linpred = exog @ params
        return np.column_stack([np.exp(linpred), linpred])

    nl = NonlinearDeltaCov(fun, DELTA_PARAMS, DELTA_COV_PARAMS)
    linpred = exog @ DELTA_PARAMS
    assert_allclose(nl.predicted(), fun(DELTA_PARAMS), rtol=1e-14)
    var_linpred = np.einsum("ij,jk,ik->i", exog, DELTA_COV_PARAMS, exog)
    expected = np.column_stack([np.exp(2 * linpred) * var_linpred, var_linpred])
    assert_allclose(nl.var(), expected, rtol=1e-12)
    assert_allclose(nl.se_vectorized(), np.sqrt(expected), rtol=1e-12)
    # conf_int and summary are only available for a 1-D return
    with pytest.raises(ValueError, match="conf_int requires that func returns"):
        nl.conf_int()
    with pytest.raises(ValueError, match="summary requires that func returns"):
        nl.summary()


_DELTA_EXOG = np.array([[1.0, 0.5, 0.0], [1.0, -1.0, 2.0], [0.0, 1.0, 1.0]])


@pytest.mark.parametrize(
    "fun",
    [lambda p: (_DELTA_EXOG @ p)[None, :], lambda p: (_DELTA_EXOG @ p)[:, None]],
    ids=["row", "column"],
)
def test_nonlinear_delta_cov_2d_function_clear_error(fun):
    # The numerical derivative of a 2-D return is 3-D, so that se_vectorized
    # is 2-D. conf_int raised RuntimeError("something wrong: ci not 2
    # columns") and summary an unrelated ValueError.
    nl = NonlinearDeltaCov(fun, DELTA_PARAMS, DELTA_COV_PARAMS)
    with pytest.raises(ValueError, match=r"func returns a scalar or a 1-D array"):
        nl.conf_int()
    with pytest.raises(ValueError, match=r"se has shape \((1, 3|3, 1)\)"):
        nl.summary()

    # With the Jacobian of the linear function, predicted is squeezed and se
    # is 1-D, so that conf_int and summary work as for a 1-D return
    exog, cov_params = _DELTA_EXOG, DELTA_COV_PARAMS
    nl = NonlinearDeltaCov(fun, DELTA_PARAMS, cov_params, deriv=lambda p: exog)
    nl_1d = NonlinearDeltaCov(lambda p: exog @ p, DELTA_PARAMS, cov_params)
    se = np.sqrt(np.einsum("ij,jk,ik->i", exog, cov_params, exog))
    assert_allclose(nl.se_vectorized(), se, rtol=1e-12)
    assert_allclose(nl.conf_int(), nl_1d.conf_int(), rtol=1e-12)
    assert_equal(str(nl.summary()), str(nl_1d.summary()))


def test_nonlinear_delta_cov_one_element_2d_function():
    # A 2-D return with one element works in conf_int and summary as a
    # scalar return, also with the numerical derivative
    nl = NonlinearDeltaCov(
        lambda p: np.atleast_2d(p[0] / p[1]), DELTA_PARAMS, DELTA_COV_PARAMS
    )
    nl_scalar = NonlinearDeltaCov(lambda p: p[0] / p[1], DELTA_PARAMS, DELTA_COV_PARAMS)
    q = stats.norm.isf(0.025)
    expected = [[1.875 - q * DELTA_SE_R[0], 1.875 + q * DELTA_SE_R[0]]]
    assert_allclose(nl.conf_int(), expected, rtol=1e-12)
    assert_allclose(nl_scalar.conf_int(), expected, rtol=1e-12)
    assert_equal(str(nl.summary()), str(nl_scalar.summary()))


@pytest.mark.parametrize("asarray", [np.array, pd.Series])
def test_nonlinear_delta_cov_nan_complex_step(asarray):
    # norm.cdf is nan for complex values at infinity, so that the average has
    # a nan derivative. The second parameter is fixed at 0.
    upper = np.array([0.0, np.inf])

    def fun(params):
        params = np.asarray(params)
        return np.atleast_1d(stats.norm.cdf(upper - params[0] + params[1]).mean())

    params = asarray([0.5, 0.0])
    cov = np.diag([0.04, 0.0])
    nl = NonlinearDeltaCov(fun, params, cov)
    deriv = stats.norm.pdf(-0.5) / 2
    assert_allclose(nl.grad(), [[-deriv, deriv]], rtol=1e-6)
    assert_allclose(nl.se_vectorized(), [0.2 * deriv], rtol=1e-6)


def test_nonlinear_delta_cov_series_params():
    # func is called with params as given, a Series stays a Series also in
    # the numerical derivatives, so that func can select by label
    index = ["b1", "b2", "b3"]
    params = pd.Series(DELTA_PARAMS, index=index)
    types = []

    def fun(p):
        types.append(type(p))
        b1, b2, b3 = p["b1"], p["b2"], p["b3"]
        return np.array([b1 / b2, np.exp(b3), b1 * b2 * b3])

    nl = NonlinearDeltaCov(fun, params, DELTA_COV_PARAMS)
    assert_allclose(nl.predicted(), _delta_fun(DELTA_PARAMS), rtol=1e-14)
    assert_allclose(nl.se_vectorized(), DELTA_SE_R, rtol=1e-12)
    assert set(types) == {pd.Series}


def test_deltacov_margeff():
    # compare with discrete margins
    import statsmodels.discrete.tests.test_discrete as dt
    tc = dt.TestPoissonNewton()
    tc.setup_class()
    res_poi = tc.res1
    assert isinstance(res_poi.model._derivative_exog(res_poi.params), np.ndarray)

    # 2d f doesn't work correctly,
    # se_vectorized and predicted are 2d column vector

    def f(p):
        ex = res_poi.model.exog.mean(0)[None, :]
        fv = res_poi.model._derivative_exog(p, ex)
        return np.squeeze(fv)

    nlp = NonlinearDeltaCov(f, res_poi.params, res_poi.cov_params())

    marg = res_poi.get_margeff(at="mean")
    # margeff excludes constant, last parameter in this case
    assert_allclose(nlp.se_vectorized()[:-1], marg.margeff_se, rtol=1e-13)
    assert_allclose(nlp.predicted()[:-1], marg.margeff, rtol=1e-13)

    nlpm = res_poi._get_wald_nonlinear(f)
    # margeff excludes constant, last parameter in this case
    assert_allclose(nlpm.se_vectorized()[:-1], marg.margeff_se, rtol=1e-13)
    assert_allclose(nlpm.predicted()[:-1], marg.margeff, rtol=1e-13)
