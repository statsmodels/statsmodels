"""
Unit tests for fit_constrained
Tests for Poisson and Binomial are in discrete


Created on Sun Jan  7 09:21:39 2018

Author: Josef Perktold
"""

import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

from statsmodels.discrete.discrete_model import Logit, Poisson
from statsmodels.genmod.families import family
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.tools.tools import add_constant


class ConstrainedCompareMixin:

    @classmethod
    def setup_class(cls):
        nobs, k_exog = 100, 5
        rs = np.random.RandomState(987125)
        x = rs.randn(nobs, k_exog - 1)
        x = add_constant(x)

        y_true = x.sum(1) / 2
        y = y_true + 2 * rs.randn(nobs)
        cls.endog = y
        cls.exog = x
        cls.idx_uc = [0, 2, 3, 4]
        cls.idx_p_uc = np.array(cls.idx_uc)
        cls.idx_c = [1]
        cls.exogc = xc = x[:, cls.idx_uc]
        mod_ols_c = OLS(y - 0.5 * x[:, 1], xc)
        mod_ols_c.exog_names[:] = ["const", "x2", "x3", "x4"]
        cls.mod2 = mod_ols_c
        cls.init()

    def test_params(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.params[self.idx_p_uc], res2.params, rtol=1e-10)

    def test_se(self):
        res1 = self.res1
        res2 = self.res2

        assert_equal(res1.df_resid, res2.df_resid)
        assert_allclose(res1.scale, res2.scale, rtol=1e-10)
        assert_allclose(res1.bse[self.idx_p_uc], res2.bse, rtol=1e-10)
        assert_allclose(
            res1.cov_params()[self.idx_p_uc[:, None], self.idx_p_uc],
            res2.cov_params(),
            rtol=5e-9,
            atol=1e-15,
        )

    def test_resid(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.resid_response, res2.resid, rtol=1e-10)


class TestGLMGaussianOffset(ConstrainedCompareMixin):

    @classmethod
    def init(cls):
        cls.res2 = cls.mod2.fit()
        mod = GLM(cls.endog, cls.exogc, offset=0.5 * cls.exog[:, cls.idx_c].squeeze())
        mod.exog_names[:] = ["const", "x2", "x3", "x4"]
        cls.res1 = mod.fit()
        cls.idx_p_uc = np.arange(cls.exogc.shape[1])


class TestGLMGaussianConstrained(ConstrainedCompareMixin):

    @classmethod
    def init(cls):
        cls.res2 = cls.mod2.fit()
        mod = GLM(cls.endog, cls.exog)
        mod.exog_names[:] = ["const", "x1", "x2", "x3", "x4"]
        cls.res1 = mod.fit_constrained("x1=0.5")


class TestGLMGaussianOffsetHC(ConstrainedCompareMixin):

    @classmethod
    def init(cls):
        cov_type = "HC0"
        cls.res2 = cls.mod2.fit(cov_type=cov_type)
        mod = GLM(cls.endog, cls.exogc, offset=0.5 * cls.exog[:, cls.idx_c].squeeze())
        mod.exog_names[:] = ["const", "x2", "x3", "x4"]
        cls.res1 = mod.fit(cov_type=cov_type)
        cls.idx_p_uc = np.arange(cls.exogc.shape[1])


class TestGLMGaussianConstrainedHC(ConstrainedCompareMixin):

    @classmethod
    def init(cls):
        cov_type = "HC0"
        cls.res2 = cls.mod2.fit(cov_type=cov_type)
        mod = GLM(cls.endog, cls.exog)
        mod.exog_names[:] = ["const", "x1", "x2", "x3", "x4"]
        cls.res1 = mod.fit_constrained("x1=0.5", cov_type=cov_type)


class ConstrainedCompareWtdMixin(ConstrainedCompareMixin):

    @classmethod
    def setup_class(cls):
        nobs, k_exog = 100, 5
        rs = np.random.RandomState(987125)
        x = rs.randn(nobs, k_exog - 1)
        x = add_constant(x)
        cls.aweights = rs.randint(1, 10, nobs)

        y_true = x.sum(1) / 2
        y = y_true + 2 * rs.randn(nobs)
        cls.endog = y
        cls.exog = x
        cls.idx_uc = [0, 2, 3, 4]
        cls.idx_p_uc = np.array(cls.idx_uc)
        cls.idx_c = [1]
        cls.exogc = xc = x[:, cls.idx_uc]
        mod_ols_c = WLS(y - 0.5 * x[:, 1], xc, weights=cls.aweights)
        mod_ols_c.exog_names[:] = ["const", "x2", "x3", "x4"]
        cls.mod2 = mod_ols_c
        cls.init()


class TestGLMWtdGaussianOffset(ConstrainedCompareWtdMixin):

    @classmethod
    def init(cls):
        cls.res2 = cls.mod2.fit()
        mod = GLM(
            cls.endog,
            cls.exogc,
            offset=0.5 * cls.exog[:, cls.idx_c].squeeze(),
            var_weights=cls.aweights,
        )
        mod.exog_names[:] = ["const", "x2", "x3", "x4"]
        cls.res1 = mod.fit()
        cls.idx_p_uc = np.arange(cls.exogc.shape[1])


class TestGLMWtdGaussianConstrained(ConstrainedCompareWtdMixin):

    @classmethod
    def init(cls):
        cls.res2 = cls.mod2.fit()
        mod = GLM(cls.endog, cls.exog, var_weights=cls.aweights)
        mod.exog_names[:] = ["const", "x1", "x2", "x3", "x4"]
        cls.res1 = mod.fit_constrained("x1=0.5")


class TestGLMWtdGaussianOffsetHC(ConstrainedCompareWtdMixin):

    @classmethod
    def init(cls):
        cov_type = "HC0"
        cls.res2 = cls.mod2.fit(cov_type=cov_type)
        mod = GLM(
            cls.endog,
            cls.exogc,
            offset=0.5 * cls.exog[:, cls.idx_c].squeeze(),
            var_weights=cls.aweights,
        )
        mod.exog_names[:] = ["const", "x2", "x3", "x4"]
        cls.res1 = mod.fit(cov_type=cov_type)
        cls.idx_p_uc = np.arange(cls.exogc.shape[1])


class TestGLMWtdGaussianConstrainedHC(ConstrainedCompareWtdMixin):

    @classmethod
    def init(cls):
        cov_type = "HC0"
        cls.res2 = cls.mod2.fit(cov_type=cov_type)
        mod = GLM(cls.endog, cls.exog, var_weights=cls.aweights)
        mod.exog_names[:] = ["const", "x1", "x2", "x3", "x4"]
        cls.res1 = mod.fit_constrained("x1=0.5", cov_type=cov_type)


class TestGLMBinomialCountConstrained(ConstrainedCompareMixin):

    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.star98 import load

        # from statsmodels.genmod.tests.results.results_glm import Star98
        data = load()
        data.exog = np.asarray(data.exog)
        data.endog = np.asarray(data.endog)
        exog = add_constant(data.exog, prepend=True)
        offset = np.ones(len(data.endog))
        exog_keep = exog[:, :-5]
        cls.mod2 = GLM(data.endog, exog_keep, family=family.Binomial(), offset=offset)

        cls.mod1 = GLM(data.endog, exog, family=family.Binomial(), offset=offset)
        cls.init()

    @classmethod
    def init(cls):
        cls.res2 = cls.mod2.fit()
        k = cls.mod1.exog.shape[1]
        cls.idx_p_uc = np.arange(k - 5)
        constraints = np.eye(k)[-5:]
        cls.res1 = cls.mod1.fit_constrained(constraints)

    def test_resid(self):
        # need to override because res2 does not have resid
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.resid_response, res2.resid_response, rtol=1e-8)

    def test_glm_attr(self):
        for attr in [
            "llf",
            "null_deviance",
            "aic",
            "df_resid",
            "df_model",
            "pearson_chi2",
            "scale",
        ]:
            assert_allclose(
                getattr(self.res1, attr), getattr(self.res2, attr), rtol=1e-10
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            # FutureWarning to silence BIC warning
            assert_allclose(self.res1.bic, self.res2.bic, rtol=1e-10)

    def test_wald(self):
        res1 = self.res1
        res2 = self.res2
        k1 = len(res1.params)
        k2 = len(res2.params)

        use_f = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ValueWarning)
            wt2 = res2.wald_test(np.eye(k2)[1:], use_f=use_f, scalar=True)
            wt1 = res1.wald_test(np.eye(k1)[1:], use_f=use_f, scalar=True)
        assert_allclose(wt2.pvalue, wt1.pvalue, atol=1e-20)  # pvalue = 0
        assert_allclose(wt2.statistic, wt1.statistic, rtol=1e-8)
        assert_equal(wt2.df_denom, wt1.df_denom)

        use_f = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ValueWarning)
            wt2 = res2.wald_test(np.eye(k2)[1:], use_f=use_f, scalar=True)
            wt1 = res1.wald_test(np.eye(k1)[1:], use_f=use_f, scalar=True)
        assert_allclose(wt2.pvalue, wt1.pvalue, rtol=1)  # pvalue = 8e-273
        assert_allclose(wt2.statistic, wt1.statistic, rtol=1e-8)
        assert_equal(wt2.df_denom, wt1.df_denom)
        assert_equal(wt2.df_num, wt1.df_num)
        assert_equal(wt2.summary()[-30:], wt1.summary()[-30:])

        # smoke
        with warnings.catch_warnings():
            # RuntimeWarnings because of truedivide and scipy distributions
            # Future to silence BIC warning
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", ValueWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            self.res1.summary()
            self.res1.summary2()


class TestGLMBinomialCountConstrainedHC(TestGLMBinomialCountConstrained):
    @classmethod
    def init(cls):
        cls.res2 = cls.mod2.fit(cov_type="HC0")
        k = cls.mod1.exog.shape[1]
        cls.idx_p_uc = np.arange(k - 5)
        constraints = np.eye(k)[-5:]
        cls.res1 = cls.mod1.fit_constrained(constraints, cov_type="HC0")


def test_fit_constrained_unconstrained_model_saturated():
    # With as many observations as parameters, the unconstrained model has no
    # residual degrees of freedom, while the constrained model has some. The
    # results are those of the model with the restrictions substituted
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal((4, 3)))
    endog = rng.standard_normal(4)
    mod = GLM(endog, exog)
    assert mod.df_resid == 0
    constraints = (np.array([[0, 1, -1, 0], [0, 0, 0, 1.0]]), np.zeros(2))
    res = mod.fit_constrained(constraints)

    reduced = GLM(endog, np.column_stack([exog[:, 0], exog[:, 1] + exog[:, 2]]))
    res_reduced = reduced.fit()
    params = res_reduced.params
    assert_allclose(res.params, [params[0], params[1], params[1], 0], atol=1e-12)
    bse = res_reduced.bse
    assert_allclose(res.bse, [bse[0], bse[1], bse[1], 0], rtol=1e-10, atol=1e-12)
    assert_allclose(res.scale, res_reduced.scale, rtol=1e-10)
    assert_equal(res.df_resid, res_reduced.df_resid)
    # the scale is estimated by default, as before
    assert mod.scaletype is None
    assert_allclose(mod.scale, res.scale, rtol=1e-10)


def test_fit_constrained_fewer_obs_than_columns():
    # The unconstrained model has fewer observations than parameters, so its
    # exog has rank 4 and df_resid is 0, but the constrained model, with all
    # five coefficients equal, has one parameter
    rng = np.random.default_rng(12461)
    exog = rng.standard_normal((4, 5))
    endog = exog.sum(1) + rng.standard_normal(4)
    constraints = (np.eye(5)[:-1] - np.eye(5, k=1)[:-1], np.zeros(4))
    mod = GLM(endog, exog)
    assert mod.df_resid == 0
    res = mod.fit_constrained(constraints)

    res_reduced = GLM(endog, exog.sum(1)).fit()
    assert_allclose(res.params, np.repeat(res_reduced.params, 5), rtol=1e-10)
    assert_allclose(res.scale, res_reduced.scale, rtol=1e-10)
    assert_allclose(res.bse, np.repeat(res_reduced.bse, 5), rtol=1e-10)
    # these were those of the unconstrained model, whose exog has rank 4,
    # plus and minus the number of constraints
    assert_equal(res.df_resid, 3)
    assert_equal(res.df_model, 0)
    assert mod.scaletype is None
    assert_allclose(mod.scale, res.scale, rtol=1e-10)


@pytest.mark.parametrize("model", ["GLM", "Poisson"])
def test_fit_constrained_df_collinear(model):
    # The constraint removes the collinear column. The model has as many
    # parameters as the one without this column, whose degrees of freedom it
    # has, but df_resid was one larger and df_model one smaller
    rng = np.random.default_rng(20261224)
    x = rng.standard_normal((50, 2))
    exog = np.column_stack([np.ones(50), x, x[:, 0]])
    endog = rng.poisson(np.exp(0.2 + 0.3 * x[:, 0]))
    kwds = {}
    if model == "GLM":
        model_class, fit_kwds = GLM, {}
        kwds["family"] = family.Poisson()
    else:
        model_class, fit_kwds = Poisson, {"disp": 0}
    constraints = (np.array([[0, 0, 0, 1.0]]), np.zeros(1))
    res = model_class(endog, exog, **kwds).fit_constrained(constraints, **fit_kwds)
    expected = model_class(endog, exog[:, :3], **kwds).fit(**fit_kwds)
    assert_allclose(res.params[:3], expected.params, rtol=1e-6)
    assert_equal(res.df_resid, expected.df_resid)
    assert_equal(res.df_model, expected.df_model)


@pytest.mark.parametrize(
    "fit_kwds",
    [
        {"use_t": True},
        {"cov_type": "HC1"},
        {"cov_type": "cluster", "cov_kwds": {"groups": np.arange(60) % 6}},
        {
            "cov_type": "cluster",
            "cov_kwds": {"groups": np.arange(60) % 6},
            "use_t": True,
        },
    ],
    ids=["use_t", "hc1", "cluster", "cluster-use_t"],
)
@pytest.mark.parametrize("model", ["GLM", "Poisson", "Logit"])
def test_fit_constrained_inference_options(model, fit_kwds):
    # the results had the defaults of use_t and, for GLM, of cov_type, so
    # that the p-values were those of the normal distribution
    rng = np.random.default_rng(20270102)
    x = rng.standard_normal((60, 2))
    exog = add_constant(x)
    # x1 = x2, the constrained model is the model on x1 + x2
    exog_sum = add_constant(x.sum(1))
    kwds = {}
    if model == "Logit":
        endog = rng.binomial(1, 0.5, size=60).astype(float)
        model_class, fit_kwds = Logit, dict(fit_kwds, disp=0)
    else:
        endog = rng.poisson(np.exp(0.2 + 0.3 * x[:, 0])).astype(float)
        if model == "GLM":
            model_class = GLM
            kwds["family"] = family.Poisson()
        else:
            model_class, fit_kwds = Poisson, dict(fit_kwds, disp=0)

    res = model_class(endog, exog, **kwds).fit_constrained("x1 = x2", **fit_kwds)
    expected = model_class(endog, exog_sum, **kwds).fit(**fit_kwds)

    assert res.use_t is expected.use_t
    assert res.cov_type == expected.cov_type
    assert getattr(res, "df_resid_inference", None) == getattr(
        expected, "df_resid_inference", None
    )
    assert_allclose(res.bse[:2], expected.bse, rtol=1e-6)
    assert_allclose(res.pvalues[:2], expected.pvalues, rtol=1e-6)
    assert_allclose(res.conf_int()[:2], expected.conf_int(), rtol=1e-6)
    shown = re.search(r"Covariance Type:\s+(\S+)", str(res.summary()))
    assert shown[1] == expected.cov_type


@pytest.mark.parametrize(
    "method", ["IRLS", "newton", "bfgs", "cg", "ncg", "nm", "lbfgs"]
)
def test_fit_constrained_status_is_constrained_fit(method):
    # The status was that of the fit with maxiter=0 that creates the results,
    # converged False, method "IRLS" and one iteration
    rng = np.random.default_rng(20261225)
    exog = add_constant(rng.standard_normal((200, 2)))
    endog = rng.poisson(np.exp(exog @ [0.3, 0.4, 0.3]))
    fit_kwds = {} if method == "IRLS" else {"method": method, "maxiter": 1000}
    mod = GLM(endog, exog, family=family.Poisson())
    res = mod.fit_constrained("x1 = x2", **fit_kwds)

    res_constr = res.results_constrained
    assert res.converged is res_constr.converged
    assert res.converged
    assert res.method == method
    assert res.fit_history is res_constr.fit_history
    assert res.fit_history["iteration"] > 0
    shown = re.search(r"No. Iterations:\s+(\d+)", str(res.summary()))
    assert int(shown[1]) == res.fit_history["iteration"]
    if method == "IRLS":
        assert not hasattr(res, "mle_retvals")
        assert res.mle_settings["optimizer"] == "IRLS"
        # the model on x1 + x2 takes the same steps
        exog_sum = np.column_stack([exog[:, 0], exog[:, 1] + exog[:, 2]])
        res_sum = GLM(endog, exog_sum, family=family.Poisson()).fit()
        assert res.fit_history["iteration"] == res_sum.fit_history["iteration"]
    else:
        assert res.mle_retvals is res_constr.mle_retvals
        assert not hasattr(res, "mle_settings")
