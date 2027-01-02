"""
Test functions for models.GLM
"""
import copy
from decimal import Decimal
import itertools
from pathlib import Path
import re
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_array_less,
    assert_equal,
)
import pandas as pd
from pandas.testing import assert_index_equal, assert_series_equal
import pytest
from scipy import special, stats

from statsmodels._options import option_context
import statsmodels.api as sm
from statsmodels.datasets import cpunish, longley
from statsmodels.discrete import discrete_model as discrete
from statsmodels.formula._manager import FormulaManager
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.genmod.qif import QIF
from statsmodels.genmod.tests.results import results_poisson_large_exog as large_exog
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import (
    approx_fprime,
    approx_fprime_cs,
    approx_hess,
    approx_hess_cs,
)
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    DomainWarning,
    HessianInversionWarning,
    PerfectSeparationWarning,
    SpecificationWarning,
    ValueWarning,
)
from statsmodels.tools.tools import add_constant

# Test Precisions
DECIMAL_4 = 4
DECIMAL_3 = 3
DECIMAL_2 = 2
DECIMAL_1 = 1
DECIMAL_0 = 0


@pytest.fixture(scope="module")
def iris():
    cur_dir = Path(__file__).resolve().parent
    return pd.read_csv(
        Path(cur_dir).joinpath("results", "iris.csv")
    ).values


class CheckModelResultsMixin:
    """
    res2 should be either the results from RModelWrap
    or the results as defined in model_results_data
    """

    decimal_params = DECIMAL_4

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, self.decimal_params)

    decimal_bse = DECIMAL_4

    def test_standard_errors(self):
        assert_allclose(
            self.res1.bse,
            self.res2.bse,
            atol=10 ** (-self.decimal_bse),
            rtol=1e-5,
        )

    decimal_resids = DECIMAL_4

    def test_residuals(self):
        # fix incorrect numbers in resid_working results
        # residuals for Poisson are also tested in test_glm_weights.py
        import copy

        # new numpy would have copy method
        resid2 = copy.copy(self.res2.resids)
        resid2[:, 2] *= self.res1.family.link.deriv(self.res1.mu) ** 2
        if isinstance(self.res1.model.family, sm.families.Binomial):
            # the stored numbers of a model with counts also have n_trials ** 2
            resid2[:, 2] /= self.res1.model.n_trials**2

        atol = float(10 ** (-self.decimal_resids))
        resid_a = self.res1.resid_anscombe_unscaled
        resids = np.column_stack(
            (
                self.res1.resid_pearson,
                self.res1.resid_deviance,
                self.res1.resid_working,
                resid_a,
                self.res1.resid_response,
            )
        )
        assert_allclose(resids, resid2, rtol=1e-6, atol=atol)

    decimal_aic_R = DECIMAL_4

    def test_aic_R(self):
        # R includes the estimation of the scale as a lost dof
        # Does not with Gamma though
        if self.res1.scale != 1:
            dof = 2
        else:
            dof = 0
        if isinstance(self.res1.model.family, (sm.families.NegativeBinomial)):
            llf = self.res1.model.family.loglike(
                self.res1.model.endog,
                self.res1.mu,
                self.res1.model.var_weights,
                self.res1.model.freq_weights,
                scale=1,
            )
            aic = -2 * llf + 2 * (self.res1.df_model + 1)
        else:
            aic = self.res1.aic
        assert_almost_equal(aic + dof, self.res2.aic_R, self.decimal_aic_R)

    decimal_aic_Stata = DECIMAL_4

    def test_aic_Stata(self):
        # Stata uses the below llf for aic definition for these families
        if isinstance(
            self.res1.model.family,
            (
                sm.families.Gamma,
                sm.families.InverseGaussian,
                sm.families.NegativeBinomial,
            ),
        ):
            llf = self.res1.model.family.loglike(
                self.res1.model.endog,
                self.res1.mu,
                self.res1.model.var_weights,
                self.res1.model.freq_weights,
                scale=1,
            )
            aic = (-2 * llf + 2 * (self.res1.df_model + 1)) / self.res1.nobs
        else:
            aic = self.res1.aic / self.res1.nobs
        assert_almost_equal(aic, self.res2.aic_Stata, self.decimal_aic_Stata)

    decimal_deviance = DECIMAL_4

    def test_deviance(self):
        assert_almost_equal(
            self.res1.deviance, self.res2.deviance, self.decimal_deviance
        )

    decimal_scale = DECIMAL_4

    def test_scale(self):
        assert_almost_equal(self.res1.scale, self.res2.scale, self.decimal_scale)

    decimal_loglike = DECIMAL_4

    def test_loglike(self):
        # Stata uses the below llf for these families
        # We differ with R for them
        if isinstance(
            self.res1.model.family,
            (
                sm.families.Gamma,
                sm.families.InverseGaussian,
                sm.families.NegativeBinomial,
            ),
        ):
            llf = self.res1.model.family.loglike(
                self.res1.model.endog,
                self.res1.mu,
                self.res1.model.var_weights,
                self.res1.model.freq_weights,
                scale=1,
            )
        else:
            llf = self.res1.llf
        assert_almost_equal(llf, self.res2.llf, self.decimal_loglike)

    decimal_null_deviance = DECIMAL_4

    def test_null_deviance(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DomainWarning)

            assert_almost_equal(
                self.res1.null_deviance,
                self.res2.null_deviance,
                self.decimal_null_deviance,
            )

    decimal_bic = DECIMAL_4

    def test_bic(self):
        assert_almost_equal(
            self.res1.bic_deviance, self.res2.bic_Stata, self.decimal_bic
        )

    def test_degrees(self):
        assert_equal(self.res1.model.df_resid, self.res2.df_resid)

    decimal_fittedvalues = DECIMAL_4

    def test_fittedvalues(self):
        assert_almost_equal(
            self.res1.fittedvalues,
            self.res2.fittedvalues,
            self.decimal_fittedvalues,
        )

    def test_tpvalues(self):
        # test comparing tvalues and pvalues with normal implementation
        # make sure they use normal distribution (inherited in results class)
        params = self.res1.params
        tvalues = params / self.res1.bse
        pvalues = stats.norm.sf(np.abs(tvalues)) * 2
        half_width = stats.norm.isf(0.025) * self.res1.bse
        conf_int = np.column_stack((params - half_width, params + half_width))
        if isinstance(tvalues, pd.Series):
            assert_series_equal(self.res1.tvalues, tvalues)
        else:
            assert_almost_equal(self.res1.tvalues, tvalues)
        assert_almost_equal(self.res1.pvalues, pvalues)
        assert_almost_equal(self.res1.conf_int(), conf_int)

    def test_pearson_chi2(self):
        if hasattr(self.res2, "pearson_chi2"):
            assert_allclose(
                self.res1.pearson_chi2,
                self.res2.pearson_chi2,
                atol=1e-6,
                rtol=1e-6,
            )

    def test_prsquared(self):
        if hasattr(self.res2, "prsquared"):
            assert_allclose(
                self.res1.pseudo_rsquared(kind="mcf"),
                self.res2.prsquared,
                rtol=0.05,
            )

        if hasattr(self.res2, "prsquared_cox_snell"):
            assert_allclose(
                float(self.res1.pseudo_rsquared(kind="cs")),
                self.res2.prsquared_cox_snell,
                rtol=0.05,
            )

    @pytest.mark.smoke
    def test_summary(self):
        self.res1.summary()

    @pytest.mark.smoke
    def test_summary2(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DomainWarning)
            self.res1.summary2()

    @option_context("future.pandas_predict", True)
    def test_get_distribution(self):
        res1 = self.res1
        if not hasattr(res1.model.family, "get_distribution"):
            # only Tweedie has not get_distribution
            pytest.skip("get_distribution not available")

        if isinstance(res1.model.family, sm.families.NegativeBinomial):
            res_scale = 1  # QMLE scale can differ from 1
        else:
            res_scale = res1.scale

        distr = res1.model.family.get_distribution(res1.fittedvalues, res_scale)
        var_endog = res1.model.family.variance(res1.fittedvalues) * res_scale
        m, v = distr.stats()
        assert_allclose(res1.fittedvalues, m, rtol=1e-13)
        assert_allclose(var_endog, v, rtol=1e-13)
        # check model method
        distr2 = res1.model.get_distribution(res1.params, res_scale)
        for k in distr2.kwds:
            assert_allclose(distr.kwds[k], distr2.kwds[k], rtol=1e-13)

        # compare var with predict
        var_ = res1.predict(which="var_unscaled")
        assert_allclose(var_ * res_scale, var_endog, rtol=1e-13)

        # check get_distribution of results instance
        if getattr(self, "has_edispersion", False):
            with pytest.warns(UserWarning, match="using scale=1"):
                distr3 = res1.get_distribution()
        else:
            distr3 = res1.get_distribution()
        for k in distr2.kwds:
            assert_allclose(distr3.kwds[k], distr2.kwds[k], rtol=1e-13)


class CheckComparisonMixin:

    def test_compare_discrete(self):
        res1 = self.res1
        resd = self.resd

        assert_allclose(res1.llf, resd.llf, rtol=1e-10)
        score_obs1 = res1.model.score_obs(res1.params * 0.98)
        score_obsd = resd.model.score_obs(resd.params * 0.98)
        assert_allclose(score_obs1, score_obsd, rtol=1e-10)

        # score
        score1 = res1.model.score(res1.params * 0.98)
        assert_allclose(score1, score_obs1.sum(0), atol=1e-20)
        score0 = res1.model.score(res1.params)
        assert_allclose(score0, np.zeros(score_obs1.shape[1]), atol=5e-7)

        hessian1 = res1.model.hessian(res1.params * 0.98, observed=False)
        hessiand = resd.model.hessian(resd.params * 0.98)
        assert_allclose(hessian1, hessiand, rtol=1e-10)

        hessian1 = res1.model.hessian(res1.params * 0.98, observed=True)
        hessiand = resd.model.hessian(resd.params * 0.98)
        assert_allclose(hessian1, hessiand, rtol=1e-9)

    def test_score_test(self):
        res1 = self.res1
        # fake example, should be zero, k_constraint should be 0
        st, pv, df = res1.model.score_test(res1.params, k_constraints=1)
        assert_allclose(st, 0, atol=1e-20)
        assert_allclose(pv, 1, atol=1e-10)
        assert_equal(df, 1)

        st, pv, df = res1.model.score_test(res1.params, k_constraints=0)
        assert_allclose(st, 0, atol=1e-20)
        assert_(np.isnan(pv), msg=repr(pv))
        assert_equal(df, 0)

        # TODO: no verified numbers largely SMOKE test
        exog_extra = res1.model.exog[:, 1] ** 2
        st, pv, df = res1.model.score_test(res1.params, exog_extra=exog_extra)
        assert_array_less(0.1, st)
        assert_array_less(0.1, pv)
        assert_equal(df, 1)

    def test_get_prediction(self):
        pred1 = self.res1.get_prediction()  # GLM
        predd = self.resd.get_prediction()  # discrete class
        assert_allclose(predd.predicted, pred1.predicted_mean, rtol=1e-11)
        assert_allclose(predd.se, pred1.se_mean, rtol=1e-6)
        assert_allclose(
            predd.summary_frame().values,
            pred1.summary_frame().values,
            rtol=1e-6,
        )

        pred1 = self.res1.get_prediction(which="mean")  # GLM
        predd = self.resd.get_prediction()  # discrete class
        assert_allclose(predd.predicted, pred1.predicted, rtol=1e-11)
        assert_allclose(predd.se, pred1.se, rtol=1e-6)
        assert_allclose(
            predd.summary_frame().values,
            pred1.summary_frame().values,
            rtol=1e-6,
        )


class TestGlmGaussian(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        """
        Test Gaussian family with canonical identity link
        """
        # Test Precisions
        cls.decimal_resids = DECIMAL_3
        cls.decimal_params = DECIMAL_2
        cls.decimal_bic = DECIMAL_0
        cls.decimal_bse = DECIMAL_3

        from statsmodels.datasets.longley import load

        cls.data = load()
        cls.data.endog = np.require(cls.data.endog, requirements="W")
        cls.data.exog = np.require(cls.data.exog, requirements="W")
        cls.data.exog = add_constant(cls.data.exog, prepend=False)
        cls.res1 = GLM(
            cls.data.endog, cls.data.exog, family=sm.families.Gaussian()
        ).fit()
        from .results.results_glm import Longley

        cls.res2 = Longley()

    def test_compare_OLS(self):
        res1 = self.res1
        # OLS does not define score_obs
        from statsmodels.regression.linear_model import OLS

        resd = OLS(self.data.endog, self.data.exog).fit(use_t=False)
        self.resd = resd  # attach to access from the outside

        assert_allclose(res1.llf, resd.llf, rtol=1e-10)
        score_obs1 = res1.model.score_obs(res1.params, scale=None)
        score_obsd = resd.resid[:, None] / resd.scale * resd.model.exog
        # low precision because of badly scaled exog
        assert_allclose(score_obs1, score_obsd, rtol=1e-8)

        score_obs1 = res1.model.score_obs(res1.params, scale=1)
        score_obsd = resd.resid[:, None] * resd.model.exog
        assert_allclose(score_obs1, score_obsd, rtol=1e-8)

        hess_obs1 = res1.model.hessian(res1.params, scale=None)
        hess_obsd = -1.0 / resd.scale * resd.model.exog.T.dot(resd.model.exog)
        # low precision because of badly scaled exog
        assert_allclose(hess_obs1, hess_obsd, rtol=1e-8)

        pred1 = res1.get_prediction()  # GLM
        predd = resd.get_prediction()  # discrete class
        assert_allclose(predd.predicted, pred1.predicted_mean, rtol=1e-11)
        assert_allclose(predd.se, pred1.se_mean, rtol=1e-6)
        assert_allclose(
            predd.summary_frame().values[:, :4],
            pred1.summary_frame().values,
            rtol=1e-6,
        )

        pred1 = self.res1.get_prediction(which="mean")  # GLM
        predd = self.resd.get_prediction()  # discrete class
        assert_allclose(predd.predicted, pred1.predicted, rtol=1e-11)
        assert_allclose(predd.se, pred1.se, rtol=1e-6)
        assert_allclose(
            predd.summary_frame().values[:, :4],
            pred1.summary_frame().values,
            rtol=1e-6,
        )


class TestGlmGaussianGradient(TestGlmGaussian):
    @classmethod
    def setup_class(cls):
        """
        Test Gaussian family with canonical identity link
        """
        # Test Precisions
        cls.decimal_resids = DECIMAL_3
        cls.decimal_params = DECIMAL_2
        cls.decimal_bic = DECIMAL_0
        cls.decimal_bse = DECIMAL_2

        from statsmodels.datasets.longley import load

        cls.data = load()
        cls.data.endog = np.require(cls.data.endog, requirements="W")
        cls.data.exog = np.require(cls.data.exog, requirements="W")
        cls.data.exog = add_constant(cls.data.exog, prepend=False)
        with warnings.catch_warnings():
            # With the badly conditioned Longley design, rounding error can
            # change the intercept (about -3.5e6) by 1e-7 in every Newton
            # step, more than the absolute tolerance of 1e-8, after the
            # parameters agree with OLS to 1e-11: newton can stop at maxiter
            # and warn
            warnings.simplefilter("ignore", ConvergenceWarning)
            cls.res1 = GLM(
                cls.data.endog, cls.data.exog, family=sm.families.Gaussian()
            ).fit(method="newton")
        from .results.results_glm import Longley

        cls.res2 = Longley()


class TestGaussianLog(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        # Test Precision
        cls.decimal_aic_R = DECIMAL_0
        cls.decimal_aic_Stata = DECIMAL_2
        cls.decimal_loglike = DECIMAL_0
        cls.decimal_null_deviance = DECIMAL_1

        nobs = 100
        x = np.arange(nobs)
        rs = np.random.RandomState(54321)
        #        y = 1.0 - .02*x - .001*x**2 + 0.001 * rs.randn(nobs)
        cls.X = np.c_[np.ones((nobs, 1)), x, x**2]
        cls.lny = np.exp(-(-1.0 + 0.02 * x + 0.0001 * x**2)) + 0.001 * rs.randn(nobs)

        GaussLog_Model = GLM(
            cls.lny,
            cls.X,
            family=sm.families.Gaussian(sm.families.links.Log()),
        )
        cls.res1 = GaussLog_Model.fit()
        from .results.results_glm import GaussianLog

        cls.res2 = GaussianLog()


class TestGaussianInverse(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        # Test Precisions
        cls.decimal_bic = DECIMAL_1
        cls.decimal_aic_R = DECIMAL_1
        cls.decimal_aic_Stata = DECIMAL_3
        cls.decimal_loglike = DECIMAL_1
        cls.decimal_resids = DECIMAL_3

        nobs = 100
        x = np.arange(nobs)
        rs = np.random.RandomState(54321)
        cls.y = 1.0 + 2.0 * x + x**2 + 0.1 * rs.randn(nobs)
        cls.X = np.c_[np.ones((nobs, 1)), x, x**2]
        cls.y_inv = (1.0 + 0.02 * x + 0.001 * x**2) ** -1 + 0.001 * rs.randn(nobs)
        InverseLink_Model = GLM(
            cls.y_inv,
            cls.X,
            family=sm.families.Gaussian(sm.families.links.InversePower()),
        )
        InverseLink_Res = InverseLink_Model.fit()
        cls.res1 = InverseLink_Res
        from .results.results_glm import GaussianInverse

        cls.res2 = GaussianInverse()


class TestGlmBinomial(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        """
        Test Binomial family with canonical logit link using star98 dataset.
        """
        cls.decimal_resids = DECIMAL_1
        cls.decimal_bic = DECIMAL_2

        from statsmodels.datasets.star98 import load

        from .results.results_glm import Star98

        data = load()
        data.endog = np.require(data.endog, requirements="W")
        data.exog = np.require(data.exog, requirements="W")
        data.exog = add_constant(data.exog, prepend=False)
        cls.res1 = GLM(data.endog, data.exog, family=sm.families.Binomial()).fit()
        # NOTE: if you want to replicate with RModel
        # res2 = RModel(data.endog[:,0]/trials, data.exog, r.glm,
        #        family=r.binomial, weights=trials)

        cls.res2 = Star98()

    def test_endog_dtype(self):
        from statsmodels.datasets.star98 import load

        data = load()
        data.exog = add_constant(data.exog, prepend=False)
        endog = data.endog.astype(int)
        res2 = GLM(endog, data.exog, family=sm.families.Binomial()).fit()
        assert_allclose(res2.params, self.res1.params)
        endog = data.endog.astype(np.double)
        res3 = GLM(endog, data.exog, family=sm.families.Binomial()).fit()
        assert_allclose(res3.params, self.res1.params)

    def test_invalid_endog(self):
        # GH2733 inspired check
        rs = np.random.RandomState(99846731)
        endog = rs.randint(0, 100, size=(1000, 3))
        exog = rs.standard_normal((1000, 2))
        with pytest.raises(ValueError, match="endog has more than 2 columns"):
            GLM(endog, exog, family=sm.families.Binomial())

    def test_invalid_endog_formula(self):
        # GH2733
        rs = np.random.RandomState(32839021)
        n = 200
        exog = rs.normal(size=(n, 2))
        endog = rs.randint(0, 3, size=n).astype(str)
        # formula interface
        data = pd.DataFrame({"y": endog, "x1": exog[:, 0], "x2": exog[:, 1]})
        with pytest.raises(ValueError, match="array with multiple columns"):
            sm.GLM.from_formula("y ~ x1 + x2", data, family=sm.families.Binomial())

    def test_get_distribution_binom_count(self):
        # test for binomial counts with n_trials > 1
        res1 = self.res1
        res_scale = 1  # QMLE scale can differ from 1

        mu_prob = res1.fittedvalues
        n = res1.model.n_trials
        distr = res1.model.family.get_distribution(mu_prob, res_scale, n_trials=n)
        var_endog = res1.model.family.variance(mu_prob) * res_scale
        m, v = distr.stats()
        assert_allclose(mu_prob * n, m, rtol=1e-13)
        assert_allclose(var_endog * n, v, rtol=1e-13)

        # check model method
        distr2 = res1.model.get_distribution(res1.params, res_scale, n_trials=n)
        for k in distr2.kwds:
            assert_allclose(distr.kwds[k], distr2.kwds[k], rtol=1e-13)

        # check results method, the mean of the counts is n_trials * mu
        distr3 = res1.get_distribution(n_trials=n)
        for k in distr2.kwds:
            assert_allclose(distr3.kwds[k], distr2.kwds[k], rtol=1e-13)
        assert_allclose(distr3.mean(), mu_prob * n, rtol=1e-13)


X_BIN_COUNTS = np.array([-1.2, -0.8, -0.5, -0.1, 0.2, 0.4, 0.9, 1.3, 1.7, 2.1])
N_BIN_COUNTS = np.array([5, 12, 8, 20, 15, 9, 30, 11, 7, 25])
S_BIN_COUNTS = np.array([1, 3, 2, 8, 8, 5, 19, 8, 6, 22])
# R 4.6.2, with glm.control(epsilon=1e-12):
# fit <- glm(cbind(s, n - s) ~ x, family=binomial(link=<link>))
# residuals(fit, type="working")
RESID_WORKING_BIN_COUNTS = {
    "logit": [
        0.1754385201505778,
        0.0316066173170285,
        -0.2690135605706277,
        -0.0151574416463294,
        0.2068563164604505,
        0.0847842081876113,
        -0.1220657711095417,
        -0.1111284271101976,
        0.2554924064086891,
        0.0567520892282787,
    ],
    "probit": [
        0.10368523893859898,
        0.01066943313302451,
        -0.17229106349024684,
        -0.01548680135676749,
        0.12981158500508583,
        0.05787905670504737,
        -0.06116071258475842,
        -0.05304205537546421,
        0.14417901658761101,
        0.00702190466566569,
    ],
    "cloglog": [
        -0.09656459086163782,
        -0.10993941570007311,
        -0.28544286009485248,
        -0.00925957800841888,
        0.19579017012613423,
        0.11953544885239635,
        -0.00443435899147219,
        -0.01401991901053623,
        0.11614595786978010,
        -0.06266064354727123,
    ],
}


@pytest.mark.parametrize(
    "link",
    [
        ("logit", sm.families.links.Logit),
        ("probit", sm.families.links.Probit),
        ("cloglog", sm.families.links.CLogLog),
    ],
    ids=lambda x: x[0],
)
def test_resid_working_binomial_counts(link):
    # the working residuals of a model with several trials per observation
    # are (y - mu) * g'(mu) with y the proportion, they have no n_trials
    name, link_class = link
    exog = add_constant(X_BIN_COUNTS)
    endog = np.column_stack((S_BIN_COUNTS, N_BIN_COUNTS - S_BIN_COUNTS))
    family = sm.families.Binomial(link=link_class())
    res = GLM(endog, exog, family=family).fit(tol=1e-12)
    resid_working = np.asarray(res.resid_working)

    # R's value; with tol=1e-12 here and epsilon=1e-12 in R the largest
    # relative difference of the three links is 9e-8 (cloglog)
    assert_allclose(resid_working, RESID_WORKING_BIN_COUNTS[name], rtol=1e-6)
    # definition
    prop = S_BIN_COUNTS / N_BIN_COUNTS
    assert_allclose(
        resid_working, (prop - res.mu) * family.link.deriv(res.mu), rtol=1e-12
    )
    # the same proportions with 3 times the counts have the same fit
    res3 = GLM(3 * endog, exog, family=family).fit(tol=1e-12)
    assert_allclose(res3.params, res.params, rtol=1e-8)
    assert_allclose(np.asarray(res3.resid_working), resid_working, rtol=1e-8)


class TestGlmBernoulli(CheckModelResultsMixin, CheckComparisonMixin):
    @classmethod
    def setup_class(cls):
        from .results.results_glm import Lbw

        cls.res2 = Lbw()
        cls.res1 = GLM(
            cls.res2.endog, cls.res2.exog, family=sm.families.Binomial()
        ).fit()

        modd = discrete.Logit(cls.res2.endog, cls.res2.exog)
        cls.resd = modd.fit(start_params=cls.res1.params * 0.9, disp=False)

    def test_score_r(self):
        res1 = self.res1
        res2 = self.res2
        st, pv, df = res1.model.score_test(
            res1.params, exog_extra=res1.model.exog[:, 1] ** 2
        )
        st_res = 0.2837680293459376  # (-0.5326988167303712)**2
        assert_allclose(st, st_res, rtol=1e-4)

        st, pv, df = res1.model.score_test(
            res1.params, exog_extra=res1.model.exog[:, 0] ** 2
        )
        st_res = 0.6713492821514992  # (-0.8193590679009413)**2
        assert_allclose(st, st_res, rtol=1e-4)

        select = list(range(9))
        select.pop(7)

        res1b = GLM(
            res2.endog,
            res2.exog.iloc[:, select],
            family=sm.families.Binomial(),
        ).fit()
        tres = res1b.model.score_test(res1b.params, exog_extra=res1.model.exog[:, -2])
        tres = np.asarray(tres[:2]).ravel()
        tres_r = (2.7864148487452, 0.0950667)
        assert_allclose(tres, tres_r, rtol=1e-4)

        cmd_r = """\
        data = read.csv("...statsmodels\\statsmodels\\genmod\\tests\\results\\stata_lbw_glm.csv")

        data["race_black"] = data["race"] == "black"
        data["race_other"] = data["race"] == "other"
        mod = glm(low ~ age + lwt + race_black + race_other + smoke + ptl + ht + ui, family=binomial, data=data)
        options(digits=16)
        anova(mod, test="Rao")

        library(statmod)
        s = glm.scoretest(mod, data["age"]**2)
        s**2
        s = glm.scoretest(mod, data["lwt"]**2)
        s**2
        """
        assert isinstance(cmd_r, str)


def _check_aic_r_profile_scale(res1, res2):
    # R uses a log-likelihood with scale=deviance/nobs for these families and
    # counts the scale as a parameter
    llf = res1.model.family.loglike(
        res1.model.endog, res1.mu, scale=res1.deviance / res1.nobs
    )
    assert_allclose(-2 * llf + 2 * (res1.df_model + 2), res2.aic_R, rtol=1e-7)


class TestGlmGamma(CheckModelResultsMixin):

    @classmethod
    def setup_class(cls):
        """
        Tests Gamma family with canonical inverse link (power -1)
        """
        # Test Precisions
        cls.decimal_resids = DECIMAL_2

        from statsmodels.datasets.scotland import load

        from .results.results_glm import Scotvote

        data = load()
        data.exog = add_constant(data.exog, prepend=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res1 = GLM(data.endog, data.exog, family=sm.families.Gamma()).fit()
        cls.res1 = res1
        #        res2 = RModel(data.endog, data.exog, r.glm, family=r.Gamma)
        res2 = Scotvote()
        cls.res2 = res2

    def test_aic_R(self):
        _check_aic_r_profile_scale(self.res1, self.res2)


class TestGlmGammaLog(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        # Test Precisions
        cls.decimal_resids = DECIMAL_3
        cls.decimal_aic_R = DECIMAL_0
        cls.decimal_fittedvalues = DECIMAL_3

        from .results.results_glm import CancerLog

        res2 = CancerLog()
        cls.res1 = GLM(
            res2.endog,
            res2.exog,
            family=sm.families.Gamma(link=sm.families.links.Log()),
        ).fit()
        cls.res2 = res2


class TestGlmGammaIdentity(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        # Test Precisions
        cls.decimal_params = DECIMAL_2
        cls.decimal_aic_R = DECIMAL_0
        cls.decimal_loglike = DECIMAL_1

        from .results.results_glm import CancerIdentity

        res2 = CancerIdentity()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fam = sm.families.Gamma(link=sm.families.links.Identity())
            cls.res1 = GLM(res2.endog, res2.exog, family=fam).fit()
        cls.res2 = res2

    def test_residuals(self):
        # res2.resids are the residuals of the log link model, so build the
        # residuals from the fitted values of Stata
        y = self.res1.model.endog
        mu = np.asarray(self.res2.fittedvalues)
        # pearson, deviance and anscombe residuals are relative to mu
        ratio = y / mu - 1
        deviance = np.sign(ratio) * np.sqrt(2 * (ratio - np.log(y / mu)))
        anscombe = 3 * (np.cbrt(y) - np.cbrt(mu)) / np.cbrt(mu)
        # atol: our mu differs from the Stata mu by up to 2e-5 relative
        assert_allclose(self.res1.resid_pearson, ratio, rtol=0, atol=5e-4)
        assert_allclose(self.res1.resid_deviance, deviance, rtol=0, atol=5e-4)
        assert_allclose(
            self.res1.resid_anscombe_unscaled, anscombe, rtol=0, atol=5e-4
        )
        # the derivative of the identity link is 1
        assert_allclose(self.res1.resid_working, y - mu, rtol=0, atol=2e-3)
        assert_allclose(self.res1.resid_response, y - mu, rtol=0, atol=2e-3)


class TestGlmPoisson(CheckModelResultsMixin, CheckComparisonMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Poisson family with canonical log link.

        Test results were obtained by R.
        """
        from .results.results_glm import Cpunish

        cls.data = cpunish.load()
        cls.data.endog = np.require(cls.data.endog, requirements="W")
        cls.data.exog = np.require(cls.data.exog, requirements="W")
        cls.data.exog[:, 3] = np.log(cls.data.exog[:, 3])
        cls.data.exog = add_constant(cls.data.exog, prepend=False)
        cls.res1 = GLM(
            cls.data.endog, cls.data.exog, family=sm.families.Poisson()
        ).fit()
        cls.res2 = Cpunish()
        # compare with discrete, start close to save time
        modd = discrete.Poisson(cls.data.endog, cls.data.exog)
        cls.resd = modd.fit(start_params=cls.res1.params * 0.9, disp=False)


class TestGlmInvgauss(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests the Inverse Gaussian family in GLM.

        Notes
        -----
        Used the rndivgx.ado file provided by Hardin and Hilbe to
        generate the data.  Results are read from model_results, which
        were obtained by running R_ig.s
        """
        # Test Precisions
        cls.decimal_aic_R = DECIMAL_0
        cls.decimal_loglike = DECIMAL_0

        from .results.results_glm import InvGauss

        res2 = InvGauss()
        res1 = GLM(res2.endog, res2.exog, family=sm.families.InverseGaussian()).fit()
        cls.res1 = res1
        cls.res2 = res2

    def test_get_distribution(self):
        res1 = self.res1
        distr = res1.model.family.get_distribution(res1.fittedvalues, res1.scale)
        var_endog = res1.model.family.variance(res1.fittedvalues) * res1.scale
        m, v = distr.stats()
        assert_allclose(res1.fittedvalues, m, rtol=1e-13)
        assert_allclose(var_endog, v, rtol=1e-13)


class TestGlmInvgaussLog(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        # Test Precisions
        cls.decimal_resids = DECIMAL_3

        from .results.results_glm import InvGaussLog

        res2 = InvGaussLog()
        cls.res1 = GLM(
            res2.endog,
            res2.exog,
            family=sm.families.InverseGaussian(link=sm.families.links.Log()),
        ).fit()
        cls.res2 = res2

    def test_aic_R(self):
        _check_aic_r_profile_scale(self.res1, self.res2)


class TestGlmInvgaussIdentity(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        # Test Precisions
        cls.decimal_fittedvalues = DECIMAL_3
        cls.decimal_params = DECIMAL_3

        from .results.results_glm import Medpar1

        data = Medpar1()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.res1 = GLM(
                data.endog,
                data.exog,
                family=sm.families.InverseGaussian(link=sm.families.links.Identity()),
            ).fit()
        from .results.results_glm import InvGaussIdentity

        cls.res2 = InvGaussIdentity()

    def test_aic_R(self):
        _check_aic_r_profile_scale(self.res1, self.res2)


class TestGlmNegbinomial(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        """
        Test Negative Binomial family with log link
        """
        # Test Precision
        cls.decimal_resid = DECIMAL_1
        cls.decimal_params = DECIMAL_3
        cls.decimal_resids = DECIMAL_3
        cls.decimal_fittedvalues = DECIMAL_1

        from statsmodels.datasets.committee import load

        cls.data = load()
        cls.data.endog = np.require(cls.data.endog, requirements="W")
        cls.data.exog = np.require(cls.data.exog, requirements="W")
        cls.data.exog[:, 2] = np.log(cls.data.exog[:, 2])
        interaction = cls.data.exog[:, 2] * cls.data.exog[:, 1]
        cls.data.exog = np.column_stack((cls.data.exog, interaction))
        cls.data.exog = add_constant(cls.data.exog, prepend=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=DomainWarning)
            with pytest.warns(ValueWarning, match="Negative binomial dispersio"):
                fam = sm.families.NegativeBinomial()

        cls.res1 = GLM(cls.data.endog, cls.data.exog, family=fam).fit(scale="x2")
        from .results.results_glm import Committee

        res2 = Committee()
        res2.aic_R += 2  # They do not count a degree of freedom for the scale
        # the stored Anscombe residuals have another definition, see
        # test_negbin_resid_anscombe_committee
        res2.resids = res2.resids.copy()
        res2.resids[:, 3] = cls.res1.resid_anscombe_unscaled
        cls.res2 = res2
        cls.has_edispersion = True


class TestGlmPoissonOffset(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        from .results.results_glm import Cpunish_offset

        cls.decimal_params = DECIMAL_4
        cls.decimal_bse = DECIMAL_4
        cls.decimal_aic_R = 3
        data = cpunish.load()
        data.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        data.exog[:, 3] = np.log(data.exog[:, 3])
        data.exog = add_constant(data.exog, prepend=True)
        exposure = [100] * len(data.endog)
        cls.data = data
        cls.exposure = exposure
        cls.res1 = GLM(
            data.endog,
            data.exog,
            family=sm.families.Poisson(),
            exposure=exposure,
        ).fit()
        cls.res2 = Cpunish_offset()

    def test_missing(self):
        # make sure offset is dropped correctly
        endog = self.data.endog.copy()
        endog[[2, 4, 6, 8]] = np.nan
        mod = GLM(
            endog,
            self.data.exog,
            family=sm.families.Poisson(),
            exposure=self.exposure,
            missing="drop",
        )
        assert_equal(mod.exposure.shape[0], 13)

    def test_offset_exposure(self):
        # exposure=x and offset=log(x) should have the same effect
        rs = np.random.RandomState(382304)
        endog = rs.randint(0, 10, 100)
        exog = rs.normal(size=(100, 3))
        exposure = rs.uniform(1, 2, 100)
        offset = rs.uniform(1, 2, 100)
        mod1 = GLM(
            endog,
            exog,
            family=sm.families.Poisson(),
            offset=offset,
            exposure=exposure,
        ).fit()
        offset2 = offset + np.log(exposure)
        mod2 = GLM(endog, exog, family=sm.families.Poisson(), offset=offset2).fit()
        assert_almost_equal(mod1.params, mod2.params)
        assert_allclose(mod1.null, mod2.null, rtol=1e-10)

        # test recreating model
        mod1_ = mod1.model
        kwds = mod1_._get_init_kwds()
        assert_allclose(kwds["exposure"], exposure, rtol=1e-14)
        assert_allclose(kwds["offset"], mod1_.offset, rtol=1e-14)
        mod3 = mod1_.__class__(mod1_.endog, mod1_.exog, **kwds)
        assert_allclose(mod3.exposure, mod1_.exposure, rtol=1e-14)
        assert_allclose(mod3.offset, mod1_.offset, rtol=1e-14)

        # test fit_regularized exposure, see #4605
        resr1 = mod1.model.fit_regularized()
        resr2 = mod2.model.fit_regularized()
        assert_allclose(resr1.params, resr2.params, rtol=1e-10)

    def test_predict(self):
        rs = np.random.RandomState(382304)
        endog = rs.randint(0, 10, 100)
        exog = rs.normal(size=(100, 3))
        exposure = rs.uniform(1, 2, 100)
        mod1 = GLM(endog, exog, family=sm.families.Poisson(), exposure=exposure).fit()
        exog1 = rs.normal(size=(10, 3))
        exposure1 = rs.uniform(1, 2, 10)

        # Doubling exposure time should double expected response
        pred1 = mod1.predict(exog=exog1, exposure=exposure1)
        pred2 = mod1.predict(exog=exog1, exposure=2 * exposure1)
        assert_almost_equal(pred2, 2 * pred1)

        # Check exposure defaults
        pred3 = mod1.predict()
        pred4 = mod1.predict(exposure=exposure)
        pred5 = mod1.predict(exog=exog, exposure=exposure)
        assert_almost_equal(pred3, pred4)
        assert_almost_equal(pred4, pred5)

        # Check offset defaults
        offset = rs.uniform(1, 2, 100)
        mod2 = GLM(endog, exog, offset=offset, family=sm.families.Poisson()).fit()
        pred1 = mod2.predict()
        pred2 = mod2.predict(which="mean", offset=offset)
        pred3 = mod2.predict(exog=exog, which="mean", offset=offset)
        assert_almost_equal(pred1, pred2)
        assert_almost_equal(pred2, pred3)

        # Check that offset shifts the linear predictor
        mod3 = GLM(endog, exog, family=sm.families.Poisson()).fit()
        offset = rs.uniform(1, 2, 10)
        pred1 = mod3.predict(exog=exog1, offset=offset, which="linear")
        pred2 = mod3.predict(exog=exog1, offset=2 * offset, which="linear")
        assert_almost_equal(pred2, pred1 + offset)

        # Passing exposure as a pandas series should not effect output type
        assert isinstance(
            mod1.predict(exog=exog1, exposure=pd.Series(exposure1)), np.ndarray
        )


def test_perfect_pred(iris):
    y = iris[:, -1]
    X = iris[:, :-1]
    X = X[y != 2]
    y = y[y != 2]
    X = add_constant(X, prepend=True)
    glm = GLM(y, X, family=sm.families.Binomial())

    with pytest.warns(PerfectSeparationWarning):
        glm.fit()


def test_score_test_ols():
    # nicer example than Longley
    from statsmodels.regression.linear_model import OLS

    rs = np.random.RandomState(5)
    nobs = 100
    sige = 0.5
    x = rs.uniform(0, 1, size=(nobs, 5))
    x[:, 0] = 1
    beta = 1.0 / np.arange(1.0, x.shape[1] + 1)
    y = x.dot(beta) + sige * rs.randn(nobs)

    res_ols = OLS(y, x).fit()
    res_olsc = OLS(y, x[:, :-2]).fit()
    co = res_ols.compare_lm_test(res_olsc, demean=False)

    res_glm = GLM(y, x[:, :-2], family=sm.families.Gaussian()).fit()
    co2 = res_glm.model.score_test(res_glm.params, exog_extra=x[:, -2:])
    # difference in df_resid versus nobs in scale see #1786
    assert_allclose(co[0] * 97 / 100.0, co2[0], rtol=1e-13)


def test_score_test_model_needs_k_constraints():
    # Without exog_extra the number of constraints cannot be inferred
    rng = np.random.default_rng(995)
    x = add_constant(rng.uniform(size=(50, 2)))
    y = x @ [1.0, 0.5, -0.5] + 0.5 * rng.standard_normal(50)
    res = GLM(y, x).fit()
    with pytest.raises(ValueError, match="k_constraints"):
        res.model.score_test(res.params)


def test_attribute_writable_resettable():
    # Regression test for mutables and class constructors.
    data = sm.datasets.longley.load()
    endog, exog = data.endog, data.exog
    glm_model = sm.GLM(endog, exog)
    assert_equal(glm_model.family.link.power, 1.0)
    glm_model.family.link.power = 2.0
    assert_equal(glm_model.family.link.power, 2.0)
    glm_model2 = sm.GLM(endog, exog)
    assert_equal(glm_model2.family.link.power, 1.0)


class TestStartParams(CheckModelResultsMixin):
    @classmethod
    def setup_class(cls):
        """
        Test Gaussian family with canonical identity link
        """
        # Test Precisions
        cls.decimal_resids = DECIMAL_3
        cls.decimal_params = DECIMAL_2
        cls.decimal_bic = DECIMAL_0
        cls.decimal_bse = DECIMAL_3

        from statsmodels.datasets.longley import load

        cls.data = load()
        cls.data.exog = add_constant(cls.data.exog, prepend=False)
        params = sm.OLS(cls.data.endog, cls.data.exog).fit().params
        cls.res1 = GLM(
            cls.data.endog, cls.data.exog, family=sm.families.Gaussian()
        ).fit(start_params=params)
        from .results.results_glm import Longley

        cls.res2 = Longley()


def test_glm_start_params():
    # see 1604
    y2 = np.array("0 1 0 0 0 1".split(), int)
    wt = np.array([50, 1, 50, 1, 5, 10])
    y2 = np.repeat(y2, wt)
    x2 = np.repeat([0, 0, 0.001, 100, -1, -1], wt)
    mod = sm.GLM(y2, sm.add_constant(x2), family=sm.families.Binomial())
    res = mod.fit(start_params=[-4, -5])
    np.testing.assert_almost_equal(res.params, [-4.60305022, -5.29634545], 6)


def test_loglike_no_opt():
    # see 1728

    y = np.asarray([0, 1, 0, 0, 1, 1, 0, 1, 1, 1])
    x = np.arange(10, dtype=np.float64)

    def llf(params):
        lin_pred = params[0] + params[1] * x
        pr = 1 / (1 + np.exp(-lin_pred))
        return np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))

    for params in [0, 0], [0, 1], [0.5, 0.5]:
        mod = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial())
        res = mod.fit(start_params=params, maxiter=0)
        like = llf(params)
        assert_almost_equal(like, res.llf)


def test_formula_missing_exposure():
    # see 2083
    import statsmodels.formula.api as smf

    rs = np.random.RandomState(32839021)
    d = {
        "Foo": [1, 2, 10, 149],
        "Bar": [1, 2, 3, np.nan],
        "constant": [1] * 4,
        "exposure": rs.uniform(size=4),
        "x": [1, 3, 2, 1.5],
    }
    df = pd.DataFrame(d)

    family = sm.families.Gaussian(link=sm.families.links.Log())

    mod = smf.glm("Foo ~ Bar", data=df, exposure=df.exposure, family=family)
    assert_(type(mod.exposure) is np.ndarray, msg="Exposure is not ndarray")

    exposure = pd.Series(rs.uniform(size=5))
    df.loc[3, "Bar"] = 4  # nan not relevant for Valueerror for shape mismatch
    with pytest.raises(ValueError):
        smf.glm("Foo ~ Bar", data=df, exposure=exposure, family=family)
    with pytest.raises(ValueError):
        GLM(
            df.Foo,
            df[["constant", "Bar"]],
            exposure=exposure,
            family=family,
        )


@pytest.mark.matplotlib
def test_plots(close_figures):

    rs = np.random.RandomState(378)
    n = 200
    exog = rs.normal(size=(n, 2))
    lin_pred = exog[:, 0] + exog[:, 1] ** 2
    prob = 1 / (1 + np.exp(-lin_pred))
    endog = 1 * (rs.uniform(size=n) < prob)

    model = sm.GLM(endog, exog, family=sm.families.Binomial())
    result = model.fit()

    import pandas as pd

    from statsmodels.graphics.regressionplots import add_lowess

    # array interface
    for j in 0, 1:
        fig = result.plot_added_variable(j)
        add_lowess(fig.axes[0], frac=0.5)
        fig = result.plot_partial_residuals(j)
        add_lowess(fig.axes[0], frac=0.5)
        fig = result.plot_ceres_residuals(j)
        add_lowess(fig.axes[0], frac=0.5)

    # formula interface
    data = pd.DataFrame({"y": endog, "x1": exog[:, 0], "x2": exog[:, 1]})
    model = sm.GLM.from_formula("y ~ x1 + x2", data, family=sm.families.Binomial())
    result = model.fit()
    for j in 0, 1:
        xname = ["x1", "x2"][j]
        fig = result.plot_added_variable(xname)
        add_lowess(fig.axes[0], frac=0.5)
        fig = result.plot_partial_residuals(xname)
        add_lowess(fig.axes[0], frac=0.5)
        fig = result.plot_ceres_residuals(xname)
        add_lowess(fig.axes[0], frac=0.5)


def gen_endog(lin_pred, family_class, link, binom_version=0):

    rs = np.random.RandomState(872)

    fam = sm.families

    mu = link().inverse(lin_pred)

    if family_class == fam.Binomial:
        if binom_version == 0:
            endog = 1 * (rs.uniform(size=len(lin_pred)) < mu)
        else:
            endog = np.empty((len(lin_pred), 2))
            n = 10
            endog[:, 0] = (rs.uniform(size=(len(lin_pred), n)) < mu[:, None]).sum(1)
            endog[:, 1] = n - endog[:, 0]
    elif family_class == fam.Poisson:
        endog = rs.poisson(mu)
    elif family_class == fam.Gamma:
        endog = rs.gamma(2, mu)
    elif family_class == fam.Gaussian:
        endog = mu + 2 * rs.normal(size=len(lin_pred))
    elif family_class == fam.NegativeBinomial:
        from scipy.stats.distributions import nbinom

        endog = nbinom.rvs(mu, 0.5, random_state=rs)
    elif family_class == fam.InverseGaussian:
        from scipy.stats.distributions import invgauss

        endog = invgauss.rvs(mu, scale=20, random_state=rs)
    else:
        raise ValueError

    return endog


@pytest.mark.smoke
def test_summary():
    rs = np.random.RandomState(4323)

    n = 100
    exog = rs.normal(size=(n, 2))
    exog[:, 0] = 1
    endog = rs.normal(size=n)

    for method in ["irls", "cg"]:
        fa = sm.families.Gaussian()
        model = sm.GLM(endog, exog, family=fa)
        rslt = model.fit(method=method)
        rslt.summary()


def test_summary_title():
    rng = np.random.default_rng(3293)
    exog = add_constant(rng.standard_normal(40))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(40)
    res = GLM(endog, exog).fit()
    title = res.summary().tables[0].title
    assert title == "Generalized Linear Model Regression Results"
    assert res.summary(title="Gaussian GLM").tables[0].title == "Gaussian GLM"


def _offset_exposure_data():
    rng = np.random.default_rng(2002)
    exog = add_constant(rng.standard_normal(60))
    log_area = pd.Series(rng.uniform(0, 1, size=60), name="log_area")
    n_years = pd.Series(rng.uniform(1, 5, size=60), name="n_years")
    endog = rng.poisson(n_years * np.exp(log_area + exog @ [0.2, 0.3]))
    return endog, exog, log_area, n_years


@pytest.mark.parametrize("method", ["summary", "summary2"])
@pytest.mark.parametrize("use_offset", [True, False])
@pytest.mark.parametrize("use_exposure", [True, False])
def test_summary_names_offset_exposure(method, use_offset, use_exposure):
    # GH 2002
    endog, exog, log_area, n_years = _offset_exposure_data()
    res = GLM(
        endog,
        exog,
        family=sm.families.Poisson(),
        offset=log_area if use_offset else None,
        exposure=n_years if use_exposure else None,
    ).fit()
    text = str(getattr(res, method)())
    assert ("log_area" in text) is use_offset
    assert ("offset" in text.lower()) is use_offset
    assert ("n_years" in text) is use_exposure
    assert ("exposure" in text.lower()) is use_exposure


@pytest.mark.parametrize("method", ["summary", "summary2"])
def test_summary_offset_exposure_without_name(method):
    # GH 2002, arrays have no name, and the names are None in models that
    # were pickled by statsmodels 0.14
    endog, exog, log_area, n_years = _offset_exposure_data()
    res = GLM(
        endog,
        exog,
        family=sm.families.Poisson(),
        offset=log_area.to_numpy(),
        exposure=n_years.to_numpy(),
    ).fit()
    text = str(getattr(res, method)())
    assert "offset" in text.lower()
    assert "exposure" in text.lower()

    res.model._offset_name = res.model._exposure_name = None
    text_none = str(getattr(res, method)())
    assert "offset" in text_none.lower()
    assert "exposure" in text_none.lower()
    assert "None" not in text_none


@pytest.mark.parametrize("method", ["summary", "summary2"])
@pytest.mark.parametrize("use_offset", [True, False])
def test_summary_offset_with_constraints(method, use_offset):
    # GH 2002, fit_constrained uses an offset internally, which is not one
    # that the user gave
    endog, exog, log_area, _ = _offset_exposure_data()
    res = GLM(
        endog,
        exog,
        family=sm.families.Poisson(),
        offset=log_area if use_offset else None,
    ).fit_constrained("x1 = 0.3")
    # summary2 wraps the notes at the bottom to the width of the table
    text = " ".join(str(getattr(res, method)()).split())
    assert "linear equality constraints" in text
    assert ("log_area" in text) is use_offset
    assert ("offset" in text.lower()) is use_offset


@pytest.mark.parametrize("method", ["summary", "summary2"])
@pytest.mark.parametrize("name, shown", [(None, "offset"), (0, "0")])
def test_summary_offset_series_name(method, name, shown):
    # GH 2002, a Series can have no name or one that is not a str
    endog, exog, log_area, _ = _offset_exposure_data()
    res = GLM(
        endog, exog, family=sm.families.Poisson(), offset=log_area.rename(name)
    ).fit()
    text = str(getattr(res, method)())
    assert re.search(rf"Offset:\s+{shown}\s", text)


@pytest.mark.parametrize("method", ["summary", "summary2"])
def test_summary_offset_latex_escaped(method):
    # GH 2002, an unescaped underscore is an error in LaTeX
    endog, exog, log_area, _ = _offset_exposure_data()
    res = GLM(
        endog, exog, family=sm.families.Poisson(), offset=log_area
    ).fit()
    latex = getattr(res, method)().as_latex()
    assert "log\\_area" in latex
    assert "log_area" not in latex


def check_score_hessian(results):
    # compare models core and hessian with numerical derivatives

    params = results.params
    # avoid checking score at MLE, score close to zero
    sc = results.model.score(params * 0.98, scale=1)
    # cs currently (0.9) does not work for all families

    def llfunc(x):
        return results.model.loglike(x, scale=1)

    sc2 = approx_fprime(params * 0.98, llfunc)
    assert_allclose(sc, sc2, rtol=1e-4, atol=1e-4)

    hess = results.model.hessian(params, scale=1)
    hess2 = approx_hess(params, llfunc)
    assert_allclose(hess, hess2, rtol=1e-4)

    def scfunc(x):
        return results.model.score(x, scale=1)

    hess3 = approx_fprime(params, scfunc)
    assert_allclose(hess, hess3, rtol=1e-4)


VALID_COMBINATIONS = [
    (
        sm.families.Binomial,
        [
            sm.families.links.Logit,
            sm.families.links.Probit,
            sm.families.links.CLogLog,
            sm.families.links.Log,
            sm.families.links.Cauchy,
        ],
    ),
    (
        sm.families.Poisson,
        [sm.families.links.Log, sm.families.links.Identity, sm.families.links.Sqrt],
    ),
    (
        sm.families.Gamma,
        [
            sm.families.links.Log,
            sm.families.links.Identity,
            sm.families.links.InversePower,
        ],
    ),
    (
        sm.families.Gaussian,
        [
            sm.families.links.Identity,
            sm.families.links.Log,
            sm.families.links.InversePower,
        ],
    ),
    (
        sm.families.InverseGaussian,
        [
            sm.families.links.Log,
            sm.families.links.Identity,
            sm.families.links.InversePower,
            sm.families.links.InverseSquared,
        ],
    ),
    (
        sm.families.NegativeBinomial,
        [
            sm.families.links.Log,
            sm.families.links.InversePower,
            sm.families.links.InverseSquared,
            sm.families.links.Identity,
        ],
    ),
]
FAMILIES_AND_LINKS = []
for family_class, family_links in VALID_COMBINATIONS:
    FAMILIES_AND_LINKS += [(family_class, link) for link in family_links]
FAMILIES_AND_LINKS_IDS = [
    f"{v[0].__name__}-{v[1].__name__}" for v in FAMILIES_AND_LINKS
]


@pytest.mark.parametrize(
    "family_and_link", FAMILIES_AND_LINKS, ids=FAMILIES_AND_LINKS_IDS
)
@pytest.mark.parametrize("binom_version", [0, 1])
def test_gradient_irls(family_and_link, binom_version):
    # Compare the results when using gradient optimization and IRLS.

    # TODO: Find working examples for inverse_squared link

    rs = np.random.RandomState(87342)

    fam = sm.families
    lnk = sm.families.links
    n = 100
    p = 3
    exog = rs.normal(size=(n, p))
    exog[:, 0] = 1

    skip_one = False
    family_class, link = family_and_link

    if family_class != fam.Binomial and binom_version == 1:
        return

    if (family_class, link) == (fam.Poisson, lnk.Identity):
        lin_pred = 20 + exog.sum(1)
    elif (family_class, link) == (fam.Binomial, lnk.Log):
        lin_pred = -1 + exog.sum(1) / 8
    elif (family_class, link) == (fam.Poisson, lnk.Sqrt):
        lin_pred = 2 + exog.sum(1)
    elif (family_class, link) == (fam.InverseGaussian, lnk.Log):
        # skip_zero = True
        lin_pred = -1 + exog.sum(1)
    elif (family_class, link) == (
        fam.InverseGaussian,
        lnk.Identity,
    ):
        skip_one = True
        lin_pred = 20 + 5 * exog.sum(1)
        lin_pred = np.clip(lin_pred, 1e-4, np.inf)
    elif family_class is fam.InverseGaussian and link is lnk.InverseSquared:
        return  # skip due to non-convergence
    elif family_class is fam.Binomial and link is lnk.Cauchy:
        # Convergence issues or missing linpred.
        # The original version hid issues with this test
        return
    elif family_class is fam.Gaussian and link is lnk.InversePower:
        # Convergence issues or missing linpred.
        # The original version hid issues with this test
        return
    elif (family_class, link) == (
        fam.InverseGaussian,
        lnk.InversePower,
    ):
        lin_pred = 1 + exog.sum(1) / 5
    elif (family_class, link) == (
        fam.NegativeBinomial,
        lnk.Identity,
    ):
        lin_pred = 20 + 5 * exog.sum(1)
        lin_pred = np.clip(lin_pred, 1e-4, np.inf)
    elif (family_class, link) == (
        fam.NegativeBinomial,
        lnk.InverseSquared,
    ):
        return  # skip due to non-convergence
    elif (family_class, link) == (
        fam.NegativeBinomial,
        lnk.InversePower,
    ):
        lin_pred = 1 + exog.sum(1) / 5
    # fam.Gamma fails with Identity link, because endog < 0
    else:
        lin_pred = rs.uniform(size=exog.shape[0])

    endog = gen_endog(lin_pred, family_class, link, binom_version)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_irls = sm.GLM(endog, exog, family=family_class(link=link()))
    rslt_irls = mod_irls.fit(method="IRLS")

    if (family_class, link) not in [
        (fam.Poisson, lnk.Sqrt),
        (fam.Gamma, lnk.InversePower),
        (fam.InverseGaussian, lnk.Identity),
    ]:
        check_score_hessian(rslt_irls)

    # Try with and without starting values.
    for max_start_irls, start_params in (
        (0, rslt_irls.params),
        (3, None),
    ):
        # TODO: skip convergence failures for now
        if max_start_irls > 0 and skip_one:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod_gradient = sm.GLM(endog, exog, family=family_class(link=link()))
        rslt_gradient = mod_gradient.fit(
            max_start_irls=max_start_irls,
            start_params=start_params,
            method="newton",
            maxiter=300,
        )

        assert_allclose(
            rslt_gradient.params,
            rslt_irls.params,
            rtol=1e-6,
            atol=5e-5,
        )

        assert_allclose(rslt_gradient.llf, rslt_irls.llf, rtol=1e-6, atol=1e-6)

        assert_allclose(
            rslt_gradient.scale,
            rslt_irls.scale,
            rtol=1e-6,
            atol=1e-6,
        )

        # Get the standard errors using expected information.
        # gradient_bse = rslt_gradient.bse
        ehess = mod_gradient.hessian(rslt_gradient.params, observed=False)
        gradient_bse = np.sqrt(-np.diag(np.linalg.inv(ehess)))
        assert_allclose(gradient_bse, rslt_irls.bse, rtol=1e-6, atol=5e-5)
        # rslt_irls.bse corresponds to observed=True
        assert_allclose(rslt_gradient.bse, rslt_irls.bse, rtol=0.2, atol=5e-5)

        rslt_gradient_eim = mod_gradient.fit(
            max_start_irls=0,
            cov_type="eim",
            start_params=rslt_gradient.params,
            method="newton",
            maxiter=300,
        )
        assert_allclose(rslt_gradient_eim.bse, rslt_irls.bse, rtol=5e-5, atol=0)


VALID_COMBINATIONS = [
    (
        sm.families.Binomial,
        [
            sm.families.links.Logit,
            sm.families.links.Probit,
            sm.families.links.CLogLog,
            sm.families.links.Log,
            sm.families.links.Cauchy,
        ],
    ),
    (
        sm.families.Poisson,
        [sm.families.links.Log, sm.families.links.Identity, sm.families.links.Sqrt],
    ),
    (
        sm.families.Gamma,
        [
            sm.families.links.Log,
            sm.families.links.Identity,
            sm.families.links.InversePower,
        ],
    ),
    (
        sm.families.Gaussian,
        [
            sm.families.links.Identity,
            sm.families.links.Log,
            sm.families.links.InversePower,
        ],
    ),
    (
        sm.families.InverseGaussian,
        [
            sm.families.links.Log,
            sm.families.links.Identity,
            sm.families.links.InversePower,
            sm.families.links.InverseSquared,
        ],
    ),
    (
        sm.families.NegativeBinomial,
        [
            sm.families.links.Log,
            sm.families.links.InversePower,
            sm.families.links.InverseSquared,
            sm.families.links.Identity,
        ],
    ),
]
FAMILIES_AND_LINKS = []
for family_class, family_links in VALID_COMBINATIONS:
    FAMILIES_AND_LINKS += [(family_class, link) for link in family_links]
FAMILIES_AND_LINKS_IDS = [
    f"{v[0].__name__}-{v[1].__name__}" for v in FAMILIES_AND_LINKS
]


@pytest.mark.parametrize(
    "family_and_link", FAMILIES_AND_LINKS, ids=FAMILIES_AND_LINKS_IDS
)
@pytest.mark.parametrize("binom_version", [0, 1])
def test_gradient_irls_eim(family_and_link, binom_version):
    # Compare the results when using eime gradient optimization and IRLS.

    # TODO: Find working examples for inverse_squared link

    rs = np.random.RandomState(87342)

    fam = sm.families
    lnk = sm.families.links

    n = 100
    p = 3
    exog = rs.normal(size=(n, p))
    exog[:, 0] = 1

    skip_one = False
    family_class, link = family_and_link

    if family_class != fam.Binomial and binom_version == 1:
        return

    if (family_class, link) == (fam.Poisson, lnk.Identity):
        lin_pred = 20 + exog.sum(1)
    elif (family_class, link) == (fam.Binomial, lnk.Log):
        lin_pred = -1 + exog.sum(1) / 8
    elif (family_class, link) == (fam.Poisson, lnk.Sqrt):
        lin_pred = 2 + exog.sum(1)
    elif (family_class, link) == (fam.InverseGaussian, lnk.Log):
        # skip_zero = True
        lin_pred = -1 + exog.sum(1)
    elif (family_class, link) == (
        fam.InverseGaussian,
        lnk.Identity,
    ):
        lin_pred = 20 + 5 * exog.sum(1)
        lin_pred = np.clip(lin_pred, 1e-4, np.inf)
    elif (family_class, link) == (
        fam.InverseGaussian,
        lnk.InverseSquared,
    ):
        return  # skip due to non-convergence
    elif (family_class, link) == (
        fam.InverseGaussian,
        lnk.InversePower,
    ):
        lin_pred = 1 + exog.sum(1) / 5
    elif (family_class, link) == (
        fam.NegativeBinomial,
        lnk.Identity,
    ):
        lin_pred = 20 + 5 * exog.sum(1)
        lin_pred = np.clip(lin_pred, 1e-4, np.inf)
    elif (family_class, link) == (
        fam.NegativeBinomial,
        lnk.InverseSquared,
    ):
        return  # skip due to non-convergence
    elif (family_class, link) == (
        fam.NegativeBinomial,
        lnk.InversePower,
    ):
        lin_pred = 1 + exog.sum(1) / 5

    elif (family_class, link) == (fam.Gaussian, lnk.InversePower):
        # skip since problems with convergence
        return
    else:
        lin_pred = rs.uniform(size=exog.shape[0])

    endog = gen_endog(lin_pred, family_class, link, binom_version)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_irls = sm.GLM(endog, exog, family=family_class(link=link()))
    rslt_irls = mod_irls.fit(method="IRLS")

    # Try with and without starting values.
    for max_start_irls, start_params in (
        (0, rslt_irls.params),
        (3, None),
    ):
        # TODO: skip convergence failures for now
        if max_start_irls > 0 and skip_one:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod_gradient = sm.GLM(endog, exog, family=family_class(link=link()))
        if isinstance(mod_gradient.family, fam.InverseGaussian):
            max_start_irls = 25
        rslt_gradient = mod_gradient.fit(
            max_start_irls=max_start_irls,
            start_params=start_params,
            method="newton",
            optim_hessian="eim",
        )

        assert_allclose(
            rslt_gradient.params,
            rslt_irls.params,
            rtol=1e-6,
            atol=5e-5,
        )

        assert_allclose(rslt_gradient.llf, rslt_irls.llf, rtol=1e-6, atol=1e-6)

        assert_allclose(
            rslt_gradient.scale,
            rslt_irls.scale,
            rtol=1e-6,
            atol=1e-6,
        )

        # Get the standard errors using expected information.
        ehess = mod_gradient.hessian(rslt_gradient.params, observed=False)
        gradient_bse = np.sqrt(-np.diag(np.linalg.inv(ehess)))

        assert_allclose(gradient_bse, rslt_irls.bse, rtol=1e-6, atol=5e-5)


def test_glm_irls_method():
    nobs, k_vars = 50, 4
    rs = np.random.RandomState(987126)
    x = rs.randn(nobs, k_vars - 1)
    exog = add_constant(x, has_constant="add")
    y = exog.sum(1) + rs.randn(nobs)

    mod = GLM(y, exog)
    res1 = mod.fit()
    res2 = mod.fit(wls_method="pinv", attach_wls=True)
    res3 = mod.fit(wls_method="qr", attach_wls=True)
    # fit_gradient does not attach mle_settings
    res_g1 = mod.fit(start_params=res1.params, method="bfgs")

    for r in [res1, res2, res3]:
        assert_equal(r.mle_settings["optimizer"], "IRLS")
        assert_equal(r.method, "IRLS")

    assert_equal(res1.mle_settings["wls_method"], "lstsq")
    assert_equal(res2.mle_settings["wls_method"], "pinv")
    assert_equal(res3.mle_settings["wls_method"], "qr")

    assert res2.results_wls.model.pinv_wexog is not None

    # fit_gradient currently does not attach mle_settings
    assert_equal(res_g1.method, "bfgs")


def test_gradient_fit_full_output_false():
    # full_output=False of the optimizer is deprecated and does not change the
    # estimate. The covariance is the inverse of the negative Hessian of the
    # log-likelihood at the estimated scale, here of a non-canonical link.
    rng = np.random.default_rng(1720)
    exog = add_constant(rng.standard_normal((60, 2)))
    endog = rng.gamma(2.0, np.exp(exog @ [0.5, 0.3, -0.2]) / 2.0)
    mod = GLM(endog, exog, family=sm.families.Gamma(sm.families.links.Log()))
    res_irls = mod.fit()
    with pytest.warns(FutureWarning, match="full_output=False is deprecated"):
        res = mod.fit(method="bfgs", full_output=False)
    # BFGS stops at a gradient norm of 1e-5, far less precise than IRLS
    assert_allclose(res.params, res_irls.params, rtol=1e-4)
    hess = approx_hess(res.params, lambda p: mod.loglike(p, scale=res.scale))
    # the numerical Hessian is accurate to about 1e-7 here
    assert_allclose(res.cov_params(), np.linalg.inv(-hess), rtol=1e-4)


@pytest.mark.parametrize("method", ["newton", "bfgs", "lbfgs", "nm"])
def test_gradient_fit_converged(method):
    # the results of the gradient methods had no converged attribute, and
    # the deprecated full_output=False dropped mle_retvals
    rng = np.random.default_rng(1721)
    exog = add_constant(rng.standard_normal((80, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2]))
    mod = GLM(endog, exog, family=sm.families.Poisson())
    res_irls = mod.fit()
    res = mod.fit(method=method)
    assert res.converged
    # the optimizers stop at a gradient norm of about 1e-5 (nm: a simplex
    # of size 1e-4), far less precise than IRLS
    assert_allclose(res.params, res_irls.params, rtol=1e-3)

    with pytest.warns(FutureWarning, match="full_output=False is deprecated"):
        res_fo = mod.fit(method=method, full_output=False)
    assert res_fo.converged
    assert sorted(res_fo.mle_retvals) == sorted(res.mle_retvals)
    assert_allclose(res_fo.params, res.params, rtol=1e-12)
    assert_equal(res_fo.fit_history["iteration"], res.fit_history["iteration"])

    # one iteration from zeros is far from the estimates
    with pytest.warns(ConvergenceWarning):
        res1 = mod.fit(method=method, maxiter=1, max_start_irls=0)
    assert not res1.converged
    assert np.max(np.abs(res1.params - res_irls.params)) > 0.1


def _poisson_log_model():
    rng = np.random.default_rng(1721)
    exog = add_constant(rng.standard_normal((80, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2]))
    return GLM(endog, exog, family=sm.families.Poisson())


def test_irls_not_converged_warns():
    # IRLS that stopped at maxiter set converged to False without a warning
    mod = _poisson_log_model()
    match = "IRLS did not converge in maxiter=2 "
    with pytest.warns(ConvergenceWarning, match=match) as record:
        res = mod.fit(maxiter=2)
    assert not res.converged
    assert record[0].filename == __file__

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res_off = mod.fit(maxiter=2, warn_convergence=False)
        # maxiter=0 only evaluates the results at start_params
        res0 = mod.fit(maxiter=0, start_params=res.params)
        assert mod.fit().converged
    assert not res_off.converged
    assert not res0.converged
    assert_allclose(res_off.params, res.params, rtol=1e-12)
    assert_allclose(res0.params, res.params, rtol=1e-12)


def test_irls_diverging_fit_warns():
    # log-binomial regression whose estimates keep growing for 100 iterations
    endog = np.array([0, 1, 0, 0, 1, 1, 1, 1, 0, 1.0])
    exog = add_constant(np.arange(10.0))
    family = sm.families.Binomial(link=sm.families.links.Log())
    with pytest.warns(DomainWarning):
        mod = GLM(endog, exog, family=family)
    match = "IRLS did not converge in maxiter=100 "
    with pytest.warns(ConvergenceWarning, match=match):
        res = mod.fit()
    assert not res.converged


@pytest.mark.parametrize("method", ["bfgs", "newton"])
def test_start_irls_does_not_warn(method):
    # the IRLS iterations for the starting values of the optimizer do not
    # converge, which is not a failure of the fit
    mod = _poisson_log_model()
    with pytest.warns(ConvergenceWarning, match="IRLS did not converge"):
        mod.fit(maxiter=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        assert mod.fit(method=method, disp=False).converged
        assert mod.fit(method=method, disp=False, warn_convergence=True).converged


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize("model_class", [sm.GEE, QIF])
def test_start_params_glm_does_not_warn(model_class):
    # GEE and QIF start at a GLM fit, which need not converge
    endog = np.array([0, 0, 0, 0, 1, 2, 0, 2, 8, 7.0])
    exog = add_constant(np.arange(10.0))
    groups = np.repeat(np.arange(5), 2)
    family = sm.families.Poisson(link=sm.families.links.Identity())
    with pytest.warns(ConvergenceWarning, match="IRLS did not converge"):
        GLM(endog, exog, family=family).fit()
    mod = model_class(endog, exog, groups=groups, family=family)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mod.fit()
    assert not [w for w in record if "IRLS" in str(w.message)]


class CheckWtdDuplicationMixin:
    decimal_params = DECIMAL_4

    @classmethod
    def setup_class(cls):
        cls.data = cpunish.load()
        cls.data.endog = np.asarray(cls.data.endog)
        cls.data.exog = np.asarray(cls.data.exog)
        cls.endog = cls.data.endog
        cls.exog = cls.data.exog
        rs = np.random.RandomState(1234)
        cls.weight = rs.randint(5, 100, len(cls.endog))
        cls.endog_big = np.repeat(cls.endog, cls.weight)
        cls.exog_big = np.repeat(cls.exog, cls.weight, axis=0)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-6, rtol=1e-6)

    decimal_bse = DECIMAL_4

    def test_standard_errors(self):
        assert_allclose(self.res1.bse, self.res2.bse, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        "name",
        [
            "resid_pearson",
            "resid_deviance",
            "resid_working",
            "resid_anscombe",
            "resid_response",
        ],
    )
    def test_residuals(self, name):
        # residuals do not include freq_weights, so repeat them
        resid1 = np.repeat(np.asarray(getattr(self.res1, name)), self.weight)
        resid2 = np.asarray(getattr(self.res2, name))
        # atol: residuals close to zero, limited by the precision of params
        assert_allclose(resid1, resid2, rtol=2e-6, atol=2e-6)

    def test_aic(self):
        # R includes the estimation of the scale as a lost dof
        # Does not with Gamma though
        assert_allclose(self.res1.aic, self.res2.aic, atol=1e-6, rtol=1e-6)

    def test_deviance(self):
        assert_allclose(self.res1.deviance, self.res2.deviance, atol=1e-6, rtol=1e-6)

    def test_scale(self):
        assert_allclose(self.res1.scale, self.res2.scale, atol=1e-6, rtol=1e-6)

    def test_loglike(self):
        # Stata uses the below llf for these families
        # We differ with R for them
        assert_allclose(self.res1.llf, self.res2.llf, 1e-6)

    decimal_null_deviance = DECIMAL_4

    def test_null_deviance(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DomainWarning)

            assert_allclose(
                self.res1.null_deviance,
                self.res2.null_deviance,
                atol=1e-6,
                rtol=1e-6,
            )

    decimal_bic = DECIMAL_4

    def test_bic(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert_allclose(self.res1.bic, self.res2.bic, atol=1e-6, rtol=1e-6)

    decimal_fittedvalues = DECIMAL_4

    def test_fittedvalues(self):
        res2_fitted = self.res2.predict(self.res1.model.exog)
        assert_allclose(self.res1.fittedvalues, res2_fitted, atol=1e-5, rtol=1e-5)

    decimal_tpvalues = DECIMAL_4

    def test_tpvalues(self):
        # test comparing tvalues and pvalues with normal implementation
        # make sure they use normal distribution (inherited in results class)
        assert_allclose(self.res1.tvalues, self.res2.tvalues, atol=1e-6, rtol=2e-4)
        assert_allclose(self.res1.pvalues, self.res2.pvalues, atol=1e-6, rtol=1e-6)
        assert_allclose(
            self.res1.conf_int(), self.res2.conf_int(), atol=1e-6, rtol=1e-6
        )


class TestWtdGlmPoisson(CheckWtdDuplicationMixin):

    @classmethod
    def setup_class(cls):
        """
        Tests Poisson family with canonical log link.
        """
        super().setup_class()
        cls.endog = np.asarray(cls.endog)
        cls.exog = np.asarray(cls.exog)

        cls.res1 = GLM(
            cls.endog,
            cls.exog,
            freq_weights=cls.weight,
            family=sm.families.Poisson(),
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=sm.families.Poisson()).fit()


class TestWtdGlmPoissonNewton(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Poisson family with canonical log link.
        """
        super().setup_class()

        start_params = np.array(
            [
                1.82794424e-04,
                -4.76785037e-02,
                -9.48249717e-02,
                -2.92293226e-04,
                2.63728909e00,
                -2.05934384e01,
            ]
        )

        fit_kwds = dict(method="newton")
        cls.res1 = GLM(
            cls.endog,
            cls.exog,
            freq_weights=cls.weight,
            family=sm.families.Poisson(),
        ).fit(**fit_kwds)
        fit_kwds = dict(method="newton", start_params=start_params)
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=sm.families.Poisson()).fit(
            **fit_kwds
        )


class TestWtdGlmPoissonHC0(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Poisson family with canonical log link.
        """
        super().setup_class()

        start_params = np.array(
            [
                1.82794424e-04,
                -4.76785037e-02,
                -9.48249717e-02,
                -2.92293226e-04,
                2.63728909e00,
                -2.05934384e01,
            ]
        )

        fit_kwds = dict(cov_type="HC0")
        cls.res1 = GLM(
            cls.endog,
            cls.exog,
            freq_weights=cls.weight,
            family=sm.families.Poisson(),
        ).fit(**fit_kwds)
        fit_kwds = dict(cov_type="HC0", start_params=start_params)
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=sm.families.Poisson()).fit(
            **fit_kwds
        )


class TestWtdGlmPoissonClu(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Poisson family with canonical log link.
        """
        super().setup_class()

        start_params = np.array(
            [
                1.82794424e-04,
                -4.76785037e-02,
                -9.48249717e-02,
                -2.92293226e-04,
                2.63728909e00,
                -2.05934384e01,
            ]
        )

        gid = np.arange(1, len(cls.endog) + 1) // 2
        fit_kwds = dict(
            cov_type="cluster",
            cov_kwds={"groups": gid, "use_correction": False},
        )

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.res1 = GLM(
                cls.endog,
                cls.exog,
                freq_weights=cls.weight,
                family=sm.families.Poisson(),
            ).fit(**fit_kwds)
            gidr = np.repeat(gid, cls.weight)
            fit_kwds = dict(
                cov_type="cluster",
                cov_kwds={"groups": gidr, "use_correction": False},
            )
            cls.res2 = GLM(
                cls.endog_big, cls.exog_big, family=sm.families.Poisson()
            ).fit(start_params=start_params, **fit_kwds)


class TestWtdGlmBinomial(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Binomial family with canonical logit link.
        """
        super().setup_class()
        cls.endog = cls.endog / 100
        cls.endog_big = cls.endog_big / 100
        cls.res1 = GLM(
            cls.endog,
            cls.exog,
            freq_weights=cls.weight,
            family=sm.families.Binomial(),
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=sm.families.Binomial()).fit()


class TestWtdGlmNegativeBinomial(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Negative Binomial family with canonical link
        g(p) = log(p/(p + 1/alpha))
        """
        super().setup_class()
        alpha = 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=DomainWarning)
            family_link = sm.families.NegativeBinomial(
                link=sm.families.links.NegativeBinomial(alpha=alpha),
                alpha=alpha,
            )
            cls.res1 = GLM(
                cls.endog,
                cls.exog,
                freq_weights=cls.weight,
                family=family_link,
            ).fit()
            cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


class TestWtdGlmGamma(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Gamma family with log link.
        """
        super().setup_class()
        family_link = sm.families.Gamma(sm.families.links.Log())
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


class TestWtdGlmGaussian(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Gaussian family with log link.
        """
        super().setup_class()
        family_link = sm.families.Gaussian(sm.families.links.Log())
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


class TestWtdGlmInverseGaussian(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests InverseGaussian family with log link.
        """
        super().setup_class()
        family_link = sm.families.InverseGaussian(sm.families.links.Log())
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


class TestWtdGlmGammaNewton(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Gamma family with log link.
        """
        super().setup_class()
        family_link = sm.families.Gamma(sm.families.links.Log())
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit(method="newton")
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit(
            method="newton"
        )

    def test_init_kwargs(self):
        family_link = sm.families.Gamma(sm.families.links.Log())

        with pytest.warns(ValueWarning, match="unknown kwargs"):
            GLM(
                self.endog,
                self.exog,
                family=family_link,
                weights=self.weight,  # incorrect keyword
            )


class TestWtdGlmGammaScale_X2(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Gamma family with log link.
        """
        super().setup_class()
        family_link = sm.families.Gamma(sm.families.links.Log())
        cls.res1 = GLM(
            cls.endog,
            cls.exog,
            freq_weights=cls.weight,
            family=family_link,
        ).fit(scale="X2")
        cls.res2 = GLM(
            cls.endog_big,
            cls.exog_big,
            family=family_link,
        ).fit(scale="X2")


class TestWtdGlmGammaScale_dev(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Gamma family with log link.
        """
        super().setup_class()
        family_link = sm.families.Gamma(sm.families.links.Log())
        cls.res1 = GLM(
            cls.endog,
            cls.exog,
            freq_weights=cls.weight,
            family=family_link,
        ).fit(scale="dev")
        cls.res2 = GLM(
            cls.endog_big,
            cls.exog_big,
            family=family_link,
        ).fit(scale="dev")

    def test_missing(self):
        endog = self.data.endog.copy()
        exog = self.data.exog.copy()
        exog[0, 0] = np.nan
        endog[[2, 4, 6, 8]] = np.nan
        freq_weights = self.weight
        mod_misisng = GLM(
            endog,
            exog,
            family=self.res1.model.family,
            freq_weights=freq_weights,
            missing="drop",
        )
        assert_equal(mod_misisng.freq_weights.shape[0], mod_misisng.endog.shape[0])
        assert_equal(mod_misisng.freq_weights.shape[0], mod_misisng.exog.shape[0])
        keep_idx = np.array([1, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16])
        assert_equal(mod_misisng.freq_weights, self.weight[keep_idx])


class TestWtdTweedieLog(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Tweedie family with log link and var_power=1.
        """
        super().setup_class()
        family_link = sm.families.Tweedie(link=sm.families.links.Log(), var_power=1)
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


class TestWtdTweediePower2(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Tweedie family with Power(1) link and var_power=2.
        """
        cls.data = cpunish.load_pandas()
        cls.endog = cls.data.endog
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        rs = np.random.RandomState(1234)
        cls.weight = rs.randint(5, 100, len(cls.endog))
        cls.endog_big = np.repeat(cls.endog.values, cls.weight)
        cls.exog_big = np.repeat(cls.exog.values, cls.weight, axis=0)
        link = sm.families.links.Power()
        family_link = sm.families.Tweedie(link=link, var_power=2)
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


class TestWtdTweediePower15(CheckWtdDuplicationMixin):
    @classmethod
    def setup_class(cls):
        """
        Tests Tweedie family with Power(0.5) link and var_power=1.5.
        """
        super().setup_class()
        family_link = sm.families.Tweedie(
            link=sm.families.links.Power(0.5), var_power=1.5
        )
        cls.res1 = GLM(
            cls.endog, cls.exog, freq_weights=cls.weight, family=family_link
        ).fit()
        cls.res2 = GLM(cls.endog_big, cls.exog_big, family=family_link).fit()


def test_wtd_formula_with_missing():
    import pandas as pd

    data = cpunish.load()
    data.endog = np.require(data.endog, requirements="W")
    data.exog = np.require(data.exog, requirements="W")
    data.exog[0, 0] = np.nan
    data.endog[[2, 4, 6, 8]] = np.nan
    data.pandas = pd.DataFrame(data.exog, columns=data.exog_name)
    data.pandas["EXECUTIONS"] = data.endog
    weights = np.arange(1, len(data.endog) + 1)
    formula = """EXECUTIONS ~ INCOME + PERPOVERTY + PERBLACK + VC100k96 +
                 SOUTH + DEGREE"""
    mod_misisng = GLM.from_formula(formula, data=data.pandas, freq_weights=weights)
    assert_equal(mod_misisng.freq_weights.shape[0], mod_misisng.endog.shape[0])
    assert_equal(mod_misisng.freq_weights.shape[0], mod_misisng.exog.shape[0])
    assert_equal(mod_misisng.freq_weights.shape[0], 12)
    keep_weights = np.array([2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17])
    assert_equal(mod_misisng.freq_weights, keep_weights)


class CheckTweedie:
    def test_resid(self):
        idx1 = len(self.res1.resid_response) - 1
        idx2 = len(self.res2.resid_response) - 1
        assert_allclose(
            np.concatenate(
                (
                    self.res1.resid_response[:17],
                    [self.res1.resid_response[idx1]],
                )
            ),
            np.concatenate(
                (
                    self.res2.resid_response[:17],
                    [self.res2.resid_response[idx2]],
                )
            ),
            rtol=1e-5,
            atol=1e-5,
        )
        assert_allclose(
            np.concatenate(
                (self.res1.resid_pearson[:17], [self.res1.resid_pearson[idx1]])
            ),
            np.concatenate(
                (self.res2.resid_pearson[:17], [self.res2.resid_pearson[idx2]])
            ),
            rtol=1e-5,
            atol=1e-5,
        )
        assert_allclose(
            np.concatenate(
                (
                    self.res1.resid_deviance[:17],
                    [self.res1.resid_deviance[idx1]],
                )
            ),
            np.concatenate(
                (
                    self.res2.resid_deviance[:17],
                    [self.res2.resid_deviance[idx2]],
                )
            ),
            rtol=1e-5,
            atol=1e-5,
        )

        assert_allclose(
            np.concatenate(
                (self.res1.resid_working[:17], [self.res1.resid_working[idx1]])
            ),
            np.concatenate(
                (self.res2.resid_working[:17], [self.res2.resid_working[idx2]])
            ),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_bse(self):
        # rtol: the fits stop at the default tolerance
        assert_allclose(self.res1.bse, self.res2.bse, rtol=1e-4)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-5, rtol=1e-5)

    def test_deviance(self):
        assert_allclose(self.res1.deviance, self.res2.deviance, atol=1e-6, rtol=1e-6)

    def test_df(self):
        assert_equal(self.res1.df_model, self.res2.df_model)
        assert_equal(self.res1.df_resid, self.res2.df_resid)

    def test_fittedvalues(self):
        idx1 = len(self.res1.fittedvalues) - 1
        idx2 = len(self.res2.resid_response) - 1
        assert_allclose(
            np.concatenate(
                (self.res1.fittedvalues[:17], [self.res1.fittedvalues[idx1]])
            ),
            np.concatenate(
                (self.res2.fittedvalues[:17], [self.res2.fittedvalues[idx2]])
            ),
            atol=1e-4,
            rtol=1e-4,
        )

    def test_summary(self):
        self.res1.summary()
        self.res1.summary2()


class TestTweediePower15(CheckTweedie):
    @classmethod
    def setup_class(cls):
        from .results.results_glm import CpunishTweediePower15

        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family_link = sm.families.Tweedie(
            link=sm.families.links.Power(1), var_power=1.5
        )
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family_link,
        ).fit()
        cls.res2 = CpunishTweediePower15()


class TestTweediePower2(CheckTweedie):
    @classmethod
    def setup_class(cls):
        from .results.results_glm import CpunishTweediePower2

        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family_link = sm.families.Tweedie(
            link=sm.families.links.Power(1), var_power=2.0
        )
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family_link,
        ).fit()
        cls.res2 = CpunishTweediePower2()


class TestTweedieLog1(CheckTweedie):
    @classmethod
    def setup_class(cls):
        from .results.results_glm import CpunishTweedieLog1

        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family_link = sm.families.Tweedie(link=sm.families.links.Log(), var_power=1.0)
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family_link,
        ).fit()
        cls.res2 = CpunishTweedieLog1()


class TestTweedieLog15Fair(CheckTweedie):
    @classmethod
    def setup_class(cls):
        from statsmodels.datasets.fair import load_pandas

        from .results.results_glm import FairTweedieLog15

        data = load_pandas()
        family_link = sm.families.Tweedie(link=sm.families.links.Log(), var_power=1.5)
        cls.res1 = sm.GLM(
            endog=data.endog,
            exog=data.exog[["rate_marriage", "age", "yrs_married"]],
            family=family_link,
        ).fit()
        cls.res2 = FairTweedieLog15()


class CheckTweedieSpecial:
    def test_mu(self):
        assert_allclose(self.res1.mu, self.res2.mu, rtol=1e-5, atol=1e-5)

    def test_resid(self):
        assert_allclose(
            self.res1.resid_response,
            self.res2.resid_response,
            rtol=1e-5,
            atol=1e-5,
        )
        assert_allclose(
            self.res1.resid_pearson,
            self.res2.resid_pearson,
            rtol=1e-5,
            atol=1e-5,
        )
        assert_allclose(
            self.res1.resid_deviance,
            self.res2.resid_deviance,
            rtol=1e-5,
            atol=1e-5,
        )
        assert_allclose(
            self.res1.resid_working,
            self.res2.resid_working,
            rtol=1e-5,
            atol=1e-5,
        )
        assert_allclose(
            self.res1.resid_anscombe_unscaled,
            self.res2.resid_anscombe_unscaled,
            rtol=1e-5,
            atol=1e-5,
        )


class TestTweedieSpecialLog0(CheckTweedieSpecial):
    @classmethod
    def setup_class(cls):
        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family1 = sm.families.Gaussian(link=sm.families.links.Log())
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family1,
        ).fit()
        family2 = sm.families.Tweedie(link=sm.families.links.Log(), var_power=0)
        cls.res2 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family2,
        ).fit()


class TestTweedieSpecialLog1(CheckTweedieSpecial):
    @classmethod
    def setup_class(cls):
        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family1 = sm.families.Poisson(link=sm.families.links.Log())
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family1,
        ).fit()
        family2 = sm.families.Tweedie(link=sm.families.links.Log(), var_power=1)
        cls.res2 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family2,
        ).fit()


class TestTweedieSpecialLog2(CheckTweedieSpecial):
    @classmethod
    def setup_class(cls):
        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family1 = sm.families.Gamma(link=sm.families.links.Log())
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family1,
        ).fit()
        family2 = sm.families.Tweedie(link=sm.families.links.Log(), var_power=2)
        cls.res2 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family2,
        ).fit()


class TestTweedieSpecialLog3(CheckTweedieSpecial):
    @classmethod
    def setup_class(cls):
        cls.data = cpunish.load_pandas()
        cls.exog = cls.data.exog[["INCOME", "SOUTH"]]
        cls.endog = cls.data.endog
        family1 = sm.families.InverseGaussian(link=sm.families.links.Log())
        cls.res1 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family1,
        ).fit()
        family2 = sm.families.Tweedie(link=sm.families.links.Log(), var_power=3)
        cls.res2 = sm.GLM(
            endog=cls.data.endog,
            exog=cls.data.exog[["INCOME", "SOUTH"]],
            family=family2,
        ).fit()


def gen_tweedie(p):

    rs = np.random.RandomState(3242)
    n = 500
    x = rs.normal(size=(n, 4))
    lpr = np.dot(x, np.r_[1, -1, 0, 0.5])
    mu = np.exp(lpr)
    lam = 10 * mu ** (2 - p) / (2 - p)
    alp = (2 - p) / (p - 1)
    bet = 10 * mu ** (1 - p) / (p - 1)

    # Generate Tweedie values using commpound Poisson distribution
    y = np.empty(n)
    N = rs.poisson(lam)
    for i in range(n):
        y[i] = rs.gamma(alp, 1 / bet[i], N[i]).sum()

    return y, x


@pytest.mark.filterwarnings("ignore:GLM ridge optimization")
def test_tweedie_EQL():
    # All tests below are regression tests, but the results
    # are very close to the population values.

    p = 1.5
    y, x = gen_tweedie(p)

    # Un-regularized fit using gradients
    fam = sm.families.Tweedie(var_power=p, eql=True)
    model1 = sm.GLM(y, x, family=fam)
    result1 = model1.fit(method="newton")
    assert_allclose(
        result1.params,
        np.array([1.00350497, -0.99656954, 0.00802702, 0.50713209]),
        rtol=1e-5,
        atol=1e-5,
    )

    # Un-regularized fit using IRLS
    model1x = sm.GLM(y, x, family=fam)
    result1x = model1x.fit(method="irls")
    assert_allclose(result1.params, result1x.params)
    assert_allclose(result1.bse, result1x.bse, rtol=1e-2)

    # Lasso fit using coordinate-wise descent
    model2 = sm.GLM(y, x, family=fam)
    result2 = model2.fit_regularized(L1_wt=1, alpha=0.07)
    assert result2.converged

    rtol, atol = 1e-2, 1e-4
    assert_allclose(
        result2.params,
        np.array([0.976831, -0.952854, 0.0, 0.470171]),
        rtol=rtol,
        atol=atol,
    )

    # Series of ridge fits using gradients.  The values are the fits with
    # a log-likelihood of scale 1, which the coordinate descent of
    # fit_regularized with L1_wt=1e-8 reproduces to 2e-6.
    ev = (
        np.array([0.983342, -0.965747, 0.007411, 0.496125]),
        np.array([0.830026, -0.762183, 0.004555, 0.415303]),
        np.array([0.776406, -0.699885, 0.003953, 0.387769]),
    )
    for j, alpha in enumerate([0.05, 0.5, 0.7]):
        model3 = sm.GLM(y, x, family=fam)
        result3 = model3.fit_regularized(L1_wt=0, alpha=alpha)
        assert_allclose(result3.params, ev[j], rtol=rtol, atol=atol)
        result4 = model3.fit_regularized(L1_wt=0, alpha=alpha * np.ones(x.shape[1]))
        assert_allclose(result4.params, result3.params, rtol=rtol, atol=atol)
        alpha = alpha * np.ones(x.shape[1])
        alpha[0] = 0
        result5 = model3.fit_regularized(L1_wt=0, alpha=alpha)
        assert not np.allclose(result5.params, result4.params)


def test_tweedie_elastic_net():
    # Check that the coefficients vanish one-by-one
    # when using the elastic net.

    p = 1.5  # Tweedie variance exponent
    y, x = gen_tweedie(p)

    # Un-regularized fit using gradients
    fam = sm.families.Tweedie(var_power=p, eql=True)
    model1 = sm.GLM(y, x, family=fam)

    nnz = []
    for alpha in np.linspace(0, 10, 20):
        result1 = model1.fit_regularized(L1_wt=0.5, alpha=alpha)
        nnz.append((np.abs(result1.params) > 0).sum())
    nnz = np.unique(nnz)
    assert len(nnz) == 5


def test_tweedie_EQL_poisson_limit():
    # Test the limiting Poisson case of the Nelder/Pregibon/Tweedie
    # EQL.

    rs = np.random.RandomState(3242)
    n = 500

    x = rs.normal(size=(n, 3))
    x[:, 0] = 1
    lpr = 4 + x[:, 1:].sum(1)
    mn = np.exp(lpr)
    y = rs.poisson(mn)

    for scale in 1.0, "x2", "dev":

        # Un-regularized fit using gradients not IRLS
        fam = sm.families.Tweedie(var_power=1, eql=True)
        model1 = sm.GLM(y, x, family=fam)
        result1 = model1.fit(method="newton", scale=scale)

        # Poisson GLM
        model2 = sm.GLM(y, x, family=sm.families.Poisson())
        result2 = model2.fit(method="newton", scale=scale)

        assert_allclose(result1.params, result2.params, atol=1e-6, rtol=1e-6)
        assert_allclose(result1.bse, result2.bse, 1e-6, 1e-6)


def test_tweedie_EQL_upper_limit():
    # Test the limiting case of the Nelder/Pregibon/Tweedie
    # EQL with var = mean^2.  These are tests against population
    # values so accuracy is not high.

    rs = np.random.RandomState(3242)
    n = 500

    x = rs.normal(size=(n, 3))
    x[:, 0] = 1
    lpr = 4 + x[:, 1:].sum(1)
    mn = np.exp(lpr)
    y = rs.poisson(mn)

    for scale in "x2", "dev", 1.0:

        # Un-regularized fit using gradients not IRLS
        fam = sm.families.Tweedie(var_power=2, eql=True)
        model1 = sm.GLM(y, x, family=fam)
        result1 = model1.fit(method="newton", scale=scale)
        assert_allclose(result1.params, np.r_[4, 1, 1], atol=1e-3, rtol=1e-1)


def _gen_tweedie_zeros(p, phi=2.0, n=400, seed=8136):
    # Compound Poisson-gamma data with exact zeros (9% to 43% for p in
    # 1.2 to 1.8 with the defaults)
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    mu = np.exp(x @ np.r_[0.3, 0.5])
    lam = mu ** (2 - p) / (phi * (2 - p))
    alp = (2 - p) / (p - 1)
    gscale = phi * (p - 1) * mu ** (p - 1)
    counts = rng.poisson(lam)
    y = np.zeros(n)
    for i in range(n):
        y[i] = rng.gamma(alp, gscale[i], counts[i]).sum()
    return y, x


@pytest.mark.parametrize("p", [1.2, 1.5, 1.8])
def test_tweedie_EQL_zeros_finite(p):
    # GH 8136: the EQL log-likelihood was +inf when endog has zeros
    y, x = _gen_tweedie_zeros(p)
    assert (y == 0).sum() >= 30

    res_eql = GLM(y, x, family=sm.families.Tweedie(var_power=p, eql=True)).fit()
    res_ll = GLM(y, x, family=sm.families.Tweedie(var_power=p, eql=False)).fit()

    assert np.isfinite(res_eql.llf)
    assert np.isfinite(res_eql.aic)
    assert np.isfinite(res_eql.bic_llf)
    assert_allclose(res_eql.params, res_ll.params, rtol=1e-10)


@pytest.mark.parametrize("p", [1.2, 1.5, 1.8])
@pytest.mark.parametrize("var_weights", [1.0, np.array([0.5, 1.0, 2.0])])
def test_tweedie_EQL_zeros_exact(p, var_weights):
    # At y = 0 the EQL equals the exact log probability of a zero,
    # log P(Y = 0) = -var_weights * mu**(2 - p) / (scale * (2 - p)),
    # which is also what the full Tweedie likelihood (eql=False) returns.
    mu = np.array([0.5, 1.0, 3.0])
    scale = 1.7
    endog = np.zeros(3)
    fam_eql = sm.families.Tweedie(var_power=p, eql=True)
    fam_ll = sm.families.Tweedie(var_power=p, eql=False)

    expected = -var_weights * mu ** (2 - p) / (scale * (2 - p))
    ll_eql = fam_eql.loglike_obs(endog, mu, var_weights=var_weights, scale=scale)
    ll_ll = fam_ll.loglike_obs(endog, mu, var_weights=var_weights, scale=scale)
    assert_allclose(ll_eql, expected, rtol=1e-12)
    assert_allclose(ll_ll, expected, rtol=1e-12)


# Reference values of the log of the saddlepoint density without the shift, which
# is the EQL, from R 4.6.2 with the tweedie package 3.2.2:
#   library(tweedie)
#   y <- c(0, 0.3, 0, 1.2, 4.0, 0)
#   mu <- c(0.5, 1, 3, 0.8, 2.5, 1.5)
#   phi <- 1.7
#   w <- c(1, 0.5, 2, 1, 3, 0.25)
#   log(dtweedie_saddle(y, power = p, mu = mu, phi = phi, eps = 0))
#   log(dtweedie_saddle(y, power = p, mu = mu, phi = phi / w, eps = 0))
# For y = 0, dtweedie_saddle uses the exact probability exp(-lambda), and
# log(dtweedie(0, power = p, mu = mu, phi = phi)) gives the same values.
_EQL_R_SADDLE = {
    1.2: (
        [-0.422315571690086, -0.676288494662926, -1.770753445059333,
         -1.345429762294018, -2.196226828224363, -1.017030784722494],
        [-0.422315571690086, -0.915652325681534, -3.541506890118665,
         -1.345429762294018, -2.007315789523649, -0.254257696180623],
    ),
    1.5: (
        [-0.831890330807703, -0.521925861361504, -2.037706832433973,
         -1.374144117483136, -2.354515733362609, -1.440876319284222],
        [-0.831890330807703, -0.748173048706377, -4.075413664867947,
         -1.374144117483136, -2.066294196602421, -0.360219079821056],
    ),
    1.8: (
        [-2.560442833223895, -0.372724614266597, -3.663914528280934,
         -1.402939340851760, -2.526592051708030, -3.189622856463820],
        [-2.560442833223895, -0.583274464834479, -7.327829056561868,
         -1.402939340851760, -2.166634843302716, -0.797405714115955],
    ),
}


@pytest.mark.parametrize("p", [1.2, 1.5, 1.8], ids=lambda p: f"p={p}")
def test_tweedie_EQL_zeros_R(p):
    # Zeros and positive observations together against the R values above.
    # rtol=1e-12: the R values are printed with 15 significant digits.
    y = np.array([0, 0.3, 0, 1.2, 4.0, 0])
    mu = np.array([0.5, 1, 3, 0.8, 2.5, 1.5])
    phi = 1.7
    w = np.array([1, 0.5, 2, 1, 3, 0.25])
    fam = sm.families.Tweedie(var_power=p, eql=True)
    expected, expected_w = _EQL_R_SADDLE[p]

    ll = fam.loglike_obs(y, mu, scale=phi)
    assert_allclose(ll, expected, rtol=1e-12)
    ll_w = fam.loglike_obs(y, mu, var_weights=w, scale=phi)
    assert_allclose(ll_w, expected_w, rtol=1e-12)


@pytest.mark.parametrize("p", [1.2, 1.5, 1.8], ids=lambda p: f"p={p}")
def test_tweedie_EQL_zeros_pseudo_rsquared(p):
    # GH 8136: pseudo_rsquared was NaN with a RuntimeWarning (warnings are
    # errors in the test configuration)
    y, x = _gen_tweedie_zeros(p)
    assert (y == 0).sum() >= 30
    res = GLM(y, x, family=sm.families.Tweedie(var_power=p, eql=True)).fit()
    assert np.isfinite(res.llnull)
    for kind in ("cs", "mcf"):
        value = res.pseudo_rsquared(kind=kind)
        assert np.isfinite(value)
        assert 0 < value < 1


def test_tweedie_EQL_positive_unchanged():
    # positive observations keep the EQL value with V(y) = y**p
    p = 1.5
    y, x = _gen_tweedie_zeros(p)
    mod = GLM(y, x, family=sm.families.Tweedie(var_power=p, eql=True))
    res = mod.fit()
    mu = res.fittedvalues
    pos = y > 0
    ll_pos = mod.family.loglike_obs(y[pos], mu[pos], scale=res.scale)
    expected = -0.5 * np.log(2 * np.pi * res.scale * y[pos] ** p) - (
        mod.family.resid_dev(y[pos], mu[pos]) ** 2 / (2 * res.scale)
    )
    assert_allclose(ll_pos, expected, rtol=1e-10)
    ll_all = mod.family.loglike_obs(y, mu, scale=res.scale)
    assert_allclose(ll_all[pos], ll_pos, rtol=1e-12)


def testTweediePowerEstimate():
    # Test the Pearson estimate of the Tweedie variance and scale parameters.
    #
    # Ideally, this would match the following R code, but I cannot make it work...
    #
    # setwd('c:/workspace')
    # data <- read.csv('cpunish.csv', sep=",")
    #
    # library(tweedie)
    #
    # y <- c(1.00113835e+05,   6.89668315e+03,   6.15726842e+03,
    #        1.41718806e+03,   5.11776456e+02,   2.55369154e+02,
    #        1.07147443e+01,   3.56874698e+00,   4.06797842e-02,
    #        7.06996731e-05,   2.10165106e-07,   4.34276938e-08,
    #        1.56354040e-09,   0.00000000e+00,   0.00000000e+00,
    #        0.00000000e+00,   0.00000000e+00)
    #
    # data$NewY <- y
    #
    # out <- tweedie.profile( NewY ~ INCOME + SOUTH - 1,
    #                         p.vec=c(1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8,
    #                                 1.9), link.power=0,
    #                         data=data,do.plot = TRUE)
    data = cpunish.load_pandas()
    y = [
        1.00113835e05,
        6.89668315e03,
        6.15726842e03,
        1.41718806e03,
        5.11776456e02,
        2.55369154e02,
        1.07147443e01,
        3.56874698e00,
        4.06797842e-02,
        7.06996731e-05,
        2.10165106e-07,
        4.34276938e-08,
        1.56354040e-09,
        0.00000000e00,
        0.00000000e00,
        0.00000000e00,
        0.00000000e00,
    ]
    model1 = sm.GLM(
        y,
        data.exog[["INCOME", "SOUTH"]],
        family=sm.families.Tweedie(link=sm.families.links.Log(), var_power=1.5),
    )
    res1 = model1.fit()
    model2 = sm.GLM(
        (y - res1.mu) ** 2,
        np.column_stack((np.ones(len(res1.mu)), np.log(res1.mu))),
        family=sm.families.Gamma(sm.families.links.Log()),
    )
    res2 = model2.fit()
    # Sample may be too small for this...
    # assert_allclose(res1.scale, np.exp(res2.params[0]), rtol=0.25)
    p = model1.estimate_tweedie_power(res1.mu)
    assert_allclose(p, np.asarray(res2.params)[1], rtol=0.25)


def test_glm_lasso_6431():

    # Based on issue #6431
    # Fails with newton-cg as optimizer
    rs = np.random.RandomState(123)

    from statsmodels.regression.linear_model import OLS

    n = 50
    x = np.ones((n, 2))
    x[:, 1] = np.arange(0, n)
    y = 1000 + x[:, 1] + rs.normal(0, 1, n)

    params = np.r_[999.82244338, 1.0077889]

    for method in "bfgs", None:
        for fun in [OLS, GLM]:

            # Changing L1_wtValue from 0 to 1e-9 changes
            # the algorithm from scipy gradient optimization
            # to statsmodels coordinate descent
            for L1_wtValue in [0, 1e-9]:
                model = fun(y, x)
                if fun == OLS:
                    fit = model.fit_regularized(alpha=0, L1_wt=L1_wtValue)
                else:
                    fit = model._fit_ridge(alpha=0, start_params=None, method=method)
                assert_allclose(params, fit.params, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "family", [sm.families.Gaussian, sm.families.Binomial, sm.families.Poisson]
)
@pytest.mark.parametrize(
    "fit_kwds",
    [
        {"L1_wt": 1.0},
        {"L1_wt": 0.5},
        {"L1_wt": 0.0},
        {"method": "l1_slsqp"},
    ],
)
def test_regularized_freq_weights_match_expanded_data(family, fit_kwds):
    # A row with frequency weight w is w identical observations, so the
    # penalized fit has to match the fit on the expanded data set.  The
    # log-likelihood used to be scaled by the number of rows instead of
    # the total frequency weight, which silently changed the effective
    # penalty.
    rng = np.random.default_rng(1)
    n = 60
    exog = add_constant(rng.normal(size=(n, 3)))
    if family is sm.families.Binomial:
        endog = (rng.random(n) < 0.4).astype(float)
    elif family is sm.families.Poisson:
        endog = rng.poisson(2, n).astype(float)
    else:
        endog = rng.normal(size=n)
    # intp: np.repeat needs counts that safely cast to intp (int32 on wasm32)
    freq_weights = rng.integers(1, 5, size=n).astype(np.intp)

    weighted = GLM(endog, exog, family=family(), freq_weights=freq_weights)
    expanded = GLM(
        np.repeat(endog, freq_weights),
        np.repeat(exog, freq_weights, axis=0),
        family=family(),
    )
    res_w = weighted.fit_regularized(alpha=0.05, **fit_kwds)
    res_e = expanded.fit_regularized(alpha=0.05, **fit_kwds)
    assert_allclose(res_w.params, res_e.params, rtol=1e-6, atol=1e-8)


# glmnet 5.2 in R 4.6.1, coefficients at lambda = 0.05 of
#   glmnet(cbind(x1, x2), y, weights=w, family=<family>(), alpha=<L1_wt>,
#          lambda=c(0.1, 0.05), standardize=FALSE, intercept=TRUE,
#          control=list(thresh=1e-15, maxit=1e7))
# with family gaussian(), binomial() or poisson() objects (the string
# family="gaussian" standardizes y and is not comparable for alpha < 1).
# glmnet normalizes the weights to sum to one, so that its objective is
# -loglike / sum(w) + lambda * penalty.  The coefficients are
# (intercept, x1, x2); the intercept is not penalized.
_GLMNET_X = np.array(
    [
        [-1.5, 0.5],
        [-0.9, -1.1],
        [-0.4, 0.9],
        [0.1, -0.3],
        [0.6, 1.4],
        [1.2, -0.8],
        [-0.2, 0.2],
        [0.8, -1.6],
        [1.6, 0.7],
        [-0.7, 1.0],
    ]
)
_GLMNET_WEIGHTS = np.array([1, 2, 3, 1, 2, 4, 1, 3, 2, 1], dtype=float)
_GLMNET_ENDOG = {
    "gaussian": np.array([-1.1, -0.4, 0.3, 0.6, 1.5, 1.9, 0.0, 0.5, 2.3, -0.2]),
    "binomial": np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0], dtype=float),
    "poisson": np.array([1, 0, 2, 1, 3, 4, 0, 2, 5, 1], dtype=float),
}
_GLMNET_FAMILY = {
    "gaussian": sm.families.Gaussian,
    "binomial": sm.families.Binomial,
    "poisson": sm.families.Poisson,
}
_GLMNET_PARAMS = {
    ("gaussian", 1.0): [0.509708349454511, 0.994210219261278, 0.188258616019091],
    ("gaussian", 0.5): [0.510134669236970, 0.998738456435588, 0.207760873833476],
    ("binomial", 1.0): [0.722158356609137, 1.981320957929859, 0.190660850592927],
    ("binomial", 0.5): [0.699130656029896, 1.758602609605634, 0.270808310371468],
    ("poisson", 1.0): [0.442847222150387, 0.732251879893724, 0.158090127698189],
    ("poisson", 0.5): [0.438121461213865, 0.738352935954592, 0.167097604621228],
}


@pytest.mark.parametrize("family_name", ["gaussian", "binomial", "poisson"])
@pytest.mark.parametrize(
    "fit_kwds, atol",
    [
        ({"L1_wt": 1.0}, 1e-5),
        ({"L1_wt": 0.5}, 1e-5),
        ({"method": "l1_slsqp", "L1_wt": 1.0}, 1e-4),
    ],
    ids=["lasso", "elastic_net", "l1_slsqp"],
)
def test_regularized_freq_weights_glmnet(family_name, fit_kwds, atol):
    # Reference values from glmnet, see _GLMNET_PARAMS.  The atol is the
    # agreement that the two algorithms reach: the coordinate descent of
    # glmnet and of fit_regularized stop at different convergence tolerances
    # (1.6e-6 is the largest difference for the elastic net), and slsqp
    # needs 1e-4 (largest difference 1e-5).
    L1_wt = fit_kwds["L1_wt"]
    exog = add_constant(_GLMNET_X)
    family = _GLMNET_FAMILY[family_name]()
    model = GLM(
        _GLMNET_ENDOG[family_name], exog, family=family, freq_weights=_GLMNET_WEIGHTS
    )
    res = model.fit_regularized(alpha=np.array([0.0, 0.05, 0.05]), **fit_kwds)
    assert_allclose(res.params, _GLMNET_PARAMS[(family_name, L1_wt)], rtol=0, atol=atol)


# "gaussian3" is three times the gaussian endog, a fit whose estimated scale
# is far from one.
_GLMNET_ENDOG["gaussian3"] = 3 * _GLMNET_ENDOG["gaussian"]
_GLMNET_FAMILY["gaussian3"] = sm.families.Gaussian

# glmnet 5.2 in R 4.6.1, coefficients at lambda = 0.05 of the ridge fit
#   glmnet(cbind(x1, x2), y, weights=w, family=<family>(), alpha=0,
#          lambda=c(0.1, 0.05), standardize=<standardize>, intercept=TRUE,
#          control=list(thresh=1e-15, maxit=1e7))
# for the data above, keyed by (family, standardize).
_GLMNET_RIDGE_PARAMS = {
    ("gaussian", False): [0.510617305852763, 1.002798798238448, 0.226304497872358],
    ("gaussian", True): [0.507375167371321, 1.013455083680229, 0.227510723479926],
    ("gaussian3", False): [1.531851917558288, 3.008396394715344, 0.678913493617074],
    ("gaussian3", True): [1.522125502113962, 3.040365251040688, 0.682532170439778],
    ("binomial", False): [0.694534509059638, 1.638376304534531, 0.337697239564448],
    ("binomial", True): [0.700131555014648, 1.760255781444299, 0.358205674504501],
    ("poisson", False): [0.433493697370173, 0.744212456224561, 0.175919409656114],
    ("poisson", True): [0.429531349130683, 0.749061735199303, 0.176059335523080],
}
# The same call with alpha=1 and alpha=0.5 and standardize=TRUE, keyed by
# (family, L1_wt).
_GLMNET_STANDARDIZED_PARAMS = {
    ("gaussian", 1.0): [0.507901765688611, 0.999830775960993, 0.187878527540250],
    ("gaussian", 0.5): [0.507599056296679, 1.006928816255381, 0.208227720180257],
    ("binomial", 1.0): [0.730716709231770, 2.055864265964942, 0.194987333479025],
    ("binomial", 0.5): [0.706741323493328, 1.868584142717468, 0.287684067143429],
    ("poisson", 1.0): [0.440035166880792, 0.735703795858661, 0.157746087565982],
    ("poisson", 0.5): [0.434745233729621, 0.742495056136925, 0.167002648710089],
}


def _glmnet_column_sd():
    # glmnet standardizes with the weights and the divisor sum(weights)
    mean = np.average(_GLMNET_X, axis=0, weights=_GLMNET_WEIGHTS)
    var = np.average((_GLMNET_X - mean) ** 2, axis=0, weights=_GLMNET_WEIGHTS)
    return np.sqrt(var)


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("family_name", ["gaussian", "gaussian3", "binomial", "poisson"])
def test_ridge_glmnet(family_name, standardize):
    # The ridge fit (L1_wt=0) minimizes the objective of glmnet with
    # alpha=0, also for a family with an estimated scale (gaussian3).  The
    # intercept is left unpenalized with a zero in alpha, and glmnet's
    # standardize=TRUE is the weight alpha * sd**2 for each penalized
    # coefficient (see the Notes of fit_regularized).  The atol is the
    # tolerance of the BFGS solver of the ridge fit (largest difference 8e-6).
    exog = add_constant(_GLMNET_X)
    family = _GLMNET_FAMILY[family_name]()
    model = GLM(
        _GLMNET_ENDOG[family_name], exog, family=family, freq_weights=_GLMNET_WEIGHTS
    )
    penalty = _glmnet_column_sd() ** 2 if standardize else np.ones(2)
    res = model.fit_regularized(alpha=0.05 * np.r_[0.0, penalty], L1_wt=0.0)
    expected = _GLMNET_RIDGE_PARAMS[(family_name, standardize)]
    assert_allclose(res.params, expected, rtol=0, atol=5e-5)


@pytest.mark.parametrize("L1_wt", [1.0, 0.5])
@pytest.mark.parametrize("family_name", ["gaussian", "binomial", "poisson"])
def test_regularized_glmnet_standardized_columns(family_name, L1_wt):
    # glmnet's standardize=TRUE: divide the columns of exog by their standard
    # deviations, fit with the penalty weight alpha for each of them and
    # divide the coefficients by the standard deviations.  For the lasso, the
    # penalty weights alpha * sd on the unscaled columns are the same fit.
    sd = _glmnet_column_sd()
    expected = _GLMNET_STANDARDIZED_PARAMS[(family_name, L1_wt)]
    family = _GLMNET_FAMILY[family_name]()
    endog = _GLMNET_ENDOG[family_name]
    model = GLM(
        endog,
        add_constant(_GLMNET_X / sd),
        family=family,
        freq_weights=_GLMNET_WEIGHTS,
    )
    res = model.fit_regularized(alpha=np.array([0.0, 0.05, 0.05]), L1_wt=L1_wt)
    params = np.r_[res.params[0], res.params[1:] / sd]
    assert_allclose(params, expected, rtol=0, atol=1e-5)
    if L1_wt == 1.0:
        model = GLM(
            endog,
            add_constant(_GLMNET_X),
            family=family,
            freq_weights=_GLMNET_WEIGHTS,
        )
        res = model.fit_regularized(alpha=0.05 * np.r_[0.0, sd], L1_wt=L1_wt)
        assert_allclose(res.params, expected, rtol=0, atol=1e-5)


def _regularized_freq_weights_data(family, seed=2):
    rng = np.random.default_rng(seed)
    n = 60
    exog = add_constant(rng.normal(size=(n, 3)))
    if family is sm.families.Binomial:
        endog = (rng.random(n) < 0.4).astype(float)
    elif family is sm.families.Poisson:
        endog = rng.poisson(2, n).astype(float)
    else:
        endog = rng.normal(size=n)
    # intp: np.repeat needs counts that safely cast to intp (int32 on wasm32)
    freq_weights = rng.integers(1, 5, size=n).astype(np.intp)
    offset = 0.2 * rng.normal(size=n)
    return endog, exog, freq_weights, offset


_FIT_KWDS = [
    {"L1_wt": 1.0},
    {"L1_wt": 0.5},
    {"L1_wt": 0.0},
    {"method": "l1_slsqp"},
]
_FIT_KWDS_IDS = ["lasso", "elastic_net", "ridge", "l1_slsqp"]
_FAMILIES = [sm.families.Gaussian, sm.families.Binomial, sm.families.Poisson]


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("fit_kwds", _FIT_KWDS, ids=_FIT_KWDS_IDS)
def test_regularized_freq_weights_rescaled(family, fit_kwds):
    # The penalty is relative to the total weight, so that rescaling the
    # frequency weights does not change the estimates (glmnet has the same
    # property).  The Gaussian ridge fit estimated a scale before.
    endog, exog, freq_weights, _ = _regularized_freq_weights_data(family)
    freq_weights = freq_weights.astype(float)
    res = GLM(endog, exog, family=family(), freq_weights=freq_weights)
    res_scaled = GLM(endog, exog, family=family(), freq_weights=0.3 * freq_weights)
    p = res.fit_regularized(alpha=0.05, **fit_kwds).params
    p_scaled = res_scaled.fit_regularized(alpha=0.05, **fit_kwds).params
    assert_allclose(p_scaled, p, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("fit_kwds", _FIT_KWDS, ids=_FIT_KWDS_IDS)
@pytest.mark.parametrize("variant", ["alpha_with_zero", "offset"])
def test_regularized_freq_weights_alpha_array_offset(family, fit_kwds, variant):
    endog, exog, freq_weights, offset = _regularized_freq_weights_data(family)
    alpha = 0.05
    kwds = {}
    expanded_kwds = {}
    if variant == "alpha_with_zero":
        # no penalty for the constant, other penalty weights differ
        alpha = np.array([0.0, 0.05, 0.1, 0.05])
    else:
        kwds["offset"] = offset
        expanded_kwds["offset"] = np.repeat(offset, freq_weights)
    weighted = GLM(
        endog, exog, family=family(), freq_weights=freq_weights, **kwds
    )
    expanded = GLM(
        np.repeat(endog, freq_weights),
        np.repeat(exog, freq_weights, axis=0),
        family=family(),
        **expanded_kwds,
    )
    res_w = weighted.fit_regularized(alpha=alpha, **fit_kwds)
    res_e = expanded.fit_regularized(alpha=alpha, **fit_kwds)
    assert_allclose(res_w.params, res_e.params, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("L1_wt", [1.0, 0.5])
def test_regularized_freq_weights_first_sweep(family, L1_wt):
    # The Hessian (nphess in statsmodels.base.elastic_net) only sets the
    # step of the coordinate descent, so that the estimates at convergence do
    # not depend on it.  After a single sweep through the coefficients they do:
    # the sweep on the weighted data has to equal the sweep on the data with
    # each row repeated, which needs the Hessian divided by the sum of the
    # frequency weights as well.
    endog, exog, freq_weights, _ = _regularized_freq_weights_data(family)
    weighted = GLM(endog, exog, family=family(), freq_weights=freq_weights)
    expanded = GLM(
        np.repeat(endog, freq_weights),
        np.repeat(exog, freq_weights, axis=0),
        family=family(),
    )
    kwds = {"alpha": 0.05, "L1_wt": L1_wt, "maxiter": 1, "cnvrg_tol": 1e-15}
    with pytest.warns(ConvergenceWarning, match="Regularized fitting did not"):
        res_w = weighted.fit_regularized(**kwds)
    with pytest.warns(ConvergenceWarning, match="Regularized fitting did not"):
        res_e = expanded.fit_regularized(**kwds)
    assert_allclose(res_w.params, res_e.params, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "alpha",
    [0.15, np.array([0.0, 0.1, 0.3, 0.3])],
    ids=["scalar", "array_with_zero"],
)
def test_ridge_gaussian_matches_closed_form(alpha):
    # With L1_wt=0 the objective is the penalized least squares problem
    # RSS / (2 n) + sum(alpha * params**2) / 2, whose minimizer is
    # solve(X'X / n + diag(alpha), X'y / n).  The ridge fit used to divide the
    # residual sum of squares by the scale estimated at each parameter value.
    rng = np.random.default_rng(20261117)
    n = 100
    exog = add_constant(rng.normal(size=(n, 3)))
    endog = exog @ [0.5, 1.0, -0.5, 0.3] + rng.normal(size=n)
    expected = np.linalg.solve(
        exog.T @ exog / n + np.diag(np.ones(4) * alpha), exog.T @ endog / n
    )
    model = GLM(endog, exog, family=sm.families.Gaussian())
    res = model.fit_regularized(alpha=alpha, L1_wt=0)
    # atol: the ridge problem is solved with BFGS (gradient tolerance 1e-5)
    assert_allclose(res.params, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "family",
    [
        sm.families.Gaussian(),
        sm.families.Gamma(sm.families.links.Log()),
        sm.families.Binomial(),
        sm.families.Poisson(),
    ],
    ids=["Gaussian", "Gamma", "Binomial", "Poisson"],
)
def test_ridge_matches_elastic_net_with_tiny_l1_wt(family):
    # L1_wt=0 is solved with scipy, any L1_wt > 0 with coordinate descent,
    # which uses a log-likelihood with scale 1.  A tiny L1_wt gives the same
    # problem, whatever the family.  Binomial and Poisson have a fixed scale.
    rng = np.random.default_rng(20261118)
    n = 100
    exog = add_constant(rng.normal(size=(n, 3)))
    eta = 0.3 + exog[:, 1:] @ [0.4, -0.3, 0.2]
    if isinstance(family, sm.families.Binomial):
        endog = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    elif isinstance(family, sm.families.Poisson):
        endog = rng.poisson(np.exp(eta)).astype(float)
    elif isinstance(family, sm.families.Gamma):
        endog = np.exp(eta) * rng.gamma(5, 0.2, size=n)
    else:
        endog = eta + rng.normal(size=n)
    alpha = np.array([0.0, 0.1, 0.1, 0.1])
    model = GLM(endog, exog, family=family)
    res_ridge = model.fit_regularized(alpha=alpha, L1_wt=0)
    res_enet = model.fit_regularized(alpha=alpha, L1_wt=1e-8)
    # atol: BFGS stops at a gradient norm of 1e-5
    assert_allclose(res_ridge.params, res_enet.params, rtol=1e-5, atol=1e-4)


def test_ridge_optimizer_failure_warns():
    # With a regressor in the thousands, the first BFGS step from the default
    # start overflows the Poisson mean and the optimizer stops with nan
    rng = np.random.default_rng(2163)
    n = 100
    exog = add_constant(rng.uniform(0, 1000, n))
    endog = rng.poisson(np.exp(0.5 + exog[:, 1] / 1000))
    model = GLM(endog, exog, family=sm.families.Poisson())
    alpha = 1e-3
    with np.errstate(all="ignore"):
        with pytest.warns(ConvergenceWarning, match="ridge optimization may have") as rec:
            res = model.fit_regularized(alpha=alpha, L1_wt=0)
        # the warning reports the gradient at the returned params, wherever
        # BFGS stops (nan if the mean overflows there)
        grad = -model.score(res.params, scale=1) / n + alpha * res.params
    ngrad = float(re.search(r"\|grad\|=(\S+)", str(rec[0].message)).group(1))
    # atol: the message has 6 decimals
    assert_allclose(ngrad, np.linalg.norm(grad), rtol=1e-9, atol=5e-7)

    # Newton's method for the minimum of -llf / n + alpha * |params|**2 / 2
    start = model.fit().params
    params = start.copy()
    for _ in range(20):
        mu = np.exp(exog @ params)
        grad = exog.T @ (endog - mu) / n - alpha * params
        hess = (exog.T * mu) @ exog / n + alpha * np.eye(2)
        params = params + np.linalg.solve(hess, grad)
    # from start_params near the minimum the fit converges
    res = model.fit_regularized(alpha=alpha, L1_wt=0, start_params=start)
    # BFGS stops at a gradient norm of 1e-5
    assert_allclose(res.params, params, rtol=1e-5)


@pytest.mark.parametrize("opt_method", ["newton-cg", "trust-constr"])
def test_ridge_optimizer_failure_warns_jac(opt_method):
    # The warning of a failed ridge fit used the jac of the result of
    # scipy.optimize.minimize, which is None for newton-cg if it stops in its
    # first iteration and a list for trust-constr, and raised TypeError.
    # Both fits fail at the start zero, on every platform (the default start
    # of the Gamma model is elsewhere, so zero is given):
    # - newton-cg: the canonical link of the Gamma family gives an infinite
    #   mean at zero, so that the gradient is nan and the conjugate gradient
    #   loop of the first iteration does not stop (comparisons with nan are
    #   false) until newton-cg gives up.
    # - trust-constr: with a regressor in the thousands, the first trial step
    #   (of length 1, the initial trust radius) gives a linear predictor of
    #   several hundred, which overflows the Poisson mean. The objective is
    #   nan there, so the step is rejected and the trust radius is unchanged,
    #   and the same step is tried until the iteration limit.
    if opt_method == "newton-cg":
        from statsmodels.datasets import scotland

        data = scotland.load()
        endog = np.asarray(data.endog, dtype=float)
        exog = add_constant(np.asarray(data.exog, dtype=float))
        with pytest.warns(DomainWarning, match="InversePower link function"):
            model = GLM(endog, exog, family=sm.families.Gamma())
        alpha = 0.01
    else:
        rng = np.random.default_rng(2163)
        exog = add_constant(rng.uniform(0, 1000, 100))
        endog = rng.poisson(np.exp(0.5 + exog[:, 1] / 1000))
        model = GLM(endog, exog, family=sm.families.Poisson())
        alpha = 1e-3
    start = np.zeros(exog.shape[1])
    with np.errstate(all="ignore"):
        with pytest.warns(ConvergenceWarning, match="ridge optimization may") as rec:
            res = model.fit_regularized(
                alpha=alpha, L1_wt=0, start_params=start, opt_method=opt_method
            )
    assert len(rec) == 1
    ngrad = float(re.search(r"\|grad\|=(\S+)", str(rec[0].message)).group(1))

    if opt_method == "newton-cg":
        # the mean, and so the gradient, is not finite at the estimates
        with np.errstate(divide="ignore"):
            mu = 1 / (exog @ res.params)
        assert not np.any(np.isfinite(mu))
        assert np.isnan(ngrad)
    else:
        # the gradient of -llf / n + alpha * |params|**2 / 2 for the log link
        mu = np.exp(exog @ res.params)
        grad = -exog.T @ (endog - mu) / len(endog) + alpha * res.params
        # the message has 6 decimals, which for a norm of about 1e3 is a
        # relative rounding error of at most 5e-10
        assert_allclose(ngrad, np.linalg.norm(grad), rtol=1e-9)


def _regularized_start_case(name, rng):
    # data, family, offset, and for the link: the mean, the score term
    # (y - mu) / (V(mu) g'(mu)) and the weight 1 / (V(mu) g'(mu)**2)
    n = 300
    exog = add_constant(rng.uniform(-1, 1, size=(n, 2)))
    offset = None
    if name == "gamma-inverse":
        mu = 1 / (exog @ [0.5, 0.1, -0.1])
        endog = rng.gamma(3.0, mu / 3.0)
        family = sm.families.Gamma()
        funcs = (lambda e: 1 / e, lambda y, m: m - y, lambda m: m**2)
    elif name == "binomial-log":
        mu = np.exp(exog @ [-1.0, 0.3, -0.2])
        endog = (rng.uniform(size=n) < mu).astype(float)
        family = sm.families.Binomial(sm.families.links.Log())
        funcs = (np.exp, lambda y, m: (y - m) / (1 - m), lambda m: m / (1 - m))
    else:
        if name == "poisson-identity-offset":
            # The mean at zero is the offset, outside of the domain for -5,
            # inside for 1. A start that ignores the offset has a mean of
            # about the true mean plus the average offset, -3.8, which is
            # negative where the offset is -5.
            offset = np.where(rng.uniform(size=n) < 0.8, -5.0, 1.0)
            mu = exog @ [6.0, 0.5, 0.2] + offset
        else:
            mu = exog @ [3.0, 0.5, 0.2]
        endog = rng.poisson(mu).astype(float)
        family = sm.families.Poisson(sm.families.links.Identity())
        funcs = (lambda e: e, lambda y, m: (y - m) / m, lambda m: 1 / m)
    return exog, endog, offset, family, funcs


@pytest.mark.parametrize(
    "name",
    ["gamma-inverse", "binomial-log", "poisson-identity", "poisson-identity-offset"],
)
@pytest.mark.parametrize(
    "kwds, rtol",
    [
        # BFGS stops at a gradient of 1e-5 and slsqp at its accuracy, about
        # 1e-4 relative for the smallest coefficient here
        pytest.param({"L1_wt": 0.0}, 1e-3, id="ridge"),
        pytest.param({"L1_wt": 0.5}, 1e-7, id="elastic_net"),
        pytest.param({"L1_wt": 1.0}, 1e-7, id="lasso"),
        pytest.param({"method": "l1_slsqp"}, 1e-3, id="l1_slsqp"),
    ],
)
def test_regularized_start_outside_domain(name, kwds, rtol):
    # The mean at the default start zero is infinite for the inverse power
    # link of Gamma, 1 for the log link of Binomial and 0 for the identity
    # link of Poisson. Every fit failed there: zeros or nan.
    rng = np.random.default_rng(5413)
    exog, endog, offset, family, funcs = _regularized_start_case(name, rng)
    inverse, score_term, weight = funcs
    with pytest.warns(DomainWarning):
        model = GLM(endog, exog, family=family, offset=offset)
    alpha = 0.01
    res = model.fit_regularized(alpha=alpha, **kwds)

    # Fisher scoring for the minimum of
    # -llf / n + alpha * ((1 - w) * |params|**2 / 2 + w * |params|_1),
    # with the signs of the unpenalized estimates, which none of the
    # penalized estimates changes
    l1_wt = kwds.get("L1_wt", 1.0)
    start = model.fit().params
    sign = np.sign(start)
    params = start.copy()
    n = exog.shape[0]
    linpred_offset = 0.0 if offset is None else offset
    for _ in range(50):
        mu = inverse(exog @ params + linpred_offset)
        grad = exog.T @ score_term(endog, mu) / n
        grad -= alpha * ((1 - l1_wt) * params + l1_wt * sign)
        hess = (exog.T * weight(mu)) @ exog / n + alpha * (1 - l1_wt) * np.eye(3)
        params = params + np.linalg.solve(hess, grad)
    assert_equal(np.sign(params), sign)
    assert_allclose(res.params, params, rtol=rtol)


def _elastic_net_case(name, seed):
    # a model whose link does not respect the domain of the family
    links = sm.families.links
    rng = np.random.default_rng(seed)
    if name == "invgauss-inverse":
        exog = add_constant(rng.standard_normal((100, 2)))
        mu = 1 / np.maximum(exog @ [1.0, 0.5, -0.4], 0.05)
        endog = rng.wald(mu, 3.0)
        family = sm.families.InverseGaussian(links.InversePower())
    elif name == "binomial-log-normal":
        # the least squares start has a mean above 1
        exog = add_constant(rng.standard_normal((100, 2)))
        mu = np.minimum(np.exp(exog @ [-1.0, 0.5, -0.3]), 0.97)
        endog = (rng.uniform(size=100) < mu).astype(float)
        family = sm.families.Binomial(links.Log())
    else:
        exog = add_constant(rng.uniform(-1, 1, size=(100, 2)))
        if name == "binomial-log":
            mu = np.exp(exog @ [-1.0, 0.6, -0.4])
            endog = (rng.uniform(size=100) < mu).astype(float)
            family = sm.families.Binomial(links.Log())
        else:
            endog = rng.poisson(exog @ [2.0, 1.2, -0.7]).astype(float)
            family = sm.families.Poisson(links.Identity())
    with pytest.warns(DomainWarning):
        return GLM(endog, exog, family=family)


def _elastic_net_objective(model, params, alpha, L1_wt):
    # -llf / n + alpha * ((1 - L1_wt) * |params|**2 / 2 + L1_wt * |params|_1),
    # infinite if a mean is outside of the domain
    mu = model.predict(params)
    upper = 1 if isinstance(model.family, sm.families.Binomial) else np.inf
    if not np.all((mu >= 0) & (mu <= upper)):
        return np.inf
    penalty = (1 - L1_wt) * np.sum(params**2) / 2
    penalty += L1_wt * np.sum(np.abs(params))
    return -model.loglike(params, scale=1) / model.nobs + alpha * penalty


def _assert_elastic_net_optimum(model, params, alpha, L1_wt):
    # first order conditions of the minimum, from the gradient of -llf / n
    mu = model.predict(params)
    family = model.family
    score = (model.endog - mu) / (family.variance(mu) * family.link.deriv(mu))
    grad = -model.exog.T @ score / model.nobs + alpha * (1 - L1_wt) * params
    active = params != 0
    assert_allclose(
        grad[active], -alpha * L1_wt * np.sign(params[active]), atol=1e-7
    )
    assert np.all(np.abs(grad[~active]) <= alpha * L1_wt + 1e-7)


def test_elastic_net_domain_warning_once():
    # The coordinate descent repeated the DomainWarning of the link for each
    # of its internal models, about 150 times in this fit
    rng = np.random.default_rng(0)
    exog = add_constant(rng.uniform(0, 1, (200, 3)))
    mu = 1 / (exog @ [0.5, 0.3, 0.2, 0.0])
    endog = rng.gamma(5.0, mu / 5.0)
    with pytest.warns(DomainWarning) as record:
        model = GLM(endog, exog, family=sm.families.Gamma())
    assert len(record) == 1

    # 50 sweeps are not enough, which is warned about once
    with pytest.warns(ConvergenceWarning, match="did not converge") as record:
        res = model.fit_regularized(alpha=0.01, L1_wt=0.5)
    assert len(record) == 1
    assert not res.converged

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit_regularized(alpha=0.01, L1_wt=0.5, maxiter=500)
    assert res.converged
    _assert_elastic_net_optimum(model, res.params, 0.01, 0.5)


@pytest.mark.parametrize(
    "name, seed, alpha, L1_wt",
    [
        ("poisson-identity", 3, 0.02, 0.5),
        ("binomial-log", 2, 0.1, 1.0),
        ("binomial-log", 13, 0.02, 0.5),
    ],
)
def test_elastic_net_step_outside_domain(name, seed, alpha, L1_wt):
    # A step of the coordinate descent left the domain of the family, and the
    # line search raised BracketError
    model = _elastic_net_case(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.fit_regularized(alpha=alpha, L1_wt=L1_wt)
    assert res.converged
    _assert_elastic_net_optimum(model, res.params, alpha, L1_wt)


@pytest.mark.parametrize(
    "name, seed, alpha, L1_wt",
    [
        ("poisson-identity", 5, 0.02, 0.5),
        ("binomial-log", 8, 0.02, 0.5),
        ("binomial-log-normal", 13, 0.02, 0.5),
        # converged, with a negative mean
        ("invgauss-inverse", 1, 0.1, 1.0),
    ],
)
def test_elastic_net_domain_boundary(name, seed, alpha, L1_wt):
    # The minimum is on the boundary of the domain. The estimates stay in the
    # domain and cannot be improved one at a time, but the coordinate descent
    # does not claim that they are the minimum
    model = _elastic_net_case(name, seed)
    with pytest.warns(ConvergenceWarning, match="did not converge") as record:
        res = model.fit_regularized(alpha=alpha, L1_wt=L1_wt)
    assert len(record) == 1
    assert not res.converged
    value = _elastic_net_objective(model, res.params, alpha, L1_wt)
    assert np.isfinite(value)
    steps = np.logspace(-10, 0, 41)
    for k in range(res.params.shape[0]):
        for step in np.r_[-steps, steps]:
            params = res.params.copy()
            params[k] += step
            other = _elastic_net_objective(model, params, alpha, L1_wt)
            assert other >= value - 1e-8


def test_elastic_net_start_params_outside_domain():
    # Estimates outside of the domain of the family are not converged
    model = _elastic_net_case("invgauss-inverse", 1)
    start = np.array([0.0, -0.01, -0.02])
    assert np.any(model.predict(start) < 0)
    # a small L1 penalty, a large one brings the estimates into the domain
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        res = model.fit_regularized(alpha=0.5, L1_wt=0.1, start_params=start)
    assert np.any(model.predict(res.params) < 0)
    assert not res.converged


@pytest.mark.parametrize(
    "kwds",
    [
        pytest.param({"L1_wt": 0.0}, id="ridge"),
        pytest.param({"L1_wt": 0.5}, id="elastic_net"),
    ],
)
def test_regularized_start_zero_inside_domain(kwds):
    # Where the mean at zero is in the domain of the family, here 0 for the
    # identity link of Gaussian, the default start is zero
    rng = np.random.default_rng(5414)
    exog = add_constant(rng.uniform(-1, 1, size=(100, 2)))
    endog = exog @ [3.0, 0.5, 0.2] + rng.standard_normal(100)
    model = GLM(endog, exog)
    res = model.fit_regularized(alpha=0.01, **kwds)
    expected = model.fit_regularized(alpha=0.01, start_params=np.zeros(3), **kwds)
    # the same computation
    assert_allclose(res.params, expected.params, rtol=1e-14)


class TestRegularized:

    def test_regularized(self):

        from .results import glmnet_r_results

        for dtype in "binomial", "poisson":

            cur_dir = Path(__file__).resolve().parent
            data = np.loadtxt(
                Path(cur_dir).joinpath("results", f"enet_{dtype}.csv"),
                delimiter=",",
            )

            endog = data[:, 0]
            exog = data[:, 1:]

            fam = {
                "binomial": sm.families.Binomial,
                "poisson": sm.families.Poisson,
            }[dtype]

            for j in range(9):

                vn = f"rslt_{dtype}_{j:d}"
                r_result = getattr(glmnet_r_results, vn)
                L1_wt = r_result[0]
                alpha = r_result[1]
                params = r_result[2:]

                model = GLM(endog, exog, family=fam())
                sm_result = model.fit_regularized(L1_wt=L1_wt, alpha=alpha)

                # Agreement is OK, see below for further check
                assert_allclose(params, sm_result.params, atol=1e-2, rtol=0.3)

                # The penalized log-likelihood that we are maximizing.
                def plf(params, model, endog, alpha, L1_wt):
                    llf = model.loglike(params) / len(endog)
                    llf = llf - alpha * (
                        (1 - L1_wt) * np.sum(params**2) / 2
                        + L1_wt * np.sum(np.abs(params))
                    )
                    return llf

                # Confirm that we are doing better than glmnet.
                llf_r = plf(params, model, endog, alpha, L1_wt)
                llf_sm = plf(sm_result.params, model, endog, alpha, L1_wt)
                assert_equal(np.sign(llf_sm - llf_r), 1)

    def test_regularized_l1_slsqp_vs_glmnet(self):
        # Mirrors test_regularized, but fits with method="l1_slsqp"
        # wherever the glmnet reference case is a pure lasso fit
        # (L1_wt == 1), which is the only penalty l1_slsqp supports.
        # l1_slsqp should agree with the glmnet reference about as
        # well as elastic_net does, and the two solvers should
        # converge to essentially the same optimum for the same
        # problem.

        from .results import glmnet_r_results

        for dtype in "binomial", "poisson":

            cur_dir = Path(__file__).resolve().parent
            data = np.loadtxt(
                Path(cur_dir).joinpath("results", f"enet_{dtype}.csv"),
                delimiter=",",
            )

            endog = data[:, 0]
            exog = data[:, 1:]

            fam = {
                "binomial": sm.families.Binomial,
                "poisson": sm.families.Poisson,
            }[dtype]

            for j in range(9):

                vn = f"rslt_{dtype}_{j:d}"
                r_result = getattr(glmnet_r_results, vn)
                L1_wt = r_result[0]
                alpha = r_result[1]
                params = r_result[2:]

                if L1_wt != 1:
                    # l1_slsqp only supports the lasso penalty.
                    continue

                model = GLM(endog, exog, family=fam())
                sm_result = model.fit_regularized(
                    method="l1_slsqp", alpha=alpha
                )
                assert sm_result.converged

                enet_result = model.fit_regularized(
                    method="elastic_net", L1_wt=L1_wt, alpha=alpha
                )
                assert enet_result.converged

                # Agreement with glmnet is comparable to elastic_net's.
                assert_allclose(params, sm_result.params, atol=1e-2, rtol=0.3)

                # The two solvers should converge to the same optimum.
                assert_allclose(
                    sm_result.params, enet_result.params,
                    atol=1e-3, rtol=1e-2,
                )

                # The penalized log-likelihood that we are maximizing.
                def plf(params, model, endog, alpha, L1_wt):
                    llf = model.loglike(params) / len(endog)
                    llf = llf - alpha * (
                        (1 - L1_wt) * np.sum(params**2) / 2
                        + L1_wt * np.sum(np.abs(params))
                    )
                    return llf

                # Confirm that we are doing better than glmnet.
                llf_r = plf(params, model, endog, alpha, L1_wt)
                llf_sm = plf(sm_result.params, model, endog, alpha, L1_wt)
                assert_equal(np.sign(llf_sm - llf_r), 1)

    @staticmethod
    def _load_enet_data(dtype):
        cur_dir = Path(__file__).resolve().parent
        file_path = cur_dir / "results" / f"enet_{dtype}.csv"
        data = np.loadtxt(file_path, delimiter=",")
        return data[:, 0], data[:, 1:]

    def test_regularized_l1_slsqp_vs_discrete(self):
        # The l1_slsqp method uses the same solver as the L1
        # fit_regularized of the discrete models, so the results
        # should agree closely.  The discrete models penalize the
        # total log-likelihood while GLM penalizes the average
        # log-likelihood, so alpha is rescaled by nobs.

        for dtype in "binomial", "poisson":
            endog, exog = self._load_enet_data(dtype)
            nobs = len(endog)

            fam = {
                "binomial": sm.families.Binomial,
                "poisson": sm.families.Poisson,
            }[dtype]
            disc_model = {
                "binomial": discrete.Logit,
                "poisson": discrete.Poisson,
            }[dtype]

            for alpha in 0.01, 0.1:
                model = GLM(endog, exog, family=fam())
                sm_result = model.fit_regularized(
                    method="l1_slsqp", alpha=alpha
                )

                disc_result = disc_model(endog, exog).fit_regularized(
                    method="l1", alpha=alpha * nobs, disp=0
                )

                assert_allclose(
                    sm_result.params, disc_result.params, atol=1e-5, rtol=1e-4
                )

    def test_regularized_l1_slsqp_vs_elastic_net(self):
        # elastic_net with L1_wt=1 minimizes the same objective
        # function as l1_slsqp, so the two methods should give
        # similar results.

        for dtype in "binomial", "poisson":
            endog, exog = self._load_enet_data(dtype)

            fam = {
                "binomial": sm.families.Binomial,
                "poisson": sm.families.Poisson,
            }[dtype]

            for alpha in 0.01, 0.1:
                result_l1 = GLM(endog, exog, family=fam()).fit_regularized(
                    method="l1_slsqp", alpha=alpha
                )
                result_enet = GLM(endog, exog, family=fam()).fit_regularized(
                    method="elastic_net", L1_wt=1.0, alpha=alpha
                )

                assert_allclose(
                    result_l1.params, result_enet.params, atol=1e-4, rtol=1e-3
                )

    def test_regularized_l1_slsqp_gaussian(self):
        # Check a family where the scale parameter is estimated, using
        # OLS as the reference, for which coordinate descent lasso is
        # exact.
        from statsmodels.regression.linear_model import OLS

        rs = np.random.RandomState(3423)
        n = 200
        exog = rs.normal(size=(n, 4))
        exog[:, 0] = 1
        lin_pred = np.dot(exog, np.r_[1.0, 0.5, 0.0, -0.5])
        endog = lin_pred + rs.normal(size=n)

        for alpha in 0.01, 0.1:
            result_glm = GLM(endog, exog).fit_regularized(
                method="l1_slsqp", alpha=alpha
            )
            result_ols = OLS(endog, exog).fit_regularized(
                L1_wt=1.0, alpha=alpha
            )

            assert_allclose(
                result_glm.params, result_ols.params, atol=1e-5, rtol=1e-4
            )

    def test_regularized_l1_slsqp_refit(self):
        # refit=True returns an unregularized fit restricted to the
        # variables with non-zero coefficients in the regularized fit.
        endog, exog = self._load_enet_data("binomial")

        result = GLM(endog, exog, family=sm.families.Binomial()).fit_regularized(
            method="l1_slsqp", alpha=0.1, refit=True
        )
        ii = np.flatnonzero(result.params)
        assert 0 < len(ii) < exog.shape[1]

        expected = GLM(
            endog, exog[:, ii], family=sm.families.Binomial()
        ).fit()
        assert_allclose(result.params[ii], expected.params, rtol=1e-8)

    @pytest.mark.parametrize("method", ["elastic_net", "l1_slsqp"])
    def test_regularized_refit_pandas_names(self, method):
        # the refit results were not wrapped, so that the names of the
        # pandas data were lost
        endog, exog = self._load_enet_data("binomial")
        names = [f"x{i}" for i in range(exog.shape[1])]
        exog = pd.DataFrame(exog, columns=names)
        endog = pd.Series(endog, name="y")
        model = GLM(endog, exog, family=sm.families.Binomial())
        result = model.fit_regularized(method=method, alpha=0.1, refit=True)
        ii = np.flatnonzero(result.params)
        assert 0 < len(ii) < exog.shape[1]

        expected = GLM(endog, exog.iloc[:, ii], family=sm.families.Binomial()).fit()
        assert isinstance(result.params, pd.Series)
        assert list(result.params.index) == names
        assert list(result.bse.index) == names
        assert_allclose(result.params.iloc[ii], expected.params, rtol=1e-8)
        assert_allclose(result.bse.iloc[ii], expected.bse, rtol=1e-8)
        assert_allclose(result.fittedvalues, model.predict(result.params), rtol=1e-12)
        assert list(result.fittedvalues.index) == list(endog.index)

    def test_regularized_start_params_list(self):
        # a list start_params raised TypeError with method="elastic_net",
        # and integer starting values gave integer estimates
        endog, exog = self._load_enet_data("binomial")
        k = exog.shape[1]
        model = GLM(endog, exog, family=sm.families.Binomial())
        expected = model.fit_regularized(alpha=0.05, L1_wt=0.5)
        result = model.fit_regularized(alpha=0.05, L1_wt=0.5, start_params=[0] * k)
        assert_allclose(result.params, expected.params, rtol=1e-12)
        result = model.fit_regularized(
            alpha=0.05, L1_wt=0.5, start_params=tuple(np.ones(k))
        )
        # the same minimum from another start, to the convergence tolerance
        assert_allclose(result.params, expected.params, rtol=1e-6, atol=1e-8)
        with pytest.raises(ValueError, match="start_params is required to have"):
            model.fit_regularized(alpha=0.05, start_params=np.zeros(k - 1))

    def test_regularized_l1_slsqp_no_convergence_warns(self):
        from statsmodels.tools.sm_exceptions import ConvergenceWarning

        endog, exog = self._load_enet_data("binomial")

        model = GLM(endog, exog, family=sm.families.Binomial())
        with pytest.warns(ConvergenceWarning):
            model.fit_regularized(method="l1_slsqp", alpha=0.1, maxiter=1)

    def test_regularized_method_errors(self):
        endog, exog = self._load_enet_data("binomial")

        model = GLM(endog, exog, family=sm.families.Binomial())
        with pytest.raises(ValueError, match="method"):
            model.fit_regularized(method="l1", alpha=0.1)
        with pytest.raises(ValueError, match="L1_wt must be 1"):
            model.fit_regularized(method="l1_slsqp", L1_wt=0.5, alpha=0.1)

        # An invalid method must be rejected even when L1_wt == 0, i.e.
        # the method must be validated before the L1_wt == 0 shortcut to
        # ridge regression is taken.
        with pytest.raises(ValueError, match="method"):
            model.fit_regularized(method="l1", L1_wt=0, alpha=0.1)

        # l1_slsqp only supports the lasso penalty, so L1_wt=0 must not
        # be silently redirected to a ridge fit.
        with pytest.raises(ValueError, match="L1_wt must be 1"):
            model.fit_regularized(method="l1_slsqp", L1_wt=0, alpha=0.1)

    def test_regularized_elastic_net_ridge_shortcut(self):
        # method="elastic_net" with L1_wt=0 is still handled by the
        # ridge shortcut.
        from statsmodels.base.elastic_net import RegularizedResultsWrapper

        endog, exog = self._load_enet_data("binomial")

        model = GLM(endog, exog, family=sm.families.Binomial())
        result = model.fit_regularized(
            method="elastic_net", L1_wt=0, alpha=0.1
        )
        assert isinstance(result, RegularizedResultsWrapper)

    def test_regularized_l1_slsqp_fit_history_iteration(self):
        # The "iteration" count in fit_history must reflect the actual
        # number of iterations performed by the solver, and must never
        # exceed maxiter.  l1_slsqp reports an already 1-indexed
        # iteration count from scipy, unlike elastic_net's zero-indexed
        # sweep counter, so the two need different bookkeeping to both
        # respect maxiter.
        from statsmodels.tools.sm_exceptions import ConvergenceWarning

        endog, exog = self._load_enet_data("binomial")

        model = GLM(endog, exog, family=sm.families.Binomial())
        # maxiter=1 forces the non-convergence
        with pytest.warns(ConvergenceWarning, match="Regularized fitting did not"):
            result = model.fit_regularized(
                method="l1_slsqp", alpha=0.1, maxiter=1, refit=True
            )
        assert result.fit_history["iteration"] <= 1

        model = GLM(endog, exog, family=sm.families.Binomial())
        with pytest.warns(ConvergenceWarning, match="Regularized fitting did not"):
            result = model.fit_regularized(
                method="elastic_net", L1_wt=1.0, alpha=0.1, maxiter=1,
                refit=True,
            )
        assert result.fit_history["iteration"] <= 1

    def test_regularized_elastic_net_method_alias(self):
        # "coord_descent" and "elastic_net" are accepted as synonyms by
        # the shared fit_elasticnet helper.
        from statsmodels.base.elastic_net import fit_elasticnet

        endog, exog = self._load_enet_data("binomial")
        model = GLM(endog, exog, family=sm.families.Binomial())

        result_a = fit_elasticnet(model, method="coord_descent", alpha=0.1)
        result_b = fit_elasticnet(model, method="elastic_net", alpha=0.1)

        assert_allclose(result_a.params, result_b.params)


class TestConvergence:
    @classmethod
    def setup_class(cls):
        """
        Test Binomial family with canonical logit link using star98 dataset.
        """
        from statsmodels.datasets.star98 import load

        data = load()
        data.exog = add_constant(data.exog, prepend=False)
        cls.model = GLM(data.endog, data.exog, family=sm.families.Binomial())

    def _when_converged(
        self, atol=1e-8, rtol=0, tol_criterion="deviance", *, result=None
    ):
        for i, _ in enumerate(result.fit_history[tol_criterion]):
            orig = result.fit_history[tol_criterion][i]
            new = result.fit_history[tol_criterion][i + 1]
            if np.allclose(orig, new, atol=atol, rtol=rtol):
                return i
        raise ValueError("CONVERGENCE CHECK: It seems this doens't converge!")

    def test_convergence_atol_only(self):
        atol = 1e-8
        rtol = 0
        result = self.model.fit(atol=atol, rtol=rtol)
        expected_iterations = self._when_converged(atol=atol, rtol=rtol, result=result)
        actual_iterations = result.fit_history["iteration"]
        # Note the first value is the list is np.inf. The second value
        # is the initial guess based off of start_params or the
        # estimate thereof. The third value (index = 2) is the actual "first
        # iteration"
        assert_equal(expected_iterations, actual_iterations)
        assert_equal(len(result.fit_history["deviance"]) - 2, actual_iterations)

    def test_convergence_rtol_only(self):
        atol = 0
        rtol = 1e-8
        model = copy.copy(self.model)
        result = model.fit(atol=atol, rtol=rtol)
        expected_iterations = self._when_converged(atol=atol, rtol=rtol, result=result)
        actual_iterations = result.fit_history["iteration"]
        # Note the first value is the list is np.inf. The second value
        # is the initial guess based off of start_params or the
        # estimate thereof. The third value (index = 2) is the actual "first
        # iteration"
        assert_equal(expected_iterations, actual_iterations)
        assert_equal(len(result.fit_history["deviance"]) - 2, actual_iterations)

    def test_convergence_atol_rtol(self):
        atol = 1e-8
        rtol = 1e-8
        model = copy.copy(self.model)
        result = model.fit(atol=atol, rtol=rtol)
        expected_iterations = self._when_converged(atol=atol, rtol=rtol, result=result)
        actual_iterations = result.fit_history["iteration"]
        # Note the first value is the list is np.inf. The second value
        # is the initial guess based off of start_params or the
        # estimate thereof. The third value (index = 2) is the actual "first
        # iteration"
        assert_equal(expected_iterations, actual_iterations)
        assert_equal(len(result.fit_history["deviance"]) - 2, actual_iterations)

    def test_convergence_atol_only_params(self):
        atol = 1e-8
        rtol = 0
        # Copy model since fit is not thread-safe
        model = copy.copy(self.model)
        result = model.fit(atol=atol, rtol=rtol, tol_criterion="params")
        expected_iterations = self._when_converged(
            atol=atol, rtol=rtol, tol_criterion="params", result=result
        )
        actual_iterations = result.fit_history["iteration"]
        # Note the first value is the list is np.inf. The second value
        # is the initial guess based off of start_params or the
        # estimate thereof. The third value (index = 2) is the actual "first
        # iteration"
        assert_equal(expected_iterations, actual_iterations)
        assert_equal(len(result.fit_history["deviance"]) - 2, actual_iterations)

    def test_convergence_rtol_only_params(self):
        atol = 0
        rtol = 1e-8
        # Copy model since fit is not thread-safe
        model = copy.copy(self.model)
        result = model.fit(atol=atol, rtol=rtol, tol_criterion="params")
        expected_iterations = self._when_converged(
            atol=atol, rtol=rtol, tol_criterion="params", result=result
        )
        actual_iterations = result.fit_history["iteration"]
        # Note the first value is the list is np.inf. The second value
        # is the initial guess based off of start_params or the
        # estimate thereof. The third value (index = 2) is the actual "first
        # iteration"
        assert_equal(expected_iterations, actual_iterations)
        assert_equal(len(result.fit_history["deviance"]) - 2, actual_iterations)

    def test_convergence_atol_rtol_params(self):
        atol = 1e-8
        rtol = 1e-8
        model = copy.copy(self.model)
        result = model.fit(atol=atol, rtol=rtol, tol_criterion="params")
        expected_iterations = self._when_converged(
            atol=atol, rtol=rtol, tol_criterion="params", result=result
        )
        actual_iterations = result.fit_history["iteration"]
        # Note the first value is the list is np.inf. The second value
        # is the initial guess based off of start_params or the
        # estimate thereof. The third value (index = 2) is the actual "first
        # iteration"
        assert_equal(expected_iterations, actual_iterations)
        assert_equal(len(result.fit_history["deviance"]) - 2, actual_iterations)


def test_poisson_deviance():
    # see #3355 missing term in deviance if resid_response.sum() != 0
    rs = np.random.RandomState(123987)
    nobs, k_vars = 50, 3 - 1
    x = sm.add_constant(rs.randn(nobs, k_vars))

    mu_true = np.exp(x.sum(1))
    y = rs.poisson(mu_true, size=nobs)

    mod = sm.GLM(y, x[:, :], family=sm.genmod.families.Poisson())
    res = mod.fit()

    d_i = res.resid_deviance
    d = res.deviance
    lr = (
        mod.family.loglike(y, y + 1e-20) - mod.family.loglike(y, res.fittedvalues)
    ) * 2

    assert_allclose(d, (d_i**2).sum(), rtol=1e-12)
    assert_allclose(d, lr, rtol=1e-12)

    # case without constant, resid_response.sum() != 0
    mod_nc = sm.GLM(y, x[:, 1:], family=sm.genmod.families.Poisson())
    res_nc = mod_nc.fit()

    d_i = res_nc.resid_deviance
    d = res_nc.deviance
    lr = (
        mod.family.loglike(y, y + 1e-20) - mod.family.loglike(y, res_nc.fittedvalues)
    ) * 2

    assert_allclose(d, (d_i**2).sum(), rtol=1e-12)
    assert_allclose(d, lr, rtol=1e-12)


def test_non_invertible_hessian_fails_summary():
    # Test when the hessian fails the summary is still available.
    data = cpunish.load_pandas()

    data.endog[:] = 1
    with warnings.catch_warnings():
        # we filter DomainWarning, the convergence problems
        # and warnings in summary
        warnings.simplefilter("ignore")
        mod = sm.GLM(data.endog, data.exog, family=sm.families.Gamma())
        res = mod.fit(maxiter=1, method="bfgs", max_start_irls=0)
        res.summary()


@pytest.mark.parametrize("scale", [None, "X2", "dev", 2.5])
@pytest.mark.parametrize("family", ["poisson", "gaussian", "gamma"])
def test_glm_fit_cov_p_fallback_on_linalg_error(family, scale):
    # GH-9776: when np.linalg.inv raises LinAlgError the non-IRLS fit path
    # must fall back to rslt.normalized_cov_params rather than None. It is
    # computed with scale = 1 and must not be divided by the scale.
    from unittest.mock import patch

    from numpy.linalg import LinAlgError as _LinAlgError

    rng = np.random.default_rng(9776)
    exog = np.column_stack((np.ones(80), rng.normal(size=(80, 2))))
    mean = np.exp(exog @ [0.3, 0.3, -0.2])
    if family == "poisson":
        endog, sm_family = rng.poisson(mean), sm.families.Poisson()
    elif family == "gaussian":
        endog = exog @ [1, 1, 1] + 3 * rng.normal(size=80)
        sm_family = sm.families.Gaussian()
    else:
        endog = mean * rng.gamma(4, 1 / 4, size=80)
        sm_family = sm.families.Gamma(sm.families.links.Log())
    mod = sm.GLM(endog, exog, family=sm_family)
    kwds = {"method": "bfgs", "max_start_irls": 0, "disp": False, "scale": scale}
    expected = mod.fit(**kwds)

    with patch("numpy.linalg.inv", side_effect=_LinAlgError("singular")):
        with pytest.warns(HessianInversionWarning, match="Inverting hessian"):
            res = mod.fit(**kwds)

    # LikelihoodModel.fit computes normalized_cov_params without inv; the
    # fallback must propagate that value instead of discarding it.
    assert_allclose(res.scale, expected.scale, rtol=1e-12)
    assert_allclose(res.cov_params(), expected.cov_params(), rtol=1e-6)


def test_int_scale():
    # GH-6627, make sure it works with int scale
    data = longley.load()
    mod = GLM(data.endog, data.exog, family=sm.families.Gaussian())
    res = mod.fit(scale=1)
    assert isinstance(res.params, pd.Series)
    assert type(res.scale) is float


def test_invalid_scale_string_raises():
    # scale may be a float/int, None, or one of the strings "X2"/"dev"
    # (case-insensitively); anything else must be rejected. Numeric scale
    # is unaffected, see test_int_scale above.
    data = longley.load()
    mod = GLM(data.endog, data.exog, family=sm.families.Gaussian())
    with pytest.raises(ValueError, match="scale"):
        mod.fit(scale="not-a-scale")


def test_predict_invalid_which_raises():
    data = longley.load()
    mod = GLM(data.endog, data.exog, family=sm.families.Gaussian())
    res = mod.fit()
    with pytest.raises(ValueError, match="which"):
        res.predict(which="not-a-real-option")


@pytest.mark.parametrize(
    "scaletype, match",
    [("not-a-scale", "scaletype"), ([2.0], "not understood")],
    ids=["str", "list"],
)
def test_estimate_scale_invalid_scaletype_raises(scaletype, match):
    # scaletype is a public, documented attribute that can be set directly
    # (not only through fit's validated `scale` argument), so
    # estimate_scale must independently validate it.
    data = longley.load()
    mod = GLM(data.endog, data.exog, family=sm.families.Gaussian())
    res = mod.fit()
    mod.scaletype = scaletype
    with pytest.raises(ValueError, match=match):
        mod.estimate_scale(res.fittedvalues)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_int_exog(dtype):
    # GH-6627, make use of floats internally
    count1, n1, count2, n2 = 60, 51477.5, 30, 54308.7
    y = [count1, count2]
    x = np.asarray([[1, 1], [1, 0]]).astype(dtype)
    exposure = np.asarray([n1, n2])
    mod = GLM(y, x, exposure=exposure, family=sm.families.Poisson())
    res = mod.fit(method="bfgs", max_start_irls=0)
    assert isinstance(res.params, np.ndarray)


def test_glm_bic(iris):
    X = np.c_[np.ones(100), iris[50:, :4]]
    y = np.array(iris)[50:, 4].astype(np.int32)
    y -= 1
    model = GLM(y, X, family=sm.families.Binomial()).fit()
    # 34.9244 is what glm() of R yields
    assert_almost_equal(model.bic, 34.9244, decimal=3)
    assert_almost_equal(model.bic_llf, 34.9244, decimal=3)
    assert_almost_equal(model.bic, model.bic_llf, decimal=3)


def test_pseudo_rsquared_kind(iris):
    X = np.c_[np.ones(100), iris[50:, :4]]
    y = np.array(iris)[50:, 4] - 1
    res = GLM(y, X, family=sm.families.Binomial()).fit()
    cox_snell = 1 - np.exp(2 * (res.llnull - res.llf) / 100)
    mcfadden = 1 - res.llf / res.llnull
    for kind in ["cs", "CS", "lr", "cox-snell"]:
        assert_allclose(res.pseudo_rsquared(kind=kind), cox_snell, rtol=1e-12)
    for kind in ["mcf", "McFadden"]:
        assert_allclose(res.pseudo_rsquared(kind=kind), mcfadden, rtol=1e-12)
    with pytest.raises(ValueError, match="only McFadden and Cox-Snell"):
        res.pseudo_rsquared(kind="nagelkerke")


@pytest.mark.parametrize("offset", [False, True], ids=["no offset", "offset"])
def test_null_model_drops_penalization(offset):
    # GLMGam adds the penalization to the init keywords of the model. The null
    # model is the unpenalized GLM with a constant, offset and exposure.
    from statsmodels.gam.api import BSplines, GLMGam

    rng = np.random.default_rng(2515)
    n = 200
    x = rng.uniform(-2, 2, n)
    off = rng.normal(scale=0.3, size=n) if offset else np.zeros(n)
    endog = rng.poisson(np.exp(0.3 + np.sin(x) + off))
    kwds = {"offset": off} if offset else {}
    smoother = BSplines(x, df=6, degree=3)
    res = GLMGam(
        endog,
        np.ones((n, 1)),
        smoother=smoother,
        alpha=1.0,
        family=sm.families.Poisson(),
        **kwds,
    ).fit()
    with warnings.catch_warnings():
        # the GLM of the null model does not get the penalization keywords
        warnings.simplefilter("error")
        null_fitted = res.null
    # the Poisson MLE of the constant solves sum(endog) = sum(exp(b + off))
    null = np.exp(np.log(endog.sum() / np.exp(off).sum()) + off)
    assert_allclose(null_fitted, null, rtol=1e-10)
    deviance = 2 * np.sum(special.xlogy(endog, endog / null) - (endog - null))
    assert_allclose(res.null_deviance, deviance, rtol=1e-10)
    assert_allclose(res.llnull, stats.poisson.logpmf(endog, null).sum(), rtol=1e-10)


def test_output_exposure_null():
    # GH 6953

    x0 = [np.sin(i / 20) + 2 for i in range(1000)]
    rs = np.random.RandomState(0)
    # Variable exposures for each observation
    exposure = rs.randint(100, 200, size=1000)
    y = [np.sum(rs.poisson(x, size=e)) for x, e in zip(x0, exposure, strict=True)]
    x = add_constant(x0)

    model = GLM(endog=y, exog=x, exposure=exposure, family=sm.families.Poisson()).fit()
    null_model = GLM(
        endog=y, exog=x[:, 0], exposure=exposure, family=sm.families.Poisson()
    ).fit()
    null_model_without_exposure = GLM(
        endog=y, exog=x[:, 0], family=sm.families.Poisson()
    ).fit()
    assert_allclose(model.llnull, null_model.llf)
    # Check that they are different
    assert np.abs(null_model_without_exposure.llf - model.llnull) > 1


@pytest.mark.parametrize("kind", ["offset", "exposure", "scalar_exposure"])
def test_get_distribution_offset_exposure(kind):
    # The offset and exposure of the new observations were passed to
    # Results.predict by position, as transform and exposure
    rng = np.random.default_rng(3074)
    nobs = 200
    exog = add_constant(rng.normal(size=nobs))
    pop = rng.uniform(1000, 5000, size=nobs)
    endog = rng.poisson(pop * np.exp(-6 + 0.3 * exog[:, 1]))
    exog_new = add_constant(np.array([-1.0, 0.0, 1.0]))
    pop_new = np.array([2000.0, 3000.0, 4000.0])
    if kind == "offset":
        kwds, kwds_new = {"offset": np.log(pop)}, {"offset": np.log(pop_new)}
    elif kind == "exposure":
        kwds, kwds_new = {"exposure": pop}, {"exposure": pop_new}
    else:
        pop_new = 2500.0
        kwds, kwds_new = {"exposure": pop}, {"exposure": pop_new}
    res = GLM(endog, exog, family=sm.families.Poisson(), **kwds).fit()

    distr = res.get_distribution(exog=exog_new, **kwds_new)
    mean = pop_new * np.exp(exog_new @ res.params)
    assert_allclose(distr.mean(), mean, rtol=1e-12)
    assert_allclose(distr.mean(), res.predict(exog_new, **kwds_new), rtol=1e-12)


@pytest.mark.parametrize("n_trials", [1, 4])
def test_get_distribution_offset_binomial(n_trials):
    # A link other than log: the offset is added to the linear predictor
    rng = np.random.default_rng(3081)
    nobs = 300
    exog = add_constant(rng.normal(size=nobs))
    offset = rng.uniform(-1, 1, size=nobs)
    prob = special.expit(-0.5 + 0.8 * exog[:, 1] + offset)
    endog = rng.binomial(1, prob)
    exog_new = add_constant(np.array([-1.0, 0.0, 1.0]))
    offset_new = np.array([-0.5, 0.25, 1.0])
    res = GLM(endog, exog, family=sm.families.Binomial(), offset=offset).fit()

    distr = res.get_distribution(exog=exog_new, offset=offset_new, n_trials=n_trials)
    prob_new = special.expit(exog_new @ res.params + offset_new)
    assert_allclose(distr.mean(), n_trials * prob_new, rtol=1e-12)
    assert_allclose(distr.var(), n_trials * prob_new * (1 - prob_new), rtol=1e-12)


def test_get_distribution_formula_exog():
    # exog is the design matrix also for formula models: the formula is not
    # applied to it, as before exposure and offset were passed by keyword
    rng = np.random.default_rng(3080)
    nobs = 100
    data = pd.DataFrame({"z": rng.uniform(1, 10, size=nobs)})
    pop = rng.uniform(1000, 5000, size=nobs)
    data["y"] = rng.poisson(pop * np.exp(-6 + 0.3 * np.log(data["z"])))
    mod = GLM.from_formula(
        "y ~ np.log(z)", data, family=sm.families.Poisson(), exposure=pop
    )
    res = mod.fit()

    distr = res.get_distribution(exog=res.model.exog[:3], exposure=pop[:3])
    assert_allclose(distr.mean(), res.fittedvalues[:3], rtol=1e-12)


def test_qaic():

    # Example from documentation of R package MuMIn
    ldose = np.concatenate((np.arange(6), np.arange(6)))
    sex = ["M"] * 6 + ["F"] * 6
    numdead = [10, 4, 9, 12, 18, 20, 0, 2, 6, 10, 12, 16]
    df = pd.DataFrame({"ldose": ldose, "sex": sex, "numdead": numdead})
    df["numalive"] = 20 - df["numdead"]
    df["SF"] = df["numdead"]

    y = df[["numalive", "numdead"]].values
    mgr = FormulaManager()
    x = mgr.get_matrices("sex*ldose", data=df)
    m = GLM(y, x, family=sm.families.Binomial())
    r = m.fit()
    scale = 2.412699
    qaic = r.info_criteria(crit="qaic", scale=scale)

    # R gives 31.13266 because it uses a df that is 1 greater,
    # presumably because they count the scale parameter in df.
    # This won't matter when comparing models by differencing
    # QAICs.
    # Binomial doesn't have a scale parameter, so adding +1 is not correct.
    assert_allclose(qaic, 29.13266, rtol=1e-5, atol=1e-5)
    qaic1 = r.info_criteria(crit="qaic", scale=scale, dk_params=1)
    assert_allclose(qaic1, 31.13266, rtol=1e-5, atol=1e-5)


def test_qaic_family_with_scale_warns():
    rng = np.random.default_rng(2750)
    exog = add_constant(rng.standard_normal((60, 2)))
    endog = rng.gamma(2.0, np.exp(exog @ [0.5, 0.2, -0.2]) / 2.0)
    res = GLM(endog, exog, family=sm.families.Gamma(sm.families.links.Log())).fit()
    scale = 0.7
    with pytest.warns(UserWarning, match="QAIC is only valid for Binomial"):
        qaic = res.info_criteria("qaic", scale=scale)
    # the log-likelihood with scale 1 is that of the exponential distribution
    llf1 = stats.expon.logpdf(endog, scale=res.fittedvalues).sum()
    assert_allclose(qaic, -2 * llf1 / scale + 2 * 3, rtol=1e-12)


@pytest.mark.parametrize("crit", ["aicc", "hqic", "qic", ""])
def test_info_criteria_unknown_crit_raises(crit):
    # an unknown criterion returned None before
    rng = np.random.default_rng(2751)
    exog = add_constant(rng.standard_normal((60, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.2, -0.2]))
    res = GLM(endog, exog, family=sm.families.Poisson()).fit()
    llf = stats.poisson.logpmf(endog, res.fittedvalues).sum()
    # the name is case-insensitive
    assert_allclose(res.info_criteria("AIC"), -2 * llf + 2 * 3, rtol=1e-12)
    assert_allclose(res.info_criteria("Bic"), -2 * llf + 3 * np.log(60), rtol=1e-12)
    with pytest.raises(ValueError, match="crit must be one of"):
        res.info_criteria(crit)


def test_tweedie_score():

    rs = np.random.RandomState(3242)
    n = 500
    x = rs.normal(size=(n, 4))
    lpr = np.dot(x, np.r_[1, -1, 0, 0.5])
    mu = np.exp(lpr)

    p0 = 1.5
    lam = 10 * mu ** (2 - p0) / (2 - p0)
    alp = (2 - p0) / (p0 - 1)
    bet = 10 * mu ** (1 - p0) / (p0 - 1)
    y = np.empty(n)
    N = rs.poisson(lam)
    for i in range(n):
        y[i] = rs.gamma(alp, 1 / bet[i], N[i]).sum()

    for eql in [True, False]:
        for p in [1, 1.5, 2]:
            fam = sm.families.Tweedie(var_power=p, eql=eql)
            model = GLM(y, x, family=fam)
            result = model.fit()

            pa = result.params + 0.2 * rs.normal(size=result.params.size)

            from functools import partial

            ngrad = approx_fprime_cs(pa, partial(model.loglike, scale=1))
            agrad = model.score(pa, scale=1)
            assert_allclose(ngrad, agrad, atol=1e-8, rtol=1e-8)
            nhess = approx_hess_cs(pa, partial(model.loglike, scale=1))
            ahess = model.hessian(pa, scale=1)
            assert_allclose(nhess, ahess, atol=5e-8, rtol=5e-8)


def test_names():
    """
    Test the name properties if using a pandas series.

    They should not be the defaults if the series has a name.

    Don't care about the data here, only testing the name properties.
    """
    y = pd.Series([0, 1], name="endog_not_default")
    x = pd.DataFrame({"a": [1, 1], "b": [1, 0]})
    exposure = pd.Series([1, 1], name="exposure_not_default")
    freq_weights = pd.Series([0, 0], name="freq_weights_not_default")
    offset = pd.Series([0, 0], name="offset_not_default")
    var_weights = pd.Series([0, 0], name="var_weights_not_default")

    model = GLM(
        endog=y,
        exog=x,
        exposure=exposure,
        freq_weights=freq_weights,
        offset=offset,
        var_weights=var_weights,
        family=sm.families.Tweedie(),
    )
    assert model.offset_name == "offset_not_default"
    assert model.exposure_name == "exposure_not_default"
    assert model.freq_weights_name == "freq_weights_not_default"
    assert model.var_weights_name == "var_weights_not_default"
    assert model.endog_names == "endog_not_default"
    assert model.exog_names == ["a", "b"]


def test_names_default():
    """
    Test the name properties if using a numpy arrays.

    Don't care about the data here, only testing the name properties.
    """
    y = np.array([0, 1])
    x = np.array(
        [
            [
                1,
                1,
            ],
            [1, 0],
        ]
    )
    exposure = np.array([1, 1])
    freq_weights = np.array([0, 0])
    offset = np.array([0, 0])
    var_weights = np.array([0, 0])

    model = GLM(
        endog=y,
        exog=x,
        exposure=exposure,
        freq_weights=freq_weights,
        offset=offset,
        var_weights=var_weights,
        family=sm.families.Tweedie(),
    )
    assert model.offset_name == "offset"
    assert model.exposure_name == "exposure"
    assert model.freq_weights_name == "freq_weights"
    assert model.var_weights_name == "var_weights"
    assert model.endog_names == "y"
    assert model.exog_names == ["const", "x1"]


def test_glm_summary2_method():
    nobs, k_vars = 50, 4
    rs = np.random.RandomState(987126)
    x = rs.randn(nobs, k_vars - 1)
    exog = add_constant(x, has_constant="add")
    y = exog.sum(1) + rs.randn(nobs)

    mod = GLM(y, exog)
    res1 = mod.fit()
    res_g1 = mod.fit(start_params=res1.params, method="bfgs")
    summ = res_g1.summary2()
    assert re.compile(r"Method:\s+bfgs").findall(str(summ))


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    data = longley.load()
    data.endog = np.require(data.endog, requirements="W")
    data.exog = np.require(data.exog, requirements="W")
    data.exog = add_constant(data.exog, prepend=False)
    res = GLM(data.endog, data.exog, family=sm.families.Gaussian()).fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_pickle_014_model_with_weights():
    # Models pickled by statsmodels 0.14 lack the attributes that GLM.__init__
    # sets since 0.15.0, and offset and exposure when they were not given
    import pickle

    rng = np.random.default_rng(448)
    n = 80
    exog = add_constant(rng.standard_normal((n, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.2, -0.3]))
    freq_weights = rng.integers(1, 4, size=n).astype(float)
    var_weights = rng.uniform(0.5, 2.0, size=n)
    mod = GLM(
        endog,
        exog,
        family=sm.families.Poisson(),
        freq_weights=freq_weights,
        var_weights=var_weights,
    )
    res = mod.fit(method="newton")
    hessian = mod.hessian(res.params)
    new_attributes = [
        "_has_offset",
        "_has_exposure",
        "_offset_name",
        "_exposure_name",
        "_freq_weights_name",
        "_var_weights_name",
        "_optim_hessian",
        "_tmp_like_exog",
        "offset",
        "exposure",
    ]
    for name in new_attributes:
        del mod.__dict__[name]
    mod2 = pickle.loads(pickle.dumps(mod))
    assert mod2.offset is None
    assert mod2.exposure is None
    assert mod2.freq_weights_name is None
    assert mod2.var_weights_name is None
    # the weights are used as before, the Hessian works on the new buffer
    assert_allclose(mod2.hessian(res.params), hessian, rtol=1e-13)
    res2 = mod2.fit(method="newton")
    assert_allclose(res2.params, res.params, rtol=1e-10)
    assert_allclose(res2.bse, res.bse, rtol=1e-10)

    # results pickled after remove_data, predict needs the new exog
    res2.remove_data()
    for name in new_attributes:
        res2.model.__dict__.pop(name, None)
    res3 = pickle.loads(pickle.dumps(res2))
    assert res3.model.exog is None
    exog_new = add_constant(rng.standard_normal((5, 2)))
    assert_allclose(
        res3.predict(exog_new), np.exp(exog_new @ res.params), rtol=1e-10
    )


def test_glm_get_margeff():
    # GLMResults.get_margeff is exported but had no direct test coverage
    # (only GEEResults.get_margeff, a different implementation, was
    # exercised). With the identity link, dy/dx reduces exactly to the
    # coefficient, giving a closed-form check.
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=(n, 2))
    exog = add_constant(x)
    beta = np.array([0.5, 1.2, -0.7])
    endog = exog @ beta + rng.normal(size=n) * 0.1

    res = GLM(endog, exog, family=sm.families.Gaussian()).fit()

    # dy/dx for the identity link is exactly the fitted coefficient, not
    # merely close to the true data-generating beta.
    me = res.get_margeff()
    assert_allclose(me.margeff, res.params[1:], rtol=1e-10)

    me_mean = res.get_margeff(at="mean")
    assert_allclose(me_mean.margeff, res.params[1:], rtol=1e-10)

    # With a log link, dy/dx = mu * beta at each observation; the "overall"
    # (average) effect must match the mean of that closed-form expression.
    endog_pos = np.exp(endog * 0.05)
    res_log = GLM(
        endog_pos, exog, family=sm.families.Gaussian(sm.families.links.Log())
    ).fit()
    me_log = res_log.get_margeff()
    manual = np.mean(
        res_log.fittedvalues[:, None] * res_log.params[1:], axis=0
    )
    assert_allclose(me_log.margeff, manual, rtol=1e-10)


@pytest.fixture(scope="module")
def logit_margeff_data():
    # a continuous, a binary and a count regressor
    rng = np.random.default_rng(781)
    n = 300
    exog = np.column_stack(
        [
            np.ones(n),
            rng.standard_normal(n),
            (rng.standard_normal(n) > 0).astype(float),
            rng.poisson(2.0, size=n).astype(float),
        ]
    )
    prob = 1 / (1 + np.exp(-(exog @ [0.1, 0.5, -0.4, 0.2])))
    endog = (rng.uniform(size=n) < prob).astype(float)
    res_glm = GLM(endog, exog, family=sm.families.Binomial()).fit()
    res_logit = discrete.Logit(endog, exog).fit(disp=0)
    return res_glm, res_logit


@pytest.mark.parametrize("at", ["overall", "mean"])
@pytest.mark.parametrize(
    "method, dummy, count",
    [
        ("dydx", False, False),
        ("eyex", False, False),
        ("dyex", False, False),
        ("eydx", False, False),
        ("dydx", True, False),
        ("dydx", False, True),
        ("eydx", True, True),
    ],
)
def test_glm_get_margeff_matches_logit(logit_margeff_data, at, method, dummy, count):
    # GLM with the logit link and Logit compute marginal effects separately
    res_glm, res_logit = logit_margeff_data
    me_glm = res_glm.get_margeff(at=at, method=method, dummy=dummy, count=count)
    me_logit = res_logit.get_margeff(at=at, method=method, dummy=dummy, count=count)
    assert_allclose(me_glm.margeff, me_logit.margeff, rtol=1e-10)
    # the covariance of the IRLS and the Newton fit agree to about 1e-9
    assert_allclose(me_glm.margeff_se, me_logit.margeff_se, rtol=1e-6)


@pytest.fixture(scope="module")
def freq_weights_margeff_data():
    # a continuous, a binary and a count regressor, with a few zero weights
    rng = np.random.default_rng(20261224)
    n = 80
    exog = np.column_stack(
        [
            np.ones(n),
            # rounded, so that the median is at ties too
            np.round(rng.normal(3, 1, size=n), 1),
            (rng.uniform(size=n) < 0.5).astype(float),
            rng.poisson(2.0, size=n).astype(float),
        ]
    )
    mean = np.exp(exog @ [-0.6, 0.3, -0.4, 0.1])
    # intp: np.repeat needs counts that safely cast to intp (int32 on wasm32)
    freq_weights = rng.integers(0, 5, size=n).astype(np.intp)
    idx = np.repeat(np.arange(n), freq_weights)
    results = {}
    for name, family, endog in [
        ("poisson", sm.families.Poisson(), rng.poisson(mean)),
        (
            "probit",
            sm.families.Binomial(sm.families.links.Probit()),
            (rng.uniform(size=n) < mean / (1 + mean)).astype(float),
        ),
    ]:
        res = GLM(endog, exog, family=family, freq_weights=freq_weights).fit(tol=1e-13)
        res_repeated = GLM(endog[idx], exog[idx], family=family).fit(tol=1e-13)
        results[name] = (res, res_repeated)
    return results


@pytest.mark.filterwarnings("error:.*weights are not taken into account:UserWarning")
@pytest.mark.parametrize("name", ["poisson", "probit"])
@pytest.mark.parametrize("atexog", [None, {1: 2.5}])
@pytest.mark.parametrize(
    "at, method, discrete_effects",
    [
        ("overall", "dydx", False),
        ("overall", "eyex", False),
        ("overall", "dyex", False),
        ("overall", "eydx", False),
        ("overall", "dydx", True),
        ("overall", "eydx", True),
        ("mean", "dydx", False),
        ("mean", "eyex", False),
        ("mean", "dydx", True),
        ("median", "dydx", False),
        ("median", "eyex", False),
        ("zero", "dydx", False),
    ],
)
def test_glm_get_margeff_freq_weights(
    freq_weights_margeff_data, name, atexog, at, method, discrete_effects
):
    # freq_weights are the same as repeating each observation by its frequency
    res, res_repeated = freq_weights_margeff_data[name]
    kwds = {
        "at": at,
        "method": method,
        "atexog": atexog,
        "dummy": discrete_effects,
        "count": discrete_effects,
    }
    me = res.get_margeff(**kwds)
    expected = res_repeated.get_margeff(**kwds)
    # rtol: the two fits converge to params that differ by rounding
    assert_allclose(me.margeff, expected.margeff, rtol=1e-8)
    assert_allclose(me.margeff_se, expected.margeff_se, rtol=1e-7)

    # the instance keeps the weights if the effects are computed again
    me = res.get_margeff(at="zero")
    me.get_margeff(**kwds)
    assert_allclose(me.margeff, expected.margeff, rtol=1e-8)


def test_glm_get_margeff_freq_weights_median_zero_weight():
    # half of the weight is below and half is above x = 5, which has zero
    # weight, so the median is between the neighbors 4 and 8, not 4 and 5
    x = np.array([0.0, 1, 2, 3, 4, 5, 8, 9, 10, 11])
    exog = add_constant(x)
    endog = np.array([1.0, 0, 2, 1, 2, 3, 2, 4, 3, 5])
    freq_weights = np.array([1, 2, 1, 1, 1, 0, 2, 1, 1, 2])
    family = sm.families.Poisson()
    res = GLM(endog, exog, family=family, freq_weights=freq_weights).fit()
    me = res.get_margeff(at="median")
    expected = np.exp(res.params @ [1, 6]) * res.params[1]
    assert_allclose(me.margeff, expected, rtol=1e-10)


def test_glm_get_margeff_freq_weights_atexog_array(freq_weights_margeff_data):
    # an array replaces the observations, so the weights do not belong to it
    res, _ = freq_weights_margeff_data["poisson"]
    atexog = np.array([[1, 2.0, 0, 1], [1, 3.5, 1, 2], [1, 4.0, 1, 0]])
    msg = "freq_weights are not taken into account by margeff if atexog"
    with pytest.warns(UserWarning, match=msg):
        me = res.get_margeff(atexog=atexog)
    # dy/dx of the log link is mu * params
    expected = np.mean(np.exp(atexog @ res.params)[:, None] * res.params[1:], axis=0)
    assert_allclose(me.margeff, expected, rtol=1e-10)


def test_glm_get_margeff_var_weights_warns():
    rng = np.random.default_rng(3170)
    n = 100
    exog = add_constant(rng.standard_normal((n, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.2, -0.3]))
    var_weights = rng.integers(1, 4, size=n).astype(float)
    res = GLM(endog, exog, family=sm.families.Poisson(), var_weights=var_weights).fit()
    with pytest.warns(UserWarning, match="var_weights are not taken into account"):
        me = res.get_margeff()
    # dy/dx of the log link is mu * params, averaged without the weights
    expected = np.mean(res.fittedvalues[:, None] * res.params[1:], axis=0)
    assert_allclose(me.margeff, expected, rtol=1e-10)


def test_loglike_mu_matches_loglike():
    # loglike_mu(mu, scale) must equal loglike(params, scale) when mu is
    # the model's own predicted mean at those params: same likelihood,
    # computed two different ways.
    rs = np.random.RandomState(987456)
    n = 200
    exog = sm.add_constant(rs.standard_normal((n, 2)))
    lin = exog @ [0.2, 0.5, -0.3]
    endog = rs.poisson(np.exp(lin))
    mod = GLM(endog, exog, family=sm.families.Poisson())
    res = mod.fit()

    mu = mod.predict(res.params)
    assert_allclose(mod.loglike_mu(mu, scale=1.0),
                    mod.loglike(res.params, scale=1.0), rtol=1e-12)


@pytest.mark.parametrize(
    "family, draw, canonical",
    [
        (sm.families.Poisson(), lambda rs, mu: rs.poisson(mu), True),
        (
            sm.families.Gamma(sm.families.links.Log()),
            lambda rs, mu: rs.gamma(2, mu / 2),
            False,
        ),
        (
            sm.families.Binomial(sm.families.links.Probit()),
            lambda rs, mu: rs.binomial(1, mu),
            False,
        ),
    ],
    ids=["poisson-log", "gamma-log", "binomial-probit"],
)
def test_information_is_expected_hessian(family, draw, canonical):
    # information() follows the base class contract and returns
    # -1 * Hessian, i.e. the positive definite Fisher information (#7826)
    rs = np.random.RandomState(1)
    n = 150
    exog = sm.add_constant(rs.standard_normal((n, 2)))
    endog = draw(rs, family.link.inverse(exog @ [0.1, 0.3, -0.2]))
    mod = GLM(endog, exog, family=family)
    res = mod.fit()
    info = mod.information(res.params)
    assert_allclose(info, -mod.hessian(res.params, observed=False), rtol=1e-12)
    assert np.all(np.linalg.eigvalsh(info) > 0)

    # independent formula for the expected information X'WX / scale
    mu = res.fittedvalues
    w = 1 / (family.link.deriv(mu) ** 2 * family.variance(mu))
    assert_allclose(info, (exog.T * w) @ exog / res.scale, rtol=1e-10)
    # the observed information is the same only for the canonical link
    observed = -mod.hessian(res.params)
    if canonical:
        assert_allclose(info, observed, rtol=1e-10)
    else:
        assert not np.allclose(info, observed, rtol=1e-3)


def _gamma_log_r_model():
    # Data of the reference values from R in the tests below:
    # set.seed(10498); n <- 20
    # x1 <- round(rnorm(n), 4); x2 <- round(rnorm(n), 4)
    # mu <- exp(0.3 + 0.4 * x1 - 0.3 * x2)
    # y <- round(rgamma(n, shape = 2, scale = mu / 2), 4)
    # res <- glm(y ~ x1 + x2, family = Gamma(link = "log"),
    #            control = glm.control(epsilon = 1e-14, maxit = 100))
    x1 = [-0.5187, -1.0707, 0.3635, -1.297, 0.6649, 0.1877, -0.4882, 0.8527,
          0.0199, 0.479, 0.4426, -0.5357, -0.0187, 0.2637, 0.2202, -0.6578,
          1.0042, 0.7598, -0.6794, 0.2459]
    x2 = [-0.3539, 1.2167, -0.4177, -0.7542, 0.3114, -0.2972, -0.0992, 0.2396,
          0.3485, 2.2054, 1.1998, 0.8709, -0.1773, -1.3844, 1.047, -1.6466,
          -0.0376, -0.6657, 1.887, 0.5321]
    y = [1.2104, 0.1631, 4.1575, 0.946, 1.4853, 4.1807, 2.4526, 2.238, 1.6227,
         2.4873, 0.5084, 1.3624, 1.3715, 1.3068, 0.4653, 0.9678, 2.208, 1.2399,
         0.6384, 0.4924]
    exog = sm.add_constant(np.column_stack([x1, x2]))
    return GLM(y, exog, family=sm.families.Gamma(sm.families.links.Log()))


def test_information_gamma_log_r():
    # Reference values from R 4.6.1 (run on Windows) for the fit of
    # _gamma_log_r_model:
    # s <- summary(res)
    # info <- solve(s$cov.unscaled) / s$dispersion  # same as solve(vcov(res))
    params_r = [0.432770407171019, 0.525183155183804, -0.201513605217730]
    scale_r = 0.449283634493362
    info_r = np.array([
        [44.51530940483315, 0.52950960537049, 8.95781571153458],
        [0.52950960537049, 17.90427251834129, 1.10445930344105],
        [8.95781571153458, 1.10445930344105, 44.13389947390336],
    ])
    mod = _gamma_log_r_model()
    res = mod.fit()
    assert_allclose(res.params, params_r, rtol=1e-6)
    assert_allclose(res.scale, scale_r, rtol=1e-6)
    assert_allclose(mod.information(res.params, scale=res.scale), info_r,
                    rtol=1e-6)
    assert_allclose(mod.information(res.params), info_r, rtol=1e-6)
    assert_allclose(np.linalg.inv(info_r), res.cov_params(), rtol=1e-6)
    # the observed information differs for the non-canonical log link
    assert not np.allclose(-mod.hessian(res.params), info_r, rtol=1e-2)


@pytest.mark.parametrize("cov_type", ["eim", "EIM"])
def test_irls_cov_type_eim_gamma_log_r(cov_type):
    # IRLS uses the expected information, so that cov_type="eim" is the
    # nonrobust covariance. Reference values from R 4.6.2: vcov(res)
    cov_r = np.array([
        [0.023423628032578008, -0.000400082973825552, -0.004744259409313881],
        [-0.000400082973825552, 0.055945778429044038, -0.001318849379257199],
        [-0.004744259409313881, -0.001318849379257199, 0.023654261902699134],
    ])
    mod = _gamma_log_r_model()
    res = mod.fit(cov_type=cov_type)
    assert res.cov_type == "nonrobust"
    assert_allclose(res.cov_params(), cov_r, rtol=1e-6)
    # the expected information of Newton's method at its estimate
    res_newton = mod.fit(method="newton", cov_type=cov_type)
    assert_allclose(res_newton.cov_params(), cov_r, rtol=1e-6)


def test_get_influence_gamma_log_r():
    # Reference values from R 4.6.2 for the fit of _gamma_log_r_model:
    # hatvalues(res), cooks.distance(res), rstandard(res, type = "pearson")
    # R uses the weights of IRLS, which are those of the expected information.
    hat_r = [
        0.0995523494005105, 0.2566860076037136, 0.0868402268092319,
        0.3040505752295005, 0.1033148520862098, 0.0674427838088753,
        0.0850123002414120, 0.1379194435056563, 0.0511429300761902,
        0.2831474991067964, 0.1230730729177307, 0.1131029504532555,
        0.0575923547645254, 0.1926103909027767, 0.0920299453966670,
        0.2783501752979175, 0.1770075936654159, 0.1630287069123608,
        0.2659680401440309, 0.0621278016772232,
    ]
    cooks_r = [
        1.45057413801206e-04, 2.00533630325590e-01, 8.49285123861962e-02,
        8.11656624320063e-04, 7.28616557187034e-03, 9.94344956195999e-02,
        7.76646045879146e-02, 9.57778305770515e-05, 5.81895929508797e-04,
        3.74200472350309e-01, 5.28423777384969e-02, 1.66944910793064e-02,
        8.51664543671949e-04, 4.27467183547545e-02, 3.69527643226178e-02,
        5.24108649932411e-02, 5.03133440704951e-03, 4.81483755099649e-02,
        6.62926820921065e-03, 2.47686571999471e-02,
    ]
    rstandard_r = [
        -0.0627384912223820, -1.3198947210491827, 1.6368176412150668,
        0.0746556569542366, -0.4355607675482642, 2.0309496853497935,
        1.5835761027980666, -0.0423793510588897, 0.1799661736147165,
        1.6858593167128337, -1.0628010718699032, 0.6266814757963691,
        -0.2044710811627848, -0.7331852828723127, -1.0458159811353445,
        -0.6384675022095857, -0.2649135571077289, -0.8611418311005185,
        -0.2342805207586755, -1.0591090918948805,
    ]
    mod = _gamma_log_r_model()
    res = mod.fit()
    assert_allclose(res.get_hat_matrix_diag(observed=False), hat_r, rtol=1e-6)
    infl = res.get_influence(observed=False)
    assert_allclose(infl.hat_matrix_diag, hat_r, rtol=1e-6)
    assert_allclose(infl.resid_studentized, rstandard_r, rtol=1e-6)
    assert_allclose(infl.cooks_distance[0], cooks_r, rtol=1e-5)

    # The weights of the observed information of the log link of Gamma are
    # endog / mu, those of the expected information are 1
    exog, endog, mu = mod.exog, mod.endog, res.fittedvalues
    weights = endog / mu
    xtwx_inv = np.linalg.inv((exog.T * weights) @ exog)
    hat = weights * np.einsum("ij,jk,ik->i", exog, xtwx_inv, exog)
    assert_allclose(res.get_hat_matrix_diag(), hat, rtol=1e-10)
    infl = res.get_influence()
    assert_allclose(infl.hat_matrix_diag, hat, rtol=1e-10)
    resid_std = (endog - mu) / mu / np.sqrt(res.scale * (1 - hat))
    assert_allclose(infl.resid_studentized, resid_std, rtol=1e-10)
    # The score of an observation is (endog - mu) / mu / scale * exog
    score_obs = ((endog - mu) / mu / res.scale)[:, None] * exog
    d_params = score_obs @ xtwx_inv * res.scale / (1 - hat)[:, None]
    assert_allclose(infl.d_params, d_params, rtol=1e-8)
    cooks = np.einsum("ij,ij->i", score_obs, d_params) / 3 / (1 - hat)
    assert_allclose(infl.cooks_distance[0], cooks, rtol=1e-8)


def test_get_influence_observed_binomial_log_zero_weights():
    # With the log link of the Binomial family, the weight of the observed
    # information of an observation with endog 1 is zero, since its
    # log-likelihood is the linear predictor. Rounding made some of them
    # negative, and the hat matrix was nan or raised LinAlgError. The
    # weights of the observations with endog 0 are mu / (1 - mu)**2.
    from statsmodels.datasets import anes96

    data = anes96.load_pandas().data
    endog = data["vote"].to_numpy(dtype=float)
    exog = add_constant(data[["age", "educ", "income"]].to_numpy(dtype=float))
    family = sm.families.Binomial(sm.families.links.Log())
    with pytest.warns(DomainWarning, match="Log link function does not"):
        res = GLM(endog, exog, family=family).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hat_matrix_diag = res.get_hat_matrix_diag()
        infl = res.get_influence()

    mu = res.fittedvalues
    weights = (1 - endog) * mu / (1 - mu) ** 2
    xtwx_inv = np.linalg.inv((exog.T * weights) @ exog)
    hat = weights * np.einsum("ij,jk,ik->i", exog, xtwx_inv, exog)
    # atol: the weights of the observations with endog 1 are zero up to
    # rounding, about 1e-16 of those of the expected information; the hat
    # values of the other observations are larger than 1e-3
    assert_allclose(hat_matrix_diag, hat, rtol=1e-10, atol=1e-12)
    assert_allclose(infl.hat_matrix_diag, hat, rtol=1e-10, atol=1e-12)
    resid_std = (endog - mu) / np.sqrt(mu * (1 - mu) * (1 - hat))
    assert_allclose(infl.resid_studentized, resid_std, rtol=1e-10)
    # The derivative of the log-likelihood with respect to the linear predictor
    # is 1 for endog 1, those observations have influence but no leverage
    score_obs = np.where(endog == 1, 1, -mu / (1 - mu))[:, None] * exog
    d_params = score_obs @ xtwx_inv / (1 - hat)[:, None]
    assert_allclose(infl.d_params, d_params, rtol=1e-8)
    cooks = np.einsum("ij,ij->i", score_obs, d_params) / 4 / (1 - hat)
    assert_allclose(infl.cooks_distance[0], cooks, rtol=1e-8)


@pytest.mark.parametrize("family", ["gaussian", "inverse_gaussian"])
def test_get_influence_observed_negative_weights(family):
    # With the log link, the weights of the observed information of the
    # Gaussian family, mu * (2 * mu - endog), are negative for observations
    # far above the mean, and those of the inverse Gaussian family,
    # (2 * endog - mu) / mu**2, for observations far below it. Their square
    # root was nan, and the hat matrix was nan or raised LinAlgError. The
    # expected information is used then, with weights mu**2 and 1 / mu.
    from statsmodels.datasets import ccard

    data = ccard.load_pandas().data
    endog = data["AVGEXP"].to_numpy(dtype=float)
    regressors = ["AGE", "INCOME", "INCOMESQ", "OWNRENT"]
    exog = add_constant(data[regressors].to_numpy(dtype=float))
    link = sm.families.links.Log()
    if family == "gaussian":
        res = GLM(endog, exog, family=sm.families.Gaussian(link)).fit()
        mu = res.fittedvalues
        weights_oim = mu * (2 * mu - endog)
        weights = mu**2
        resid_pearson = endog - mu
    else:
        res = GLM(endog, exog, family=sm.families.InverseGaussian(link)).fit()
        mu = res.fittedvalues
        weights_oim = (2 * endog - mu) / mu**2
        weights = 1 / mu
        resid_pearson = (endog - mu) / mu**1.5
    assert np.any(weights_oim < 0)

    msg = "Some weights of the observed information are negative"
    with pytest.warns(SpecificationWarning, match=msg) as record:
        hat_matrix_diag = res.get_hat_matrix_diag()
    # one warning, which points at the caller
    assert len(record) == 1
    assert record[0].filename == __file__
    with pytest.warns(SpecificationWarning, match=msg) as record:
        infl = res.get_influence()
    assert len(record) == 1
    assert record[0].filename == __file__

    xtwx_inv = np.linalg.inv((exog.T * weights) @ exog)
    hat = weights * np.einsum("ij,jk,ik->i", exog, xtwx_inv, exog)
    assert_allclose(hat_matrix_diag, hat, rtol=1e-10)
    assert_allclose(infl.hat_matrix_diag, hat, rtol=1e-10)
    resid_std = resid_pearson / np.sqrt(res.scale * (1 - hat))
    assert_allclose(infl.resid_studentized, resid_std, rtol=1e-10)
    cooks = resid_std**2 / 5 * hat / (1 - hat)
    assert_allclose(infl.cooks_distance[0], cooks, rtol=1e-10)


@pytest.mark.parametrize("family", ["poisson", "gamma"])
def test_generalized_leverage_glm(family):
    # The generalized leverage of MLEInfluence is the derivative of the
    # fitted value with respect to the endog of the same observation
    from statsmodels.stats.outliers_influence import MLEInfluence

    rng = np.random.default_rng(894)
    n = 40
    exog = add_constant(rng.standard_normal((n, 2)))
    mu = np.exp(exog @ [0.5, 0.3, -0.2])
    if family == "poisson":
        fam = sm.families.Poisson()
        endog = rng.poisson(mu).astype(float)
    else:
        fam = sm.families.Gamma(sm.families.links.Log())
        endog = rng.gamma(2.0, mu / 2.0)
    res = GLM(endog, exog, family=fam).fit(tol=1e-14)
    leverage = MLEInfluence(res).hat_matrix_diag
    if family == "poisson":
        # canonical link, the hat matrix of the IRLS weights mu
        w = res.fittedvalues
        expected = w * np.einsum(
            "ij,jk,ik->i", exog, np.linalg.inv((exog.T * w) @ exog), exog
        )
        assert_allclose(leverage, expected, rtol=1e-10)
    else:
        # the scale is estimated, central differences of refits
        idx = [0, 7, 19, 33]
        expected = []
        for i in idx:
            eps = 1e-4 * endog[i]
            fitted = []
            for sign in [1, -1]:
                endog2 = endog.copy()
                endog2[i] += sign * eps
                res2 = GLM(endog2, exog, family=fam).fit(tol=1e-14)
                fitted.append(res2.fittedvalues[i])
            expected.append((fitted[0] - fitted[1]) / (2 * eps))
        # the central differences are accurate to about 1e-9
        assert_allclose(leverage[idx], expected, rtol=1e-6)


def test_derivative_predict_matches_numerical_derivative():
    from statsmodels.tools.numdiff import approx_fprime

    rs = np.random.RandomState(2468)
    n = 300
    exog = sm.add_constant(rs.standard_normal((n, 2)))
    lin = exog @ [0.1, 0.4, -0.25]
    endog = rs.binomial(1, 1 / (1 + np.exp(-lin)))
    mod = GLM(endog, exog, family=sm.families.Binomial())
    res = mod.fit()

    analytic = mod._derivative_predict(res.params)
    numeric = approx_fprime(res.params, mod.predict, centered=True)
    assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)
    # exog=None must default to the estimation exog and agree with the
    # lower-level helper margins/score computations use internally
    assert_allclose(analytic, mod._deriv_mean_dparams(res.params), rtol=1e-12)


def test_glm_fit_invalid_scale_raises():
    # a negative scale previously produced nan standard errors silently
    rng = np.random.RandomState(0)
    y = rng.poisson(2.0, size=50).astype(float)
    X = sm.add_constant(np.arange(50.0))
    with pytest.raises(ValueError, match="scale must be positive"):
        sm.GLM(y, X, family=sm.families.Poisson()).fit(scale=-1.0)
    with pytest.raises(ValueError, match="scale must be positive"):
        sm.GLM(y, X, family=sm.families.Poisson()).fit(scale=0)
    res = sm.GLM(y, X, family=sm.families.Poisson()).fit(scale=1.0)
    assert np.isfinite(res.bse).all()


def test_glm_predict_nonpositive_exposure_raises():
    # predict used to take log() of the exposure directly, so negative
    # values silently produced NaN predictions while fit rejects them
    rng = np.random.RandomState(987234)
    x = np.column_stack([np.ones(60), rng.randn(60)])
    y = rng.poisson(2, size=60)
    res = sm.GLM(y, x, family=sm.families.Poisson()).fit()

    with pytest.raises(ValueError, match="exposure must be positive"):
        res.predict(x, exposure=-np.ones(60))
    # the linear predictor of a zero exposure is -inf
    with pytest.raises(ValueError, match="exposure must be positive"):
        res.predict(x, exposure=np.zeros(60), which="linear")

    # positive exposure keeps working
    pred = res.predict(x, exposure=np.full(60, 2.0))
    assert np.all(np.isfinite(pred))


@pytest.mark.parametrize("which", ["mean", "var_unscaled"])
def test_glm_predict_zero_exposure_deprecated(which):
    rng = np.random.default_rng(2027010104)
    x = add_constant(rng.standard_normal(60))
    y = rng.poisson(2, size=60)
    res = GLM(y, x, family=sm.families.Poisson()).fit()
    exposure = np.full(60, 2.0)
    exposure[:3] = 0
    with pytest.warns(FutureWarning, match="An exposure of 0 is deprecated"):
        pred = res.predict(x, exposure=exposure, which=which)
    assert_equal(pred[:3], 0)
    expected = res.predict(x[3:], exposure=exposure[3:], which=which)
    assert_allclose(pred[3:], expected, rtol=1e-13)


@pytest.mark.parametrize(
    "family",
    [sm.families.Poisson(), sm.families.Gamma(link=sm.families.links.Log())],
    ids=["Poisson", "Gamma"],
)
def test_glm_get_distribution_zero_exposure_raises(family):
    # predict is deprecated for an exposure of 0, get_distribution still raises
    rng = np.random.default_rng(2027010106)
    x = add_constant(rng.standard_normal(60))
    y = rng.gamma(2.0, size=60).round() + 1
    model = GLM(y, x, family=family)
    res = model.fit()
    exposure = [1.5, 0, 2]
    with pytest.raises(ValueError, match="exposure must be positive"):
        res.get_distribution(x[:3], exposure=exposure)
    with pytest.raises(ValueError, match="exposure must be positive"):
        model.get_distribution(res.params, res.scale, x[:3], exposure=exposure)


def test_glm_predict_exposure_needs_log_link():
    rng = np.random.default_rng(1303)
    x = add_constant(rng.standard_normal(40))
    y = x @ [1.0, 0.5] + rng.standard_normal(40)
    res = GLM(y, x).fit()
    with pytest.raises(ValueError, match="exposure can only be used with the log"):
        res.predict(x, exposure=np.full(40, 2.0))
    # an offset is added to the linear predictor of the identity link
    offset = rng.uniform(size=40)
    pred = res.predict(x, offset=offset)
    assert_allclose(pred, x @ res.params + offset, rtol=1e-13)


@pytest.mark.parametrize("kind", ["offset", "exposure"])
def test_glm_offset_exposure_length(kind):
    rng = np.random.default_rng(494)
    x = add_constant(rng.standard_normal(30))
    y = rng.poisson(2.0, size=30)
    with pytest.raises(ValueError, match=f"{kind} is not the same length as endog"):
        GLM(y, x, family=sm.families.Poisson(), **{kind: np.ones(29)})


def _one_column(values, kind):
    if kind == "ndarray":
        return values[:, None]
    return pd.DataFrame({"v": values})


@pytest.mark.parametrize("name", ["offset", "exposure"])
@pytest.mark.parametrize("kind", ["ndarray", "DataFrame"])
def test_glm_offset_exposure_one_column(name, kind):
    # An offset or exposure with one column, such as df[["off"]], is used as
    # the 1d array
    rng = np.random.default_rng(3907)
    n = 100
    x = add_constant(rng.standard_normal(n))
    values = rng.uniform(0.5, 2.0, size=n)
    y = rng.poisson(values * np.exp(x @ [0.2, 0.3]))
    if name == "offset":
        values = np.log(values)

    family = sm.families.Poisson()
    expected = GLM(y, x, family=family, **{name: values}).fit()
    res = GLM(y, x, family=family, **{name: _one_column(values, kind)}).fit()
    assert_equal(getattr(res.model, name).ndim, 1)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)
    assert_allclose(res.fittedvalues, expected.fittedvalues, rtol=1e-12)


@pytest.mark.parametrize("name", ["offset", "exposure"])
@pytest.mark.parametrize("kind", ["ndarray", "DataFrame"])
def test_glm_predict_offset_exposure_one_column(name, kind):
    # predict used an offset or exposure with one column as an (n, 1) array,
    # which broadcast the prediction to an (n, n) array
    rng = np.random.default_rng(3908)
    n = 100
    x = add_constant(rng.standard_normal(n))
    y = rng.poisson(np.exp(x @ [0.2, 0.3]))
    res = GLM(y, x, family=sm.families.Poisson()).fit()

    values = rng.uniform(0.5, 2.0, size=n)
    log_values = values if name == "offset" else np.log(values)
    kwds = {name: _one_column(values, kind)}
    expected = np.exp(x @ res.params + log_values)
    assert_allclose(res.predict(x, **kwds), expected, rtol=1e-12)
    # without exog, the model's exog is used with the given values
    assert_allclose(res.predict(**kwds), expected, rtol=1e-12)
    pred = res.get_prediction(x, **kwds)
    assert_allclose(pred.predicted_mean, expected, rtol=1e-12)


def test_glm_predict_offset_series():
    # An offset Series is used by position. With which="linear", predict
    # returned a Series with the offset's index, which results.predict then
    # aligned with the index of exog, giving NaN.
    rng = np.random.default_rng(3909)
    n = 50
    x = pd.DataFrame({"const": 1.0, "a": rng.standard_normal(n)})
    y = pd.Series(rng.poisson(2.0, size=n))
    res = GLM(y, x, family=sm.families.Poisson()).fit()
    offset = rng.uniform(0.0, 0.5, size=n)
    offset_series = pd.Series(offset, index=np.arange(100, 100 + n))

    linpred = x.to_numpy() @ res.params.to_numpy() + offset
    for which in ["linear", "mean", "var_unscaled"]:
        # the Poisson mean and variance are both exp(linpred)
        expected = linpred if which == "linear" else np.exp(linpred)
        pred = res.model.predict(res.params, x, offset=offset_series, which=which)
        assert type(pred) is np.ndarray
        assert_allclose(pred, expected, rtol=1e-13)
        pred = res.predict(x, offset=offset_series, which=which)
        assert_index_equal(pred.index, x.index)
        assert_allclose(pred, expected, rtol=1e-13)
        pred = res.get_prediction(x, offset=offset_series, which=which).predicted
        assert type(pred) is np.ndarray
        assert_allclose(pred, expected, rtol=1e-13)


def _offset_model_case(name, rng):
    """Fit a model that stores an offset or exposure, return result and kwds"""
    nobs = 200
    x = sm.add_constant(rng.normal(size=(nobs, 2)))
    expo = np.exp(rng.normal(scale=0.5, size=nobs))
    off = np.log(expo)
    mean = expo * np.exp(0.3 + 0.2 * x[:, 1])
    y = rng.poisson(mean)
    # Binary response with an offset that matters, success probability in (0, 1)
    off_bin = rng.normal(scale=0.7, size=nobs)
    prob = 1 / (1 + np.exp(-(0.2 + 0.5 * x[:, 1] + off_bin)))
    y_bin = (rng.uniform(size=nobs) < prob).astype(int)

    poisson = sm.families.Poisson()
    if name == "glm_offset":
        res = GLM(y, x, family=poisson, offset=off).fit()
        explicit = {"offset": off}
    elif name == "glm_exposure":
        res = GLM(y, x, family=poisson, exposure=expo).fit()
        explicit = {"exposure": expo}
    elif name == "poisson_offset":
        res = sm.Poisson(y, x, offset=off).fit(disp=0)
        explicit = {"offset": off}
    elif name == "poisson_exposure":
        res = sm.Poisson(y, x, exposure=expo).fit(disp=0)
        explicit = {"exposure": expo}
    elif name == "nb_offset":
        # Overdispersed counts, gamma-Poisson with alpha=0.5. With Poisson counts
        # the estimate of alpha is on the boundary (about 1e-6), where the Hessian
        # is nearly singular and its inversion depends on the BLAS library.
        y_nb = rng.poisson(mean * rng.gamma(2.0, 0.5, size=nobs))
        res = sm.NegativeBinomial(y_nb, x, offset=off).fit(disp=0)
        explicit = {"offset": off}
    elif name == "zip_offset":
        res = sm.ZeroInflatedPoisson(y, x, offset=off).fit(disp=0, maxiter=200)
        explicit = {"offset": off}
    elif name == "logit_offset":
        res = sm.Logit(y_bin, x, offset=off_bin).fit(disp=0)
        explicit = {"offset": off_bin}
    else:
        res = sm.Probit(y_bin, x, offset=off_bin).fit(disp=0)
        explicit = {"offset": off_bin}
    return res, x, explicit


@pytest.mark.parametrize(
    "fit_model",
    [
        "glm_offset",
        "glm_exposure",
        "poisson_offset",
        "poisson_exposure",
        "nb_offset",
        "zip_offset",
        "logit_offset",
        "probit_offset",
    ],
)
def test_get_prediction_default_uses_model_offset(fit_model):
    # Without exog, get_prediction() must use the offset or exposure stored on
    # the model, the same as predict() does.
    rng = np.random.default_rng(4321)
    res, x, explicit = _offset_model_case(fit_model, rng)

    # GLM results use predicted_mean and se_mean, count models use predicted
    # and se.
    pred = res.get_prediction()
    if hasattr(pred, "predicted_mean"):
        mean_name, se_name = "predicted_mean", "se_mean"
    else:
        mean_name, se_name = "predicted", "se"
    assert_allclose(getattr(pred, mean_name), res.predict(), rtol=1e-10)
    # Standard errors must match the explicit call that passes the same
    # offset or exposure together with exog.
    expected = res.get_prediction(exog=x, **explicit)
    assert_allclose(getattr(pred, se_name), getattr(expected, se_name), rtol=1e-10)

    if not hasattr(pred, "predicted_mean"):
        # The linear predictor must include the offset or exposure too.
        linpred = res.get_prediction(which="linear")
        assert_allclose(linpred.predicted, res.predict(which="linear"), rtol=1e-10)

    # The default call and the explicit exog call agree for the mean with the
    # generic code path too, and averaging uses the stored offset as well.
    pred_mean = res.get_prediction(which="mean")
    assert_allclose(pred_mean.predicted, res.predict(), rtol=1e-10)
    pred_avg = res.get_prediction(which="mean", average=True)
    assert_allclose(pred_avg.predicted, res.predict().mean(), rtol=1e-10)
    expected_avg = res.get_prediction(exog=x, which="mean", average=True, **explicit)
    assert_allclose(pred_avg.se, expected_avg.se, rtol=1e-10)


@pytest.mark.parametrize("fit_model", ["glm_offset", "glm_exposure"])
def test_get_prediction_default_offset_conf_int(fit_model):
    # Independent check of the interval, the offset enters the linear
    # predictor and the log link is applied to the endpoints.
    rng = np.random.default_rng(4321)
    res, x, explicit = _offset_model_case(fit_model, rng)
    if "offset" in explicit:
        offset = explicit["offset"]
    else:
        offset = np.log(explicit["exposure"])

    linpred = x @ np.asarray(res.params) + offset
    se_linpred = np.sqrt(np.sum((x @ np.asarray(res.cov_params())) * x, axis=1))
    zcrit = stats.norm.ppf(0.975)
    lower = np.exp(linpred - zcrit * se_linpred)
    upper = np.exp(linpred + zcrit * se_linpred)

    sf = res.get_prediction().summary_frame()
    assert_allclose(sf["mean"], np.exp(linpred), rtol=1e-10)
    assert_allclose(sf["mean_ci_lower"], lower, rtol=1e-10)
    assert_allclose(sf["mean_ci_upper"], upper, rtol=1e-10)

    sf = res.get_prediction(which="mean").summary_frame()
    assert_allclose(sf["predicted"], np.exp(linpred), rtol=1e-10)
    assert_allclose(sf["ci_lower"], lower, rtol=1e-10)
    assert_allclose(sf["ci_upper"], upper, rtol=1e-10)


def test_get_prediction_one_of_offset_exposure_keeps_other():
    # Without exog, passing only one of offset and exposure keeps the other one
    # stored in the model, which is the same as in predict.
    rng = np.random.default_rng(987)
    nobs = 100
    x = sm.add_constant(rng.normal(size=(nobs, 1)))
    expo = np.exp(rng.normal(scale=0.5, size=nobs))
    off = rng.normal(scale=0.3, size=nobs)
    y = rng.poisson(expo * np.exp(0.3 + 0.2 * x[:, 1] + off))
    res = GLM(
        y, x, family=sm.families.Poisson(), offset=off, exposure=expo
    ).fit()
    new_off = np.full(nobs, 0.4)
    new_expo = np.full(nobs, 2.5)

    for kwds, linpred in [
        ({"offset": new_off}, x @ res.params + new_off + np.log(expo)),
        ({"exposure": new_expo}, x @ res.params + off + np.log(new_expo)),
    ]:
        pred = res.get_prediction(which="mean", **kwds)
        assert_allclose(pred.predicted, np.exp(linpred), rtol=1e-10)
        assert_allclose(pred.predicted, res.predict(**kwds), rtol=1e-10)
        # explicit exog does not use the stored values unless passed
        pred_x = res.get_prediction(exog=x, which="mean", **kwds)
        assert_allclose(pred_x.predicted, res.predict(exog=x, **kwds), rtol=1e-10)


@option_context("future.pandas_predict", True)
def test_get_prediction_default_offset_formula_pandas():
    rng = np.random.default_rng(2468)
    nobs = 100
    index = pd.Index([f"obs{i}" for i in range(nobs)])
    data = pd.DataFrame(
        {"x": rng.normal(size=nobs), "off": rng.normal(scale=0.5, size=nobs)},
        index=index,
    )
    data["y"] = rng.poisson(np.exp(0.3 + 0.2 * data["x"] + data["off"]))
    res = sm.GLM.from_formula(
        "y ~ x", data, family=sm.families.Poisson(), offset=data["off"]
    ).fit()

    pred = res.get_prediction()
    sf = pred.summary_frame()
    assert sf.index.equals(index)
    assert_allclose(sf["mean"], res.predict(), rtol=1e-10)
    assert_allclose(sf["mean"], np.exp(res.model.exog @ res.params + data["off"]))

    sf = res.get_prediction(which="mean").summary_frame()
    assert sf.index.equals(index)
    assert_allclose(sf["predicted"], res.predict(), rtol=1e-10)


def _poisson_overflow_model():
    exog = add_constant(large_exog.x_overflow)
    return GLM(large_exog.y_overflow, exog, family=sm.families.Poisson())


@pytest.mark.parametrize("start", [np.zeros(2), np.array([1.0, 0.0])])
def test_irls_step_halving_large_exog(start):
    # The full IRLS steps from these start params need 96 and 35 iterations,
    # the limit is far below that.
    exog = add_constant(large_exog.x_large)
    mod = GLM(large_exog.y_large, exog, family=sm.families.Poisson())
    res = mod.fit(start_params=start, maxiter=20)
    assert res.converged
    assert_allclose(res.params, large_exog.params_large, rtol=1e-8)
    assert_allclose(res.bse, large_exog.bse_large, rtol=1e-6)
    assert_allclose(res.llf, large_exog.llf_large, rtol=1e-10)


@pytest.mark.parametrize("start", [np.zeros(2), np.array([1.0, 0.0])])
def test_irls_step_halving_overflow(start):
    # The first IRLS step gives mu of inf. It raised "NaN, inf or invalid
    # value detected in weights" before.
    res = _poisson_overflow_model().fit(start_params=start, maxiter=100)
    assert res.converged
    assert_allclose(res.params, large_exog.params_overflow, rtol=1e-8)
    assert_allclose(res.bse, large_exog.bse_overflow, rtol=1e-6)
    assert_allclose(res.llf, large_exog.llf_overflow, rtol=1e-10)
    assert np.all(np.isfinite(res.fit_history["deviance"][1:]))


@pytest.mark.parametrize(
    "x, y, params",
    [
        (large_exog.x_large, large_exog.y_large, large_exog.params_large),
        (large_exog.x_overflow, large_exog.y_overflow, large_exog.params_overflow),
    ],
    ids=["large", "overflow"],
)
def test_irls_default_start_unchanged_large_exog(x, y, params):
    res = GLM(y, add_constant(x), family=sm.families.Poisson()).fit()
    assert res.converged
    assert_allclose(res.params, params, rtol=1e-8)


def test_irls_halved_step_is_not_convergence():
    # atol is so large that the change of the deviance shows convergence at
    # every iteration. The first step is halved and a halved step is shorter
    # than the IRLS step, so it does not show convergence.
    res = _poisson_overflow_model().fit(start_params=np.zeros(2), atol=1e10)
    assert res.fit_history["iteration"] > 1


def test_irls_params_of_halved_last_step():
    # The only step is halved. The results have the parameters of that step
    # and not those of the refit of WLS, which are those of the full step.
    mod = _poisson_overflow_model()
    with pytest.warns(ConvergenceWarning, match="IRLS did not converge"):
        res = mod.fit(start_params=np.zeros(2), maxiter=1)
    assert not res.converged
    assert_allclose(res.params, res.fit_history["params"][-1])
    assert np.all(np.isfinite(res.mu))
    assert_allclose(res.mu, np.exp(mod.exog @ res.params), rtol=1e-10)
    assert np.all(np.isfinite(res.params))


@pytest.mark.parametrize("start", [[0.0, 8.0], [1000.0, 1000.0], [-1000.0, 20.0]])
def test_irls_start_params_not_finite(start):
    # exp of the linear predictor overflows, or the mean is 0 and so are the
    # IRLS weights of the identity link at the start
    with pytest.raises(ValueError, match="start_params"):
        _poisson_overflow_model().fit(start_params=start)


def test_irls_start_params_weights_not_finite():
    # the mean is finite but the IRLS weights 1 / mu of the identity link are
    # not, for a mean of 0
    family = sm.families.Poisson(sm.families.links.Identity())
    exog = add_constant(large_exog.x_large)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainWarning)
        mod = GLM(large_exog.y_large, exog, family=family)
    with pytest.raises(ValueError, match="start_params"):
        mod.fit(start_params=[0.0, 0.0])


def test_irls_start_params_finite_but_large():
    # a mean of up to 1e78 is finite and so are its weights, so that the start
    # is valid. The fit needs more than two iterations from there.
    mod = _poisson_overflow_model()
    with pytest.warns(ConvergenceWarning, match="IRLS did not converge"):
        res = mod.fit(start_params=[0.0, 1.8], maxiter=2)
    assert not res.converged
    assert np.all(np.isfinite(res.params))
    assert np.all(np.isfinite(res.mu))


def test_irls_nan_endog_raises():
    rng = np.random.default_rng(1785)
    exog = add_constant(rng.standard_normal(30))
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1])).astype(float)
    endog[4] = np.nan
    with pytest.raises(ValueError, match="first guess on the deviance"):
        GLM(endog, exog, family=sm.families.Poisson()).fit()
    # missing="drop" fits the model of the other observations
    res = GLM(endog, exog, family=sm.families.Poisson(), missing="drop").fit()
    keep = np.isfinite(endog)
    res_keep = GLM(endog[keep], exog[keep], family=sm.families.Poisson()).fit()
    assert_allclose(res.params, res_keep.params, rtol=1e-13)


def _inverse_gaussian_r_data():
    # library(statmod); set.seed(1833); n <- 20; x <- round(rnorm(n), 4)
    # mu <- exp(0.5 + x); y <- round(rinvgauss(n, mean = mu, shape = 2), 4)
    x = [-1.3682, -0.1322, -1.2925, -1.4571, 1.2084, 0.9209, 0.351, 0.6642,
         1.3595, 1.26, -0.5548, -0.4885, -0.301, -0.8683, 0.9586, 2.7662,
         1.1181, 0.7781, -0.1276, 0.4628]
    y = [0.4782, 1.5015, 0.357, 0.2146, 4.1921, 0.4333, 0.7945, 1.2208, 26.78,
         1.6516, 0.1668, 0.9034, 0.7617, 0.579, 1.2455, 1.6532, 1.2216,
         18.2679, 0.6628, 1.621]
    return np.array(y), add_constant(np.array(x))


def test_irls_start_mean_not_finite_inverse_gaussian():
    # The first IRLS step of the default inverse squared link from the
    # starting values of the mean gives a negative linear predictor, so that
    # the mean is nan. R fails in the same way and asks for starting values.
    endog, exog = _inverse_gaussian_r_data()
    mod = GLM(endog, exog, family=sm.families.InverseGaussian())
    with np.errstate(invalid="ignore"):
        with pytest.raises(ValueError, match="starting values of the mean"):
            mod.fit()
    # Reference values from R 4.6.2:
    # glm(y ~ x, family = inverse.gaussian, start = c(1 / mean(y)^2, 0),
    #     control = glm.control(epsilon = 1e-14, maxit = 200))
    res = mod.fit(start_params=[1 / endog.mean() ** 2, 0.0], tol=1e-12)
    assert res.converged
    assert_allclose(
        res.params, [0.193162507693514757, -0.068758782544587629], rtol=1e-6
    )
    assert_allclose(
        res.bse, [0.186530489314583020, 0.068839741066944959], rtol=1e-6
    )
    assert_allclose(res.deviance, 21.946912884139451, rtol=1e-8)
    assert_allclose(res.scale, 1.8652313449468576, rtol=1e-8)


def _halve_irls(devs, dev_prev):
    """Halve a step of GLM for the deviances `devs` of the trial steps"""
    mod = _poisson_overflow_model()
    values = itertools.chain(devs, itertools.repeat(None))
    mod._finite_deviance = lambda mu: next(values)
    params, params_prev = np.array([2.0, 1.0]), np.zeros(2)
    lin_pred = mod.exog @ params
    mu = mod.family.fitted(lin_pred)
    return params, params_prev, mod._halve_irls_step(
        params, params_prev, lin_pred, mu, dev_prev
    )


def test_halve_irls_step_tolerance():
    # noise in the deviance of a relative size of 1e-14 does not shorten the
    # step, an increase of 1e-6 does
    params, _, out = _halve_irls([1 + 1e-14, 0.5], 1.0)
    assert not out[4]
    assert_allclose(out[0], params)
    assert_allclose(out[3], 1 + 1e-14)

    params, params_prev, out = _halve_irls([1 + 1e-6, 0.5], 1.0)
    assert out[4]
    assert_allclose(out[0], 0.5 * (params + params_prev))
    assert out[3] == 0.5


def test_halve_irls_step_no_decrease_found():
    # no step decreases the deviance, the first with a finite deviance is used
    params, params_prev, out = _halve_irls([2.0, 3.0], 1.0)
    assert not out[4]
    assert_allclose(out[0], params)
    assert out[3] == 2.0

    params, params_prev, out = _halve_irls([None, 3.0, 2.5], 1.0)
    assert out[4]
    assert_allclose(out[0], 0.5 * (params + params_prev))
    assert out[3] == 3.0


def test_halve_irls_step_nonfinite():
    # a step with a non-finite deviance is halved even if there is no previous
    # deviance, and a step with a larger deviance is then not halved
    params, params_prev, out = _halve_irls([None, None, 1e9], None)
    assert out[4]
    assert_allclose(out[0], params_prev + (params - params_prev) / 4)
    assert out[3] == 1e9

    params, _, out = _halve_irls([1e9], None)
    assert not out[4]
    assert_allclose(out[0], params)

    with pytest.raises(ValueError, match="start_params"):
        _halve_irls([], 1.0)


def test_finite_deviance_needs_finite_mean_and_weights(monkeypatch):
    mod = _poisson_overflow_model()
    mu = np.full(mod.endog.shape[0], 5.0)
    assert mod._finite_deviance(mu) == pytest.approx(mod._unscaled_deviance(mu))
    # the deviance can be finite while the IRLS weights are not
    monkeypatch.setattr(
        mod.family, "weights", lambda mu: np.full(np.shape(mu), np.inf)
    )
    assert np.isfinite(mod._unscaled_deviance(mu))
    assert mod._finite_deviance(mu) is None
    monkeypatch.undo()
    assert mod._finite_deviance(np.where(np.arange(mu.size) == 3, np.inf, mu)) is None


LINKS = sm.families.links


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize(
    "family, link, canonical",
    [
        ("Binomial", LINKS.Logit(), True),
        ("Binomial", LINKS.Probit(), False),
        ("Binomial", LINKS.Cauchy(), False),
        ("Binomial", LINKS.CLogLog(), False),
        ("Binomial", LINKS.LogLog(), False),
        ("Poisson", LINKS.Log(), True),
        ("Poisson", LINKS.Sqrt(), False),
        ("Poisson", LINKS.Identity(), False),
        ("Gaussian", LINKS.Identity(), True),
        ("Gaussian", LINKS.Log(), False),
        ("Gamma", LINKS.InversePower(), True),
        ("Gamma", LINKS.Log(), False),
        ("InverseGaussian", LINKS.InverseSquared(), True),
        ("InverseGaussian", LINKS.Identity(), False),
        ("NegativeBinomial", LINKS.NegativeBinomial(alpha=0.5), True),
        ("NegativeBinomial", LINKS.NegativeBinomial(alpha=3.0), False),
        ("NegativeBinomial", LINKS.Log(), False),
    ],
)
def test_canonical_link(family, link, canonical):
    # Probit, Cauchy, CLogLog and LogLog subclass Logit
    kwds = {"alpha": 0.5} if family == "NegativeBinomial" else {}
    fam = getattr(sm.families, family)(link=link, **kwds)
    mod = GLM(np.ones(5), np.ones((5, 1)), family=fam)
    assert mod._canonical_link() is canonical


def _irls_wiring_data(family, seed=20261117):
    rng = np.random.default_rng(seed)
    exog = add_constant(rng.uniform(0.5, 1.5, size=(200, 2)))
    eta = exog @ np.array([0.2, 0.4, -0.3])
    if isinstance(family, sm.families.Poisson):
        mean = np.exp(eta) if isinstance(family.link, LINKS.Log) else (1 + eta) ** 2
        return rng.poisson(mean), exog
    prob = 1 / (1 + np.exp(-eta)) if isinstance(family.link, LINKS.Logit) else 0.5 + 0.3 * eta
    return (rng.uniform(size=200) < prob).astype(float), exog


WIRING_FAMILIES = [
    (sm.families.Poisson(), True),
    (sm.families.Poisson(LINKS.Sqrt()), False),
    (sm.families.Binomial(), True),
    (sm.families.Binomial(LINKS.Probit()), False),
]


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize("family, monotone", WIRING_FAMILIES)
@pytest.mark.parametrize("with_start", [False, True])
def test_irls_halves_deviance_increase_only_for_canonical_link(
    monkeypatch, family, monotone, with_start
):
    # A step is checked in every iteration after the first of the default
    # start, and in every iteration if there are start_params. The deviance
    # and the domain of the mean are only checked for a canonical link.
    y, exog = _irls_wiring_data(family)
    calls = []
    domain = []
    halve = GLM._halve_irls_step

    def spy(self, params, params_prev, lin_pred, mu, dev_prev=None, check_domain=False):
        calls.append(dev_prev is not None)
        domain.append(check_domain)
        return halve(self, params, params_prev, lin_pred, mu, dev_prev, check_domain)

    monkeypatch.setattr(GLM, "_halve_irls_step", spy)
    start_params = None
    if with_start:
        start_params = GLM(y, exog, family=family).fit().params * 0.5 + 0.1
        calls.clear()
        domain.clear()
    res = GLM(y, exog, family=family).fit(start_params=start_params)
    n_iter = res.fit_history["iteration"]
    assert n_iter > 1
    assert len(calls) == (n_iter if with_start else n_iter - 1)
    assert all(calls) == monotone
    assert any(calls) == monotone
    assert domain == [monotone] * len(calls)


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize("family, monotone", WIRING_FAMILIES)
def test_newton_step_halving_option_by_link(monkeypatch, family, monotone):
    # GLM only halves the steps of Newton's method that are not finite
    # ("finite") if the link is not canonical, unless the user chooses.
    from statsmodels.base import optimizer

    y, exog = _irls_wiring_data(family)
    seen = []
    fit_newton = optimizer._fit_newton

    def spy(f, score, start_params, fargs, kwargs, *args, **kw):
        seen.append(kwargs.get("step_halving", True))
        return fit_newton(f, score, start_params, fargs, kwargs, *args, **kw)

    monkeypatch.setattr(optimizer, "_fit_newton", spy)
    GLM(y, exog, family=family).fit(method="newton", disp=0)
    assert seen == [True if monotone else "finite"]
    seen.clear()
    GLM(y, exog, family=family).fit(method="newton", disp=0, step_halving=False)
    assert seen == [False]


@pytest.mark.parametrize(
    "to_response",
    [
        lambda y: y.astype(bool),
        lambda y: np.where(y == 1, "yes", "no"),
        lambda y: pd.Categorical(np.where(y == 1, "b", "a"), categories=["a", "b"]),
        lambda y: pd.Categorical(np.where(y == 1, "a", "b"), categories=["b", "a"]),
    ],
    ids=["bool", "str", "categorical", "categorical-reordered"],
)
def test_glm_formula_two_level_categorical_endog(to_response):
    # GH 10501: a two-level categorical response is expanded to one indicator
    # column per level, which GLM read as (successes, failures), so the first
    # level was modeled as the success and every coefficient flipped sign.
    # As in R's glm, the first level is the failure and the second the success.
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    data = pd.DataFrame({"x": np.arange(8.0), "y": y, "z": to_response(y)})
    family = sm.families.Binomial()
    expected = GLM.from_formula("y ~ x", data, family=family).fit()
    res = GLM.from_formula("z ~ x", data, family=family).fit()
    assert_allclose(res.params.values, expected.params.values, rtol=1e-10)
    assert_allclose(res.bse.values, expected.bse.values, rtol=1e-10)


def test_glm_formula_two_level_categorical_endog_missing():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0])
    data = pd.DataFrame(
        {"x": np.arange(10.0), "y": y, "z": np.where(y == 1, "yes", "no")}
    )
    data.loc[2, "z"] = None
    family = sm.families.Binomial()
    res = GLM.from_formula("z ~ x", data, family=family, missing="drop").fit()
    expected = GLM.from_formula("y ~ x", data.drop(index=2), family=family).fit()
    assert res.nobs == 9
    assert res.model.endog_names == "z[yes]"
    assert_allclose(res.params.values, expected.params.values, rtol=1e-10)


def test_glm_formula_two_column_numeric_endog():
    # A numeric two-column response still means (successes, failures)
    counts = np.column_stack([[3, 1, 4, 1, 5, 2], [2, 4, 1, 3, 1, 3]])
    x = np.arange(6.0)
    family = sm.families.Binomial()
    res = GLM.from_formula("counts ~ x", pd.DataFrame({"x": x}), family=family).fit()
    expected = GLM(counts, add_constant(x), family=family).fit()
    assert_allclose(res.params.values, expected.params, rtol=1e-10)


@pytest.mark.parametrize("kind", ["str", "bool", "categorical"])
def test_glm_formula_categorical_endog_r(kind):
    # R 4.6.1, the first level of a factor is the failure and the second the
    # success:
    # x <- 0:9
    # y <- c("no", "no", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes")
    # res <- glm(y ~ x, family = binomial, data = data.frame(x, y = factor(y)))
    # coef(res); sqrt(diag(vcov(res))); logLik(res); deviance(res)
    params = np.array([-2.26430269411485, 0.662208268672125])
    bse = np.array([1.70376480979048, 0.400093718969837])
    llf = -4.31012194802025
    deviance = 8.62024389604051
    yes = np.array([0, 0, 1, 0, 1, 0, 1, 1, 1, 1], dtype=bool)
    if kind == "str":
        y = np.where(yes, "yes", "no")
    elif kind == "bool":
        y = yes
    else:
        y = pd.Categorical(np.where(yes, "yes", "no"), categories=["no", "yes"])
    data = pd.DataFrame({"x": np.arange(10.0), "y": y})
    res = GLM.from_formula("y ~ x", data, family=sm.families.Binomial()).fit()
    assert_allclose(res.params.values, params, rtol=1e-8)
    assert_allclose(res.bse.values, bse, rtol=1e-6)
    assert_allclose(res.llf, llf, rtol=1e-8)
    assert_allclose(res.deviance, deviance, rtol=1e-8)


def test_glm_formula_bool_endog_issue_10501():
    data = pd.DataFrame({"x": [0, 1], "y": [0, 1], "y_bool": [False, True]})
    family = sm.families.Binomial()
    model_int = GLM.from_formula("y ~ x", data, family=family)
    model_bool = GLM.from_formula("y_bool ~ x", data, family=family)
    assert_allclose(model_bool.endog, model_int.endog)
    # Perfect separation, the parameters are not finite but have the sign of
    # the numeric response
    with pytest.warns(PerfectSeparationWarning):
        params_int = model_int.fit().params
    with pytest.warns(PerfectSeparationWarning):
        params_bool = model_bool.fit().params
    assert np.all(np.sign(params_bool.values) == np.sign(params_int.values))
    assert params_bool.iloc[1] > 0


def test_glm_formula_categorical_endog_names():
    data = pd.DataFrame({"x": np.arange(8.0), "z": list("aababbab")})
    res = GLM.from_formula("z ~ x", data, family=sm.families.Binomial()).fit()
    assert res.model.endog_names == "z[b]"
    assert res.model.exog_names == ["Intercept", "x"]


@pytest.mark.parametrize(
    "family",
    [None, sm.families.Gaussian(), sm.families.Poisson(), sm.families.Gamma()],
    ids=["default", "gaussian", "poisson", "gamma"],
)
@pytest.mark.parametrize("response", ["z", "b", "C(y)"])
def test_glm_formula_categorical_endog_other_family(family, response):
    # Only the Binomial family can model the second level of a response
    data = pd.DataFrame(
        {
            "x": np.arange(8.0),
            "y": [0, 0, 1, 0, 1, 1, 0, 1],
            "z": list("aababbab"),
            "b": [False, False, True, False, True, True, False, True],
        }
    )
    if response == "b" and FormulaManager().engine == "formulaic":
        pytest.skip("formulaic codes a bool response as 0/1")
    kwargs = {} if family is None else {"family": family}
    with pytest.raises(ValueError, match="only be used with the Binomial family"):
        GLM.from_formula(f"{response} ~ x", data, **kwargs)


def test_glm_formula_categorical_endog_other_family_gee():
    data = pd.DataFrame(
        {
            "x": np.arange(8.0),
            "z": list("aababbab"),
            "g": [0, 0, 1, 1, 2, 2, 3, 3],
        }
    )
    with pytest.raises(ValueError, match="only be used with the Binomial family"):
        sm.GEE.from_formula("z ~ x", "g", data)
    with pytest.raises(ValueError, match="only be used with the Binomial family"):
        sm.GEE.from_formula("z ~ x", "g", data, family=sm.families.Gaussian())
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    data["y"] = y
    res = sm.GEE.from_formula("z ~ x", "g", data, family=sm.families.Binomial())
    expected = sm.GEE.from_formula("y ~ x", "g", data, family=sm.families.Binomial())
    assert_allclose(res.fit().params.values, expected.fit().params.values, rtol=1e-8)


def test_glm_formula_categorical_endog_single_level():
    # Only one level of the response is left in the data
    data = pd.DataFrame({"x": np.arange(8.0), "z": list("aababbab")})
    for family in [sm.families.Binomial(), sm.families.Gaussian()]:
        with pytest.raises(ValueError, match="has a single level"):
            GLM.from_formula("z ~ x", data, family=family, subset=data.z == "a")


def test_glm_formula_categorical_endog_coded_levels():
    # The order of the levels of C() sets the success
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    data = pd.DataFrame({"x": np.arange(8.0), "y": y})
    family = sm.families.Binomial()
    res = GLM.from_formula("y ~ x", data, family=family).fit()
    res_c = GLM.from_formula("C(y, levels=[0, 1]) ~ x", data, family=family).fit()
    res_rev = GLM.from_formula("C(y, levels=[1, 0]) ~ x", data, family=family).fit()
    assert_allclose(res_c.params.values, res.params.values, rtol=1e-10)
    assert_allclose(res_rev.params.values, -res.params.values, rtol=1e-8)


@pytest.mark.parametrize(
    "endog, params",
    [([2.0, 5.0], [np.log(2.0), np.log(2.5)]), ([1.0, 1.0], [0.0, 0.0])],
    ids=["divide", "exact"],
)
def test_glm_saturated_no_runtime_warning(endog, params):
    # The scale of the WLS step of IRLS divides by the residual degrees of
    # freedom, which are 0 in a saturated model; it warned "divide by zero"
    # (or "invalid value" when the residuals are exactly 0) in every
    # iteration. GLM only warns that the fit is perfect.
    exog = add_constant(np.array([0.0, 1.0]))
    with pytest.warns(PerfectSeparationWarning) as record:
        res = GLM(np.array(endog), exog, family=sm.families.Poisson()).fit()
    assert not [w for w in record if issubclass(w.category, RuntimeWarning)]
    # The fitted means are the observations; atol for the zero parameters
    assert_allclose(res.params, params, rtol=1e-8, atol=1e-12)


# GH 9058, endog outside of the support of the family
_x_domain = np.column_stack((np.ones(8), np.arange(8.0)))
_endog_outside = [
    (sm.families.Binomial(), [0, 1, 2, 0, 1, 1, 0, 3], 2, "in the interval"),
    (sm.families.Binomial(), [0, 1, -0.5, 0, 1, 1, 0, 1], 1, "in the interval"),
    (sm.families.Poisson(), [0, 1, -2, 3, 1, 0, 2, 4], 1, "nonnegative"),
    (
        sm.families.NegativeBinomial(alpha=1.0),
        [0, 1, 2, -3, 1, -1, 2, 4],
        2,
        "nonnegative",
    ),
    (sm.families.Gamma(sm.families.links.Log()), [1, 2, 0, 3, 1, 2, 2, 4], 1, "positive"),
    (
        sm.families.InverseGaussian(sm.families.links.Log()),
        [1, 2, -1, 3, 0, 2, 2, 4],
        2,
        "positive",
    ),
]


@pytest.mark.parametrize("family, endog, n_outside, support", _endog_outside)
def test_endog_outside_support(family, endog, n_outside, support):
    msg = f"endog has {n_outside} values outside of the support of the"
    with pytest.warns(DomainWarning, match=msg) as record:
        GLM(np.asarray(endog, dtype=float), _x_domain, family=family)
    messages = [str(w.message) for w in record if w.category is DomainWarning]
    assert len(messages) == 1
    assert support in messages[0]


_endog_inside = [
    (sm.families.Binomial(), [0, 1, 1, 0, 1, 0, 0, 1]),
    (sm.families.Binomial(), [0, 0.25, 0.5, 1, 0.75, 0, 1, 0.1]),
    (
        sm.families.Binomial(),
        [[0, 3], [1, 2], [3, 0], [2, 1], [1, 1], [0, 2], [2, 0], [1, 3]],
    ),
    (sm.families.Poisson(), [0, 1, 0, 3, 1, 0, 2, 4]),
    (sm.families.Poisson(), [0, 0.5, 0.2, 3, 1, 0, 2, 4.5]),
    (sm.families.NegativeBinomial(alpha=1.0), [0, 1, 0, 3, 1, 0, 2, 4]),
    (sm.families.Gamma(sm.families.links.Log()), [0.1, 2, 1e-8, 3, 1, 2, 2, 4]),
    (sm.families.InverseGaussian(sm.families.links.Log()), [1, 2, 0.5, 3, 1, 2, 2, 4]),
    (sm.families.Gaussian(), [-1, 2, 0, 3, -5, 2, 2, 4]),
    (sm.families.Tweedie(var_power=1.5), [0, 2, 0, 3, 1, 2, 2, 4]),
    (sm.families.Poisson(), [0, 1, np.nan, 3, 1, 0, 2, 4]),
]


@pytest.mark.parametrize("family, endog", _endog_inside)
def test_endog_inside_support(family, endog):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GLM(np.asarray(endog, dtype=float), _x_domain, family=family)


def test_endog_outside_support_binomial_counts():
    # the example of GH 9058, counts instead of proportions without n_trials
    endog = np.array([4.0, 10, 3, 2, 4, 3, 18, 7, 9, 12, 36])
    exog = add_constant(np.arange(11.0))
    with pytest.warns(DomainWarning, match="endog has 11 values outside"):
        GLM(endog, exog, family=sm.families.Binomial())
    # the same counts as successes and failures are valid
    endog2 = np.column_stack((endog, 40 - endog))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GLM(endog2, exog, family=sm.families.Binomial())


@pytest.mark.parametrize(
    "scale",
    [2, np.int64(2), np.float32(2.0), np.array(2.0)],
    ids=["int", "int64", "float32", "0-d array"],
)
def test_glm_fixed_scale_numeric_types(scale):
    # Any real number is a fixed scale
    rng = np.random.default_rng(20261126)
    exog = add_constant(rng.standard_normal((80, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(80)
    expected = GLM(endog, exog).fit(scale=2.0)
    res = GLM(endog, exog).fit(scale=scale)
    assert res.scale == 2.0
    assert_allclose(res.bse, expected.bse, rtol=1e-12)
    # the fixed scale multiplies the unscaled covariance
    assert_allclose(res.cov_params(), 2.0 * res.normalized_cov_params, rtol=1e-12)


@pytest.mark.parametrize(
    "scale", [True, np.True_, 2 + 1j, np.array([2.0])],
    ids=["bool", "np.bool_", "complex", "1 element array"],
)
def test_glm_fixed_scale_not_a_number(scale):
    # float(scale) accepted a bool as the scale 1.0
    rng = np.random.default_rng(20261127)
    exog = add_constant(rng.standard_normal((30, 1)))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(30)
    if isinstance(scale, np.ndarray):
        with pytest.warns(FutureWarning, match="Passing scale of type ndarray"):
            res = GLM(endog, exog).fit(scale=scale)
        assert res.scale == 2.0
        return
    with pytest.raises(TypeError, match="scale must be float_like"):
        GLM(endog, exog).fit(scale=scale)


@pytest.mark.parametrize("scale", [Decimal("2.0"), b"2.0"], ids=["Decimal", "bytes"])
def test_glm_fixed_scale_converted_deprecated(scale):
    rng = np.random.default_rng(2027010105)
    exog = add_constant(rng.standard_normal((80, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(80)
    expected = GLM(endog, exog).fit(scale=2.0)
    with pytest.warns(FutureWarning, match="Passing scale of type"):
        res = GLM(endog, exog).fit(scale=scale)
    assert res.scale == 2.0
    assert_allclose(res.bse, expected.bse, rtol=1e-12)


# Gamma data like the example of GH 1932, where the mean increases with x, so
# that the inverse power link needs a mean close to zero. The reference is
# R 4.6.2, glm(y ~ x1 + x2, family=Gamma(link="inverse"), start=c(1 / mean(y),
# 0, 0), control=glm.control(epsilon=1e-12)). R fails from its own starting
# values with "no valid set of coefficients has been found".
GAMMA_INVERSE_PARAMS = {
    0: [0.622137519631, -0.096427659888, -0.060514370014],
    1: [0.649577479549, -0.080482921271, -0.107084121047],
    92: [0.620536575993, -0.057272797354, -0.091800523304],
}
GAMMA_INVERSE_DEVIANCE = {0: 20.003321231808, 1: 8.962101111978, 92: 21.407433069709}


@pytest.mark.parametrize("scale", [None, "X2", "dev", 2.5])
def test_scale_is_python_float(scale):
    rng = np.random.default_rng(0)
    x = add_constant(rng.normal(size=(30, 1)))
    res = GLM(rng.normal(size=30), x).fit(scale=scale)
    assert type(res.scale) is float


@pytest.mark.parametrize("scaletype", [None, "dev"])
def test_loglike_complex_step_estimated_scale(scaletype):
    # estimate_scale must keep the imaginary part of a complex-step derivative
    rng = np.random.default_rng(0)
    x = add_constant(rng.normal(size=(30, 1)))
    mod = GLM(rng.normal(size=30), x)
    mod.scaletype = scaletype
    params = np.array([0.1, 0.2])
    score = approx_fprime_cs(params, mod.loglike)
    assert_allclose(score, approx_fprime(params, mod.loglike, centered=True), rtol=1e-6)


def _gamma_inverse_power_data(seed):
    rng = np.random.default_rng(seed)
    exog = -np.log(rng.uniform(size=(100, 3)))
    exog[:, 0] = 1
    endog = exog[:, 1:].sum(1) + rng.uniform(size=100)
    return endog, exog


@pytest.mark.parametrize("start_params", [None, [2.0, 0.0, 0.0]])
@pytest.mark.parametrize("seed", [0, 1, 92])
def test_irls_negative_mean_gamma_inverse_power(seed, start_params):
    # The step from the starting values of the mean (start_params=None), or
    # from start_params, gave negative means, and the fit ended with negative
    # fitted values, also with converged True. GH 1932
    # For seed 92 the step after the restart of the first step is halved, so
    # the parameters of the first full step must not be used for it.
    endog, exog = _gamma_inverse_power_data(seed)
    family = sm.families.Gamma(link=sm.families.links.InversePower())
    with pytest.warns(DomainWarning, match="InversePower link function"):
        mod = GLM(endog, exog, family=family)
    res = mod.fit(start_params=start_params)
    assert res.converged
    assert np.all(res.fittedvalues > 0)
    assert_allclose(res.params, GAMMA_INVERSE_PARAMS[seed], rtol=1e-7)
    assert_allclose(res.deviance, GAMMA_INVERSE_DEVIANCE[seed], rtol=1e-8)


@pytest.mark.parametrize(
    "family, monotone",
    [
        (sm.families.Gamma(LINKS.InversePower()), True),
        (sm.families.InverseGaussian(LINKS.InversePower()), False),
    ],
)
def test_irls_start_step_halved_only_for_canonical_link(monkeypatch, family, monotone):
    # On these data the step from the starting values of the mean gives
    # negative means for both families. It is only halved for the canonical
    # link, other links keep the full steps of IRLS. GH 1932
    endog, exog = _gamma_inverse_power_data(0)
    calls = []
    halve = GLM._halve_start_step

    def spy(self, lin_pred, lin_pred_prev):
        calls.append(bool(np.any(self.family.fitted(lin_pred) < 0)))
        return halve(self, lin_pred, lin_pred_prev)

    monkeypatch.setattr(GLM, "_halve_start_step", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        GLM(endog, exog, family=family).fit()
    assert calls == ([True] if monotone else [])


def test_halve_start_step_until_mean_not_negative():
    # The step is halved on the scale of the linear predictor until no mean is
    # negative, here three times for the first observation: -5, -2, -0.5, 0.25
    endog, exog = _gamma_inverse_power_data(0)
    family = sm.families.Gamma(LINKS.InversePower())
    with pytest.warns(DomainWarning, match="InversePower link function"):
        mod = GLM(endog, exog, family=family)
    lin_pred_prev = np.ones_like(endog)
    lin_pred = lin_pred_prev.copy()
    lin_pred[0] = -5.0
    lin_pred, mu = mod._halve_start_step(lin_pred, lin_pred_prev)
    expected = lin_pred_prev.copy()
    expected[0] = 0.25
    assert_allclose(lin_pred, expected, rtol=1e-14)
    assert_allclose(mu, 1 / expected, rtol=1e-14)


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize(
    "family, checked",
    [
        (sm.families.Poisson(), True),
        (sm.families.Gamma(), True),
        (sm.families.InverseGaussian(), True),
        (sm.families.NegativeBinomial(alpha=1.0), True),
        (sm.families.Gaussian(), False),
        (sm.families.Binomial(), False),
        (sm.families.Tweedie(), False),
    ],
)
def test_mean_in_domain(family, checked):
    # A mean of zero is kept, since the inverse of the log link can underflow
    mod = GLM(np.ones(3), np.ones((3, 1)), family=family)
    assert mod._mean_in_domain(np.array([0.0, 1.0, 2.0]))
    assert mod._mean_in_domain(np.array([-1e-10, 1.0, 2.0])) is not checked


@pytest.mark.parametrize("k_exog", [20, 25])
@pytest.mark.parametrize("refit", [False, True])
def test_regularized_no_df_resid(k_exog, refit):
    # With at least as many variables as observations the full model has no
    # residual degrees of freedom, so its Pearson scale cannot be estimated,
    # but the regularized fit and the refit of the selected variables can
    rng = np.random.default_rng(12461)
    exog = rng.standard_normal((20, k_exog))
    endog = 2 * exog[:, 0] + rng.standard_normal(20)
    model = GLM(endog, exog)
    assert model.df_resid == 0
    res = model.fit_regularized(alpha=0.5, L1_wt=1.0, refit=refit)
    selected = np.flatnonzero(res.params)
    assert 0 < selected.size < 20
    assert np.isnan(model.scale)
    if refit:
        res_selected = GLM(endog, exog[:, selected]).fit()
        assert_allclose(res.params[selected], res_selected.params, rtol=1e-10)
        assert_allclose(res.scale, res_selected.scale, rtol=1e-10)
        assert_allclose(res.bse[selected], res_selected.bse, rtol=1e-10)


@pytest.mark.parametrize("retall", [False, True])
@pytest.mark.parametrize("method", ["bfgs", "BFGS", "cg", "ncg"])
def test_gradient_fit_counts_iterations(method, retall):
    # These solvers do not return the number of iterations, the summary showed
    # "No. Iterations: 0"
    rng = np.random.default_rng(20261225)
    exog = add_constant(rng.standard_normal((200, 2)))
    endog = rng.poisson(np.exp(exog @ [0.3, 0.4, 0.3]))
    # the solver calls the callback once per iteration
    solutions = []
    res = GLM(endog, exog, family=sm.families.Poisson()).fit(
        method=method,
        max_start_irls=0,
        start_params=np.zeros(3),
        retall=retall,
        callback=solutions.append,
    )
    assert len(solutions) > 1
    assert res.fit_history["iteration"] == len(solutions)
    shown = re.search(r"No. Iterations:\s+(\d+)", str(res.summary()))
    assert int(shown[1]) == len(solutions)
    # allvecs is only returned if it was asked for
    assert ("allvecs" in res.mle_retvals) is retall
    if retall:
        assert len(res.mle_retvals["allvecs"]) == len(solutions) + 1


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
def test_pred_table_binary_binomial(threshold):
    # GLM pred_table matches the Logit implementation for binary data
    data = sm.datasets.spector.load()
    endog = data.endog
    exog = add_constant(data.exog)
    res_glm = GLM(endog, exog, family=sm.families.Binomial()).fit()
    res_logit = discrete.Logit(endog, exog).fit(disp=0)
    assert_equal(res_glm.pred_table(threshold), res_logit.pred_table(threshold))


def test_pred_table_binary_binomial_zeros():
    # Intercept-only model, which predicts all zeros
    nobs = 10
    endog = np.zeros(nobs)
    endog[[1, 3]] = 1
    res = GLM(endog, np.ones((nobs, 1)), family=sm.families.Binomial()).fit()
    assert_equal(res.pred_table(), np.array([[8.0, 0.0], [2.0, 0.0]]))


def test_pred_table_not_supported():
    rng = np.random.default_rng(9876)
    nobs = 50
    exog = add_constant(rng.standard_normal(nobs))

    endog = rng.standard_normal(nobs)
    res = GLM(endog, exog, family=sm.families.Gaussian()).fit()
    with pytest.raises(NotImplementedError):
        res.pred_table()

    endog = rng.integers(0, 5, size=nobs)
    res = GLM(endog, exog, family=sm.families.Poisson()).fit()
    with pytest.raises(NotImplementedError):
        res.pred_table()

    # Count endog with more than one trial per observation
    successes = rng.integers(1, 6, size=nobs)
    failures = rng.integers(1, 6, size=nobs)
    counts = np.column_stack((successes, failures))
    res = GLM(counts, exog, family=sm.families.Binomial()).fit()
    with pytest.raises(NotImplementedError):
        res.pred_table()

    # Count endog where the observed proportions happen to be 0 or 1
    counts = np.zeros((nobs, 2))
    counts[::2, 1] = 5
    counts[1::2, 0] = 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerfectSeparationWarning)
        res = GLM(counts, exog, family=sm.families.Binomial()).fit()
    with pytest.raises(NotImplementedError):
        res.pred_table()

    # Proportion endog
    endog = rng.uniform(0.05, 0.95, size=nobs)
    res = GLM(endog, exog, family=sm.families.Binomial()).fit()
    with pytest.raises(NotImplementedError):
        res.pred_table()


@pytest.mark.parametrize("threshold", [np.nan, 1.5, -0.1, True, "0.5", None])
def test_pred_table_invalid_threshold(threshold):
    data = sm.datasets.spector.load()
    exog = add_constant(data.exog)
    res = GLM(data.endog, exog, family=sm.families.Binomial()).fit()
    with pytest.raises((TypeError, ValueError)):
        res.pred_table(threshold)


@pytest.mark.parametrize("mean, alpha", [(0.05, 0.12), (0.02, 0.06)])
def test_elastic_net_line_search_penalty(mean, alpha):
    # The line search left out the L1 penalty, and from the unpenalized
    # estimate the fit returned it, with converged True
    nobs = 1000
    endog = np.zeros(nobs)
    endog[: int(mean * nobs)] = 1
    model = GLM(endog, np.ones((nobs, 1)), family=sm.families.Poisson())
    res = model.fit_regularized(
        alpha=alpha, L1_wt=1.0, start_params=[np.log(mean)]
    )
    assert res.converged
    # exp(b) - mean - alpha = 0 is the minimum for a negative coefficient b,
    # the tolerance is that of the coordinate descent
    assert_allclose(res.params, [np.log(mean + alpha)], rtol=1e-7)


@pytest.mark.parametrize(
    "family, nobs, share, coefs, alpha",
    [
        (sm.families.Poisson(), 1000, 0.2, [3, -4, 0.3], 0.3),
        (sm.families.Binomial(), 500, 0.1, [-1, 4, 0.3], 0.01),
    ],
)
def test_elastic_net_warm_start(family, nobs, share, coefs, alpha):
    # a dummy of a group with a large effect, from the unpenalized estimates
    rng = np.random.default_rng(20261231)
    dummy = (rng.uniform(size=nobs) < share).astype(float)
    exog = np.column_stack((np.ones(nobs), dummy, rng.normal(size=nobs)))
    mean = family.link.inverse(exog @ coefs)
    if isinstance(family, sm.families.Poisson):
        endog = rng.poisson(mean)
    else:
        endog = (rng.uniform(size=nobs) < mean).astype(float)
    model = GLM(endog, exog, family=family)
    res = model.fit_regularized(
        alpha=alpha, L1_wt=1.0, start_params=model.fit().params
    )
    assert res.converged

    # the optimality conditions of -loglike / nobs + alpha * sum(abs(params))
    grad = -model.score(res.params, scale=1) / nobs
    nonzero = res.params != 0
    # the tolerance of the coordinate descent
    assert_allclose(
        grad[nonzero], -alpha * np.sign(res.params[nonzero]), rtol=0, atol=1e-6
    )
    assert np.all(np.abs(grad[~nonzero]) <= alpha + 1e-6)


def test_pred_table_threshold_bounds():
    data = sm.datasets.spector.load()
    endog = data.endog
    exog = add_constant(data.exog)
    res = GLM(endog, exog, family=sm.families.Binomial()).fit()
    n0 = (endog == 0).sum()
    n1 = (endog == 1).sum()
    # A threshold of 0 predicts every observation as 1, a threshold of 1
    # predicts every observation as 0.
    assert_equal(res.pred_table(0.0), np.array([[0.0, n0], [0.0, n1]]))
    assert_equal(res.pred_table(1.0), np.array([[n0, 0.0], [n1, 0.0]]))


# Reference values from R for a grid of family, link and weights, and for the
# post-estimation results. The scripts results/generate_results_glm_grid.R and
# results/generate_results_glm_extra.R state the packages and versions.
_RESULTS_DIR = Path(__file__).resolve().parent / "results"
_R_DATA = pd.read_csv(_RESULTS_DIR / "glm_grid_data.csv")
_R_GRID = pd.read_csv(
    _RESULTS_DIR / "glm_grid_r.csv", index_col=["family", "link", "weights"]
)
_R_EXTRA = pd.read_csv(
    _RESULTS_DIR / "glm_extra_r.csv", index_col=["stat", "case", "weights"]
).sort_index()
_R_LINKS = {
    "identity": sm.families.links.Identity,
    "log": sm.families.links.Log,
    "inverse": sm.families.links.InversePower,
    "inverse_squared": sm.families.links.InverseSquared,
    "sqrt": sm.families.links.Sqrt,
    "power_m0.5": lambda: sm.families.links.Power(-0.5),
    "power_m1.5": lambda: sm.families.links.Power(-1.5),
    "logit": sm.families.links.Logit,
    "probit": sm.families.links.Probit,
    "cauchit": sm.families.links.Cauchy,
    "cloglog": sm.families.links.CLogLog,
    "loglog": sm.families.links.LogLog,
    "logc": sm.families.links.LogC,
    "nbinom": lambda: sm.families.links.NegativeBinomial(alpha=0.6),
}
_R_FAMILIES = {
    "gaussian": sm.families.Gaussian,
    "gamma": sm.families.Gamma,
    "invgauss": sm.families.InverseGaussian,
    "poisson": sm.families.Poisson,
    "negbin": lambda link: sm.families.NegativeBinomial(link, alpha=0.6),
    "binomial": sm.families.Binomial,
    "tweedie1.5": lambda link: sm.families.Tweedie(link, var_power=1.5),
    "tweedie2.5": lambda link: sm.families.Tweedie(link, var_power=2.5),
}
_R_FIXED_SCALE = ("poisson", "negbin", "binomial")


def _r_model(family, link, weights="none", exog=None):
    # weights "freq" are freq_weights, which are repeated rows in R, "var" are
    # var_weights, the weights of R glm, and "all" has both and an offset
    data = _R_DATA
    if family == "binomial":
        successes = data["binomial"]
        endog = np.column_stack((successes, data["trials"] - successes))
    else:
        column = {"tweedie1.5": "tweedie", "tweedie2.5": "gamma"}.get(family, family)
        endog = data[column].to_numpy(dtype=float)
    if exog is None:
        exog = add_constant(data[["x1", "x2"]].to_numpy())
    kwds = {}
    if weights in ("freq", "all"):
        kwds["freq_weights"] = data["fw"].to_numpy()
    if weights in ("var", "all", "var_offset"):
        kwds["var_weights"] = data["vw"].to_numpy()
    if weights in ("all", "var_offset"):
        kwds["offset"] = data["off"].to_numpy()
    with warnings.catch_warnings():
        # links that do not respect the domain of the mean
        warnings.simplefilter("ignore", DomainWarning)
        if (family, link) == ("negbin", "sqrt"):
            link = sm.families.links.Power(0.5)
        else:
            link = _R_LINKS[link]()
        return GLM(endog, exog, family=_R_FAMILIES[family](link), **kwds)


def _r_case(case, weights="none", exog=None):
    family, link = case.rsplit("_", 1)
    return _r_model(family, link, weights, exog)


def _r_extra(stat, case, weights="none"):
    return _R_EXTRA.loc[(stat, case, weights)].dropna().to_numpy()


def _r_fit(mod, **kwds):
    # The error of the estimates at the default tolerance is larger than that
    # of the reference values
    return mod.fit(tol=1e-12, tol_criterion="params", maxiter=300, **kwds)


def _r_ids(index):
    return ["-".join(key) for key in index]


@pytest.mark.parametrize("case", _R_GRID.index, ids=_r_ids(_R_GRID.index))
def test_glm_grid_r(case):
    # estimates, nonrobust standard errors with expected and observed
    # information, and goodness of fit
    family, link, weights = case
    res_r = _R_GRID.loc[case]
    params, eim, oim = (
        res_r.filter(regex=f"^{name}[0-2]$").to_numpy()
        for name in ("params", "eim", "oim")
    )
    mod = _r_model(family, link, weights)
    res = _r_fit(mod)
    # relative to the standard errors, some parameters are close to zero
    assert_allclose(res.params, params, rtol=0, atol=1e-6 * eim.min())
    assert_allclose(res.bse, eim, rtol=1e-6)
    with warnings.catch_warnings():
        # the log-likelihood of Tweedie with power > 2 is nan, so that the
        # convergence is not checked
        warnings.simplefilter("ignore", ConvergenceWarning)
        res_newton = mod.fit(method="newton", start_params=res.params)
    assert_allclose(res_newton.bse, oim, rtol=1e-6)
    # Hessian at the estimates of R
    for observed, bse in ((True, oim), (False, eim)):
        hess = mod.hessian(params, scale=res_r["scale"], observed=observed)
        assert_allclose(np.sqrt(np.diag(np.linalg.inv(-hess))), bse, rtol=1e-7)

    assert_equal(res.df_resid, res_r["df_resid"])
    assert_allclose(res.deviance, res_r["deviance"], rtol=1e-9)
    assert_allclose(res.null_deviance, res_r["null_deviance"], rtol=1e-9)
    assert_allclose(res.pearson_chi2, res_r["pearson"], rtol=1e-7)
    assert_allclose(res.scale, res_r["scale"], rtol=1e-7)
    if family != "tweedie2.5":
        # llf in R is the sum of the log densities at the Pearson scale. It is
        # the default llf, except for the Gaussian family with identity link,
        # whose llf is concentrated.
        assert_allclose(res.llf_scaled(res.scale), res_r["llf"], rtol=1e-8)
        if (family, link) != ("gaussian", "identity"):
            assert_allclose(res.llf, res_r["llf"], rtol=1e-8)


@pytest.mark.parametrize("case", _R_GRID.index, ids=_r_ids(_R_GRID.index))
def test_glm_grid_robust_cov_r(case):
    # R sandwich has the expected information as bread. The values with the
    # observed information, the default here, use the meat of R sandwich.
    res_r = _R_GRID.loc[case]
    mod = _r_model(*case)
    unit = _R_DATA["unit"].to_numpy()
    two_way = _R_DATA[["unit", "time"]].to_numpy()
    cluster = {"groups": unit, "use_correction": False}
    start_params = _r_fit(mod).params
    with warnings.catch_warnings():
        # cov_type not fully supported with var_weights
        warnings.simplefilter("ignore", SpecificationWarning)
        # the log-likelihood of Tweedie with power > 2 is nan
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, cov_type, cov_kwds in (
            ("hc0", "HC0", None),
            ("cl", "cluster", cluster),
            ("cl2", "cluster", {"groups": two_way, "use_correction": False}),
        ):
            expected = res_r.filter(regex=f"^{name}_oim[0-2]$").to_numpy()
            res = _r_fit(
                mod, start_params=start_params, cov_type=cov_type, cov_kwds=cov_kwds
            )
            with np.errstate(invalid="ignore"):
                # variances with two-way clusters can be negative, and nan in R
                bse = res.bse
            assert_allclose(bse, expected, rtol=1e-6)
        # the default correction is the one of vcovCL with type="HC1"
        for name, cov_type, cov_kwds in (
            ("hc0", "HC0", None),
            ("cl", "cluster", {"groups": unit}),
        ):
            expected = res_r.filter(regex=f"^{name}_eim[0-2]$").to_numpy()
            res = mod.fit(
                method="newton",
                optim_hessian="eim",
                start_params=start_params,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
            )
            assert_allclose(res.bse, expected, rtol=1e-6)


_R_AIC = _R_GRID.index[_R_GRID["aic"].notna()]
_R_AIC = [key for key in _R_AIC if not key[0].startswith("tweedie")]


@pytest.mark.parametrize("case", _R_AIC, ids=_r_ids(_R_AIC))
def test_glm_grid_info_criteria_r(case):
    res_r = _R_GRID.loc[case]
    res = _r_fit(_r_model(*case))
    if case[0] in _R_FIXED_SCALE:
        assert_allclose(res.aic, res_r["aic"], rtol=1e-8)
        assert_allclose(res.bic, res_r["bic"], rtol=1e-8)
        return
    # R differs from the default if the scale is estimated: it uses the
    # deviance / nobs as scale of the log-likelihood instead of the Pearson
    # chi2 / df_resid, and it counts the scale as a parameter, dk_params=1
    nobs = res.model.wnobs
    dllf = res.llf_scaled(res.deviance / nobs) - res.llf
    for crit in ("aic", "bic"):
        value = res.info_criteria(crit, dk_params=1) - 2 * dllf
        assert_allclose(value, res_r[crit], rtol=1e-8)


def test_glm_qaic_aic_tweedie_eql_r():
    for case in ("poisson_log", "negbin_log"):
        res = _r_fit(_r_case(case))
        # MuMIn::QAIC counts the given chat as a parameter
        value = res.info_criteria("qaic", scale=1.7, dk_params=1)
        assert_allclose(value, _r_extra("qaic", case), rtol=1e-8)

    # tweedie_AIC has the conventions of R for the scale, see above
    res = _r_fit(_r_case("tweedie1.5_log"))
    llf = res.llf_scaled(res.deviance / res.nobs)
    aic = -2 * llf + 2 * (res.df_model + 2)
    assert_allclose(aic, _r_extra("aic_tweedie", "tweedie1.5_log"), rtol=1e-8)

    # The extended quasi-likelihood is the saddlepoint density
    mod = _r_case("tweedie1.5_log")
    family = sm.families.Tweedie(mod.family.link, var_power=1.5, eql=True)
    res = _r_fit(GLM(mod.endog, mod.exog, family=family))
    assert_allclose(res.llf, _r_extra("llf_eql", "tweedie1.5_log"), rtol=1e-8)


@pytest.mark.parametrize("case", ["negbin_log", "tweedie1.5_log", "tweedie2.5_log"])
def test_glm_resid_anscombe_r(case):
    # The reference is the definition, integrated numerically in R
    res = _r_fit(_r_case(case))
    expected = _r_extra("anscombe", case)
    assert_allclose(res.resid_anscombe_unscaled[:6], expected, rtol=1e-6)


def test_negbin_resid_anscombe_committee():
    # The stored Anscombe residuals do not have the factors y^(2/3) and
    # mu^(2/3) of the hypergeometric function in the integral of V(t)^(-1/3),
    # and add the term for V(t) = t. They are not a transformation of endog to
    # normality, so they are not a reference for resid_anscombe.
    from .results.results_glm import Committee

    y = sm.datasets.committee.load().endog.to_numpy(dtype=float)
    res2 = Committee()
    mu = y - res2.resids[:, 4]
    hyp_y, hyp_mu = (special.hyp2f1(2 / 3, 1 / 3, 5 / 3, -x) for x in (y, mu))
    stored = hyp_y - hyp_mu + 1.5 * (y ** (2 / 3) - mu ** (2 / 3))
    stored /= (mu + mu**2) ** (1 / 6)
    assert_allclose(stored, res2.resids[:, 3], rtol=1e-5)


@pytest.mark.parametrize("weights", ["none", "freq"])
@pytest.mark.parametrize("case", ["poisson_log", "negbin_log", "binomial_logit"])
def test_glm_pseudo_rsquared_r(case, weights):
    # families with a fixed scale
    res = _r_fit(_r_case(case, weights))
    value = [res.pseudo_rsquared("cs"), res.pseudo_rsquared("mcf")]
    assert_allclose(value, _r_extra("prsq", case, weights), rtol=1e-7)


@pytest.mark.parametrize("case", ["gamma_log", "poisson_log", "binomial_cloglog"])
@pytest.mark.parametrize("cov_type", ["hac", "hac_panel", "hac_groupsum"])
def test_glm_hac_r(case, cov_type):
    unit, time = _R_DATA["unit"].to_numpy(), _R_DATA["time"].to_numpy()
    cov_kwds = {
        "hac": {"maxlags": 3},
        "hac_panel": {"groups": unit, "maxlags": 2},
        "hac_groupsum": {"time": time, "maxlags": 2},
    }[cov_type]
    # R sandwich has the expected information as bread
    res = _r_case(case).fit(
        method="newton",
        optim_hessian="eim",
        cov_type=cov_type.replace("_", "-"),
        cov_kwds={"use_correction": False, **cov_kwds},
    )
    assert_allclose(res.bse, _r_extra(cov_type, case), rtol=1e-6)


@pytest.mark.parametrize("case", ["gamma_log", "invgauss_log", "tweedie1.5_log"])
def test_glm_use_t_scale_dev_r(case):
    # R uses the t distribution if the dispersion is estimated
    mod = _r_case(case)
    res = _r_fit(mod, use_t=True)
    assert_allclose(res.pvalues, _r_extra("pvalues_t", case), rtol=1e-6)
    conf_int = res.conf_int().ravel(order="F")
    assert_allclose(conf_int, _r_extra("conf_int_t", case), rtol=1e-6)
    res = _r_fit(mod, scale="dev")
    assert_allclose(res.bse, _r_extra("bse_dev", case), rtol=1e-6)


_R_MARGEFF = [key for key in _R_EXTRA.index if key[0].startswith("margeff")]


@pytest.mark.parametrize("key", _R_MARGEFF, ids=_r_ids(_R_MARGEFF))
def test_glm_margeff_r(key):
    stat, case, weights = key
    res = _r_fit(_r_case(case, weights))
    margeff = res.get_margeff(method=stat.split("_")[1])
    value = np.r_[margeff.margeff, margeff.margeff_se]
    assert_allclose(value, _r_extra(*key), rtol=1e-6)


@pytest.mark.parametrize("case", ["gamma_log", "gamma_inverse", "binomial_cloglog"])
def test_glm_get_prediction_r(case):
    # models with var_weights and offset
    res = _r_fit(_r_case(case, "var_offset"))
    exog = np.array([[1, -0.5, 0.1], [1, 0, 0.9], [1, 0.8, 0.4]])
    expected = _r_extra("predict", case, "var_offset")
    for which in (None, "mean"):
        pred = res.get_prediction(exog, offset=[0.1, -0.2, 0.3], which=which)
        value = np.r_[pred.predicted_mean if which is None else pred.predicted, pred.se]
        assert_allclose(value, expected, rtol=1e-6)

    # agg_weights are not normalized, wts of avg_predictions are
    agg_weights = (_R_DATA["vw"] / _R_DATA["vw"].mean()).to_numpy()
    pred = res.get_prediction(which="mean", average=True, agg_weights=agg_weights)
    value = np.r_[pred.predicted, pred.se]
    expected = _r_extra("predict_average", case, "var_offset")
    assert_allclose(value, expected, rtol=1e-6)


_R_SCORE = [key[1:] for key in _R_EXTRA.index if key[0] == "score_joint"]


@pytest.mark.parametrize("case, weights", _R_SCORE, ids=_r_ids(_R_SCORE))
def test_glm_score_test_r(case, weights):
    # The scale is that of the restricted model, as in glm.scoretest. It is
    # given as dispersion to anova, which has that of the full model by default.
    extra = np.column_stack((_R_DATA["x1"] ** 2, _R_DATA["x1"] * _R_DATA["x2"]))
    res = _r_fit(_r_case(case, weights))
    expected = _r_extra("score_joint", case, weights)
    expected_z = _r_extra("score_separate", case, weights)
    with warnings.catch_warnings():
        # score test has not been verified with weights
        warnings.simplefilter("ignore", UserWarning)
        joint = res.score_test(extra, observed=False)
        separate = res.score_test(extra, observed=False, hypothesis="separate")
    assert_allclose([joint.statistic, joint.pvalue], expected, rtol=1e-6)
    assert_allclose(separate.statistic[-2:], expected_z, rtol=1e-6)
    assert_allclose(
        res.model.score_test(res.params, exog_extra=extra, observed=False)[:2],
        expected,
        rtol=1e-6,
    )


@pytest.mark.parametrize("case", ["gamma_log", "binomial_cloglog"])
def test_glm_score_test_observed_r(case):
    # rtol: the derivatives in R are numerical
    extra = np.column_stack((_R_DATA["x1"] ** 2, _R_DATA["x1"] * _R_DATA["x2"]))
    res = _r_fit(_r_case(case))
    expected = _r_extra("score_joint_oim", case)[0]
    assert_allclose(res.score_test(extra).statistic, expected, rtol=1e-6)
    stat = res.model.score_test(res.params, exog_extra=extra)[0]
    assert_allclose(stat, expected, rtol=1e-6)


@pytest.mark.parametrize("case", ["gamma_log", "poisson_log"])
def test_glm_score_test_hc0_r(case):
    # generalized score test of mmmgee, which uses the uncentered outer product
    # of the scores and the expected information
    extra = np.column_stack((_R_DATA["x1"] ** 2, _R_DATA["x1"] * _R_DATA["x2"]))
    res = _r_fit(_r_case(case))
    stat = res.score_test(extra, cov_type="HC0", demean=False, observed=False)
    expected = _r_extra("score_hc0", case)
    assert_allclose([stat.statistic, stat.pvalue], expected, rtol=1e-6)


def test_glm_influence_var_weights_r():
    res_r = pd.read_csv(_RESULTS_DIR / "glm_influence_r.csv")
    res = _r_fit(_r_case("gamma_log", "var"))
    # R uses the expected information
    infl = res.get_influence(observed=False)
    # atol: some values are close to zero
    kwds = {"rtol": 1e-6, "atol": 1e-9}
    dfbeta = res_r.filter(regex="^dfbeta[0-2]$")
    assert_allclose(infl.d_params, dfbeta, **kwds)
    assert_allclose(infl.hat_matrix_diag, res_r["hat"], rtol=1e-6)
    assert_allclose(infl.cooks_distance[0], res_r["cooks"], **kwds)
    assert_allclose(infl.resid_studentized, res_r["rstandard"], **kwds)
    # R scales with sigma of the fit without the observation, we use the scale
    # of the full sample
    factor = np.sqrt(res.scale) / res_r["sigma_i"].to_numpy()
    dfbetas = res_r.filter(regex="^dfbetas")
    assert_allclose(infl.dfbetas * factor[:, None], dfbetas, **kwds)
    # DFFITS on the scale of the linear predictor. The delta method standard
    # error of the mean gives the same ratio.
    assert_allclose(infl.d_linpred_scaled * factor, res_r["dffits"], **kwds)
    assert_allclose(infl.d_fittedvalues_scaled * factor, res_r["dffits"], **kwds)


_R_ENET = [key for key in _R_EXTRA.index if key[0].startswith("enet")]


@pytest.mark.parametrize("key", _R_ENET, ids=_r_ids(_R_ENET))
def test_glm_fit_regularized_glmnet(key):
    stat, case, weights = key
    data = _R_DATA
    x1, x2 = data["x1"], data["x2"]
    exog = np.column_stack((x1, x2, x1**2, x1 * x2, data["time"] / 8))
    mod = _r_case(case, weights, add_constant(exog))
    l1_wt = {"enet_lasso": 1, "enet_half": 0.5, "enet_ridge": 0}[stat]
    # glmnet does not penalize the constant, and it divides the weights by
    # their sum, while var_weights are not normalized in fit_regularized
    alpha = 0.01 * np.r_[0, np.ones(5)] * np.mean(mod.var_weights)
    if l1_wt == 0:
        # the default, bfgs, stops at a gradient of 1e-5
        kwds = {"opt_method": "newton-cg"}
    else:
        kwds = {"maxiter": 5000, "cnvrg_tol": 1e-8}
    res = mod.fit_regularized(alpha=alpha, L1_wt=l1_wt, **kwds)
    expected = _r_extra(*key)
    # atol: tolerance of the optimizers
    assert_allclose(res.params, expected, rtol=0, atol=1e-5)
    if l1_wt == 1:
        assert_equal(res.params == 0, expected == 0)
    if (stat, case) == ("enet_lasso", "gamma_log"):
        # unpenalized fit of the selected variables
        refit = mod.fit_regularized(alpha=alpha, L1_wt=1, refit=True, **kwds)
        keep = np.flatnonzero(expected)
        value = np.r_[refit.params[keep], refit.bse[keep]]
        assert_allclose(value, _r_extra("refit", case), rtol=1e-6)
