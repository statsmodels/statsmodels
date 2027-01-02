
import contextlib
import pickle
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pytest
from scipy import optimize, special, stats

from statsmodels import datasets
from statsmodels._options import option_context
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import (
    GeneralizedPoisson,
    NegativeBinomialP,
    Poisson,
)
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFGeneralizedPoisson,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
from statsmodels.distributions.discrete import (
    truncatednegbin,
    truncatedpoisson,
)
from statsmodels.iolib.summary import Summary
from statsmodels.regression.tests.test_gmm_poisson import DATA
from statsmodels.tools.numdiff import approx_fprime, approx_hess
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
)
from statsmodels.tools.testing import Holder, warns_or_none
from statsmodels.tools.tools import add_constant

from .results import (
    results_truncated as results_t,
    results_truncated_st as results_ts,
)
from .results.results_discrete import RandHIE
from .results.results_r import load_results_r
from .test_count_model import (
    _check_term_tests_use_formula_params,
    _term_test_data,
)
from .test_discrete import (
    CheckL1Compatability,
    CheckLikelihoodModelL1,
    _check_l1_r,
    load_randhie,
)

QC_MATCH = "QC check did not pass|Could not trim params automatically"

class CheckResults:
    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-5, rtol=1e-5)

    def test_llf(self):
        assert_allclose(self.res1.llf, self.res2.llf, atol=1e-5, rtol=1e-7)

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3, rtol=1e-5)

    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=1e-3)

    def test_aic(self):
        assert_allclose(self.res1.aic, self.res2.aic, atol=1e-2, rtol=1e-12)

    def test_bic(self):
        assert_allclose(self.res1.bic, self.res2.bic, atol=1e-2, rtol=1e-12)

    def test_fit_regularized(self):
        model = self.res1.model
        alpha = np.ones(len(self.res1.params))

        # trim_mode "auto" sets parameters to zero when the solver stops close to
        # but not at the optimum, which depends on the version of SciPy
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            # This does not catch all Convergence warnings, why?
            res_reg = model.fit_regularized(
                alpha=alpha * 0.01, disp=0, trim_mode="off"
            )

        assert_allclose(res_reg.params, self.res1.params, rtol=1e-3, atol=5e-3)
        assert_allclose(res_reg.bse, self.res1.bse, rtol=1e-3, atol=5e-3)


class TestTruncatedLFPoissonModel(CheckResults):
    @classmethod
    def setup_class(cls):
        data = datasets.randhie.load()
        exog = add_constant(np.asarray(data.exog)[:, :4], prepend=False)
        mod = TruncatedLFPoisson(data.endog, exog, truncation=5)
        cls.res1 = mod.fit(method="newton", maxiter=500)
        res2 = RandHIE()
        res2.truncated_poisson()
        cls.res2 = res2


class TestZeroTruncatedLFPoissonModel(CheckResults):
    @classmethod
    def setup_class(cls):
        data = datasets.randhie.load()
        exog = add_constant(np.asarray(data.exog)[:, :4], prepend=False)
        mod = TruncatedLFPoisson(data.endog, exog, truncation=0)
        cls.res1 = mod.fit(maxiter=500)
        res2 = RandHIE()
        res2.zero_truncated_poisson()
        cls.res2 = res2


class TestZeroTruncatedNBPModel(CheckResults):
    @classmethod
    def setup_class(cls):
        data = datasets.randhie.load()
        exog = add_constant(np.asarray(data.exog)[:, :3], prepend=False)
        mod = TruncatedLFNegativeBinomialP(data.endog, exog, truncation=0)
        cls.res1 = mod.fit(maxiter=500, gtol=1e-8)
        res2 = RandHIE()
        res2.zero_truncted_nbp()
        cls.res2 = res2

    def test_conf_int(self):
        pass


class TestTruncatedLFPoisson_predict:
    @classmethod
    def setup_class(cls):
        cls.expected_params = [1, 0.5]
        rs = np.random.RandomState(123)
        nobs = 200
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = exog.dot(cls.expected_params)
        cls.endog = truncatedpoisson.rvs(
            mu_true, 0, size=mu_true.shape, random_state=rs
        )
        model = TruncatedLFPoisson(cls.endog, exog, truncation=0)
        cls.res = model.fit(method="bfgs", maxiter=5000)

    def test_mean(self):
        assert_allclose(
            self.res.predict().mean(), self.endog.mean(), atol=2e-1, rtol=2e-1
        )

    def test_var(self):
        v = self.res.predict(which="var").mean()
        assert_allclose(v, self.endog.var(), atol=2e-1, rtol=2e-1)

    def test_predict_prob(self):
        res = self.res

        pr = res.predict(which="prob")
        pr2 = truncatedpoisson.pmf(
            np.arange(8), res.predict(which="mean-main")[:, None], 0
        )
        assert_allclose(pr, pr2, rtol=1e-10, atol=1e-10)


class TestTruncatedNBP_predict:
    @classmethod
    def setup_class(cls):
        cls.expected_params = [1, 0.5, 0.5]
        rs = np.random.RandomState(1234)
        nobs = 200
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = np.exp(exog.dot(cls.expected_params[:-1]))
        cls.endog = truncatednegbin.rvs(
            mu_true, cls.expected_params[-1], 2, 0, size=mu_true.shape, random_state=rs
        )
        model = TruncatedLFNegativeBinomialP(cls.endog, exog, truncation=0, p=2)
        cls.res = model.fit(method="nm", maxiter=5000, maxfun=5000)

    def test_mean(self):
        assert_allclose(
            self.res.predict().mean(), self.endog.mean(), atol=2e-1, rtol=2e-1
        )

    def test_var(self):
        v = self.res.predict(which="var").mean()
        assert_allclose(v, self.endog.var(), atol=1e-1, rtol=1e-2)

    def test_predict_prob(self):
        res = self.res

        pr = res.predict(which="prob")
        pr2 = truncatednegbin.pmf(
            np.arange(29), res.predict(which="mean-main")[:, None], res.params[-1], 2, 0
        )
        assert_allclose(pr, pr2, rtol=1e-10, atol=1e-10)


class CheckTruncatedST:

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2

        assert_allclose(res1.llf, res2.ll, rtol=1e-8)
        assert_allclose(res1.llnull, res2.ll_0, rtol=5e-6)
        pt2 = res2.params_table
        # Stata has different parameterization of alpha for negbin
        k = res1.model.exog.shape[1]
        assert_allclose(res1.params[:k], res2.params[:k], atol=1e-5)
        assert_allclose(res1.bse[:k], pt2[:k, 1], atol=1e-5)
        assert_allclose(res1.tvalues[:k], pt2[:k, 2], rtol=5e-4, atol=5e-4)
        assert_allclose(res1.pvalues[:k], pt2[:k, 3], rtol=5e-4, atol=1e-7)

        assert_equal(res1.df_model, res2.df_m)
        assert_allclose(res1.aic, res2.icr[-2], rtol=1e-8)
        assert_allclose(res1.bic, res2.icr[-1], rtol=1e-8)
        nobs = res1.model.endog.shape[0]
        assert_equal((res1.model.endog < 1).sum(), 0)
        # df_resid not available in Stata
        assert_equal(res1.df_resid, nobs - len(res1.params))

    def test_predict(self):
        res1 = self.res1
        res2 = self.res2

        # mean of untruncated distribution
        rdf = res2.margins_means.table
        pred = res1.get_prediction(which="mean-main", average=True)
        assert_allclose(pred.predicted, rdf[0], rtol=5e-5)
        assert_allclose(pred.se, rdf[1], rtol=5e-4, atol=1e-10)
        ci = pred.conf_int()[0]
        assert_allclose(ci[0], rdf[4], rtol=1e-5, atol=1e-10)
        assert_allclose(ci[1], rdf[5], rtol=1e-5, atol=1e-10)

        # mean of untruncated distribution, evaluated and exog.mean()
        ex = res1.model.exog.mean(0)
        rdf = res2.margins_atmeans.table
        pred = res1.get_prediction(ex, which="mean-main")
        assert_allclose(pred.predicted, rdf[0], rtol=5e-5)
        assert_allclose(pred.se, rdf[1], rtol=5e-4, atol=1e-10)
        ci = pred.conf_int()[0]
        assert_allclose(ci[0], rdf[4], rtol=5e-5, atol=1e-10)
        assert_allclose(ci[1], rdf[5], rtol=5e-5, atol=1e-10)

        # mean of truncated distribution, E(y | y > trunc)
        rdf = res2.margins_cm.table
        try:
            pred = res1.get_prediction(average=True)
        except NotImplementedError:
            # not yet implemented for truncation > 0
            pred = None
        if pred is not None:
            assert_allclose(pred.predicted, rdf[0], rtol=5e-5)
            assert_allclose(pred.se, rdf[1], rtol=1e-5, atol=1e-10)
            ci = pred.conf_int()[0]
            assert_allclose(ci[0], rdf[4], rtol=1e-5, atol=1e-10)
            assert_allclose(ci[1], rdf[5], rtol=1e-5, atol=1e-10)

        # predicted probabilites, only subset is common to reference
        ex = res1.model.exog.mean(0)
        rdf = res2.margins_cpr.table
        start_idx = res1.model.truncation + 1
        k = rdf.shape[0] + res1.model.truncation
        pred = res1.get_prediction(which="prob", average=True)
        assert_allclose(pred.predicted[start_idx:k], rdf[:-1, 0], rtol=5e-5)
        assert_allclose(pred.se[start_idx:k], rdf[:-1, 1], rtol=5e-4, atol=1e-10)
        ci = pred.conf_int()[start_idx:k]
        assert_allclose(ci[:, 0], rdf[:-1, 4], rtol=5e-5, atol=1e-10)
        assert_allclose(ci[:, 1], rdf[:-1, 5], rtol=5e-5, atol=1e-10)

        # untruncated predicted probabilites, subset is common to reference
        ex = res1.model.exog.mean(0)
        rdf = res2.margins_pr.table
        k = rdf.shape[0] - 1
        pred = res1.get_prediction(which="prob-base", average=True)
        assert_allclose(pred.predicted[:k], rdf[:-1, 0], rtol=5e-5)
        assert_allclose(pred.se[:k], rdf[:-1, 1], rtol=8e-4, atol=1e-10)
        ci = pred.conf_int()[:k]
        assert_allclose(ci[:, 0], rdf[:-1, 4], rtol=5e-4, atol=1e-10)
        assert_allclose(ci[:, 1], rdf[:-1, 5], rtol=5e-4, atol=1e-10)


class TestTruncatedLFPoissonSt(CheckTruncatedST):
    # test against R pscl
    @classmethod
    def setup_class(cls):
        endog = DATA["docvis"]
        exog_names = ["aget", "totchr", "const"]
        exog = DATA[exog_names]
        cls.res1 = TruncatedLFPoisson(endog, exog).fit(method="bfgs", maxiter=300)
        cls.res2 = results_ts.results_trunc_poisson

        mod_offset = TruncatedLFPoisson(endog, exog, offset=DATA["aget"])
        cls.res_offset = mod_offset.fit(method="bfgs", maxiter=300)

    def test_offset(self):
        res1 = self.res1
        reso = self.res_offset

        paramso = np.asarray(reso.params)
        params1 = np.asarray(res1.params)
        assert_allclose(paramso[1:], params1[1:], rtol=1e-8)
        assert_allclose(paramso[0], params1[0] - 1, rtol=1e-8)
        pred1 = res1.predict()
        predo = reso.predict()
        assert_allclose(predo, pred1, rtol=1e-8)

        ex = res1.model.exog[:5]
        offs = reso.model.offset[:5]
        pred1 = res1.predict(ex, transform=False)
        predo = reso.predict(ex, offset=offs, transform=False)
        assert_allclose(predo, pred1, rtol=1e-8)


class TestTruncatedNegBinSt(CheckTruncatedST):
    # test against R pscl
    @classmethod
    def setup_class(cls):
        endog = DATA["docvis"]
        exog_names = ["aget", "totchr", "const"]
        exog = DATA[exog_names]
        cls.res1 = TruncatedLFNegativeBinomialP(endog, exog).fit(
            method="bfgs", maxiter=300
        )
        cls.res2 = results_ts.results_trunc_negbin

        mod_offset = TruncatedLFNegativeBinomialP(endog, exog, offset=DATA["aget"])
        cls.res_offset = mod_offset.fit(method="bfgs", maxiter=300)

    def test_offset(self):
        # identical, copy of method in TestTruncatedLFPoissonSt
        res1 = self.res1
        reso = self.res_offset

        paramso = np.asarray(reso.params)
        params1 = np.asarray(res1.params)
        assert_allclose(paramso[1:], params1[1:], rtol=1e-8)
        assert_allclose(paramso[0], params1[0] - 1, rtol=1e-8)
        pred1 = res1.predict()
        predo = reso.predict()
        assert_allclose(predo, pred1, rtol=1e-8)

        ex = res1.model.exog[:5]
        offs = reso.model.offset[:5]
        pred1 = res1.predict(ex, transform=False)
        predo = reso.predict(ex, offset=offs, transform=False)
        assert_allclose(predo, pred1, rtol=1e-8)


class TestTruncatedLFPoisson1St(CheckTruncatedST):
    # test against R pscl
    @classmethod
    def setup_class(cls):
        endog = DATA["docvis"]
        exog_names = ["aget", "totchr", "const"]
        exog = DATA[exog_names]
        cls.res1 = TruncatedLFPoisson(endog, exog, truncation=1).fit(
            method="bfgs", maxiter=300
        )
        cls.res2 = results_ts.results_trunc_poisson1


class TestTruncatedNegBin1St(CheckTruncatedST):
    # test against R pscl
    @classmethod
    def setup_class(cls):
        endog = DATA["docvis"]
        exog_names = ["aget", "totchr", "const"]
        exog = DATA[exog_names]
        cls.res1 = TruncatedLFNegativeBinomialP(endog, exog, truncation=1).fit(
            method="newton", maxiter=300
        )  # "bfgs" is not close enough
        cls.res2 = results_ts.results_trunc_negbin1


class TestHurdlePoissonR:
    # test against R pscl
    @classmethod
    def setup_class(cls):
        endog = DATA["docvis"]
        exog_names = ["const", "aget", "totchr"]
        exog = DATA[exog_names]
        cls.res1 = HurdleCountModel(endog, exog).fit(method="newton", maxiter=300)
        cls.res2 = results_t.hurdle_poisson

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2

        assert_allclose(res1.llf, res2.loglik, rtol=1e-8)
        pt2 = res2.params_table
        assert_allclose(res1.params, pt2[:, 0], atol=1e-5)
        assert_allclose(res1.bse, pt2[:, 1], atol=1e-5)
        assert_allclose(res1.tvalues, pt2[:, 2], rtol=5e-4, atol=5e-4)
        assert_allclose(res1.pvalues, pt2[:, 3], rtol=5e-4, atol=1e-7)

        assert_equal(res1.df_resid, res2.df_residual)
        assert_equal(res1.df_model, res2.df_null - res2.df_residual)
        assert_allclose(res1.aic, res2.aic, rtol=1e-8)

        # we have zero model first
        idx = np.concatenate((np.arange(3, 6), np.arange(3)))
        vcov = res2.vcov[idx[:, None], idx]
        assert_allclose(np.asarray(res1.cov_params()), vcov, rtol=1e-4, atol=1e-8)

    @option_context("future.pandas_predict", True)
    def test_predict(self):
        res1 = self.res1
        res2 = self.res2

        ex = res1.model.exog.mean(0, keepdims=True)
        mu1 = res1.results_zero.predict(ex)
        prob_zero = np.exp(-mu1)
        prob_nz = 1 - prob_zero
        assert_allclose(prob_nz, res2.predict_zero, rtol=5e-4, atol=5e-4)
        prob_nz_ = res1.results_zero.model._prob_nonzero(mu1, res1.params[:4])
        assert_allclose(prob_nz_, res2.predict_zero, rtol=5e-4, atol=5e-4)

        mean_main = res1.results_count.predict(ex, which="mean-main")
        assert_allclose(mean_main, res2.predict_mean_main, rtol=5e-4, atol=5e-4)

        prob_main = res1.results_count.predict(ex, which="prob")[0] * prob_nz
        prob_main[0] = np.squeeze(prob_zero)
        assert_allclose(prob_main[:4], res2.predict_prob, rtol=5e-4, atol=5e-4)

        assert_allclose(mean_main * prob_nz, res2.predict_mean, rtol=1e-3, atol=5e-4)

        # with corresponding predict `which`
        m = res1.predict(ex)
        assert_allclose(m, res2.predict_mean, rtol=1e-6, atol=5e-7)
        mm = res1.predict(ex, which="mean-main")
        assert_allclose(mm, res2.predict_mean_main, rtol=1e-7, atol=1e-7)
        mnz = res1.predict(ex, which="mean-nonzero")
        assert_allclose(
            mnz, res2.predict_mean / (1 - res2.predict_prob[0]), rtol=5e-7, atol=5e-7
        )
        prob_main = res1.predict(ex, which="prob-main")
        pt = res1.predict(ex, which="prob-trunc")
        assert_allclose(prob_main / (1 - pt), res2.predict_zero, rtol=5e-4, atol=5e-4)
        probs = res1.predict(ex, which="prob")[0]  # return is 2-dim
        assert_allclose(probs[:4], res2.predict_prob, rtol=1e-5, atol=1e-6)

        # check vectorized and options, consistencey and smoke
        k_ex = 5
        ex5 = res1.model.exog[:k_ex]
        p1a = res1.predict(ex5, which="prob", y_values=np.arange(3))
        p1b = res1.get_prediction(ex5, which="prob", y_values=np.arange(3))
        assert_allclose(p1a, p1b.predicted, rtol=1e-10, atol=1e-10)
        # TODO: two dim prediction not yet supported in frame
        # assert p1b.summary_frame().shape == (4, 4)

        p2a = res1.predict(which="prob", y_values=np.arange(3))
        p2b = res1.get_prediction(which="prob", y_values=np.arange(3), average=True)
        assert_allclose(np.asarray(p2a).mean(0), p2b.predicted, rtol=1e-10, atol=1e-10)

        # TODO: which="var" raises AttributeError
        for which in ["mean", "mean-main", "prob-main", "prob-zero", "linear"]:
            p3a = res1.predict(ex5, which=which)
            p3b = res1.get_prediction(ex5, which=which)
            assert_allclose(p3a, p3b.predicted, rtol=1e-10, atol=1e-10)
            assert p3b.summary_frame().shape == (k_ex, 4)

        # var1 = res1.predict(which="var")
        resid_p1 = res1.resid_pearson[:5]
        resid_p2 = np.asarray(
            [
                -1.5892397298897,
                -0.3239276467705,
                -1.5878941800178,
                0.6613236544236,
                -0.6690997162962,
            ]
        )
        assert_allclose(resid_p1, resid_p2, rtol=1e-5, atol=1e-5)


class TestHurdleNegbinNegbinR:
    # Reference values computed with pscl::hurdle in R on docvis of
    # DATA, docvis ~ aget + totchr | aget + totchr, dist="negbin" and
    # zero.dist="negbin". The R theta is the inverse of alpha of the NB2
    # model. The zero model is weakly identified in this sample (standard
    # errors of 40), the model is evaluated at the R estimates and not fit.
    # Parameters ordered as zero model, alpha of the zero model, count model,
    # alpha of the count model.
    rows = [0, 49, 399, 2999]
    params = np.array(
        [
            6.0341284178959, 0.4020520868373, 7.0800190214666, 1 / 0.129062348024,
            1.4035618605335, 0.0179903999499, 0.2373112871449, 1 / 1.69960127804,
        ]
    )
    llf = -10378.6030249
    mean = [9.15505601196, 3.27113191508, 8.55561245247, 7.06847276708]
    # ratio of the probability of a nonzero count and of the probability of
    # a nonzero count in the count model, type="zero" in R
    ratio = [1.027212655767, 0.775376482262, 1.027875132100, 1.016426094866]
    mean_main = [8.91252260237, 4.21876596713, 8.32359124692, 6.95424173266]
    prob = np.array(
        [
            [0.0184649762457, 0.0652002053562, 0.0739123356266, 0.0765506575349],
            [0.3176433194574, 0.1126953461646, 0.1084324160856, 0.0953183079604],
            [0.0224896892810, 0.0710851721545, 0.0796807331509, 0.0816002820689],
            [0.0475020806207, 0.0873132450421, 0.0947088425767, 0.0938566320116],
        ]
    )

    @classmethod
    def setup_class(cls):
        endog = np.asarray(DATA["docvis"])
        exog = np.asarray(DATA[["const", "aget", "totchr"]])
        cls.exog = exog
        cls.model = HurdleCountModel(endog, exog, dist="negbin", zerodist="negbin")

    def test_loglike(self):
        assert_allclose(self.model.loglike(self.params), self.llf, rtol=1e-9)

    def test_predict(self):
        model, params = self.model, self.params
        exog = self.exog[self.rows]
        assert_allclose(model.predict(params, exog=exog), self.mean, rtol=1e-7)
        assert_allclose(
            model.predict(params, exog=exog, which="mean-main"),
            self.mean_main,
            rtol=1e-7,
        )
        prob_main = model.predict(params, exog=exog, which="prob-main")
        prob_trunc = model.predict(params, exog=exog, which="prob-trunc")
        assert_allclose(prob_main / (1 - prob_trunc), self.ratio, rtol=1e-7)
        prob = model.predict(params, exog=exog, which="prob", y_values=np.arange(4))
        assert_allclose(prob, self.prob, rtol=1e-7)


class CheckHurdlePredict:

    def test_basic(self):
        res1 = self.res1
        res2 = self.res2
        assert res1.df_model == res2.df_model
        # assert res1.df_null == res2.df_null  # not in res1
        assert res1.df_resid == res2.df_resid
        assert res1.model.k_extra == res2.k_extra
        assert len(res1.model.exog_names) == res2.k_params
        assert res1.model.exog_names == res2.exog_names

        # smoke test
        res1.summary()

    def test_score_numerical(self):
        model = self.res1.model
        params = self.res1.params
        analytical_score = model.score(params)
        numerical_score = approx_fprime(params, model.loglike)
        assert_allclose(analytical_score, numerical_score, rtol=1e-3, atol=5e-4)

    def test_score_consistency(self):
        model = self.res1.model
        params = self.res1.params
        score_from_obs = model.score_obs(params).sum(0)
        direct_score = model.score(params)
        assert_allclose(score_from_obs, direct_score, rtol=1e-12)

    def test_hessian_numerical(self):
        model = self.res1.model
        params = self.res1.params
        analytical_hessian = model.hessian(params)
        numerical_hessian = approx_hess(params, model.loglike)
        # The cross-model block is analytically zero but is only zero up to
        # approximation error in approx_hess, and that error scales with the
        # magnitude of the Hessian, so the absolute tolerance has to as well.
        # A fixed atol makes this test depend on the BLAS in use.
        atol = 1e-6 * np.abs(numerical_hessian).max()
        assert_allclose(
            analytical_hessian, numerical_hessian, rtol=1e-4, atol=atol
        )

    def test_predict(self, close_figures):
        res1 = self.res1
        endog = res1.model.endog
        exog = res1.model.exog

        pred_mean = res1.predict(which="mean").mean()
        assert_allclose(pred_mean, endog.mean(), rtol=1e-2)

        mask_nz = endog > 0
        mean_nz = endog[mask_nz].mean()
        pred_mean_nz = res1.predict(which="mean-nonzero").mean()
        assert_allclose(pred_mean_nz, mean_nz, rtol=0.05)
        # Note: the Truncated model is based on different exog
        # prediction for nonzero part is better in nonzero sample than full
        pred_mean_nnz = res1.predict(exog=exog[mask_nz], which="mean-nonzero").mean()
        assert_allclose(pred_mean_nnz, mean_nz, rtol=5e-4)

        pred_mean_nzm = res1.results_count.predict(which="mean").mean()
        assert_allclose(pred_mean_nzm, mean_nz, rtol=5e-4)
        assert_allclose(pred_mean_nzm, pred_mean_nnz, rtol=1e-4)

        # check variance
        pred_var = res1.predict(which="var").mean()
        assert_allclose(pred_var, res1.resid.var(), rtol=0.05)

        pred_var = res1.results_count.predict(which="var").mean()
        assert_allclose(pred_var, res1.resid[endog > 0].var(), rtol=0.05)

        # check probabilities
        freq = np.bincount(endog.astype(int)) / len(endog)
        pred_prob = res1.predict(which="prob").mean(0)
        assert_allclose(pred_prob, freq, rtol=0.005, atol=0.01)
        dia_hnb = res1.get_diagnostic()
        assert_allclose(dia_hnb.probs_predicted.mean(0), pred_prob, rtol=1e-10)
        try:
            dia_hnb.plot_probs()
        except ImportError:
            pass

        pred_prob0 = res1.predict(which="prob-zero").mean(0)
        assert_allclose(pred_prob0, freq[0], rtol=1e-4)
        assert_allclose(pred_prob0, pred_prob[0], rtol=1e-10)


class TestHurdleNegbinSimulated(CheckHurdlePredict):

    @classmethod
    def setup_class(cls):

        nobs = 2000
        exog = np.column_stack((np.ones(nobs), np.linspace(0, 3, nobs)))
        y_fake = np.arange(nobs) // (nobs / 3)  # need some zeros and non-zeros

        # get predicted probabilities for model
        mod = HurdleCountModel(y_fake, exog, dist="negbin", zerodist="negbin")
        p_dgp = np.array([-0.4, 2, 0.5, 0.2, 0.5, 0.5])
        probs = mod.predict(p_dgp, which="prob", y_values=np.arange(50))
        cdf = probs.cumsum(1)
        n = cdf.shape[0]
        cdf = np.column_stack((cdf, np.ones(n)))

        # simulate data,
        # cooked example that doesn't have identification problems
        rng = np.random.default_rng(987456348)
        u = rng.random((n, 1))
        endog = np.argmin(cdf < u, axis=1)

        mod_hnb = HurdleCountModel(endog, exog, dist="negbin", zerodist="negbin")
        cls.res1 = mod_hnb.fit(maxiter=300)

        df_null = 4
        cls.res2 = Holder(
            nobs=nobs,
            k_params=6,
            df_model=2,
            df_null=df_null,
            df_resid=nobs - 6,
            k_extra=df_null - 1,
            exog_names=["zm_const", "zm_x1", "zm_alpha", "const", "x1", "alpha"],
        )


@pytest.mark.parametrize(
    "dist, zerodist, extra",
    [
        ("poisson", "poisson", ([], [])),
        ("negbin", "poisson", ([], ["alpha"])),
        ("poisson", "negbin", (["alpha"], [])),
    ],
)
@pytest.mark.parametrize("fit_method", ["fit", "fit_regularized"])
def test_hurdle_exog_names_dataframe(dist, zerodist, extra, fit_method):
    # The parameters are named by the columns of a pandas exog, with the
    # prefix zm_ for the zero model. For an ndarray they are const, x1, x2.
    # The numbers do not depend on the names.
    endog = DATA["docvis"]
    exog = DATA[["const", "aget", "totchr"]]
    names = ["zm_const", "zm_aget", "zm_totchr"]
    names += ["zm_" + name for name in extra[0]]
    names += ["const", "aget", "totchr"] + extra[1]
    names_arr = ["zm_const", "zm_x1", "zm_x2"]
    names_arr += ["zm_" + name for name in extra[0]]
    names_arr += ["const", "x1", "x2"] + extra[1]

    # alpha of the zero model is barely identified, fewer iterations
    maxiter = 10 if zerodist == "negbin" else 300
    if fit_method == "fit":
        kwds = {"method": "newton", "maxiter": maxiter, "disp": 0}
    else:
        kwds = {"alpha": 0.5, "disp": 0}
    if zerodist == "negbin":
        ctx = warns_or_none(
            ConvergenceWarning,
            match="Maximum Likelihood optim|" + QC_MATCH,
        )
    elif fit_method == "fit_regularized":
        ctx = warns_or_none(ConvergenceWarning, match=QC_MATCH)
    else:
        ctx = contextlib.nullcontext()

    mod = HurdleCountModel(endog, exog, dist=dist, zerodist=zerodist)
    mod_arr = HurdleCountModel(
        endog.to_numpy(), exog.to_numpy(), dist=dist, zerodist=zerodist
    )
    with ctx:
        res = getattr(mod, fit_method)(**kwds)
        res_arr = getattr(mod_arr, fit_method)(**kwds)

    assert res.model.exog_names == names
    assert res.params.index.tolist() == names
    assert res.bse.index.tolist() == names
    assert res.tvalues.index.tolist() == names
    assert res.cov_params().index.tolist() == names
    assert res_arr.model.exog_names == names_arr
    # the labels of the summary are the names
    labels = [row[0].strip() for row in res.summary().tables[1].data[1:]]
    assert labels == names

    assert_allclose(res.params.to_numpy(), res_arr.params, rtol=1e-10)
    assert_allclose(res.bse.to_numpy(), res_arr.bse, rtol=1e-10)
    assert_allclose(res.llf, res_arr.llf, rtol=1e-12)


def test_hurdle_exog_names_predict_refit():
    # predict with a DataFrame exog, the same model fit twice and the
    # model from a formula, which has the names of its design matrix
    endog = DATA["docvis"]
    exog = DATA[["const", "aget", "totchr"]]
    names = ["zm_const", "zm_aget", "zm_totchr", "const", "aget", "totchr"]
    mod = HurdleCountModel(endog, exog)
    res = mod.fit(method="newton", maxiter=300, disp=0)
    res2 = mod.fit(method="newton", maxiter=300, disp=0)
    assert res2.params.index.tolist() == names
    assert_allclose(res2.params, res.params, rtol=1e-12)

    res_arr = HurdleCountModel(endog.to_numpy(), exog.to_numpy()).fit(
        method="newton", maxiter=300, disp=0
    )
    exog_new = exog.iloc[:5]
    for which in ["mean", "mean-main", "prob-zero", "linear"]:
        pred = res.predict(exog_new, which=which)
        pred_arr = res_arr.predict(exog_new.to_numpy(), which=which)
        assert_allclose(pred, pred_arr, rtol=1e-10)
        assert pred.index.equals(exog_new.index)

    mod_f = HurdleCountModel.from_formula("docvis ~ aget + totchr", DATA)
    res_f = mod_f.fit(method="newton", maxiter=300, disp=0)
    names_f = ["zm_Intercept", "zm_aget", "zm_totchr"]
    names_f += ["Intercept", "aget", "totchr"]
    assert res_f.params.index.tolist() == names_f
    assert_allclose(res_f.params.to_numpy(), res.params.to_numpy(), rtol=1e-8)
    # the design matrix of the formula can differ from exog by rounding,
    # which the numerical hessian (approx_hess) of both parts amplifies to
    # about 3e-7 in bse with some numpy versions
    assert_allclose(res_f.bse.to_numpy(), res.bse.to_numpy(), rtol=1e-5)


def _fit_truncated_lf_poisson_for_summary():
    data = datasets.randhie.load()
    exog = add_constant(np.asarray(data.exog)[:, :4], prepend=False)
    mod = TruncatedLFPoisson(data.endog, exog, truncation=5)
    return mod.fit(method="newton", maxiter=500)


def _fit_truncated_negative_binomial_for_summary():
    data = datasets.randhie.load()
    exog = add_constant(np.asarray(data.exog)[:, :3], prepend=False)
    mod = TruncatedLFNegativeBinomialP(data.endog, exog, truncation=0)
    return mod.fit(maxiter=500)


def _fit_hurdle_count_for_summary():
    endog = DATA["docvis"]
    exog_names = ["const", "aget", "totchr"]
    exog = DATA[exog_names]
    return HurdleCountModel(endog, exog).fit(method="newton", maxiter=300)


@pytest.mark.parametrize(
    "fit_func",
    [
        _fit_truncated_lf_poisson_for_summary,
        _fit_truncated_negative_binomial_for_summary,
        _fit_hurdle_count_for_summary,
    ],
    ids=[
        "TruncatedLFPoisson",
        "TruncatedLFNegativeBinomialP",
        "HurdleCountModel",
    ],
)
def test_summary_after_remove_data(fit_func):
    # summary() must still work after remove_data() has been called
    res = fit_func()
    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize("truncation", [0, 2])
@pytest.mark.parametrize("p", [1, 2])
def test_truncated_gp_predict_prob(p, truncation):
    from scipy import special

    # predict(which="prob") raised an AttributeError because the model has no
    # distribution
    endog, exog = _simulate_negbin_counts()
    endog = np.maximum(endog, truncation + 1)
    model = TruncatedLFGeneralizedPoisson(endog, exog, truncation=truncation, p=p)
    params = np.array([0.5, 0.2, -0.1, 0.2])
    alpha = params[-1]
    mu = np.exp(exog @ params[:3])[:, None]
    y = np.arange(400)
    # generalized Poisson, variance mu * (1 + alpha * mu**(p - 1))**2
    a1 = 1 + alpha * mu ** (p - 1)
    a2 = mu + (a1 - 1) * y
    pmf = np.exp(
        np.log(mu) + (y - 1) * np.log(a2) - y * np.log(a1)
        - special.gammaln(y + 1) - a2 / a1
    )
    pmf_trunc = np.where(y > truncation, pmf, 0)
    pmf_trunc = pmf_trunc / (1 - pmf[:, : truncation + 1].sum(1))[:, None]

    probs = model.predict(params, which="prob", y_values=y)
    assert_allclose(probs, pmf_trunc, rtol=1e-8, atol=1e-14)
    assert_allclose(probs.sum(1), 1, rtol=1e-8)
    # the same is used by mean and by a subset of counts
    assert_allclose(
        model.predict(params, which="mean"), probs @ y, rtol=1e-8
    )
    probs_sub = model.predict(params, exog=exog[:3], which="prob", y_values=[3, 0, 5])
    assert_allclose(probs_sub, pmf_trunc[:3][:, [3, 0, 5]], rtol=1e-8, atol=1e-14)


def test_truncated_poisson_dispersion_factor():
    rs = np.random.RandomState(462)
    n = 300
    exog = np.column_stack([np.ones(n), rs.standard_normal(n)])
    lam = np.exp(exog @ [0.5, 0.3])
    endog = rs.poisson(lam)
    endog[endog == 0] = 1  # zero-truncated sample

    mod = TruncatedLFPoisson(endog, exog, truncation=0)
    res = mod.fit(disp=0)

    mu = np.exp(res.predict(which="linear"))
    expected = 1 - mu / (np.exp(mu) - 1)
    assert_allclose(res._dispersion_factor, expected)

    # the NotImplementedError guard is checked before any computation, so
    # a single non-converged iteration is enough to exercise it
    mod_trunc5 = TruncatedLFPoisson(endog, exog, truncation=5)
    # maxiter=1 forces the non-convergence
    with pytest.warns(ConvergenceWarning, match="Maximum Likelihood optim"):
        res_trunc5 = mod_trunc5.fit(disp=0, start_params=res.params, maxiter=1,
                                    skip_hessian=True)
    with pytest.raises(NotImplementedError, match="zero-truncation"):
        _ = res_trunc5._dispersion_factor


def test_truncated_negative_binomial_dispersion_factor():
    rs = np.random.RandomState(463)
    n = 300
    exog = np.column_stack([np.ones(n), rs.standard_normal(n)])
    mu = np.exp(exog @ [0.5, 0.3])
    alpha = 0.3
    endog = rs.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
    endog[endog == 0] = 1

    mod = TruncatedLFNegativeBinomialP(endog, exog, truncation=0, p=2)
    res = mod.fit(disp=0)

    alpha_hat = res.params[-1]
    p = mod.model_main.parameterization
    mu_hat = np.exp(res.predict(which="linear"))
    expected = 1 - alpha_hat * mu_hat ** (p - 1) / (
        np.exp(mu_hat ** (p - 1)) - 1)
    assert_allclose(res._dispersion_factor, expected)


def _simulate_negbin_counts():
    rng = np.random.default_rng(2843)
    nobs = 500
    exog = add_constant(0.4 * rng.normal(size=(nobs, 2)))
    mu = np.exp(exog @ [0.6, 0.3, -0.2])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    return endog, exog


@pytest.mark.parametrize(
    "model_class, p, truncation, use_offset",
    [
        (TruncatedLFGeneralizedPoisson, 1, 0, False),
        (TruncatedLFGeneralizedPoisson, 1.5, 0, False),
        (TruncatedLFGeneralizedPoisson, 2, 0, False),
        (TruncatedLFGeneralizedPoisson, 2, 1, False),
        (TruncatedLFNegativeBinomialP, 1, 0, False),
        (TruncatedLFNegativeBinomialP, 1.5, 0, False),
        (TruncatedLFNegativeBinomialP, 2, 0, False),
        (TruncatedLFNegativeBinomialP, 1, 1, False),
        # the models for the truncated counts need the offset too
        (TruncatedLFGeneralizedPoisson, 1.5, 0, True),
        (TruncatedLFGeneralizedPoisson, 2, 1, True),
        (TruncatedLFNegativeBinomialP, 1.5, 0, True),
        (TruncatedLFNegativeBinomialP, 1, 1, True),
    ],
)
def test_score_numerical_p(model_class, p, truncation, use_offset):
    # the models for the truncated counts in score_obs used the default p
    endog, exog = _simulate_negbin_counts()
    offset = None
    if use_offset:
        offset = np.random.default_rng(7).normal(scale=0.2, size=len(endog))
    model = model_class(endog, exog, truncation=truncation, p=p,
                        offset=offset)
    params = np.array([0.5, 0.2, -0.1, 0.4])
    numerical_score = approx_fprime(params, model.loglike, centered=True)
    # rtol is the accuracy of the centered finite difference: the largest
    # elementwise relative difference of these cases is 2.2e-7
    assert_allclose(model.score(params), numerical_score, rtol=1e-6)


@pytest.mark.parametrize("p", [1, 1.5, 2])
def test_negbin_p_zero_probability(p):
    from scipy import stats

    # The probability of a zero count of NegativeBinomialP used the NB-2
    # formula for every p. This affects the mean of TruncatedLFNegativeBinomialP
    # with truncation 0 and mean, variance and probabilities of
    # HurdleCountModel.
    endog, exog = _simulate_negbin_counts()
    params = np.array([0.5, 0.2, -0.1, 0.4])
    alpha = params[-1]
    mu = np.exp(exog @ params[:3])
    # NB-P has variance mu + alpha * mu**p
    size = mu ** (2 - p) / alpha
    pmf = stats.nbinom.pmf(np.arange(500)[:, None], size, size / (size + mu)).T
    prob_zero = pmf[:, 0]
    mean_nonzero = mu / (1 - prob_zero)

    model = NegativeBinomialP(endog, exog, p=p)
    assert_allclose(model._prob_nonzero(mu, params), 1 - prob_zero, rtol=1e-12)

    model = TruncatedLFNegativeBinomialP(endog, exog, p=p)
    assert_allclose(model.predict(params, which="mean"), mean_nonzero[endog > 0],
                    rtol=1e-10)

    # hurdle model with a Poisson zero model
    params_h = np.r_[0.1, 0.2, -0.1, params]
    model = HurdleCountModel(endog, exog, dist="negbin", p=p)
    prob_main = 1 - np.exp(-np.exp(exog @ params_h[:3]))
    prob = np.where(np.arange(500) > 0, pmf, 0) / (1 - prob_zero)[:, None]
    prob = prob * prob_main[:, None]
    prob[:, 0] = 1 - prob_main
    support = np.arange(500)
    mean = prob @ support
    var = prob @ support**2 - mean**2
    assert_allclose(model.predict(params_h, which="mean"), mean, rtol=1e-8)
    assert_allclose(model.predict(params_h, which="var"), var, rtol=1e-8)
    assert_allclose(
        model.predict(params_h, which="mean-nonzero"), mean_nonzero, rtol=1e-10
    )
    assert_allclose(
        model.predict(params_h, which="prob-trunc"), prob_zero, rtol=1e-10
    )


def test_hurdle_negbin_p1_score_numerical():
    endog, exog = _simulate_negbin_counts()
    model = HurdleCountModel(endog, exog, dist="negbin", p=1)
    # loglike and score are consistent also with the default p, so check that
    # p reaches the truncated model
    assert model.model2.model_main.parameterization == 1
    params = np.array([0.5, 0.2, -0.1, 0.5, 0.2, -0.1, 0.4])
    numerical_score = approx_fprime(params, model.loglike, centered=True)
    # finite difference accuracy, see test_score_numerical_p
    assert_allclose(model.score(params), numerical_score, rtol=1e-6)


@pytest.mark.parametrize("pzero", [1, 2])
def test_hurdle_pzero(pzero):
    from scipy import stats

    # pzero, the power of the variance of a negative binomial zero model, was
    # ignored and the zero model was always NB-2
    endog, exog = _simulate_negbin_counts()
    endog = endog.copy()
    endog[::4] = 0
    model = HurdleCountModel(endog, exog, zerodist="negbin", pzero=pzero)
    params_zero = np.array([0.3, 0.2, -0.1])
    alpha_zero = 0.8
    params_count = np.array([0.5, 0.2, -0.1])
    params = np.r_[params_zero, alpha_zero, params_count]

    # probability of a zero count of NB-P with variance mu + alpha * mu**p
    mu_zero = np.exp(exog @ params_zero)
    size = mu_zero ** (2 - pzero) / alpha_zero
    prob_zero = (size / (size + mu_zero)) ** size
    # Poisson count model truncated at zero
    mu = np.exp(exog @ params_count)
    nonzero = endog > 0
    llf_zero = np.log(prob_zero[~nonzero]).sum() + np.log1p(-prob_zero[nonzero]).sum()
    llf_count = (
        stats.poisson.logpmf(endog[nonzero], mu[nonzero])
        - np.log(-np.expm1(-mu[nonzero]))
    ).sum()
    assert_allclose(model.loglike(params), llf_zero + llf_count, rtol=1e-10)

    score = model.score(params)
    assert_allclose(
        score, approx_fprime(params, model.loglike, centered=True), rtol=1e-5, atol=1e-5
    )


def test_truncated_genpoisson_default_fit():
    # default p=2, fit stopped early because the score was incorrect
    endog, exog = _simulate_negbin_counts()
    res = TruncatedLFGeneralizedPoisson(endog, exog).fit(disp=0)
    # Reference: maximum of the zero-truncated generalized Poisson
    # (Consul-Famoye) log-likelihood with p=2, computed in R 4.6.1 with
    # numDeriv 2016.8.1.1. With y and X the endog and exog of
    # _simulate_negbin_counts, the log-likelihood of the observations with
    # y > 0 is
    #   f <- function(b) {
    #     k <- y > 0; mu <- exp(drop(X[k, ] %*% b[1:3])); a1 <- 1 + b[4] * mu
    #     a2 <- mu + (a1 - 1) * y[k]
    #     sum(log(mu) + (y[k] - 1) * log(a2) - y[k] * log(a1) -
    #         lgamma(y[k] + 1) - a2 / a1 - log1p(-exp(-mu / a1)))
    #   }
    # and it is maximized with
    #   optim(c(0.5, 0.2, -0.1, 0.5), function(b) -f(b),
    #         gr = function(b) -numDeriv::grad(f, b), method = "L-BFGS-B",
    #         lower = c(-Inf, -Inf, -Inf, 1e-6),
    #         control = list(maxit = 2000, factr = 1e3, pgtol = 0))
    # followed by
    #   optim(<result>, function(b) -f(b), method = "Nelder-Mead",
    #         control = list(maxit = 20000, reltol = 1e-14))
    # The maximum of the log-likelihood is flat, and both optimizers stop at
    # a small gradient (3e-5 at the R solution), which is why params have a
    # larger tolerance than llf.
    llf_r = -641.290608843211
    params_r = [0.659939397910, 0.211405177648, -0.173976192083,
                0.228936047726]
    assert_allclose(res.llf, llf_r, rtol=1e-8)
    assert_allclose(res.params, params_r, rtol=1e-3)


@pytest.mark.parametrize("method", ["bfgs", "lbfgs", "newton"])
@pytest.mark.parametrize("p", [1, 2])
def test_truncated_genpoisson_fit_equidispersed(p, method):
    # Zero-truncated Poisson counts, the generalized Poisson model with
    # alpha = 0. With p=2 the default fit stopped at alpha -0.18, where
    # 1 + alpha * y is negative for the largest counts; bfgs and newton did
    # not converge, lbfgs reported convergence. The reference maximizes the
    # log-likelihood written out.
    rng = np.random.default_rng(7)
    nobs = 1000
    exog = add_constant(rng.normal(size=nobs))
    endog = rng.poisson(np.exp(0.5 + 0.4 * exog[:, 1]))
    nonzero = endog > 0
    endog, exog = endog[nonzero], exog[nonzero]

    def loglike(params):
        # zero-truncated generalized Poisson log-likelihood, P(0) = exp(-mu / a1)
        mu = np.exp(exog @ params[:-1])
        a1 = 1 + params[-1] * mu ** (p - 1)
        a2 = mu + (a1 - 1) * endog
        llf = (
            np.log(mu)
            + (endog - 1) * np.log(a2)
            - endog * np.log(a1)
            - special.gammaln(endog + 1)
            - a2 / a1
        )
        return np.sum(llf - np.log1p(-np.exp(-mu / a1)))

    res_opt = optimize.minimize(
        lambda params: -loglike(params),
        np.zeros(3),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
    )
    res = TruncatedLFGeneralizedPoisson(endog, exog, p=p).fit(method=method, disp=0)
    assert res.mle_retvals["converged"]
    assert_allclose(res.llf, loglike(res.params), rtol=1e-12)
    # bfgs and lbfgs stop at their gradient tolerance, up to 3e-6 from the
    # maximum
    assert_allclose(res.llf, -res_opt.fun, rtol=1e-9)
    # atol for alpha, which is close to zero: 5e-5 is 1/250 of its bse
    assert_allclose(res.params, res_opt.x, rtol=1e-4, atol=5e-5)
    # the counts are not overdispersed
    assert np.abs(res.params[-1]) < 2 * res.bse[-1]


def test_truncated_genpoisson_exported():
    # public like the other truncated count models
    from statsmodels.discrete import truncated_model

    assert "TruncatedLFGeneralizedPoisson" in truncated_model.__all__
    assert "TruncatedLFGeneralizedPoisson" in sm.__all__
    assert sm.TruncatedLFGeneralizedPoisson is TruncatedLFGeneralizedPoisson


def _count_pmf(model_class, p, mu, alpha, support):
    # probability mass function of the untruncated count distribution of the
    # main model with mean mu, computed with scipy or from the closed form
    mu = np.asarray(mu)[:, None]
    support = np.asarray(support)
    if model_class is TruncatedLFPoisson:
        return stats.poisson.pmf(support, mu)
    if model_class is TruncatedLFNegativeBinomialP:
        # variance mu + alpha * mu**p
        size = mu ** (2 - p) / alpha
        return stats.nbinom.pmf(support, size, size / (size + mu))
    # generalized Poisson, variance mu * (1 + alpha * mu**(p - 1))**2
    a1 = 1 + alpha * mu ** (p - 1)
    a2 = mu + (a1 - 1) * support
    with np.errstate(divide="ignore", invalid="ignore"):
        logpmf = (
            np.log(mu)
            + (support - 1) * np.log(a2)
            - support * np.log(a1)
            - special.gammaln(support + 1)
            - a2 / a1
        )
    return np.exp(logpmf)


_TRUNCATED_MODELS = [
    pytest.param(TruncatedLFPoisson, None, id="Poisson"),
    pytest.param(TruncatedLFNegativeBinomialP, 1, id="NBP-1"),
    pytest.param(TruncatedLFNegativeBinomialP, 2, id="NBP-2"),
    pytest.param(TruncatedLFGeneralizedPoisson, 1, id="GP-1"),
    pytest.param(TruncatedLFGeneralizedPoisson, 2, id="GP-2"),
]


def _truncated_model(model_class, p, truncation, **kwds):
    endog, exog = _simulate_negbin_counts()
    if p is not None:
        kwds["p"] = p
    model = model_class(endog, exog, truncation=truncation, **kwds)
    params = np.array([0.5, 0.2, -0.1, 0.4])[: model.exog.shape[1] + model.k_extra]
    return model, params


@pytest.mark.parametrize("truncation", [-1, 0, 2])
@pytest.mark.parametrize("model_class, p", _TRUNCATED_MODELS)
def test_truncated_predict_definitions(model_class, p, truncation):
    # options of predict against their definitions from the untruncated pmf
    model, params = _truncated_model(model_class, p, truncation)
    k = model.exog.shape[1]
    exog = model.exog[:6]
    alpha = params[-1] if model.k_extra else None
    mu = np.exp(exog @ params[:k])

    support = np.arange(400)
    pmf = _count_pmf(model_class, p, mu, alpha, support)
    assert_allclose(pmf.sum(1), 1, rtol=1e-8)
    in_support = support > truncation
    prob_trunc_region = pmf[:, ~in_support].sum(1)
    prob = np.where(in_support, pmf, 0) / (1 - prob_trunc_region)[:, None]
    mean = prob @ support
    var = prob @ support**2 - mean**2

    # The mean of NegativeBinomialP with p other than 2 and truncation 0 is
    # not checked here, it is fixed and tested on its own branch
    if not (model_class is TruncatedLFNegativeBinomialP and p == 1 and truncation == 0):
        assert_allclose(
            model.predict(params, exog=exog, which="mean"), mean, rtol=1e-8
        )
    assert_allclose(model.predict(params, exog=exog, which="var"), var, rtol=1e-6)
    assert_allclose(model.predict(params, exog=exog, which="mean-main"), mu)
    assert_allclose(model.predict(params, exog=exog, which="linear"), np.log(mu))
    pmf_base = model.predict(
        params, exog=exog, which="prob-base", y_values=support
    )
    assert_allclose(pmf_base, pmf, rtol=1e-8, atol=1e-14)
    # default y_values are 0, ..., max(endog)
    pmf_base = model.predict(params, exog=exog, which="prob-base")
    assert_allclose(pmf_base, pmf[:, : pmf_base.shape[1]], rtol=1e-8, atol=1e-14)

    # The distributions of the truncated models do not allow truncation=-1
    # and TruncatedLFGeneralizedPoisson has no distribution.
    if model_class is not TruncatedLFGeneralizedPoisson and truncation >= 0:
        # probabilities for each count, they are zero in the truncated region
        # and sum to one
        pred_prob = model.predict(params, exog=exog, which="prob", y_values=support)
        assert_allclose(pred_prob, prob, rtol=1e-8, atol=1e-14)
        pred_prob = model.predict(params, exog=exog, which="prob")
        assert_allclose(pred_prob, prob[:, : pred_prob.shape[1]], rtol=1e-8, atol=1e-14)
        assert pred_prob.shape[1] == model.endog.max() + 1

    with pytest.raises(ValueError, match="which == foo not handled"):
        model.predict(params, exog=exog, which="foo")


@pytest.mark.parametrize("model_class, p", _TRUNCATED_MODELS)
def test_truncation_minus_one_is_untruncated(model_class, p):
    # a truncation point of -1 is below the support, the model is the
    # model of the counts
    endog, exog = _simulate_negbin_counts()
    base_class = {
        TruncatedLFPoisson: Poisson,
        TruncatedLFNegativeBinomialP: NegativeBinomialP,
        TruncatedLFGeneralizedPoisson: GeneralizedPoisson,
    }[model_class]
    kwds = {} if p is None else {"p": p}
    model = model_class(endog, exog, truncation=-1, **kwds)
    base = base_class(endog, exog, **kwds)
    assert len(model.endog) == len(endog)
    params = np.array([0.5, 0.2, -0.1, 0.4])[: len(base.exog_names)]
    assert_allclose(model.loglike(params), base.loglike(params), rtol=1e-10)
    assert_allclose(model.score(params), base.score(params), rtol=1e-8)
    for which in ["mean", "linear"]:
        assert_allclose(
            model.predict(params, which=which),
            base.predict(params, which=which),
            rtol=1e-10,
        )
    assert_allclose(
        model.predict(params, which="mean-main"),
        base.predict(params, which="mean"),
        rtol=1e-10,
    )

    # the mean of a model with truncation below -1 is not implemented
    model = model_class(endog, exog, truncation=-2, **kwds)
    with pytest.raises(ValueError, match=r"unsupported self\.truncation"):
        model.predict(params, which="mean")


def test_truncated_poisson_fit_regularized_alpha():
    # a scalar alpha is the same weight on every parameter
    endog, exog = _simulate_negbin_counts()
    model = TruncatedLFPoisson(endog, exog)
    res_mle = model.fit(maxiter=300, disp=False)

    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_scalar = model.fit_regularized(alpha=0.1, disp=False, maxiter=500)
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_array = model.fit_regularized(
            alpha=0.1 * np.ones(3), disp=False, maxiter=500
        )
    assert_allclose(res_scalar.params, res_array.params, rtol=1e-8, atol=1e-10)
    # small penalty relative to the unpenalized estimates
    assert_allclose(res_scalar.params, res_mle.params, rtol=0.1, atol=0.05)

    # the fit of the Poisson model for start_params is skipped. Trimming is
    # off because the solver stops close to the start and the automatic
    # trimming then sets every parameter to zero.
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_start = model.fit_regularized(
            start_params=res_mle.params,
            alpha=0.1,
            disp=False,
            maxiter=500,
            trim_mode="off",
        )
    assert_allclose(res_start.params, res_scalar.params, rtol=0.1, atol=0.05)


def test_truncated_poisson_offset_regularized_and_cluster_cov():
    # offset in the start_params fit of fit_regularized, and cov_kwds of fit
    endog, exog = _simulate_negbin_counts()
    offset = np.random.default_rng(7).normal(scale=0.2, size=len(endog))
    model = TruncatedLFPoisson(endog, exog, offset=offset)
    res_mle = model.fit(maxiter=300, disp=False)
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_reg = model.fit_regularized(
            alpha=0.1 * np.ones(3), disp=False, maxiter=500
        )
    assert_allclose(res_reg.params, res_mle.params, rtol=0.1, atol=0.05)

    # cluster robust covariance, sandwich of the nonrobust covariance and the
    # score of the groups
    groups = np.repeat(np.arange(model.endog.shape[0] // 10 + 1), 10)[
        : model.endog.shape[0]
    ]
    res_cl = model.fit(
        maxiter=300,
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": False},
    )
    score_obs = model.score_obs(res_mle.params)
    score_g = np.array([score_obs[groups == g].sum(0) for g in np.unique(groups)])
    bread = res_mle.cov_params()
    cov_cl = bread @ (score_g.T @ score_g) @ bread
    assert_allclose(res_cl.bse, np.sqrt(np.diag(cov_cl)), rtol=1e-4)


class CheckHurdleDefinitions:
    # hurdle model with a censored (at 1) zero model and a zero truncated
    # count model, all computed from closed forms
    dist = "poisson"
    zerodist = "poisson"
    params = np.array([0.1, 0.2, -0.1, 0.5, 0.2, -0.1])

    @classmethod
    def setup_class(cls):
        endog, exog = _simulate_negbin_counts()
        endog = endog.copy()
        # zeros in the data, the count model has no zeros
        endog[::7] = 0
        cls.endog, cls.exog = endog, exog
        cls.model = HurdleCountModel(
            endog, exog, dist=cls.dist, zerodist=cls.zerodist
        )
        k = exog.shape[1]
        params = cls.params
        if cls.zerodist == "negbin":
            params = np.r_[params[:k], 0.7, params[k:]]
        if cls.dist == "negbin":
            params = np.r_[params, 0.4]
        cls.params = params
        cls.k_zero = k + (cls.zerodist == "negbin")
        # closed form quantities
        pz = params[: cls.k_zero]
        pm = params[cls.k_zero :]
        mu_z = np.exp(exog @ pz[:k])
        if cls.zerodist == "poisson":
            cls.prob_zero = np.exp(-mu_z)
        else:
            cls.prob_zero = (1 + pz[k] * mu_z) ** (-1 / pz[k])
        cls.mu = np.exp(exog @ pm[:k])
        cls.alpha = pm[k] if cls.dist == "negbin" else None

    def count_pmf(self, mu, support, alpha=None):
        mu = np.asarray(mu)[:, None]
        if self.dist == "poisson":
            return stats.poisson.pmf(support, mu)
        size = 1 / (self.alpha if alpha is None else alpha)
        return stats.nbinom.pmf(support, size, size / (size + mu))

    def hurdle_pmf(self, rows, support):
        pmf = self.count_pmf(self.mu[rows], support)
        # the hurdle probability of a count of zero is prob_zero, the other
        # counts are those of the count model truncated at zero
        pmf_nonzero = pmf / (1 - pmf[:, :1])
        prob = (1 - self.prob_zero[rows])[:, None] * pmf_nonzero
        prob[:, 0] = self.prob_zero[rows]
        return prob

    def test_loglike(self):
        model, params = self.model, self.params
        endog = self.endog
        pmf = self.count_pmf(self.mu, np.arange(endog.max() + 1))
        pmf_trunc = pmf / (1 - pmf[:, :1])
        nonzero = endog > 0
        llf_zero = np.log(self.prob_zero[~nonzero]).sum()
        llf_nonzero = (
            np.log(1 - self.prob_zero[nonzero])
            + np.log(pmf_trunc[nonzero, endog[nonzero]])
        ).sum()
        assert_allclose(model.loglike(params), llf_zero + llf_nonzero, rtol=1e-10)

    def test_score_hessian(self):
        model, params = self.model, self.params
        score_obs = model.score_obs(params)
        assert score_obs.shape == (len(self.endog), len(params))
        score_num = approx_fprime(params, model.loglike, centered=True)
        assert_allclose(score_obs.sum(0), score_num, rtol=1e-6, atol=1e-6)
        assert_allclose(model.score(params), score_obs.sum(0), rtol=1e-12)
        hess = model.hessian(params)
        hess_num = approx_hess(params, model.loglike)
        assert_allclose(hess, hess_num, rtol=1e-4, atol=1e-6 * np.abs(hess_num).max())

    def test_loglikeobs_zero_model(self):
        # row by row, a zero has probability prob_zero in the zero model and
        # every other count 1 - prob_zero
        llf = self.model.model1.loglikeobs(self.params[: self.k_zero])
        prob = np.where(self.endog > 0, 1 - self.prob_zero, self.prob_zero)
        assert_allclose(llf, np.log(prob), rtol=1e-10)

    def test_score_obs(self):
        # row by row, the zeros and the nonzero counts are mixed in the data
        endog, exog = self.endog, self.exog
        rows = np.arange(len(endog))
        nonzero = endog > 0

        def loglikeobs(params):
            mu = np.exp(exog @ params[:3])
            if self.zerodist == "poisson":
                prob_zero = np.exp(-mu)
            else:
                prob_zero = (1 + params[3] * mu) ** (-1 / params[3])
            mu = np.exp(exog @ params[self.k_zero : self.k_zero + 3])
            pmf = self.count_pmf(mu, np.arange(endog.max() + 1), params[-1])
            llf_nonzero = np.log1p(-prob_zero) + np.log(
                pmf[rows, endog] / (1 - pmf[:, 0])
            )
            return np.where(nonzero, llf_nonzero, np.log(prob_zero))

        score_obs = self.model.score_obs(self.params)
        score_num = approx_fprime(self.params, loglikeobs, centered=True)
        # atol is for the error of the numerical derivative, up to 5e-9 here.
        # The scores go down to 4e-6, and are zero for a zero count in the
        # columns of the count model.
        assert_allclose(score_obs, score_num, rtol=1e-6, atol=5e-8)

    def test_predict(self):
        model, params = self.model, self.params
        rows = slice(0, 8)
        exog = self.exog[rows]
        support = np.arange(300)
        prob = self.hurdle_pmf(rows, support)
        assert_allclose(prob.sum(1), 1, rtol=1e-8)
        mean = prob @ support
        var = prob @ support**2 - mean**2
        prob_zero = self.prob_zero[rows]
        mu = self.mu[rows]
        pmf0 = self.count_pmf(mu, np.array([0]))[:, 0]

        kwds = {"exog": exog}
        pred_prob = model.predict(params, which="prob", y_values=support, **kwds)
        assert_allclose(pred_prob, prob, rtol=1e-8, atol=1e-14)
        assert_allclose(model.predict(params, which="mean", **kwds), mean, rtol=1e-8)
        assert_allclose(model.predict(params, which="var", **kwds), var, rtol=1e-6)
        assert_allclose(
            model.predict(params, which="prob-zero", **kwds), prob_zero, rtol=1e-10
        )
        assert_allclose(
            model.predict(params, which="prob-main", **kwds), 1 - prob_zero, rtol=1e-10
        )
        assert_allclose(
            model.predict(params, which="prob-trunc", **kwds), pmf0, rtol=1e-10
        )
        assert_allclose(
            model.predict(params, which="mean-main", **kwds), mu, rtol=1e-10
        )
        assert_allclose(
            model.predict(params, which="mean-nonzero", **kwds),
            mu / (1 - pmf0),
            rtol=1e-10,
        )
        # E(y | y > 0) from the probabilities
        mean_nz = (prob[:, 1:] @ support[1:]) / prob[:, 1:].sum(1)
        assert_allclose(
            model.predict(params, which="mean-nonzero", **kwds), mean_nz, rtol=1e-8
        )
        assert_allclose(
            model.predict(params, which="linear", **kwds), np.log(mu), rtol=1e-10
        )
        # which is not case sensitive and the model's exog is the default
        assert_allclose(
            model.predict(params, which="MEAN")[rows], mean, rtol=1e-8
        )
        with pytest.raises(ValueError, match="which = foo is not available"):
            model.predict(params, which="foo", **kwds)


class TestHurdlePoissonPoissonDefinitions(CheckHurdleDefinitions):
    dist = "poisson"
    zerodist = "poisson"


class TestHurdleNegbinPoissonDefinitions(CheckHurdleDefinitions):
    dist = "negbin"
    zerodist = "poisson"


class TestHurdlePoissonNegbinDefinitions(CheckHurdleDefinitions):
    dist = "poisson"
    zerodist = "negbin"


class TestHurdleNegbinNegbinDefinitions(CheckHurdleDefinitions):
    dist = "negbin"
    zerodist = "negbin"


def test_hurdle_influence_row_order():
    # each observation keeps its influence if the data are sorted
    endog, exog = _simulate_negbin_counts()
    endog = endog.copy()
    endog[::7] = 0
    order = np.argsort(endog, kind="stable")
    params = []
    infl = []
    for idx in (np.arange(len(endog)), order):
        res = HurdleCountModel(endog[idx], exog[idx]).fit(method="newton", disp=False)
        params.append(res.params)
        infl.append(res.get_influence())
    assert_allclose(params[0], params[1], rtol=1e-6)
    # d_params is zero up to rounding for a zero count in the columns of the
    # count model, and up to 0.05 elsewhere. The Hessian of the zero model is
    # numerical, and its rounding error depends on the order of the rows. This
    # changes d_params by up to 1e-7.
    assert_allclose(infl[0].d_params[order], infl[1].d_params, atol=5e-7)
    assert_allclose(infl[0].cooks_distance[0][order], infl[1].cooks_distance[0],
                    rtol=1e-5)


def test_hurdle_offset_exposure_not_implemented():
    endog, exog = _simulate_negbin_counts()
    with pytest.raises(NotImplementedError, match="Offset and exposure"):
        HurdleCountModel(endog, exog, offset=np.zeros(len(endog)))
    with pytest.raises(NotImplementedError, match="Offset and exposure"):
        HurdleCountModel(endog, exog, exposure=np.ones(len(endog)))


def test_hurdle_fit_robust_cov_not_implemented():
    endog, exog = _simulate_negbin_counts()
    model = HurdleCountModel(endog, exog)
    with pytest.raises(ValueError, match="robust cov_type currently not supported"):
        model.fit(cov_type="HC0", disp=False)


@pytest.mark.parametrize(
    "model_class, k_calls",
    [(TruncatedLFPoisson, [2]), (HurdleCountModel, [2, 2])],
)
def test_fit_callback(model_class, k_calls):
    # the callback was silently replaced by a function that does nothing
    endog, exog = _simulate_negbin_counts()
    exog = exog[:, :2]
    if model_class is TruncatedLFPoisson:
        endog, exog = endog[endog > 0], exog[endog > 0]
    model = model_class(endog, exog)
    calls = []
    res = model.fit(callback=calls.append, disp=False)
    sizes = [len(params) for params in calls]
    # the hurdle model fits the zero model and then the count model
    assert sorted(set(sizes)) == sorted(set(k_calls))
    assert len(calls) >= len(k_calls)
    if model_class is TruncatedLFPoisson:
        assert_allclose(calls[-1], res.params, rtol=1e-6)
    else:
        assert_allclose(calls[-1], res.params[2:], rtol=1e-6)


def test_hurdle_zero_model_is_cloglog():
    # The zero model of a Poisson hurdle is a binary model for y > 0 with
    # P(y > 0) = 1 - exp(-exp(x b)), the complementary log-log link. The
    # hurdle log-likelihood is the sum of that binary model and the zero
    # truncated model of the nonzero counts.
    endog = np.asarray(DATA["docvis"])
    exog = np.asarray(DATA[["const", "aget", "totchr"]])
    res = HurdleCountModel(endog, exog).fit(method="newton", maxiter=300, disp=False)

    link = sm.families.links.CLogLog()
    family = sm.families.Binomial(link=link)
    res_glm = sm.GLM((endog > 0).astype(float), exog, family=family).fit()
    assert_allclose(res.params[:3], res_glm.params, rtol=1e-5)

    nonzero = endog > 0
    res_trunc = TruncatedLFPoisson(endog[nonzero], exog[nonzero]).fit(
        method="newton", maxiter=300, disp=False
    )
    assert_allclose(res.params[3:], res_trunc.params, rtol=1e-5)
    assert_allclose(res.llf, res_glm.llf + res_trunc.llf, rtol=1e-8)
    # the covariance of the count model is that of the truncated model, the
    # covariance of the zero model uses the observed information instead of
    # the expected information of the GLM
    assert_allclose(res.bse[3:], res_trunc.bse, rtol=1e-4)


def test_hurdle_singular_zero_model_hessian():
    # The dispersion parameter of a negative binomial zero model is not
    # identified without variation in the predicted mean, see the Notes of
    # HurdleCountModel. The covariance of the zero model is not reliable
    # but the probability of a zero count and the count model are estimated.
    rng = np.random.default_rng(1)
    nobs = 300
    exog = np.ones((nobs, 1))
    endog = rng.poisson(3.0, size=nobs)
    endog[rng.random(nobs) < 0.2] = 0
    model = HurdleCountModel(endog, exog, zerodist="negbin")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit(disp=False, maxiter=200)
    # The Hessian of the zero model is singular. Its smallest eigenvalue is
    # slightly negative or slightly positive depending on where the optimizer
    # stops, which differs between platforms. If it is not positive, the
    # inversion warns and there is no covariance. Otherwise the covariance is
    # very large.
    warned = any(issubclass(w.category, HessianInversionWarning) for w in caught)
    assert np.isnan(res.bse[:2]).all() == warned
    assert np.isfinite(res.bse[2:]).all()

    # The probability of a zero is the frequency of zeros. It is not computed
    # from the negative binomial formula of the zero model, since the optimizer
    # may stop at alpha = 0 (the Poisson limit), where the formula divides by 0.
    assert_allclose(res.predict(which="prob-zero"), np.mean(endog == 0), rtol=1e-4)
    # the mean of the zero truncated Poisson is the mean of the nonzero counts
    mu = np.exp(res.params[2])
    assert_allclose(mu / (1 - np.exp(-mu)), endog[endog > 0].mean(), rtol=1e-5)


def test_hurdle_pickle_roundtrip():
    endog, exog = _simulate_negbin_counts()
    res = HurdleCountModel(endog, exog).fit(disp=False, maxiter=100)
    res2 = pickle.loads(pickle.dumps(res))
    assert res2.model.k_exog == 3
    assert_allclose(res2.predict(which="mean"), res.predict(which="mean"), rtol=1e-12)
    assert_allclose(res2.bse, res.bse, rtol=1e-12)


def test_hurdle_unpickle_without_k_exog():
    # models pickled by statsmodels 0.14 do not have k_exog
    endog, exog = _simulate_negbin_counts()
    model = HurdleCountModel(endog, exog)
    res = model.fit(disp=False, maxiter=100)
    del model.k_exog
    model2 = pickle.loads(pickle.dumps(model))
    assert model2.k_exog == 3

    # the exog of the model is removed by remove_data, k_exog is then
    # from the exog of the zero model
    res.remove_data()
    assert res.model.exog is None
    res2 = pickle.loads(pickle.dumps(res))
    assert res2.model.k_exog == 3


@pytest.mark.parametrize(
    "kwds, error, match",
    [
        ({"maxiter": -1}, ValueError, "maxiter must be non-negative"),
        ({"callback": 1}, TypeError, "callback must be callable"),
        ({"alpha": np.ones(5)}, ValueError, "alpha must be a scalar or"),
        ({"alpha": -0.1}, ValueError, "alpha must be non-negative"),
        ({"alpha": [0.1, -0.1, 0.1, 0.1, 0.1, 0.1]}, ValueError, "non-negative"),
        ({"start_params": np.ones(5)}, ValueError, "start_params must have one"),
        ({"method": "bfgs"}, ValueError, "method"),
        ({"trim_mode": "other"}, ValueError, "trim_mode"),
    ],
)
def test_hurdle_fit_regularized_invalid(kwds, error, match):
    endog, exog = _simulate_negbin_counts()
    model = HurdleCountModel(endog, exog)
    with pytest.raises(error, match=match):
        model.fit_regularized(disp=False, **kwds)


def test_truncated_nb_dispersion_factor_not_zero_truncation():
    endog, exog = _simulate_negbin_counts()
    model = TruncatedLFNegativeBinomialP(endog, exog, truncation=2)
    # one iteration, the results are only used to reach the check
    with pytest.warns(ConvergenceWarning, match="Maximum Likelihood optim"):
        res = model.fit(
            start_params=[0.5, 0.2, -0.1, 0.4], maxiter=1, disp=False,
            skip_hessian=True,
        )
    with pytest.raises(NotImplementedError, match="zero-truncation"):
        _ = res._dispersion_factor


class CheckHurdleL1Coherence:
    """
    params, bse and trimmed must all describe the same fit.

    params come from the joint refit, so the standard errors have to come
    from the joint covariance too. Taking them from the two component fits
    instead let a component trim a parameter that the joint fit kept, which
    surfaced as a non-zero coefficient reported with a nan standard error.
    """

    def test_bse_agrees_with_trimmed(self):
        res1 = self.res1
        params = np.asarray(res1.params)
        bse = np.asarray(res1.bse)
        trimmed = np.asarray(res1.trimmed)
        assert bse.shape == params.shape
        # A trimmed parameter is exactly zero and has no standard error, an
        # untrimmed one is non-zero and has a finite standard error.
        assert_equal(np.isnan(bse), trimmed)
        assert_equal(params[trimmed], 0)
        assert np.all(np.isfinite(bse[~trimmed]))
        assert res1.nnz_params == (~trimmed).sum()


class TestRegularizedHurdleSimulated(CheckHurdlePredict, CheckHurdleL1Coherence):

    @classmethod
    def setup_class(cls):

        # Follow the same setup as the other hurdle simulation
        nobs = 2000
        exog = np.column_stack((np.ones(nobs), np.linspace(0, 3, nobs)))
        y_fake = np.arange(nobs) // (nobs / 3)  # need some zeros and non-zeros
        mod = HurdleCountModel(y_fake, exog, dist="negbin", zerodist="negbin")
        p_dgp = np.array([-0.4, 2, 0.5, 0.2, 0.5, 0.5])
        k_params = p_dgp.size
        probs = mod.predict(p_dgp, which="prob", y_values=np.arange(50))
        cdf = probs.cumsum(1)
        n = cdf.shape[0]
        cdf = np.column_stack((cdf, np.ones(n)))
        rng = np.random.default_rng(987456348)
        u = rng.random((n, 1))
        endog = np.argmin(cdf < u, axis=1)

        mod_hnb = HurdleCountModel(endog, exog, dist="negbin", zerodist="negbin")
        # the QC check of the SLSQP solution can fail, it depends on scipy
        with warns_or_none(ConvergenceWarning, match=QC_MATCH):
            cls.res1 = mod_hnb.fit_regularized(
                # Non-zero starting parameters are required when fitting a
                # negative binomial with regularization
                start_params=np.ones(k_params),
                method="l1",
                # Regularization in the zero model must be weak for mean
                # predictions to match analytically derived expected values
                alpha=np.array([0.01, 0.01, 0, 1, 1, 0]),
                maxiter=300
            )

        df_model = 2
        df_null = k_params - df_model
        df_resid = nobs - k_params
        cls.res2 = Holder(
            nobs=nobs,
            k_params=k_params,
            df_model=df_model,
            df_null=df_null,
            df_resid=df_resid,
            k_extra=df_null - 1,
            exog_names=[
                "zm_const", "zm_x1", "zm_alpha", "const", "x1", "alpha",
            ],
        )


class TestHurdleL1(CheckLikelihoodModelL1, CheckHurdleL1Coherence):

    @classmethod
    def setup_class(cls):
        endog = DATA["docvis"]
        exog_names = ["aget", "totchr", "const"]
        exog = DATA[exog_names]
        cls.res1 = HurdleCountModel(
            endog=endog, exog=exog, dist="poisson", zerodist="poisson"
        ).fit_regularized(method="l1", alpha=1)
        cls.res2 = results_t.hurdle_l1


@pytest.mark.slow
class TestHurdleL1Compatibility(CheckL1Compatability):
    """
    Many inherited tests must be overridden to separately test both the zero
    model and the main model in the Hurdle, but the inherited tests for degrees
    of freedom and bad r matrix are still good.
    """

    @classmethod
    def setup_class(cls):
        cls.kvars = 10  # Number of variables
        cls.m = 7  # Number of unregularized parameters
        rand_data = load_randhie()
        rand_data.endog = np.asarray(rand_data.endog)
        rand_data.exog = np.asarray(rand_data.exog, dtype=float)
        rand_exog = rand_data.exog.view(float).reshape(len(rand_data.exog), -1)
        rand_exog_st = (rand_exog - rand_exog.mean(0)) / rand_exog.std(0)
        rand_exog = np.hstack((np.ones((rand_exog_st.shape[0], 1)), rand_exog_st))
        # Drop some columns and do an unregularized fit
        exog_no_PSI = rand_exog[:, : cls.m]
        mod_unreg = HurdleCountModel(
            rand_data.endog, exog_no_PSI, dist="negbin", zerodist="poisson"
        )
        cls.res_unreg = mod_unreg.fit(method="newton", disp=0)
        # Do a regularized fit with alpha such that it effectively drops the
        # last column
        alpha = 10 * len(rand_data.endog) * np.ones(2 * cls.kvars + 1)
        alpha[: cls.m] = 0
        alpha[cls.kvars: cls.kvars + cls.m] = 0
        # Do not penalize alpha in nbp main model
        alpha[-1] = 0

        mod_reg = HurdleCountModel(
            rand_data.endog, rand_exog, dist="negbin", zerodist="poisson"
        )
        # the SLSQP solver can evaluate the negbin log-likelihood at invalid
        # values of alpha and large linear predictors
        with warns_or_none(RuntimeWarning, match="(divide by zero|overflow)"):
            cls.res_reg = mod_reg.fit_regularized(
                # Non-zero starting parameters are required when fitting a
                # negative binomial with regularization
                start_params=np.ones(2 * cls.kvars + 1),
                method="l1",
                alpha=alpha,
                disp=False,
                acc=1e-10,
                maxiter=2000,
                trim_mode="auto",
            )
        cls.k_extra1 = 0  # no extra parameter in poisson
        cls.k_extra2 = 1  # 1 extra parameter in nbp

    def test_params(self):
        kvars = self.kvars
        m = self.m
        k_extra1 = self.k_extra1
        assert_almost_equal(
            self.res_unreg.params[:m], self.res_reg.params[:m], 4
        )
        assert_almost_equal(
            self.res_unreg.params[m + k_extra1: m + k_extra1 + m],
            self.res_reg.params[kvars + k_extra1: kvars + k_extra1 + m],
            4,
        )
        # The last entries in the regularized zero and main models should be
        # close to zero
        assert_almost_equal(0, self.res_reg.params[m : kvars], 4)
        assert_almost_equal(0, self.res_reg.params[kvars + k_extra1 + m: -1], 4)

    def test_cov_params(self):
        kvars = self.kvars
        m = self.m
        k_extra1 = self.k_extra1
        # The restricted cov_params should be equal, both in the zero model...
        assert_almost_equal(
            self.res_unreg.cov_params()[:m, :m],
            self.res_reg.cov_params()[:m, :m],
            1,
        )
        # ...and in the main model
        assert_almost_equal(
            self.res_unreg.cov_params()[
                m + k_extra1:m + k_extra1 + m, m + k_extra1:m + k_extra1 + m
            ],
            self.res_reg.cov_params()[
                kvars + k_extra1:kvars + k_extra1 + m,
                kvars + k_extra1:kvars + k_extra1 + m,
            ],
            1,
        )

    def test_t_test(self):
        kvars = self.kvars
        m = self.m
        k_extra1 = self.k_extra1
        t_unreg = self.res_unreg.t_test(np.eye(len(self.res_unreg.params)))
        t_reg = self.res_reg.t_test(np.eye(len(self.res_reg.params)))
        # Zero model
        assert_almost_equal(t_unreg.effect[:m], t_reg.effect[:m], 3)
        assert_almost_equal(t_unreg.sd[:m], t_reg.sd[:m], 3)
        assert_almost_equal(np.nan, t_reg.sd[m])
        assert_allclose(t_unreg.tvalue[:m], t_reg.tvalue[:m], atol=3e-3)
        assert_almost_equal(np.nan, t_reg.tvalue[m])
        # Main model
        assert_almost_equal(
            t_unreg.effect[m + k_extra1:m + k_extra1 + m],
            t_reg.effect[kvars + k_extra1:kvars + k_extra1 + m],
            3,
        )
        assert_almost_equal(
            t_unreg.sd[m + k_extra1:m + k_extra1 + m],
            t_reg.sd[kvars + k_extra1:kvars + k_extra1 + m],
            3,
        )
        assert_almost_equal(np.nan, t_reg.sd[kvars + k_extra1 + m])
        assert_allclose(
            t_unreg.tvalue[m + k_extra1:m + k_extra1 + m],
            t_reg.tvalue[kvars + k_extra1:kvars + k_extra1 + m],
            atol=3e-3,
        )
        assert_almost_equal(np.nan, t_reg.tvalue[kvars + k_extra1 + m])

    def test_f_test(self):
        m = self.m
        kvars = self.kvars
        k_extra1 = self.k_extra1
        # Zero model
        f_unreg_zero = self.res_unreg.f_test(
            np.eye(len(self.res_unreg.params))[:m]
        )
        f_reg_zero = self.res_reg.f_test(np.eye(len(self.res_reg.params))[:m])
        assert_allclose(
            f_unreg_zero.fvalue, f_reg_zero.fvalue, rtol=1e-4, atol=5e-2
        )
        assert_almost_equal(f_unreg_zero.pvalue, f_reg_zero.pvalue, 3)
        # Main model
        f_unreg_main = self.res_unreg.f_test(
            np.eye(len(self.res_unreg.params))[m + k_extra1:m + k_extra1 + m]
        )
        f_reg_main = self.res_reg.f_test(
            np.eye(len(self.res_reg.params))[kvars + k_extra1:kvars + k_extra1 + m]
        )
        assert_allclose(
            f_unreg_main.fvalue, f_reg_main.fvalue, rtol=1e-4, atol=5e-2
        )
        assert_almost_equal(f_unreg_main.pvalue, f_reg_main.pvalue, 3)


@pytest.mark.parametrize(
    "y_values", [np.arange(1, 6), [3, 0, 1], [2], [0], np.arange(6)]
)
def test_hurdle_predict_prob_y_values(y_values):
    from scipy import stats

    # The probability of zero was always put in the first column, also if
    # the first element of y_values is not zero or zero is not in y_values.
    endog, exog = _simulate_negbin_counts()
    endog = endog.copy()
    endog[::4] = 0
    model = HurdleCountModel(endog, exog)
    params = np.array([0.1, 0.2, -0.1, 0.5, 0.2, -0.1])
    rows = slice(0, 6)
    # closed form, zero part is a censored Poisson, count part a zero
    # truncated Poisson
    prob_zero = np.exp(-np.exp(exog[rows] @ params[:3]))
    mu = np.exp(exog[rows] @ params[3:])[:, None]
    counts = np.arange(12)
    pmf = stats.poisson.pmf(counts, mu) / (1 - np.exp(-mu))
    expected = (1 - prob_zero)[:, None] * pmf
    expected[:, 0] = prob_zero

    pred = model.predict(params, exog=exog[rows], which="prob", y_values=y_values)
    assert_allclose(pred, expected[:, y_values], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize(
    "dist,zerodist", [
        ("poisson", "poisson"),
        ("negbin", "poisson"),
        ("poisson", "negbin"),
        ("negbin", "negbin"),
    ]
)
def test_fit_accepts_start_params_split_across_components(dist, zerodist):
    # HurdleCountModel.fit used to pass the same unsplit start_params vector
    # to both component models' own .fit(), even though neither wants the
    # full vector: the zero model needs k_exog + k_extra1 entries and the
    # main model needs k_exog + k_extra2. Every properly-sized start_params
    # raised a shapes-mismatch ValueError from deep inside the optimizer.
    # Verify all four dist/zerodist combinations now accept a start_params
    # vector sized for the whole model, and that starting from an already-
    # converged optimum reproduces that same optimum (not just "doesn't
    # crash").
    rng = np.random.default_rng(0)
    nobs = 400
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    # overdispersed counts, a negbin model fit to poisson data has alpha at
    # the boundary
    mu = np.exp(0.5 + 0.3 * exog[:, 1]) * rng.gamma(2, 0.5, nobs)
    endog = rng.poisson(mu)
    endog[rng.random(nobs) < 0.1] = 0

    def ctx():
        if zerodist != "negbin":
            return contextlib.nullcontext()
        # alpha of the zero model is barely identified by the zero indicator,
        # the optimizer can run into invalid values and a singular hessian
        return warns_or_none(
            (RuntimeWarning, ConvergenceWarning, HessianInversionWarning),
            match=(
                "Maximum Likelihood optim|Inverting hessian failed|"
                "(divide by zero|invalid value|overflow) encountered"
            ),
        )

    # the log-likelihood is flat in alpha of the zero model, with the default
    # gtol a second fit moves the estimate
    kwds = {"disp": 0, "maxiter": 500, "gtol": 1e-8}
    mod = HurdleCountModel(endog, exog, dist=dist, zerodist=zerodist)
    with ctx():
        res_default = mod.fit(**kwds)

    mod2 = HurdleCountModel(endog, exog, dist=dist, zerodist=zerodist)
    with ctx():
        res_explicit = mod2.fit(start_params=res_default.params, **kwds)
    assert_allclose(res_explicit.params, res_default.params, atol=1e-6, rtol=1e-6)


def test_hurdle_fit_regularized_constant_only():
    # a model with only a constant has a single parameter in the zero model, so
    # that alpha of the zero model has size one
    rng = np.random.default_rng(3)
    nobs = 400
    endog = rng.poisson(1.2, nobs)
    endog[rng.random(nobs) < 0.2] = 0
    exog = np.ones((nobs, 1))
    model = HurdleCountModel(endog, exog)
    res_mle = model.fit(disp=False)

    for alpha in [0.1, 1.0]:
        with warns_or_none(ConvergenceWarning, match=QC_MATCH):
            res = model.fit_regularized(
                alpha=alpha, disp=False, maxiter=300, trim_mode="off"
            )
        # first order condition of the l1 penalized log-likelihood of each
        # part of the model, score = alpha * sign(params)
        score_zero = model.model1.score(res.params[:1])
        score_main = model.model2.score(res.params[1:])
        assert_allclose(
            np.r_[score_zero, score_main], alpha * np.sign(res.params), rtol=1e-3
        )
        # the penalty shrinks the estimates towards zero
        assert np.all(np.abs(res.params) < np.abs(res_mle.params))


def test_fit_start_params_wrong_size_raises_clear_error():
    rng = np.random.default_rng(0)
    nobs = 200
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1]))
    endog[rng.random(nobs) < 0.1] = 0

    mod = HurdleCountModel(endog, exog)  # poisson/poisson, 4 params total
    with pytest.raises(ValueError, match="start_params must have one entry"):
        mod.fit(start_params=np.ones(3), disp=0)


def test_fit_regularized_converged_reports_joint_fit_too():
    # fit_regularized runs the two component fits, then a joint refit on
    # their concatenated solution -- params comes from that joint refit.
    # mle_retvals["converged"] used to be overwritten with only the two
    # component fits' flags afterward, discarding the joint refit's own
    # flag even though it's the one that actually produced params.
    rng = np.random.default_rng(0)
    nobs = 300
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1]))
    endog[rng.random(nobs) < 0.1] = 0

    mod = HurdleCountModel(endog, exog)
    # the QC check of the SLSQP solution can fail, it depends on scipy
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res = mod.fit_regularized(alpha=0.01, disp=0)
    converged = res.mle_retvals["converged"]

    # Previously always exactly 2 entries; a 3rd can only appear by keeping
    # the joint fit's own flag alongside, not in place of, the components'.
    assert len(converged) == 3
    assert converged[0] == res.results_zero.mle_retvals["converged"]
    assert converged[1] == res.results_count.mle_retvals["converged"]
    assert isinstance(converged[2], (bool, np.bool_))


@pytest.mark.parametrize(
    "model_class", [TruncatedLFNegativeBinomialP, TruncatedLFGeneralizedPoisson]
)
def test_truncated_fit_regularized_scalar_alpha(model_class):
    # A scalar alpha raised a ValueError because the weights were only
    # created for the exog and not for the extra parameter. Like in
    # NegativeBinomialP the extra parameter is not penalized.
    endog, exog = _simulate_negbin_counts()
    model = model_class(endog, exog)
    alpha = 0.1
    kwds = {"disp": False, "maxiter": 500, "trim_mode": "off"}
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_scalar = model.fit_regularized(alpha=alpha, **kwds)
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_array = model.fit_regularized(
            alpha=alpha * np.array([1, 1, 1, 0]), **kwds
        )
    assert_allclose(res_scalar.params, res_array.params, rtol=1e-6, atol=1e-8)
    # the penalty shrinks the estimates of the slopes
    res_mle = model.fit(maxiter=300, disp=False)
    assert np.all(np.abs(res_scalar.params[1:3]) < np.abs(res_mle.params[1:3]))


@pytest.fixture
def count_data_exposure():
    rng = np.random.default_rng(8842)
    nobs = 500
    exog = add_constant(rng.normal(size=nobs))
    # include exposure < 1 so that a doubly logged exposure would be invalid
    exposure = rng.uniform(0.5, 2.0, size=nobs)
    mu = exposure * np.exp(0.5 + 0.3 * exog[:, 1])
    # overdispersed counts, zeros are dropped by the truncated models
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    return endog, exog, exposure


@pytest.mark.parametrize(
    "model_class",
    [TruncatedLFPoisson, TruncatedLFNegativeBinomialP, TruncatedLFGeneralizedPoisson],
)
def test_truncated_exposure_matches_offset(model_class, count_data_exposure):
    # GH-8842
    endog, exog, exposure = count_data_exposure
    mod_offset = model_class(endog, exog, offset=np.log(exposure))
    mod_exposure = model_class(endog, exog, exposure=exposure)

    params = np.array([0.5, 0.3, 0.5])[: mod_offset.exog.shape[1] + mod_offset.k_extra]
    llf = mod_exposure.loglike(params)
    assert np.isfinite(llf)
    assert_allclose(llf, mod_offset.loglike(params), rtol=1e-12)
    assert_allclose(
        mod_exposure.score(params), mod_offset.score(params), rtol=1e-10
    )


@pytest.mark.parametrize(
    "model_class",
    [TruncatedLFPoisson, TruncatedLFNegativeBinomialP, TruncatedLFGeneralizedPoisson],
)
def test_truncated_exposure_fit_matches_offset(model_class, count_data_exposure):
    # GH-8842
    endog, exog, exposure = count_data_exposure
    mod_offset = model_class(endog, exog, offset=np.log(exposure))
    mod_exposure = model_class(endog, exog, exposure=exposure)

    res_offset = mod_offset.fit(maxiter=300, disp=0)
    res_exposure = mod_exposure.fit(maxiter=300, disp=0)
    assert res_offset.mle_retvals["converged"]
    assert res_exposure.mle_retvals["converged"]
    assert_allclose(res_exposure.params, res_offset.params, rtol=1e-6)
    assert_allclose(res_exposure.llf, res_offset.llf, rtol=1e-10)
    assert_allclose(res_exposure.bse, res_offset.bse, rtol=1e-5)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize(
    "counts, kind, truncation",
    [
        ("overdispersed", "offset", 0),
        ("overdispersed", "exposure", 1),
        # alpha < 0, the lower bound of the parameter space limits the search
        ("underdispersed", "exposure", 0),
        # alpha is larger than 1 with p=1
        ("very overdispersed", "offset", 0),
    ],
)
def test_truncated_genpoisson_start_params(
    count_data_exposure, counts, kind, truncation, p
):
    # The default start values are the estimates of the truncated Poisson
    # model with the same offset or exposure and truncation, and the alpha
    # that maximizes the generalized Poisson log-likelihood given them
    endog, exog, exposure = count_data_exposure
    rng = np.random.default_rng(20261219)
    mean = exposure * np.exp(0.5 + 0.3 * exog[:, 1])
    if counts == "underdispersed":
        endog = rng.binomial(5, mean / (1 + mean))
    elif counts == "very overdispersed":
        endog = rng.negative_binomial(0.5, 0.5 / (0.5 + mean))
    if kind == "offset":
        kwds = {"offset": np.log(exposure)}
    else:
        kwds = {"exposure": exposure}
    model = TruncatedLFGeneralizedPoisson(
        endog, exog, truncation=truncation, p=p, **kwds
    )
    res = model.fit(maxiter=300, disp=0)

    # truncated Poisson log-likelihood, written out
    kept = endog > truncation
    y, x, log_exposure = endog[kept], exog[kept], np.log(exposure[kept])
    counts_truncated = np.arange(truncation + 1)[:, None]

    def neg_loglike(params):
        mu = np.exp(x @ params + log_exposure)
        prob_truncated = stats.poisson.pmf(counts_truncated, mu).sum(0)
        return -np.sum(stats.poisson.logpmf(y, mu) - np.log1p(-prob_truncated))

    res_poi = optimize.minimize(
        neg_loglike,
        np.zeros(2),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12},
    )
    mu = np.exp(x @ res_poi.x + log_exposure)

    def logpmf_genpoisson(counts, alpha):
        a1 = 1 + alpha * mu ** (p - 1)
        a2 = mu + (a1 - 1) * counts
        return (
            np.log(mu)
            + (counts - 1) * np.log(a2)
            - counts * np.log(a1)
            - special.gammaln(counts + 1)
            - a2 / a1
        )

    def neg_loglike_alpha(alpha):
        prob_truncated = np.exp(logpmf_genpoisson(counts_truncated, alpha)).sum(0)
        return -np.sum(logpmf_genpoisson(y, alpha) - np.log1p(-prob_truncated))

    # a1 > 0 and a2 > 0 for alpha > lower
    lower = max(-1 / np.max(mu ** (p - 1)), -np.min(mu ** (2 - p) / y))
    res_alpha = optimize.minimize_scalar(
        neg_loglike_alpha, bounds=(lower, 10), method="bounded"
    )
    # rtol: the optimizers stop at their tolerances, they differ by up to
    # 5e-8 relative
    start = np.append(res_poi.x, res_alpha.x)
    assert_allclose(res.mle_settings["start_params"], start, rtol=1e-6)


def test_truncated_poisson_exposure_loglike(count_data_exposure):
    # GH-8842, compare with the zero-truncated Poisson log-likelihood
    from scipy import stats

    endog, exog, exposure = count_data_exposure
    params = np.array([0.5, 0.3])
    mod = TruncatedLFPoisson(endog, exog, exposure=exposure)

    mask = endog > 0
    mu = exposure[mask] * np.exp(exog[mask] @ params)
    llf = stats.poisson.logpmf(endog[mask], mu) - np.log(-np.expm1(-mu))
    assert_allclose(mod.loglikeobs(params), llf, rtol=1e-12)


@pytest.mark.parametrize("model_class", [NegativeBinomialP, GeneralizedPoisson])
@pytest.mark.parametrize("which", ["mean", "linear", "var", "prob"])
def test_predict_array_exposure(model_class, which, count_data_exposure):
    endog, exog, exposure = count_data_exposure
    params = np.array([0.5, 0.3, 0.5])
    kwds = {"y_values": np.arange(5)} if which == "prob" else {}

    mod = model_class(endog, exog)
    pred = mod.predict(params, exposure=exposure, which=which, **kwds)
    expected = mod.predict(params, offset=np.log(exposure), which=which, **kwds)
    assert_allclose(pred, expected, rtol=1e-12)

    # model exposure is used by default
    mod_exposure = model_class(endog, exog, exposure=exposure)
    assert_allclose(mod_exposure.predict(params, which=which, **kwds), expected)


def test_hurdle_formula_term_tests_use_count_params():
    # The parameters start with the zero model's, the term slices of the
    # formula start at the first column of the count model's exog.
    df = _term_test_data()
    res = HurdleCountModel.from_formula("cnt ~ x + C(g)", df).fit(disp=0)
    assert res.params.index[0].startswith("zm_")
    _check_term_tests_use_formula_params(res)


@pytest.mark.parametrize("name", ["dist", "zerodist"])
def test_hurdle_invalid_dist_raises(name):
    endog, exog = _simulate_negbin_counts()
    with pytest.raises(ValueError, match=f"{name} must be one of"):
        HurdleCountModel(endog, exog, **{name: "Poisson"})
    for value in [None, 1, b"poisson"]:
        with pytest.raises(TypeError, match=f"{name} must be a string"):
            HurdleCountModel(endog, exog, **{name: value})


@pytest.mark.parametrize("method", ["fit", "fit_regularized"])
@pytest.mark.parametrize(
    "model_class",
    [
        TruncatedLFPoisson,
        TruncatedLFNegativeBinomialP,
        TruncatedLFGeneralizedPoisson,
        HurdleCountModel,
    ],
)
def test_margeff_not_implemented(model_class, method):
    # The truncated models returned the coefficients times the mean of the
    # truncated distribution, which is not the derivative of that mean
    endog, exog = _simulate_negbin_counts()
    kwargs = {"alpha": 0.01} if method == "fit_regularized" else {}
    with warnings.catch_warnings():
        # The estimates are not used
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", HessianInversionWarning)
        res = getattr(model_class(endog, exog), method)(disp=0, **kwargs)
    with pytest.raises(NotImplementedError, match="Marginal effects are not"):
        res.get_margeff()


# results/generate_results_count.R: glmmTMB for "trunc_nb1" and "trunc_gp1", a
# likelihood written with stats::dnbinom or VGAM::dgenpois2 for the others
@pytest.mark.parametrize(
    "case, model_class, endog, kwds",
    [
        ("trunc_nb1", TruncatedLFNegativeBinomialP, "y_nb1", {"p": 1}),
        ("trunc_nb1.5", TruncatedLFNegativeBinomialP, "y_nb1", {"p": 1.5}),
        ("trunc1_nb1", TruncatedLFNegativeBinomialP, "y_nb1", {"p": 1}),
        ("trunc_gp1", TruncatedLFGeneralizedPoisson, "y_gp1", {"p": 1}),
        ("trunc_gp2", TruncatedLFGeneralizedPoisson, "y_gp2", {"p": 2}),
        ("trunc1_gp1", TruncatedLFGeneralizedPoisson, "y_gp1", {"p": 1}),
        ("trunc1_gp2", TruncatedLFGeneralizedPoisson, "y_gp2", {"p": 2}),
    ],
)
def test_truncated_r(case, model_class, endog, kwds):
    data, results = load_results_r("count")
    ref = results[case]
    truncation = 1 if case.startswith("trunc1") else 0
    model = model_class(
        data[endog], add_constant(data[["x1", "x2"]]), truncation=truncation, **kwds
    )
    # the default optimizer stops early, newton is started from its estimate
    start = model.fit(maxiter=1000, disp=False)
    assert_allclose(start.params, ref["params"], rtol=1e-3)
    res = model.fit(start_params=start.params, method="newton", tol=1e-8, disp=False)
    assert_allclose(res.params, ref["params"], rtol=1e-6)
    assert_allclose(res.bse, ref["bse"], rtol=5e-6)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)


def _hurdle_r(dist, zerodist):
    data, results = load_results_r("count")
    exog = add_constant(data[["x1", "x2"]])
    model = HurdleCountModel(data["y_hurdle"], exog, dist=dist, zerodist=zerodist)
    # the default optimizer stops early, newton is started from its estimate
    start = model.fit(maxiter=1000, disp=False)
    res = model.fit(start_params=start.params, method="newton", disp=False)
    return res, start, results


@pytest.mark.parametrize("zerodist", ["poisson", "negbin"])
@pytest.mark.parametrize("dist", ["poisson", "negbin"])
def test_hurdle_r(dist, zerodist):
    # pscl::hurdle, results/generate_results_count.R
    res, start, results = _hurdle_r(dist, zerodist)
    ref = results[f"hurdle_{dist}_{zerodist}"]
    assert_allclose(start.params, ref["params"], rtol=1e-3)
    # pscl uses a numerical Hessian
    assert_allclose(res.params, ref["params"], rtol=1e-6)
    assert_allclose(res.bse, ref["bse"], rtol=5e-6)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)
    assert_allclose(res.aic, ref["aic"], rtol=1e-10)
    assert_allclose(res.bic, ref["bic"], rtol=1e-10)
    # the null model, y ~ 1 | 1, is estimated with the default optimizers
    assert_allclose(res.llnull, ref["llnull"], rtol=1e-6)
    assert_allclose(res.llr, 2 * (ref["llf"] - ref["llnull"]), rtol=1e-5)
    assert_allclose(res.prsquared, 1 - ref["llf"] / ref["llnull"], rtol=1e-5)
    assert_allclose(res.resid_pearson[:10], ref["resid_pearson"], rtol=1e-6)


def test_hurdle_get_prediction_r():
    # marginaleffects::predictions of pscl::hurdle, delta method
    res, _, results = _hurdle_r("poisson", "poisson")
    for which, ref in results["hurdle_predict"].items():
        if which == "mean_average":
            pred = res.get_prediction(average=True)
        else:
            pred = res.get_prediction(res.model.exog[:3], which=which)
        assert_allclose(pred.predicted, ref["predicted"], rtol=1e-6)
        assert_allclose(pred.se, ref["se"], rtol=5e-6)


def test_hurdle_negbin_p1_r():
    # The two parts of the likelihood are separate: the count part is the
    # zero-truncated NB1 of glmmTMB. alpha of the zero part is not identified
    # with pzero=1, P(y=0) = exp(-mu log(1 + alpha) / alpha).
    data, results = load_results_r("count")
    ref = results["trunc_nb1"]
    exog = add_constant(data[["x1", "x2"]])
    model = HurdleCountModel(data["y_nb1"], exog, dist="negbin", p=1)
    start = model.fit(maxiter=1000, disp=False)
    res = model.fit(start_params=start.params, method="newton", disp=False)
    assert_allclose(res.params[3:], ref["params"], rtol=1e-6)
    assert_allclose(res.bse[3:], ref["bse"], rtol=5e-6)
    assert_allclose(res.results_count.llf, ref["llf"], rtol=1e-10)


@pytest.mark.parametrize(
    "case, model_class",
    [
        ("trunc_poisson", TruncatedLFPoisson),
        ("trunc_nb2", TruncatedLFNegativeBinomialP),
        ("trunc_gp2", TruncatedLFGeneralizedPoisson),
    ],
)
def test_truncated_fit_regularized_r(case, model_class):
    # results/generate_results_l1.R, an optimizer in R
    data, _ = load_results_r("count")
    _, results = load_results_r("l1")
    model = model_class(data["y_hurdle"], add_constant(data[["x1", "x2"]]))
    _check_l1_r(model, results[case])


@pytest.mark.parametrize("dist", ["poisson", "negbin"])
def test_hurdle_fit_regularized_r(dist):
    # The two parts are separate problems. The zero part is a binomial model
    # with cloglog link, from glmnet.
    data, _ = load_results_r("count")
    _, results = load_results_r("l1")
    zero = results["hurdle_zero"]
    count = results["trunc_poisson" if dist == "poisson" else "trunc_nb2"]
    ref = {key: zero[key] + count[key] for key in zero}
    exog = add_constant(data[["x1", "x2"]])
    _check_l1_r(HurdleCountModel(data["y_hurdle"], exog, dist=dist), ref)
