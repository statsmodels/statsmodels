from statsmodels.compat.platform import PLATFORM_LINUX32
from statsmodels.compat.scipy import SP_LT_116

import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_array_equal,
    assert_equal,
)
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import approx_fprime, approx_hess
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
)
from statsmodels.tools.testing import warns_or_none

from .results.results_discrete import RandHIE
from .test_discrete import CheckModelMixin

QC_MATCH = "QC check did not pass|Could not trim params automatically"


class CheckGeneric(CheckModelMixin):
    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-5, rtol=1e-5)

    def test_llf(self):
        assert_allclose(self.res1.llf, self.res2.llf, atol=1e-5, rtol=1e-5)

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3, rtol=1e-5)

    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=1e-3, rtol=1e-3)

    def test_aic(self):
        assert_allclose(self.res1.aic, self.res2.aic, atol=1e-2, rtol=1e-2)

    def test_bic(self):
        assert_allclose(self.res1.aic, self.res2.aic, atol=1e-1, rtol=1e-1)

    def test_t(self):
        unit_matrix = np.identity(self.res1.params.size)
        t_test = self.res1.t_test(unit_matrix)
        assert_allclose(self.res1.tvalues, t_test.tvalue)

    def test_fit_regularized(self):
        model = self.res1.model

        alpha = np.ones(len(self.res1.params))
        alpha[-2:] = 0
        # the QC check of the SLSQP solution can fail, it depends on scipy
        with warns_or_none(ConvergenceWarning, match=QC_MATCH):
            res_reg = model.fit_regularized(
                alpha=alpha * 0.01, disp=False, maxiter=500
            )

        if self.__class__.__name__ == "TestZeroInflatedModel_probit" and not SP_LT_116:
            pytest.xfail(
                "ZeroInflated with probit fails regularized fit using SciPy 1.16+"
            )
        assert_allclose(res_reg.params[2:], self.res1.params[2:], atol=5e-2, rtol=5e-2)

    def test_init_keys(self):
        init_kwds = self.res1.model._get_init_kwds()
        assert_equal(set(init_kwds.keys()), set(self.init_keys))
        for key, value in self.init_kwds.items():
            assert_equal(init_kwds[key], value)

    def test_null(self):
        # call llnull, so null model is attached, side effect of cached attribute
        assert isinstance(self.res1.llnull, float)
        # check model instead of value
        exog_null = self.res1.res_null.model.exog
        exog_infl_null = self.res1.res_null.model.exog_infl
        assert_array_equal(exog_infl_null.shape, (len(self.res1.model.exog), 1))
        assert_equal(np.ptp(exog_null), 0)
        assert_equal(np.ptp(exog_infl_null), 0)

    @pytest.mark.smoke
    def test_summary(self):
        summ = self.res1.summary()
        # GH 4581
        assert "Covariance Type:" in str(summ)


class TestZeroInflatedModel_logit(CheckGeneric):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        cls.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        exog = sm.add_constant(data.exog[:, 1:4], prepend=False)
        exog_infl = sm.add_constant(data.exog[:, 0], prepend=False)
        cls.res1 = sm.ZeroInflatedPoisson(
            data.endog, exog, exog_infl=exog_infl, inflation="logit"
        ).fit(method="newton", maxiter=500, disp=False)
        # for llnull test
        cls.res1._results._attach_nullmodel = True
        cls.init_keys = ["exog_infl", "exposure", "inflation", "offset"]
        cls.init_kwds = {"inflation": "logit"}
        res2 = RandHIE.zero_inflated_poisson_logit
        cls.res2 = res2

    def test_bse(self):
        # tighter than CheckGeneric, needs the cross terms in the hessian
        assert_allclose(self.res1.bse, self.res2.bse, rtol=1e-4)


@pytest.mark.slow
class TestZeroInflatedModel_probit(CheckGeneric):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        cls.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        exog = sm.add_constant(data.exog[:, 1:4], prepend=False)
        exog_infl = sm.add_constant(data.exog[:, 0], prepend=False)
        cls.res1 = sm.ZeroInflatedPoisson(
            data.endog, exog, exog_infl=exog_infl, inflation="probit"
        ).fit(method="newton", maxiter=500, disp=False)
        # for llnull test
        cls.res1._results._attach_nullmodel = True
        cls.init_keys = ["exog_infl", "exposure", "inflation", "offset"]
        cls.init_kwds = {"inflation": "probit"}
        res2 = RandHIE.zero_inflated_poisson_probit
        cls.res2 = res2

    @pytest.mark.skipif(PLATFORM_LINUX32, reason="Fails on 32-bit Linux")
    def test_fit_regularized(self):
        super().test_fit_regularized()


class TestZeroInflatedModel_offset(CheckGeneric):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        cls.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        exog = sm.add_constant(data.exog[:, 1:4], prepend=False)
        exog_infl = sm.add_constant(data.exog[:, 0], prepend=False)
        cls.res1 = sm.ZeroInflatedPoisson(
            data.endog, exog, exog_infl=exog_infl, offset=data.exog[:, 7]
        ).fit(method="newton", maxiter=500, disp=False)
        # for llnull test
        cls.res1._results._attach_nullmodel = True
        cls.init_keys = ["exog_infl", "exposure", "inflation", "offset"]
        cls.init_kwds = {"inflation": "logit"}
        res2 = RandHIE.zero_inflated_poisson_offset
        cls.res2 = res2

    def test_bse(self):
        # tighter than CheckGeneric, needs the cross terms in the hessian
        assert_allclose(self.res1.bse, self.res2.bse, rtol=1e-4)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_exposure(self):
        # This test mostly the equivalence of offset and exposure = exp(offset)
        # use data arrays from class model
        res1 = self.res1
        model1 = res1.model
        offset = model1.offset
        model3 = sm.ZeroInflatedPoisson(
            model1.endog,
            model1.exog,
            exog_infl=model1.exog_infl,
            exposure=np.exp(offset),
        )
        res3 = model3.fit(
            start_params=res1.params, method="newton", maxiter=500, disp=False
        )

        assert_allclose(res3.params, res1.params, atol=1e-6, rtol=1e-6)
        fitted1 = res1.predict()
        fitted3 = res3.predict()
        assert_allclose(fitted3, fitted1, atol=1e-6, rtol=1e-6)

        ex = model1.exog
        ex_infl = model1.exog_infl
        offset = model1.offset
        fitted1_0 = res1.predict(exog=ex, exog_infl=ex_infl, offset=offset.tolist())
        fitted3_0 = res3.predict(exog=ex, exog_infl=ex_infl, exposure=np.exp(offset))
        assert_allclose(fitted3_0, fitted1_0, atol=1e-6, rtol=1e-6)

        ex = model1.exog[:10:2]
        ex_infl = model1.exog_infl[:10:2]
        offset = offset[:10:2]
        # # TODO: this raises with shape mismatch,
        # # i.e., uses offset or exposure from model -> fix it or not?
        # GLM.predict to setting offset and exposure to zero
        # fitted1_1 = self.res1.predict(exog=ex, exog_infl=ex_infl)
        # fitted3_1 = res3.predict(exog=ex, exog_infl=ex_infl)
        # assert_allclose(fitted3_1, fitted1_1, atol=1e-6, rtol=1e-6)

        fitted1_2 = res1.predict(exog=ex, exog_infl=ex_infl, offset=offset)
        fitted3_2 = res3.predict(exog=ex, exog_infl=ex_infl, exposure=np.exp(offset))
        assert_allclose(fitted3_2, fitted1_2, atol=1e-6, rtol=1e-6)
        assert_allclose(fitted1_2, fitted1[:10:2], atol=1e-6, rtol=1e-6)
        assert_allclose(fitted3_2, fitted1[:10:2], atol=1e-6, rtol=1e-6)

        # without specifying offset and exposure
        fitted1_3 = res1.predict(exog=ex, exog_infl=ex_infl)
        fitted3_3 = res3.predict(exog=ex, exog_infl=ex_infl)
        assert_allclose(fitted3_3, fitted1_3, atol=1e-6, rtol=1e-6)


class TestZeroInflatedModelPandas(CheckGeneric):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load_pandas()
        cls.endog = data.endog
        cls.data = data
        exog = sm.add_constant(data.exog.iloc[:, 1:4], prepend=False)
        exog_infl = sm.add_constant(data.exog.iloc[:, 0], prepend=False)
        # we do not need to verify convergence here
        start_params = np.asarray(
            [
                0.10337834587498942,
                -1.0459825102508549,
                -0.08219794475894268,
                0.00856917434709146,
                -0.026795737379474334,
                1.4823632430107334,
            ]
        )
        model = sm.ZeroInflatedPoisson(
            data.endog, exog, exog_infl=exog_infl, inflation="logit"
        )
        cls.res1 = model.fit(
            start_params=start_params, method="newton", maxiter=500, disp=False
        )
        # for llnull test
        cls.res1._results._attach_nullmodel = True
        cls.init_keys = ["exog_infl", "exposure", "inflation", "offset"]
        cls.init_kwds = {"inflation": "logit"}
        res2 = RandHIE.zero_inflated_poisson_logit
        cls.res2 = res2

    def test_bse(self):
        # tighter than CheckGeneric, needs the cross terms in the hessian
        assert_allclose(self.res1.bse, self.res2.bse, rtol=1e-4)

    def test_names(self):
        param_names = [
            "inflate_lncoins",
            "inflate_const",
            "idp",
            "lpi",
            "fmde",
            "const",
        ]
        assert_array_equal(self.res1.model.exog_names, param_names)
        assert_array_equal(self.res1.params.index.tolist(), param_names)
        assert_array_equal(self.res1.bse.index.tolist(), param_names)

        exog = sm.add_constant(self.data.exog.iloc[:, 1:4], prepend=True)
        exog_infl = sm.add_constant(self.data.exog.iloc[:, 0], prepend=True)
        param_names = [
            "inflate_const",
            "inflate_lncoins",
            "const",
            "idp",
            "lpi",
            "fmde",
        ]
        model = sm.ZeroInflatedPoisson(
            self.data.endog, exog, exog_infl=exog_infl, inflation="logit"
        )
        assert_array_equal(model.exog_names, param_names)


class TestZeroInflatedPoisson_predict:
    @classmethod
    def setup_class(cls):
        expected_params = [1, 0.5]
        rs = np.random.RandomState(999)
        nobs = 2000
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = exog.dot(expected_params)
        cls.endog = sm.distributions.zipoisson.rvs(
            mu_true, 0.05, size=mu_true.shape, random_state=rs
        )
        model = sm.ZeroInflatedPoisson(cls.endog, exog)
        cls.res = model.fit(method="bfgs", maxiter=5000, disp=False)

        cls.params_true = [mu_true, 0.05, nobs]

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_mean(self):
        def compute_conf_interval_95(mu, prob_infl, nobs):
            dispersion_factor = 1 + prob_infl * mu

            # scalar variance of the mixture of zip
            var = (dispersion_factor * (1 - prob_infl) * mu).mean()
            var += (((1 - prob_infl) * mu) ** 2).mean()
            var -= (((1 - prob_infl) * mu).mean()) ** 2
            std = np.sqrt(var)
            # Central limit theorem
            conf_intv_95 = 2 * std / np.sqrt(nobs)
            return conf_intv_95

        conf_interval_95 = compute_conf_interval_95(*self.params_true)
        # Use a local results class for thread safety
        res = self.res
        assert_allclose(
            res.predict().mean(), self.endog.mean(), atol=conf_interval_95, rtol=0
        )

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_var(self):
        def compute_mixture_var(dispersion_factor, prob_main, mu):
            # the variance of the mixture is the mixture of the variances plus
            # a non-negative term accounting for the (weighted)
            # dispersion of the means, see stats.stackexchange #16609 and
            #  Casella & Berger's Statistical Inference (Example 10.2.1)
            prob_infl = 1 - prob_main
            var = (dispersion_factor * (1 - prob_infl) * mu).mean()
            var += (((1 - prob_infl) * mu) ** 2).mean()
            var -= (((1 - prob_infl) * mu).mean()) ** 2
            return var

        res = self.res
        var_fitted = compute_mixture_var(
            res._dispersion_factor,
            res.predict(which="prob-main"),
            res.predict(which="mean-main"),
        )

        assert_allclose(var_fitted.mean(), self.endog.var(), atol=5e-2, rtol=5e-2)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_predict_prob(self):
        res = self.res

        pr = res.predict(which="prob")
        pr2 = sm.distributions.zipoisson.pmf(
            np.arange(pr.shape[1])[:, None], res.predict(), 0.05
        ).T
        assert_allclose(pr, pr2, rtol=0.05, atol=0.05)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_predict_options(self):
        # check default exog_infl, see #4757
        res = self.res
        n = 5
        pr1 = res.predict(which="prob")
        pr0 = res.predict(exog=res.model.exog[:n], which="prob")
        assert_allclose(pr0, pr1[:n], rtol=1e-10)

        fitted1 = res.predict()
        fitted0 = res.predict(exog=res.model.exog[:n])
        assert_allclose(fitted0, fitted1[:n], rtol=1e-10)


@pytest.mark.slow
class TestZeroInflatedGeneralizedPoisson(CheckGeneric):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        cls.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        exog = sm.add_constant(data.exog[:, 1:4], prepend=False)
        exog_infl = sm.add_constant(data.exog[:, 0], prepend=False)
        cls.res1 = sm.ZeroInflatedGeneralizedPoisson(
            data.endog, exog, exog_infl=exog_infl, p=1
        ).fit(method="newton", maxiter=500, disp=False)
        # for llnull test
        cls.res1._results._attach_nullmodel = True
        cls.init_keys = ["exog_infl", "exposure", "inflation", "offset", "p"]
        cls.init_kwds = {"inflation": "logit", "p": 1}
        res2 = RandHIE.zero_inflated_generalized_poisson
        cls.res2 = res2

    def test_bse(self):
        pass

    def test_conf_int(self):
        pass

    def test_bic(self):
        pass

    def test_t(self):
        unit_matrix = np.identity(self.res1.params.size)
        t_test = self.res1.t_test(unit_matrix)
        assert_allclose(self.res1.tvalues, t_test.tvalue)

    def test_minimize(self):
        # check additional optimizers using the `minimize` option
        model = self.res1.model
        # use the same start_params, but avoid recomputing
        start_params = self.res1.mle_settings["start_params"]

        res_ncg = model.fit(
            start_params=start_params,
            method="minimize",
            min_method="trust-ncg",
            maxiter=500,
            disp=False,
        )

        assert_allclose(res_ncg.params, self.res2.params, atol=1e-3, rtol=0.04)
        assert_allclose(res_ncg.bse, self.res2.bse, atol=1e-3, rtol=0.6)
        assert_(res_ncg.mle_retvals["converged"] is True)

        res_dog = model.fit(
            start_params=start_params,
            method="minimize",
            min_method="dogleg",
            maxiter=500,
            disp=False,
        )

        assert_allclose(res_dog.params, self.res2.params, atol=1e-3, rtol=3e-3)
        assert_allclose(res_dog.bse, self.res2.bse, atol=1e-3, rtol=0.6)
        assert_(res_dog.mle_retvals["converged"] is True)

        # Ser random_state here to improve reproducibility
        random_state = np.random.RandomState(1)
        seed = {"seed": random_state}
        # converged is False for basinhopping, the parameters agree
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            res_bh = model.fit(
                start_params=start_params,
                method="basinhopping",
                niter=500,
                stepsize=0.1,
                niter_success=None,
                disp=False,
                interval=1,
                **seed,
            )

        assert_allclose(res_bh.params, self.res2.params, atol=1e-4, rtol=1e-4)
        assert_allclose(res_bh.bse, self.res2.bse, atol=1e-3, rtol=0.6)
        # skip, res_bh reports converged is false but params agree
        # assert_(res_bh.mle_retvals['converged'] is True)


@pytest.mark.slow
class TestZeroInflatedGeneralizedPoisson_predict:
    @classmethod
    def setup_class(cls):
        expected_params = [1, 0.5, 0.5]
        rs = np.random.RandomState(999)
        nobs = 2000
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = exog.dot(expected_params[:-1])
        cls.endog = sm.distributions.zigenpoisson.rvs(
            mu_true, expected_params[-1], 2, 0.5, size=mu_true.shape, random_state=rs
        )
        model = sm.ZeroInflatedGeneralizedPoisson(cls.endog, exog, p=2)
        cls.res = model.fit(method="bfgs", maxiter=5000, disp=False)

        cls.params_true = [mu_true, expected_params[-1], 2, 0.5, nobs]

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_mean(self):
        def compute_conf_interval_95(mu, alpha, p, prob_infl, nobs):
            p = p - 1
            dispersion_factor = (1 + alpha * mu**p) ** 2 + prob_infl * mu

            # scalar variance of the mixture of zip
            var = (dispersion_factor * (1 - prob_infl) * mu).mean()
            var += (((1 - prob_infl) * mu) ** 2).mean()
            var -= (((1 - prob_infl) * mu).mean()) ** 2
            std = np.sqrt(var)
            # Central limit theorem
            conf_intv_95 = 2 * std / np.sqrt(nobs)
            return conf_intv_95

        conf_interval_95 = compute_conf_interval_95(*self.params_true)
        res = self.res
        assert_allclose(
            res.predict().mean(), self.endog.mean(), atol=conf_interval_95, rtol=0
        )

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_var(self):
        def compute_mixture_var(dispersion_factor, prob_main, mu):
            prob_infl = 1 - prob_main
            var = (dispersion_factor * (1 - prob_infl) * mu).mean()
            var += (((1 - prob_infl) * mu) ** 2).mean()
            var -= (((1 - prob_infl) * mu).mean()) ** 2
            return var

        res = self.res
        var_fitted = compute_mixture_var(
            res._dispersion_factor,
            res.predict(which="prob-main"),
            res.predict(which="mean-main"),
        )

        assert_allclose(var_fitted.mean(), self.endog.var(), atol=0.05, rtol=0.1)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_predict_prob(self):
        res = self.res

        pr = res.predict(which="prob")
        pr2 = sm.distributions.zinegbin.pmf(
            np.arange(pr.shape[1])[:, None], res.predict(), 0.5, 2, 0.5
        ).T
        assert_allclose(pr, pr2, rtol=0.08, atol=0.05)


class TestZeroInflatedNegativeBinomialP(CheckGeneric):
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        cls.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        exog = sm.add_constant(data.exog[:, 1], prepend=False)
        exog_infl = sm.add_constant(data.exog[:, 0], prepend=False)
        # cheating for now, parameters are not well identified in this dataset
        # see https://github.com/statsmodels/statsmodels/pull/3928#issuecomment-331724022
        sp = np.array([1.88, -10.28, -0.20, 1.14, 1.34])
        cls.res1 = sm.ZeroInflatedNegativeBinomialP(
            data.endog, exog, exog_infl=exog_infl, p=2
        ).fit(start_params=sp, method="nm", xtol=1e-6, maxiter=5000, disp=False)
        # for llnull test
        cls.res1._results._attach_nullmodel = True
        cls.init_keys = ["exog_infl", "exposure", "inflation", "offset", "p"]
        cls.init_kwds = {"inflation": "logit", "p": 2}
        res2 = RandHIE.zero_inflated_negative_binomial
        cls.res2 = res2

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-3, rtol=1e-3)

    def test_conf_int(self):
        pass

    def test_bic(self):
        pass

    def test_fit_regularized(self):
        model = self.res1.model

        alpha = np.ones(len(self.res1.params))
        alpha[-2:] = 0
        # the QC check of the SLSQP solution can fail, it depends on scipy
        with warns_or_none(ConvergenceWarning, match=QC_MATCH):
            res_reg = model.fit_regularized(
                alpha=alpha * 0.01, disp=False, maxiter=500
            )

        assert_allclose(res_reg.params[2:], self.res1.params[2:], atol=1e-1, rtol=1e-1)

    # possibly slow, adds 25 seconds
    def test_minimize(self):
        # check additional optimizers using the `minimize` option
        model = self.res1.model
        # use the same start_params, but avoid recomputing
        start_params = self.res1.mle_settings["start_params"]

        res_ncg = model.fit(
            start_params=start_params,
            method="minimize",
            min_method="trust-ncg",
            maxiter=500,
            disp=False,
        )

        assert_allclose(res_ncg.params, self.res2.params, atol=1e-3, rtol=0.03)
        assert_allclose(res_ncg.bse, self.res2.bse, atol=1e-3, rtol=0.06)
        assert_(res_ncg.mle_retvals["converged"] is True)

        res_dog = model.fit(
            start_params=start_params,
            method="minimize",
            min_method="dogleg",
            maxiter=500,
            disp=False,
        )

        assert_allclose(res_dog.params, self.res2.params, atol=1e-3, rtol=3e-3)
        assert_allclose(res_dog.bse, self.res2.bse, atol=1e-3, rtol=7e-3)
        assert_(res_dog.mle_retvals["converged"] is True)

        rs = np.random.RandomState(328390219)
        # converged is False when niter_success stops basinhopping early
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            res_bh = model.fit(
                start_params=start_params,
                method="basinhopping",
                maxiter=500,
                niter_success=3,
                disp=False,
                seed=rs,
            )

        assert_allclose(res_bh.params, self.res2.params, atol=1e-4, rtol=3e-4)
        assert_allclose(res_bh.bse, self.res2.bse, atol=1e-3, rtol=1e-3)
        # skip, res_bh reports converged is false but params agree
        # assert_(res_bh.mle_retvals['converged'] is True)


class TestZeroInflatedNegativeBinomialP_predict:
    @classmethod
    def setup_class(cls):

        expected_params = [1, 1, 0.5]
        rs = np.random.RandomState(999)
        nobs = 5000
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 0

        prob_infl = 0.15
        mu_true = np.exp(exog.dot(expected_params[:-1]))
        cls.endog = sm.distributions.zinegbin.rvs(
            mu_true,
            expected_params[-1],
            2,
            prob_infl,
            size=mu_true.shape,
            random_state=rs,
        )
        model = sm.ZeroInflatedNegativeBinomialP(cls.endog, exog, p=2)
        cls.res = model.fit(method="bfgs", maxiter=5000, disp=False)

        # attach others
        cls.prob_infl = prob_infl
        cls.params_true = [mu_true, expected_params[-1], 2, prob_infl, nobs]

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_mean(self):
        def compute_conf_interval_95(mu, alpha, p, prob_infl, nobs):
            dispersion_factor = 1 + alpha * mu ** (p - 1) + prob_infl * mu

            # scalar variance of the mixture of zip
            var = (dispersion_factor * (1 - prob_infl) * mu).mean()
            var += (((1 - prob_infl) * mu) ** 2).mean()
            var -= (((1 - prob_infl) * mu).mean()) ** 2
            std = np.sqrt(var)
            # Central limit theorem
            conf_intv_95 = 2 * std / np.sqrt(nobs)
            return conf_intv_95

        conf_interval_95 = compute_conf_interval_95(*self.params_true)
        mean_true = ((1 - self.prob_infl) * self.params_true[0]).mean()
        # Use a local results class for thread safety
        res = self.res
        assert_allclose(res.predict().mean(), mean_true, atol=conf_interval_95, rtol=0)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_var(self):
        # todo check precision
        def compute_mixture_var(dispersion_factor, prob_main, mu):
            prob_infl = 1 - prob_main
            var = (dispersion_factor * (1 - prob_infl) * mu).mean()
            var += (((1 - prob_infl) * mu) ** 2).mean()
            var -= (((1 - prob_infl) * mu).mean()) ** 2
            return var

        res = self.res
        var_fitted = compute_mixture_var(
            res._dispersion_factor,
            res.predict(which="prob-main"),
            res.predict(which="mean-main"),
        )

        assert_allclose(var_fitted.mean(), self.endog.var(), rtol=0.2)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_predict_prob(self):
        res = self.res
        endog = res.model.endog

        pr = res.predict(which="prob")
        pr2 = sm.distributions.zinegbin.pmf(
            np.arange(pr.shape[1])[:, None], res.predict(), 0.5, 2, self.prob_infl
        ).T
        assert_allclose(pr, pr2, rtol=0.1, atol=0.1)
        prm = pr.mean(0)
        pr2m = pr2.mean(0)
        freq = np.bincount(endog.astype(int)) / len(endog)
        assert_allclose(((pr2m - prm) ** 2).mean(), 0, rtol=1e-10, atol=5e-4)
        assert_allclose(((prm - freq) ** 2).mean(), 0, rtol=1e-10, atol=1e-4)

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_predict_generic_zi(self):
        # These tests do not use numbers from other packages.
        # Tests are on closeness of estimated to true/DGP values
        # and theoretical relationship between quantities
        res = self.res
        endog = self.endog
        exog = self.res.model.exog
        prob_infl = self.prob_infl
        nobs = len(endog)

        freq = np.bincount(endog.astype(int)) / len(endog)
        probs = res.predict(which="prob")
        probsm = probs.mean(0)
        assert_allclose(freq, probsm, atol=0.02)

        probs_unique = res.predict(
            exog=[[1, 0], [1, 1]], exog_infl=np.asarray([[1], [1]]), which="prob"
        )
        # no default for exog_infl yet
        # probs_unique = res.predict(exog=[[1, 0], [1, 1]], which='prob')

        probs_unique2 = probs[[1, nobs - 1]]

        assert_allclose(probs_unique, probs_unique2, atol=1e-10)

        probs0_unique = res.predict(
            exog=[[1, 0], [1, 1]], exog_infl=np.asarray([[1], [1]]), which="prob-zero"
        )
        assert_allclose(probs0_unique, probs_unique2[:, 0], rtol=1e-10)

        probs_main_unique = res.predict(
            exog=[[1, 0], [1, 1]], exog_infl=np.asarray([[1], [1]]), which="prob-main"
        )
        probs_main = res.predict(which="prob-main")
        probs_main[[0, -1]]
        assert_allclose(probs_main_unique, probs_main[[0, -1]], rtol=1e-10)
        assert_allclose(probs_main_unique, 1 - prob_infl, atol=0.01)

        pred = res.predict(exog=[[1, 0], [1, 1]], exog_infl=np.asarray([[1], [1]]))
        pred1 = endog[exog[:, 1] == 0].mean(), endog[exog[:, 1] == 1].mean()
        assert_allclose(pred, pred1, rtol=0.05)

        pred_main_unique = res.predict(
            exog=[[1, 0], [1, 1]], exog_infl=np.asarray([[1], [1]]), which="mean-main"
        )
        assert_allclose(
            pred_main_unique, np.exp(np.cumsum(res.params[1:3])), rtol=1e-10
        )

        # TODO: why does the following fail, params are not close enough to DGP
        # but results are close statistics of simulated data
        # what is mu_true in DGP sm.distributions.zinegbin.rvs
        # assert_allclose(pred_main_unique, mu_true[[1, -1]] * (1 - prob_infl), rtol=0.01)

        # mean-nonzero
        mean_nz = (
            endog[(exog[:, 1] == 0) & (endog > 0)].mean(),
            endog[(exog[:, 1] == 1) & (endog > 0)].mean(),
        )
        pred_nonzero_unique = res.predict(
            exog=[[1, 0], [1, 1]],
            exog_infl=np.asarray([[1], [1]]),
            which="mean-nonzero",
        )
        assert_allclose(pred_nonzero_unique, mean_nz, rtol=0.05)

        pred_lin_unique = res.predict(
            exog=[[1, 0], [1, 1]], exog_infl=np.asarray([[1], [1]]), which="linear"
        )
        assert_allclose(pred_lin_unique, np.cumsum(res.params[1:3]), rtol=1e-10)


class TestZeroInflatedNegativeBinomialP_predict2:
    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()

        cls.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        exog = data.exog
        start_params = np.array(
            [
                -2.83983767,
                -2.31595924,
                -3.9263248,
                -4.01816431,
                -5.52251843,
                -2.4351714,
                -4.61636366,
                -4.17959785,
                -0.12960256,
                -0.05653484,
                -0.21206673,
                0.08782572,
                -0.02991995,
                0.22901208,
                0.0620983,
                0.06809681,
                0.0841814,
                0.185506,
                1.36527888,
            ]
        )
        mod = sm.ZeroInflatedNegativeBinomialP(cls.endog, exog, exog_infl=exog, p=2)
        # the hessian at the bfgs solution is not invertible on some platforms
        with warns_or_none(HessianInversionWarning, match="Inverting hessian failed"):
            res = mod.fit(
                start_params=start_params, method="bfgs", maxiter=1000, disp=False
            )
        cls.res = res

    @pytest.mark.thread_unsafe(reason="count models are not threadsafe")
    def test_mean(self):
        res = self.res
        assert_allclose(res.predict().mean(), self.endog.mean(), atol=0.02)

    def test_zero_nonzero_mean(self):
        mean1 = self.endog.mean()
        mean2 = (1 - self.res.predict(which="prob-zero").mean()) * self.res.predict(
            which="mean-nonzero"
        ).mean()
        assert_allclose(mean1, mean2, atol=0.2)


@pytest.mark.parametrize("infl_design", ["const", "one_x", "two_x", "exog"])
@pytest.mark.parametrize("offset_exposure", [None, "offset", "exposure"])
def test_zip_hessian_numdiff(offset_exposure, infl_design):
    # cross derivatives between inflation and count parameters were dropped
    # k_exog is 3, k_inflate is 1, 2, 3 and 3. "two_x" has a square cross
    # block that is not symmetric. In "exog", exog_infl is exog and the block
    # is symmetric, so it does not detect a missing transpose.
    rng = np.random.default_rng(987125)
    nobs = 1000
    exog = sm.add_constant(rng.normal(size=(nobs, 2)))
    if infl_design == "const":
        exog_infl = None
        z = np.ones((nobs, 1))
    elif infl_design == "one_x":
        exog_infl = sm.add_constant(rng.normal(size=nobs))
        z = exog_infl
    elif infl_design == "two_x":
        exog_infl = sm.add_constant(rng.normal(size=(nobs, 2)))
        z = exog_infl
    else:
        exog_infl = exog
        z = exog
    k_infl = z.shape[1]
    kwds = {}
    if offset_exposure == "offset":
        kwds["offset"] = 0.2 * rng.normal(size=nobs)
    elif offset_exposure == "exposure":
        kwds["exposure"] = np.exp(0.2 * rng.normal(size=nobs))
    mu = np.exp(exog @ [0.5, 0.2, -0.1])
    prob_infl = 1 / (1 + np.exp(-z @ [-0.5, 0.3, -0.2][:k_infl]))
    endog = rng.poisson(mu)
    endog[rng.random(nobs) < prob_infl] = 0
    model = sm.ZeroInflatedPoisson(endog, exog, exog_infl=exog_infl, **kwds)
    assert model.k_inflate == k_infl
    params = np.r_[[-0.4, 0.2, 0.3][:k_infl], [0.6, 0.1, -0.2]]
    hess = model.hessian(params)
    hess_num = approx_hess(params, model.loglike)
    assert_allclose(hess, hess.T, rtol=1e-13)
    assert_allclose(hess, hess_num, rtol=1e-5, atol=1e-5 * np.abs(hess_num).max())

    score = model.score(params)
    score_num = approx_fprime(params, model.loglike, centered=True)
    assert_allclose(score, score_num, rtol=1e-6, atol=1e-6 * np.abs(score_num).max())

    res = model.fit(method="newton", maxiter=100, disp=False)
    hess_num = approx_hess(res.params, model.loglike)
    bse_num = np.sqrt(np.diag(np.linalg.inv(-hess_num)))
    assert_allclose(res.bse, bse_num, rtol=1e-5)


class TestPandasOffset:

    def test_pd_offset_exposure(self):
        endog = pd.DataFrame({"F": [0.0, 1.0, 0.0, 0.0, 1.0]})
        exog = pd.DataFrame(
            {"I": [1.0, 1.0, 1.0, 1.0, 1.0], "C": [0.0, 1.0, 0.0, 1.0, 0.0]}
        )
        exposure = pd.Series([1.0, 1, 1, 2, 1])
        offset = pd.Series([1, 1, 1, 2, 1])
        sm.Poisson(endog=endog, exog=exog, offset=offset).fit()
        inflations = ["logit", "probit"]
        for inflation in inflations:
            sm.ZeroInflatedPoisson(
                endog=endog, exog=exog["I"], exposure=exposure, inflation=inflation
            ).fit()


def _fit_zero_inflated_poisson_for_summary():
    data = sm.datasets.randhie.load()
    endog = np.asarray(data.endog)
    exog = np.asarray(data.exog)
    exog_infl = sm.add_constant(exog[:, 0], prepend=False)
    exog = sm.add_constant(exog[:, 1:4], prepend=False)
    return sm.ZeroInflatedPoisson(
        endog, exog, exog_infl=exog_infl, inflation="logit"
    ).fit(method="newton", maxiter=500, disp=False)


def _fit_zero_inflated_generalized_poisson_for_summary():
    data = sm.datasets.randhie.load()
    endog = np.asarray(data.endog)
    exog = np.asarray(data.exog)
    exog_infl = sm.add_constant(exog[:, 0], prepend=False)
    exog = sm.add_constant(exog[:, 1:4], prepend=False)
    return sm.ZeroInflatedGeneralizedPoisson(
        endog, exog, exog_infl=exog_infl, p=1
    ).fit(method="newton", maxiter=500, disp=False)


def _fit_zero_inflated_negative_binomial_for_summary():
    data = sm.datasets.randhie.load()
    endog = np.asarray(data.endog)
    exog = np.asarray(data.exog)
    exog_infl = sm.add_constant(exog[:, 0], prepend=False)
    exog = sm.add_constant(exog[:, 1], prepend=False)
    # cheating for now, parameters are not well identified in this dataset
    # see https://github.com/statsmodels/statsmodels/pull/3928#issuecomment-331724022
    sp = np.array([1.88, -10.28, -0.20, 1.14, 1.34])
    return sm.ZeroInflatedNegativeBinomialP(
        endog, exog, exog_infl=exog_infl, p=2
    ).fit(start_params=sp, method="nm", xtol=1e-6, maxiter=5000, disp=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "fit_func",
    [
        _fit_zero_inflated_poisson_for_summary,
        _fit_zero_inflated_generalized_poisson_for_summary,
        _fit_zero_inflated_negative_binomial_for_summary,
    ],
    ids=[
        "ZeroInflatedPoisson",
        "ZeroInflatedGeneralizedPoisson",
        "ZeroInflatedNegativeBinomialP",
    ],
)
def test_summary_after_remove_data(fit_func):
    # summary() must still work after remove_data() has been called
    res = fit_func()
    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_llnull_zinbp_singular_null_hessian():
    # The null model of a zero-inflated model has a constant in the inflation
    # model. With these data the inflation probability of the null model
    # tends to zero, its Hessian is singular, and llnull should not warn
    # about the null model, which the user did not fit.
    res = _fit_zero_inflated_negative_binomial_for_summary()
    with warnings.catch_warnings():
        warnings.simplefilter("error", HessianInversionWarning)
        llnull = res.llnull
    # Without inflation the null model is the constant-only NB-2 model
    endog = res.model.endog
    res_nb = sm.NegativeBinomial(endog, np.ones_like(endog)).fit(disp=0)
    assert_allclose(llnull, res_nb.llf, rtol=1e-8)


@pytest.mark.parametrize(
    "model_class",
    [
        sm.ZeroInflatedPoisson,
        sm.ZeroInflatedNegativeBinomialP,
        sm.ZeroInflatedGeneralizedPoisson,
    ],
)
def test_predict_prob_exposure(model_class):
    # exposure was logged twice, or raised with an array, in which="prob"
    rng = np.random.default_rng(8842)
    nobs = 300
    exog = sm.add_constant(rng.normal(size=nobs))
    exposure = rng.uniform(0.5, 2.0, size=nobs)
    mu = exposure * np.exp(0.5 + 0.3 * exog[:, 1])
    endog = rng.negative_binomial(2, 2 / (2 + mu)) * (rng.uniform(size=nobs) > 0.2)
    y_values = np.arange(4)

    mod_offset = model_class(endog, exog, offset=np.log(exposure))
    # ZeroInflatedPoisson has no extra dispersion parameter
    params = np.array([-1.0, 0.5, 0.3, 0.5])[: len(mod_offset.exog_names)]
    expected = mod_offset.predict(params, which="prob", y_values=y_values)

    mod_exposure = model_class(endog, exog, exposure=exposure)
    pred = mod_exposure.predict(params, which="prob", y_values=y_values)
    assert_allclose(pred, expected, rtol=1e-12)
    pred = mod_exposure.predict(
        params, exog=exog, exposure=exposure, which="prob", y_values=y_values
    )
    assert_allclose(pred, expected, rtol=1e-12)


# Counts from ``scipy.stats.nbinom.rvs(10, 0.5, size=100)`` with each draw set
# to zero with probability 0.5, using ``np.random.default_rng(seed)`` for both
# steps (issue 9156). The data are stored so that the test does not depend on
# the random number stream.
ZINB_9156_ENDOG = {
    0: [
        2, 0, 4, 16, 15, 0, 14, 8, 8, 10, 12, 25, 17, 5, 0, 14, 4, 0, 0, 0, 17,
        9, 0, 0, 8, 7, 10, 12, 10, 0, 8, 13, 10, 0, 0, 0, 9, 7, 8, 0, 0, 9, 0,
        0, 19, 0, 0, 0, 0, 16, 0, 0, 8, 18, 0, 11, 0, 6, 13, 0, 4, 0, 0, 0, 5,
        9, 20, 7, 0, 0, 12, 0, 10, 8, 5, 0, 8, 0, 9, 0, 0, 4, 0, 0, 10, 7, 9,
        17, 8, 7, 0, 13, 0, 5, 9, 7, 9, 0, 10, 12,
    ],
    7: [
        8, 10, 15, 3, 0, 0, 0, 0, 9, 0, 0, 9, 0, 0, 5, 5, 0, 10, 0, 0, 7, 0,
        0, 5, 6, 0, 6, 0, 13, 0, 0, 0, 6, 0, 18, 13, 14, 0, 8, 11, 7, 0, 0, 0,
        0, 9, 0, 0, 0, 0, 0, 10, 0, 0, 14, 0, 0, 7, 9, 4, 0, 0, 0, 0, 0, 0,
        13, 0, 0, 8, 0, 0, 0, 13, 6, 6, 9, 0, 0, 5, 5, 13, 6, 6, 0, 11, 0, 0,
        3, 3, 4, 0, 0, 0, 12, 12, 0, 5, 0, 0,
    ],
}  # fmt: skip

# Reference values: R 4.6.2, pscl 1.5.9, ``zeroinfl(y ~ 1 | 1, dist="negbin")``.
# The statsmodels dispersion ``alpha`` is ``1 / theta`` in R. The values are
# the log-likelihood, the inflation constant, the count constant and alpha,
# and the standard errors of the two constants.
ZINB_9156_R = {
    0: (
        -238.611501148,
        [-0.407488131, 2.311726688, 0.092859881],
        [0.20437841, 0.05666091],
    ),
    7: (
        -188.945469893,
        [0.198371315, 2.134875065, 0.068148289],
        [0.20122463, 0.06454703],
    ),
}


@pytest.mark.parametrize("seed", [0, 7])
def test_zinb_start_params_inflated_zeros(seed):
    # The default fit failed when the start for alpha, taken from a negative
    # binomial fit to all of the data, was far too large (issue 9156)
    endog = np.array(ZINB_9156_ENDOG[seed])
    llf, params, bse = ZINB_9156_R[seed]
    res = sm.ZeroInflatedNegativeBinomialP(endog, np.ones((endog.size, 1))).fit(
        disp=False
    )
    assert res.mle_retvals["converged"]
    assert_allclose(res.llf, llf, rtol=1e-6)
    assert_allclose(res.params, params, rtol=1e-4)
    assert_allclose(res.bse[:2], bse, rtol=1e-3)


def test_zinb_start_params_poisson_data():
    # The moment estimate of alpha is negative for these Poisson counts, the
    # start for alpha has to be a valid value, so that the log-likelihood at
    # the start values is finite
    rng = np.random.default_rng(0)
    endog = rng.poisson(3, size=100)
    endog[rng.uniform(size=100) < 0.4] = 0
    mod = sm.ZeroInflatedNegativeBinomialP(endog, np.ones((endog.size, 1)))
    with pytest.warns(ConvergenceWarning):
        res = mod.fit(maxiter=0, disp=False)
    assert np.isfinite(res.llf)
    assert res.params[-1] > 0
