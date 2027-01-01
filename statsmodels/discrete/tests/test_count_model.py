from statsmodels.compat.platform import PLATFORM_LINUX32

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
from scipy import special, stats

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.discrete.truncated_model import (
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
from statsmodels.iolib.summary import Summary
from statsmodels.tools.numdiff import approx_fprime, approx_hess
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    LabelMatchingWarning,
    MissingDataError,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none

from .results.results_discrete import RandHIE
from .results.results_r import load_results_r
from .test_discrete import CheckModelMixin, _check_l1_r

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
        # trim_mode "auto" sets parameters to zero when the solver stops close to
        # but not at the optimum, which depends on the version of SciPy
        # the QC check of the SLSQP solution can fail, it depends on scipy
        with warns_or_none(ConvergenceWarning, match=QC_MATCH):
            res_reg = model.fit_regularized(
                alpha=alpha * 0.01, disp=False, maxiter=500, trim_mode="off"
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


@pytest.mark.parametrize("model_class", [
    sm.ZeroInflatedPoisson,
    sm.ZeroInflatedGeneralizedPoisson,
    sm.ZeroInflatedNegativeBinomialP,
])
@pytest.mark.parametrize("kind", ["1d", "list", "series", "frame"])
def test_exog_infl_array_like(model_class, kind):
    # exog_infl is array_like but a 1-dim array, a list or a Series raised
    # an AttributeError or IndexError in the constructor
    rng = np.random.default_rng(12345)
    nobs = 300
    x = rng.normal(size=nobs)
    z = rng.normal(size=nobs)
    exog = np.column_stack([np.ones(nobs), x])
    endog = rng.poisson(np.exp(0.5 + 0.3 * x)) * (rng.random(nobs) > 0.3)
    exog_infl = {
        "1d": z,
        "list": z.tolist(),
        "series": pd.Series(z, name="zz"),
        "frame": pd.DataFrame({"zz": z}),
    }[kind]

    model_ref = model_class(endog, exog, exog_infl=z[:, None])
    model = model_class(endog, exog, exog_infl=exog_infl)
    assert model.k_inflate == 1
    assert model.exog_infl.shape == (nobs, 1)
    assert model.k_extra == model_ref.k_extra
    params = np.array([-0.5, 0.5, 0.3, 0.4])[: len(model_ref.exog_names)]
    assert_allclose(model.loglike(params), model_ref.loglike(params), rtol=1e-12)
    assert_allclose(model.score(params), model_ref.score(params), rtol=1e-10)
    if kind in ("series", "frame"):
        assert model.exog_names[0] == "inflate_zz"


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
        assert_allclose(self.res1.bse, self.res2.bse, rtol=1e-5)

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
        # stops early, the parameters differ from the optimum too
        assert_allclose(res_ncg.bse, self.res2.bse, rtol=0.1)
        assert_(res_ncg.mle_retvals["converged"] is True)

        res_dog = model.fit(
            start_params=start_params,
            method="minimize",
            min_method="dogleg",
            maxiter=500,
            disp=False,
        )

        assert_allclose(res_dog.params, self.res2.params, atol=1e-3, rtol=3e-3)
        assert_allclose(res_dog.bse, self.res2.bse, rtol=5e-3)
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
        assert_allclose(res_bh.bse, self.res2.bse, rtol=5e-3)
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
        # use the same start_params, but avoid recomputing. The settings hold
        # the start_params of the optimizer, with log(alpha), as in the fits
        # of NegativeBinomial over log(alpha).
        start_params = self.res1.mle_settings["start_params"].copy()
        start_params[-1] = np.exp(start_params[-1])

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

        # mu_true of the DGP is the mean of the main NB component, without the
        # zero inflation. The tolerance allows for sampling error.
        mu_true = self.params_true[0]
        assert_allclose(pred_main_unique, mu_true[[0, -1]], rtol=0.05)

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


def _zi_simulated(nobs=400, seed=7721):
    # counts with an excess of zeros, two regressors and a regressor in the
    # inflation model. The values are not used as a reference, the tests below
    # evaluate the models at fixed parameters.
    rng = np.random.default_rng(seed)
    exog = sm.add_constant(rng.normal(size=(nobs, 2)))
    exog_infl = sm.add_constant(rng.normal(size=nobs))
    mu = np.exp(exog @ [0.5, 0.3, -0.2])
    prob_infl = 1 / (1 + np.exp(-exog_infl @ [-0.5, 0.6]))
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    endog[rng.uniform(size=nobs) < prob_infl] = 0
    return endog, exog, exog_infl


# (model class, p, extra parameters)
_ZI_MODELS = [
    pytest.param(sm.ZeroInflatedPoisson, None, id="ZIP"),
    pytest.param(sm.ZeroInflatedGeneralizedPoisson, 1, id="ZIGP-1"),
    pytest.param(sm.ZeroInflatedGeneralizedPoisson, 2, id="ZIGP-2"),
    pytest.param(sm.ZeroInflatedNegativeBinomialP, 1, id="ZINB-1"),
    pytest.param(sm.ZeroInflatedNegativeBinomialP, 2, id="ZINB-2"),
]


def _zi_model(model_class, p, inflation="logit", **kwds):
    endog, exog, exog_infl = _zi_simulated()
    if p is not None:
        kwds["p"] = p
    model = model_class(
        endog, exog, exog_infl=exog_infl, inflation=inflation, **kwds
    )
    # inflation, regression and dispersion parameters
    params = np.array([-0.4, 0.5, 0.4, 0.2, -0.1, 0.3])
    return model, params[: len(model.exog_names)]


def _zi_pmf(model, params, y_values, exog=None, exog_infl=None):
    # probability mass function from the distribution classes with the
    # parameters computed by hand
    exog = model.exog if exog is None else exog
    exog_infl = model.exog_infl if exog_infl is None else exog_infl
    k_infl = model.k_inflate
    zb = exog_infl @ params[:k_infl]
    if model.inflation == "logit":
        w = special.expit(zb)
    else:
        w = stats.norm.cdf(zb)
    mu = np.exp(exog @ params[k_infl : k_infl + exog.shape[1]])[:, None]
    w = w[:, None]
    y_values = np.asarray(y_values)
    if isinstance(model, sm.ZeroInflatedPoisson):
        return sm.distributions.zipoisson.pmf(y_values, mu, w)
    alpha = params[-1]
    if isinstance(model, sm.ZeroInflatedGeneralizedPoisson):
        p = model.model_main.parameterization + 1
        return sm.distributions.zigenpoisson.pmf(y_values, mu, alpha, p, w)
    p = model.model_main.parameterization
    return sm.distributions.zinegbin.pmf(y_values, mu, alpha, p, w)


@pytest.mark.parametrize("inflation", ["logit", "probit"])
@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_loglike_score_hessian(model_class, p, inflation):
    # loglikeobs against the pmf of the distribution, score and hessian
    # against numerical derivatives
    model, params = _zi_model(model_class, p, inflation=inflation)
    llobs = model.loglikeobs(params)
    pmf = _zi_pmf(model, params, model.endog[:, None])
    assert_allclose(llobs, np.log(pmf[:, 0]), rtol=1e-10)
    assert_allclose(model.loglike(params), llobs.sum(), rtol=1e-12)

    score_obs = model.score_obs(params)
    assert score_obs.shape == (len(model.endog), len(params))
    score_obs_num = approx_fprime(params, model.loglikeobs, centered=True)
    # score_obs of the probit model uses forward differences, which have an
    # error of the order of 1e-6
    atol = 1e-5 if inflation == "probit" else 1e-6
    assert_allclose(score_obs, score_obs_num, rtol=1e-5, atol=atol)
    assert_allclose(model.score(params), score_obs.sum(0), rtol=1e-12)

    hess = model.hessian(params)
    hess_num = approx_hess(params, model.loglike)
    assert_allclose(hess, hess.T, rtol=1e-10, atol=1e-8)
    assert_allclose(hess, hess_num, rtol=1e-4, atol=1e-5 * np.abs(hess_num).max())


@pytest.mark.parametrize("inflation", ["logit", "probit"])
@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_predict_definitions(model_class, p, inflation):
    # each option of predict against its definition computed from the pmf
    model, params = _zi_model(model_class, p, inflation=inflation)
    k_infl = model.k_inflate
    n_ex = 7
    exog = model.exog[:n_ex]
    exog_infl = model.exog_infl[:n_ex]
    kwds = {"exog": exog, "exog_infl": exog_infl}

    support = np.arange(400)
    pmf = _zi_pmf(model, params, support, exog=exog, exog_infl=exog_infl)
    prob = model.predict(params, which="prob", y_values=support, **kwds)
    assert_allclose(prob, pmf, rtol=1e-10, atol=1e-14)
    assert_allclose(prob.sum(1), 1, rtol=1e-8)

    mean = pmf @ support
    var = pmf @ support**2 - mean**2
    prob_zero = pmf[:, 0]
    assert_allclose(model.predict(params, which="mean", **kwds), mean, rtol=1e-8)
    assert_allclose(model.predict(params, which="var", **kwds), var, rtol=1e-6)
    assert_allclose(model.predict(params, which="prob-zero", **kwds), prob_zero)
    assert_allclose(
        model.predict(params, which="mean-nonzero", **kwds),
        mean / (1 - prob_zero),
        rtol=1e-8,
    )

    zb = exog_infl @ params[:k_infl]
    prob_infl = special.expit(zb) if inflation == "logit" else stats.norm.cdf(zb)
    assert_allclose(
        model.predict(params, which="prob-main", **kwds), 1 - prob_infl, rtol=1e-12
    )
    linpred = exog @ params[k_infl : k_infl + exog.shape[1]]
    assert_allclose(model.predict(params, which="linear", **kwds), linpred)
    assert_allclose(
        model.predict(params, which="mean-main", **kwds), np.exp(linpred), rtol=1e-12
    )
    assert_allclose(
        model.predict(params, **kwds), (1 - prob_infl) * np.exp(linpred), rtol=1e-12
    )

    # frozen distribution of the model
    distr = model.get_distribution(params, **kwds)
    assert_allclose(distr.mean(), mean, rtol=1e-8)
    assert_allclose(distr.pmf(np.arange(5)[:, None]).T, pmf[:, :5], rtol=1e-10)

    with pytest.raises(ValueError, match="which = foo is not available"):
        model.predict(params, which="foo", **kwds)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_predict_single_observation(model_class, p):
    # 1-dim exog and exog_infl of a single observation
    model, params = _zi_model(model_class, p)
    res = model.fit(
        start_params=params, method="bfgs", maxiter=1, disp=False,
        warn_convergence=False,
    )
    y_values = np.arange(6)
    for which in ["mean", "prob-zero", "prob"]:
        expected = model.predict(
            res.params,
            exog=model.exog[3:4],
            exog_infl=model.exog_infl[3:4],
            which=which,
            y_values=y_values,
        )
        pred = res.predict(
            exog=model.exog[3],
            exog_infl=model.exog_infl[3],
            which=which,
            y_values=y_values,
        )
        assert_allclose(pred, expected, rtol=1e-12)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_predict_1d_exog_infl(model_class, p):
    # exog_infl with a single column can be 1-dim
    endog, exog, exog_infl = _zi_simulated()
    kwds = {} if p is None else {"p": p}
    model = model_class(endog, exog, exog_infl=exog_infl[:, 1:], **kwds)
    assert model.k_inflate == 1
    params = np.array([-0.4, 0.4, 0.2, -0.1, 0.3])[: len(model.exog_names)]
    expected = model.predict(
        params, exog=exog[:5], exog_infl=exog_infl[:5, 1:], which="mean"
    )
    pred = model.predict(params, exog=exog[:5], exog_infl=exog_infl[:5, 1], which="mean")
    assert_allclose(pred, expected, rtol=1e-12)


@pytest.mark.parametrize("which", ["mean", "var", "prob-zero"])
def test_zi_get_prediction_row_labels_transform(which):
    # get_prediction ignored row_labels and transform, and transform=False
    # raised with a formula
    rng = np.random.default_rng(12267)
    data = pd.DataFrame({"a": rng.integers(1, 6, 300).astype(float)})
    mu = np.exp(0.3 * np.log(data["a"]))
    data["y"] = rng.poisson(mu) * (rng.random(300) > 0.3)
    mod = sm.ZeroInflatedPoisson.from_formula("y ~ np.log(a)", data)
    res = mod.fit(disp=0, maxiter=200)
    new = data.iloc[:3]
    expected = res.get_prediction(new, which=which).summary_frame()

    # the standard errors use numerical derivatives, which amplify rounding
    rtol = 1e-6
    labels = ["r1", "r2", "r3"]
    frame = res.get_prediction(new, which=which, row_labels=labels).summary_frame()
    assert frame.index.tolist() == labels
    assert_allclose(frame, expected, rtol=rtol)

    design = np.column_stack([np.ones(3), np.log(new["a"])])
    pred = res.get_prediction(design, which=which, transform=False)
    assert_allclose(pred.summary_frame(), expected, rtol=rtol)
    assert_allclose(
        pred.predicted, res.predict(design, which=which, transform=False), rtol=1e-13
    )

    # the average is not labeled
    expected = res.get_prediction(new, which=which, average=True).summary_frame()
    pred = res.get_prediction(new, which=which, average=True, row_labels=labels)
    assert_allclose(pred.summary_frame(), expected, rtol=rtol)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_predict_error_keeps_model(model_class, p):
    # predict replaced the data of the main model to compute P(y=0). If that
    # raised, the main model kept the new data, and a later fit raised.
    model, params = _zi_model(model_class, p)
    expected = model.loglikeobs(params), model.score(params), model.predict(params)
    with pytest.raises((ValueError, IndexError)):
        # an offset of the wrong length
        model.predict(
            params,
            exog=model.exog[:3],
            exog_infl=model.exog_infl[:3],
            offset=np.zeros(5),
        )
    assert_equal(model.model_main.exog, model.exog)
    assert_equal(model.model_main.endog, model.endog)
    result = model.loglikeobs(params), model.score(params), model.predict(params)
    for res, exp in zip(result, expected, strict=True):
        assert_allclose(res, exp, rtol=1e-13)


def test_zi_predict_exog_without_exog_infl():
    # exog_infl has to be provided with exog unless the inflation model only
    # has a constant
    model, params = _zi_model(sm.ZeroInflatedPoisson, None)
    _, exog, _ = _zi_simulated()
    with pytest.raises(ValueError):
        model.predict(params, exog=exog[:5])
    # The exog_infl of the model was used. With one row or as many rows as the
    # model, the predictions had a wrong shape or wrong values.
    res = model.fit(start_params=params, disp=0)
    msg = "exog_infl is required"
    for exog_new in [exog[:1], exog[0], exog[::-1]]:
        with pytest.raises(ValueError, match=msg):
            model.predict(res.params, exog=exog_new)
        with pytest.raises(ValueError, match=msg):
            res.predict(exog=exog_new, which="prob-zero")
        with pytest.raises(ValueError, match=msg):
            res.get_prediction(exog=exog_new)

    # the inflation model only has a constant
    endog, exog, _ = _zi_simulated()
    model = sm.ZeroInflatedPoisson(endog, exog)
    res = model.fit(disp=0)
    pred = res.predict(exog=exog[:3])
    expected = res.predict(exog=exog[:3], exog_infl=np.ones((3, 1)))
    assert_allclose(pred, expected, rtol=1e-13)
    assert_allclose(pred, res.predict()[:3], rtol=1e-13)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_predict_exog_of_model_without_exog_infl_deprecated(model_class, p):
    model, params = _zi_model(model_class, p)
    msg = "without exog_infl, for a model with an exog_infl, is deprecated"
    for which in ["mean", "prob-zero", "linear"]:
        expected = model.predict(params, which=which)
        with pytest.warns(FutureWarning, match=msg):
            pred = model.predict(params, exog=model.exog.copy(), which=which)
        assert_allclose(pred, expected, rtol=1e-13)


@pytest.mark.parametrize("which", ["linear", "mean-main"])
def test_zi_predict_main_only_without_exog_infl_deprecated(which):
    # these do not use exog_infl, so any exog gives the right values
    model, params = _zi_model(sm.ZeroInflatedPoisson, None)
    exog = model.exog[:5]
    expected = model.predict(
        params, exog=exog, exog_infl=model.exog_infl[:5], which=which
    )
    with pytest.warns(FutureWarning, match="without exog_infl"):
        pred = model.predict(params, exog=exog, which=which)
    assert_allclose(pred, expected, rtol=1e-13)


def test_zi_predict_constant_exog_infl():
    # a constant that was given as exog_infl does not have to be repeated
    endog, exog, _ = _zi_simulated()
    model = sm.ZeroInflatedPoisson(endog, exog, exog_infl=np.ones((len(endog), 1)))
    res = model.fit(disp=0)
    for exog_new in [exog, exog[:3], exog[:1]]:
        pred = res.predict(exog=exog_new)
        expected = res.predict(exog=exog_new, exog_infl=np.ones((len(exog_new), 1)))
        assert_allclose(pred, expected, rtol=1e-13)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_vanishing_inflation(model_class, p):
    # with an inflation probability that goes to zero the model is the model
    # of the counts
    endog, exog, exog_infl = _zi_simulated()
    kwds = {} if p is None else {"p": p}
    model = model_class(endog, exog, exog_infl=exog_infl, **kwds)
    base_class = {
        sm.ZeroInflatedPoisson: sm.Poisson,
        sm.ZeroInflatedGeneralizedPoisson: sm.GeneralizedPoisson,
        sm.ZeroInflatedNegativeBinomialP: sm.NegativeBinomialP,
    }[model_class]
    base = base_class(endog, exog, **kwds)
    params_base = np.array([0.5, 0.3, -0.2, 0.3])[: len(base.exog_names)]
    # logit(w) = -60 + 0 * z, the probability is clipped at the float epsilon
    params = np.r_[-60, 0, params_base]
    assert_allclose(model.loglike(params), base.loglike(params_base), rtol=1e-10)
    assert_allclose(
        model.loglikeobs(params), base.loglikeobs(params_base), rtol=1e-10, atol=1e-12
    )
    assert_allclose(
        model.score(params)[2:], base.score(params_base), rtol=1e-6, atol=1e-6
    )
    assert_allclose(model.predict(params), base.predict(params_base), rtol=1e-10)
    assert_allclose(
        model.predict(params, which="var"),
        base.predict(params_base, which="var"),
        rtol=1e-10,
    )
    support = np.arange(20)
    assert_allclose(
        model.predict(params, which="prob", y_values=support),
        base.predict(params_base, which="prob", y_values=support),
        rtol=1e-8,
        atol=1e-12,
    )
    assert_allclose(
        model.predict(params, which="prob-zero"),
        base.predict(params_base, which="prob", y_values=[0])[:, 0],
        rtol=1e-8,
    )


def test_zi_init_errors():
    endog, exog, exog_infl = _zi_simulated()
    with pytest.raises(ValueError, match="inflation == cloglog"):
        sm.ZeroInflatedPoisson(endog, exog, exog_infl=exog_infl, inflation="cloglog")
    with pytest.raises(ValueError, match="different number of observation"):
        sm.ZeroInflatedPoisson(endog, exog, exog_infl=exog_infl[:-1])


def test_zi_fit_callback_and_cov_kwds():
    endog, exog, exog_infl = _zi_simulated(nobs=300)
    model = sm.ZeroInflatedPoisson(endog, exog, exog_infl=exog_infl)
    params_iter = []
    res0 = model.fit(method="newton", maxiter=100, disp=False)
    res = model.fit(
        method="newton",
        maxiter=100,
        disp=False,
        callback=lambda x: params_iter.append(np.asarray(x)),
    )
    assert_allclose(res.params, res0.params, rtol=1e-12)
    # newton calls the callback after each iteration, the last one is the
    # solution
    assert len(params_iter) >= 2
    assert_allclose(params_iter[-1], res.params, rtol=1e-8)

    # cluster robust covariance, sandwich of the nonrobust covariance and the
    # score of the groups
    groups = np.repeat(np.arange(30), 10)
    n_groups, nobs, k_params = 30, len(endog), len(res0.params)
    cov_kwds = {"groups": groups, "use_correction": False}
    res_cl = model.fit(
        method="newton",
        maxiter=100,
        disp=False,
        cov_type="cluster",
        cov_kwds=cov_kwds,
    )
    score_obs = model.score_obs(res0.params)
    score_g = np.array([score_obs[groups == g].sum(0) for g in range(n_groups)])
    bread = res0.cov_params()
    cov_cl = bread @ (score_g.T @ score_g) @ bread
    assert_allclose(res_cl.bse, np.sqrt(np.diag(cov_cl)), rtol=1e-6)
    assert_allclose(res_cl.params, res0.params, rtol=1e-12)

    res_cl2 = model.fit(
        method="newton",
        maxiter=100,
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": groups},
    )
    # default small sample correction
    corr = n_groups / (n_groups - 1) * (nobs - 1) / (nobs - k_params)
    assert_allclose(res_cl2.bse, np.sqrt(np.diag(cov_cl) * corr), rtol=1e-6)


@pytest.mark.parametrize(
    "p, alpha, invertible",
    [(1, 0.05, True), (2, 0.05, True), (1, 10.0, False), (2, 2.0, False)],
)
def test_zinb_log_alpha_cov_params_at_start(p, alpha, invertible):
    # The fit optimizes over log(alpha). With maxiter=0 the results are at
    # start_params, and the covariance is from the Hessian with respect to
    # alpha. At alpha=0.05 it is negative definite, but the Hessian with
    # respect to log(alpha) is not; at the larger alpha it is the reverse.
    model, start = _zi_model(sm.ZeroInflatedNegativeBinomialP, p)
    start[-1] = alpha
    hessian = model.hessian(start)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit(start_params=start, method="bfgs", maxiter=0, disp=False)
    categories = {w.category for w in caught}
    assert_allclose(res.params, start, rtol=1e-14)
    if invertible:
        assert len(caught) == 1
        assert categories == {ConvergenceWarning}
        assert_allclose(res.cov_params(), np.linalg.inv(-hessian), rtol=1e-9)
    else:
        assert len(caught) == 2
        assert categories == {ConvergenceWarning, HessianInversionWarning}
        assert np.all(np.isnan(res.bse))


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
@pytest.mark.parametrize("penalty", [0.1, 5])
def test_zi_fit_regularized_scalar_alpha_weights(model_class, p, penalty):
    # The dispersion was penalized, unlike in the other count models
    endog, exog, exog_infl = _zi_simulated()
    kwds = {} if p is None else {"p": p}
    model = model_class(endog, exog, exog_infl=exog_infl, **kwds)
    weights = np.full(len(model.exog_names), float(penalty))
    if p is not None:
        weights[-1] = 0
    fit_kwds = {"disp": False, "maxiter": 500, "trim_mode": "off"}
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res = model.fit_regularized(alpha=penalty, **fit_kwds)
        expected = model.fit_regularized(alpha=weights, **fit_kwds)
    assert_allclose(res.params, expected.params, rtol=1e-8, atol=1e-10)
    # The first order condition holds at the estimate: the score is the
    # penalty times the sign of the parameter, and 0 for the dispersion
    free = np.abs(res.params) > 1e-3
    score = model.score(res.params)
    assert_allclose(score[free], (weights * np.sign(res.params))[free], atol=0.05)
    if p is not None:
        assert free[-1]


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
def test_zi_fit_regularized_start_weights(model_class, p, monkeypatch):
    # The fit of the main model for the start_params used the weights of the
    # first parameters, which are those of the inflation model
    endog, exog, exog_infl = _zi_simulated()
    kwds = {} if p is None else {"p": p}
    model = model_class(endog, exog, exog_infl=exog_infl, **kwds)
    used = []
    fit_regularized = model.model_main.fit_regularized

    def record(*args, **kwargs):
        used.append(kwargs["alpha"])
        return fit_regularized(*args, **kwargs)

    monkeypatch.setattr(model.model_main, "fit_regularized", record)
    weights = np.arange(1.0, len(model.exog_names) + 1) / 10
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        model.fit_regularized(alpha=weights, disp=False, maxiter=500)
        model.fit_regularized(alpha=0.5, disp=False, maxiter=500)
    assert_allclose(used[0], weights[2:])
    expected = np.full(len(weights) - 2, 0.5)
    if p is not None:
        expected[-1] = 0
    assert_allclose(used[1], expected)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS[:2])
def test_zi_fit_regularized_scalar_alpha(model_class, p):
    # a scalar alpha is the same weight on every parameter but the dispersion
    endog, exog, exog_infl = _zi_simulated(nobs=300)
    kwds = {} if p is None else {"p": p}
    model = model_class(endog, exog, exog_infl=exog_infl, **kwds)
    weights = 0.1 * np.ones(len(model.exog_names))
    if p is not None:
        weights[-1] = 0
    res_mle = model.fit(method="bfgs", maxiter=500, disp=False)

    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_scalar = model.fit_regularized(alpha=0.1, disp=False, maxiter=500)
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_array = model.fit_regularized(alpha=weights, disp=False, maxiter=500)
    assert_allclose(res_scalar.params, res_array.params, rtol=1e-8, atol=1e-10)
    # a small penalty is close to the unpenalized estimate (interior optimum)
    assert_allclose(res_scalar.params, res_mle.params, rtol=0.05, atol=0.03)

    # user provided start_params skip the fit of the main model. Trimming is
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
    assert_allclose(res_start.params, res_scalar.params, rtol=0.05, atol=0.03)


class TestZeroInflatedNegativeBinomialPReference:
    # Reference values computed with pscl::zeroinfl in R on every 5th
    # observation of randhie, with the count model
    #     mdvis ~ idp + lpi + fmde + offset(hlthf) | lncoins + physlm
    # and dist="negbin", link="logit". The R theta is the inverse of alpha
    # of the NB2 model. The parameter vector is ordered as
    # (inflation, count, alpha).
    # The inflation model is weakly identified (large standard errors), the
    # model is evaluated at the R estimates and not fit.
    rows = [0, 399, 1499, 2999]
    params = np.r_[
        [-19.7392688850550, 3.9175446300180, -2.0472264796225],
        [1.0814080495941, -0.2035216660938, 0.0393758025404, -0.0570181775482],
        [1 / 0.743781038068],
    ]
    llf = -8818.65662551
    # type="response", "zero" (probability of inflation), "count" (mean of
    # the count model) and "prob" for 0, 1, 2 and 3
    mean = [2.65304402463, 3.01161781358, 2.16914584185, 6.33636187948]
    prob_infl = [1.59851915052e-01, 2.67512724975e-09, 2.67512724975e-09, 0.134909272925]
    mean_main = [3.15782904486, 3.01161782164, 2.16914584765, 7.32450560522]
    prob = np.array(
        [
            [0.404748749191, 0.1474256404680, 0.1040350615258, 0.0770109842620],
            [0.299892095671, 0.1788767542414, 0.1250718718030, 0.0917342751272],
            [0.362262822713, 0.2006448585835, 0.1302714240495, 0.0887230629010],
            [0.281801295510, 0.0991837009722, 0.0785053513188, 0.0651815154975],
        ]
    )
    se = np.r_[
        [10.02459932950657, 2.18744056741198, 1.77312015525802],
        [0.04223660247472, 0.04910928671272, 0.00945197831185, 0.00727850638560],
    ]

    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        exog = np.asarray(data.exog)[::5]
        endog = np.asarray(data.endog)[::5]
        # columns of randhie: lncoins, idp, lpi, fmde, physlm, ..., hlthf
        exog_infl = sm.add_constant(exog[:, [0, 4]], prepend=True)
        main = sm.add_constant(exog[:, [1, 2, 3]], prepend=True)
        cls.exog_main = main
        cls.exog_infl = exog_infl
        cls.model = sm.ZeroInflatedNegativeBinomialP(
            endog, main, exog_infl=exog_infl, offset=exog[:, 7], p=2
        )

    def test_loglike_bse(self):
        model = self.model
        assert_allclose(model.loglike(self.params), self.llf, rtol=1e-9)
        # bse from a numerical hessian in R and statsmodels
        bse = np.sqrt(np.diag(np.linalg.inv(-model.hessian(self.params))))
        assert_allclose(bse[:-1], self.se, rtol=2e-3)

    def test_predict(self):
        model = self.model
        params = self.params
        rows = self.rows
        kwds = {
            "exog": self.exog_main[rows],
            "exog_infl": self.exog_infl[rows],
            "offset": model.offset[rows],
        }
        assert_allclose(model.predict(params, **kwds), self.mean, rtol=1e-7)
        assert_allclose(
            model.predict(params, which="mean-main", **kwds), self.mean_main, rtol=1e-7
        )
        # the probability of the inflation model, 1 - prob-main
        prob_main = model.predict(params, which="prob-main", **kwds)
        assert_allclose(1 - prob_main, self.prob_infl, rtol=1e-6, atol=1e-8)
        prob = model.predict(params, which="prob", y_values=np.arange(4), **kwds)
        assert_allclose(prob, self.prob, rtol=1e-7)
        # defaults from the model if exog is None
        mean = model.predict(params)
        assert_allclose(mean[rows], self.mean, rtol=1e-7)

    def test_fit_from_reference(self):
        # the estimate has to stay at the optimum if start_params are the
        # estimates of the other program, the objective is flat in the
        # inflation parameters
        res = self.model.fit(
            start_params=self.params, method="bfgs", maxiter=500, disp=False
        )
        assert_allclose(res.llf, self.llf, rtol=1e-8)
        assert_allclose(res.params[3:], self.params[3:], rtol=2e-3, atol=2e-3)


class TestZeroInflatedPoissonProbitReference:
    # Reference values computed with pscl::zeroinfl in R on every 5th
    # observation of randhie, mdvis ~ idp + lpi + fmde | lncoins with
    # dist="poisson", link="probit". Parameters ordered as inflation and count.
    rows = [0, 399, 1499, 2999]
    params = np.array(
        [
            -0.65392176133468,
            0.05545187298295,
            1.47011290375432,
            -0.07907313902598,
            0.00956388298945,
            -0.02900956840874,
        ]
    )
    se = np.array(
        [
            0.02976040974543,
            0.01085881790846,
            0.01913615281262,
            0.02403622399981,
            0.00422442423463,
            0.00321382905341,
        ]
    )
    llf = -11343.9561277
    mean = [2.81090406175, 3.15533437011, 2.67017015935, 2.58682793062]
    prob = np.array(
        [
            [0.354254343681, 0.0383882267688, 0.0824101297097, 0.117942922443],
            [0.267245428458, 0.0452631776059, 0.0960565175712, 0.135899349183],
            [0.277062481405, 0.0735638499482, 0.1321112489021, 0.158169917233],
            [0.356965376525, 0.0500584295857, 0.0987401710631, 0.129843218046],
        ]
    )

    @classmethod
    def setup_class(cls):
        data = sm.datasets.randhie.load()
        exog = np.asarray(data.exog)[::5]
        endog = np.asarray(data.endog)[::5]
        exog_infl = sm.add_constant(exog[:, 0], prepend=True)
        main = sm.add_constant(exog[:, [1, 2, 3]], prepend=True)
        cls.exog_main = main
        cls.exog_infl = exog_infl
        cls.model = sm.ZeroInflatedPoisson(
            endog, main, exog_infl=exog_infl, inflation="probit"
        )

    def test_fit(self):
        res = self.model.fit(method="newton", maxiter=200, disp=False)
        assert_allclose(res.llf, self.llf, rtol=1e-9)
        assert_allclose(res.params, self.params, rtol=1e-5)
        assert_allclose(res.bse, self.se, rtol=1e-3)

    def test_predict(self):
        model = self.model
        kwds = {
            "exog": self.exog_main[self.rows],
            "exog_infl": self.exog_infl[self.rows],
        }
        assert_allclose(model.predict(self.params, **kwds), self.mean, rtol=1e-8)
        prob = model.predict(self.params, which="prob", y_values=np.arange(4), **kwds)
        assert_allclose(prob, self.prob, rtol=1e-8)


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


def _term_test_data(seed=8, n=400):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"x": rng.normal(size=n), "g": rng.choice(list("abc"), n)}
    )
    mu = np.exp(0.5 + 0.3 * df.x + 0.8 * (df.g == "b") + 1.5 * (df.g == "c"))
    df["cnt"] = rng.poisson(mu) * (rng.random(n) > 0.3)
    return df


def _check_term_tests_use_formula_params(res):
    # Reference values from the named params and their covariance, not from
    # the positions of the formula's columns.
    params = res.params
    cov = res.cov_params()

    def chi2(names):
        b = params[names].to_numpy()
        return b @ np.linalg.solve(cov.loc[names, names].to_numpy(), b)

    wt = res.wald_test_terms(skip_single=False).summary_frame()
    levels = ["C(g)[T.b]", "C(g)[T.c]"]
    assert_allclose(wt.loc["C(g)", "chi2"], chi2(levels), rtol=1e-8)
    assert_allclose(wt.loc["x", "chi2"], chi2(["x"]), rtol=1e-8)
    icept = "Intercept"
    assert_allclose(wt.loc[icept, "chi2"], chi2(["Intercept"]), rtol=1e-8)
    by_name = res.wald_test("C(g)[T.b] = 0, C(g)[T.c] = 0", scalar=True)
    assert_allclose(wt.loc["C(g)", "chi2"], by_name.statistic, rtol=1e-8)

    pw = res.t_test_pairwise("C(g)", method="hs").result_frame
    b = params["C(g)[T.b]"]
    c = params["C(g)[T.c]"]
    assert_allclose(pw["coef"], [b, c, c - b], rtol=1e-8)
    var_b = cov.loc["C(g)[T.b]", "C(g)[T.b]"]
    var_c = cov.loc["C(g)[T.c]", "C(g)[T.c]"]
    var_cb = var_b + var_c - 2 * cov.loc["C(g)[T.b]", "C(g)[T.c]"]
    assert_allclose(
        pw["std err"], np.sqrt([var_b, var_c, var_cb]), rtol=1e-8
    )


@pytest.mark.parametrize("with_exog_infl", [False, True])
def test_zi_formula_term_tests_use_count_params(with_exog_infl):
    # The parameters start with the inflation parameters, the term slices of
    # the formula start at the first column of the count model's exog.
    df = _term_test_data()
    kwds = {}
    if with_exog_infl:
        kwds["exog_infl"] = np.column_stack([np.ones(len(df)), df.x])
    mod = sm.ZeroInflatedPoisson.from_formula("cnt ~ x + C(g)", df, **kwds)
    res = mod.fit(disp=0, maxiter=500)
    assert res.params.index[0].startswith("inflate_")
    _check_term_tests_use_formula_params(res)


_COUNT_MODELS = [
    pytest.param(sm.Poisson, id="Poisson"),
    pytest.param(sm.NegativeBinomial, id="NB"),
    pytest.param(sm.NegativeBinomialP, id="NBP"),
    pytest.param(sm.GeneralizedPoisson, id="GenPoisson"),
    pytest.param(sm.ZeroInflatedPoisson, id="ZIP"),
    pytest.param(sm.ZeroInflatedNegativeBinomialP, id="ZINBP"),
    pytest.param(sm.ZeroInflatedGeneralizedPoisson, id="ZIGP"),
    pytest.param(TruncatedLFPoisson, id="TruncPoisson"),
    pytest.param(TruncatedLFNegativeBinomialP, id="TruncNB"),
]


def _count_data(model_class):
    rng = np.random.default_rng(20261224)
    nobs = 300
    exog = sm.add_constant(rng.standard_normal(nobs))
    offset = rng.uniform(0, 0.5, nobs)
    mu = np.exp(exog @ [0.8, 0.3] + offset)
    endog = rng.poisson(mu * rng.gamma(4, 1 / 4, nobs))
    if model_class in (TruncatedLFPoisson, TruncatedLFNegativeBinomialP):
        endog = np.maximum(endog, 1)
    else:
        endog[rng.uniform(size=nobs) < 0.2] = 0
    return endog, exog, offset


def _column(values, kind):
    if kind == "array":
        return values[:, None]
    return pd.DataFrame({"value": values})


@pytest.mark.parametrize("kind", ["array", "frame"])
@pytest.mark.parametrize("name", ["offset", "exposure"])
@pytest.mark.parametrize("model_class", _COUNT_MODELS)
def test_offset_exposure_one_column(model_class, name, kind):
    # One column is used as the 1d array. It raised a broadcasting error.
    endog, exog, offset = _count_data(model_class)
    value = offset if name == "offset" else np.exp(offset)

    mod = model_class(endog, exog, **{name: _column(value, kind)})
    assert getattr(mod, name).shape == endog.shape
    ref = model_class(endog, exog, **{name: value})
    params = np.full(len(ref.exog_names), 0.1)
    assert_allclose(mod.loglike(params), ref.loglike(params), rtol=1e-13)
    assert_allclose(mod.score(params), ref.score(params), rtol=1e-13)


@pytest.mark.parametrize("name", ["offset", "exposure"])
@pytest.mark.parametrize(
    "model_class, family",
    [
        (sm.Poisson, sm.families.Poisson()),
        (sm.NegativeBinomial, sm.families.NegativeBinomial),
    ],
    ids=["Poisson", "NB"],
)
def test_offset_exposure_one_column_fit_vs_glm(model_class, family, name):
    # The fit with a one-column offset has the mean parameters of GLM
    endog, exog, offset = _count_data(model_class)
    value = offset if name == "offset" else np.exp(offset)
    res = model_class(endog, exog, **{name: value[:, None]}).fit(
        method="newton", disp=0
    )
    if model_class is sm.NegativeBinomial:
        family = family(alpha=res.params[-1])
    res_glm = sm.GLM(endog, exog, family=family, offset=offset).fit()
    assert_allclose(res.params[:2], res_glm.params, rtol=1e-6)


@pytest.mark.parametrize("kind", ["array", "frame"])
@pytest.mark.parametrize("name", ["offset", "exposure"])
@pytest.mark.parametrize("model_class", _COUNT_MODELS)
def test_predict_offset_exposure_one_column(model_class, name, kind):
    # Prediction with one column returned an nobs by nobs array
    endog, exog, offset = _count_data(model_class)
    value = offset if name == "offset" else np.exp(offset)
    mod = model_class(endog, exog)
    k_infl = getattr(mod, "k_inflate", 0)
    params = np.zeros(len(mod.exog_names))
    params[k_infl : k_infl + 2] = [0.8, 0.3]
    if len(params) > k_infl + 2:
        params[k_infl + 2 :] = 0.1
    linpred = exog @ [0.8, 0.3] + offset

    kwds = {name: _column(value, kind), "which": "linear"}
    pred = mod.predict(params, exog=exog, **kwds)
    assert_allclose(pred, linpred, rtol=1e-13)


@pytest.mark.parametrize("name", ["offset", "exposure"])
def test_offset_exposure_two_columns_raises(name):
    endog, exog, offset = _count_data(sm.Poisson)
    value = np.exp(offset)
    with pytest.raises(ValueError, match=f"{name} is required to have ndim 1"):
        sm.Poisson(endog, exog, **{name: np.column_stack([value, value])})


def test_offset_one_column_missing_drop():
    endog, exog, offset = _count_data(sm.Poisson)
    frame = pd.DataFrame({"offset": offset})
    frame.iloc[[3, 50], 0] = np.nan
    res = sm.Poisson(endog, exog, offset=frame, missing="drop").fit(disp=0)
    keep = frame["offset"].notna().to_numpy()
    res_glm = sm.GLM(
        endog[keep], exog[keep], family=sm.families.Poisson(), offset=offset[keep]
    ).fit()
    assert_allclose(res.params, res_glm.params, rtol=1e-6)
    assert_allclose(res.predict(), res_glm.predict(), rtol=1e-6)


@pytest.mark.parametrize(
    "model",
    [
        sm.ZeroInflatedPoisson,
        sm.ZeroInflatedGeneralizedPoisson,
        sm.ZeroInflatedNegativeBinomialP,
    ],
)
@pytest.mark.parametrize("use_exog", [False, True])
def test_predict_does_not_change_model(model, use_exog):
    # predict replaced the data of model_main during the call, so that calls in
    # several threads could use the data of each other
    rng = np.random.default_rng(20261225)
    nobs = 50
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.poisson(1.5, size=nobs) * rng.integers(0, 2, size=nobs)
    offset = rng.uniform(size=nobs)
    exposure = rng.uniform(1, 2, size=nobs)
    mod = model(endog, exog, exog_infl=exog, offset=offset, exposure=exposure)
    params = np.array([-0.5, 0.2, 0.3, 0.1] + [0.4] * (model is not sm.ZeroInflatedPoisson))

    main = type(mod.model_main)

    class ReadOnly(main):
        def __setattr__(self, name, value):
            raise AssertionError(f"predict set model_main.{name}")

    mod.model_main.__class__ = ReadOnly
    kwds = {}
    if use_exog:
        kwds = {
            "exog": exog[:5],
            "exog_infl": exog[:5],
            "offset": offset[:5],
            "exposure": exposure[:5],
        }
    prob = mod.predict(params, which="prob", y_values=np.arange(3)[None], **kwds)
    prob_zero = mod.predict(params, which="prob-zero", **kwds)
    assert_allclose(prob_zero, prob[:, 0], rtol=1e-12)
    mean = mod.predict(params, which="mean", **kwds)
    mean_nonzero = mod.predict(params, which="mean-nonzero", **kwds)
    assert_allclose(mean_nonzero, mean / (1 - prob_zero), rtol=1e-12)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
@pytest.mark.parametrize("which", ["prob-zero", "mean-nonzero"])
def test_zi_predict_one_dim_row(model_class, p, which):
    # a 1d exog is one observation, there was a value for each column of exog
    model, params = _zi_model(model_class, p)
    row = model.predict(
        params, exog=model.exog[0], exog_infl=model.exog_infl[0], which=which
    )
    expected = model.predict(
        params, exog=model.exog[:1], exog_infl=model.exog_infl[:1], which=which
    )
    assert row.shape == (1,)
    assert_allclose(row, expected, rtol=1e-12)


def _zi_missing_data():
    rng = np.random.default_rng(8675309)
    nobs = 300
    data = pd.DataFrame(
        {
            "x": rng.standard_normal(nobs),
            "z": rng.standard_normal(nobs),
            "time": rng.uniform(0.5, 4, nobs),
        },
        index=[f"row{i}" for i in range(nobs)],
    )
    mean = data["time"] * np.exp(0.5 + 0.3 * data["x"])
    inflated = rng.uniform(size=nobs) < 1 / (1 + np.exp(1 - data["z"]))
    data["y"] = np.where(inflated, 0, rng.poisson(mean)).astype(float)
    data["const"] = 1.0
    data["off"] = np.log(data["time"])
    # a different row with a missing value for each variable
    for i, name in enumerate(["y", "x", "z", "time", "off"]):
        data.iloc[10 * i + 3, data.columns.get_loc(name)] = np.nan
    return data


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
@pytest.mark.parametrize("extra", [None, "offset", "exposure"])
@pytest.mark.parametrize("use_exog_infl", [True, False])
@pytest.mark.parametrize("kind", ["formula", "pandas", "numpy"])
def test_zi_missing_drop(model_class, p, extra, use_exog_infl, kind):
    data = _zi_missing_data()
    names = ["y", "x"] + ["z"] * use_exog_infl
    names += {None: [], "offset": ["off"], "exposure": ["time"]}[extra]
    complete = data[data[names].notna().all(axis=1)]
    assert len(complete) == len(data) - len(names)

    def create(data, kind):
        kwds = {} if p is None else {"p": p}
        if extra is not None:
            kwds[extra] = data[names[-1]]
        if use_exog_infl:
            kwds["exog_infl"] = data[["const", "z"]]
        if kind == "formula":
            return model_class.from_formula("y ~ x", data, **kwds)
        endog, exog = data["y"], data[["const", "x"]]
        if kind == "numpy":
            endog, exog = endog.to_numpy(), exog.to_numpy()
            kwds = {k: v if k == "p" else v.to_numpy() for k, v in kwds.items()}
        return model_class(endog, exog, missing="drop", **kwds)

    with warnings.catch_warnings():
        # exog_infl is not an unknown keyword argument
        warnings.simplefilter("error", ValueWarning)
        model = create(data, kind)
    expected = create(complete, kind)
    assert model.exog_names == expected.exog_names
    assert_equal(model.exog_infl, expected.exog_infl)
    assert len(model.endog) == len(complete)
    assert sorted(model._init_keys) == sorted(set(model._init_keys))

    params = np.full(len(model.exog_names), 0.2)
    assert_allclose(model.loglikeobs(params), expected.loglikeobs(params), rtol=1e-12)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-10)
    assert_allclose(model.predict(params), expected.predict(params), rtol=1e-12)


def test_zi_missing_drop_fit():
    data = _zi_missing_data()
    complete = data.dropna(subset=["y", "x", "z", "time"])
    res, expected = (
        sm.ZeroInflatedPoisson.from_formula(
            "y ~ x", df, exog_infl=df[["const", "z"]], exposure=df["time"]
        ).fit(disp=0)
        for df in (data, complete)
    )
    assert_allclose(res.params, expected.params, rtol=1e-6)
    assert_allclose(res.bse, expected.bse, rtol=1e-6)
    assert_allclose(res.llnull, expected.llnull, rtol=1e-8)
    assert list(res.params.index) == ["inflate_const", "inflate_z", "Intercept", "x"]
    assert res.fittedvalues.index.equals(complete.index)


def test_zi_missing_exog_infl_without_dropped_rows():
    # exog_infl can have only the rows that the formula keeps
    data = _zi_missing_data()
    complete = data.dropna(subset=["y", "x"])
    exog_infl = complete[["const", "time"]].fillna(1.0).to_numpy()
    model = sm.ZeroInflatedPoisson.from_formula("y ~ x", data, exog_infl=exog_infl)
    assert_equal(model.exog_infl, exog_infl)

    with pytest.raises(ValueError, match="different number of observations"):
        sm.ZeroInflatedPoisson.from_formula("y ~ x", data, exog_infl=exog_infl[:-1])


def test_zi_missing_raise():
    data = _zi_missing_data().dropna(subset=["y", "x"])
    with pytest.raises(MissingDataError, match="NaNs were encountered"):
        sm.ZeroInflatedPoisson(
            data["y"], data[["const", "x"]], exog_infl=data[["z"]], missing="raise"
        )


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
@pytest.mark.parametrize("dtype", [bool, np.int8, np.uint8, np.float32])
@pytest.mark.parametrize("use_pandas", [True, False])
def test_zi_missing_exog_infl_dtype(model_class, p, dtype, use_pandas):
    data = _zi_missing_data()
    # 0 and 1, which all dtypes hold exactly
    exog_infl = pd.DataFrame({"const": 1.0, "z": (data["z"] > 0).astype(float)})
    has_nan = dtype == np.float32
    if has_nan:
        exog_infl = exog_infl.where(data["z"].notna())
    kwds = {} if p is None else {"p": p}

    def create(exog_infl):
        if not use_pandas:
            exog_infl = exog_infl.to_numpy()
        return model_class(
            data["y"], data[["const", "x"]], exog_infl=exog_infl, missing="drop", **kwds
        )

    model = create(exog_infl.astype(dtype))
    expected = create(exog_infl)
    assert len(model.endog) == len(data) - 2 - has_nan
    assert model.exog_infl.dtype == np.float64
    assert_equal(model.exog_infl, expected.exog_infl)
    params = np.full(len(model.exog_names), 0.2)
    assert_allclose(model.loglikeobs(params), expected.loglikeobs(params), rtol=1e-12)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-12)


@pytest.mark.parametrize("model_class, p", _ZI_MODELS)
@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("formula", [False, True])
def test_zi_missing_exog_infl_labels(model_class, p, option, formula):
    # exog_infl has the labels of endog in another order, and its row with a
    # missing value is not one of those of endog and exog
    data = _zi_missing_data()
    exog_infl = data[["const", "z"]]
    reordered = exog_infl.iloc[::-1]
    kwds = {} if p is None else {"p": p}

    def create(exog_infl):
        if formula:
            return model_class.from_formula(
                "y ~ x", data, exog_infl=exog_infl, **kwds
            )
        return model_class(
            data["y"], data[["const", "x"]], exog_infl=exog_infl, missing="drop", **kwds
        )

    def by_hand(exog_infl):
        # pair the rows by position and keep the complete ones
        rows = np.column_stack([data[["y", "const", "x"]], exog_infl])
        rows = rows[~np.isnan(rows).any(axis=1)]
        return model_class(rows[:, 0], rows[:, 1:3], exog_infl=rows[:, 3:], **kwds)

    with option_context("future.match_labels", option):
        if option:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                model = create(reordered)
            expected = by_hand(exog_infl)
        else:
            with pytest.warns(LabelMatchingWarning, match="another order"):
                model = create(reordered)
            expected = by_hand(reordered)
    assert len(model.endog) == len(data) - 3
    assert_equal(model.endog, expected.endog)
    assert_equal(model.exog_infl, expected.exog_infl)
    params = np.full(len(model.exog_names), 0.2)
    assert_allclose(model.loglikeobs(params), expected.loglikeobs(params), rtol=1e-12)


# The endog of results_count_data.csv, the model and p for each case. The
# values are from R, see results/generate_results_count.R: glmmTMB for ZIP,
# ZINB1, ZINB2 and ZIGP1 with logit inflation, pscl for ZINB2 with probit
# inflation. No package fits the others, the likelihood is written with
# stats::dnbinom and VGAM::dgenpois2 there.
ZI_R = {
    "zip_logit": ("y_zip", sm.ZeroInflatedPoisson, None),
    "zinb1_logit": ("y_zinb1", sm.ZeroInflatedNegativeBinomialP, 1),
    "zinb1.5_logit": ("y_zinb2", sm.ZeroInflatedNegativeBinomialP, 1.5),
    "zinb2_logit": ("y_zinb2", sm.ZeroInflatedNegativeBinomialP, 2),
    "zinb1_probit": ("y_zinb1", sm.ZeroInflatedNegativeBinomialP, 1),
    "zinb2_probit": ("y_zinb2", sm.ZeroInflatedNegativeBinomialP, 2),
    "zigp1_logit": ("y_zigp1", sm.ZeroInflatedGeneralizedPoisson, 1),
    "zigp2_logit": ("y_zigp2", sm.ZeroInflatedGeneralizedPoisson, 2),
    "zigp1_probit": ("y_zigp1", sm.ZeroInflatedGeneralizedPoisson, 1),
    "zigp2_probit": ("y_zigp2", sm.ZeroInflatedGeneralizedPoisson, 2),
}


def _zi_model_r(case):
    endog, model_class, p = ZI_R[case]
    data, results = load_results_r("count")
    exog = sm.add_constant(data[["x1", "x2"]])
    kwds = {} if p is None else {"p": p}
    model = model_class(
        data[endog],
        exog,
        exog_infl=exog[["const", "x1"]],
        inflation=case.split("_")[1],
        **kwds,
    )
    return model, results


@pytest.mark.parametrize("case", list(ZI_R))
def test_zero_inflated_r(case):
    model, results = _zi_model_r(case)
    ref = results[case]
    # the default optimizer stops early, newton is started from its estimate
    start = model.fit(maxiter=1000, disp=False)
    assert_allclose(start.params, ref["params"], rtol=1e-3)
    res = model.fit(start_params=start.params, method="newton", tol=1e-8, disp=False)
    assert_allclose(res.params, ref["params"], rtol=1e-6)
    assert_allclose(res.bse, ref["bse"], rtol=5e-6)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)


@pytest.mark.parametrize("case", ["zip", "zigp1"])
def test_zero_inflated_get_prediction_r(case):
    # glmmTMB, delta method standard errors
    model, results = _zi_model_r(f"{case}_logit")
    ref = results[f"{case}_predict"]
    start_params = results[f"{case}_logit"]["params"]
    res = model.fit(start_params=start_params, method="newton", disp=False)
    exog, exog_infl = model.exog[:3], model.exog_infl[:3]
    # rtol is limited by the convergence criterion of glmmTMB
    for which, value in ref.items():
        if which == "mean_average":
            pred = res.get_prediction(average=True)
        else:
            pred = res.get_prediction(exog, exog_infl=exog_infl, which=which)
        assert_allclose(pred.predicted, value["predicted"], rtol=5e-5)
        assert_allclose(pred.se, value["se"], rtol=1e-5)


@pytest.mark.parametrize("case", ["zip", "zinb2", "zigp1"])
def test_zero_inflated_fit_regularized_r(case):
    # an optimizer in R with stats::dnbinom and VGAM::dgenpois2
    model, _ = _zi_model_r(f"{case}_logit")
    _check_l1_r(model, load_results_r("l1")[1][case])


# discrete/tests/results/generate_results_count.R
@pytest.mark.parametrize(
    "case, model_name, kwds",
    [
        ("nb1", "NegativeBinomialP", {"p": 1}),
        ("nb2", "NegativeBinomialP", {"p": 2}),
        ("gp1", "GeneralizedPoisson", {"p": 1}),
        ("gp2", "GeneralizedPoisson", {"p": 2}),
    ],
)
def test_count_d_params_r(case, model_name, kwds):
    data, results = load_results_r("count")
    expected = np.asarray(results["influence"][case])
    exog = sm.add_constant(data[["x1", "x2"]])
    model = getattr(sm, model_name)(data[f"y_{case}"], exog, **kwds)
    start = model.fit(maxiter=1000, disp=0)
    res = model.fit(start_params=start.params, method="newton", tol=1e-10, disp=0)
    infl = res.get_influence()
    # R is the Newton step for the sample without the observation, with the
    # Hessian of the full sample. d_params also divides by 1 - leverage.
    k = len(expected)
    d_params = infl.d_params[:k] * (1 - infl.hat_matrix_diag[:k, None])
    assert_allclose(d_params, expected, rtol=1e-5)


def test_zip_influence_r():
    data, results = load_results_r("count")
    exog = sm.add_constant(data[["x1", "x2"]]).to_numpy()
    endog = data["y_zip"].to_numpy()
    model = sm.ZeroInflatedPoisson(endog, exog, exog_infl=exog[:, :2])
    ref = results["zip_logit"]
    res = model.fit(start_params=ref["params"], method="newton", tol=1e-12, disp=0)
    infl = res.get_influence()
    expected = np.asarray(results["influence"]["zip"])
    k = len(expected)
    # there is no leverage in zero-inflated models
    with pytest.warns(UserWarning, match="hat matrix is not available"):
        d_params = infl.d_params[:k]
    assert_allclose(d_params, expected, rtol=1e-7)
    assert_allclose(infl.dfbetas[:k], expected / ref["bse"], rtol=1e-7)
    # glmtoolbox also leaves the observation out of the Hessian
    for i in range(k):
        keep = np.arange(len(endog)) != i
        model_i = sm.ZeroInflatedPoisson(
            endog[keep], exog[keep], exog_infl=exog[keep, :2]
        )
        deleted = np.linalg.solve(
            model_i.hessian(res.params), infl.hessian @ d_params[i]
        )
        assert_allclose(deleted, results["influence"]["zip_deleted"][i], rtol=1e-7)


@pytest.mark.parametrize("name", ["logit", "poisson", "probit"])
def test_discrete_influence_r(name):
    # influence measures of stats::glm, first 10 observations, see
    # discrete/tests/results/generate_results_discrete.R
    data, results = load_results_r("discrete")
    ref = results["influence"][name]
    endog = data["y_count" if name == "poisson" else "y_bin"]
    exog = sm.add_constant(data[["x1", "x2", "x3"]])
    model = getattr(sm, name.capitalize())(endog, exog)
    res = model.fit(method="newton", tol=1e-12, disp=0)
    infl = res.get_influence()
    hat, cooks, dfbeta = (np.asarray(ref[k]) for k in ("hat", "cooks", "dfbeta"))
    k = len(hat)
    if name != "probit":
        assert_allclose(infl.hat_matrix_diag[:k], hat, rtol=1e-8)
        assert_allclose(infl.cooks_distance[0][:k], cooks, rtol=1e-8)
        assert_allclose(infl.d_params[:k], dfbeta, rtol=1e-7)
        assert_allclose(infl.dfbetas[:k], dfbeta / ref["bse"], rtol=1e-7)
        assert_allclose(infl.resid_studentized[:k], ref["resid_studentized"], rtol=1e-8)
        return
    # The link is not canonical: glm uses the expected information, Probit the
    # observed information, in the leverage as well
    probit = sm.families.Binomial(link=sm.families.links.Probit())
    expected = sm.GLM(endog, exog, family=probit).hessian(res.params, observed=False)
    d_params = infl.d_params[:k] * (1 - infl.hat_matrix_diag[:k, None])
    d_params = np.linalg.solve(expected, infl.hessian @ d_params.T).T
    assert_allclose(d_params / (1 - hat[:, None]), dfbeta, rtol=1e-6)
