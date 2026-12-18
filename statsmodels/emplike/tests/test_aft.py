import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pytest
from scipy import optimize, stats

from statsmodels.datasets import heart
from statsmodels.emplike.aft_el import emplikeAFT
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools import add_constant
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    IterationLimitWarning,
)

from .results.el_results import AFTRes


class GenRes:
    @classmethod
    def setup_class(cls):
        data = heart.load()
        data.endog = np.asarray(data.endog)
        data.exog = np.asarray(data.exog)
        endog = np.log10(data.endog)
        exog = add_constant(data.exog)
        cls.mod1 = emplikeAFT(endog, exog, data.censors)
        cls.res1 = cls.mod1.fit()
        cls.res2 = AFTRes()


class Test_AFTModel(GenRes):

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.test_params, decimal=4)

    def test_params_unchanged_by_test_beta(self):
        res = self.mod1.fit()
        expected = np.array(res.params)
        res.test_beta([-0.04], [1])
        res.test_beta([3.5, -0.035], [0, 1])
        assert_allclose(res.params, expected, rtol=1e-15)

    def test_params_call_deprecated(self):
        params = self.res1.params
        with pytest.warns(FutureWarning, match="Calling it is deprecated"):
            called = params()
        assert type(called) is np.ndarray
        assert_allclose(called, params, rtol=1e-15)
        # arrays computed from params, and their repr, are plain arrays
        doubled = 2 * params
        assert type(doubled) is np.ndarray
        assert_allclose(doubled, 2 * np.asarray(params), rtol=1e-15)
        assert type(params.sum()) is np.float64
        assert repr(params) == repr(np.asarray(params))

    def test_predict(self):
        mod = self.mod1
        params = self.res1.params

        # documented formula: the linear predictor is exog @ params
        pred = mod.predict(params)
        assert_almost_equal(pred, np.dot(mod.exog, params), decimal=10)

        # explicit exog argument, including out-of-sample-shaped input
        new_exog = mod.exog[:5]
        pred_new = mod.predict(params, exog=new_exog)
        assert_almost_equal(pred_new, np.dot(new_exog, params), decimal=10)
        assert_almost_equal(pred_new, pred[:5], decimal=10)

        # independent cross-check: params is exactly the coefficients of
        # a Kaplan-Meier weighted WLS fit of endog on exog, so the AFT
        # linear predictor exog @ params must equal that WLS fit's own
        # fittedvalues.
        modif_censors = np.copy(mod.censors)
        modif_censors[-1] = 1
        wts = mod._make_km(mod.endog, modif_censors)
        wls_res = WLS(mod.endog, mod.exog, wts).fit()
        assert_almost_equal(pred, wls_res.fittedvalues, decimal=8)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    def test_beta0(self):
        assert_almost_equal(
            self.res1.test_beta([4], [0]), self.res2.test_beta0, decimal=4
        )

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    def test_beta1(self):
        assert_almost_equal(
            self.res1.test_beta([-0.04], [1]), self.res2.test_beta1, decimal=4
        )

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize(
        ("b0_vals", "param_nums"), [([-0.04], [1]), ([3.5, -0.035], [0, 1])]
    )
    def test_beta_em_iteration_limit(self, b0_vals, param_nums):
        # Two EM iterations do not reach ftol, the default 30 do (test_beta1,
        # test_beta_vect)
        with pytest.warns(IterationLimitWarning, match="maximum number"):
            self.res1.test_beta(b0_vals, param_nums, maxiter=2)

    @pytest.mark.thread_unsafe("Patches scipy.optimize.fmin")
    def test_beta_warns_without_convergence(self, monkeypatch):
        # The iteration limit of the optimization over the nuisance parameters
        # cannot be set, so the optimizer is patched to stop it after one
        # iteration.  The optimization in el_test of the uncensored
        # observations is left alone.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            converged = self.res1.test_beta([-0.04], [1])
        assert_almost_equal(converged, self.res2.test_beta1, decimal=4)

        real_fmin = optimize.fmin
        outputs = []

        def one_iteration(func, *args, **kwargs):
            if func.__name__ != "_EM_test":
                return real_fmin(func, *args, **kwargs)
            out = real_fmin(func, *args, **{**kwargs, "maxiter": 1})
            outputs.append(out)
            return out

        monkeypatch.setattr(optimize, "fmin", one_iteration)
        with pytest.warns(ConvergenceWarning, match="The Nelder-Mead") as rec:
            stopped = self.res1.test_beta([-0.04], [1])
        assert rec[0].filename == __file__
        # the optimizer reported that it reached the iteration limit
        assert len(outputs) == 1
        assert outputs[0][-1] == 2
        # the statistic is the smallest value found, which is too large
        llr = outputs[0][1]
        assert_allclose(stopped[0], llr, rtol=1e-15)
        assert_allclose(stopped[1], stats.chi2.sf(llr, 1), rtol=1e-15)
        assert stopped[0] > converged[0]

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    def test_beta_vect_maxiter(self):
        # A tight ftol needs more than 25 EM iterations, which maxiter allows
        with warnings.catch_warnings():
            warnings.simplefilter("error", IterationLimitWarning)
            res = self.res1.test_beta([3.5, -0.035], [0, 1], ftol=1e-8, maxiter=60)
        # the reference is stored to about six significant digits
        assert_allclose(res, self.res2.test_joint, rtol=5e-6)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    def test_beta_vect(self):
        assert_almost_equal(
            self.res1.test_beta([3.5, -0.035], [0, 1]), self.res2.test_joint, decimal=4
        )

    @pytest.mark.parametrize(
        ("delta", "param_nums"), [([0.05, -0.04], [0, 1]), ([-0.04], [1])]
    )
    def test_uncensored_is_ols(self, delta, param_nums):
        # Without censoring the Kaplan-Meier weights are equal and the E
        # step gives every observation the same weight, so the AFT model is
        # OLS with empirical likelihood inference.
        rng = np.random.default_rng(42)
        nobs = 40
        exog = np.column_stack([np.ones(nobs), rng.uniform(0, 2, nobs)])
        endog = exog @ [1.0, 0.5] + 0.3 * rng.standard_normal(nobs)
        res = emplikeAFT(endog, exog, np.ones(nobs)).fit()
        ols = OLS(endog, exog).fit()
        assert_allclose(res.params, ols.params, rtol=1e-12)
        b0 = ols.params[param_nums] + delta
        expected = ols.el_test(b0, param_nums, result_object=True)
        assert_allclose(
            res.test_beta(b0, param_nums), expected[:2], rtol=1e-6
        )

    @pytest.mark.slow
    def test_betaci(self):
        ci = self.res1.ci_beta(1, -0.06, 0)
        ll = ci[0]
        ul = ci[1]
        ll_pval = self.res1.test_beta([ll], [1])[1]
        ul_pval = self.res1.test_beta([ul], [1])[1]
        assert_almost_equal(ul_pval, 0.050000, decimal=4)
        assert_almost_equal(ll_pval, 0.05000, decimal=4)
