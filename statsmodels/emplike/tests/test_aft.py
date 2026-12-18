import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest

from statsmodels.datasets import heart
from statsmodels.emplike.aft_el import emplikeAFT
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools import add_constant
from statsmodels.tools.sm_exceptions import IterationLimitWarning

from .results.el_results import AFTRes


def heart_arrays():
    data = heart.load()
    endog = np.log10(np.asarray(data.endog))
    exog = add_constant(np.asarray(data.exog))
    return endog, exog, np.array(data.censors)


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
        "form",
        [
            lambda y, x, c: (pd.Series(y), pd.DataFrame(x), pd.Series(c)),
            lambda y, x, c: (y.tolist(), x.tolist(), c.tolist()),
            lambda y, x, c: (y[:, None], x, c[:, None]),
            lambda y, x, c: (y, x, c.astype(bool)),
        ],
        ids=["pandas", "lists", "columns", "bool-censors"],
    )
    def test_model_input_forms(self, form):
        endog, exog, censors = form(*heart_arrays())
        res = emplikeAFT(endog, exog, censors).fit()
        assert_allclose(res.params, self.res1.params, rtol=1e-12)
        assert_almost_equal(res.params, self.res2.test_params, decimal=4)
        assert_almost_equal(
            res.test_beta([3.5, -0.035], [0, 1]), self.res2.test_joint, decimal=4
        )

    @pytest.mark.parametrize("form", [np.asarray, list, pd.Series])
    def test_model_one_regressor(self, form):
        # a 1-d exog is one regressor, the same model as a single column
        endog, exog, censors = heart_arrays()
        res = emplikeAFT(endog, form(exog[:, 1]), censors).fit()
        expected = emplikeAFT(endog, exog[:, 1:], censors).fit()
        assert_equal(res.model.exog.shape, (len(endog), 1))
        assert_allclose(res.params, expected.params, rtol=1e-12)

    @pytest.mark.parametrize(
        ("slices", "match"),
        [
            ((slice(None), slice(None), slice(None, -1)), "censors is required"),
            ((slice(None, -1), slice(None), slice(None)), "endog is required"),
        ],
        ids=["short-censors", "short-endog"],
    )
    def test_model_length_mismatch(self, slices, match):
        data = heart_arrays()
        with pytest.raises(ValueError, match=match):
            emplikeAFT(*(arr[sl] for arr, sl in zip(data, slices, strict=True)))

    def test_model_censors_values(self):
        endog, exog, censors = heart_arrays()
        censors[3] = 2
        with pytest.raises(ValueError, match="censors must contain only 0 and 1"):
            emplikeAFT(endog, exog, censors)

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
