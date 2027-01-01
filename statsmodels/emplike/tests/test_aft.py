from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import optimize, stats

from statsmodels import option_context
from statsmodels.datasets import heart
from statsmodels.emplike.aft_el import emplikeAFT
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.tools import add_constant
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    IterationLimitWarning,
    LabelMatchingWarning,
)

from .results.el_results import AFTRes
from .test_regression import intercept_profile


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
            if not func.__qualname__.startswith("AFTResults.test_beta"):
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

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize(
        ("b0_vals", "param_nums", "ref"),
        [
            (-0.04, 1, "test_beta1"),
            (pd.Series([-0.04]), pd.Series([1]), "test_beta1"),
            ([-0.04], [-1], "test_beta1"),
            ((3.5, -0.035), (0, 1), "test_joint"),
            (np.array([-0.035, 3.5]), np.array([-1, 0]), "test_joint"),
        ],
        ids=["scalars", "series", "negative", "tuples", "reordered"],
    )
    def test_beta_arg_forms(self, b0_vals, param_nums, ref):
        assert_almost_equal(
            self.res1.test_beta(b0_vals, param_nums), getattr(self.res2, ref), decimal=4
        )

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    def test_beta_single_value_deprecated(self):
        # one value for several parameters worked: it is used for each
        with pytest.warns(FutureWarning, match="single value of b0_vals") as rec:
            res = self.res1.test_beta([3.5], [0, 1])
        assert rec[0].filename == __file__
        assert_allclose(res, self.res1.test_beta([3.5, 3.5], [0, 1]), rtol=1e-12)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"ftol": np.array([1e-5])}, "Passing ftol"),
            ({"maxiter": np.array([30])}, "Passing maxiter"),
        ],
    )
    def test_beta_ftol_maxiter_one_element_deprecated(self, kwargs, match):
        with pytest.warns(FutureWarning, match=match):
            res = self.res1.test_beta([-0.04], [1], **kwargs)
        assert_almost_equal(res, self.res2.test_beta1, decimal=4)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize(
        ("kwargs", "valid"),
        [
            # the EM ran while the iteration count was below maxiter
            ({"maxiter": 30.5}, {"maxiter": 31}),
            ({"maxiter": np.array([30.5])}, {"maxiter": 31}),
            ({"maxiter": np.inf}, {"maxiter": 30}),
            # bools were used as numbers
            ({"ftol": True}, {"ftol": 1.0}),
            ({"ftol": np.True_}, {"ftol": 1.0}),
            ({"ftol": np.array([True])}, {"ftol": 1.0}),
            ({"ftol": pd.Series([True])}, {"ftol": 1.0}),
        ],
    )
    def test_beta_legacy_number_deprecated(self, kwargs, valid):
        # the EM converges well before 30 iterations (test_beta1)
        expected = self.res1.test_beta([-0.04], [1], **valid)
        name = next(iter(kwargs))
        # float_like and int_like report bools
        match = f"Passing {name} (in this form|of type)"
        with pytest.warns(FutureWarning, match=match) as rec:
            res = self.res1.test_beta([-0.04], [1], **kwargs)
        assert rec[0].filename == __file__
        assert_allclose(res, expected, rtol=1e-12)
        if name == "maxiter":
            assert_almost_equal(res, self.res2.test_beta1, decimal=4)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize("maxiter", [True, np.True_, np.array([True])])
    def test_beta_maxiter_bool_deprecated(self, maxiter):
        # True was used as maxiter=1: one EM iteration, which does not reach
        # ftol
        b0_vals, param_nums = [3.5, -0.035], [0, 1]
        with pytest.warns(IterationLimitWarning):
            expected = self.res1.test_beta(b0_vals, param_nums, maxiter=1)
        with (
            pytest.warns(IterationLimitWarning),
            pytest.warns(FutureWarning, match="Passing maxiter of type"),
        ):
            res = self.res1.test_beta(b0_vals, param_nums, maxiter=maxiter)
        assert_allclose(res, expected, rtol=1e-12)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize(
        "b0_vals",
        [[[3.5, -0.035]], np.array([[3.5, -0.035]]), [[[3.5, -0.035]]]],
        ids=["list", "array", "3d"],
    )
    def test_beta_b0_row_deprecated(self, b0_vals):
        # the values of a (1, k) row were assigned to the k parameters
        expected = self.res1.test_beta([3.5, -0.035], [0, 1])
        with pytest.warns(FutureWarning, match="Passing b0_vals in this form") as rec:
            res = self.res1.test_beta(b0_vals, [0, 1])
        assert rec[0].filename == __file__
        assert_allclose(res, expected, rtol=1e-12)
        assert_almost_equal(res, self.res2.test_joint, decimal=4)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize("param_nums", [[True, True], np.array([True, True])])
    def test_beta_full_mask_deprecated(self, param_nums):
        with pytest.warns(FutureWarning, match="bool mask as param_nums") as rec:
            res = self.res1.test_beta([3.5, -0.035], param_nums)
        assert rec[0].filename == __file__
        assert_allclose(res, self.res1.test_beta([3.5, -0.035], [0, 1]), rtol=1e-12)
        assert_almost_equal(res, self.res2.test_joint, decimal=4)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize("maxiter", [None, "25"])
    def test_beta_all_tested_maxiter_deprecated(self, maxiter):
        # maxiter was not used when every parameter was tested
        with pytest.warns(FutureWarning, match="maxiter=None or a str") as rec:
            res = self.res1.test_beta([3.5, -0.035], [0, 1], maxiter=maxiter)
        assert rec[0].filename == __file__
        assert_allclose(res, self.res1.test_beta([3.5, -0.035], [0, 1]), rtol=1e-12)
        assert_almost_equal(res, self.res2.test_joint, decimal=4)
        # with a parameter that is not tested it was used, and None raised
        with pytest.raises(TypeError, match="maxiter"):
            self.res1.test_beta([-0.04], [1], maxiter=maxiter)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"maxiter": 0}, ValueError, "maxiter must be positive"),
            # nan, False and negative numbers gave an infinite statistic
            ({"maxiter": np.nan}, TypeError, "maxiter"),
            ({"maxiter": -2.5}, TypeError, "maxiter"),
            ({"maxiter": [30]}, TypeError, "maxiter"),
            ({"ftol": np.nan}, ValueError, "ftol must be less than inf"),
            ({"ftol": np.inf}, ValueError, "ftol must be less than inf"),
            ({"ftol": [1e-5]}, TypeError, "ftol"),
            ({"param_nums": [1.0]}, TypeError, "integers"),
            ({"param_nums": [True]}, TypeError, "integers"),
            (
                {"b0_vals": [3.5, -0.035], "param_nums": [[0, 1]]},
                ValueError,
                "param_nums is required to have ndim 1",
            ),
            (
                {"b0_vals": [[3.5, -0.035], [3.5, -0.035]], "param_nums": [0, 1]},
                ValueError,
                "b0_vals is required to have ndim 1",
            ),
            ({"param_nums": [2]}, ValueError, "distinct positions from 0 to 1"),
            ({"param_nums": [-3]}, ValueError, "distinct positions"),
            (
                {"b0_vals": [3.5, -0.035], "param_nums": [1, -1]},
                ValueError,
                "distinct positions",
            ),
            ({"b0_vals": [], "param_nums": []}, ValueError, "distinct positions"),
            (
                {"b0_vals": [3.5, -0.035, 1.0], "param_nums": [0, 1]},
                ValueError,
                "one value for each",
            ),
        ],
    )
    def test_beta_invalid_args(self, kwargs, error, match):
        kwargs = {"b0_vals": [-0.04], "param_nums": [1]} | kwargs
        with pytest.raises(error, match=match):
            self.res1.test_beta(**kwargs)

    @pytest.mark.thread_unsafe("Reuses the same emplikeAFT result object")
    def test_beta_maxiter_false_raises(self):
        # False is converted to 0, which is not a number of iterations
        with (
            pytest.warns(FutureWarning, match="Passing maxiter of type bool"),
            pytest.raises(ValueError, match="maxiter must be positive"),
        ):
            self.res1.test_beta([-0.04], [1], maxiter=False)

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
        ("name", "form"),
        [
            ("endog", lambda y, x, c: (y[None, :], x, c)),
            ("censors", lambda y, x, c: (y, x, c[None, :])),
            ("censors", lambda y, x, c: (y, x, [c.tolist()])),
            ("exog", lambda y, x, c: (y, x[:, None, :], c)),
        ],
        ids=["endog-row", "censors-row", "censors-list-row", "exog-3d"],
    )
    def test_model_legacy_shapes_deprecated(self, name, form):
        # these were reshaped to (nobs, 1) and (nobs, -1)
        endog, exog, censors = form(*heart_arrays())
        with pytest.warns(FutureWarning, match=f"Passing {name} in this form") as rec:
            res = emplikeAFT(endog, exog, censors).fit()
        assert rec[0].filename == __file__
        assert_allclose(res.params, self.res1.params, rtol=1e-12)
        assert_almost_equal(
            res.test_beta([3.5, -0.035], [0, 1]), self.res2.test_joint, decimal=4
        )

    def test_model_legacy_bool_arrays_deprecated(self):
        # boolean endog and exog were used as 0 and 1
        endog, exog, censors = heart_arrays()
        endog = endog > np.median(endog)
        exog = np.column_stack([exog[:, 0] > 0, exog[:, 1] > np.median(exog[:, 1])])
        expected = emplikeAFT(endog.astype(float), exog.astype(float), censors).fit()
        with pytest.warns(FutureWarning, match="Passing endog in this form"):
            res = emplikeAFT(endog[None, :], exog, censors).fit()
        assert_allclose(res.params, expected.params, rtol=1e-12)
        assert_equal(res.model.endog.dtype, np.float64)
        with pytest.warns(FutureWarning, match="Passing exog in this form"):
            res = emplikeAFT(endog, exog[:, None, :], censors).fit()
        assert_allclose(res.params, expected.params, rtol=1e-12)
        assert_equal(res.model.exog.dtype, np.float64)

    def test_model_legacy_exog_blocks_deprecated(self):
        # an exog with more than 2 dimensions was reshaped to (nobs, -1)
        endog, exog, censors = heart_arrays()
        age = exog[:, 1]
        exog = np.column_stack([exog, (age - 50) ** 2 / 100, age > 50])
        expected = emplikeAFT(endog, exog, censors).fit()
        with pytest.warns(FutureWarning, match="Passing exog in this form"):
            res = emplikeAFT(endog, exog.reshape(-1, 2, 2), censors).fit()
        assert_allclose(res.params, expected.params, rtol=1e-12)

    @pytest.mark.parametrize(
        ("form", "match"),
        [
            (lambda y, x, c: ([y.tolist()], x, c), "endog is required"),
            (lambda y, x, c: (pd.DataFrame([y]), x, c), "endog is required"),
            (lambda y, x, c: (y, x[:, None, :].tolist(), c), "exog is required"),
            (lambda y, x, c: (y, x[:, None, :].astype(str), c), "exog"),
            (lambda y, x, c: (y, x, c.astype(bool)[None, :]), "censors is required"),
            (lambda y, x, c: (y, x, c.astype(str)[None, :]), "censors"),
        ],
        ids=[
            "endog-list-row",
            "endog-frame-row",
            "exog-list-3d",
            "exog-str-3d",
            "censors-bool-row",
            "censors-str-row",
        ],
    )
    def test_model_invalid_shapes(self, form, match):
        # forms that had no reshape method or a dtype that failed
        with pytest.raises(ValueError, match=match):
            emplikeAFT(*form(*heart_arrays()))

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


def test_beta_outside_hull():
    # With an intercept of 10 and a slope of 0 every residual of an uncensored
    # observation is negative, as is the estimating equation of the
    # intercept, so that 0 is outside the convex hull of the estimating
    # equations and the empirical likelihood ratio is 0. The statistic was
    # about 2400, set by the iteration limit.
    endog, exog, censors = heart_arrays()
    assert np.all(endog[censors == 1] < 10)
    res = emplikeAFT(endog, exog, censors).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llr, pval = res.test_beta([10.0, 0.0], [0, 1])
    assert llr == np.inf
    assert pval == 0
    # a hypothesis inside the hull far from the estimate keeps its value
    llr, pval = res.test_beta([3.0, 0.0], [0, 1])
    assert_allclose(llr, 110.31014601242686, rtol=1e-8)
    assert_allclose(pval, stats.chi2.sf(llr, 2), rtol=1e-10)


@pytest.mark.parametrize("end", ["min", "max"])
def test_beta_slope_impossible(end):
    # With the intercept as the nuisance parameter, positive weights on the
    # uncensored observations meet a slope only between the smallest and the
    # largest slope of a pair of them, -31.3 and 16.7. The statistic was 1300
    # to 1400, set by the iteration limit.
    endog, exog, censors = heart_arrays()
    uncens = censors == 1
    dx = np.subtract.outer(exog[uncens, 1], exog[uncens, 1])
    slopes = np.subtract.outer(endog[uncens], endog[uncens])[dx != 0] / dx[dx != 0]
    # beyond the smallest, which is negative, or the largest
    slope = 1.1 * getattr(slopes, end)()
    res = emplikeAFT(endog, exog, censors).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llr, pval = res.test_beta([slope], [1])
    assert llr == np.inf
    assert pval == 0


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3])
@pytest.mark.parametrize(
    "b0_vals, param_nums, ref",
    [([4.0], [0], "test_beta0"), ([-0.04], [1], "test_beta1")],
)
def test_beta_scale(scale, b0_vals, param_nums, ref):
    # Multiplying the response by a scale multiplies the parameters by it and
    # leaves the statistic unchanged. The search over the parameter that is
    # not tested had absolute tolerances: test_beta([-0.04], [1]) was
    # 0.2979554 instead of 0.2979519 for the response in units of 1e-6, and
    # test_beta([4], [0]) 0.1325030 in the units of the data and 0.1325002
    # in units of 1e3.
    endog, exog, censors = heart_arrays()
    expected = emplikeAFT(endog, exog, censors).fit().test_beta(b0_vals, param_nums)
    res = emplikeAFT(scale * endog, exog, censors).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llr, pval = res.test_beta(scale * np.array(b0_vals), param_nums)
    assert_allclose([llr, pval], expected, rtol=1e-8)
    # emplik, see AFTRes in results/el_results.py; the EM stops when the
    # statistic changes by less than 1e-5
    assert_allclose([llr, pval], getattr(AFTRes(), ref), rtol=1e-4)


AFT_RNG = np.random.default_rng(1)
AFT_X = add_constant(AFT_RNG.uniform(0, 1, (40, 2)))
AFT_Y = AFT_X @ [1.0, 1.0, -1.0] + 0.3 * AFT_RNG.standard_normal(40)
AFT_CENSORS = (AFT_RNG.uniform(size=40) > 0.25).astype(float)
AFT_CENSORS[np.argmax(AFT_Y)] = 1


@pytest.mark.parametrize("end", ["min", "max"])
def test_beta_uncensored_slope_start(end):
    # Without censoring the statistic is that of OLSResults.el_test, the
    # smallest over the intercept.  Weights meet half the smallest and the
    # largest slope of a pair, -587 and 170, but not with the least squares
    # intercept, and the search did not find them: the statistic was 2678
    # and 1921 instead of 1111 and 674, without a warning.
    exog = AFT_X[:, :2]
    dx = np.subtract.outer(exog[:, 1], exog[:, 1])
    slopes = np.subtract.outer(AFT_Y, AFT_Y)[dx != 0] / dx[dx != 0]
    slope = 0.5 * getattr(slopes, end)()
    res = emplikeAFT(AFT_Y, exog, np.ones(40)).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llr, pval = res.test_beta([slope], [1])
        expected = OLS(AFT_Y, exog).fit().el_test([slope], [1], result_object=True)
    assert_allclose(llr, intercept_profile(AFT_Y, exog, [1], [slope]), rtol=1e-7)
    assert_allclose([llr, pval], expected[:2], rtol=1e-8)


@pytest.mark.slow
def test_beta_warns_without_newton_convergence():
    # No weights meet the slope with the other parameters of the uncensored
    # observations that the search finds, so that the start of the EM was
    # not a set of weights, and the statistic, 2314, was returned without a
    # warning.
    uncensored = OLS(AFT_Y[AFT_CENSORS == 1], AFT_X[AFT_CENSORS == 1]).fit()
    with pytest.warns(ConvergenceWarning, match="Newton iteration"):
        uncensored.el_test([20.0], [1], result_object=True)
    res = emplikeAFT(AFT_Y, AFT_X, AFT_CENSORS).fit()
    with pytest.warns(ConvergenceWarning, match="Newton iteration") as rec:
        llr, pval = res.test_beta([20.0], [1])
    assert all(w.filename == __file__ for w in rec)
    assert np.isfinite(llr)
    assert_allclose(pval, stats.chi2.sf(llr, 1), rtol=1e-12)


# Labelled inputs. exog and censors are paired with endog by position, with a
# LabelMatchingWarning where matching their index to the index of endog
# changes the result, and matched with the option future.match_labels on.
LABEL_INDEX = pd.Index([f"r{i}" for i in range(30)])
LABEL_PERM = np.random.default_rng(1221).permutation(30)


def _aft_label_data():
    rng = np.random.default_rng(20261221)
    exog = np.column_stack([np.ones(30), rng.standard_normal(30)])
    endog = 0.5 + 0.8 * exog[:, 1] + 0.3 * rng.standard_normal(30)
    censors = (rng.uniform(size=30) < 0.8).astype(float)
    return {"endog": endog, "exog": exog, "censors": censors}


def _aft_label_params(data):
    return emplikeAFT(data["endog"], data["exog"], data["censors"]).fit().params


def _aft_labelled(data, index=LABEL_INDEX):
    return {
        "endog": pd.Series(data["endog"], index=index),
        "exog": pd.DataFrame(data["exog"], index=index),
        "censors": pd.Series(data["censors"], index=index),
    }


@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
@pytest.mark.parametrize("name", ["exog", "censors"])
def test_labels_reordered(name, default):
    data = _aft_label_data()
    labelled = _aft_labelled(data, None if default else LABEL_INDEX)
    labelled[name] = labelled[name].iloc[LABEL_PERM]
    positional = dict(data)
    positional[name] = data[name][LABEL_PERM]
    expected_off = _aft_label_params(positional)
    with pytest.warns(LabelMatchingWarning, match="emplikeAFT pairs") as rec:
        actual = _aft_label_params(labelled)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    assert_allclose(actual, expected_off, rtol=1e-12)
    expected = _aft_label_params(data)
    with option_context("future.match_labels", True):
        actual = _aft_label_params(labelled)
    assert_allclose(actual, expected, rtol=1e-12)
    assert not np.allclose(expected_off, expected)


@pytest.mark.parametrize("name", ["exog", "censors"])
def test_labels_different(name):
    data = _aft_label_data()
    labelled = _aft_labelled(data)
    labelled[name] = labelled[name].set_axis([f"s{i}" for i in range(30)])
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = _aft_label_params(labelled)
    assert_allclose(actual, _aft_label_params(data), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            _aft_label_params(labelled)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "default index", "arrays", "endog array"]
)
def test_labels_unchanged(case, option):
    data = _aft_label_data()
    labelled = _aft_labelled(data)
    if case == "default index":
        labelled["censors"] = pd.Series(data["censors"])
    elif case == "arrays":
        labelled["exog"] = data["exog"]
        labelled["censors"] = data["censors"]
    elif case == "endog array":
        labelled["endog"] = data["endog"]
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _aft_label_params(labelled)
    assert_allclose(actual, _aft_label_params(data), rtol=1e-12)


def test_aft_r():
    # R emplik::WRegEst and WRegTest, with the intercept profiled out by
    # optimize for the slope, see results/generate_results_emplike.R
    res = pd.read_csv(Path(__file__).parent / "results" / "emplike_r.csv")
    res = {name: g["value"].to_numpy() for name, g in res.groupby("name")}
    endog, exog, censors = heart_arrays()
    fit = emplikeAFT(endog, exog, censors).fit()
    assert_allclose(fit.params, res["aft_params"], rtol=1e-10)
    test = fit.test_beta([-0.04], [1])
    assert_allclose(test[0], res["aft_test"][0], rtol=1e-6)

    # three regressors
    age = exog[:, 1]
    fit = emplikeAFT(endog, np.column_stack([exog, (age / 10) ** 2]), censors).fit()
    assert_allclose(fit.params, res["aft3_params"], rtol=1e-9)
    test = fit.test_beta(res["aft3_b0"], [0, 1, 2], ftol=1e-9, maxiter=200)
    assert_allclose(test, res["aft3_test"], rtol=1e-6)


@pytest.mark.slow
def test_aft_ci_beta_r():
    # As in test_aft_r, with the limits found by uniroot
    res = pd.read_csv(Path(__file__).parent / "results" / "emplike_r.csv")
    fit = emplikeAFT(*heart_arrays()).fit()
    expected = res.loc[res["name"] == "aft_ci", "value"]
    assert_allclose(fit.ci_beta(1, 0, -0.06), expected, rtol=1e-6)
