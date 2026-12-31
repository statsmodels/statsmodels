from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import optimize, stats

from statsmodels.datasets import cancer
from statsmodels.emplike.descriptive import EmpLikeTestResult
from statsmodels.emplike.originregress import ELOriginRegress
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

from .results.el_results import OriginResults
from .test_regression import el_llr, el_profile


class GenRes:
    """
    Loads data and creates class instance ot be tested.
    """
    @classmethod
    def setup_class(cls):
        data = cancer.load()
        cls.res1 = ELOriginRegress(data.endog, data.exog).fit()
        cls.res2 = OriginResults()


class TestOrigin(GenRes):
    """
    See OriginResults for details on how tests were computed
    """
    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.test_params, 4)

    def test_predict(self):
        # Built independently of the class fixture's `res1.model` (an OLS
        # instance with an added constant, not an ELOriginRegress), so that
        # this exercises ELOriginRegress.predict itself.
        data = cancer.load()
        mod = ELOriginRegress(data.endog, data.exog)
        res = mod.fit()
        exog = np.asarray(mod.exog)

        # documented formula: predict = [1, exog] @ params, intercept fixed 0
        pred = mod.predict(res.params)
        expected = np.dot(add_constant(exog, prepend=True), res.params)
        assert_allclose(pred, expected, rtol=1e-12)

        # explicit in-sample exog matches the exog=None default
        assert_allclose(pred, mod.predict(res.params, exog=exog), rtol=1e-12)

        # out-of-sample exog
        new_exog = exog[:5] + 1.0
        pred_new = mod.predict(res.params, exog=new_exog)
        expected_new = np.dot(add_constant(new_exog, prepend=True), res.params)
        assert_allclose(pred_new, expected_new, rtol=1e-12)

        # sanity check against a plain origin-constrained OLS fit (no EL
        # weighting) on the same data: predictions should be close, since
        # both are consistent estimators of the same origin-restricted
        # linear relationship.
        ols_origin = OLS(np.asarray(mod.endog), exog).fit()
        pred_ols = ols_origin.predict(new_exog)
        assert_allclose(pred_new, pred_ols, rtol=0.05)

    @pytest.mark.parametrize("form", ["ndarray", "series", "list", "nested-list"])
    def test_exog_forms(self, form):
        data = cancer.load()
        endog = data.endog
        exog = data.exog.iloc[:, 0]
        if form == "ndarray":
            exog = exog.to_numpy()
        elif form == "list":
            endog, exog = endog.tolist(), exog.tolist()
        elif form == "nested-list":
            endog, exog = endog.tolist(), [[val] for val in exog]
        mod = ELOriginRegress(endog, exog)
        assert mod.nobs == 301
        assert_allclose(mod.nvar, 1.0, rtol=1e-15)
        res = mod.fit()
        # the same model as the DataFrame fit of the class
        assert_allclose(res.params, self.res1.params, rtol=1e-10)
        assert_allclose(res.llf_el, self.res2.test_llf_hat, rtol=1e-7)
        assert_allclose(mod.predict(res.params), np.asarray(exog).squeeze() *
                        res.params[1], rtol=1e-12)

    def test_nvar_two_regressors(self):
        data = cancer.load()
        exog = data.exog.iloc[:, 0].to_numpy()
        mod = ELOriginRegress(data.endog, np.column_stack([exog, exog**2]))
        assert mod.nobs == 301
        assert_allclose(mod.nvar, 2.0, rtol=1e-15)

    def test_llf(self):
        assert_almost_equal(self.res1.llf_el, self.res2.test_llf_hat, 4)

    def test_hypothesis_beta1(self):
        res = self.res1.el_test([.0034], [1], result_object=True)
        assert_almost_equal(res.llr, self.res2.test_llf_hypoth, 4)

    def test_el_test_namedtuple(self):
        # return_weights=True already yields three values, so the NamedTuple
        # is adopted silently
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            full = self.res1.el_test([.0034], [1], return_weights=1)
        assert isinstance(full, EmpLikeTestResult)
        assert_equal(len(full), 3)

        # the two-value path still warns and still returns a plain tuple
        with pytest.warns(FutureWarning, match="el_test"):
            legacy = self.res1.el_test([.0034], [1])
        assert not isinstance(legacy, EmpLikeTestResult)
        assert_equal(len(legacy), 2)
        assert_almost_equal(legacy, full[:2], 10)

        # weights are not computed when they are not requested
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            opted_in = self.res1.el_test([.0034], [1], result_object=True)
        assert isinstance(opted_in, EmpLikeTestResult)
        assert opted_in.weights is None

    @pytest.mark.parametrize(
        "bounds", [{"upper_bound": 0.0036}, {"lower_bound": 0.0034}]
    )
    def test_ci_beta_bounds_used(self, bounds):
        # the bounds are inside the 95% interval (0.003397, 0.003637), so the
        # root search between the estimate and the bound has no sign change
        with pytest.raises(ValueError, match="different signs"):
            self.res1.conf_int_el(1, **bounds)

    def test_ci_beta(self):
        ci = self.res1.conf_int_el(1)
        ll = ci[0]
        ul = ci[1]
        llf_low = np.sum(np.log(self.res1.el_test([ll], [1],
                                                  return_weights=1)[2]))
        llf_high = np.sum(np.log(self.res1.el_test([ul], [1],
                                                   return_weights=1)[2]))
        assert_almost_equal(llf_low, self.res2.test_llf_conf, 4)
        assert_almost_equal(llf_high, self.res2.test_llf_conf, 4)

    @pytest.mark.parametrize("sig", [0.05, 0.1])
    def test_ci_beta_bounds(self, sig):
        ci = self.res1.conf_int_el(1, upper_bound=0.0038, lower_bound=0.0032, sig=sig)
        for limit in ci:
            res = self.res1.el_test([limit], [1], return_weights=True)
            assert_allclose(res.llr, stats.chi2.ppf(1 - sig, 1), rtol=1e-6)
            if sig == 0.05:
                # the log-likelihood at the limits from MATLAB, see
                # OriginResults in results/el_results.py
                llf = np.sum(np.log(res.weights))
                assert_allclose(llf, self.res2.test_llf_conf, rtol=1e-7)


@pytest.fixture(scope="module")
def origin_two_regressors():
    rng = np.random.default_rng(31415)
    exog = np.abs(rng.standard_normal((60, 2))) + 0.5
    endog = exog @ [1.0, 2.0] + rng.standard_normal(60)
    return ELOriginRegress(endog, exog).fit()


@pytest.fixture(scope="module")
def origin_predict_models():
    # predict is a method of the model, which the results do not keep (their
    # model is the OLS with a constant), so keep the model with the params
    rng = np.random.default_rng(0)
    exog = rng.uniform(1, 5, (40, 2))
    endog = {
        1: 2 * exog[:, 0] + rng.standard_normal(40),
        2: exog @ [2.0, -1.0] + rng.standard_normal(40),
    }
    models = {}
    for nvar, y in endog.items():
        mod = ELOriginRegress(y, exog[:, :nvar])
        models[nvar] = (mod, mod.fit().params)
    return models


@pytest.mark.parametrize(
    ("nvar", "form", "rows"),
    [
        (1, "ndarray", [[3.0]]),
        (1, "1d", [[3.0]]),
        (1, "scalar", [[3.0]]),
        (1, "ndarray", [[3.0]] * 3),
        (1, "list", [[3.0]]),
        (1, "series", [[3.0]] * 2),
        (2, "ndarray", [[3.0, 1.5]]),
        (2, "ndarray", [[3.0, 1.5], [3.0, 2.5], [3.0, 4.0]]),
        (2, "list", [[3.0, 1.5]] * 2),
        (2, "dataframe", [[3.0, 1.5], [3.0, 2.5]]),
    ],
    ids=[
        "single-row",
        "single-row-1d",
        "scalar",
        "shared-value",
        "list",
        "series",
        "two-single-row",
        "two-shared-column",
        "two-list-shared-rows",
        "two-dataframe",
    ],
)
def test_predict_single_value_regressor(origin_predict_models, nvar, form, rows):
    # A regressor with one value, as in a single new row, was taken for the
    # constant, so no intercept column was added and the product failed (or,
    # for a scalar, returned params times the scalar)
    mod, params = origin_predict_models[nvar]
    if form == "ndarray":
        exog = np.array(rows)
    elif form == "1d":
        exog = np.array(rows)[:, 0]
    elif form == "scalar":
        exog = rows[0][0]
    elif form == "list":
        exog = rows
    elif form == "series":
        exog = pd.Series([row[0] for row in rows])
    else:
        exog = pd.DataFrame(rows, columns=["x1", "x2"])
    expected = [
        params[0] + sum(beta * val for beta, val in zip(params[1:], row, strict=True))
        for row in rows
    ]
    assert_allclose(mod.predict(params, exog), expected, rtol=1e-12)


@pytest.fixture(scope="module", params=["ndarray", "dataframe"])
def origin_ones_model(request):
    # an exog that already holds a column of ones, as from add_constant
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 5, 40)
    y = 2 * x + rng.standard_normal(40)
    exog = add_constant(x)
    if request.param == "dataframe":
        exog = pd.DataFrame(exog, columns=["const", "x"])
    mod = ELOriginRegress(y, exog)
    return request.param, mod, mod.fit().params, x


@pytest.mark.parametrize(
    "rows",
    [None, [[1.0, 3.0]], [[1.0, 3.0], [1.0, 3.0]], [[1.0, 3.0], [1.0, 4.5]]],
    ids=["in-sample", "single-row", "shared-rows", "rows"],
)
def test_predict_exog_with_ones(origin_ones_model, rows):
    # The column of ones takes the place of the intercept in fit, so params
    # has one element for each column of exog, and predict uses exog with
    # the ones as given
    form, mod, params, x = origin_ones_model
    assert_equal(params.shape, (2,))
    if rows is None:
        new_exog, rows = None, [[1.0, val] for val in x]
    elif form == "dataframe":
        new_exog = pd.DataFrame(rows, columns=["const", "x"])
    else:
        new_exog = np.array(rows)
    expected = [params[0] * row[0] + params[1] * row[1] for row in rows]
    assert_allclose(mod.predict(params, new_exog), expected, rtol=1e-12)


@pytest.mark.parametrize("form", ["ndarray", "dataframe"])
@pytest.mark.parametrize(
    ("nvar", "rows"),
    [(1, [[3.0], [4.5], [2.0]]), (2, [[3.0, 1.5], [4.0, 2.5], [2.0, 2.5]])],
)
def test_predict_add_constant_exog(origin_predict_models, form, nvar, rows):
    # exog that already has the column of ones is used as given
    mod, params = origin_predict_models[nvar]
    new = np.array(rows) if form == "ndarray" else pd.DataFrame(rows)
    expected = [
        params[0] + sum(beta * val for beta, val in zip(params[1:], row, strict=True))
        for row in rows
    ]
    assert_allclose(mod.predict(params, add_constant(new)), expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("nvar", "row"), [(1, [2.0, 3.0]), (2, [1.0, 3.0, 1.5]), (2, [2.0, 3.0, 1.5])]
)
def test_predict_full_width_single_row(origin_predict_models, nvar, row):
    # every column of a single row has a single value, so a row with a value
    # for each param is used as given, as add_constant(..., "skip") did
    mod, params = origin_predict_models[nvar]
    expected = sum(beta * val for beta, val in zip(params, row, strict=True))
    assert_allclose(mod.predict(params, [row]), [expected], rtol=1e-12)


@pytest.mark.parametrize(
    ("nvar", "exog", "ncols"),
    [
        (1, np.ones((2, 3)), 3),
        (2, np.ones((2, 1)), 1),
        (2, np.ones((2, 4)), 4),
        # a 1-D exog is a single regressor, not one row
        (2, [3.0, 1.5], 1),
    ],
)
def test_predict_exog_width(origin_predict_models, nvar, exog, ncols):
    mod, params = origin_predict_models[nvar]
    match = rf"exog must have {nvar} columns, or {nvar + 1} .* got {ncols} columns$"
    with pytest.raises(ValueError, match=match):
        mod.predict(params, exog)


@pytest.mark.parametrize("form", ["ndarray", "dataframe"])
@pytest.mark.parametrize(
    ("nvar", "rows"),
    [
        (1, [[1.0, 3.0], [2.0, 4.5]]),
        # a column of zeros is not a constant
        (1, [[0.0, 3.0], [0.0, 4.5]]),
        (2, [[1.0, 3.0, 1.5], [1.5, 4.0, 1.5], [1.0, 2.0, 2.5]]),
    ],
    ids=["one", "zeros", "two"],
)
def test_predict_full_width_without_constant(origin_predict_models, form, nvar, rows):
    # an exog with a column for each param but no constant column raised in
    # the product with params, as add_constant added another column
    mod, params = origin_predict_models[nvar]
    exog = np.array(rows) if form == "ndarray" else pd.DataFrame(rows)
    match = rf"or {nvar + 1} columns .* got {nvar + 1} columns and no constant column"
    with pytest.raises(ValueError, match=match):
        mod.predict(params, exog)


@pytest.mark.parametrize("param_nums", [[1], [2], [1, 2]])
def test_el_test_df_two_regressors(origin_two_regressors, param_nums):
    # one degree of freedom for each tested slope
    res = origin_two_regressors
    b0 = res.params[param_nums] + 0.2
    out = res.el_test(b0, param_nums, result_object=True)
    assert_allclose(out.pvalue, stats.chi2.sf(out.llr, len(param_nums)), rtol=1e-10)


@pytest.mark.parametrize(
    ("b0_vals", "param_nums"),
    [
        (1.2, 1),
        ((1.2,), (1,)),
        (pd.Series([1.2]), pd.Series([1])),
        ([[1.2]], [[1]]),
        ([1.2], [-2]),
    ],
    ids=["scalars", "tuples", "series", "columns", "negative"],
)
def test_el_test_arg_forms(origin_two_regressors, b0_vals, param_nums):
    # the same test as b0_vals=[1.2], param_nums=[1]
    res = origin_two_regressors
    expected = res.el_test([1.2], [1], result_object=True)
    out = res.el_test(b0_vals, param_nums, result_object=True)
    assert_allclose(out.llr, expected.llr, rtol=1e-12)
    assert_allclose(out.pvalue, stats.chi2.sf(expected.llr, 1), rtol=1e-12)


@pytest.mark.parametrize(
    ("b0_vals", "param_nums", "error", "match"),
    [
        ([1.2], [1.0], TypeError, "integers"),
        # [False] tested the intercept
        ([1.2], [False], TypeError, "integers"),
        ([1.2], [True, True], TypeError, "integers"),
        ([1.2], ["1"], TypeError, "integers"),
        ([1.2], [0], ValueError, "distinct positions from 1 to 2"),
        ([1.2], [3], ValueError, "distinct positions"),
        # -3 is the intercept
        ([1.2], [-3], ValueError, "distinct positions"),
        ([1.2, 2.0], [1, 1], ValueError, "distinct positions"),
        ([1.2, 2.0], [2, -1], ValueError, "distinct positions"),
        ([], [], ValueError, "distinct positions"),
        ([1.2], [1, 2], ValueError, "one value for each"),
        (None, [1], TypeError, "b0_vals"),
    ],
)
def test_el_test_invalid_args(origin_two_regressors, b0_vals, param_nums, error, match):
    with pytest.raises(error, match=match):
        origin_two_regressors.el_test(b0_vals, param_nums, result_object=True)


@pytest.mark.parametrize("param_nums", [[True], np.True_, np.array([True])])
def test_el_test_bool_position_deprecated(origin_two_regressors, param_nums):
    # the intercept was prepended to param_nums, so True tested the first slope
    res = origin_two_regressors
    expected = res.el_test([1.2], [1], result_object=True)
    with pytest.warns(FutureWarning, match="Passing param_nums in this form") as rec:
        out = res.el_test([1.2], param_nums, result_object=True)
    assert rec[0].filename == __file__
    assert_allclose(out.llr, expected.llr, rtol=1e-12)
    assert_allclose(out.pvalue, stats.chi2.sf(expected.llr, 1), rtol=1e-12)


@pytest.mark.parametrize("value", ["yes", 2, None])
def test_el_test_return_weights_deprecated(origin_two_regressors, value):
    # values that are only truthy or falsy worked; they warn and are used as
    # their truth value
    res = origin_two_regressors
    expected = res.el_test([1.2], [1], return_weights=bool(value), result_object=False)
    with pytest.warns(FutureWarning, match="Passing return_weights"):
        out = res.el_test([1.2], [1], return_weights=value, result_object=False)
    assert_equal(len(out), len(expected))
    for actual, desired in zip(out, expected, strict=True):
        assert_allclose(actual, desired, rtol=1e-12)


def test_conf_int_el_pvalue_two_regressors(origin_two_regressors):
    # the p-value of the test at the limits of the confidence interval is
    # the significance level
    res = origin_two_regressors
    for limit in res.conf_int_el(1, sig=0.1):
        out = res.el_test([limit], [1], result_object=True)
        assert_allclose(out.pvalue, 0.1, rtol=1e-5)


def test_el_test_nonstochastic_exog():
    # With nonstochastic regressors the weighted mean and second moment of
    # the regressor equal the sample moments.  The statistic is the
    # empirical likelihood ratio at slope b0 relative to the best slope,
    # both with the intercept 0 and these moment conditions.
    rng = np.random.default_rng(2718)
    x = rng.uniform(0.5, 2, 60)
    y = 2 * x + rng.standard_normal(60)
    res = ELOriginRegress(y, x).fit()

    def llr(slope):
        resid = y - x * slope
        z = np.column_stack([resid, x * resid, x - x.mean(), x**2 - (x**2).mean()])
        return el_llr(z)[0]

    slope = res.params[1]
    best = optimize.minimize_scalar(
        llr, bracket=(slope - 0.05, slope, slope + 0.05), tol=1e-10
    )
    b0 = slope + 0.15
    out = res.el_test([b0], [1], stochastic_exog=False, result_object=True)
    # the restricted fit inside el_test is a Nelder-Mead minimum
    assert_allclose(out.llr, llr(b0) - best.fun, rtol=1e-4)
    assert_allclose(out.pvalue, stats.chi2.sf(llr(b0) - best.fun, 1), rtol=1e-4)
    # the p-value at the limits of the interval is the significance level
    for limit in res.conf_int_el(1, sig=0.1, stochastic_exog=False):
        out = res.el_test([limit], [1], stochastic_exog=False, result_object=True)
        assert_allclose(out.pvalue, 0.1, rtol=1e-5)
    # stochastic regressors are unchanged
    out = res.el_test([b0], [1], result_object=True)
    restricted = OLS(y, add_constant(x)).fit().el_test(
        [0, b0], [0, 1], result_object=True
    )
    assert_allclose(out.llr, restricted.statistic - res.llr, rtol=1e-10)


@pytest.mark.parametrize("stochastic_exog", [True, False])
def test_el_test_outside_hull(stochastic_exog):
    # With a slope of 10 every residual is negative, as is every estimating
    # equation x * resid, so that 0 is outside their convex hull and the
    # empirical likelihood ratio is 0. The statistic was about 1700, set by
    # the iteration limit.
    rng = np.random.default_rng(2718)
    x = rng.uniform(0.5, 2, 60)
    y = 2 * x + rng.standard_normal(60)
    assert np.all(y - 10 * x < 0)
    res = ELOriginRegress(y, x).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = res.el_test(
            [10.0], [1], stochastic_exog=stochastic_exog, return_weights=True
        )
    assert out.llr == np.inf
    assert out.pvalue == 0
    assert out.weights.shape == (60,)
    assert np.all(np.isnan(out.weights))


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3])
def test_fit_scale(scale):
    # Multiplying the response by a scale multiplies the slope and the limits
    # of its interval by it. The search over the slope with the intercept
    # restricted to 0 had absolute tolerances: the slope divided by the scale
    # was 0.0035188273 at a scale of 1 and 0.0035185653 at 1e3, and the
    # limits at 1e-6 were 3e-5 off.
    data = cancer.load()
    endog = np.asarray(data.endog)
    exog = np.asarray(data.exog)
    ref_llr, ref_params = el_profile(endog, add_constant(exog), [0], [0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ELOriginRegress(scale * endog, exog).fit()
        ci = res.conf_int_el(1)
    # the slope maximizes the empirical likelihood with the intercept 0,
    # within the tolerance of the search, 1e-4 standard errors
    bse = OLS(endog, add_constant(exog)).fit().bse
    assert res.params[0] == 0
    assert_allclose((res.params[1] / scale - ref_params[1]) / bse[1], 0, atol=1e-3)
    assert_allclose(res.llr, ref_llr, rtol=1e-8)
    # MATLAB, see OriginResults in results/el_results.py
    assert_allclose(res.params / scale, OriginResults().test_params, rtol=1e-4)
    ref_ci = ELOriginRegress(endog, exog).fit().conf_int_el(1)
    assert_allclose(np.array(ci) / scale, ref_ci, rtol=1e-8)
    for limit in ci:
        out = res.el_test([limit], [1], result_object=True)
        assert_allclose(out.llr, stats.chi2.ppf(0.95, 1), rtol=1e-6)


@pytest.mark.parametrize("stochastic_exog", [True, False])
def test_origin_two_regressors_r(stochastic_exog):
    # R emplik::el.test with the slopes profiled out by optim, and
    # gmm::gel(type="EL") for the fit, see results/generate_results_emplike.R.
    # The tolerances are those of the search over the slopes: the statistics
    # are flat around their minimum, the slopes are not.
    res = pd.read_csv(Path(__file__).parent / "results" / "emplike_r.csv")
    res = {name: g["value"].to_numpy() for name, g in res.groupby("name")}
    i = np.arange(1, 61)
    x1 = 1 + (i * 7) % 11 / 5
    x2 = 1 + (i * 5) % 13 / 6
    endog = x1 + 2 * x2 + ((i * 17) % 23 - 11) / 10
    fit = ELOriginRegress(endog, np.column_stack([x1, x2])).fit()
    assert_allclose(fit.params[1:], res["origin_fit"][:2], rtol=1e-5)
    assert_allclose(fit.params[1:], res["origin_gel"][:2], rtol=1e-5)
    assert_allclose([fit.llr, fit.llf_el], res["origin_fit"][2:], rtol=1e-6)

    name = "stochastic" if stochastic_exog else "nonstochastic"
    kwds = {"stochastic_exog": stochastic_exog, "result_object": True}
    test = fit.el_test([1.05], [1], **kwds)
    assert_allclose(test[:2], res[f"origin_test_{name}"], rtol=1e-6)
    test = fit.el_test([1.05, 1.9], [1, 2], **kwds)
    assert_allclose(test[:2], res[f"origin_joint_{name}"], rtol=1e-6)
    ci = fit.conf_int_el(1, stochastic_exog=stochastic_exog)
    assert_allclose(ci, res[f"origin_ci_{name}"], rtol=1e-7)
