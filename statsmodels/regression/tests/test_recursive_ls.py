"""
Tests for recursive least squares models

Author: Chad Fulton
License: Simplified-BSD
"""
from pathlib import Path
import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy.stats import norm

from statsmodels.datasets import longley, macrodata
from statsmodels.genmod.api import GLM
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.recursive_ls import RecursiveLS
from statsmodels.regression.tests.results.results_regression import (
    Longley as LongleyResults,
)
from statsmodels.stats.diagnostic import recursive_olsresiduals
from statsmodels.tools import add_constant
from statsmodels.tools.eval_measures import aic, bic
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.tsa.statespace.kalman_filter import (
    MEMORY_CONSERVE,
    MEMORY_NO_FORECAST_COV,
)

current_path = Path(__file__).resolve().parent

results_R_path = Path("results") / "results_rls_R.csv"
results_R = pd.read_csv(current_path / results_R_path)

results_stata_path = Path("results") / "results_rls_stata.csv"
results_stata = pd.read_csv(current_path / results_stata_path)

dta = macrodata.load_pandas().data
dta.index = pd.date_range(start="1959-01-01", end="2009-07-01", freq="QS")

endog = dta["cpi"]
exog = add_constant(dta["m1"])


def test_endog():
    # Tests for numpy input
    mod = RecursiveLS(endog.values, exog.values)
    res = mod.fit()

    # Test the RLS estimates against OLS estimates
    mod_ols = OLS(endog, exog)
    res_ols = mod_ols.fit()
    assert_allclose(res.params, res_ols.params)

    # Tests for 1-dim exog
    mod = RecursiveLS(endog, dta["m1"].values)
    res = mod.fit()

    # Test the RLS estimates against OLS estimates
    mod_ols = OLS(endog, dta["m1"])
    res_ols = mod_ols.fit()
    assert_allclose(res.params, res_ols.params)


def test_ols():
    # More comprehensive tests against OLS estimates
    mod = RecursiveLS(endog, dta["m1"])
    res = mod.fit()

    mod_ols = OLS(endog, dta["m1"])
    res_ols = mod_ols.fit()

    # Regression coefficients, standard errors, and estimated scale
    assert_allclose(res.params, res_ols.params)
    assert_allclose(res.bse, res_ols.bse)
    # Note: scale here is computed according to Harvey, 1989, 4.2.5, and is
    # the called the ML estimator and sometimes (e.g., later in section 5)
    # denoted \tilde \sigma_*^2
    assert_allclose(res.filter_results.obs_cov[0, 0], res_ols.scale)

    # OLS residuals are equivalent to smoothed forecast errors
    # (the latter are defined as e_t|T by Harvey, 1989, 5.4.5)
    # (this follows since the smoothed state simply contains the
    # full-information estimates of the regression coefficients)
    actual = mod.endog[:, 0] - np.sum(
        mod["design", 0, :, :] * res.smoothed_state, axis=0
    )
    assert_allclose(actual, res_ols.resid)

    # Given the estimate of scale as `sum(v_t^2 / f_t) / (T - d)` (see
    # Harvey, 1989, 4.2.5 on p. 183), then llf_recursive is equivalent to the
    # full OLS loglikelihood (i.e., without the scale concentrated out).
    desired = mod_ols.loglike(res_ols.params, scale=res_ols.scale)
    assert_allclose(res.llf_recursive, desired)
    # Alternatively, we can construct the concentrated OLS loglikelihood
    # by computing the scale term with `nobs` in the denominator rather than
    # `nobs - d`.
    scale_alternative = (
        np.sum(
            (
                res.standardized_forecasts_error[0, 1:]
                * res.filter_results.obs_cov[0, 0] ** 0.5
            )
            ** 2
        )
        / mod.nobs
    )
    llf_alternative = np.log(
        norm.pdf(res.resid_recursive, loc=0, scale=scale_alternative**0.5)
    ).sum()
    assert_allclose(llf_alternative, res_ols.llf)

    # Prediction
    actual = res.forecast(10, design=np.ones((1, 1, 10)))
    assert_allclose(actual, res_ols.predict(np.ones((10, 1))))

    # Sums of squares, R^2
    assert_allclose(res.ess, res_ols.ess)
    assert_allclose(res.ssr, res_ols.ssr)
    assert_allclose(res.centered_tss, res_ols.centered_tss)
    assert_allclose(res.uncentered_tss, res_ols.uncentered_tss)
    assert_allclose(res.rsquared, res_ols.rsquared)

    # Mean squares
    assert_allclose(res.mse_model, res_ols.mse_model)
    assert_allclose(res.mse_resid, res_ols.mse_resid)
    assert_allclose(res.mse_total, res_ols.mse_total)

    # Hypothesis tests
    actual = res.t_test("m1 = 0")
    desired = res_ols.t_test("m1 = 0")
    assert_allclose(actual.statistic, desired.statistic)
    assert_allclose(actual.pvalue, desired.pvalue, atol=1e-15)

    actual = res.f_test("m1 = 0")
    desired = res_ols.f_test("m1 = 0")
    assert_allclose(actual.statistic, desired.statistic)
    assert_allclose(actual.pvalue, desired.pvalue, atol=1e-15)

    # Information criteria
    # Note: the llf and llf_obs given in the results are based on the Kalman
    # filter and so the ic given in results will not be identical to the
    # OLS versions. Additionally, llf_recursive is comparable to the
    # non-concentrated llf, and not the concentrated llf that is by default
    # used in OLS. Compute new ic based on llf_alternative to compare.
    actual_aic = aic(llf_alternative, res.nobs_effective, res.df_model)
    assert_allclose(actual_aic, res_ols.aic)
    actual_bic = bic(llf_alternative, res.nobs_effective, res.df_model)
    assert_allclose(actual_bic, res_ols.bic)


def test_ols_constant():
    # Sums of squares use the centered total sum of squares with a constant
    mod = RecursiveLS(endog, exog)
    res = mod.fit()
    res_ols = OLS(endog, exog).fit()
    assert res.k_constant == 1
    assert_allclose(res.params, res_ols.params, rtol=1e-8)
    assert_allclose(res.ssr, res_ols.ssr, rtol=1e-8)
    assert_allclose(res.centered_tss, res_ols.centered_tss, rtol=1e-10)
    assert_allclose(res.uncentered_tss, res_ols.uncentered_tss, rtol=1e-10)
    assert_allclose(res.ess, res_ols.ess, rtol=1e-8)
    assert_allclose(res.rsquared, res_ols.rsquared, rtol=1e-8)
    assert_allclose(res.mse_resid, res_ols.mse_resid, rtol=1e-8)


@pytest.mark.parametrize(
    "constraints", [None, "m1 + unemp = 1"], ids=["No constraint", "Constrained"]
)
def test_glm(constraints):
    # More comprehensive tests against GLM estimates (this is sort of redundant
    # given `test_ols`, but this is mostly to complement the tests in
    # `test_glm_constrained`)
    endog = dta.infl
    exog = add_constant(dta[["unemp", "m1"]])

    mod = RecursiveLS(endog, exog, constraints=constraints)
    res = mod.fit()

    mod_glm = GLM(endog, exog)
    if constraints is None:
        res_glm = mod_glm.fit()
    else:
        res_glm = mod_glm.fit_constrained(constraints=constraints)

    # Regression coefficients, standard errors, and estimated scale
    assert_allclose(res.params, res_glm.params)
    assert_allclose(res.bse, res_glm.bse, atol=1e-6)
    # Note: scale here is computed according to Harvey, 1989, 4.2.5, and is
    # the called the ML estimator and sometimes (e.g., later in section 5)
    # denoted \tilde \sigma_*^2
    assert_allclose(res.filter_results.obs_cov[0, 0], res_glm.scale)

    # DoF
    # Note: GLM does not include intercept in DoF, so modify by -1
    assert_equal(res.df_model - 1, res_glm.df_model)

    # OLS residuals are equivalent to smoothed forecast errors
    # (the latter are defined as e_t|T by Harvey, 1989, 5.4.5)
    # (this follows since the smoothed state simply contains the
    # full-information estimates of the regression coefficients)
    actual = mod.endog[:, 0] - np.sum(
        mod["design", 0, :, :] * res.smoothed_state, axis=0
    )
    assert_allclose(actual, res_glm.resid_response, atol=1e-7)

    # Given the estimate of scale as `sum(v_t^2 / f_t) / (T - d)` (see
    # Harvey, 1989, 4.2.5 on p. 183), then llf_recursive is equivalent to the
    # full OLS loglikelihood (i.e., without the scale concentrated out).
    desired = mod_glm.loglike(res_glm.params, scale=res_glm.scale)
    assert_allclose(res.llf_recursive, desired)
    # Alternatively, we can construct the concentrated OLS loglikelihood
    # by computing the scale term with `nobs` in the denominator rather than
    # `nobs - d`.
    scale_alternative = (
        np.sum(
            (
                res.standardized_forecasts_error[0, 1:]
                * res.filter_results.obs_cov[0, 0] ** 0.5
            )
            ** 2
        )
        / mod.nobs
    )
    llf_alternative = np.log(
        norm.pdf(res.resid_recursive, loc=0, scale=scale_alternative**0.5)
    ).sum()
    assert_allclose(llf_alternative, res_glm.llf)

    # Prediction
    # TODO: prediction in this case is not working.
    if constraints is None:
        design = np.ones((1, 3, 10))
        actual = res.forecast(10, design=design)
        assert_allclose(actual, res_glm.predict(np.ones((10, 3))))
    else:
        design = np.ones((2, 3, 10))
        with pytest.raises(NotImplementedError):
            res.forecast(10, design=design)

    # Hypothesis tests
    actual = res.t_test("m1 = 0")
    desired = res_glm.t_test("m1 = 0")
    assert_allclose(actual.statistic, desired.statistic)
    assert_allclose(actual.pvalue, desired.pvalue, atol=1e-15)

    actual = res.f_test("m1 = 0")
    desired = res_glm.f_test("m1 = 0")
    assert_allclose(actual.statistic, desired.statistic)
    assert_allclose(actual.pvalue, desired.pvalue)

    # Information criteria
    # Note: the llf and llf_obs given in the results are based on the Kalman
    # filter and so the ic given in results will not be identical to the
    # OLS versions. Additionally, llf_recursive is comparable to the
    # non-concentrated llf, and not the concentrated llf that is by default
    # used in OLS. Compute new ic based on llf_alternative to compare.
    actual_aic = aic(llf_alternative, res.nobs_effective, res.df_model)
    assert_allclose(actual_aic, res_glm.aic)
    # See gh#1733 for details on why the BIC does not match while AIC does
    # actual_bic = bic(llf_alternative, res.nobs_effective, res.df_model)
    # assert_allclose(actual_bic, res_glm.bic)


@pytest.mark.parametrize("const", [True, False])
def test_mean_squares(const):
    # The mean squares match OLS, whose df_model does not count a constant.
    # RecursiveLS divided by its df_model, which counts it.
    x = add_constant(dta["m1"]) if const else dta["m1"]
    res = RecursiveLS(endog, x).fit()
    res_ols = OLS(endog, x).fit()
    assert res.k_constant == int(const)
    assert_allclose(res.mse_model, res_ols.mse_model, rtol=1e-8)
    assert_allclose(res.mse_resid, res_ols.mse_resid, rtol=1e-8)
    assert_allclose(res.mse_total, res_ols.mse_total, rtol=1e-8)
    if const:
        # The sample variance of endog
        assert_allclose(res.mse_total, np.var(endog, ddof=1), rtol=1e-10)



@pytest.mark.parametrize(
    "dtype",
    [np.bool_, np.int8, np.uint8, np.intp, np.float32],
    ids=lambda dt: np.dtype(dt).name,
)
def test_integer_data(dtype):
    # Integer and boolean data are converted to double. Without a constant,
    # rsquared uses the uncentered total sum of squares, which overflowed for
    # small integer types
    rng = np.random.default_rng(1218)
    high = 1 if dtype is np.bool_ else 100
    y = rng.integers(0, high, 100, endpoint=True)
    x = rng.integers(0, high, (100, 2), endpoint=True)
    res = RecursiveLS(y.astype(dtype), x.astype(dtype)).fit()
    expected = RecursiveLS(y.astype(float), x.astype(float)).fit()
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.uncentered_tss, expected.uncentered_tss, rtol=1e-10)
    assert_allclose(res.rsquared, expected.rsquared, rtol=1e-10)
    assert_allclose(res.llf, expected.llf, rtol=1e-10)

def _missing_data(missing):
    rng = np.random.default_rng(1234)
    n = 50
    x = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    y = x @ np.array([1.0, 2.0, 0.5]) + rng.standard_normal(n)
    y[missing] = np.nan
    return y, x


# Missing values after the diffuse periods, and in them (which extends them)
MISSING = [[10, 30], [0, 2, 30, 49]]


@pytest.mark.parametrize("missing", MISSING)
@pytest.mark.parametrize("const", [True, False])
def test_missing_endog_against_ols(missing, const):
    # The statistics count only the observed periods, as OLS with
    # missing="drop". The missing periods counted with a zero recursive
    # residual, and the sums of squares were nan.
    y, x = _missing_data(missing)
    if not const:
        x = x[:, 1:]
    res = RecursiveLS(y, x).fit()
    mod_ols = OLS(y, x, missing="drop")
    res_ols = mod_ols.fit()
    assert_allclose(res.params, res_ols.params, rtol=1e-8)
    assert_allclose(res.scale, res_ols.scale, rtol=1e-8)
    assert res.df_resid == res_ols.df_resid
    for name in (
        "ssr",
        "centered_tss",
        "uncentered_tss",
        "ess",
        "rsquared",
        "mse_model",
        "mse_resid",
        "mse_total",
    ):
        assert_allclose(getattr(res, name), getattr(res_ols, name), rtol=1e-8)
    # The full loglikelihood with scale = ssr / df_resid, see test_ols
    desired = mod_ols.loglike(res_ols.params, scale=res_ols.scale)
    assert_allclose(res.llf_recursive, desired, rtol=1e-8)


@pytest.mark.parametrize("missing", MISSING)
@pytest.mark.parametrize("constraints", [None, "x2 = 0.5", "x1 + x2 = 2.5"])
def test_missing_endog_cusum(missing, constraints):
    # The CUSUM statistics at the observed periods are those of the sample
    # without the missing periods, and they do not change in the missing
    # periods. The standard deviation of the CUSUM included the zero
    # residuals of the missing periods.
    y, x = _missing_data(missing)
    names = ["const", "x1", "x2"]
    exog = pd.DataFrame(x, columns=names)
    observed = ~np.isnan(y)
    res = RecursiveLS(pd.Series(y), exog, constraints=constraints).fit()
    res_drop = RecursiveLS(
        pd.Series(y[observed]),
        exog[observed].reset_index(drop=True),
        constraints=constraints,
    ).fit()
    for name in ("ssr", "df_resid", "llf_recursive", "rsquared", "mse_total"):
        assert_allclose(getattr(res, name), getattr(res_drop, name), rtol=1e-8)
    assert np.array_equal(np.isnan(res.resid_recursive), ~observed)
    d = max(res.nobs_diffuse, res.loglikelihood_burn)
    cusum = res.cusum[observed[d:]]
    cusum_squares = res.cusum_squares[observed[d:]]
    assert cusum.shape == res_drop.cusum.shape
    # atol: the CUSUM is a sum of residuals and is close to zero at times
    assert_allclose(cusum, res_drop.cusum, rtol=1e-8, atol=1e-10)
    assert_allclose(cusum_squares, res_drop.cusum_squares, rtol=1e-8)
    missing_after = np.flatnonzero(~observed[d:])
    missing_after = missing_after[missing_after > 0]
    assert_allclose(
        res.cusum[missing_after], res.cusum[missing_after - 1], rtol=1e-15
    )


def test_filter():
    # Basic test for filtering
    mod = RecursiveLS(endog, exog)
    res = mod.filter()

    # Test the RLS estimates against OLS estimates
    mod_ols = OLS(endog, exog)
    res_ols = mod_ols.fit()
    assert_allclose(res.params, res_ols.params)


def test_filter_recursive_coefficients():
    # Filtered results have no smoothed coefficients; the filtered ones are
    # the OLS estimates of the expanding windows
    mod = RecursiveLS(endog, exog)
    coef = mod.filter().recursive_coefficients
    assert coef.smoothed is None
    assert coef.smoothed_cov is None
    assert coef.offset == 0
    smoothed = mod.smooth().recursive_coefficients
    y, x = np.asarray(endog), np.asarray(exog)
    # The coefficients are constant states, so every smoothed estimate is the
    # full-sample estimate
    full = OLS(y, x).fit().params
    assert_allclose(smoothed.smoothed, np.tile(full[:, None], (1, y.shape[0])), rtol=1e-8)
    for t in [5, 50, x.shape[0]]:
        expected = OLS(y[:t], x[:t]).fit().params
        assert_allclose(coef.filtered[:, t - 1], expected, rtol=1e-6)
    assert_allclose(coef.filtered, smoothed.filtered, rtol=1e-12)
    assert coef.filtered_cov.shape == (2, 2, x.shape[0])


@pytest.mark.parametrize("method", ["filter", "smooth"])
def test_return_ssm(method):
    # return_ssm gives the state space output, whose final filtered state
    # holds the OLS estimates
    mod = RecursiveLS(endog, exog)
    out = getattr(mod, method)(return_ssm=True)
    res_ols = OLS(endog, exog).fit()
    assert not hasattr(out, "recursive_coefficients")
    assert_allclose(out.filtered_state[:, -1], res_ols.params, rtol=1e-8)


def test_estimates():
    mod = RecursiveLS(endog, exog)
    res = mod.fit()

    # Test for start_params
    assert_equal(mod.start_params, 0)

    # Test the RLS coefficient estimates against those from R (quantreg)
    # Due to initialization issues, we get more agreement as we get
    # farther from the initial values.
    assert_allclose(
        res.recursive_coefficients.filtered[:, 2:10].T,
        results_R.iloc[:8][["beta1", "beta2"]],
        rtol=1e-5,
    )
    assert_allclose(
        res.recursive_coefficients.filtered[:, 9:20].T,
        results_R.iloc[7:18][["beta1", "beta2"]],
    )
    assert_allclose(
        res.recursive_coefficients.filtered[:, 19:].T,
        results_R.iloc[17:][["beta1", "beta2"]],
    )

    # Test the RLS estimates against OLS estimates
    mod_ols = OLS(endog, exog)
    res_ols = mod_ols.fit()
    assert_allclose(res.params, res_ols.params)


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
def test_plots(close_figures):
    import matplotlib.pyplot as plt
    from pandas.plotting import register_matplotlib_converters

    register_matplotlib_converters()

    exog = add_constant(dta[["m1", "pop"]])
    mod = RecursiveLS(endog, exog)
    res = mod.fit()
    res.plot_recursive_coefficient()

    # Specific variable
    res.plot_recursive_coefficient(variables=["m1"])

    # All variables
    res.plot_recursive_coefficient(variables=[0, "m1", "pop"])

    # NumPy integers select variables like Python integers
    res.plot_recursive_coefficient(variables=np.int64(1))
    res.plot_recursive_coefficient(variables=[np.int64(0), "m1"])
    plt.close("all")
    # Basic plot
    res.plot_cusum()

    # Other alphas
    for alpha in [0.01, 0.10]:
        res.plot_cusum(alpha=alpha)

    # Invalid alpha
    with pytest.raises(ValueError):
        res.plot_cusum(alpha=0.123)

    # Basic plot
    res.plot_cusum_squares()
    plt.close("all")

    # Numpy input (no dates)
    mod = RecursiveLS(endog.values, exog.values)
    res = mod.fit()

    # Basic plot
    res.plot_recursive_coefficient()

    # Basic plot
    res.plot_cusum()

    # Basic plot
    res.plot_cusum_squares()


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "make_variables, names",
    [
        (lambda: ["m1"], ["m1"]),
        (lambda: ("m1",), ["m1"]),
        (lambda: (0, "pop"), ["const", "pop"]),
        (lambda: iter(["pop", "m1"]), ["pop", "m1"]),
    ],
    ids=["list", "tuple", "tuple-mixed", "iterator"],
)
def test_plot_recursive_coefficient_variables(make_variables, names, close_figures):
    # Names in a list were replaced by their positions, so the caller's list
    # changed, and a tuple holding a name or an iterator raised a TypeError
    exog = add_constant(dta[["m1", "pop"]])
    res = RecursiveLS(endog, exog).fit()
    variables = make_variables()
    original = list(variables) if isinstance(variables, list) else None
    fig = res.plot_recursive_coefficient(variables=variables)
    if original is not None:
        assert variables == original
    assert len(fig.axes) == len(names)
    for ax, name in zip(fig.axes, names, strict=True):
        line = ax.get_lines()[0]
        assert line.get_label() == f"Recursive estimates: {name}"
        coef = res.recursive_coefficients.filtered[exog.columns.get_loc(name)]
        ydata = line.get_ydata()
        assert_allclose(ydata, coef[-len(ydata) :], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "variables",
    [1, np.int64(1), np.array(1), "x1", [np.int64(1)]],
    ids=["int", "int64", "0d-array", "name", "list"],
)
def test_plot_recursive_coefficient_int_like(variables, close_figures):
    # A 0-d integer array selects a variable, as the integer it holds does
    res = RecursiveLS(endog.values, exog.values).fit()
    fig = res.plot_recursive_coefficient(variables=variables, alpha=None)
    assert len(fig.axes) == 1
    line = fig.axes[0].get_lines()[0]
    assert line.get_label() == "Recursive estimates: x1"
    d = max(res.nobs_diffuse, res.loglikelihood_burn)
    expected = res.recursive_coefficients.filtered[1, d:]
    assert_allclose(line.get_ydata(), expected, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("variables", [True, np.True_], ids=["True", "np.True_"])
def test_plot_recursive_coefficient_bool(variables, close_figures):
    # A bool does not select a variable
    res = RecursiveLS(endog.values, exog.values).fit()
    with pytest.raises(TypeError):
        res.plot_recursive_coefficient(variables=variables)


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
def test_plot_cusum_bounds(alpha, close_figures):
    # The bounds are the lines through (d, +-a sqrt(T - d)) and
    # (T, +-3a sqrt(T - d)) (Brown, Durbin and Evans, 1975). The probability
    # that a standard Brownian motion crosses a (1 + 2t) for some 0 <= t <= 1
    # is 2 [1 - Phi(3a) + exp(-4a^2) Phi(a)], which is alpha for the right a.
    # The value for alpha = 0.1 was 0.950 instead of 0.850.
    # The statistic of period t = d + 1, ..., T is plotted at the date of
    # period t, and the bounds are drawn from the first statistic to the
    # last, so they start at the value of the line at d + 1. Their value at d
    # was drawn at the date of period d + 1.
    res = RecursiveLS(endog, exog).fit()
    fig = res.plot_cusum(alpha=alpha)
    lines = fig.axes[0].get_lines()
    assert lines[1].get_label() == f"{int(alpha * 100)}% significance"
    upper, lower = lines[1].get_ydata(), lines[2].get_ydata()
    xdata = lines[0].get_xdata()
    assert list(lines[1].get_xdata()) == [xdata[0], xdata[-1]]
    d = res.nobs_diffuse
    scale = np.sqrt(res.nobs - d)
    a = upper[1] / (3 * scale)
    # The slope of the line is 2 a / sqrt(T - d) per period
    assert_allclose(upper[0], a * scale + 2 * a / scale, rtol=1e-12)
    assert_allclose(lower, -upper, rtol=1e-12)
    prob = 2 * (norm.sf(3 * a) + np.exp(-4 * a**2) * norm.cdf(a))
    # a is tabulated to three decimals
    assert_allclose(prob, alpha, rtol=5e-3)


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("dates", [True, False])
def test_plot_cusum_squares_lines(dates, close_figures):
    # The statistic of period t = d + 1, ..., T has expected value
    # (t - d) / (T - d), from 1 / (T - d) to 1, and the bounds are that line
    # plus and minus the critical value. The reference line ended at
    # (T - d - 1) / (T - d).
    if dates:
        res = RecursiveLS(endog, exog).fit()
    else:
        res = RecursiveLS(endog.values, exog.values).fit()
    fig = res.plot_cusum_squares()
    lines = fig.axes[0].get_lines()
    stat, ref, upper, lower = lines
    d = res.nobs_diffuse
    t = np.arange(d + 1, res.nobs + 1)
    assert_allclose(stat.get_ydata(), res.cusum_squares, rtol=1e-12)
    expected = (t - d) / (res.nobs - d)
    assert_allclose(ref.get_ydata(), expected, rtol=1e-12)
    assert_allclose(ref.get_ydata()[-1], 1.0, rtol=1e-12)
    assert list(ref.get_xdata()) == list(stat.get_xdata())
    xdata = stat.get_xdata()
    assert list(upper.get_xdata()) == [xdata[0], xdata[-1]]
    upper, lower = upper.get_ydata(), lower.get_ydata()
    crit = (upper - lower) / 2
    assert crit[0] > 0
    assert_allclose(crit[1], crit[0], rtol=1e-12)
    assert_allclose((upper + lower) / 2, expected[[0, -1]], rtol=1e-12)


def test_from_formula():
    mod = RecursiveLS.from_formula("cpi ~ m1", data=dta)

    res = mod.fit()

    # Test the RLS estimates against OLS estimates
    mod_ols = OLS.from_formula("cpi ~ m1", data=dta)
    res_ols = mod_ols.fit()
    assert_allclose(res.params, res_ols.params)


def test_resid_recursive():
    mod = RecursiveLS(endog, exog)
    res = mod.fit()

    # Test the recursive residuals against those from R (strucchange)
    assert_allclose(res.resid_recursive[2:10].T, results_R.iloc[:8]["rec_resid"])
    assert_allclose(res.resid_recursive[9:20].T, results_R.iloc[7:18]["rec_resid"])
    assert_allclose(res.resid_recursive[19:].T, results_R.iloc[17:]["rec_resid"])

    # Test the RLS estimates against those from Stata (cusum6)
    assert_allclose(
        res.resid_recursive[3:], results_stata.iloc[3:]["rr"], atol=1e-5, rtol=1e-5
    )

    # Test the RLS estimates against statsmodels estimates
    mod_ols = OLS(endog, exog)
    res_ols = mod_ols.fit()
    desired_resid_recursive = recursive_olsresiduals(res_ols)[4][2:]
    assert_allclose(res.resid_recursive[2:], desired_resid_recursive)


def test_llf_recursive_obs_large_residual():
    # A recursive residual of about 70 standard deviations: the log of the
    # normal density underflowed to -inf, the log density is finite
    rng = np.random.default_rng(3)
    n = 5000
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = x @ np.array([1.0, 2.0]) + rng.standard_normal(n)
    y[4000] += 1e4
    res = RecursiveLS(y, x).fit()
    resid = res.resid_recursive
    scale = res.scale
    assert np.max(np.abs(resid)) / np.sqrt(scale) > 40
    desired = -0.5 * np.log(2 * np.pi * scale) - resid**2 / (2 * scale)
    assert_allclose(res.llf_recursive_obs, desired, rtol=1e-12)
    assert_allclose(res.llf_recursive, desired.sum(), rtol=1e-12)


def test_recursive_olsresiduals_bad_input():
    from statsmodels.tsa.arima.model import ARIMA

    rs = np.random.RandomState(9889821)
    e = rs.standard_normal(250)
    y = e.copy()
    for i in range(1, y.shape[0]):
        y[i] += 0.1 + 0.8 * y[i - 1] + e[i]
    res = ARIMA(y[20:], order=(1, 0, 0), trend="c").fit()
    with pytest.raises(TypeError, match="res a regression results instance"):
        recursive_olsresiduals(res)


def test_cusum():
    mod = RecursiveLS(endog, exog)
    res = mod.fit()

    # Test the cusum statistics against those from R (strucchange), which
    # divides the statistic of Brown et al. by sqrt(nobs - k_exog)
    assert_allclose(res.cusum / np.sqrt(201), results_R["cusum"], rtol=1e-6)

    # Test the cusum statistics against Stata (cusum6)
    # Note: cusum6 excludes the first 3 elements due to OLS initialization
    # whereas we exclude only the first 2. Also there are initialization
    # differences (as seen above in the recursive residuals).
    # Here we explicitly reverse engineer our cusum to match their to show the
    # equivalence
    d = res.nobs_diffuse
    cusum = res.cusum * np.std(res.resid_recursive[d:], ddof=1)
    cusum -= res.resid_recursive.iloc[d]
    cusum /= np.std(res.resid_recursive[d + 1 :], ddof=1)
    cusum = cusum[1:]
    assert_allclose(cusum, results_stata.iloc[3:]["cusum"], atol=1e-6, rtol=1e-5)

    # Test the cusum statistics against statsmodels estimates
    mod_ols = OLS(endog, exog)
    res_ols = mod_ols.fit()
    desired_cusum = recursive_olsresiduals(res_ols)[-2][1:]
    assert_allclose(res.cusum, desired_cusum, rtol=1e-6)

    # Test the cusum bounds against Stata (cusum6)
    # Again note that cusum6 excludes the first 3 elements, so we need to
    # change the ddof and points.
    actual_bounds = res._cusum_significance_bounds(
        alpha=0.05, ddof=1, points=np.arange(d + 1, res.nobs)
    )
    desired_bounds = results_stata.iloc[3:][["lw", "uw"]].T
    assert_allclose(actual_bounds, desired_bounds, rtol=1e-6)

    # Test the cusum bounds against statsmodels
    actual_bounds = res._cusum_significance_bounds(
        alpha=0.05, ddof=0, points=np.arange(d, res.nobs)
    )
    desired_bounds = recursive_olsresiduals(res_ols)[-1]
    assert_allclose(actual_bounds, desired_bounds)

    # Test for invalid calls
    with pytest.raises(ValueError):
        res._cusum_squares_significance_bounds(alpha=0.123)


@pytest.mark.parametrize("const", [True, False])
def test_cusum_formula(const):
    # Recursive residuals w_t = (y_t - x_t b_{t-1}) / sqrt(1 + x_t (X'X)^-1 x_t')
    # with b_{t-1} the OLS estimate on the first t - 1 observations (Brown,
    # Durbin and Evans, 1975), and the CUSUM and CUSUM of squares statistics
    rs = np.random.default_rng(20241)
    n, k = 30, 3
    x = rs.standard_normal((n, k))
    if const:
        x[:, 0] = 1.0
    y = x @ np.array([1.0, -0.5, 0.25]) + rs.standard_normal(n)
    res = RecursiveLS(y, x).fit()
    w = []
    for t in range(k, n):
        xt = x[:t]
        xpxi = np.linalg.inv(xt.T @ xt)
        b = xpxi @ xt.T @ y[:t]
        w.append((y[t] - x[t] @ b) / np.sqrt(1 + x[t] @ xpxi @ x[t]))
    w = np.array(w)
    assert_allclose(res.resid_recursive[k:], w, rtol=1e-7)
    # The sum of squared recursive residuals is the OLS residual sum of squares
    assert_allclose(np.sum(w**2), OLS(y, x).fit().ssr, rtol=1e-8)
    sigma = np.sqrt(np.sum((w - w.mean()) ** 2) / (n - k - 1))
    assert res.cusum.shape == (n - k,)
    # atol: the cumulative sum can pass close to zero
    assert_allclose(res.cusum, np.cumsum(w) / sigma, rtol=1e-7, atol=1e-9)
    assert_allclose(res.cusum_squares, np.cumsum(w**2) / np.sum(w**2), rtol=1e-7)


def test_stata():
    # Test the cusum and cusumsq statistics against Stata (cusum6)
    mod = RecursiveLS(endog, exog, loglikelihood_burn=3)
    with pytest.warns(UserWarning, match="Care should be used when applying"):
        res = mod.fit()
    d = max(res.nobs_diffuse, res.loglikelihood_burn)

    assert_allclose(
        res.resid_recursive[3:], results_stata.iloc[3:]["rr"], atol=1e-5, rtol=1e-5
    )
    assert_allclose(res.cusum, results_stata.iloc[3:]["cusum"], atol=1e-5)
    assert_allclose(res.cusum_squares, results_stata.iloc[3:]["cusum2"], atol=1e-5)

    actual_bounds = res._cusum_significance_bounds(
        alpha=0.05, ddof=0, points=np.arange(d + 1, res.nobs + 1)
    )
    desired_bounds = results_stata.iloc[3:][["lw", "uw"]].T
    assert_allclose(actual_bounds, desired_bounds, atol=1e-5)

    # Note: Stata uses a set of tabulated critical values whereas we use an
    # approximation formula, so this test is quite imprecise
    actual_bounds = res._cusum_squares_significance_bounds(
        alpha=0.05, points=np.arange(d + 1, res.nobs + 1)
    )
    desired_bounds = results_stata.iloc[3:][["lww", "uww"]].T
    assert_allclose(actual_bounds, desired_bounds, atol=1e-2)


def test_constraints_stata():
    endog = dta["infl"]
    exog = add_constant(dta[["m1", "unemp"]])

    mod = RecursiveLS(endog, exog, constraints="m1 + unemp = 1")
    res = mod.fit()

    # See tests/results/test_rls.do
    desired = [-0.7001083844336, -0.0018477514060, 1.0018477514060]
    assert_allclose(res.params, desired)

    # gretl 2023c, and R: ols infl 0 m1 unemp; restrict --full; b[2] + b[3] = 1.
    # The standard errors in tests/results/test_rls.do are the HC1 ones
    desired = [0.419641136587, 0.000522658787993, 0.000522658787993]
    assert_allclose(res.bse, desired, rtol=1e-6)
    hc1 = [0.4699552366, 0.0005369357, 0.0005369357]
    slope = OLS(endog - exog["unemp"], add_constant(exog["m1"] - exog["unemp"]))
    assert_allclose(slope.fit(cov_type="HC1").bse, hc1[:2], rtol=1e-6)

    # See tests/results/test_rls.do
    desired = -534.4292052931121
    # Note that to compute what Stata reports as the llf, we need to use a
    # different denominator for estimating the scale, and then compute the
    # llf from the alternative recursive residuals
    scale_alternative = (
        np.sum(
            (
                res.standardized_forecasts_error[0, 1:]
                * res.filter_results.obs_cov[0, 0] ** 0.5
            )
            ** 2
        )
        / mod.nobs
    )
    llf_alternative = np.log(
        norm.pdf(res.resid_recursive, loc=0, scale=scale_alternative**0.5)
    ).sum()
    assert_allclose(llf_alternative, desired)


@pytest.mark.parametrize("value", [1, 25])
def test_constraints_sums_of_squares(value):
    # The constraints are imposed through extra endog rows holding their
    # values. The total sums of squares are those of the dependent variable;
    # the centered one used the mean over all rows.
    endog = dta["infl"]
    exog = add_constant(dta[["m1", "unemp"]])
    res = RecursiveLS(endog, exog, constraints=f"m1 + unemp = {value}").fit()
    params = np.asarray(res.params)
    assert_allclose(params[1] + params[2], value, rtol=1e-8)
    y = endog.to_numpy()
    resid = y - exog.to_numpy() @ params
    ssr = resid @ resid
    tss = np.sum((y - y.mean()) ** 2)
    assert_allclose(res.ssr, ssr, rtol=1e-6)
    assert_allclose(res.centered_tss, tss, rtol=1e-10)
    assert_allclose(res.uncentered_tss, y @ y, rtol=1e-10)
    assert_allclose(res.ess, tss - ssr, rtol=1e-6)
    assert_allclose(res.rsquared, 1 - ssr / tss, rtol=1e-6)


def test_multiple_constraints():
    endog = dta["infl"]
    exog = add_constant(dta[["m1", "unemp", "cpi"]])

    constraints = [
        "m1 + unemp = 1",
        "cpi = 0",
    ]

    mod = RecursiveLS(endog, exog, constraints=constraints)
    res = mod.fit()

    # See tests/results/test_rls.do
    desired = [-0.7001083844336, -0.0018477514060, 1.0018477514060, 0]
    assert_allclose(res.params, desired, atol=1e-10)

    # gretl 2023c and R, see test_constraints_stata
    desired = [0.419641136587, 0.000522658787993, 0.000522658787993]
    # without cpi, whose variance is zero up to rounding
    assert_allclose(np.asarray(res.bse)[:-1], desired, rtol=1e-6)

    # See tests/results/test_rls.do
    desired = -534.4292052931121
    # Note that to compute what Stata reports as the llf, we need to use a
    # different denominator for estimating the scale, and then compute the
    # llf from the alternative recursive residuals
    scale_alternative = (
        np.sum(
            (
                res.standardized_forecasts_error[0, 1:]
                * res.filter_results.obs_cov[0, 0] ** 0.5
            )
            ** 2
        )
        / mod.nobs
    )
    llf_alternative = np.log(
        norm.pdf(res.resid_recursive, loc=0, scale=scale_alternative**0.5)
    ).sum()
    assert_allclose(llf_alternative, desired)


def test_fix_params():
    mod = RecursiveLS([0, 1, 0, 1], [1, 1, 1, 1])
    with pytest.raises(
        ValueError, match=("Linear constraints on coefficients should be given")
    ):
        with mod.fix_params({"const": 0.1}):
            mod.fit()

    with pytest.raises(
        ValueError, match=("Linear constraints on coefficients should be given")
    ):
        mod.fit_constrained({"const": 0.1})


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    mod = RecursiveLS(endog, exog)
    res = mod.fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_constraints_numpy_endog():
    # The numpy branch of the constraint setup used to write the constraint
    # columns into the original endog array without ever appending them:
    # a 1-d endog crashed with IndexError, and a (nobs, 1) endog silently
    # dropped the constraints entirely (the constraint rows never entered the
    # state space representation).
    endog = np.asarray(dta["infl"])
    exog = np.asarray(add_constant(dta[["m1", "unemp"]]))

    mod = RecursiveLS(endog, exog, constraints="x1 + x2 = 1")
    assert mod.ssm.k_endog == 2  # infl + one column for the constraint

    res = mod.fit()
    # The constraint is imposed and the estimates match the pandas-input
    # results from test_constraints_stata (params: const, m1, unemp)
    desired = [-0.7001083844336, -0.0018477514060, 1.0018477514060]
    assert_allclose(res.params, desired)


def _forecast_data():
    rng = np.random.default_rng(9708)
    nobs = 50
    x = add_constant(rng.standard_normal((nobs + 3, 2)))
    y = x @ [1.0, 2.0, 3.0] + rng.standard_normal(nobs + 3)
    return y[:nobs], x[:nobs], x[nobs:]


def test_forecast_exog():
    # GH 9708: out-of-sample predictions use the exog of the new periods
    y, x, x_new = _forecast_data()
    res = RecursiveLS(y, x).fit()
    # the forecast of the full sample estimates is the OLS prediction and
    # its variance is the variance of a new observation
    res_ols = OLS(y, x).fit()
    pred_ols = res_ols.get_prediction(x_new).summary_frame()
    se_obs = np.sqrt(pred_ols["mean_se"] ** 2 + res_ols.scale)

    pred = res.get_forecast(3, exog=x_new)
    assert_allclose(pred.predicted_mean, pred_ols["mean"])
    assert_allclose(np.sqrt(pred.var_pred_mean), se_obs)
    assert_allclose(res.forecast(3, exog=x_new), pred_ols["mean"])
    assert_allclose(
        res.predict(start=48, end=52, exog=x_new),
        np.r_[res.fittedvalues[48:], pred_ols["mean"]],
    )
    # a design matrix for the new periods can still be given directly
    design = x_new.T[None, :, :]
    assert_allclose(res.forecast(3, design=design), pred_ols["mean"])


def test_forecast_exog_pandas():
    y, x, x_new = _forecast_data()
    index = pd.date_range("2000-01-01", periods=y.shape[0], freq="MS")
    columns = ["const", "x1", "x2"]
    endog = pd.Series(y, index=index, name="y")
    exog = pd.DataFrame(x, index=index, columns=columns)
    res = RecursiveLS(endog, exog).fit()
    forecast = res.forecast(3, exog=pd.DataFrame(x_new, columns=columns))
    expected_index = pd.date_range("2004-03-01", periods=3, freq="MS")
    pd.testing.assert_index_equal(forecast.index, expected_index)
    assert_allclose(forecast, RecursiveLS(y, x).fit().forecast(3, exog=x_new))


def test_forecast_exog_invalid():
    y, x, x_new = _forecast_data()
    res = RecursiveLS(y, x).fit()
    with pytest.raises(ValueError, match="require additional exogenous"):
        res.forecast(3)
    with pytest.raises(ValueError, match="not of the appropriate shape"):
        res.forecast(3, exog=x_new[:2])
    with pytest.warns(ValueWarning, match="`exog` argument ignored"):
        pred = res.get_prediction(end=49, exog=x_new)
    assert_allclose(pred.predicted_mean, res.fittedvalues)


# Reference values from R 4.6.1 (package stats) for the data of
# _forecast_data written to a csv file with columns y, x1, x2 (the 50 estimation
# rows and the 3 rows of the new periods; x1 and x2 are the last two columns of
# x, the first column of x is the constant):
#   d <- read.csv("data.csv"); dd <- d[1:50, ]; nd <- d[51:53, ]
#   fit <- lm(y ~ x1 + x2, data=dd)   # "y ~ 0 + x1 + x2", "y ~ 0 + x1"
#   p <- predict(fit, newdata=nd, se.fit=TRUE)
#   format(p$fit, digits=15)
#   format(sqrt(p$se.fit^2 + summary(fit)$sigma^2), digits=15)
# The second line is the standard deviation of a new observation. The Kalman
# filter uses an approximate diffuse initialization, so the agreement is about
# 1e-8.
forecast_r = {
    "const": {
        "cols": [0, 1, 2],
        "mean": [-0.418486122810356, 0.945663173385399, 4.837328570584427],
        "sd": [0.889853423123584, 0.891741418421635, 0.909358765089120],
    },
    "noconst": {
        "cols": [1, 2],
        "mean": [-1.3849205127979054, -0.0513863794727698, 3.7159859203344836],
        "sd": [1.34530632407474, 1.34741172717069, 1.37110212417822],
    },
    "one": {
        "cols": [1],
        "mean": [-1.60211517569945, 1.39783626407548, 3.86328128403707],
        "sd": [3.17169632291307, 3.16864485013499, 3.23261716863293],
    },
}


@pytest.mark.parametrize("case", ["const", "noconst", "one"])
def test_forecast_exog_r(case):
    y, x, x_new = _forecast_data()
    ref = forecast_r[case]
    cols = ref["cols"]
    res = RecursiveLS(y, x[:, cols]).fit()
    pred = res.get_forecast(3, exog=x_new[:, cols])
    assert_allclose(pred.predicted_mean, ref["mean"], rtol=1e-6)
    assert_allclose(np.sqrt(pred.var_pred_mean), ref["sd"], rtol=1e-6)
    if len(cols) == 1:
        # a 1-d exog is a column of one regressor
        assert_allclose(res.forecast(3, exog=x_new[:, 1]), ref["mean"])
        res_1d = RecursiveLS(y, x[:, 1]).fit()
        assert_allclose(res_1d.forecast(3, exog=x_new[:, 1]), ref["mean"])


def test_forecast_exog_dynamic():
    y, x, x_new = _forecast_data()
    x_all = np.vstack([x, x_new])
    res = RecursiveLS(y, x).fit()
    # Dynamic prediction from observation 45: the coefficients are then the
    # OLS estimates of the first 45 observations
    pred = res.predict(start=40, end=52, dynamic=5, exog=x_new)
    params = OLS(y[:45], x[:45]).fit().params
    assert_allclose(pred[:5], res.fittedvalues[40:45])
    assert_allclose(pred[5:], x_all[45:] @ params)


def test_forecast_exog_start_after_sample():
    y, x, x_new = _forecast_data()
    res = RecursiveLS(y, x).fit()
    # exog has to cover all periods from the end of the sample
    pred = res.predict(start=51, end=52, exog=x_new)
    assert_allclose(pred, res.forecast(3, exog=x_new)[1:])
    assert_allclose(pred, forecast_r["const"]["mean"][1:], rtol=1e-6)


def test_forecast_exog_transposed():
    y, x, x_new = _forecast_data()
    res = RecursiveLS(y, x).fit()
    # The layout of `design` (k_exog x steps) is not accepted for `exog`
    with pytest.raises(ValueError, match="transpose of `design`"):
        res.forecast(2, exog=x_new[:2].T)
    with pytest.raises(ValueError, match="transpose of `design`"):
        res.forecast(2, exog=pd.DataFrame(x_new[:2].T))
    # with one regressor the orientation does not matter
    res_1 = RecursiveLS(y, x[:, 1]).fit()
    assert_allclose(
        res_1.forecast(3, exog=x_new[:, 1][None, :]),
        res_1.forecast(3, exog=x_new[:, 1]),
    )


def test_forecast_exog_design_precedence():
    y, x, x_new = _forecast_data()
    res = RecursiveLS(y, x).fit()
    design = x_new.T[None, :, :]
    # exog is ignored without validation if a design matrix is given
    forecast = res.forecast(3, design=design, exog=np.ones((7, 7)))
    assert_allclose(forecast, res.forecast(3, exog=x_new))


def test_forecast_exog_formula():
    y, x, x_new = _forecast_data()
    data = pd.DataFrame({"y": y, "x1": x[:, 1], "x2": x[:, 2]})
    res = RecursiveLS.from_formula("y ~ x1 + x2", data).fit()
    # no formula is evaluated for the new periods, so exog has to contain
    # the intercept column
    new = pd.DataFrame(x_new, columns=res.model.exog_names)
    assert res.model.exog_names[0] == "Intercept"
    assert_allclose(
        res.forecast(3, exog=new),
        forecast_r["const"]["mean"],
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="not of the appropriate shape"):
        res.forecast(3, exog=new[["x1", "x2"]])


def test_get_prediction_dynamic_key_covers_several_dates():
    # A dynamic date key that covers several dates (all of April 2001 in daily
    # data) gives a slice of locations, which raised a TypeError. Dynamic
    # prediction begins at the first date of the key.
    rng = np.random.default_rng(20261121)
    index = pd.date_range("2000-01-01", periods=500, freq="D")
    x = rng.standard_normal(500)
    y = pd.Series(1.0 + 0.5 * x + rng.standard_normal(500), index=index)
    res = RecursiveLS(y, add_constant(x)).fit()
    loc = 366 + 31 + 28 + 31
    assert index[loc] == pd.Timestamp("2001-04-01")
    # start is the first observation, so the location is also the offset
    pred = res.get_prediction(dynamic="2001-04")
    expected = res.get_prediction(dynamic=loc)
    assert_allclose(pred.predicted_mean, expected.predicted_mean, rtol=1e-12)
    assert_allclose(pred.var_pred_mean, expected.var_pred_mean, rtol=1e-12)
    pd.testing.assert_index_equal(pred.predicted_mean.index, index)
    # A key of a single date gives its location
    pred = res.get_prediction(dynamic="2001-04-01")
    assert_allclose(pred.predicted_mean, expected.predicted_mean, rtol=1e-12)


@pytest.mark.parametrize("start", [10, "2000-01-11"])
@pytest.mark.parametrize(
    "dynamic",
    [
        "2000-03-01",
        "2000-03",
        pd.Timestamp("2000-03-01"),
        pd.Timestamp("2000-03-01").to_pydatetime(),
    ],
    ids=["str", "str-month", "timestamp", "datetime"],
)
def test_get_prediction_dynamic_date_with_start(start, dynamic):
    # A dynamic date is the absolute date at which dynamic prediction begins,
    # also when start is not the first observation. A date string was used as
    # an offset relative to start, and a Timestamp or datetime raised.
    rng = np.random.default_rng(20261123)
    index = pd.date_range("2000-01-01", periods=100, freq="D")
    exog = add_constant(rng.standard_normal(100))
    endog = pd.Series(exog @ [1.0, 0.5] + rng.standard_normal(100), index=index)
    res = RecursiveLS(endog, exog).fit()
    loc = 31 + 29
    assert index[loc] == pd.Timestamp("2000-03-01")
    pred = res.get_prediction(start=start, dynamic=dynamic)
    # Static predictions use the coefficients estimated through the previous
    # period, dynamic ones those estimated through the period before loc
    beta = res.filter_results.filtered_state
    expected = np.r_[
        np.sum(exog[10:loc] * beta[:, 9 : loc - 1].T, axis=1),
        exog[loc:] @ beta[:, loc - 1],
    ]
    assert_allclose(pred.predicted_mean, expected, rtol=1e-10)
    pd.testing.assert_index_equal(pred.predicted_mean.index, index[10:])
    # The same as the integer offset relative to start
    offset = res.get_prediction(start=10, dynamic=loc - 10)
    assert_allclose(pred.predicted_mean, offset.predicted_mean, rtol=1e-12)
    assert_allclose(pred.var_pred_mean, offset.var_pred_mean, rtol=1e-12)


def _constrained_prediction_data():
    rng = np.random.default_rng(20261124)
    nobs = 50
    x = np.column_stack([np.ones(nobs), rng.standard_normal((nobs, 2))])
    y = x @ [1.0, 0.5, 0.5] + rng.standard_normal(nobs)
    return y, x


@pytest.mark.parametrize("signal_only", [False, True])
@pytest.mark.parametrize("information_set", ["predicted", "filtered", "smoothed"])
def test_get_prediction_constrained(information_set, signal_only):
    # The predictions held the constraint endog as a second column. With
    # b1 = b2, the model is the regression on const and x1 + x2, so the
    # predictions after the diffuse periods are those of that regression
    y, x = _constrained_prediction_data()
    res = RecursiveLS(y, x, constraints="x1 = x2").fit()
    z = np.column_stack([x[:, 0], x[:, 1] + x[:, 2]])
    ref = RecursiveLS(y, z).fit()
    kwargs = dict(start=10, information_set=information_set, signal_only=signal_only)
    pred = res.get_prediction(**kwargs)
    expected = ref.get_prediction(**kwargs)
    assert_allclose(pred.predicted_mean, expected.predicted_mean, rtol=1e-10)
    assert_allclose(pred.var_pred_mean, expected.var_pred_mean, rtol=1e-10)
    assert_allclose(pred.conf_int(), expected.conf_int(), rtol=1e-10)
    if information_set == "predicted" and not signal_only:
        # The one-step prediction of y_t uses the restricted least squares
        # estimate from the observations before t
        for t in [10, 25, 49]:
            params = OLS(y[:t], z[:t]).fit().params
            assert_allclose(pred.predicted_mean[t - 10], z[t] @ params, rtol=1e-10)
        # The prediction results hold the regression endog only
        names = ["endog", "forecasts", "forecasts_error", "forecasts_error_cov"]
        names += ["obs_intercept", "obs_cov"]
        for name in names:
            # atol: the intercept is zero and forecast errors can be near zero
            assert_allclose(
                getattr(pred.prediction_results, name),
                getattr(expected.prediction_results, name),
                rtol=1e-10,
                atol=1e-12,
            )
        assert_allclose(pred.prediction_results.design, x[10:].T[None], rtol=1e-15)


def test_get_prediction_constrained_pandas():
    # The predictions raised TypeError for pandas data
    y, x = _constrained_prediction_data()
    index = pd.date_range("2000-01-01", periods=y.shape[0], freq="MS")
    endog = pd.Series(y, index=index, name="y")
    exog = pd.DataFrame(x, index=index, columns=["const", "x1", "x2"])
    res = RecursiveLS(endog, exog, constraints="x1 = x2").fit()
    expected = RecursiveLS(y, x, constraints="x1 = x2").fit()
    pred = res.get_prediction(start=10)
    assert_allclose(
        pred.predicted_mean,
        expected.get_prediction(start=10).predicted_mean,
        rtol=1e-12,
    )
    pd.testing.assert_index_equal(pred.predicted_mean.index, index[10:])
    pd.testing.assert_index_equal(pred.summary_frame().index, index[10:])
    predict = res.predict(start=10)
    assert_allclose(predict, pred.predicted_mean, rtol=1e-12)
    pd.testing.assert_index_equal(predict.index, index[10:])


def test_get_prediction_docstring_parameters():
    # The docstring documented extend_model and extend_kwargs, which
    # get_prediction does not take
    import inspect

    from statsmodels.regression.recursive_ls import RecursiveLSResults
    from statsmodels.tools.docstring import NumpyDocString

    func = RecursiveLSResults.get_prediction
    if func.__doc__ is None:
        pytest.skip("No docstrings (python -OO)")
    documented = [param.name for param in NumpyDocString(func.__doc__)["Parameters"]]
    expected = []
    for name, param in inspect.signature(func).parameters.items():
        if param.kind == param.VAR_KEYWORD:
            expected.append("**" + name)
        elif name != "self":
            expected.append(name)
    assert documented == expected


def _clone_data(use_pandas):
    rng = np.random.default_rng(20261221)
    nobs = 70
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = exog @ np.array([1.0, 0.5]) + rng.standard_normal(nobs)
    if use_pandas:
        index = pd.date_range("2000-01-01", periods=nobs, freq="MS")
        endog = pd.Series(endog, index=index, name="y")
        exog = pd.DataFrame(exog, index=index, columns=["const", "x1"])
    return endog, exog


def test_identified_by_last_observation():
    # Only the last observation identifies the coefficient of a dummy for it.
    # The scale, and with it every result, was NaN
    rng = np.random.default_rng(20261231)
    nobs = 20
    dummy = (np.arange(nobs) == nobs - 1).astype(float)
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs), dummy])
    endog = exog @ [1.0, 0.5, 2.0] + rng.standard_normal(nobs)
    ols = OLS(endog, exog).fit()
    mod = RecursiveLS(endog, exog)
    res = mod.fit()

    assert_equal(res.nobs_diffuse, nobs)
    assert_allclose(res.params, ols.params)
    assert_allclose(res.bse, ols.bse)
    assert_allclose(res.scale, ols.scale)
    assert_allclose(res.ssr, ols.ssr)
    assert_equal(res.df_resid, ols.df_resid)
    with mod.ssm.fixed_scale(ols.scale):
        assert_allclose(mod.filter().llf, res.llf)

    # A coefficient that no observation identifies still gives NaN
    collinear = np.column_stack([exog, 2 * exog[:, 1]])
    assert np.isnan(RecursiveLS(endog, collinear).fit().scale)


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("data", ["spector", "break"])
def test_late_identification(data, constrained):
    # A regressor that is zero in the first periods is identified late. The
    # recursive residuals before that were left out of the scale and ssr
    if data == "spector":
        from statsmodels.datasets import spector

        dta = spector.load_pandas()
        endog = dta.endog.to_numpy()
        exog = add_constant(dta.exog).to_numpy()
    else:
        rng = np.random.default_rng(20261231)
        x = rng.standard_normal(60)
        dummy = (np.arange(60) >= 30).astype(float)
        exog = np.column_stack([np.ones(60), x, dummy])
        endog = exog @ [1.0, 2.0, 3.0] + rng.standard_normal(60)
    k_exog = exog.shape[1]

    if constrained:
        # The coefficients of the first two columns are equal
        constraint = np.zeros((1, k_exog))
        constraint[0, :2] = [1, -1]
        transform = np.delete(np.eye(k_exog), 1, axis=1)
        transform[1, 0] = 1
        ols = OLS(endog, exog @ transform).fit()
        params = transform @ ols.params
        bse = np.sqrt(np.diag(transform @ ols.cov_params() @ transform.T))
        mod = RecursiveLS(endog, exog, constraints=(constraint, [0]))
    else:
        ols = OLS(endog, exog).fit()
        params, bse = ols.params, ols.bse
        mod = RecursiveLS(endog, exog)
    res = mod.fit()

    assert res.nobs_diffuse > k_exog
    assert_allclose(res.params, params)
    assert_allclose(res.bse, bse)
    assert_allclose(res.scale, ols.scale)
    assert_allclose(res.ssr, ols.ssr)
    assert_allclose(res.mse_resid, ols.mse_resid)
    # The restricted design of OLS may have no constant
    assert_allclose(res.rsquared, 1 - ols.ssr / ols.centered_tss)
    assert_equal(res.df_resid, ols.df_resid)
    # The concentrated loglikelihood equals that with the scale fixed
    assert_allclose(mod.loglike([]), res.llf)


def test_constraint_filter_llf():
    # The noiseless rows of the constraints had a log(scale) term in the llf
    # of filter and in loglikeobs
    from statsmodels.datasets import stackloss

    dta = stackloss.load_pandas()
    mod = RecursiveLS(
        dta.endog,
        add_constant(dta.exog),
        constraints="AIRFLOW = WATERTEMP",
    )
    llf = mod.loglike([])

    assert_allclose(mod.fit().llf, llf)
    assert_allclose(mod.filter().llf, llf)
    assert_allclose(mod.loglikeobs([]).sum(), llf)
    mod.ssm.set_conserve_memory(MEMORY_NO_FORECAST_COV)
    assert_allclose(mod.filter().llf, llf)


@pytest.mark.parametrize(
    "memory", [MEMORY_NO_FORECAST_COV, MEMORY_CONSERVE]
)
def test_filter_conserve_memory(memory):
    # Filtering with these options raised a ValueError
    rng = np.random.default_rng(20261231)
    exog = np.column_stack([np.ones(30), rng.standard_normal(30)])
    endog = exog @ [1.0, 2.0] + rng.standard_normal(30)
    ols = OLS(endog, exog).fit()
    mod = RecursiveLS(endog, exog)
    llf = mod.filter().llf

    mod.ssm.set_conserve_memory(memory)
    res = mod.filter()

    assert_allclose(res.scale, ols.scale)
    assert_allclose(res.ssr, ols.ssr)
    assert_allclose(res.llf, llf)


def test_constraint_residual_in_diffuse_period():
    # The first observation identifies the intercept, which the constraint
    # fixes, so the constraint has a residual in the diffuse periods. ssr left
    # it out
    rng = np.random.default_rng(20261231)
    dummy = (np.arange(30) >= 10).astype(float)
    exog = np.column_stack([np.ones(30), dummy])
    endog = exog @ [1.0, 2.0] + rng.standard_normal(30)
    # Least squares with the intercept fixed at 2
    ols = OLS(endog - 2, dummy).fit()

    res = RecursiveLS(endog, exog, constraints=([[1, 0]], [2])).fit()

    assert_allclose(res.params, [2, ols.params[0]])
    assert_allclose(res.scale, ols.scale)
    assert_allclose(res.ssr, ols.ssr)
    assert_allclose(res.mse_resid, ols.mse_resid)


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize("constraints", [None, "x1 = 0.4"])
def test_clone(use_pandas, constraints):
    endog, exog = _clone_data(use_pandas)
    mod = RecursiveLS(endog[:60], exog[:60], constraints=constraints)
    res = mod.fit()
    clone = mod.clone(endog[:60], exog=exog[:60])
    assert isinstance(clone, RecursiveLS)
    assert clone.constraints == constraints
    assert_allclose(clone.fit().params, res.params, rtol=1e-12)
    # The constraints of the clone can be changed
    other = mod.clone(endog[:60], exog=exog[:60], constraints=None)
    expected = RecursiveLS(endog[:60], exog[:60]).fit()
    assert_allclose(other.fit().params, expected.params, rtol=1e-12)
    with pytest.raises(ValueError, match="requires specifying a new exogenous"):
        mod.clone(endog[:60])


@pytest.mark.parametrize("use_pandas", [False, True])
def test_append_extend(use_pandas):
    # The coefficients after appending or extending are those of the whole
    # sample. append reruns the recursions on all observations, extend
    # continues them from the end of the sample and keeps its scale.
    endog, exog = _clone_data(use_pandas)
    res = RecursiveLS(endog[:60], exog[:60]).fit()
    full = RecursiveLS(endog, exog).fit()
    for refit in [False, True]:
        appended = res.append(endog[60:], exog=exog[60:], refit=refit)
        assert_allclose(appended.params, full.params, rtol=1e-12)
        assert_allclose(appended.cov_params(), full.cov_params(), rtol=1e-12)
        assert_allclose(appended.llf, full.llf, rtol=1e-12)
        assert_allclose(appended.resid_recursive, full.resid_recursive, atol=1e-12)
    extended = res.extend(endog[60:], exog=exog[60:])
    assert extended.nobs == 10
    assert_allclose(extended.params, full.params, rtol=1e-12)
    assert_allclose(extended.filtered_state, full.filtered_state[:, 60:], rtol=1e-12)
    assert_allclose(
        extended.cov_params(),
        full.cov_params() * res.scale / full.scale,
        rtol=1e-10,
    )
    assert_allclose(
        extended.resid_recursive, full.resid_recursive[60:], rtol=1e-10, atol=1e-12
    )
    # The exog of the forecast periods are the values of the last two
    # observations, whose labels are not those of the forecast periods
    new_exog = np.asarray(exog[-2:])
    assert_allclose(
        extended.forecast(2, exog=new_exog),
        full.forecast(2, exog=new_exog),
        rtol=1e-12,
    )
    if use_pandas:
        pd.testing.assert_index_equal(appended.fittedvalues.index, endog.index)
        pd.testing.assert_index_equal(extended.fittedvalues.index, endog.index[60:])


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize("constraints", [None, "x1 = 0.4"])
def test_apply(use_pandas, constraints):
    endog, exog = _clone_data(use_pandas)
    res = RecursiveLS(endog[:60], exog[:60], constraints=constraints).fit()
    expected = RecursiveLS(endog[10:], exog[10:], constraints=constraints).fit()
    for refit in [False, True]:
        applied = res.apply(endog[10:], exog=exog[10:], refit=refit)
        assert_allclose(applied.params, expected.params, rtol=1e-12)
        assert_allclose(applied.cov_params(), expected.cov_params(), rtol=1e-12)
        assert_allclose(applied.llf, expected.llf, rtol=1e-12)
    with pytest.raises(TypeError, match="fit_kwargs must be empty"):
        res.apply(endog[10:], exog=exog[10:], fit_kwargs={"disp": False})


@pytest.mark.parametrize("use_pandas", [False, True])
def test_simulate_exog(use_pandas):
    # Without shocks, a simulation from the last predicted state with the
    # exog of the new periods is the forecast
    endog, exog = _clone_data(use_pandas)
    res = RecursiveLS(endog[:60], exog[:60]).fit()
    expected = res.forecast(3, exog=exog[60:63])
    sim = res.simulate(
        3,
        anchor="end",
        exog=exog[60:63],
        measurement_shocks=np.zeros((3, 1)),
        initial_state=res.predicted_state[:, -1],
    )
    assert_allclose(np.asarray(sim).ravel(), np.asarray(expected), rtol=1e-12)
    if use_pandas:
        pd.testing.assert_index_equal(sim.index, endog.index[60:63])
    # With shocks, the mean and the variance of many simulations are those of
    # the forecasts
    sims = res.simulate(
        3,
        anchor="end",
        exog=exog[60:63],
        repetitions=20000,
        rng=np.random.default_rng(20261221),
    )
    sims = np.asarray(sims).reshape(3, -1)
    forecast = res.get_forecast(3, exog=exog[60:63])
    se = np.sqrt(np.asarray(forecast.var_pred_mean))
    assert_allclose(sims.mean(axis=1), np.asarray(expected), atol=0.05 * se.max())
    assert_allclose(sims.std(axis=1), se, rtol=0.03)


def test_append_extend_constraints():
    endog, exog = _clone_data(False)
    res = RecursiveLS(endog[:60], exog[:60], constraints="x1 = 0.4").fit()
    with pytest.raises(NotImplementedError, match="append observations"):
        res.append(endog[60:], exog=exog[60:])
    with pytest.raises(NotImplementedError, match="extend the results"):
        res.extend(endog[60:], exog=exog[60:])


@pytest.mark.parametrize("use_pandas", [False, True])
@pytest.mark.parametrize("constraints", [None, "x1 = 0.4"])
@pytest.mark.parametrize("anchor", ["start", 30, 57, "end"])
def test_simulate_moments(use_pandas, constraints, anchor):
    # From the anchor on, the coefficients are those predicted there, so the
    # simulations have the mean x_t' a and the variance scale + x_t' P x_t,
    # where a and P are the predicted state and its covariance at the anchor.
    # Without constraints these are the moments of the dynamic predictions
    # and of the forecasts. Simulations that go past the end of the sample
    # use the exog of the new periods.
    endog, exog = _clone_data(use_pandas)
    res = RecursiveLS(endog[:60], exog[:60], constraints=constraints).fit()
    iloc = {"start": 0, "end": 60}.get(anchor, anchor)
    nsim = 6
    new = exog[60 : iloc + nsim] if iloc + nsim > 60 else None
    sims = res.simulate(
        nsim, anchor=anchor, exog=new, repetitions=5000, rng=np.random.default_rng(0)
    )
    if use_pandas:
        index = endog.index[iloc : iloc + nsim]
        pd.testing.assert_index_equal(sims.index, index)
    sims = np.asarray(sims).reshape(nsim, -1)
    x = np.asarray(exog)[iloc : iloc + nsim]
    a = res.predicted_state[:, iloc]
    cov = res.predicted_state_cov[:, :, iloc]
    mean = x @ a
    var = res.scale + np.einsum("ti,ij,tj->t", x, cov, x)
    assert_allclose(sims.mean(axis=1), mean, atol=0.05 * np.sqrt(var.max()))
    assert_allclose(sims.var(axis=1), var, rtol=0.07)
    if constraints is not None:
        # The coefficient of x1 is 0.4 in all simulations after the start
        if iloc > 0:
            assert_allclose(cov[1], 0, atol=1e-10)
            assert_allclose(a[1], 0.4, rtol=1e-10)
        return
    if iloc == 60:
        pred = res.get_forecast(nsim, exog=new)
    elif iloc > 0:
        pred = res.get_prediction(
            start=iloc, end=iloc + nsim - 1, dynamic=0, exog=new
        )
    else:
        return
    assert_allclose(np.asarray(pred.predicted_mean), mean, rtol=1e-10)
    assert_allclose(np.asarray(pred.var_pred_mean), var, rtol=1e-10)


@pytest.mark.parametrize("exog", [np.ones(10), np.arange(10.0)])
def test_rsquared_zero_endog(exog):
    res = RecursiveLS(np.zeros(10), exog).fit()
    assert res.ssr == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(res.rsquared)


def test_large_units_nist_longley():
    # Certified values of the NIST StRD Longley problem. The regressors
    # range from 100 to 500000 next to the constant, and the estimates were
    # NaN
    data = longley.load_pandas()
    exog = add_constant(data.exog, prepend=False)
    mod = RecursiveLS(data.endog, exog)
    res = mod.fit()
    nist = LongleyResults()

    assert_allclose(res.params, nist.params, rtol=1e-9)
    assert_allclose(res.bse, nist.bse, rtol=1e-9)
    assert_allclose(res.scale, nist.scale, rtol=1e-9)
    assert_allclose(res.ssr, nist.ssr, rtol=1e-9)
    assert_equal(res.nobs_diffuse, exog.shape[1])
    assert_allclose(mod.loglike([]), res.llf)
    assert_allclose(mod.loglikeobs([]).sum(), res.llf)


def _macro_large_units():
    data = macrodata.load_pandas().data
    exog = add_constant(data[["realgdp", "realdpi", "tbilrate"]])
    return data["realcons"], exog


def test_large_units_r():
    # R 4.6.2: lm(realcons ~ realgdp + realdpi + tbilrate) and
    # strucchange::recresid (1.6.0). The estimates differed from OLS by up to
    # 2.8%
    endog, exog = _macro_large_units()
    res = RecursiveLS(endog, exog).fit()

    params = [-173.800367729926421, 0.360472380999185, 0.470063074665790,
              -18.869166201794712]
    bse = [16.9017685483870821, 0.0305733682963809, 0.0404899377865762,
           1.6216880419020514]
    assert_allclose(res.params, params, rtol=1e-9)
    assert_allclose(res.bse, bse, rtol=1e-9)
    assert_allclose(res.scale, 3795.47702604208, rtol=1e-9)
    # The diffuse loglikelihood is the restricted one of lm,
    # logLik(fit, REML=TRUE), less k/2 log(2 pi)
    llf = -1126.7636222695 - 4 / 2 * np.log(2 * np.pi)
    assert_allclose(res.llf, llf, rtol=1e-11)
    recresid = [4.20944607491108, 15.84199817712640, -2.05147747505054,
                -47.64190548821418, 31.32154895385952]
    assert_allclose(res.resid_recursive[[4, 5, 6, 103, 202]], recresid,
                    rtol=1e-9)
    # lm on the first 50 observations
    params_50 = [87.569779094367689, 0.157316360244853, 0.616947512352598,
                 10.021466079895589]
    assert_allclose(res.recursive_coefficients.filtered[:, 49], params_50,
                    rtol=1e-9)


@pytest.mark.parametrize("column, factor", [(1, 1e9), (3, 1e-9), (2, 1e6)])
def test_large_units_invariance(column, factor):
    endog, exog = _macro_large_units()
    units = np.ones(exog.shape[1])
    units[column] = factor
    res = RecursiveLS(endog, exog).fit()
    res_units = RecursiveLS(endog, exog * units).fit()

    d = res.nobs_diffuse
    assert_allclose(res_units.params * units, res.params, rtol=1e-9)
    assert_allclose(res_units.bse * units, res.bse, rtol=1e-9)
    assert_allclose(res_units.cusum, res.cusum, rtol=1e-8)
    assert_allclose(res_units.cusum_squares, res.cusum_squares, rtol=1e-9)
    assert_allclose(res_units.llf_recursive, res.llf_recursive, rtol=1e-10)
    assert_allclose(res_units.llf, res.llf - np.log(factor), rtol=1e-10)
    for name in ["filtered", "smoothed"]:
        value = getattr(res_units.recursive_coefficients, name)
        expected = getattr(res.recursive_coefficients, name)
        assert_allclose(value[:, d:] * units[:, None], expected[:, d:],
                        rtol=1e-8)
        value = getattr(res_units.recursive_coefficients, name + "_cov")
        expected = getattr(res.recursive_coefficients, name + "_cov")
        assert_allclose(value[..., d:] * np.outer(units, units)[..., None],
                        expected[..., d:], rtol=1e-8)


def test_large_units_expanding_ols():
    # The filtered estimates are those of OLS on the expanding sample, also
    # for a year and quarter that identify the coefficients only after the
    # fifth observation
    data = macrodata.load_pandas().data
    exog = add_constant(data[["year", "quarter", "realgdp"]])
    endog = data["realcons"]
    res = RecursiveLS(endog, exog).fit()
    for nobs in [6, 10, 50, len(endog)]:
        res_ols = OLS(endog[:nobs], exog[:nobs]).fit()
        coef = res.recursive_coefficients.filtered[:, nobs - 1]
        cov = res.recursive_coefficients.filtered_cov[..., nobs - 1]
        assert_allclose(coef, res_ols.params, rtol=1e-7)
        assert_allclose(cov / res.scale, res_ols.normalized_cov_params,
                        rtol=1e-7)
    assert_allclose(res.params, res_ols.params, rtol=1e-9)
    assert_allclose(res.fittedvalues[5:], np.sum(
        res.predicted_state[:, 5:-1].T * exog.values[5:], axis=1
    ))


def test_large_units_forecast_extend_apply():
    endog, exog = _macro_large_units()
    res = RecursiveLS(endog, exog).fit()
    first = RecursiveLS(endog[:-5], exog[:-5]).fit()

    res_ols = OLS(endog[:-5], exog[:-5]).fit()
    assert_allclose(first.forecast(5, exog=exog.values[-5:]),
                    res_ols.predict(exog.values[-5:]), rtol=1e-9)

    for name in ["append", "apply"]:
        if name == "apply":
            new = first.apply(endog, exog=exog)
        else:
            new = first.append(endog[-5:], exog=exog[-5:])
        assert_allclose(new.params, res.params, rtol=1e-10)
        assert_allclose(new.bse, res.bse, rtol=1e-10)

    # Twice, and after pickling
    extended = pickle.loads(pickle.dumps(first))
    extended = extended.extend(endog[-5:-3], exog=exog[-5:-3])
    extended = extended.extend(endog[-3:], exog=exog[-3:])
    assert_allclose(extended.params, res.params, rtol=1e-9)
    assert_allclose(extended.filtered_state, res.filtered_state[:, -3:],
                    rtol=1e-9)
    # The scale of the first results is kept
    assert_allclose(extended.cov_params() / first.scale,
                    res.cov_params() / res.scale, rtol=1e-9)


@pytest.mark.parametrize("factor", [1, 1e6])
def test_large_units_constraints(factor):
    endog, exog = _macro_large_units()
    exog = exog * [1, factor, factor, 1]
    constraint = f"realgdp + realdpi = {1 / factor}"
    res = RecursiveLS(endog, exog, constraints=constraint).fit()

    # Substitute the constraint into the regression
    other = exog[["const", "tbilrate"]].copy()
    other["diff"] = exog["realgdp"] - exog["realdpi"]
    res_ols = OLS(endog - exog["realdpi"] / factor, other).fit()
    realgdp = res_ols.params["diff"]
    params = [res_ols.params["const"], realgdp, 1 / factor - realgdp,
              res_ols.params["tbilrate"]]
    bse = res_ols.bse[["const", "diff", "diff", "tbilrate"]]
    assert_allclose(res.params, params, rtol=1e-8)
    assert_allclose(res.bse, bse, rtol=1e-8)
    assert_allclose(res.ssr, res_ols.ssr, rtol=1e-8)


def test_large_units_fixed_coefficient():
    # A coefficient that a constraint determines has a variance of zero
    endog, exog = _macro_large_units()
    res = RecursiveLS(endog, exog, constraints="tbilrate = -20").fit()
    assert_allclose(res.params.iloc[3], -20, rtol=1e-10)
    assert_equal(res.bse.iloc[3], 0)
    assert np.all(res.bse.iloc[:3] > 0)


def test_collinear_not_transformed():
    # Rank deficient regressors are filtered as they are
    endog, exog = _macro_large_units()
    exog["twice"] = 2 * exog["realgdp"]
    assert RecursiveLS(endog, exog)._basis is None


def test_large_units_formula():
    data = macrodata.load_pandas().data
    formula = "realcons ~ realgdp + realdpi + tbilrate"
    res = RecursiveLS.from_formula(formula, data).fit()
    res_ols = OLS.from_formula(formula, data).fit()
    assert_allclose(res.params, res_ols.params, rtol=1e-9)
    assert_allclose(res.bse, res_ols.bse, rtol=1e-9)


@pytest.mark.parametrize("periods", [1, 3])
def test_resid_recursive_labels(periods):
    # a Series with pandas data, also after extending by one observation
    index = pd.period_range("2000-01", periods=30, freq="M")
    rng = np.random.default_rng(0)
    new_exog = pd.DataFrame({"const": 1.0, "x": rng.normal(size=30)}, index=index)
    new_endog = pd.Series(new_exog["x"] + rng.normal(size=30), name="y")
    n = 30 - periods
    res = RecursiveLS(new_endog.iloc[:n], new_exog.iloc[:n]).fit()
    ext = res.extend(new_endog.iloc[n:], exog=new_exog.iloc[n:])
    for r, expected in ((res, index[:n]), (ext, index[n:])):
        assert isinstance(r.resid_recursive, pd.Series)
        pd.testing.assert_index_equal(r.resid_recursive.index, expected)
        assert_allclose(r.resid_recursive, r._results.resid_recursive, rtol=1e-12)
        # the dtype was object with one observation
        assert r.resid.dtype == r.fittedvalues.dtype == float

    res = RecursiveLS(new_endog.to_numpy(), new_exog.to_numpy()).fit()
    assert type(res.resid_recursive) is np.ndarray


@pytest.mark.parametrize(
    "m, critical_values, rtol",
    [
        # The approximation of Edgerton and Wells is for medium and large
        # samples, its error is 2% with 22 recursive residuals
        (22, [0.2588368185, 0.3022069837, 0.3402153657, 0.3848050425, 0.4151722905],
         0.02),
        (42, [0.2008936067, 0.2329794115, 0.2613660483, 0.2948416126, 0.3178376588],
         5e-3),
        (102, [0.1367787924, 0.1576858790, 0.1762444292, 0.1982164751, 0.2133730710],
         6e-4),
        (202, [0.1000226731, 0.1149572347, 0.1282284299, 0.1439609277, 0.1548279278],
         6e-5),
        (402, [0.0723148636, 0.0829294791, 0.0923669190, 0.1035618090, 0.1112996205],
         3e-5),
    ],
)
def test_cusum_squares_critical_values(m, critical_values, rtol):
    # Exact critical values for m recursive residuals, computed in
    # results/generate_results_cusumsq_critical_values.R
    y = np.random.default_rng(0).standard_normal(m + 1)
    res = RecursiveLS(y, np.ones(m + 1)).fit()
    for alpha, expected in zip([0.2, 0.1, 0.05, 0.02, 0.01], critical_values,
                               strict=True):
        lower, upper = res._cusum_squares_significance_bounds(alpha)
        assert_allclose(upper, [expected, 1 + expected], atol=rtol * expected)
        assert_allclose(lower, [-expected, 1 - expected], atol=rtol * expected)
