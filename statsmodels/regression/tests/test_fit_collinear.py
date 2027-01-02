"""
Tests of ``fit_collinear``, the fit without the collinear columns of exog

The results have to be those of a model that is created without the dropped
columns. They are also compared with R's ``lm`` and with the first tests of the
pull request #6935, which added a fit with a pivoted QR.
"""

from __future__ import annotations

from inspect import isfunction
import io
import pickle
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.datasets import longley
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFGeneralizedPoisson,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
import statsmodels.formula.api as smf
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.gam.generalized_additive_model import LogitGam
from statsmodels.genmod import families
from statsmodels.regression.feasible_gls import GLSHet
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
from statsmodels.regression.penalized import TheilGLS
from statsmodels.regression.tests.results import results_fit_collinear as res_r
from statsmodels.robust.scale import HuberScale
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.api import collinear_index
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.sandwich_covariance import cov_hc0
from statsmodels.tools.sm_exceptions import SingularMatrixWarning
from statsmodels.tools.tools import add_constant

# The design has the columns const, x1, x2, x3 = x1 + x2 and x4, so that x3
# is the dropped column.
NAMES = ["const", "x1", "x2", "x3", "x4"]
KEEP = [0, 1, 2, 4]
NAMES_KEPT = ["const", "x1", "x2", "x4"]


@pytest.fixture(scope="module")
def df():
    path = res_r.__file__.replace("results_fit_collinear.py", "fit_collinear_data.csv")
    return pd.read_csv(path)


def _design(df):
    return add_constant(df[["x1", "x2", "x3", "x4"]])


def _check_same(res, ref, rtol=1e-7):
    """Check that res are the results ref of the model without the column"""
    for attr in [
        "params",
        "bse",
        "tvalues",
        "pvalues",
        "fittedvalues",
        "scale",
        "llf",
        "llnull",
        "rsquared",
        "fvalue",
        "f_pvalue",
        "condition_number",
        "prsquared",
        "aic",
        "df_model",
        "df_resid",
        "nobs",
    ]:
        if attr in ("llnull", "prsquared") and isinstance(ref.model, sm.GEE):
            # GEE does not have a likelihood
            continue
        try:
            expected = getattr(ref, attr)
        except (AttributeError, NotImplementedError):
            continue
        actual = getattr(res, attr)
        assert type(actual) is type(expected), attr
        # fitted values that are close to zero have a larger relative error
        atol = 1e-10 if attr == "fittedvalues" else 0
        assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=attr)
    assert_allclose(res.conf_int(), ref.conf_int(), rtol=1e-6)
    assert_allclose(res.cov_params(), ref.cov_params(), rtol=1e-6)


def _normal_data(df):
    return df["y"], _design(df)


def _binary_data(df):
    rng = np.random.default_rng(55)
    prob = 1 / (1 + np.exp(-(0.2 + 0.5 * df["x1"])))
    endog = pd.Series((rng.uniform(size=len(df)) < prob).astype(float), name="yb")
    return endog, _design(df)


def _count_data(df):
    # more observations for the models with additional parameters
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.standard_normal((400, 3)), columns=["x1", "x2", "x4"])
    x.insert(2, "x3", x["x1"] + x["x2"])
    mu = np.exp(1 + 0.3 * x["x1"])
    endog = pd.Series(rng.negative_binomial(2, 2 / (2 + mu)), name="yc", dtype=float)
    return endog, add_constant(x)


def _truncated_data(df):
    endog, exog = _count_data(df)
    keep = endog > 0
    return endog[keep], exog[keep]


def _sigma(nobs):
    idx = np.arange(nobs)
    return 0.5 ** np.abs(idx[:, None] - idx)


def _row_values(nobs):
    return 0.5 + np.arange(nobs) % 7 / 4


def _groups(nobs):
    return np.arange(nobs) // 5


# data, model, arguments of the model by number of observations, arguments of
# fit. Arguments that are not the default have to be used by the new model.
DISP0 = {"disp": 0}
NEWTON = {"disp": 0, "method": "newton"}
MODELS = {
    "ols": (_normal_data, OLS, {}, {}),
    "ols-hc1": (_normal_data, OLS, {}, {"cov_type": "HC1"}),
    "ols-qr": (_normal_data, OLS, {}, {"method": "qr"}),
    "ols-no-const": (_normal_data, OLS, {"hasconst": False}, {}),
    "wls": (_normal_data, WLS, {"weights": _row_values}, {}),
    "gls-diag": (_normal_data, GLS, {"sigma": _row_values}, {}),
    "gls-full": (_normal_data, GLS, {"sigma": _sigma}, {}),
    "glsar-order": (_normal_data, GLSAR, {"rho": 2}, {}),
    "glsar-rho": (_normal_data, GLSAR, {"rho": np.array([0.4])}, {}),
    "quantreg": (
        _normal_data,
        sm.QuantReg,
        {},
        {"q": 0.3, "bandwidth_scale": "resid"},
    ),
    "rlm": (
        _normal_data,
        sm.RLM,
        {"M": sm.robust.norms.TukeyBiweight(c=3.5)},
        {"cov": "H3", "scale_est": HuberScale()},
    ),
    "glm-gamma": (
        _count_data,
        sm.GLM,
        {
            "family": families.Tweedie(var_power=1.5),
            "exposure": _row_values,
            "var_weights": _row_values,
        },
        {"scale": "X2"},
    ),
    "glm-newton": (_binary_data, sm.GLM, {"family": families.Binomial()}, NEWTON),
    "gee": (
        _count_data,
        sm.GEE,
        {"groups": _groups, "family": families.Poisson(), "offset": _row_values},
        {"cov_type": "naive"},
    ),
    "logit": (_binary_data, sm.Logit, {"offset": _row_values}, NEWTON),
    "probit": (_binary_data, sm.Probit, {}, {"cov_type": "HC0", **NEWTON}),
    "mnlogit": (
        lambda df: (_count_data(df)[0].clip(upper=2), _count_data(df)[1]),
        sm.MNLogit,
        {},
        NEWTON,
    ),
    "poisson": (_count_data, sm.Poisson, {"exposure": _row_values}, NEWTON),
    "nb": (_count_data, sm.NegativeBinomial, {"loglike_method": "nb1"}, DISP0),
    "nbp": (_count_data, sm.NegativeBinomialP, {"p": 1}, DISP0),
    "gpoisson": (_count_data, sm.GeneralizedPoisson, {"p": 2}, DISP0),
    "trunc-poisson": (_truncated_data, TruncatedLFPoisson, {}, DISP0),
    "trunc-nbp": (_truncated_data, TruncatedLFNegativeBinomialP, {"p": 1}, DISP0),
    "trunc-gp": (_truncated_data, TruncatedLFGeneralizedPoisson, {"p": 1}, DISP0),
}


@pytest.mark.parametrize("as_pandas", [False, True], ids=["array", "pandas"])
@pytest.mark.parametrize("case", list(MODELS))
def test_same_as_model_without_column(df, case, as_pandas):
    get_data, cls, init_kwds, fit_kwds = MODELS[case]
    endog, exog = get_data(df)
    exog_kept = exog.drop(columns="x3")
    kwds = {k: v(len(endog)) if isfunction(v) else v for k, v in init_kwds.items()}
    if not as_pandas:
        endog, exog, exog_kept = map(np.asarray, (endog, exog, exog_kept))
    mod = cls(endog, exog, **kwds)
    with warnings.catch_warnings():
        # no warning about the collinear columns
        warnings.simplefilter("error", SingularMatrixWarning)
        res = mod.fit_collinear(**fit_kwds)
    ref = cls(endog, exog_kept, **kwds).fit(**fit_kwds)

    _check_same(res, ref)
    assert type(res.model) is cls
    assert res.model is not mod
    assert_equal(res.model.dropped_names, ["x3"])
    # the names of array columns are those of the original model
    assert_equal(res.model.exog_names[:4], NAMES_KEPT)
    assert "x3" not in res.summary().as_text()

    # predict, a DataFrame can have the dropped column
    for func in ["predict", "get_prediction"]:
        if func == "get_prediction" and case in ("rlm", "mnlogit"):
            # not available for RLM, without exog for MNLogit
            continue
        kwds_pred = {k: v[:7] for k, v in kwds.items() if k in ("offset", "exposure")}
        actual = getattr(res, func)(
            exog[:7] if as_pandas else exog_kept[:7], **kwds_pred
        )
        expected = getattr(ref, func)(exog_kept[:7], **kwds_pred)
        if func == "get_prediction":
            actual, expected = actual.summary_frame(), expected.summary_frame()
        assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "case",
    [
        "glm-gamma",
        "glm-newton",
        "gee",
        "logit",
        "probit",
        "mnlogit",
        "poisson",
        "nb",
        "nbp",
        "gpoisson",
    ],
)
def test_margeff(df, case):
    # The dropped column has no marginal effect, as it has no parameter
    get_data, cls, init_kwds, fit_kwds = MODELS[case]
    endog, exog = get_data(df)
    kwds = {k: v(len(endog)) if isfunction(v) else v for k, v in init_kwds.items()}
    # not available with an offset
    kwds.pop("offset", None)
    res = cls(endog, exog, **kwds).fit_collinear(**fit_kwds)
    ref = cls(endog, exog.drop(columns="x3"), **kwds).fit(**fit_kwds)
    for at in ["overall", "mean"]:
        actual, expected = res.get_margeff(at=at), ref.get_margeff(at=at)
        assert len(actual.margeff) == 3
        assert_allclose(actual.margeff, expected.margeff, rtol=1e-6)
        assert_allclose(actual.margeff_se, expected.margeff_se, rtol=1e-6)
        frame = actual.summary_frame()
        names = frame.index.get_level_values(-1)
        assert_equal(list(names.unique()), ["x1", "x2", "x4"])
        assert_equal(list(frame.index), list(expected.summary_frame().index))


@pytest.mark.parametrize("cls", [sm.GLM, sm.Poisson, TruncatedLFPoisson])
def test_names_of_offset_and_exposure(df, cls):
    endog, exog = _truncated_data(df)
    kwds = {} if cls is not sm.GLM else {"family": families.Poisson()}
    for name in ["offset", "exposure"]:
        values = _row_values(len(endog))
        kwds[name] = pd.Series(values, index=endog.index, name=f"my_{name}")
    res = cls(endog, exog, **kwds).fit_collinear(disp=0)
    assert res.model.offset_name == "my_offset"
    assert res.model.exposure_name == "my_exposure"
    for text in [res.summary().as_text(), res.summary2().as_text()]:
        assert "my_offset" in text
        assert "my_exposure" in text

    # neither was given
    del kwds["offset"], kwds["exposure"]
    res = cls(endog, exog, **kwds).fit_collinear(disp=0)
    assert res.model.offset_name is None
    assert res.model.exposure_name is None


@pytest.mark.parametrize("cls", [OLS, sm.GLM])
def test_missing_rows_and_groups(df, cls):
    # groups for the covariance have the rows that the model drops
    data = _design(df).assign(y=df["y"])
    data.loc[[3, 40], "y"] = np.nan
    kwds = {"cov_type": "cluster", "cov_kwds": {"groups": pd.Series(_groups(len(df)))}}
    formula = "y ~ x1 + x2 + x3 + x4"
    res = cls.from_formula(formula, data).fit_collinear(**kwds)
    ref = cls.from_formula(formula.replace("+ x3 ", ""), data).fit(**kwds)
    _check_same(res, ref)
    assert_equal(list(res.fittedvalues.index), list(ref.fittedvalues.index))

    mod = cls(data["y"], data[NAMES], missing="drop")
    _check_same(mod.fit_collinear(**kwds), ref)


@pytest.mark.parametrize("as_pandas", [False, True], ids=["array", "pandas"])
def test_missing_rows_mnlogit(df, as_pandas):
    # MNLogit keeps the endog that it was created with, for its categories
    get_data, cls, _, fit_kwds = MODELS["mnlogit"]
    endog, exog = get_data(df)
    exog.loc[[3, 40], "x1"] = np.nan
    exog.loc[70, "x4"] = np.nan
    exog_kept = exog.drop(columns="x3")
    if as_pandas:
        endog = endog.map({0: "none", 1: "one", 2: "more"})
    else:
        endog, exog, exog_kept = map(np.asarray, (endog, exog, exog_kept))
    mod = cls(endog, exog, missing="drop")
    assert len(mod.data.orig_endog) == len(mod.data.orig_exog) == len(endog) - 3
    res = mod.fit_collinear(**fit_kwds)
    ref = cls(endog, exog_kept, missing="drop").fit(**fit_kwds)
    _check_same(res, ref)
    assert_equal(res.model._ynames_map, ref.model._ynames_map)
    if as_pandas:
        index = exog.index.delete([3, 40, 70])
        assert_equal(list(mod.data.orig_endog.index), list(index))
        with option_context("future.pandas_predict", True):
            assert_equal(list(res.predict().index), list(index))


def test_functions_of_results(df):
    # functions that use the design matrix of the model of the results
    res = OLS(df["y"], _design(df)).fit_collinear()
    ref = OLS(df["y"], _design(df)[NAMES_KEPT]).fit()
    small = OLS(df["y"], _design(df)[["const", "x1"]]).fit()
    for func in [
        lambda r: r.get_influence().summary_frame(),
        lambda r: OLSInfluence(r).dfbetas,
        cov_hc0,
        lambda r: linear_reset(r, test_type="princomp").pvalue,
        lambda r: anova_lm(small, r).iloc[1],
        lambda r: r.compare_lm_test(small),
        lambda r: r.get_robustcov_results("HC3").bse,
        lambda r: r.t_test("x1 = x4", future_shape=True).pvalue,
        lambda r: r.f_test("(x1 = 1), (x4 = x2)").pvalue,
        lambda r: r.wald_test_terms(scalar=True).table,
    ]:
        assert_allclose(func(res), func(ref), rtol=1e-8)
    # the model can be used for other fits
    assert_allclose(
        res.model.fit_regularized(alpha=0.1).params,
        ref.model.fit_regularized(alpha=0.1).params,
        rtol=1e-8,
    )


def test_implicit_constant(df):
    # The dummies span the constant and precede it
    exog = pd.DataFrame(np.eye(3)[np.arange(len(df)) % 3], columns=["d0", "d1", "d2"])
    exog["x1"] = df["x1"]
    ref = OLS(df["y"], exog).fit(cov_type="HC1")
    res = OLS(df["y"], exog.assign(const=1.0)).fit_collinear(cov_type="HC1")
    assert_equal(res.model.dropped_names, ["const"])
    assert_equal(res.model.k_constant, 1)
    _check_same(res, ref)


def test_formula(df):
    mod = smf.ols("y ~ x1 + x2 + I(x1 + x2) + x4", df)
    res = mod.fit_collinear()
    ref = smf.ols("y ~ x1 + x2 + x4", df).fit()
    _check_same(res, ref)
    assert_equal(res.model.dropped_names, ["I(x1 + x2)"])
    assert_equal(list(res.params.index), ["Intercept", "x1", "x2", "x4"])
    # the original model is not changed, the new one has no formula
    assert hasattr(mod, "formula")
    assert not hasattr(res.model, "formula")
    assert getattr(res.model.data, "formula", None) is None
    res2 = smf.ols("y ~ x1 + x2 + x4", df).fit_collinear()
    _check_same(res2, ref)
    assert not hasattr(res2.model, "formula")
    assert_equal(res2.model.dropped_names, [])


def test_predict_columns(df):
    exog = _design(df)
    res = OLS(df["y"], exog).fit_collinear()
    expected = np.asarray(OLS(df["y"], exog[NAMES_KEPT]).fit().fittedvalues)
    # columns by name, for a row and in any order
    assert_allclose(res.predict(exog[NAMES[::-1]]), expected, rtol=1e-10)
    assert_allclose(res.predict(exog.iloc[1]), expected[1:2], rtol=1e-10)
    # Without the constant, the data have as many columns as the model
    for bad in [df[["x1", "x2", "x3", "x4"]], exog.iloc[1, 1:]]:
        with pytest.raises(ValueError, match=r"does not have the columns \['const'\]"):
            res.predict(bad)
        with pytest.raises(ValueError, match=r"does not have the columns \['const'\]"):
            res.get_prediction(bad)
    # an array has no names
    x = np.asarray(exog)
    assert_allclose(res.predict(x[:, KEEP]), expected, rtol=1e-10)
    with pytest.raises(ValueError, match=r"has 5 columns.*dropped columns \['x3'\]"):
        res.predict(x)
    # NegativeBinomial uses the dispersion parameter for an additional column
    endog, exog_c = _count_data(df)
    res_nb = sm.NegativeBinomial(endog, exog_c.to_numpy()).fit_collinear(disp=0)
    for bad in [exog_c, exog_c.to_numpy()[0]]:
        with pytest.raises(ValueError, match="has 5 columns"):
            res_nb.predict(bad)

    # the names are known without the data
    res.remove_data()
    assert_allclose(res.predict(exog), expected, rtol=1e-10)
    with pytest.raises(ValueError, match=r"does not have the columns \['const'\]"):
        res.predict(df[["x1", "x2", "x3", "x4"]])


def test_predict_one_column(df):
    # 1-d exog has the rows
    exog = pd.DataFrame({"x1": df["x1"], "x2": 2 * df["x1"]})
    res = OLS(df["y"], exog).fit_collinear()
    assert_equal(res.model.dropped_names, ["x2"])
    for x in [df["x1"], df["x1"].to_numpy(), exog]:
        assert_allclose(res.predict(x), res.fittedvalues, rtol=1e-12)
        if x is not exog:
            # 1-d exog of the model
            res1 = OLS(df["y"], x).fit_collinear()
            assert_equal(res1.model.dropped_names, [])
            assert_allclose(res1.params, res.params, rtol=1e-12)


def test_small_variation(df):
    # the times differ by less than a minute, which is the rule of the docstring
    time = 1.79e9 + np.arange(len(df)) % 60
    exog = add_constant(pd.DataFrame({"time": time}))
    assert_equal(OLS(df["y"], exog).fit_collinear().model.dropped_names, ["time"])
    exog["time"] -= exog["time"].mean()
    assert_equal(OLS(df["y"], exog).fit_collinear().model.dropped_names, [])


def test_duplicate_names(df):
    exog = _design(df)[["const", "x1", "x1", "x2"]]
    res = OLS(df["y"], exog).fit_collinear()
    _check_same(res, OLS(df["y"], _design(df)[["const", "x1", "x2"]]).fit())
    assert_equal(res.model.dropped_names, ["x1"])
    with pytest.raises(ValueError, match="has 4 columns"):
        res.predict(exog)


@pytest.mark.parametrize("remove_data", [False, True])
def test_pickle(df, remove_data):
    res = smf.ols("y ~ x1 + x2 + x3 + x4", df).fit_collinear()
    exog = _design(df).rename(columns={"const": "Intercept"})
    buffer = io.BytesIO()
    res.save(buffer, remove_data=remove_data)
    buffer.seek(0)
    res2 = pickle.load(buffer)
    assert_allclose(res2.params, res.params, rtol=0)
    assert_equal(res2.model.dropped_names, ["x3"])
    assert_allclose(res2.predict(exog), res.predict(exog), rtol=0)


def _check_r(res, ref, rtol=1e-9):
    # R has NaN for the dropped columns
    keep = ~np.isnan(ref["params"])
    assert_equal(np.flatnonzero(keep).size, ref["rank"])
    for attr in ["params", "bse", "tvalues", "pvalues", "conf_int"]:
        value = getattr(res, attr)
        value = value() if callable(value) else value
        assert_allclose(value, np.asarray(ref[attr])[keep], rtol=rtol, err_msg=attr)
    cov = np.asarray(ref["cov_params"])[np.ix_(keep, keep)]
    assert_allclose(res.cov_params(), cov, rtol=rtol)
    assert_equal(res.df_resid, ref["df_resid"])
    assert_equal(res.df_model, ref["rank"] - 1)
    assert_allclose(np.sqrt(res.scale), ref["sigma"], rtol=rtol)
    assert_allclose(res.rsquared, ref["rsquared"], rtol=rtol)
    assert_allclose(res.rsquared_adj, ref["rsquared_adj"], rtol=rtol)
    assert_allclose(res.fvalue, ref["fvalue"], rtol=rtol)
    assert_allclose(res.llf, ref["llf"], rtol=rtol)
    # R counts the error variance as a parameter in the information criteria
    assert_allclose(res.aic, ref["aic"] - 2, rtol=rtol)
    assert_allclose(res.bic, ref["bic"] - np.log(res.nobs), rtol=rtol)


def test_r_ols(df):
    res = OLS(df["y"], _design(df)).fit_collinear()
    _check_r(res, res_r.ols_collinear)
    new = pd.DataFrame(
        {
            "const": 1.0,
            "x1": [1, 2, -0.5],
            "x2": [0.5, 0.1, 0.3],
            "x3": [1.5, 2.1, -0.2],
            "x4": [0, 1, 0.5],
        }
    )
    assert_allclose(res.predict(new), res_r.ols_collinear["predict"], rtol=1e-10)
    pred = res.get_prediction(new)
    assert_allclose(pred.se_mean, res_r.ols_collinear["predict_se"], rtol=1e-9)


def test_r_wls(df):
    res = WLS(df["y"], _design(df), weights=df["w"]).fit_collinear()
    _check_r(res, res_r.wls_collinear)


def test_r_reordered(df):
    # x1 is dropped if x3 is before x1
    exog = _design(df)[["const", "x3", "x2", "x1", "x4"]]
    res = OLS(df["y"], exog).fit_collinear()
    assert_equal(res.model.dropped_names, ["x1"])
    _check_r(res, res_r.ols_reordered)


def test_r_dummies(df):
    res = OLS(df["yd"], add_constant(df[["d1", "d2", "d3", "z"]])).fit_collinear()
    assert_equal(res.model.dropped_names, ["d3"])
    _check_r(res, res_r.ols_dummies)


def test_r_empty_cell(df):
    mod = smf.ols("yb ~ C(a) * C(b)", df)
    res = mod.fit_collinear()
    # the last interaction
    assert_equal(res.model.dropped_names, [mod.exog_names[-1]])
    _check_r(res, res_r.ols_empty_cell)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_scale_invariance(df, scale):
    # x3 is the sum of columns in different units
    exog = np.asarray(_design(df)).copy()
    exog[:, 1] *= scale
    exog[:, 3] = exog[:, 1] / scale + exog[:, 2]
    res = OLS(df["y"], exog).fit_collinear()
    assert_equal(res.model.dropped_names, ["x3"])
    # not collinear in any units
    exog[:, 3] += df["x4"] ** 2
    assert_equal(OLS(df["y"], exog).fit_collinear().model.dropped_names, [])


@pytest.mark.parametrize(
    "order, dropped",
    [
        ([0, 1, 2, 3, 4], "x3"),
        ([0, 3, 2, 1, 4], "x1"),
        ([0, 2, 3, 1, 4], "x1"),
        ([0, 3, 1, 2, 4], "x2"),
        ([4, 3, 1, 2, 0], "x2"),
    ],
)
def test_column_order(df, order, dropped):
    # The last column of a dependency is dropped, the model is the same
    exog = _design(df)
    base = OLS(df["y"], exog).fit_collinear()
    exog = exog.iloc[:, order]
    res = OLS(df["y"], exog).fit_collinear()
    assert_equal(res.model.dropped_names, [dropped])
    assert_equal(list(collinear_index(exog)[0]), [dropped])
    assert_allclose(res.fittedvalues, base.fittedvalues, rtol=1e-10)
    assert_equal(res.df_resid, base.df_resid)
    assert_allclose(res.scale, base.scale, rtol=1e-10)


def test_collinear_tol(df):
    exog = _design(df)
    noise = np.random.default_rng(987).standard_normal(len(df))
    resid = noise - np.asarray(OLS(noise, exog[NAMES_KEPT[:3]]).fit().fittedvalues)
    # the norm of the residuals of x3 relative to the norm of x3
    size = np.linalg.norm(resid) / np.linalg.norm(exog["x3"])

    def dropped(relative_norm, **kwds):
        near = exog.assign(x3=exog["x3"] + relative_norm / size * noise)
        return OLS(df["y"], near).fit_collinear(**kwds).model.dropped_names

    # the default is 1e-7
    assert_equal(dropped(0.9e-7), ["x3"])
    assert_equal(dropped(1.1e-7), [])
    assert_equal(dropped(0.9e-7, collinear_tol=1e-8), [])
    assert_equal(dropped(1.1e-7, collinear_tol=1e-6), ["x3"])

    mod = OLS(df["y"], exog)
    for bad in [-1.0, np.nan]:
        with pytest.raises(ValueError, match="collinear_tol must be non-negative"):
            mod.fit_collinear(collinear_tol=bad)
    with pytest.raises(TypeError, match="collinear_tol"):
        mod.fit_collinear(collinear_tol="a")


def test_tol_of_fit(df):
    # tol is the convergence tolerance of fit
    endog, exog = _binary_data(df)
    mod = sm.GLM(endog, exog, family=families.Binomial())
    res = mod.fit_collinear(tol=1.0)
    assert_equal(res.model.dropped_names, ["x3"])
    assert res.fit_history["iteration"] < mod.fit_collinear().fit_history["iteration"]


def test_all_columns_collinear(df):
    with pytest.raises(ValueError, match="All columns of exog are collinear"):
        OLS(df["y"], np.zeros((len(df), 3))).fit_collinear()


def test_zero_weights_use_whitened_design(df):
    # x5 differs from x4 only in observations with zero weight
    w = df["w"].to_numpy().copy()
    w[:6] = 0.0
    exog = _design(df).assign(x5=df["x4"])
    exog.loc[:5, "x5"] += 3.0
    assert_equal(list(collinear_index(exog)[0]), ["x3"])
    res = WLS(df["y"], exog, weights=w).fit_collinear()
    assert_equal(res.model.dropped_names, ["x3", "x5"])
    ref = WLS(df["y"], exog[NAMES_KEPT], weights=w).fit()
    with np.errstate(divide="ignore"):
        # llf has the log of the weights
        _check_same(res, ref)


def test_gls_init_keys(df):
    # cholsigmainv is derived from sigma and not an argument
    mod = GLS(df["y"], _design(df), sigma=1 / df["w"])
    assert "cholsigmainv" not in mod._get_init_kwds()


def test_array_names(df):
    # names that the user has given to the columns of an array
    mod = OLS(df["y"], np.asarray(_design(df)))
    mod.exog_names[:] = ["one", "age", "educ", "both", "income"]
    res = mod.fit_collinear()
    assert_equal(res.model.dropped_names, ["both"])
    assert_equal(list(res.params.index), ["one", "age", "educ", "income"])


def test_not_supported():
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal((40, 2)))
    exog = np.column_stack((exog, exog[:, 1]))
    y = rng.standard_normal(40)
    count = rng.poisson(2, 40)
    binary = (count > 1).astype(float)
    level = np.arange(40) % 3
    groups = np.arange(40) % 4
    smoother = BSplines(rng.uniform(size=(40, 1)), df=[5], degree=[3])
    with pytest.warns(FutureWarning, match="GLSHet is deprecated"):
        mod_het = GLSHet(y, exog, exog_var=exog)
    for mod in [
        TheilGLS(y, exog, r_matrix=np.eye(4)[1:]),
        mod_het,
        sm.MixedLM(y, exog, groups=groups),
        sm.OrdinalGEE(level, exog[:, 1:], groups=groups),
        sm.NominalGEE(level, exog, groups=groups),
        sm.ZeroInflatedPoisson(count, exog),
        HurdleCountModel(count, exog),
        GLMGam(y, exog, smoother=smoother, alpha=1.0),
        LogitGam(binary, smoother, 1.0),
        sm.tsa.SARIMAX(y, exog=exog[:, 1:]),
    ]:
        name = type(mod).__name__
        with pytest.raises(NotImplementedError, match=f"implemented for {name}"):
            mod.fit_collinear()


# The first tests of the pull request #6935 for fit(method="qr-pivot")


def test_collinear_data_pr6935():
    # x, x ** 2 and x + x ** 2 with the constant
    rng = np.random.default_rng(9876789)
    x = np.linspace(0, 10, 100)
    exog = add_constant(np.column_stack((x, x**2, x + x**2)))
    y = exog @ [1, 0.1, 10, 0] + rng.normal(size=100)
    res = OLS(y, exog).fit_collinear()
    assert_equal(res.model.dropped_names, ["x3"])
    ref = OLS(y, exog[:, :3]).fit(method="qr")
    assert_allclose(res.params, ref.params, rtol=1e-8)
    assert_allclose(res.pvalues, ref.pvalues, rtol=1e-6)
    assert_equal(res.df_model, 2)
    assert_equal(res.df_resid, 97)


def test_longley_full_rank():
    # ill conditioned but not collinear, so that nothing is dropped
    data = longley.load()
    exog = add_constant(data.exog, prepend=False)
    res = OLS(data.endog, exog).fit_collinear()
    ref = OLS(data.endog, exog).fit(method="qr")
    assert_equal(res.model.dropped_names, [])
    assert_allclose(res.params, ref.params, rtol=1e-10)
    assert_allclose(res.bse, ref.bse, rtol=1e-10)
    assert_allclose(res.eigenvals, ref.eigenvals, rtol=1e-7)


def test_default_fit_warning_names_columns(df):
    mod = OLS(df["y"], _design(df))
    with pytest.warns(SingularMatrixWarning, match="columns x3 are collinear"):
        mod.fit()
    mod = WLS(df["y"], _design(df), weights=df["w"])
    with pytest.warns(SingularMatrixWarning, match="fit_collinear"):
        mod.fit(method="qr")
