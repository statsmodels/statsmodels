"""
Tests of ``fit_collinear``, the fit without the collinear columns of exog

The model with the collinear columns is compared with the model that is
estimated without the dropped columns, with R's ``lm`` and with the first
tests of the pull request #6935 that added a fit with a pivoted QR.
"""

from __future__ import annotations

import io
import pickle
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.datasets import longley
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
from statsmodels.formula.api import ols
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.gam.generalized_additive_model import LogitGam
from statsmodels.genmod import families
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
from statsmodels.regression.penalized import TheilGLS
from statsmodels.regression.tests.results import results_fit_collinear as res_r
from statsmodels.robust.scale import HuberScale
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.api import collinear_index
from statsmodels.tools.sm_exceptions import SingularMatrixWarning, ValueWarning
from statsmodels.tools.tools import add_constant

# The design has the columns const, x1, x2, x3 = x1 + x2 and x4, so that x3
# is the dropped column.
KEEP = np.array([0, 1, 2, 4])
DROP = 3
NAMES = ["const", "x1", "x2", "x3", "x4"]


@pytest.fixture(scope="module")
def df():
    path = res_r.__file__.replace("results_fit_collinear.py", "fit_collinear_data.csv")
    return pd.read_csv(path)


def _design(df, as_pandas):
    exog = add_constant(df[["x1", "x2", "x3", "x4"]])
    return exog if as_pandas else np.asarray(exog)


def _models(df, kind, as_pandas):
    """The model with a collinear exog and its model without the column"""
    nobs = len(df)
    exog = _design(df, as_pandas)
    exog_kept = exog.drop(columns="x3") if as_pandas else exog[:, KEEP]
    y = df["y"] if as_pandas else df["y"].to_numpy()
    w = df["w"].to_numpy()
    idx = np.arange(nobs)
    if kind == "ols":
        return OLS(y, exog), OLS(y, exog_kept)
    if kind == "wls":
        return WLS(y, exog, weights=w), WLS(y, exog_kept, weights=w)
    if kind == "gls_diag":
        return GLS(y, exog, sigma=1 / w), GLS(y, exog_kept, sigma=1 / w)
    if kind == "gls_full":
        sigma = 0.5 ** np.abs(idx[:, None] - idx[None, :])
        return GLS(y, exog, sigma=sigma), GLS(y, exog_kept, sigma=sigma)
    raise ValueError(kind)


KINDS = ["ols", "wls", "gls_diag", "gls_full"]

# attributes of the results with a value for the model, that are those of the
# model without the dropped columns
SCALARS = [
    "scale",
    "df_model",
    "df_resid",
    "nobs",
    "rsquared",
    "rsquared_adj",
    "fvalue",
    "f_pvalue",
    "llf",
    "aic",
    "bic",
    "ssr",
    "ess",
    "centered_tss",
    "uncentered_tss",
    "mse_model",
    "mse_resid",
    "mse_total",
    "condition_number",
]
ROWS = ["fittedvalues", "resid", "wresid"]
EIGENVALS = ["eigenvals"]


def _check_equivalent(res, ref, rtol=1e-9):
    """Check that res is the results of ref with NaN for the dropped column"""
    aliased = np.zeros(5, dtype=bool)
    aliased[DROP] = True
    assert_array_equal(res.aliased, aliased)
    assert_equal(res.aliased_names, ["x3"])
    assert_array_equal(res.keep_index, KEEP)
    assert_equal(res.rank, 4)

    # estimates, NaN for the dropped column
    for attr in ["params", "bse", "tvalues", "pvalues"]:
        value = np.asarray(getattr(res, attr))
        assert np.isnan(value[DROP])
        assert_allclose(value[KEEP], np.asarray(getattr(ref, attr)), rtol=rtol)
    ci = np.asarray(res.conf_int())
    assert np.isnan(ci[DROP]).all()
    assert_allclose(ci[KEEP], np.asarray(ref.conf_int()), rtol=rtol)
    cov = np.asarray(res.cov_params())
    assert np.isnan(cov[DROP]).all()
    assert np.isnan(cov[:, DROP]).all()
    assert_allclose(
        cov[KEEP[:, None], KEEP], np.asarray(ref.cov_params()), rtol=rtol
    )
    ncp = np.asarray(res.normalized_cov_params)
    assert np.isnan(ncp[DROP]).all()
    assert_allclose(
        ncp[KEEP[:, None], KEEP], np.asarray(ref.normalized_cov_params), rtol=rtol
    )

    # the model
    for attr in SCALARS:
        if hasattr(ref, attr):
            assert_allclose(getattr(res, attr), getattr(ref, attr), rtol=rtol)
    for attr in ROWS:
        assert_allclose(
            np.asarray(getattr(res, attr)),
            np.asarray(getattr(ref, attr)),
            rtol=rtol,
            # the residuals of the model are small compared with the data
            atol=1e-12,
        )
    for attr in EIGENVALS:
        assert_allclose(getattr(res, attr), getattr(ref, attr), rtol=rtol)
    assert_equal(res.cov_type, ref.cov_type)
    assert_equal(res.use_t, ref.use_t)


COV_TYPES = ["nonrobust", "HC1", "cluster"]


def _fit_kwds(cov_type, nobs):
    if cov_type == "cluster":
        groups = np.arange(nobs) % 12
        return {"cov_type": "cluster", "cov_kwds": {"groups": groups}}
    return {"cov_type": cov_type}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("as_pandas", [False, True], ids=["array", "pandas"])
@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_equivalent_to_model_without_column(df, kind, as_pandas, cov_type):
    mod, mod_kept = _models(df, kind, as_pandas)
    kwds = _fit_kwds(cov_type, len(df))
    with warnings.catch_warnings():
        # no warning for the dropped column
        warnings.simplefilter("error", SingularMatrixWarning)
        res = mod.fit_collinear(**kwds)
    ref = mod_kept.fit(**kwds)
    _check_equivalent(res, ref)

    if as_pandas:
        assert isinstance(res.params, pd.Series)
        assert_equal(list(res.params.index), NAMES)
        assert_equal(list(res.bse.index), NAMES)
        assert isinstance(res.cov_params(), pd.DataFrame)
        assert_equal(list(res.cov_params().index), NAMES)
        assert_equal(list(res.conf_int().index), NAMES)


@pytest.mark.parametrize("kind", ["ols", "wls"])
@pytest.mark.parametrize("cov_type", ["HC0", "HC1", "HC2", "HC3"])
def test_hc_attributes(df, kind, cov_type):
    mod, mod_kept = _models(df, kind, False)
    res = mod.fit_collinear(cov_type=cov_type)
    ref = mod_kept.fit(cov_type=cov_type)
    for name in ["HC0_se", "HC1_se", "HC2_se", "HC3_se"]:
        value = getattr(res, name)
        assert np.isnan(value[DROP])
        assert_allclose(value[KEEP], getattr(ref, name), rtol=1e-9)
    for name in ["cov_HC0", "cov_HC1", "cov_HC2", "cov_HC3"]:
        value = getattr(res, name)
        assert np.isnan(value[DROP]).all()
        assert_allclose(value[KEEP[:, None], KEEP], getattr(ref, name), rtol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("as_pandas", [False, True], ids=["array", "pandas"])
def test_predict(df, kind, as_pandas):
    mod, mod_kept = _models(df, kind, as_pandas)
    res = mod.fit_collinear()
    ref = mod_kept.fit()
    exog = _design(df, as_pandas)
    new = exog.iloc[:7] if as_pandas else exog[:7]
    new_kept = np.asarray(new)[:, KEEP]
    pred = res.predict(new)
    assert_allclose(np.asarray(pred), np.asarray(ref.predict(new_kept)), rtol=1e-10)
    # the model's exog
    assert_allclose(np.asarray(res.predict()), np.asarray(ref.predict()), rtol=1e-10)
    # rows that are not in the span of the kept columns use the kept columns
    off = np.array([[1.0, 1.0, 1.0, 9.0, 0.5]])
    assert_allclose(
        np.asarray(res.predict(pd.DataFrame(off, columns=NAMES) if as_pandas else off)),
        np.asarray(ref.predict(off[:, KEEP])),
        rtol=1e-10,
    )

    # get_prediction has the weights of WLS and GLS in the variance of an
    # observation
    kw = {}
    if kind == "wls":
        kw["weights"] = np.ones(7)
    pred = res.get_prediction(new, **kw)
    pred_ref = ref.get_prediction(new_kept, **kw)
    assert_allclose(pred.predicted_mean, pred_ref.predicted_mean, rtol=1e-10)
    assert_allclose(pred.se_mean, pred_ref.se_mean, rtol=1e-9)
    assert_allclose(
        pred.summary_frame().to_numpy(),
        pred_ref.summary_frame().to_numpy(),
        rtol=1e-9,
    )


@pytest.mark.parametrize("kind", ["ols", "wls"])
def test_influence(df, kind):
    mod, mod_kept = _models(df, kind, False)
    infl = mod.fit_collinear().get_influence()
    infl_ref = mod_kept.fit().get_influence()
    for attr in [
        "hat_matrix_diag",
        "cooks_distance",
        "dffits",
        "resid_studentized_internal",
        "resid_studentized_external",
        "dfbetas",
        "dfbeta",
        "cov_ratio",
    ]:
        value = getattr(infl, attr)
        value_ref = getattr(infl_ref, attr)
        if isinstance(value, tuple):
            value, value_ref = value[0], value_ref[0]
        assert_allclose(value, value_ref, rtol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_hypothesis_tests(df, kind):
    mod, mod_kept = _models(df, kind, True)
    res = mod.fit_collinear()
    ref = mod_kept.fit()
    # t_test and f_test with matrices that have no weight on the dropped column
    r_single = np.array([0.0, 1.0, -1.0, 0.0, 0.0])
    r_joint = np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 1]], dtype=float)
    for r_matrix in [r_single, r_joint]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tt = res.t_test(r_matrix)
        tt_ref = ref.t_test(np.atleast_2d(r_matrix)[:, KEEP])
        for attr in ["effect", "sd", "tvalue", "pvalue"]:
            assert_allclose(
                getattr(tt, attr), getattr(tt_ref, attr), rtol=1e-9, err_msg=attr
            )
        assert_allclose(tt.conf_int(), tt_ref.conf_int(), rtol=1e-9)
        ft = res.f_test(r_matrix)
        ft_ref = ref.f_test(np.atleast_2d(r_matrix)[:, KEEP])
        assert_allclose(ft.fvalue, ft_ref.fvalue, rtol=1e-9)
        assert_allclose(ft.pvalue, ft_ref.pvalue, rtol=1e-9)
        assert_equal(ft.df_num, ft_ref.df_num)
        assert_equal(ft.df_denom, ft_ref.df_denom)
        for use_f in [True, False]:
            wt = res.wald_test(r_matrix, use_f=use_f, scalar=True)
            wt_ref = ref.wald_test(
                np.atleast_2d(r_matrix)[:, KEEP], use_f=use_f, scalar=True
            )
            assert_allclose(wt.statistic, wt_ref.statistic, rtol=1e-9)
            assert_allclose(wt.pvalue, wt_ref.pvalue, rtol=1e-9)

    # with a hypothesis value
    tt = res.t_test((r_joint, [0.1, 0.2]))
    tt_ref = ref.t_test((r_joint[:, KEEP], [0.1, 0.2]))
    assert_allclose(tt.tvalue, tt_ref.tvalue, rtol=1e-9)

    # strings, with names
    for hypothesis in ["x1 = x2", "x1 = 1, x4 = x2", "const = 1"]:
        assert_allclose(
            res.t_test(hypothesis).tvalue, ref.t_test(hypothesis).tvalue, rtol=1e-9
        )
    ft = res.f_test("(x1 = 1), (x4 = x2)")
    ft_ref = ref.f_test("(x1 = 1), (x4 = x2)")
    assert_allclose(ft.fvalue, ft_ref.fvalue, rtol=1e-9)

    # the terms of the model without a formula are the columns
    wt = res.wald_test_terms()
    wt_ref = ref.wald_test_terms()
    table = wt.table
    assert_equal(list(table.index), NAMES)
    assert np.isnan(table.loc["x3", "statistic"])
    assert np.isnan(table.loc["x3", "pvalue"])
    assert_equal(table.loc["x3", "df_constraint"], 0)
    kept = table.drop(index="x3")
    assert_allclose(kept["statistic"].to_numpy(), wt_ref.table["statistic"].to_numpy())
    assert_allclose(kept["pvalue"].to_numpy(), wt_ref.table["pvalue"].to_numpy())
    assert_array_equal(kept["df_constraint"], wt_ref.table["df_constraint"])


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1", "cluster"])
@pytest.mark.parametrize("dropped", ["const", "x2"])
def test_fvalue_implicit_constant(df, dropped, cov_type):
    # The dummies span the constant and precede the dropped column, so that the
    # model that is fit has an implicit constant
    groups = np.arange(df.shape[0]) % 3
    exog = pd.DataFrame(np.eye(3)[groups], columns=["d0", "d1", "d2"])
    exog["x1"] = df["x1"].to_numpy()
    exog[dropped] = 1.0 if dropped == "const" else exog["x1"] + exog["d0"]
    endog = df["y"].to_numpy()
    kwds = {"cov_type": cov_type}
    if cov_type == "cluster":
        kwds["cov_kwds"] = {"groups": np.arange(df.shape[0]) // 4}
    ref = OLS(endog, exog.drop(columns=dropped)).fit(**kwds)
    assert np.isfinite(ref.fvalue)

    res = OLS(endog, exog).fit_collinear(**kwds)
    assert res.aliased_names == [dropped]
    assert_allclose(res.fvalue, ref.fvalue, rtol=1e-9)
    assert_allclose(res.f_pvalue, ref.f_pvalue, rtol=1e-9)
    # f_pvalue does not depend on the access of fvalue
    res = OLS(endog, exog).fit_collinear(**kwds)
    assert_allclose(res.f_pvalue, ref.f_pvalue, rtol=1e-9)


def test_hypothesis_on_dropped_column(df):
    res = OLS(df["y"], _design(df, True)).fit_collinear()
    ref = OLS(df["y"], _design(df, True).drop(columns="x3")).fit()

    # t_test is NaN for the restrictions that involve the column, with a
    # warning that names the column. The others are those of the model.
    r_matrix = np.array([[0, 0, 0, 1, 0], [0, 1, 0, 0, 0], [0, 1, 0, 1, 0]])
    with pytest.warns(ValueWarning, match="x3"):
        tt = res.t_test(r_matrix)
    assert_array_equal(np.isnan(tt.tvalue), [True, False, True])
    assert_array_equal(np.isnan(tt.effect), [True, False, True])
    assert_array_equal(np.isnan(tt.pvalue), [True, False, True])
    assert_allclose(tt.tvalue[1], ref.t_test([0, 1, 0, 0]).tvalue, rtol=1e-9)
    with pytest.warns(ValueWarning, match="x3"):
        tt = res.t_test("x3 = 0")
    assert np.isnan(tt.tvalue).all()
    with pytest.warns(ValueWarning, match="x3"):
        tt = res.t_test("x1 = x3")
    assert np.isnan(tt.tvalue).all()

    # f_test and wald_test cannot be computed
    for method in [res.f_test, res.wald_test]:
        with pytest.raises(ValueError, match="x3"):
            method("x3 = 0")
        with pytest.raises(ValueError, match="x3"):
            method("(x1 = 0), (x3 = 0)")
        with pytest.raises(ValueError, match="x3"):
            method(np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 1]]))

    # the covariance of linear combinations is NaN if they involve the column
    cov = res.cov_params(r_matrix=r_matrix[:, :])
    assert_equal(np.isnan(np.diag(cov)), [True, False, True])
    assert_allclose(
        res.cov_params(r_matrix=np.array([0, 1, 1, 0, 0])),
        ref.cov_params(r_matrix=np.array([0, 1, 1, 0])),
        rtol=1e-9,
    )
    assert np.isnan(res.cov_params(column=DROP))
    assert_allclose(res.cov_params(column=1), ref.cov_params(column=1), rtol=1e-9)


@pytest.mark.parametrize("kind", ["ols", "wls", "gls_diag"])
def test_summary(df, kind):
    mod, mod_kept = _models(df, kind, True)
    res = mod.fit_collinear()
    smry = res.summary()
    text = smry.as_text()
    assert "x3  " in text
    assert "nan" in text
    assert "The columns x3 were dropped because they are collinear" in text
    # only the coefficient of the dropped column is NaN
    coefs = {row[0].data.strip(): row[1].data.strip() for row in smry.tables[1][1:]}
    assert [name for name, coef in coefs.items() if coef == "nan"] == ["x3"]
    # the diagnostics of the model without the column
    ref_text = mod_kept.fit().summary().as_text()
    for line in ref_text.splitlines():
        if "Cond. No." in line or "Df Model" in line or "Df Residuals" in line:
            assert line in text
    # the note continues the numbering of the notes
    assert "[1]" in text
    assert "[2]" in text
    assert "smallest eigenvalue" not in text
    # other formats
    assert "nan" in smry.as_html()
    assert "nan" in smry.as_latex()
    res.summary(xname=NAMES, yname="y")
    res.summary(alpha=0.1)

    text2 = res.summary2().as_text()
    assert "The columns x3 were dropped" in text2
    row = [line for line in text2.splitlines() if line.startswith("x3")]
    assert len(row) == 1
    assert "nan" in row[0]


def test_summary_no_collinear(df):
    exog = _design(df, True).drop(columns="x3")
    res = OLS(df["y"], exog).fit_collinear()
    assert "dropped" not in res.summary().as_text()


@pytest.mark.parametrize("as_pandas", [False, True], ids=["array", "pandas"])
def test_no_collinear_columns(df, as_pandas):
    exog = _design(df, as_pandas)
    exog = exog.drop(columns="x3") if as_pandas else exog[:, KEEP]
    y = df["y"] if as_pandas else df["y"].to_numpy()
    res = OLS(y, exog).fit_collinear()
    ref = OLS(y, exog).fit()
    assert not res.aliased.any()
    assert_equal(res.aliased_names, [])
    assert_array_equal(res.keep_index, np.arange(4))
    assert_equal(res.rank, 4)
    assert_allclose(np.asarray(res.params), np.asarray(ref.params), rtol=1e-12)
    assert_allclose(np.asarray(res.bse), np.asarray(ref.bse), rtol=1e-12)
    res = OLS(y, exog).fit_collinear(cov_type="HC1")
    assert_equal(res.cov_type, "HC1")


def test_r_ols(df):
    res_ref = res_r.ols_collinear
    res = OLS(df["y"], _design(df, True)).fit_collinear()
    _check_r(res, res_ref)
    new = pd.DataFrame(
        {
            "const": 1.0,
            "x1": [1, 2, -0.5],
            "x2": [0.5, 0.1, 0.3],
            "x3": [1.5, 2.1, -0.2],
            "x4": [0, 1, 0.5],
        }
    )
    assert_allclose(np.asarray(res.predict(new)), res_ref["predict"], rtol=1e-10)
    pred = res.get_prediction(new)
    assert_allclose(pred.se_mean, res_ref["predict_se"], rtol=1e-9)


def test_r_wls(df):
    res_ref = res_r.wls_collinear
    res = WLS(df["y"], _design(df, True), weights=df["w"]).fit_collinear()
    _check_r(res, res_ref)


def test_r_reordered(df):
    # x1 is dropped if x3 is before x1, as in R. The kept coefficients
    # are those of x3, x2 and x4
    exog = _design(df, True)[["const", "x3", "x2", "x1", "x4"]]
    res = OLS(df["y"], exog).fit_collinear()
    assert_equal(res.aliased_names, ["x1"])
    _check_r(res, res_r.ols_reordered)


def test_r_dummies(df):
    exog = df[["d1", "d2", "d3", "z"]]
    res = OLS(df["yd"], add_constant(exog)).fit_collinear()
    assert_equal(res.aliased_names, ["d3"])
    # R has no constant in its formula for the dummies, it has one: the
    # intercept and d1, d2 and d3, and drops d3
    _check_r(res, res_r.ols_dummies)


def test_r_empty_cell(df):
    # same order of the columns as R, with the last interaction dropped
    a = pd.get_dummies(df["a"], prefix="fa", dtype=float)
    b = pd.get_dummies(df["b"], prefix="fb", dtype=float)
    exog = pd.DataFrame({"const": np.ones(len(df))})
    exog[["fa2", "fa3"]] = a[["fa_2", "fa_3"]].to_numpy()
    exog[["fb2", "fb3"]] = b[["fb_2", "fb_3"]].to_numpy()
    for lev_b in ["fb2", "fb3"]:
        for lev_a in ["fa2", "fa3"]:
            exog[f"{lev_a}:{lev_b}"] = exog[lev_a] * exog[lev_b]
    res = OLS(df["yb"], exog).fit_collinear()
    assert_equal(res.aliased_names, ["fa3:fb3"])
    _check_r(res, res_r.ols_empty_cell)

    # formula, the Type I table is that of the sequential anova of R
    res_f = ols("yb ~ C(a) * C(b)", df).fit_collinear()
    assert_equal(res_f.aliased_names, [res_f.model.exog_names[-1]])
    res_ref = res_r.ols_empty_cell
    table = anova_lm(res_f)
    assert_equal(list(table.index[:3]), ["C(a)", "C(b)", "C(a):C(b)"])
    assert_array_equal(table["df"].to_numpy(), res_ref["anova_df"])
    assert_allclose(table["sum_sq"].iloc[:3], res_ref["anova_sumsq"][:3], rtol=1e-9)
    assert_allclose(table["F"].iloc[:3], res_ref["anova_F"][:3], rtol=1e-9)
    assert_allclose(table["PR(>F)"].iloc[:3], res_ref["anova_p"][:3], rtol=1e-8)

    # the interaction is tested with the identified columns, df 3
    wt = res_f.wald_test_terms()
    assert_equal(wt.table.loc["C(a):C(b)", "df_constraint"], 3)
    assert_equal(wt.table.loc["C(a)", "df_constraint"], 2)


def _check_r(res, ref, rtol=1e-9):
    for attr in ["params", "bse", "tvalues", "pvalues"]:
        assert_allclose(np.asarray(getattr(res, attr)), ref[attr], rtol=rtol)
    assert_allclose(np.asarray(res.conf_int()), ref["conf_int"], rtol=rtol)
    assert_allclose(np.asarray(res.cov_params()), ref["cov_params"], rtol=rtol)
    assert_equal(res.df_resid, ref["df_resid"])
    assert_equal(res.rank, ref["rank"])
    assert_equal(res.df_model, ref["rank"] - 1)
    assert_allclose(np.sqrt(res.scale), ref["sigma"], rtol=rtol)
    assert_allclose(res.rsquared, ref["rsquared"], rtol=rtol)
    assert_allclose(res.rsquared_adj, ref["rsquared_adj"], rtol=rtol)
    assert_allclose(res.fvalue, ref["fvalue"], rtol=rtol)
    assert_allclose(res.llf, ref["llf"], rtol=rtol)
    # R counts the error variance as a parameter in the information criteria
    assert_allclose(res.aic, ref["aic"] - 2, rtol=rtol)
    assert_allclose(res.bic, ref["bic"] - np.log(res.nobs), rtol=rtol)
    assert np.isnan(np.asarray(res.params)).sum() == res.aliased.sum()


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_scale_invariance(df, scale):
    # the columns are scaled before the dependent column is created
    exog = _design(df, False).copy()
    exog[:, 1] = df["x1"] * scale
    exog[:, 2] = df["x2"]
    exog[:, 3] = exog[:, 1] + exog[:, 2]
    res = OLS(df["y"].to_numpy(), exog).fit_collinear()
    assert_array_equal(res.aliased, [False, False, False, True, False])
    # a full rank design is not changed by the units
    exog[:, 3] = df["x4"] ** 2 + exog[:, 1]
    res = OLS(df["y"].to_numpy(), exog).fit_collinear()
    assert not res.aliased.any()
    exog_scaled = exog.copy()
    exog_scaled[:, 1] /= scale
    ref = OLS(df["y"].to_numpy(), exog_scaled).fit()
    # the design with columns in other units is ill conditioned
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-4)


def test_column_order(df):
    exog = np.asarray(_design(df, True))
    y = df["y"].to_numpy()
    base = OLS(y, exog).fit_collinear()
    # the last column of a dependency is dropped
    for order, dropped in [
        ([0, 1, 2, 3, 4], 3),
        ([0, 3, 2, 1, 4], 1),
        ([0, 2, 3, 1, 4], 1),
        ([0, 3, 1, 2, 4], 2),
        ([4, 3, 1, 2, 0], 2),
    ]:
        res = OLS(y, exog[:, order]).fit_collinear()
        assert_array_equal(np.flatnonzero(res.aliased), [order.index(dropped)])
        # the model is the same: same fitted values and degrees of freedom
        assert_allclose(res.fittedvalues, base.fittedvalues, rtol=1e-10)
        assert_equal(res.df_resid, base.df_resid)
        assert_allclose(res.scale, base.scale, rtol=1e-10)
        # collinear_index finds the same column
        assert_array_equal(
            collinear_index(exog[:, order])[0], np.flatnonzero(res.aliased)
        )


def test_tol(df):
    rng = np.random.default_rng(987)
    exog = np.asarray(_design(df, True)).copy()
    exog[:, 3] += 1e-7 * rng.standard_normal(len(df))
    y = df["y"].to_numpy()
    # not collinear by the default
    assert not OLS(y, exog).fit_collinear().aliased.any()
    res = OLS(y, exog).fit_collinear(tol=1e-5)
    assert_array_equal(res.aliased, [False, False, False, True, False])
    assert_array_equal(collinear_index(exog, tol=1e-5)[0], [3])
    with pytest.raises(ValueError, match="tol must be non-negative"):
        OLS(y, exog).fit_collinear(tol=-1.0)
    with pytest.raises(TypeError):
        OLS(y, exog).fit_collinear(tol="a")


def test_all_columns_collinear(df):
    exog = np.zeros((len(df), 3))
    with pytest.raises(ValueError, match="All columns of exog are collinear"):
        OLS(df["y"].to_numpy(), exog).fit_collinear()


def test_zero_weights_use_whitened_design(df):
    # x5 differs from x4 only in observations with zero weight. The design of
    # the model has no collinearity but x5 and x4 are the same column
    nobs = len(df)
    w = df["w"].to_numpy().copy()
    w[:6] = 0.0
    x5 = df["x4"].to_numpy().copy()
    x5[:6] += 3.0
    exog = np.column_stack((np.asarray(_design(df, False)), x5))
    y = df["y"].to_numpy()
    assert_equal(collinear_index(exog)[0].size, 1)
    mod = WLS(y, exog, weights=w)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SingularMatrixWarning)
        res = mod.fit_collinear()
    assert_array_equal(np.flatnonzero(res.aliased), [3, 5])
    ref = WLS(y, exog[:, [0, 1, 2, 4]], weights=w).fit()
    assert_allclose(np.asarray(res.params)[[0, 1, 2, 4]], ref.params, rtol=1e-9)
    assert_allclose(np.asarray(res.bse)[[0, 1, 2, 4]], ref.bse, rtol=1e-9)
    assert_equal(res.df_resid, ref.df_resid)
    assert_equal(res.df_resid, nobs - 4)
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-9)


def test_gls_reinstantiation(df):
    # GLS has the derived cholsigmainv next to sigma
    exog = np.asarray(_design(df, False))
    mod = GLS(df["y"].to_numpy(), exog, sigma=1 / df["w"].to_numpy())
    assert "cholsigmainv" not in mod._get_init_kwds()
    res = mod._fit_zeros(KEEP)
    assert_equal(res.params[DROP], 0)
    res = mod.fit_collinear()
    assert_array_equal(np.flatnonzero(res.aliased), [DROP])


def test_private_alias(df):
    mod = OLS(df["y"].to_numpy(), np.asarray(_design(df, False)))
    res = mod._fit_collinear(cov_type="HC1")
    assert_equal(res.cov_type, "HC1")
    assert_array_equal(np.flatnonzero(res.aliased), [DROP])


def test_formula(df):
    for formula in ["y ~ x1 + x2 + x3 + x4", "y ~ x1 + x2 + I(x1 + x2) + x4"]:
        mod = ols(formula, df)
        res = mod.fit_collinear()
        ref = ols("y ~ x1 + x2 + x4", df).fit()
        assert_equal(res.aliased_names, [mod.exog_names[3]])
        names = list(mod.exog_names)
        assert_equal(list(res.params.index), names)
        assert_allclose(
            res.params.drop(index=names[3]).to_numpy(), ref.params.to_numpy(), rtol=1e-9
        )
        assert_allclose(
            res.bse.drop(index=names[3]).to_numpy(), ref.bse.to_numpy(), rtol=1e-9
        )
        # predict transforms the formula
        new = df.iloc[:5].copy()
        assert_allclose(
            np.asarray(res.predict(new)), np.asarray(ref.predict(new)), rtol=1e-9
        )
        pred = res.get_prediction(new)
        assert_allclose(pred.se_mean, ref.get_prediction(new).se_mean, rtol=1e-9)
        # the terms of the formula
        wt = res.wald_test_terms()
        wt_ref = ref.wald_test_terms()
        assert_equal(wt.table.loc[names[3], "df_constraint"], 0)
        assert_allclose(
            wt.table.drop(index=names[3])["statistic"].to_numpy(),
            wt_ref.table["statistic"].to_numpy(),
            rtol=1e-9,
        )
        with pytest.warns(ValueWarning, match=re.escape(names[3])):
            tt = res.t_test(np.eye(5)[3])
        assert np.isnan(tt.tvalue).all()
        # Type I anova of the formula's terms, not the terms of the dropped one
        table = anova_lm(res)
        table_ref = anova_lm(ref)
        assert_allclose(
            table.drop(index=table.index[table["df"] == 0])["sum_sq"].to_numpy(),
            table_ref["sum_sq"].to_numpy(),
            rtol=1e-9,
        )


def test_anova_type_2_3_not_available(df):
    res = ols("y ~ x1 + x2 + x3 + x4", df).fit_collinear()
    for typ in [2, 3]:
        with pytest.raises(ValueError, match="full-rank design matrix"):
            anova_lm(res, typ=typ)


def test_pickle_and_remove_data(df):
    mod = OLS(df["y"], _design(df, True))
    res = mod.fit_collinear(cov_type="HC1")
    res2 = pickle.loads(pickle.dumps(res))
    assert type(res2) is type(res)
    assert_array_equal(np.asarray(res2.params), np.asarray(res.params))
    assert_array_equal(res2.aliased, res.aliased)
    assert_equal(res2.aliased_names, ["x3"])
    assert_allclose(np.asarray(res2.bse), np.asarray(res.bse), rtol=1e-14)
    # not the first table, which has the time of the call
    smry, smry2 = res.summary(), res2.summary()
    assert smry2.tables[1].as_text() == smry.tables[1].as_text()
    assert smry2.extra_txt == smry.extra_txt
    tt = res2.t_test("x1 = 0")
    assert_allclose(tt.tvalue, res.t_test("x1 = 0").tvalue, rtol=1e-14)

    buffer = io.BytesIO()
    res.save(buffer, remove_data=False)
    buffer.seek(0)
    res3 = type(res).load(buffer)
    assert_allclose(np.asarray(res3.params), np.asarray(res.params), rtol=0)

    # remove_data also removes the data of the model of the kept columns
    size = len(pickle.dumps(res))
    res.remove_data()
    assert len(pickle.dumps(res)) < size / 2
    assert res.results_constrained.model.exog is None
    assert_allclose(np.asarray(res.params)[KEEP], np.asarray(res2.params)[KEEP])
    assert np.isnan(np.asarray(res.bse)[DROP])


def test_get_robustcov_results_not_available(df):
    res = OLS(df["y"], _design(df, True)).fit_collinear()
    with pytest.raises(NotImplementedError, match="fit_collinear"):
        res.get_robustcov_results("HC1")


def test_not_supported():
    rng = np.random.default_rng(0)
    exog = add_constant(rng.standard_normal((40, 2)))
    exog = np.column_stack((exog, exog[:, 1]))
    y = rng.standard_normal(40)
    count = rng.poisson(2, 40)
    binary = (count > 1).astype(float)
    groups = np.arange(40) % 4
    smoother = BSplines(rng.uniform(size=(40, 1)), df=[5], degree=[3])
    r_matrix = np.eye(4)[1:]
    for mod in [
        GLSAR(y, exog),
        TheilGLS(y, exog, r_matrix=r_matrix),
        sm.MixedLM(y, exog, groups=groups),
        sm.MNLogit(rng.integers(0, 3, 40), exog, check_rank=False),
        sm.GEE(y, exog, groups=groups),
        sm.ZeroInflatedPoisson(count, exog),
        HurdleCountModel(count, exog),
        GLMGam(y, exog, smoother=smoother, alpha=1.0),
        LogitGam(binary, smoother, 1.0),
    ]:
        with pytest.raises(NotImplementedError, match="fit_collinear"):
            mod.fit_collinear()


@pytest.mark.parametrize(
    "cls", [TruncatedLFPoisson, TruncatedLFNegativeBinomialP, sm.NegativeBinomialP]
)
def test_count_models(cls):
    # The model has a truncated likelihood or an extra parameter after those
    # of exog. The dropped column is in the middle.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2))
    exog = add_constant(np.column_stack((x[:, 0], 2 * x[:, 0], x[:, 1])))
    mu = np.exp(1 + 0.3 * x[:, 0])
    y = rng.negative_binomial(2, 2 / (2 + mu))
    keep = y > 0
    res = cls(y[keep], exog[keep]).fit_collinear(disp=0)
    ref = cls(y[keep], np.delete(exog[keep], 2, axis=1)).fit(disp=0)
    assert_equal(res.aliased_names, ["x2"])
    assert_array_equal(np.flatnonzero(np.isnan(res.params)), [2])
    assert_allclose(np.delete(res.params, 2), ref.params, rtol=1e-8)
    assert_allclose(np.delete(res.bse, 2), ref.bse, rtol=1e-8)
    assert_allclose(res.llf, ref.llf, rtol=1e-10)


def _glm_data(df):
    rng = np.random.default_rng(55)
    exog = _design(df, True)
    mu = np.exp(0.3 + 0.2 * df["x1"] - 0.1 * df["x2"])
    count = rng.poisson(mu)
    prob = 1 / (1 + np.exp(-(0.2 + 0.5 * df["x1"])))
    binary = (rng.uniform(size=len(df)) < prob).astype(float)
    return exog, count, binary


@pytest.mark.parametrize(
    "case", ["glm_poisson", "glm_binomial", "poisson", "logit", "probit"]
)
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0"])
def test_glm_and_discrete(df, case, cov_type):
    exog, count, binary = _glm_data(df)
    exog_kept = exog.drop(columns="x3")
    models = {
        "glm_poisson": lambda x: sm.GLM(count, x, family=families.Poisson()),
        "glm_binomial": lambda x: sm.GLM(binary, x, family=families.Binomial()),
        "poisson": lambda x: sm.Poisson(count, x),
        "logit": lambda x: sm.Logit(binary, x),
        "probit": lambda x: sm.Probit(binary, x),
    }
    make = models[case]
    kwds = {"cov_type": cov_type}
    if not case.startswith("glm"):
        kwds.update({"disp": 0, "method": "newton", "tol": 1e-12})
    res = make(exog).fit_collinear(**kwds)
    ref = make(exog_kept).fit(**kwds)
    assert_array_equal(np.flatnonzero(res.aliased), [DROP])
    assert_equal(list(res.params.index), NAMES)
    assert np.isnan(res.params["x3"])
    for attr in ["params", "bse", "tvalues", "pvalues"]:
        value = getattr(res, attr)
        assert np.isnan(value["x3"])
        assert_allclose(
            value.drop(index="x3").to_numpy(),
            getattr(ref, attr).to_numpy(),
            rtol=1e-7,
        )
    cov = res.cov_params()
    assert np.isnan(cov.loc["x3"]).all()
    assert np.isnan(cov.loc[:, "x3"]).all()
    assert_allclose(
        cov.drop(index="x3", columns="x3").to_numpy(),
        ref.cov_params().to_numpy(),
        rtol=1e-7,
    )
    assert np.isnan(res.conf_int().loc["x3"]).all()
    assert_allclose(
        res.conf_int().drop(index="x3").to_numpy(), ref.conf_int().to_numpy(), rtol=1e-7
    )
    for attr in ["llf", "aic", "bic", "df_model", "df_resid", "nobs"]:
        assert_allclose(getattr(res, attr), getattr(ref, attr), rtol=1e-8)
    assert_allclose(
        np.asarray(res.predict(exog)), np.asarray(ref.predict(exog_kept)), rtol=1e-7
    )
    assert_equal(res.cov_type, ref.cov_type)
    # tests
    tt = res.t_test("x1 = x2")
    tt_ref = ref.t_test("x1 = x2")
    assert_allclose(tt.tvalue, tt_ref.tvalue, rtol=1e-7)
    wt = res.wald_test("(x1 = 0), (x4 = 0)", scalar=True)
    wt_ref = ref.wald_test("(x1 = 0), (x4 = 0)", scalar=True)
    assert_allclose(wt.statistic, wt_ref.statistic, rtol=1e-7)
    with pytest.raises(ValueError, match="x3"):
        res.wald_test("(x1 = 0), (x3 = 0)", scalar=True)
    text = res.summary().as_text()
    assert "x3" in text
    assert "were dropped" in text
    assert type(pickle.loads(pickle.dumps(res))) is type(res)


# The first tests of the pull request #6935 for fit(method="qr-pivot")


def test_collinear_data_pr6935():
    # x, x ** 2 and x + x ** 2 with the constant
    rng = np.random.default_rng(9876789)
    nsample = 100
    x = np.linspace(0, 10, 100)
    exog = np.column_stack((x, x**2, x + x**2))
    beta = np.array([1, 0.1, 10, 0])
    e = rng.normal(size=nsample)
    exog = add_constant(exog)
    y = np.dot(exog, beta) + e
    results = OLS(y, exog).fit_collinear()
    assert_array_equal(results.aliased, [False, False, False, True])
    selected = ~results.aliased
    results_ref = OLS(y, exog[:, selected]).fit(method="qr")
    assert_allclose(results.params[selected], results_ref.params, rtol=1e-8)
    assert_allclose(results.pvalues[selected], results_ref.pvalues, rtol=1e-6)
    assert_equal(results.df_model, 2)
    assert_equal(results.df_resid, nsample - 3)
    assert np.isnan(results.params[3])


class TestLongleyFullRank:
    # the design is not collinear, so that nothing is dropped and the results
    # are those of the fit

    @classmethod
    def setup_class(cls):
        data = longley.load()
        data.exog = add_constant(data.exog, prepend=False)
        cls.res = OLS(data.endog, data.exog).fit_collinear()
        cls.res_pinv = OLS(data.endog, data.exog).fit()
        cls.res_qr = OLS(data.endog, data.exog).fit(method="qr")

    def test_nothing_dropped(self):
        assert not self.res.aliased.any()
        assert_equal(self.res.rank, 7)

    def test_eigenvalues(self):
        eigenval_perc_diff = self.res.eigenvals - self.res_qr.eigenvals
        eigenval_perc_diff /= self.res.eigenvals
        assert_allclose(eigenval_perc_diff, 0, atol=1e-7)

    def test_normalized_cov_params(self):
        assert_allclose(
            self.res.normalized_cov_params / self.res_qr.normalized_cov_params,
            1.0,
            rtol=1e-5,
        )

    def test_params(self):
        assert_allclose(self.res.params, self.res_qr.params, rtol=1e-10)
        assert_allclose(self.res.params, self.res_pinv.params, rtol=1e-10)
        assert_allclose(self.res.bse, self.res_pinv.bse, rtol=1e-10)


def test_default_fit_warning_names_columns(df):
    mod = OLS(df["y"], _design(df, True))
    with pytest.warns(SingularMatrixWarning, match=r"columns x3 are collinear"):
        mod.fit()
    mod = WLS(df["y"], _design(df, True), weights=df["w"])
    with pytest.warns(SingularMatrixWarning, match="fit_collinear"):
        mod.fit(method="qr")


@pytest.mark.parametrize("norm", [None, sm.robust.norms.TukeyBiweight(c=3.5)])
@pytest.mark.parametrize("kwds", [{}, {"cov": "H3", "scale_est": HuberScale()}])
def test_rlm(df, norm, kwds):
    exog = _design(df, True)
    res = sm.RLM(df["y"], exog, M=norm).fit_collinear(**kwds)
    ref = sm.RLM(df["y"], exog.drop(columns="x3"), M=norm).fit(**kwds)
    assert_array_equal(np.flatnonzero(res.aliased), [DROP])
    assert np.isnan(res.params["x3"])
    assert np.isnan(res.bse["x3"])
    for attr in ["params", "bse"]:
        assert_allclose(
            getattr(res, attr).drop(index="x3").to_numpy(),
            getattr(ref, attr).to_numpy(),
            rtol=1e-8,
        )
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-8)
    assert_allclose(res.scale, ref.scale, rtol=1e-8)
    assert res.cov == ref.cov
    for key in ["cov", "norm", "conv"]:
        assert res.fit_options[key] == ref.fit_options[key]
    assert "x3" in res.summary().as_text()


def test_quantreg(df):
    exog = _design(df, True)
    res = sm.QuantReg(df["y"], exog).fit_collinear(q=0.3, bandwidth_scale="resid")
    ref = sm.QuantReg(df["y"], exog.drop(columns="x3")).fit(
        q=0.3, bandwidth_scale="resid"
    )
    assert_array_equal(np.flatnonzero(res.aliased), [DROP])
    assert np.isnan(res.params["x3"])
    assert_allclose(
        res.params.drop(index="x3").to_numpy(), ref.params.to_numpy(), rtol=1e-8
    )
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-8)
    # the settings and statistics are those of the fit of the quantile 0.3
    for attr in ["q", "prsquared", "sparsity", "bandwidth"]:
        assert_allclose(getattr(res, attr), getattr(ref, attr), rtol=1e-6)


def test_no_warnings_from_full_model(df):
    # The full model is only fit to create the results instance, which must
    # not warn about a singular Hessian or about unused keywords
    exog = _design(df, True)
    models = [
        (sm.GLM(df["y"], exog), {}),
        (sm.GLM(df["y"], exog), {"scale": "X2"}),
        (sm.QuantReg(df["y"], exog), {"bandwidth_scale": "resid"}),
    ]
    for mod, kwds in models:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mod.fit_collinear(**kwds)
