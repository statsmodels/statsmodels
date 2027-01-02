import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_array_almost_equal,
)
import pandas as pd
import pytest
from scipy import stats

from statsmodels._options import option_context
from statsmodels.datasets import macrodata
import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY, FormulaManager
from statsmodels.multivariate.manova import MANOVA
from statsmodels.multivariate.multivariate_ols import (
    MultivariateLS,
    _MultivariateOLS,
)
from statsmodels.regression.linear_model import OLS

dir_path = Path(__file__).resolve().parent
csv_path = Path(dir_path).joinpath("results", "mvreg.csv")
data_mvreg = pd.read_csv(csv_path)

data = pd.DataFrame(
    [
        ["Morphine", "N", 0.04, 0.20, 0.10, 0.08],
        ["Morphine", "N", 0.02, 0.06, 0.02, 0.02],
        ["Morphine", "N", 0.07, 1.40, 0.48, 0.24],
        ["Morphine", "N", 0.17, 0.57, 0.35, 0.24],
        ["Morphine", "Y", 0.10, 0.09, 0.13, 0.14],
        ["placebo", "Y", 0.07, 0.07, 0.06, 0.07],
        ["placebo", "Y", 0.05, 0.07, 0.06, 0.07],
        ["placebo", "N", 0.03, 0.62, 0.31, 0.22],
        ["placebo", "N", 0.03, 1.05, 0.73, 0.60],
        ["placebo", "N", 0.07, 0.83, 1.07, 0.80],
        ["Trimethaphan", "N", 0.09, 3.13, 2.06, 1.23],
        ["Trimethaphan", "Y", 0.10, 0.09, 0.09, 0.08],
        ["Trimethaphan", "Y", 0.08, 0.09, 0.09, 0.10],
        ["Trimethaphan", "Y", 0.13, 0.10, 0.12, 0.12],
        ["Trimethaphan", "Y", 0.06, 0.05, 0.05, 0.05],
    ],
    columns=[
        "Drug",
        "Depleted",
        "Histamine0",
        "Histamine1",
        "Histamine3",
        "Histamine5",
    ],
)

for i in range(2, 6):
    data.iloc[:, i] = np.log(data.iloc[:, i])

models = [_MultivariateOLS, MultivariateLS]


def fit_kwds(model):
    # MultivariateLS warns about the default columns unless use_endog_names
    # is given
    return {"use_endog_names": True} if model is MultivariateLS else {}


ENGINES = (["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


def hotelling_one_row(endog, exog, L, M=None, C=None):
    """
    Exact test of a one-row hypothesis L * B * M = C as Hotelling's T^2

    With a single row in L, E^-1 H has one nonzero eigenvalue, T^2 / df_resid,
    and all four statistics have the exact F distribution with
    (p, df_resid - p + 1) degrees of freedom, p the number of columns of M.
    Rows: Wilks, Pillai, Hotelling-Lawley, Roy; columns as in mv_test.
    """
    endog = np.asarray(endog, dtype=float)
    exog = np.asarray(exog, dtype=float)
    nobs, k_exog = exog.shape
    params = np.linalg.lstsq(exog, endog, rcond=None)[0]
    resid = endog - exog @ params
    df_resid = nobs - k_exog
    M = np.eye(endog.shape[1]) if M is None else M
    C = np.zeros((1, M.shape[1])) if C is None else C
    p = M.shape[1]
    diff = L @ params @ M - C
    var_l = (L @ np.linalg.inv(exog.T @ exog) @ L.T).item()
    sigma = M.T @ resid.T @ resid @ M / df_resid
    t2 = (diff @ np.linalg.solve(var_l * sigma, diff.T)).item()
    eig = t2 / df_resid
    df2 = df_resid - p + 1
    f_value = df2 / p * eig
    pvalue = stats.f.sf(f_value, p, df2)
    values = [1 / (1 + eig), eig / (1 + eig), eig, eig]
    return np.array([[val, p, df2, f_value, pvalue] for val in values])


def compare_r_output_dogs_data(method, model):
    """Testing within-subject effect interact with 2 between-subject effect
    Compares with R car library Anova(, type=3) output

    Note: The test statistis Phillai, Wilks, Hotelling-Lawley
          and Roy are the same as R output but the approximate F and degree
          of freedoms can be different. This is due to the fact that this
          implementation is based on SAS formula [1]

    .. [*] https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/
           viewer.htm#statug_introreg_sect012.htm
    """

    # Repeated measures with orthogonal polynomial contrasts coding
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    r = mod.fit(method=method, **fit_kwds(model))
    r = r.mv_test()
    a = [
        [2.68607660e-02, 4, 6, 5.43435304e01, 7.59585610e-05],
        [9.73139234e-01, 4, 6, 5.43435304e01, 7.59585610e-05],
        [3.62290202e01, 4, 6, 5.43435304e01, 7.59585610e-05],
        [3.62290202e01, 4, 6, 5.43435304e01, 7.59585610e-05],
    ]
    assert_array_almost_equal(r["Intercept"]["stat"].values, a, decimal=6)
    a = [
        [8.39646619e-02, 8, 1.20000000e01, 3.67658068e00, 2.12614444e-02],
        [1.18605382e00, 8, 1.40000000e01, 2.55003861e00, 6.01270701e-02],
        [7.69391362e00, 8, 6.63157895e00, 5.50814270e00, 2.07392260e-02],
        [7.25036952e00, 4, 7.00000000e00, 1.26881467e01, 2.52669877e-03],
    ]
    assert_array_almost_equal(r["Drug"]["stat"].values, a, decimal=6)
    a = [
        [0.32048892, 4.0, 6.0, 3.18034906, 0.10002373],
        [0.67951108, 4.0, 6.0, 3.18034906, 0.10002373],
        [2.12023271, 4.0, 6.0, 3.18034906, 0.10002373],
        [2.12023271, 4.0, 6.0, 3.18034906, 0.10002373],
    ]
    assert_array_almost_equal(r["Depleted"]["stat"].values, a, decimal=6)
    a = [
        [0.15234366, 8.0, 12.0, 2.34307678, 0.08894239],
        [1.13013353, 8.0, 14.0, 2.27360606, 0.08553213],
        [3.70989596, 8.0, 6.63157895, 2.65594824, 0.11370285],
        [3.1145597, 4.0, 7.0, 5.45047947, 0.02582767],
    ]
    assert_array_almost_equal(r["Drug:Depleted"]["stat"].values, a, decimal=6)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("model", models)
def test_glm_dogs_example(model, engine):
    # Both engines name the intercept term "Intercept" in mv_test
    compare_r_output_dogs_data(method="svd", model=model)
    compare_r_output_dogs_data(method="pinv", model=model)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("model", models)
def test_skip_intercept_test(model, engine):
    formula = "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted"
    res = model.from_formula(formula, data).fit(**fit_kwds(model))
    full = res.mv_test()
    skipped = res.mv_test(skip_intercept_test=True)
    assert list(full.results) == ["Intercept", "Drug", "Depleted", "Drug:Depleted"]
    assert list(skipped.results) == ["Drug", "Depleted", "Drug:Depleted"]
    # Skipping the intercept test does not change the other tests
    for key in skipped.results:
        assert_allclose(
            skipped[key]["stat"].to_numpy(float),
            full[key]["stat"].to_numpy(float),
            rtol=1e-12,
        )


@pytest.mark.parametrize("model", models)
def test_invalid_fit_method_raises(model):
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    with pytest.raises(ValueError, match="method"):
        mod.fit(method="not-a-method")


@pytest.mark.parametrize("model", models)
def test_pinv_exog_large_values(model):
    # read:write has values in the thousands, the design has full rank
    endog_names = ["locus_of_control", "self_concept", "motivation"]
    formula = " + ".join(endog_names) + " ~ read * write + science + prog"
    mod = model.from_formula(formula, data=data_mvreg)
    mvt_pinv = mod.fit(method="pinv", **fit_kwds(model)).mv_test()
    mvt_svd = mod.fit(method="svd", **fit_kwds(model)).mv_test()
    for key in ["Intercept", "read", "write", "read:write", "science", "prog"]:
        assert_allclose(
            mvt_pinv[key]["stat"].to_numpy(float),
            mvt_svd[key]["stat"].to_numpy(float),
            rtol=1e-8,
        )
    if model is MultivariateLS:
        params = mod.fit(method="pinv", use_endog_names=True).params
        for k in range(len(endog_names)):
            res_ols = OLS(mod.endog[:, k], mod.exog).fit(method="qr")
            assert_allclose(params.iloc[:, k], res_ols.params, rtol=1e-8)

    # A design without full rank is still detected
    data1 = data_mvreg.assign(read10=10 * data_mvreg["read"])
    formula = " + ".join(endog_names) + " ~ read + read10 + science"
    mod = model.from_formula(formula, data=data1)
    with pytest.raises(ValueError, match="Covariance of x singular"):
        mod.fit(method="pinv")


@pytest.mark.parametrize("model", models)
def test_specify_L_M_by_string(model):
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    r = mod.fit(**fit_kwds(model))
    r1 = r.mv_test(hypotheses=[["Intercept", ["Intercept"], None]])
    a = [
        [2.68607660e-02, 4, 6, 5.43435304e01, 7.59585610e-05],
        [9.73139234e-01, 4, 6, 5.43435304e01, 7.59585610e-05],
        [3.62290202e01, 4, 6, 5.43435304e01, 7.59585610e-05],
        [3.62290202e01, 4, 6, 5.43435304e01, 7.59585610e-05],
    ]
    assert_array_almost_equal(r1["Intercept"]["stat"].values, a, decimal=6)
    L = ["Intercept", "Drug[T.Trimethaphan]", "Drug[T.placebo]"]
    M = ["Histamine1", "Histamine3", "Histamine5"]
    r1 = r.mv_test(hypotheses=[["a", L, M]])
    a = [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]]
    assert_array_almost_equal(r1["a"]["contrast_L"], a, decimal=10)
    a = [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert_array_almost_equal(r1["a"]["transform_M"].T, a, decimal=10)


@pytest.mark.parametrize("method", ["svd", "pinv"])
@pytest.mark.parametrize("model", models)
def test_independent_variable_singular(model, method):
    data1 = data.copy()
    data1["dup"] = data1["Drug"]
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * dup", data1
    )
    with pytest.raises(ValueError, match="Covariance of x singular"):
        mod.fit(method=method)


@pytest.mark.parametrize("model", models)
def test_from_formula_vs_no_formula(model):
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    r = mod.fit(method="svd", **fit_kwds(model))
    r0 = r.mv_test()
    mgr = FormulaManager()
    endog, exog = mgr.get_matrices(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    L = np.array([[1, 0, 0, 0, 0, 0]])
    # DataFrame input
    r = model(endog, exog).fit(method="svd", **fit_kwds(model))
    r1 = r.mv_test(hypotheses=[["Intercept", L, None]])
    assert_array_almost_equal(
        r1["Intercept"]["stat"].values, r0["Intercept"]["stat"].values, decimal=6
    )
    # Numpy array input
    r = model(endog.values, exog.values).fit(method="svd")
    r1 = r.mv_test(hypotheses=[["Intercept", L, None]])
    assert_array_almost_equal(
        r1["Intercept"]["stat"].values, r0["Intercept"]["stat"].values, decimal=6
    )
    L = np.array(
        [
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
        ]
    )
    r1 = r.mv_test(hypotheses=[["Drug", L, None]])
    # DataFrame input
    r = model(endog, exog).fit(method="svd", **fit_kwds(model))
    r1 = r.mv_test(hypotheses=[["Drug", L, None]])
    assert_array_almost_equal(
        r1["Drug"]["stat"].values, r0["Drug"]["stat"].values, decimal=6
    )
    # Numpy array input
    r = model(endog.values, exog.values).fit(method="svd")
    r1 = r.mv_test(hypotheses=[["Drug", L, None]])
    assert_array_almost_equal(
        r1["Drug"]["stat"].values, r0["Drug"]["stat"].values, decimal=6
    )


@pytest.mark.parametrize("pandas", [True, False])
def test_default_hypotheses_no_formula(pandas):
    # Without a formula, mv_test tests each exog column on its own, as x0, x1, ...
    mgr = FormulaManager()
    endog, exog = mgr.get_matrices(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug + Depleted", data
    )
    if not pandas:
        endog, exog = endog.to_numpy(), exog.to_numpy()
    res = _MultivariateOLS(endog, exog).fit().mv_test()
    k_exog = exog.shape[1]
    assert list(res.results) == [f"x{i}" for i in range(k_exog)]
    for i in range(k_exog):
        L = np.eye(k_exog)[[i]]
        assert_allclose(res[f"x{i}"]["contrast_L"], L)
        expected = hotelling_one_row(endog, exog, L)
        assert_allclose(res[f"x{i}"]["stat"].to_numpy(float), expected, rtol=1e-8)


@pytest.mark.parametrize("model", models)
def test_L_M_matrices_1D_array(model):
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    r = mod.fit(method="svd", **fit_kwds(model))
    L = np.array([1, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        r.mv_test(hypotheses=[["Drug", L, None]])
    L = np.array([[1, 0, 0, 0, 0, 0]])
    M = np.array([1, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        r.mv_test(hypotheses=[["Drug", L, M]])


@pytest.mark.parametrize("pandas", [True, False])
def test_mvls_mv_test_default_hypotheses_no_formula(pandas):
    # Without a formula, mv_test tests each exog column on its own, as x0, x1, ...
    mgr = FormulaManager()
    endog, exog = mgr.get_matrices(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug + Depleted", data
    )
    if not pandas:
        endog, exog = endog.to_numpy(), exog.to_numpy()
    res = MultivariateLS(endog, exog).fit(use_endog_names=True)
    mvt = res.mv_test()
    mvt_ols = _MultivariateOLS(endog, exog).fit().mv_test()
    nobs, k_exog = exog.shape
    k_endog = endog.shape[1]
    df_resid = nobs - k_exog
    assert list(mvt.results) == [f"x{i}" for i in range(k_exog)]
    for i in range(k_exog):
        stat = mvt[f"x{i}"]["stat"]
        assert_allclose(mvt[f"x{i}"]["contrast_L"], np.eye(k_exog)[[i]])
        assert_allclose(
            stat.to_numpy(float), mvt_ols[f"x{i}"]["stat"].to_numpy(float), rtol=1e-12
        )
        # The Wald test that the coefficients of exog i are zero for all endog
        # is T^2 / k_endog, and the Hotelling-Lawley trace is T^2 / df_resid
        restrictions = np.eye(k_exog * k_endog)[i::k_exog]
        wald = res.wald_test(restrictions, scalar=True)
        t2 = k_endog * wald.statistic
        assert_allclose(
            stat.loc["Hotelling-Lawley trace", "Value"], t2 / df_resid, rtol=1e-8
        )
        f_value = (df_resid - k_endog + 1) / (k_endog * df_resid) * t2
        assert_allclose(stat["F Value"].to_numpy(float), f_value, rtol=1e-8)


@pytest.mark.parametrize("model", models)
def test_exog_1D_array(model):
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ 0 + Depleted", data
    )
    r = mod.fit(method="svd", **fit_kwds(model))
    r0 = r.mv_test()
    a = [
        [0.0019, 8.0000, 20.0000, 55.0013, 0.0000],
        [1.8112, 8.0000, 22.0000, 26.3796, 0.0000],
        [97.8858, 8.0000, 12.1818, 117.1133, 0.0000],
        [93.2742, 4.0000, 11.0000, 256.5041, 0.0000],
    ]
    assert_array_almost_equal(r0["Depleted"]["stat"].values, a, decimal=4)


@pytest.mark.parametrize("model", models)
def test_list_endog_exog(model):
    mgr = FormulaManager()
    endog, exog = mgr.get_matrices(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    endog, exog = endog.to_numpy(), exog.to_numpy()
    hypotheses = [("Drug", np.eye(6)[1:3]), ("Depleted", np.eye(6)[[3]])]
    res = model(endog.tolist(), exog.tolist()).fit()
    expected = model(endog, exog).fit().mv_test(hypotheses)
    mvt = res.mv_test(hypotheses)
    for key in ["Drug", "Depleted"]:
        assert_allclose(
            mvt[key]["stat"].to_numpy(float),
            expected[key]["stat"].to_numpy(float),
            rtol=1e-12,
        )
    if model is MultivariateLS:
        for k in range(endog.shape[1]):
            res_ols = OLS(endog[:, k], exog).fit()
            assert_allclose(res.params[:, k], res_ols.params, rtol=1e-10)
    for endog_1 in [endog[:, 0].tolist(), endog[:, :1].tolist()]:
        with pytest.raises(ValueError, match="more than one dependent variable"):
            model(endog_1, exog.tolist())


def test_endog_1D_array():
    with pytest.raises(ValueError):
        _MultivariateOLS.from_formula("Histamine0 ~ 0 + Depleted", data)


def test_mvols_results_no_summary():
    # _MultivariateOLSResults only provides mv_test; it has no summary
    res = _MultivariateOLS.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug", data
    ).fit()
    with pytest.raises(NotImplementedError):
        res.summary()
    # str and repr are the default representation of the object
    expected = object.__repr__(res)
    assert expected.startswith(
        "<statsmodels.multivariate.multivariate_ols._MultivariateOLSResults object"
    )
    assert str(res) == expected
    assert repr(res) == expected


@pytest.mark.parametrize("model", models)
def test_affine_hypothesis(model):
    # Testing affine hypothesis, compared with R car linearHypothesis
    # Note: The test statistis Phillai, Wilks, Hotelling-Lawley
    # and Roy are the same as R output but the approximate F and degree
    # of freedoms can be different. This is due to the fact that this
    # implementation is based on SAS formula [1]
    mod = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted", data
    )
    r = mod.fit(method="svd", **fit_kwds(model))
    L = np.array([[0, 1.2, 1.1, 1.3, 1.5, 1.4], [0, 3.2, 2.1, 3.3, 5.5, 4.4]])
    M = None
    C = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    r0 = r.mv_test(hypotheses=[("test1", L, M, C)])
    a = [
        [0.0269, 8.0000, 12.0000, 7.6441, 0.0010],
        [1.4277, 8.0000, 14.0000, 4.3657, 0.0080],
        [19.2678, 8.0000, 6.6316, 13.7940, 0.0016],
        [18.3470, 4.0000, 7.0000, 32.1072, 0.0001],
    ]
    assert_array_almost_equal(r0["test1"]["stat"].values, a, decimal=4)
    r0.summary(show_contrast_L=True, show_transform_M=True, show_constant_C=True)


@pytest.mark.parametrize("model", models)
def test_one_row_hypothesis_transform_constant(model):
    # L * B * M = C with one row in L has an exact Hotelling T^2 test
    formula = "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug + Depleted"
    mod = model.from_formula(formula, data)
    res = mod.fit(**fit_kwds(model))
    L = np.array([[0.0, 1.0, -1.0, 0.0]])
    M = np.array([[1.0, 0, 0], [-1, 1, 0], [0, -1, 1], [0, 0, -1]])
    C = np.array([[0.1, -0.2, 0.3]])
    mvt = res.mv_test(hypotheses=[("h", L, M, C)])
    expected = hotelling_one_row(mod.endog, mod.exog, L, M, C)
    assert_allclose(mvt["h"]["stat"].to_numpy(float), expected, rtol=1e-8)
    assert_allclose(mvt["h"]["constant_C"], C)
    # A single string defines the same contrast and transform
    mvt_str = res.mv_test(
        hypotheses=[
            ("h", "Drug[T.Trimethaphan] = Drug[T.placebo]", "Histamine1 - Histamine3")
        ]
    )
    assert_allclose(mvt_str["h"]["contrast_L"], L)
    assert_allclose(mvt_str["h"]["transform_M"], M[:, [1]])
    expected = hotelling_one_row(mod.endog, mod.exog, L, M[:, [1]])
    assert_allclose(mvt_str["h"]["stat"].to_numpy(float), expected, rtol=1e-8)


@pytest.mark.parametrize("show_contrast_L", [True, False])
@pytest.mark.parametrize("show_transform_M", [True, False])
@pytest.mark.parametrize("show_constant_C", [True, False])
def test_mv_test_summary_tables(show_contrast_L, show_transform_M, show_constant_C):
    res = MultivariateLS.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug", data
    ).fit(use_endog_names=True)
    L = np.array([[0.0, 1.0, -1.0]])
    M = np.array([[1.0, 0], [-1, 1], [0, -1], [0, 0]])
    C = np.array([[0.1, -0.2]])
    mvt = res.mv_test(hypotheses=[("h", L, M, C), ("Drug", np.eye(3)[1:])])
    smry = mvt.summary(
        show_contrast_L=show_contrast_L,
        show_transform_M=show_transform_M,
        show_constant_C=show_constant_C,
    )
    assert str(mvt) == str(mvt.summary())
    # Per hypothesis: a spacer, the statistics, and a label and a table for
    # each matrix shown
    tables = smry.tables
    n_extra = show_contrast_L + show_transform_M + show_constant_C
    assert len(tables) == 2 * (2 + 2 * n_extra)
    exog_names = res.model.exog_names
    endog_names = res.model.endog_names
    for start, key in [(0, "h"), (2 + 2 * n_extra, "Drug")]:
        stat = tables[start + 1]
        assert stat.columns[0] == key
        assert_allclose(
            stat.iloc[:, 1:].to_numpy(float), mvt[key]["stat"].to_numpy(float)
        )
        shown = []
        if show_contrast_L:
            shown.append(("contrast L=", mvt[key]["contrast_L"], exog_names, None))
        if show_transform_M:
            shown.append(("transform M=", mvt[key]["transform_M"], None, endog_names))
        if show_constant_C:
            shown.append(("constant C=", mvt[key]["constant_C"], None, None))
        for j, (label, value, columns, index) in enumerate(shown):
            label_row = tables[start + 2 + 2 * j].iloc[0, :2]
            assert [str(val).strip() for val in label_row] == [key, label]
            table = tables[start + 3 + 2 * j]
            assert_allclose(table.to_numpy(float), value)
            if columns is not None:
                assert table.columns.tolist() == columns
            if index is not None:
                assert table.index.tolist() == index
    expected = {"h": (L, M, C), "Drug": (np.eye(3)[1:], np.eye(4), np.zeros((2, 4)))}
    for key, (L_, M_, C_) in expected.items():
        assert_allclose(mvt[key]["contrast_L"], L_)
        assert_allclose(mvt[key]["transform_M"], M_)
        assert_allclose(mvt[key]["constant_C"], C_)


@pytest.mark.parametrize(
    "hypothesis, match",
    [
        (("h",), "tuple of length 2, 3 or 4"),
        (("h", np.eye(3)[[1]], None, np.zeros((1, 4)), None), "tuple of length"),
        (("h", np.eye(3)[[1]], None, [[0.0, 0.0, 0.0, 0.0]]), "must be a 2-d array"),
        (("h", np.eye(3)[[1]], None, np.zeros((2, 4))), "contrast L and constant C"),
        (("h", np.eye(3)[[1]], np.eye(4)[:, :2], np.zeros((1, 4))), "transform M and"),
    ],
)
@pytest.mark.parametrize("model", models)
def test_invalid_hypothesis_raises(model, hypothesis, match):
    res = model.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug", data
    ).fit(**fit_kwds(model))
    with pytest.raises(ValueError, match=match):
        res.mv_test(hypotheses=[hypothesis])


@pytest.mark.parametrize(
    "rhs, k_exog, k_constant",
    [
        ("read + write + prog", 5, 1),
        # no constant
        ("read + write - 1", 2, 0),
        # a full set of dummies is an implicit constant
        ("prog + read - 1", 4, 1),
    ],
)
@pytest.mark.parametrize("pandas", [True, False])
def test_df_model(rhs, k_exog, k_constant, pandas):
    formula = "locus_of_control + self_concept + motivation ~ " + rhs
    mod = MultivariateLS.from_formula(formula, data_mvreg)
    endog, exog = mod.data.orig_endog, mod.data.orig_exog
    if not pandas:
        endog, exog = mod.endog, mod.exog
    res = MultivariateLS(endog, exog).fit(use_endog_names=True)
    assert res.model.k_constant == k_constant
    # the sum of the df_model of the OLS regressions of the three equations
    expected = sum(OLS(mod.endog[:, k], mod.exog).fit().df_model for k in range(3))
    assert_allclose(expected, 3 * (k_exog - k_constant), rtol=1e-15)
    assert_allclose(res.df_model, expected, rtol=1e-15)
    top = res.summary().tables[0]
    shown = {row[2].strip(): row[3].strip() for row in top.data}
    assert shown["Df Model:"] == str(3 * (k_exog - k_constant))


class CheckMVConsistent:

    def test_basic(self):
        res = self.res
        tt = res.t_test(np.eye(res.params.size))
        assert_allclose(tt.effect, res.params.to_numpy().ravel(order="F"), rtol=1e-13)
        assert_allclose(tt.sd, res.bse.to_numpy().ravel(order="F"), rtol=1e-13)
        assert_allclose(tt.tvalue, res.tvalues.to_numpy().ravel(order="F"), rtol=1e-13)
        assert_allclose(tt.pvalue, res.pvalues.to_numpy().ravel(order="F"), rtol=1e-13)
        assert_allclose(tt.conf_int(), res.conf_int().to_numpy(), rtol=1e-13)

        exog_names = res.model.exog_names
        endog_names = res.model.endog_names

        # hypothesis test for one parameter:
        for xn in exog_names:
            cnx = []
            for yn in endog_names:
                cn = f"y{yn}_{xn}"
                tt = res.t_test(cn, future_shape=True)
                mvt = res.mv_test(hypotheses=[("one", [xn], [yn])])
                assert_allclose(
                    tt.pvalue, mvt.summary_frame["Pr > F"].iloc[0], rtol=1e-10
                )
                cnx.append(cn)

            # wald test effect of an exog is zero across all endog
            # test methods are only asymptotically equivalent
            tt = res.wald_test(cnx, scalar=True)
            mvt = res.mv_test(hypotheses=[(xn, [xn], endog_names)])
            assert_allclose(
                tt.pvalue, mvt.summary_frame["Pr > F"].iloc[0], rtol=0.1, atol=1e-20
            )

    def test_ols(self):
        res1 = self.res._results  # use numpy results, not pandas
        endog = res1.model.endog
        exog = res1.model.exog
        k_endog = endog.shape[1]
        k_exog = exog.shape[1]

        for k in range(k_endog):
            res_ols = OLS(endog[:, k], exog).fit()
            assert_allclose(res1.params[:, k], res_ols.params, rtol=1e-12)
            assert_allclose(res1.bse[:, k], res_ols.bse, rtol=1e-13)
            assert_allclose(res1.tvalues[:, k], res_ols.tvalues, rtol=1e-12)
            assert_allclose(res1.pvalues[:, k], res_ols.pvalues, rtol=1e-12, atol=1e-15)
            # todo: why does conf_int have endog at axis=0
            assert_allclose(res1.conf_int()[k], res_ols.conf_int(), rtol=1e-10)

            idx0 = k * k_exog
            idx1 = (k + 1) * k_exog
            # rtol: the covariance of MultivariateLS differs from the exact
            # value by up to 1e-12 relative on these data
            assert_allclose(
                res1.cov_params()[idx0:idx1, idx0:idx1],
                res_ols.cov_params(),
                rtol=5e-12,
            )

            assert_allclose(res1.resid[:, k], res_ols.resid, rtol=1e-10)
            # atol: a fitted value near zero is a difference of much larger
            # terms, so only its absolute rounding error is small
            fitted = res_ols.fittedvalues
            assert_allclose(
                res1.fittedvalues[:, k],
                fitted,
                rtol=1e-10,
                atol=1e-12 * np.abs(fitted).max(),
            )

    @option_context("future.pandas_predict", True)
    def test_predict(self):
        # predictions for new data are those of OLS for each endog
        res = self.res
        exog_new = res.model.exog[:7] + np.linspace(-1, 1, res.model.exog.shape[1])
        pred = res.model.predict(res.params.to_numpy(), exog=exog_new.tolist())
        assert isinstance(pred, np.ndarray)
        assert pred.shape == (7, res.model.endog.shape[1])
        for k in range(res.model.endog.shape[1]):
            res_ols = OLS(res.model.endog[:, k], res.model.exog).fit()
            assert_allclose(pred[:, k], res_ols.predict(exog_new), rtol=1e-10)
        assert_allclose(res.predict(), res.fittedvalues, rtol=1e-13)


class TestMultivariateLS(CheckMVConsistent):

    @classmethod
    def setup_class(cls):
        formula2 = (
            "locus_of_control + self_concept + motivation ~ "
            "read + write + science + prog"
        )
        mod = MultivariateLS.from_formula(formula2, data=data_mvreg)
        cls.res = mod.fit(use_endog_names=True)
        # ttn = cls.res.mv_test()


ENDOG_MVREG = ["locus_of_control", "self_concept", "motivation"]
FORMULA_MVREG = " + ".join(ENDOG_MVREG) + " ~ read + write + prog"
ENDOG_COLUMN_RESULTS = ("params", "bse", "tvalues", "pvalues")


def test_use_endog_names_default_warns_once():
    # With pandas data, fit warns once; the results do not warn when read
    mod = MultivariateLS.from_formula(FORMULA_MVREG, data=data_mvreg)
    with pytest.warns(FutureWarning, match="use_endog_names=False") as record:
        res = mod.fit()
    assert len(record) == 1
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frames = [getattr(res, attr) for attr in ENDOG_COLUMN_RESULTS]
        frames.append(res.predict(data_mvreg.iloc[3:8]))
    for frame in frames:
        assert list(frame.columns) == [0, 1, 2]


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("use_endog_names", [True, False])
def test_use_endog_names(use_endog_names, named):
    # A DataFrame endog has its own names, an ndarray endog next to a
    # DataFrame exog has the names y1, y2, y3
    mod = MultivariateLS.from_formula(FORMULA_MVREG, data=data_mvreg)
    endog = mod.data.orig_endog if named else mod.endog
    names = ENDOG_MVREG if named else ["y1", "y2", "y3"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = MultivariateLS(endog, mod.data.orig_exog).fit(
            use_endog_names=use_endog_names
        )
        frames = {attr: getattr(res, attr) for attr in ENDOG_COLUMN_RESULTS}
        pred = res.predict(mod.data.orig_exog.iloc[3:8])
    columns = names if use_endog_names else [0, 1, 2]
    for k in range(3):
        res_ols = OLS(mod.endog[:, k], mod.exog).fit()
        for attr, frame in frames.items():
            assert list(frame.columns) == columns
            assert list(frame.index) == mod.exog_names
            assert_allclose(frame.iloc[:, k], getattr(res_ols, attr), rtol=1e-10)
        assert_allclose(pred.iloc[:, k], res_ols.fittedvalues[3:8], rtol=1e-10)
    assert list(pred.columns) == columns
    assert list(pred.index) == list(data_mvreg.index[3:8])
    # resid and fittedvalues use the endog names in all cases
    assert list(res.resid.columns) == names
    assert list(res.fittedvalues.columns) == names


@pytest.mark.parametrize("use_endog_names", [None, True, False])
def test_use_endog_names_ndarray(use_endog_names):
    # With ndarray data, params are ndarrays: fit does not warn, and only a
    # DataFrame returned by predict has the columns 0, 1, 2 or y1, y2, y3
    mod = MultivariateLS.from_formula(FORMULA_MVREG, data=data_mvreg)
    exog_new = pd.DataFrame(mod.exog[3:8], index=data_mvreg.index[3:8])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = MultivariateLS(mod.endog, mod.exog).fit(use_endog_names=use_endog_names)
    assert isinstance(res.params, np.ndarray)
    if use_endog_names is None:
        # the first DataFrame prediction warns, once
        with pytest.warns(FutureWarning, match="use_endog_names=False") as record:
            res.predict(exog_new)
        assert len(record) == 1
        assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = res.predict(exog_new)
        assert isinstance(res.predict(mod.exog[3:8]), np.ndarray)
    assert list(pred.columns) == (["y1", "y2", "y3"] if use_endog_names else [0, 1, 2])
    assert_allclose(pred.to_numpy(), mod.exog[3:8] @ res.params, rtol=1e-13)


def test_use_endog_names_integer_names():
    # The endog names are 0, 1, 2: the columns do not change, nothing warns
    mod = MultivariateLS.from_formula(FORMULA_MVREG, data=data_mvreg)
    endog = pd.DataFrame(mod.endog, index=data_mvreg.index)
    exog = mod.data.orig_exog
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = MultivariateLS(endog, exog).fit()
        frames = [getattr(res, attr) for attr in ENDOG_COLUMN_RESULTS]
        frames.append(res.predict(exog.iloc[3:8]))
    for frame in frames:
        assert list(frame.columns) == [0, 1, 2]


@pytest.mark.parametrize("value", [1, "True"])
def test_use_endog_names_invalid(value):
    mod = MultivariateLS.from_formula(FORMULA_MVREG, data=data_mvreg)
    with pytest.raises(TypeError, match="use_endog_names"):
        mod.fit(use_endog_names=value)


@pytest.mark.parametrize("use_t", [True, False])
def test_use_t(use_t):
    formula = "locus_of_control + self_concept + motivation ~ read + write + prog"
    res = MultivariateLS.from_formula(formula, data=data_mvreg).fit(
        use_t=use_t, use_endog_names=True
    )
    assert res.use_t is use_t
    tvalues = res.tvalues.to_numpy()
    assert_allclose(tvalues, res.params.to_numpy() / res.bse.to_numpy(), rtol=1e-13)
    dist = stats.t(res.df_resid) if use_t else stats.norm
    assert_allclose(res.pvalues.to_numpy(), 2 * dist.sf(np.abs(tvalues)), rtol=1e-10)
    q = dist.ppf(0.95)
    ci = res.conf_int(alpha=0.1)
    params = res.params.to_numpy().ravel(order="F")
    bse = res.bse.to_numpy().ravel(order="F")
    assert_allclose(ci["lower"], params - q * bse, rtol=1e-12)
    assert_allclose(ci["upper"], params + q * bse, rtol=1e-12)


def test_multivariate_ls_results_summary():
    # MultivariateLSResults.summary is exported via the multivariate api
    # but had no direct test coverage: existing tests call mv_test()
    # rather than summary() on the fit result itself.
    mod = MultivariateLS.from_formula(
        "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted",
        data,
    )
    res = mod.fit(method="svd", use_endog_names=True)
    smry = res.summary()
    text = str(smry)

    assert "MultivariateLS Regression Results" in text
    for name in ["Histamine0", "Histamine1", "Histamine3", "Histamine5"]:
        assert name in text
    assert str(res.model.endog.shape[0]) in text  # No. Observations

    custom = res.summary(title="Custom Title")
    assert "Custom Title" in str(custom)

    # Names for the top table, the exog rows and the endog tables
    xname = tuple(f"b{i}" for i in range(res.params.shape[0]))
    yname_list = ("h0", "h1", "h3", "h5")
    named = res.summary(yname="log histamine", xname=xname, yname_list=yname_list)
    top, params_table = named.tables
    assert top.data[0][1].strip() == "log histamine"
    text = params_table.as_text()
    for name in xname + yname_list:
        assert name in text
    for name in res.model.exog_names + res.model.endog_names:
        assert name not in text
    # the table has a header row per endog and one row per exog
    rows = [row for row in params_table.data if row[0].strip() in xname]
    assert len(rows) == res.params.size
    coefs = np.array([float(row[1]) for row in rows])
    # atol: the table shows the coefficients rounded to 4 decimals
    assert_allclose(coefs, res.params.to_numpy().ravel(order="F"), atol=5e-5)


def test_resid_distance_and_hat_matrix_diag():
    rs = np.random.RandomState(20260821)
    n, k_endog, k_exog = 40, 3, 2
    exog = np.column_stack([np.ones(n), rs.standard_normal((n, k_exog))])
    beta = rs.standard_normal((k_exog + 1, k_endog))
    endog = exog @ beta + rs.standard_normal((n, k_endog))

    mod = MultivariateLS(endog, exog)
    res = mod.fit(method="svd")

    resid = res.resid
    cov = res.cov_resid
    expected_dist = (resid * np.linalg.solve(cov, resid.T).T).sum(1)
    assert_allclose(res.resid_distance, expected_dist)
    assert np.all(res.resid_distance >= 0)

    pinv_exog = np.linalg.pinv(exog)
    expected_hd = (exog * pinv_exog.T).sum(1)
    assert_allclose(res._hat_matrix_diag, expected_hd)
    # OLS leverage: diagonal of a projection matrix, sums to the rank
    assert_allclose(res._hat_matrix_diag.sum(), np.linalg.matrix_rank(exog),
                    atol=1e-8)
    assert np.all(res._hat_matrix_diag > -1e-10)
    assert np.all(res._hat_matrix_diag < 1 + 1e-10)


MV_TEST_STATS = [
    "Wilks' lambda",
    "Pillai's trace",
    "Hotelling-Lawley trace",
    "Roy's greatest root",
]


def check_mv_test_summary(res, shown_df):
    # Compare the rows of the summary of mv_test with the tables of the tests.
    # shown_df gives (Num DF, Den DF) as shown, by hypothesis and statistic,
    # None if not an integer. The other values are shown with 4 decimals
    shown = {}
    key = None
    for line in res.summary().as_text().splitlines():
        line = line.strip()
        if line.split(" ")[0] in res.results:
            key = line.split(" ")[0]
        for label in MV_TEST_STATS:
            if line.startswith(label):
                shown[key, label] = line[len(label) :].split()
    for key, key_df in shown_df.items():
        stat = res[key]["stat"]
        for label, row in zip(stat.index, stat.to_dict("records"), strict=True):
            dfs = dict(zip(["Num DF", "Den DF"], key_df[label], strict=True))
            expected = [dfs.get(col) or f"{val:.4f}" for col, val in row.items()]
            assert shown[key, label] == expected


def test_mv_test_summary_integer_df():
    formula = "Histamine0 + Histamine1 + Histamine3 + Histamine5 ~ Drug * Depleted"
    res = _MultivariateOLS.from_formula(formula, data).fit().mv_test()
    shown_df = dict.fromkeys(MV_TEST_STATS, ("4", "6"))
    shown_df_drug = {
        "Wilks' lambda": ("8", "12"),
        "Pillai's trace": ("8", "14"),
        "Hotelling-Lawley trace": ("8", None),
        "Roy's greatest root": ("4", "7"),
    }
    check_mv_test_summary(
        res,
        {
            "Intercept": shown_df,
            "Drug": shown_df_drug,
            "Depleted": shown_df,
            "Drug:Depleted": shown_df_drug,
        },
    )


@pytest.mark.parametrize(
    "exog, den_df",
    # The Den DF of the Hotelling-Lawley trace of the intercept is an integer
    # that is computed as 591.99999999999... and 594.00000000000...
    [("read + write + science + prog", "592"), ("read + prog", "594")],
)
def test_mv_test_summary_integer_df_rounding(exog, den_df):
    formula = "locus_of_control + self_concept + motivation ~ " + exog
    res = _MultivariateOLS.from_formula(formula, data_mvreg).fit().mv_test()
    shown_df = dict.fromkeys(MV_TEST_STATS, ("3", den_df))
    check_mv_test_summary(res, {"Intercept": shown_df})


def test_resid_distance_labels():
    # a Series with pandas data
    rng = np.random.default_rng(0)
    index = pd.Index([f"r{i}" for i in range(40)])
    exog = pd.DataFrame({"const": 1.0, "x": rng.normal(size=40)}, index=index)
    endog = pd.DataFrame(rng.normal(size=(40, 3)), index=index, columns=list("abc"))
    res = MultivariateLS(endog, exog).fit()
    assert isinstance(res.resid_distance, pd.Series)
    pd.testing.assert_index_equal(res.resid_distance.index, index)
    res_np = MultivariateLS(endog.to_numpy(), exog.to_numpy()).fit()
    assert type(res_np.resid_distance) is np.ndarray
    assert_allclose(res.resid_distance, res_np.resid_distance, rtol=1e-10)


def test_across_equations_against_r():
    # R 4.6.2: lm with a matrix response, vcov, mahalanobis of the residuals, and
    # tests of coefficients of several equations with multcomp::glht (t tests)
    # and car::linearHypothesis (F test)
    # tests/results/generate_results_multivariate.R
    path = Path(__file__).resolve().parent / "results"
    text = (path / "results_multivariate_r.json").read_text(encoding="utf-8")
    ref = json.loads(text)["mv"]
    prog = data_mvreg["prog"]
    exog = data_mvreg[["read", "write", "science"]].assign(
        general=(prog == "general").astype(float),
        vocational=(prog == "vocational").astype(float),
    )
    exog.insert(0, "const", 1.0)
    res = MultivariateLS(data_mvreg[ENDOG_MVREG].to_numpy(), exog.to_numpy()).fit()
    assert res.df_resid == ref["df_resid"]
    assert_allclose(res.params, ref["params"], rtol=1e-9)
    # the parameters are stacked by equation in both packages
    assert_allclose(res.cov_params(), ref["cov_params"], rtol=1e-9)
    assert_allclose(res.cov_resid, ref["cov_resid"], rtol=1e-10)
    assert_allclose(res.resid_distance[:10], ref["resid_distance"], rtol=1e-10)

    # b_read equal in the three equations, and b_write of the first equation
    # equal to twice b_science of the third
    contrasts = np.array(ref["K"])
    tt = res.t_test(contrasts)
    assert_allclose(np.squeeze(tt.effect), ref["effect"], rtol=1e-9)
    assert_allclose(np.squeeze(tt.sd), ref["sd"], rtol=1e-9)
    assert_allclose(np.squeeze(tt.tvalue), ref["tvalue"], rtol=1e-9)
    assert_allclose(np.squeeze(tt.pvalue), ref["pvalue"], rtol=1e-9)
    wt = res.wald_test(contrasts, scalar=True)
    assert_allclose(wt.statistic, ref["F"], rtol=1e-9)
    assert_allclose(wt.pvalue, ref["F_pvalue"], rtol=1e-9)
    assert (wt.df_num, wt.df_denom) == (ref["F_df"], ref["F_df_resid"])


@pytest.mark.parametrize(
    "endog_units, exog_units",
    [
        ([1, 1], [1, 1, 1]),
        ([1, 1], [1, 1e9, 1]),
        ([1, 1], [1, 1, 1e-9]),
        ([1e9, 1], [1, 1, 1]),
        ([1e9, 1], [1, 1e9, 1]),
    ],
)
@pytest.mark.parametrize("model", [*models, MANOVA])
def test_mv_test_rank_units(model, endog_units, exog_units):
    # Joint test of realgdp and unemp in
    # lm(cbind(realcons, realinv) ~ realgdp + unemp) on macrodata, R 4.6.2,
    # car 3.1.5, linearHypothesis(fit, c("realgdp = 0", "unemp = 0")). The
    # statistics do not depend on the units, and R does not run with realgdp
    # in dollars. realgdp is in billions in macrodata.
    data = macrodata.load_pandas().data
    endog = data[["realcons", "realinv"]].to_numpy() * endog_units
    exog = data[["realgdp", "unemp"]].to_numpy()
    exog = np.column_stack([np.ones(len(exog)), exog]) * exog_units
    mod = model(endog, exog)
    res = mod if model is MANOVA else mod.fit()
    mv = res.mv_test([("slopes", np.eye(3)[1:])])
    stat = mv.results["slopes"]["stat"].astype(float)

    value = [0.000911580265, 1.362884613386, 696.913097210961, 696.339982040860]
    assert_allclose(stat["Value"], value, rtol=1e-8)
    assert_allclose(stat["Num DF"], [4, 4, 4, 2], rtol=1e-12)
    # the Den DF of the Hotelling-Lawley trace is McKeon's, not that of car
    assert_allclose(stat["Den DF"].iloc[[0, 1, 3]], [398, 400, 200], rtol=1e-12)
    f_value = stat["F Value"].iloc[[0, 1, 3]]
    expected = [3196.0326858099, 213.914879788, 69633.998204086]
    assert_allclose(f_value, expected, rtol=1e-8)
