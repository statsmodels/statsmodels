from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest
from scipy import stats

import statsmodels.formula
from statsmodels.formula._manager import HAVE_FORMULAIC, HAVE_PATSY
from statsmodels.multivariate.manova import MANOVA
from statsmodels.multivariate.multivariate_ols import (
    MultivariateTestResults,
    multivariate_stats,
)
from statsmodels.tools import add_constant

ENGINES = (["patsy"] if HAVE_PATSY else []) + (["formulaic"] if HAVE_FORMULAIC else [])


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(statsmodels.formula.options, "formula_engine", request.param)
    return request.param


# Example data
# https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/
#     viewer.htm#statug_introreg_sect012.htm
X = pd.DataFrame(
    [
        ["Minas Graes", 2.068, 2.070, 1.580],
        ["Minas Graes", 2.068, 2.074, 1.602],
        ["Minas Graes", 2.090, 2.090, 1.613],
        ["Minas Graes", 2.097, 2.093, 1.613],
        ["Minas Graes", 2.117, 2.125, 1.663],
        ["Minas Graes", 2.140, 2.146, 1.681],
        ["Matto Grosso", 2.045, 2.054, 1.580],
        ["Matto Grosso", 2.076, 2.088, 1.602],
        ["Matto Grosso", 2.090, 2.093, 1.643],
        ["Matto Grosso", 2.111, 2.114, 1.643],
        ["Santa Cruz", 2.093, 2.098, 1.653],
        ["Santa Cruz", 2.100, 2.106, 1.623],
        ["Santa Cruz", 2.104, 2.101, 1.653],
    ],
    columns=["Loc", "Basal", "Occ", "Max"],
)


def test_manova_sas_example():
    # Results should be the same as figure 4.5 of
    # https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/
    # viewer.htm#statug_introreg_sect012.htm
    mod = MANOVA.from_formula("Basal + Occ + Max ~ Loc", data=X)
    r = mod.mv_test()
    assert_almost_equal(
        r["Loc"]["stat"].loc["Wilks' lambda", "Value"], 0.60143661, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Pillai's trace", "Value"], 0.44702843, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Value"], 0.58210348, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Value"], 0.35530890, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Wilks' lambda", "F Value"], 0.77, decimal=2
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Pillai's trace", "F Value"], 0.86, decimal=2
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "F Value"], 0.75, decimal=2
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "F Value"], 1.07, decimal=2
    )
    assert_almost_equal(r["Loc"]["stat"].loc["Wilks' lambda", "Num DF"], 6, decimal=3)
    assert_almost_equal(r["Loc"]["stat"].loc["Pillai's trace", "Num DF"], 6, decimal=3)
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Num DF"], 6, decimal=3
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Num DF"], 3, decimal=3
    )
    assert_almost_equal(r["Loc"]["stat"].loc["Wilks' lambda", "Den DF"], 16, decimal=3)
    assert_almost_equal(r["Loc"]["stat"].loc["Pillai's trace", "Den DF"], 18, decimal=3)
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Den DF"], 9.0909, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Den DF"], 9, decimal=3
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Wilks' lambda", "Pr > F"], 0.6032, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Pillai's trace", "Pr > F"], 0.5397, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Pr > F"], 0.6272, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Pr > F"], 0.4109, decimal=4
    )


# Five measurements on ten subjects (simulated, rounded): few residual degrees
# of freedom relative to the number of responses, df_resid <= k_endog + 1
SMALL = pd.DataFrame(
    [
        ["A", "a", 55.0, 11.61, 13.29, 13.59, 13.70, 12.08],
        ["A", "a", 41.9, 11.71, 11.16, 12.61, 12.19, 11.54],
        ["A", "a", 34.1, 9.78, 10.94, 11.92, 10.47, 10.95],
        ["A", "b", 30.7, 10.49, 10.86, 13.23, 11.90, 11.76],
        ["B", "b", 38.5, 10.08, 11.61, 12.05, 13.02, 11.71],
        ["B", "b", 35.7, 11.92, 11.69, 14.23, 12.99, 11.67],
        ["B", "c", 36.8, 11.38, 12.83, 11.89, 12.40, 12.36],
        ["C", "c", 40.4, 14.36, 14.01, 13.17, 12.95, 13.55],
        ["C", "d", 57.3, 13.10, 13.85, 14.25, 15.84, 13.90],
        ["C", "d", 25.7, 11.77, 13.85, 14.20, 15.45, 12.99],
    ],
    columns=["g3", "g4", "x", "y1", "y2", "y3", "y4", "y5"],
)


# Hotelling-Lawley row (value, num df, den df, F, p-value) from R 4.6.2, car:
#   fit <- lm(cbind(y1, y2, y3, y4, y5) ~ <rhs>, data = SMALL)
#   linearHypothesis(fit, L)  # L the treatment-coded contrast of the term
# The test uses 2 (s n + 1) denominator degrees of freedom when n <= 0, with
# s = min(p, q), n = (df_resid - p - 1) / 2, as do SAS and R's summary.manova.
@pytest.mark.parametrize(
    "rhs, term, expected",
    [
        ("g3 + x", "Intercept", [84.9425893476991, 5, 2, 33.9770357390796, 0.028835825169]),
        ("g3 + x", "g3", [10.1836189048369, 10, 2, 1.01836189048369, 0.592029122560376]),
        ("g3 + x", "x", [1.65025158748424, 5, 2, 0.660100634993695, 0.694044940297353]),
        ("g4", "Intercept", [639.265222641795, 5, 2, 255.706089056718, 0.0039000592258]),
        ("g4", "g4", [22.0781328200553, 15, 2, 0.981250347558013, 0.615405050912219]),
        ("g4 + x", "x", [2.59538559709297, 5, 1, 0.519077119418595, 0.776188886983331]),
        ("g4 + x", "Intercept", [120.230288339512, 5, 1, 24.0460576679025, 0.15355028030]),
    ],
)
def test_manova_hotelling_lawley_small_sample(rhs, term, expected):
    mod = MANOVA.from_formula(f"y1 + y2 + y3 + y4 + y5 ~ {rhs}", data=SMALL)
    stat = mod.mv_test()[term]["stat"]
    hotelling = stat.loc["Hotelling-Lawley trace"].to_numpy(float)
    assert_allclose(hotelling, expected, rtol=1e-8)
    if term in ("Intercept", "x"):
        # One hypothesis row: all four statistics have the same exact F test
        assert_allclose(stat["F Value"].to_numpy(float), expected[3], rtol=1e-8)
        assert_allclose(stat["Pr > F"].to_numpy(float), expected[4], rtol=1e-8)


@pytest.mark.parametrize("n", [0.5, 1.5, 2, 7.5, 40])
@pytest.mark.parametrize("q", [1, 2, 4])
@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_hotelling_lawley_den_df_mckeon(p, q, n):
    # McKeon's denominator degrees of freedom, n = (df_resid - p - 1) / 2 > 0
    b = (p + 2 * n) * (q + 2 * n) / 2 / (2 * n + 1) / (n - 1)
    den_df = 4 + (p * q + 2) / (b - 1)
    eigenvals = np.linspace(0.2, 0.6, min(p, q))
    trace = np.sum(eigenvals / (1 - eigenvals))
    f_value = den_df / (p * q) * trace / ((den_df - 2) / 2 / n)

    df_resid = round(2 * n + p + 1)
    stat = multivariate_stats(eigenvals, p, q, df_resid)
    hotelling = stat.loc["Hotelling-Lawley trace"]
    assert_allclose(hotelling["Value"], trace, rtol=1e-12)
    assert_allclose(hotelling["Num DF"], p * q, rtol=1e-12)
    assert_allclose(hotelling["Den DF"], den_df, rtol=1e-12)
    assert_allclose(hotelling["F Value"], f_value, rtol=1e-12)
    if min(p, q) == 1:
        assert_allclose(hotelling["Den DF"], 2 * n + 2, rtol=1e-12)


# R 4.6.2 on results/manova_hl.csv (simulated: a covariate x, a factor g with
# three levels and three responses that depend on x):
#   d <- read.csv("manova_hl.csv")
#   f <- manova(cbind(y0, y1, y2) ~ g + x, d)
#   summary(f, test = test)$stats["x", ]  # x is entered last
# for test = "Wilks", "Pillai", "Hotelling-Lawley" and "Roy". All four have
# F 9.950330485612 with 3 and 54 degrees of freedom, p-value 2.53015784225261e-05
def test_manova_one_row_hypothesis_df():
    path = Path(__file__).parent / "results" / "manova_hl.csv"
    data = pd.read_csv(path)
    stat = MANOVA.from_formula("y0 + y1 + y2 ~ x + g", data).mv_test()["x"]["stat"]
    value = [0.643999540873617, 0.356000459126383, 0.552796138089556, 0.552796138089556]
    assert_allclose(stat["Value"].to_numpy(float), value, rtol=1e-12)
    assert_allclose(stat["Num DF"].to_numpy(float), 3, rtol=1e-14)
    # n = (df_resid - p - 1) / 2 = (56 - 3 - 1) / 2: the Hotelling-Lawley trace
    # has 2 n + 2 = 54 denominator degrees of freedom, as the other statistics
    assert_allclose(stat["Den DF"].to_numpy(float), 54, rtol=1e-14)
    assert_allclose(stat["F Value"].to_numpy(float), 9.950330485612, rtol=1e-12)
    assert_allclose(stat["Pr > F"].to_numpy(float), 2.53015784225261e-05, rtol=1e-11)


def test_mv_test_hotelling_lawley_n_one():
    # df_resid = 9 - 4 = p + 3 gives n = 1, where McKeon's formula divided by
    # n - 1 = 0. The denominator degrees of freedom are its limit 4, and the
    # F value is 4 / (p q) times the trace
    rng = np.random.default_rng(5938)
    x = rng.standard_normal(9)
    endog = 0.3 * x[:, None] + rng.standard_normal((9, 2))
    data = pd.DataFrame({"y0": endog[:, 0], "y1": endog[:, 1], "x": x})
    data["g"] = np.repeat(["a", "b", "c"], 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = MANOVA.from_formula("y0 + y1 ~ x + g", data).mv_test()
    for term, q in [("Intercept", 1), ("x", 1), ("g", 2)]:
        hotelling = res[term]["stat"].loc["Hotelling-Lawley trace"]
        assert_allclose(hotelling["Num DF"], 2 * q, rtol=1e-14)
        assert_allclose(hotelling["Den DF"], 4, rtol=1e-14)
        expected = 4 / (2 * q) * hotelling["Value"]
        assert_allclose(hotelling["F Value"], expected, rtol=1e-12)
    # The F test of the one-row hypothesis is exact, the same for all four
    stat = res["x"]["stat"]
    wilks = stat.loc["Wilks' lambda", "F Value"]
    assert_allclose(stat["F Value"].to_numpy(float), wilks, rtol=1e-12)
    assert_allclose(stat["Den DF"].to_numpy(float), 4, rtol=1e-14)


def test_manova_no_formula():
    # Same as previous test only skipping formula interface
    exog = add_constant(pd.get_dummies(X[["Loc"]], drop_first=True, dtype=float))
    endog = X[["Basal", "Occ", "Max"]]
    mod = MANOVA(endog, exog)
    intercept = np.zeros((1, 3))
    intercept[0, 0] = 1
    loc = np.zeros((2, 3))
    loc[0, 1] = loc[1, 2] = 1
    hypotheses = [("Intercept", intercept), ("Loc", loc)]
    r = mod.mv_test(hypotheses)
    assert_almost_equal(
        r["Loc"]["stat"].loc["Wilks' lambda", "Value"], 0.60143661, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Pillai's trace", "Value"], 0.44702843, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Value"], 0.58210348, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Value"], 0.35530890, decimal=8
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Wilks' lambda", "F Value"], 0.77, decimal=2
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Pillai's trace", "F Value"], 0.86, decimal=2
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "F Value"], 0.75, decimal=2
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "F Value"], 1.07, decimal=2
    )
    assert_almost_equal(r["Loc"]["stat"].loc["Wilks' lambda", "Num DF"], 6, decimal=3)
    assert_almost_equal(r["Loc"]["stat"].loc["Pillai's trace", "Num DF"], 6, decimal=3)
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Num DF"], 6, decimal=3
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Num DF"], 3, decimal=3
    )
    assert_almost_equal(r["Loc"]["stat"].loc["Wilks' lambda", "Den DF"], 16, decimal=3)
    assert_almost_equal(r["Loc"]["stat"].loc["Pillai's trace", "Den DF"], 18, decimal=3)
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Den DF"], 9.0909, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Den DF"], 9, decimal=3
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Wilks' lambda", "Pr > F"], 0.6032, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Pillai's trace", "Pr > F"], 0.5397, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Hotelling-Lawley trace", "Pr > F"], 0.6272, decimal=4
    )
    assert_almost_equal(
        r["Loc"]["stat"].loc["Roy's greatest root", "Pr > F"], 0.4109, decimal=4
    )


def test_mv_test_float_columns():
    # The tables of mv_test have float columns. The summary shows the degrees
    # of freedom that are integers without decimals and the other values with
    # 4 decimals
    res = MANOVA.from_formula("Basal + Occ + Max ~ Loc", data=X).mv_test()
    assert (res.summary_frame.dtypes == "float64").all()
    # (Num DF, Den DF) as shown, None if not an integer
    shown_df = {
        "Intercept": dict.fromkeys(res["Intercept"]["stat"].index, ("3", "8")),
        "Loc": {
            "Wilks' lambda": ("6", "16"),
            "Pillai's trace": ("6", "18"),
            "Hotelling-Lawley trace": ("6", None),
            "Roy's greatest root": ("3", "9"),
        },
    }
    lines = [line.strip() for line in res.summary().as_text().splitlines()]
    for label in res["Loc"]["stat"].index:
        expected = []
        for key in ["Intercept", "Loc"]:
            stat = res[key]["stat"]
            assert (stat.dtypes == "float64").all()
            dfs = dict(zip(["Num DF", "Den DF"], shown_df[key][label], strict=True))
            expected.append(
                [dfs.get(col) or f"{val:.4f}" for col, val in stat.loc[label].items()]
            )
        shown = [line[len(label) :].split() for line in lines if line.startswith(label)]
        assert shown == expected


@pytest.mark.smoke
def test_manova_no_formula_no_hypothesis():
    # Same as previous test only skipping formula interface
    exog = add_constant(pd.get_dummies(X[["Loc"]], drop_first=True, dtype=float))
    endog = X[["Basal", "Occ", "Max"]]
    mod = MANOVA(endog, exog)
    r = mod.mv_test()
    assert isinstance(r, MultivariateTestResults)


def hotelling_coefficient(endog, exog, i):
    """
    Exact test that row i of the coefficients is zero, as Hotelling's T^2

    E^-1 H has one nonzero eigenvalue, T^2 / df_resid, and all four
    statistics have the exact F distribution with (p, df_resid - p + 1)
    degrees of freedom. Rows: Wilks, Pillai, Hotelling-Lawley, Roy.
    """
    endog = np.asarray(endog, dtype=float)
    exog = np.asarray(exog, dtype=float)
    nobs, k_exog = exog.shape
    p = endog.shape[1]
    params = np.linalg.lstsq(exog, endog, rcond=None)[0]
    resid = endog - exog @ params
    df_resid = nobs - k_exog
    cov = np.linalg.inv(exog.T @ exog)[i, i] * resid.T @ resid / df_resid
    eig = params[i] @ np.linalg.solve(cov, params[i]) / df_resid
    df2 = df_resid - p + 1
    f_value = df2 / p * eig
    pvalue = stats.f.sf(f_value, p, df2)
    values = [1 / (1 + eig), eig / (1 + eig), eig, eig]
    return np.array([[val, p, df2, f_value, pvalue] for val in values])


def test_manova_no_formula_default_hypotheses():
    # Without a formula, each exog column is tested on its own, as x0, x1, ...
    exog = add_constant(pd.get_dummies(X[["Loc"]], drop_first=True, dtype=float))
    endog = X[["Basal", "Occ", "Max"]]
    res = MANOVA(endog, exog).mv_test()
    assert list(res.results) == ["x0", "x1", "x2"]
    for i in range(3):
        assert_allclose(res[f"x{i}"]["contrast_L"], np.eye(3)[[i]])
        expected = hotelling_coefficient(endog, exog, i)
        assert_allclose(res[f"x{i}"]["stat"].to_numpy(float), expected, rtol=1e-8)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
def test_manova_formula_intercept(engine):
    # Both formula engines name the intercept test "Intercept"
    mod = MANOVA.from_formula("Basal + Occ + Max ~ Loc", data=X)
    res = mod.mv_test()
    assert list(res.results) == ["Intercept", "Loc"]
    expected = hotelling_coefficient(mod.endog, mod.exog, 0)
    assert_allclose(res["Intercept"]["stat"].to_numpy(float), expected, rtol=1e-8)
    # Figure 4.5 of the SAS example, as in test_manova_sas_example
    assert_allclose(
        res["Loc"]["stat"]["Value"].to_numpy(float),
        [0.60143661, 0.44702843, 0.58210348, 0.35530890],
        rtol=1e-7,
    )
    res_skip = mod.mv_test(skip_intercept_test=True)
    assert list(res_skip.results) == ["Loc"]
    assert_allclose(
        res_skip["Loc"]["stat"].to_numpy(float),
        res["Loc"]["stat"].to_numpy(float),
        rtol=1e-12,
    )


def test_manova_test_input_validation():
    mod = MANOVA.from_formula("Basal + Occ + Max ~ Loc", data=X)
    hypothesis = [("test", np.array([[1, 1, 1]]), None)]
    mod.mv_test(hypothesis)
    hypothesis = [("test", np.array([[1, 1]]), None)]
    with pytest.raises(ValueError):
        mod.mv_test(hypothesis)
    """
    assert_raises_regex(ValueError,
                        ('Contrast matrix L should have the same number of '
                         'columns as exog! 2 != 3'),
                        mod.mv_test, hypothesis)
    """
    hypothesis = [("test", np.array([[1, 1, 1]]), np.array([[1], [1], [1]]))]
    mod.mv_test(hypothesis)
    hypothesis = [("test", np.array([[1, 1, 1]]), np.array([[1], [1]]))]
    with pytest.raises(ValueError):
        mod.mv_test(hypothesis)
    """
    assert_raises_regex(ValueError,
                        ('Transform matrix M should have the same number of '
                         'rows as the number of columns of endog! 2 != 3'),
                        mod.mv_test, hypothesis)
    """


def test_endog_1D_array():
    with pytest.raises(ValueError):
        MANOVA.from_formula("Basal ~ Loc", X)


def test_manova_list_endog_exog():
    # Lists give the results of the SAS example (Figure 4.5)
    exog = add_constant(pd.get_dummies(X[["Loc"]], drop_first=True, dtype=float))
    endog = X[["Basal", "Occ", "Max"]]
    mod = MANOVA(endog.to_numpy().tolist(), exog.to_numpy().tolist())
    r = mod.mv_test([("Loc", np.eye(3)[1:])])
    assert_allclose(
        r["Loc"]["stat"]["Value"].to_numpy(float),
        [0.60143661, 0.44702843, 0.58210348, 0.35530890],
        rtol=1e-7,
    )
    for endog_1 in [X["Basal"].tolist(), X[["Basal"]].to_numpy().tolist()]:
        with pytest.raises(ValueError, match="more than one dependent variable"):
            MANOVA(endog_1, exog.to_numpy().tolist())


def test_manova_demeaned():
    # see last example in #8713
    # If a term has no effect, all eigenvalues below threshold, then computaion
    # raised numpy exception with empty arrays.
    # currently we have an option to skip the intercept test, but don't handle
    # empty arrays directly
    rs = np.random.RandomState(987831)
    ng = 5
    loc = ["Basal", "Occ", "Max"] * ng
    y1 = (rs.randn(ng, 3) + [0, 0.5, 1]).ravel()
    y2 = (rs.randn(ng, 3) + [0.25, 0.75, 1]).ravel()
    y3 = (rs.randn(ng, 3) + [0.3, 0.6, 1]).ravel()
    dta = pd.DataFrame(dict(Loc=loc, Basal=y1, Occ=y2, Max=y3))
    mod = MANOVA.from_formula("Basal + Occ + Max ~ C(Loc, Helmert)", data=dta)
    res1 = mod.mv_test()

    # subtract sample means to have insignificant intercept
    means = dta[["Basal", "Occ", "Max"]].mean()
    dta[["Basal", "Occ", "Max"]] = dta[["Basal", "Occ", "Max"]] - means
    mod = MANOVA.from_formula("Basal + Occ + Max ~ C(Loc, Helmert)", data=dta)
    res2 = mod.mv_test(skip_intercept_test=True)

    stat1 = res1.results["C(Loc, Helmert)"]["stat"].to_numpy(float)
    stat2 = res2.results["C(Loc, Helmert)"]["stat"].to_numpy(float)
    assert_allclose(stat1, stat2, rtol=1e-10)
